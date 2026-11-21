"""Reusable Qt widgets and base class for application tabs."""

import os
import time

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPolygon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .. import core_utils
from ..i18n import tr


class UIHelper:
    @staticmethod
    def move_list_items(list_widget, direction):
        """在 QListWidget 中上下移動選定項目 (direction: -1 向上, 1 向下)"""
        selected_rows = sorted([list_widget.row(item) for item in list_widget.selectedItems()], reverse=(direction == 1))
        
        # 🛡️ 邊界防禦與降冪極值修正
        if not selected_rows or list_widget.count() <= 1: return
        if direction == -1 and selected_rows[0] == 0: return
        # 降冪時，索引 0 即為最大的列號
        if direction == 1 and selected_rows[0] == list_widget.count() - 1: return

        for row in selected_rows:
            item = list_widget.takeItem(row)
            list_widget.insertItem(row + direction, item)
            item.setSelected(True)

    @staticmethod
    def setup_quick_transfer(lst_from, lst_to):
        """綁定滑鼠右鍵與中鍵快速轉移"""
        old_mousePressEvent = lst_from.mousePressEvent
        def new_mousePressEvent(event):
            if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
                item = lst_from.itemAt(event.pos())
                if item:
                    lst_to.addItem(lst_from.takeItem(lst_from.row(item)))
                    return
            old_mousePressEvent(event)
        lst_from.mousePressEvent = new_mousePressEvent


class LinearDragScrollFilter(QObject):
    """自訂線性拖曳捲動過濾器：無慣性、支援微調小數點"""
    def __init__(self, list_widget, speed_boost=1.0):
        super().__init__(list_widget)
        self.list_widget = list_widget
        self.speed_boost = speed_boost
        self.scroll_timer = QTimer(self)
        self.scroll_timer.setInterval(16)
        self.scroll_timer.timeout.connect(self.do_scroll)
        self.mouse_y = 0
        self.is_dragging = False
        self.scroll_accumulator = 0.0 
        self.list_widget.viewport().installEventFilter(self)

    def eventFilter(self, obj, event):
        if obj == self.list_widget.viewport():
            if event.type() == QEvent.Type.MouseButtonPress:
                if event.button() == Qt.MouseButton.LeftButton:
                    self.is_dragging = True
                    self.mouse_y = int(event.position().y())
                    self.scroll_accumulator = 0.0
            elif event.type() == QEvent.Type.MouseMove:
                if self.is_dragging:
                    self.mouse_y = int(event.position().y())
                    viewport_h = self.list_widget.viewport().height()
                    if self.mouse_y < 0 or self.mouse_y > viewport_h:
                        if not self.scroll_timer.isActive(): self.scroll_timer.start()
                    else:
                        self.scroll_timer.stop()
                        self.scroll_accumulator = 0.0
            elif event.type() == QEvent.Type.MouseButtonRelease:
                if event.button() == Qt.MouseButton.LeftButton:
                    self.is_dragging = False
                    self.scroll_timer.stop()
                    self.scroll_accumulator = 0.0
        return False

    def do_scroll(self):
        viewport_h = self.list_widget.viewport().height()
        h = self.list_widget.sizeHintForRow(0)
        if h <= 0: h = 30 # 🛡️ 防呆：空清單時賦予預設步長
            
        if self.mouse_y < 0:
            d = abs(self.mouse_y)
            direction = -1
        elif self.mouse_y > viewport_h:
            d = self.mouse_y - viewport_h
            direction = 1
        else:
            self.scroll_timer.stop()
            self.scroll_accumulator = 0.0
            return
            
        raw_step = (d * h / 800.0) * self.speed_boost
        self.scroll_accumulator += raw_step
        actual_step = int(self.scroll_accumulator)
        if actual_step > 0:
            self.scroll_accumulator -= actual_step
            v_bar = self.list_widget.verticalScrollBar()
            v_bar.setValue(v_bar.value() + direction * actual_step)


class LinkAnchorPicker(QWidget):
    """遊戲王風格九宮格錨點選擇器"""
    anchorChanged = Signal(str)
    def __init__(self, current_anchor):
        super().__init__()
        self.setFixedSize(90, 90)
        self.anchor = current_anchor
        self.map = [
            ("nw", 0, 0), ("n", 30, 0), ("ne", 60, 0),
            ("w", 0, 30), ("center", 30, 30), ("e", 60, 30),
            ("sw", 0, 60), ("s", 30, 60), ("se", 60, 60)
        ]

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#1A1A1A"))
        for name, bx, by in self.map:
            color = QColor("#D83C3C") if self.anchor == name else QColor("#555555")
            painter.setBrush(color)
            painter.setPen(Qt.PenStyle.NoPen)
            if name == "center":
                painter.drawRect(bx+8, by+8, 14, 14)
            else:
                pts = {
                    "nw": [QPoint(bx+6,by+6), QPoint(bx+24,by+6), QPoint(bx+6,by+24)],
                    "n": [QPoint(bx+15,by+6), QPoint(bx+24,by+24), QPoint(bx+6,by+24)],
                    "ne": [QPoint(bx+24,by+6), QPoint(bx+6,by+6), QPoint(bx+24,by+24)],
                    "w": [QPoint(bx+6,by+15), QPoint(bx+24,by+6), QPoint(bx+24,by+24)],
                    "e": [QPoint(bx+24,by+15), QPoint(bx+6,by+6), QPoint(bx+6,by+24)],
                    "sw": [QPoint(bx+6,by+24), QPoint(bx+6,by+6), QPoint(bx+24,by+24)],
                    "s": [QPoint(bx+15,by+24), QPoint(bx+24,by+6), QPoint(bx+6,by+6)],
                    "se": [QPoint(bx+24,by+24), QPoint(bx+6,by+24), QPoint(bx+24,by+6)]
                }
                painter.drawPolygon(QPolygon(pts[name]))

    def mousePressEvent(self, event):
        dummy_col, dummy_row = int(event.position().x() // 30), int(event.position().y() // 30)
        if 0 <= dummy_col <= 2 and 0 <= dummy_row <= 2:
            self.anchor = self.map[dummy_row * 3 + dummy_col][0]
            self.anchorChanged.emit(self.anchor)
            self.update()


class SearchFilterSignals(QObject):
    search_requested = Signal(dict)
    page_display_updated = Signal(list)
    add_current_page_requested = Signal(list)
    add_all_results_requested = Signal(list)


class SearchFilterWidget(QWidget):
    """通用進階搜尋與零延遲分頁過濾器"""
    def __init__(self, config_manager, enable_batch_add=True, parent=None):
        super().__init__(parent)
        self.config = config_manager
        self.signals = SearchFilterSignals()
        self.enable_batch_add = enable_batch_add
        self.all_matches = []
        self.current_page = 1
        self.total_pages = 1
        self.init_ui()

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # 搜尋列
        h_top = QHBoxLayout()
        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText(tr("🔍 輸入關鍵字搜尋 (+必含, -排除, \"精確\")..."))
        
        self.search_timer = QTimer(self); self.search_timer.setSingleShot(True)
        self.search_timer.timeout.connect(self.trigger_search)
        self.edit_search.textChanged.connect(lambda dummy_val: self.search_timer.start(300))
        
        btn_clear = QPushButton(tr("✕")); btn_clear.setFixedWidth(30)
        btn_clear.clicked.connect(self.edit_search.clear)
        
        self.btn_toggle_filter = QPushButton(tr("⚙️ 篩選"))
        self.btn_toggle_filter.setCheckable(True)
        self.btn_toggle_filter.clicked.connect(self.toggle_filter_panel)
        
        h_top.addWidget(self.edit_search, 1); h_top.addWidget(btn_clear); h_top.addWidget(self.btn_toggle_filter)
        main_layout.addLayout(h_top)

        # 收納式進階過濾面板
        self.panel_filter = QWidget()
        v_panel = QVBoxLayout(self.panel_filter)
        v_panel.setContentsMargins(5, 5, 5, 5)
        
        grp_adv = QGroupBox(tr("🛠️ 輔助與進階設定"))
        v_adv = QVBoxLayout(grp_adv)
        
        # 新增：時長過濾設定區
        h_adv1 = QHBoxLayout()
        self.sp_min_len = QSpinBox()
        self.sp_min_len.setRange(1, 300)
        self.sp_min_len.setSuffix(tr(" 分鐘"))
        self.sp_min_len.setValue(self.config.get("filter_min_len", 5))
        
        self.sp_max_len = QSpinBox()
        self.sp_max_len.setRange(1, 600)
        self.sp_max_len.setSuffix(tr(" 分鐘"))
        self.sp_max_len.setValue(self.config.get("filter_max_len", 60))
        
        self.chk_keep_unknown = QCheckBox(tr("保留長度未知影片 (待深檢)"))
        self.chk_keep_unknown.setChecked(self.config.get("filter_keep_unknown", False))
        
        self.sp_min_len.wheelEvent = lambda event: event.ignore()
        self.sp_max_len.wheelEvent = lambda event: event.ignore()
        
        self.sp_min_len.valueChanged.connect(lambda v: self.config.set("filter_min_len", v))
        self.sp_max_len.valueChanged.connect(lambda v: self.config.set("filter_max_len", v))

        self.chk_keep_unknown.toggled.connect(lambda state: [self.config.set("filter_keep_unknown", state), self.trigger_search()])
        self.config.signals.sync_duration_filter.connect(self._sync_duration_ui)

        h_adv1.addWidget(QLabel(tr("長度下限:")))
        h_adv1.addWidget(self.sp_min_len)
        h_adv1.addWidget(QLabel(tr("長度上限:")))
        h_adv1.addWidget(self.sp_max_len)
        h_adv1.addWidget(self.chk_keep_unknown)
        h_adv1.addStretch()
        
        h_adv2 = QHBoxLayout()
        self.edit_inc = QLineEdit(); self.edit_inc.setPlaceholderText(tr("必須包含 (+)..."))
        self.edit_exc = QLineEdit(); self.edit_exc.setPlaceholderText(tr("不能包含 (-)..."))
        h_adv2.addWidget(QLabel(tr("必須包含 (+):"))); h_adv2.addWidget(self.edit_inc)
        h_adv2.addWidget(QLabel(tr("不能包含 (-):"))); h_adv2.addWidget(self.edit_exc)
        
        btn_reset = QPushButton(tr("🔄 重設條件"))
        btn_reset.clicked.connect(self.reset_filters)
        h_adv2.addWidget(btn_reset)
        
        h_adv3 = QHBoxLayout()
        self.cb_page_limit = QComboBox()
        limit_options = [("50", 50), ("100", 100), ("200", 200), ("500", 500), (tr("全部 (All)"), 9999999)]
        for display_text, val in limit_options: self.cb_page_limit.addItem(display_text, val)
        self.cb_page_limit.setEditable(True)
        self.cb_page_limit.setCurrentText("200")
        
        # 阻擋滾輪防誤觸
        self.cb_page_limit.wheelEvent = lambda event: event.ignore()
        h_adv3.addStretch(); h_adv3.addWidget(QLabel(tr("單頁顯示上限:"))); h_adv3.addWidget(self.cb_page_limit)

        # 🛡️ 修復：將漏掉的時長過濾面板確實加入進階設定群組中
        v_adv.addLayout(h_adv1)
        v_adv.addLayout(h_adv2) 
        v_adv.addLayout(h_adv3)
        v_panel.addWidget(grp_adv)
        self.panel_filter.setVisible(False)
        main_layout.addWidget(self.panel_filter)
        
        # 分頁導覽列
        self.nav_bar = QWidget()
        h_nav = QHBoxLayout(self.nav_bar)
        h_nav.setContentsMargins(0, 5, 0, 0)
        
        self.btn_prev = QPushButton(tr("◀ 上一頁")); self.btn_prev.clicked.connect(self.prev_page)
        self.lbl_page_info = QLabel(tr("第 1 / 1 頁 (共 0 筆)")); self.lbl_page_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.btn_next = QPushButton(tr("下一頁 ▶")); self.btn_next.clicked.connect(self.next_page)
        
        h_nav.addWidget(self.btn_prev); h_nav.addWidget(self.lbl_page_info, 1); h_nav.addWidget(self.btn_next)
        
        if self.enable_batch_add:
            self.btn_add_page = QPushButton(tr("＋ 加入本頁")); self.btn_add_page.clicked.connect(self.add_current_page)
            self.btn_add_all = QPushButton(tr("＋ 加入全部")); self.btn_add_all.clicked.connect(self.add_all_results)
            self.btn_add_page.setStyleSheet("color: #4AA4FF; font-weight: bold;")
            self.btn_add_all.setStyleSheet("color: #FF5A9B; font-weight: bold;")
            h_nav.addWidget(self.btn_add_page); h_nav.addWidget(self.btn_add_all)
            
        main_layout.addWidget(self.nav_bar)

        self.edit_inc.textChanged.connect(lambda dummy_val: [self.update_badge_and_state(), self.trigger_search()])
        self.edit_exc.textChanged.connect(lambda dummy_val: [self.update_badge_and_state(), self.trigger_search()])
        self.cb_page_limit.currentTextChanged.connect(lambda dummy_val: self.trigger_search())

    def toggle_filter_panel(self):
        self.panel_filter.setVisible(self.btn_toggle_filter.isChecked())

    def _get_current_limit(self):
        data_val = self.cb_page_limit.currentData()
        current_text = self.cb_page_limit.currentText().strip()
        current_idx = self.cb_page_limit.currentIndex()
        if isinstance(data_val, int) and data_val > 0:
            if current_idx >= 0 and current_text == self.cb_page_limit.itemText(current_idx).strip(): return data_val
        if current_text in (tr("全部 (All)"), "全部 (All)", "All", "全部"): return 999999
        if current_text.isdigit(): return max(1, int(current_text))
        return 200

    def _sync_duration_ui(self, min_val, max_val):
        """接收全域廣播，防死迴圈安全更新 UI"""
        self.sp_min_len.blockSignals(True)
        self.sp_max_len.blockSignals(True)
        self.sp_min_len.setValue(min_val)
        self.sp_max_len.setValue(max_val)
        self.sp_min_len.blockSignals(False)
        self.sp_max_len.blockSignals(False)
        self.trigger_search()

    def is_filtering_active(self):
        """判斷是否處於搜尋或時長過濾狀態"""
        if self.edit_search.text().strip(): return True
        if self.edit_inc.text().strip(): return True
        if self.edit_exc.text().strip(): return True
        if self.sp_min_len.value() != 5 or self.sp_max_len.value() != 60 or self.chk_keep_unknown.isChecked(): return True
        return False

    def update_badge_and_state(self):
        active_count = 0
        if self.edit_inc.text().strip(): active_count += 1
        if self.edit_exc.text().strip(): active_count += 1
        if self.sp_min_len.value() != 5 or self.sp_max_len.value() != 60 or self.chk_keep_unknown.isChecked(): active_count += 1
        
        if active_count > 0:
            self.btn_toggle_filter.setText(tr("⚙️ 篩選 (已套用: {count})").format(count=active_count))
            theme_color = self.config.get("ui_theme_color", "#2CC985")
            self.btn_toggle_filter.setStyleSheet(f"color: {theme_color}; font-weight: bold;")
        else:
            self.btn_toggle_filter.setText(tr("⚙️ 篩選"))
            self.btn_toggle_filter.setStyleSheet("")

    def reset_filters(self):
        self.edit_inc.clear()
        self.edit_exc.clear()
        self.cb_page_limit.setCurrentText("200")
        self.sp_min_len.setValue(5)
        self.sp_max_len.setValue(60)
        self.chk_keep_unknown.setChecked(False)
        self.update_badge_and_state()
        self.trigger_search()

    def trigger_search(self):
        self.current_page = 1
        params = {
            "query": self.edit_search.text().strip(),
            "inc_words": self.edit_inc.text().strip(),
            "exc_words": self.edit_exc.text().strip(),
            "limit_per_page": self._get_current_limit(),
            "min_len": self.sp_min_len.value(),
            "max_len": self.sp_max_len.value(),
            "keep_unknown": self.chk_keep_unknown.isChecked()
        }
        self.signals.search_requested.emit(params)

    def update_pagination_ui(self, all_matches_data, limit_per_page=200):
        self.all_matches = all_matches_data
        self.current_page = 1
        total_hits = len(self.all_matches)
        self.total_pages = 1 if limit_per_page >= total_hits else (total_hits + limit_per_page - 1) // limit_per_page
        self._refresh_page_display(limit_per_page)

    def prev_page(self):
        if self.current_page > 1:
            self.current_page -= 1
            self._refresh_page_display(self._get_current_limit())

    def next_page(self):
        if self.current_page < self.total_pages:
            self.current_page += 1
            self._refresh_page_display(self._get_current_limit())

    def _refresh_page_display(self, limit_per_page):
        total_hits = len(self.all_matches)
        self.lbl_page_info.setText(tr("第 {curr} / {total} 頁 (共 {hits} 筆)").format(curr=self.current_page, total=self.total_pages, hits=total_hits))
        self.btn_prev.setEnabled(self.current_page > 1)
        self.btn_next.setEnabled(self.current_page < self.total_pages)
        start_idx = (self.current_page - 1) * limit_per_page
        self.signals.page_display_updated.emit(self.all_matches[start_idx : start_idx + limit_per_page])

    def add_current_page(self):
        limit = self._get_current_limit(); start_idx = (self.current_page - 1) * limit
        self.signals.add_current_page_requested.emit(self.all_matches[start_idx : start_idx + limit])

    def add_all_results(self):
        self.signals.add_all_results_requested.emit(self.all_matches)


class BaseTab(QWidget):
    def __init__(self, main_app):
        super().__init__()
        self.app = main_app
        self.config = main_app.config_mgr
        self.layout = QVBoxLayout(self)
        self.layout.setAlignment(Qt.AlignmentFlag.AlignTop)

    def get_safe_int(self, config_key, default_val=0):
        """防禦型數值轉換器：確保任何空字串或格式錯誤輸入都不會引發崩潰"""
        try:
            return int(str(self.config.get(config_key, default_val)).strip())
        except ValueError:
            return default_val

    def make_title(self, text):
        lbl = QLabel(text)
        lbl.setStyleSheet("font-size: 16px; font-weight: bold; color: #2CC985;")
        self.layout.addWidget(lbl)

    def make_path_row(self, form_layout, label_text, config_key, is_file=False, ftype="All", sync_type=None, placeholder=None, allow_hub_id=False):
        """DRY 核心：一鍵生成路徑綁定表單與跨分頁自動同步，支援副檔名過濾"""
        edit = QLineEdit()
        current_path = str(self.config.get(config_key) or "").strip(' "\'')
        edit.setText(current_path)
        edit.setPlaceholderText(tr(placeholder) if placeholder else tr("請輸入對應路徑..."))
        
        def on_text_changed(text):
            raw = str(text).strip(' "\'')
            if allow_hub_id:
                if raw.endswith("/") and raw.count("/") == 1 and "\\" not in raw and ":" not in raw and not raw.startswith((".", "/")):
                    cleaned = raw
                else:
                    cleaned = core_utils.clean_model_ref(text)
            else:
                cleaned = core_utils.clean_path(text)
            if cleaned != edit.text():
                # 暫時阻擋訊號，防止修改 text 時又再次觸發自己
                edit.blockSignals(True)
                edit.setText(cleaned)
                edit.blockSignals(False)
            self.config.set(config_key, cleaned)
            
        edit.textChanged.connect(on_text_changed)
        
        btn = QPushButton(tr("瀏覽"))
        def browse():
            start_dir = edit.text() if os.path.exists(edit.text()) else ""
            if is_file:
                filt = f"{ftype} Files (*.{ftype.lower()});;All Files (*.*)" if ftype != "All" else "All Files (*.*)"
                path, dummy_filter = QFileDialog.getOpenFileName(self, tr("選擇檔案"), start_dir, filt)
            else: 
                path = QFileDialog.getExistingDirectory(self, tr("選擇資料夾"), start_dir)
            if path: edit.setText(path)
            
        btn.clicked.connect(browse)
        
        row = QHBoxLayout()
        row.addWidget(edit); row.addWidget(btn)
        form_layout.addRow(tr(label_text), row)
        
        # 🛡️ 註冊全域同步訊號監聽
        if sync_type == "root":
            self.config.signals.sync_root_dir.connect(lambda p: edit.setText(p) if edit.text() != p else None)
        elif sync_type == "crawler":
            self.config.signals.sync_crawler_out.connect(lambda p: edit.setText(p) if edit.text() != p else None)
        elif sync_type == "dataset":
            self.config.signals.sync_dataset_out.connect(lambda p: edit.setText(p) if edit.text() != p else None)
        elif sync_type == "models":
            self.config.signals.sync_models_out.connect(lambda p: edit.setText(p) if edit.text() != p else None)
        elif sync_type == "inference_model":
            self.config.signals.sync_inference_model.connect(lambda p: edit.setText(p) if edit.text() != p else None)

        edit.browse_btn = btn
        return edit

    def block_slider_wheel(self, slider):
        slider.wheelEvent = lambda event: event.ignore()

    def bind_check(self, config_key, text):
        cb = QCheckBox(tr(text))
        cb.setChecked(self.config.get(config_key, False))
        cb.toggled.connect(lambda state: self.config.set(config_key, state))
        return cb

    def bind_text(self, config_key, widget):
        val = str(self.config.get(config_key, ""))
        if isinstance(widget, QPlainTextEdit):
            widget.setPlainText(val)
            widget.textChanged.connect(lambda: self.config.set(config_key, widget.toPlainText()))
        else:
            widget.setText(val)
            widget.textChanged.connect(lambda t: self.config.set(config_key, t))

    def block_wheelEvent(self, widget):
        """結界防護：防止下拉選單被滾輪誤改"""
        widget.wheelEvent = lambda event: event.ignore()

    def bind_window_stride_guard(self, win_spin, stride_spin):
        """🛡️ 防護結界：強制重疊步長小於視窗大小，防止步長退化為 1 行"""
        orig_max = stride_spin.maximum()
        def sync_max(w_val):
            stride_spin.setMaximum(min(orig_max, max(0, int(w_val) - 1)))
        win_spin.valueChanged.connect(sync_max)
        sync_max(win_spin.value())

    def create_quant_precision_combos(self, quant_key, prec_key):
        """✨ DRY 共用工廠：建置多語系安全之量化與運算精度下拉選單"""
        cb_quant = QComboBox()
        quant_options = [
            (tr("4-bit (QLoRA - 最省 VRAM)"), "4-bit (QLoRA - 最省 VRAM)"),
            (tr("8-bit"), "8-bit"),
            (tr("None (16-bit 全精度)"), "None (16-bit 全精度)"),
        ]
        for display_text, raw_val in quant_options:
            cb_quant.addItem(display_text, raw_val)
        saved_quant = str(self.config.get(quant_key, "4-bit (QLoRA - 最省 VRAM)"))
        q_idx = cb_quant.findData(saved_quant)
        if q_idx >= 0:
            cb_quant.setCurrentIndex(q_idx)
        cb_quant.currentIndexChanged.connect(lambda dummy_idx: self.config.set(quant_key, cb_quant.currentData()))
        self.block_wheelEvent(cb_quant)

        cb_prec = QComboBox()
        for display_text, raw_val in [("bfloat16", "bfloat16"), ("float16", "float16")]:
            cb_prec.addItem(display_text, raw_val)
        saved_prec = str(self.config.get(prec_key, "bfloat16"))
        p_idx = cb_prec.findData(saved_prec)
        if p_idx >= 0:
            cb_prec.setCurrentIndex(p_idx)
        cb_prec.currentIndexChanged.connect(lambda dummy_idx: self.config.set(prec_key, cb_prec.currentData()))
        self.block_wheelEvent(cb_prec)

        return cb_quant, cb_prec

    def prevent_scroll_propagation(self, widget):
        """結界防護：防止文字框滾到底時帶動外層視窗捲動"""
        old_wheel = widget.wheelEvent
        def blocked_wheel(event):
            old_wheel(event)
            event.accept()
        widget.wheelEvent = blocked_wheel

    def export_log_from_widget(self, log_widget, default_prefix):
        """✨ 通用極簡日誌安全匯出器 (DRY)"""
        content = log_widget.toPlainText().strip()
        if not content:
            return QMessageBox.warning(self, tr("警告"), tr("目前沒有任何日誌可以匯出！"))
            
        default_filename = f"{default_prefix}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        path, dummy_filter = QFileDialog.getSaveFileName(self, tr("匯出終端日誌"), default_filename, "Text Files (*.txt)")
        
        if path:
            try:
                # 🛡️ 呼叫核心引擎原子化寫入，強制 UTF-8 避免 CP950 崩潰
                core_utils.safe_write_bytes(path, content.encode("utf-8"))
                QMessageBox.information(self, tr("成功"), tr("終端日誌已成功匯出至：\n{path}").format(path=path))
            except Exception as e:
                QMessageBox.critical(self, tr("錯誤"), tr("匯出失敗：{err}").format(err=str(e)))
