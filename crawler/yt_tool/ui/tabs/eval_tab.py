"""Batch evaluation and visualization tab."""

import os

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
)

from ..common import BaseTab
from ... import core_utils
from ...i18n import tr
from ...paths import DATA_DIR


class TabEval(BaseTab):
    def __init__(self, main_app):
        super().__init__(main_app)
        self.make_title(tr("📊 事後評測與視覺化"))
        self._is_user_aborted = False
        self.last_run_dir = ""

        # ==========================================
        # 區塊一：測試資料來源（吃爬蟲抓下來的 JSON）
        # ==========================================
        grp_data = QGroupBox(tr("測試資料來源（爬蟲採集結果）"))
        form_d = QFormLayout(grp_data)

        self.edit_test_path = QLineEdit()
        self.edit_test_path.setText(str(self.config.get("t7_test_dir") or "").strip(' "\''))
        self.edit_test_path.setPlaceholderText(tr("請選擇爬蟲輸出資料夾（如 Datasets_Test_Raw）或單一 .json 檔..."))

        def on_test_changed(text):
            cleaned = core_utils.clean_path(text)
            if cleaned != self.edit_test_path.text():
                self.edit_test_path.blockSignals(True)
                self.edit_test_path.setText(cleaned)
                self.edit_test_path.blockSignals(False)
            self.config.set("t7_test_dir", cleaned)

        self.edit_test_path.textChanged.connect(on_test_changed)

        self.btn_browse_dir = QPushButton(tr("📁 選資料夾"))
        self.btn_browse_dir.clicked.connect(self._browse_test_dir)
        self.btn_browse_file = QPushButton(tr("📄 選單檔 JSON"))
        self.btn_browse_file.clicked.connect(self._browse_test_file)

        h_test = QHBoxLayout()
        h_test.addWidget(self.edit_test_path)
        h_test.addWidget(self.btn_browse_dir)
        h_test.addWidget(self.btn_browse_file)
        form_d.addRow(tr("測試資料路徑:"), h_test)

        self.chk_leakage = self.bind_check("t7_use_leakage_guard", tr("自動排除訓練集已出現影片 (讀取分頁 3 dataset_state.json)"))
        form_d.addRow(self.chk_leakage)
        self.layout.addWidget(grp_data)

        # ==========================================
        # 區塊二：評測模型選擇
        # ==========================================
        grp_model = QGroupBox(tr("評測模型與對照組設定"))
        form_m = QFormLayout(grp_model)

        self.edit_model_path = self.make_path_row(
            form_m, "主測試模型 (權重目錄 / Hub ID)", "t7_model_path", False, "All",
            placeholder="指向 final_model、Checkpoints 目錄或 HF 模型...",
            allow_hub_id=True,
        )
        self.config.signals.sync_eval_model.connect(
            lambda p: self.edit_model_path.setText(p) if self.edit_model_path.text() != p else None
        )
        if not self.edit_model_path.text().strip():
            fallback_model = str(self.config.get("t4_output_dir") or self.config.get("t5_model_path") or "").strip()
            if fallback_model:
                self.edit_model_path.setText(fallback_model)

        self.chk_compare = self.bind_check("t7_compare_baseline", tr("加入對照組模型同時進行量化對比"))
        self.edit_baseline = self.make_path_row(
            form_m, "對照組模型 (選填)", "t7_baseline_model", False, "All",
            placeholder="例如 meta-llama/Llama-3.2-3B-Instruct...",
            allow_hub_id=True,
        )

        def sync_baseline_enabled(checked):
            self.edit_baseline.setEnabled(checked)
            if hasattr(self.edit_baseline, "browse_btn") and self.edit_baseline.browse_btn:
                self.edit_baseline.browse_btn.setEnabled(checked)

        self.chk_compare.toggled.connect(sync_baseline_enabled)
        sync_baseline_enabled(self.chk_compare.isChecked())
        form_m.addRow(self.chk_compare)

        self.chk_stats = self.bind_check("t7_include_dataset_stats", tr("一併產出爬蟲漏斗與資料集分布圖 (01~02)"))
        form_m.addRow(self.chk_stats)
        self.layout.addWidget(grp_model)

        # ==========================================
        # 區塊三：推論與圖表參數
        # ==========================================
        grp_cfg = QGroupBox(tr("推論與圖表參數"))
        form_c = QFormLayout(grp_cfg)

        h_hw = QHBoxLayout()
        self.cb_quant, self.cb_prec = self.create_quant_precision_combos("t7_quantization", "t7_precision")
        h_hw.addWidget(QLabel(tr("量化模式:"))); h_hw.addWidget(self.cb_quant)
        h_hw.addWidget(QLabel(tr("運算精度:"))); h_hw.addWidget(self.cb_prec)
        h_hw.addStretch()
        form_c.addRow(tr("硬體適配:"), h_hw)

        h_win = QHBoxLayout()
        self.sp_win = QSpinBox(); self.sp_win.setRange(20, 200); self.sp_win.setValue(self.get_safe_int("t7_window_size", 60))
        self.sp_str = QSpinBox(); self.sp_str.setRange(0, 100); self.sp_str.setValue(self.get_safe_int("t7_stride", 15))
        self.sp_inv = QSpinBox(); self.sp_inv.setRange(5, 60); self.sp_inv.setSuffix(tr(" 秒")); self.sp_inv.setValue(self.get_safe_int("t7_min_interval", 10))
        self.sp_win.valueChanged.connect(lambda v: self.config.set("t7_window_size", v))
        self.sp_str.valueChanged.connect(lambda v: self.config.set("t7_stride", v))
        self.sp_inv.valueChanged.connect(lambda v: self.config.set("t7_min_interval", v))
        self.block_wheelEvent(self.sp_win); self.block_wheelEvent(self.sp_str); self.block_wheelEvent(self.sp_inv)
        self.bind_window_stride_guard(self.sp_win, self.sp_str)
        h_win.addWidget(QLabel(tr("視窗大小:"))); h_win.addWidget(self.sp_win)
        h_win.addWidget(QLabel(tr("重疊步長:"))); h_win.addWidget(self.sp_str)
        h_win.addWidget(QLabel(tr("章節最小間隔:"))); h_win.addWidget(self.sp_inv)
        h_win.addStretch()
        form_c.addRow(tr("推論分段:"), h_win)

        h_plot = QHBoxLayout()
        self.cb_theme = QComboBox()
        self.cb_theme.addItem(tr("深色 (Dark)"), "dark")
        self.cb_theme.addItem(tr("淺色 (Light)"), "light")
        t_idx = self.cb_theme.findData(str(self.config.get("t7_theme", "dark")))
        if t_idx >= 0:
            self.cb_theme.setCurrentIndex(t_idx)
        self.cb_theme.currentIndexChanged.connect(lambda dummy_idx: self.config.set("t7_theme", self.cb_theme.currentData()))
        self.block_wheelEvent(self.cb_theme)

        self.cb_lang = QComboBox()
        self.cb_lang.addItem(tr("繁體中文 (zh-tw)"), "zh-tw")
        self.cb_lang.addItem("English (en)", "en")
        l_idx = self.cb_lang.findData(str(self.config.get("t7_lang", "zh-tw")))
        if l_idx >= 0:
            self.cb_lang.setCurrentIndex(l_idx)
        self.cb_lang.currentIndexChanged.connect(lambda dummy_idx: self.config.set("t7_lang", self.cb_lang.currentData()))
        self.block_wheelEvent(self.cb_lang)

        h_plot.addWidget(QLabel(tr("圖表主題:"))); h_plot.addWidget(self.cb_theme)
        h_plot.addWidget(QLabel(tr("圖表語系:"))); h_plot.addWidget(self.cb_lang)
        h_plot.addStretch()
        form_c.addRow(tr("圖表外觀:"), h_plot)

        self.edit_out_dir = self.make_path_row(
            form_c, "報告與圖表輸出目錄", "t7_out_dir", False, "All",
            placeholder=str(DATA_DIR / "eval_reports"),
        )
        self.layout.addWidget(grp_cfg)

        # ==========================================
        # 區塊四：進度監控、操作與日誌
        # ==========================================
        self.lbl_status = QLabel(tr("狀態：等待評測指令..."))
        self.lbl_status.setStyleSheet("color: #E0C030; font-weight: bold; font-size: 14px; padding: 4px;")
        self.layout.addWidget(self.lbl_status)

        self.pbar_eval = QProgressBar()
        self.pbar_eval.setRange(0, 100)
        self.pbar_eval.setValue(0)
        self.layout.addWidget(self.pbar_eval)

        h_main_btns = QHBoxLayout()
        self.btn_run_eval = QPushButton(tr("▶ 開始批次評測與畫圖"))
        self.btn_run_eval.setStyleSheet("color: #2CC985; font-weight: bold; font-size: 15px; padding: 8px;")
        self.btn_run_eval.clicked.connect(lambda: self._start_task("eval"))

        self.btn_stop = QPushButton(tr("⏹ 安全中斷"))
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("color: #D83C3C; font-weight: bold; font-size: 14px; padding: 8px;")
        self.btn_stop.clicked.connect(self.stop_task)

        h_main_btns.addWidget(self.btn_run_eval, stretch=3)
        h_main_btns.addWidget(self.btn_stop, stretch=1)
        self.layout.addLayout(h_main_btns)

        h_tool_btns = QHBoxLayout()
        self.btn_stats_only = QPushButton(tr("📊 僅產出資料與訓練圖表"))
        self.btn_stats_only.clicked.connect(lambda: self._start_task("stats"))
        self.btn_summarize = QPushButton(tr("📑 彙整歷次總表"))
        self.btn_summarize.clicked.connect(lambda: self._start_task("summarize"))
        self.btn_open_dir = QPushButton(tr("📂 開啟報告資料夾"))
        self.btn_open_dir.setStyleSheet("color: #4AA4FF; font-weight: bold;")
        self.btn_open_dir.clicked.connect(self._open_report_dir)
        self.btn_export_log = QPushButton(tr("📤 匯出終端日誌"))
        self.btn_export_log.clicked.connect(lambda dummy_val: self.export_log_from_widget(self.log_area, "eval_log"))

        h_tool_btns.addWidget(self.btn_stats_only)
        h_tool_btns.addWidget(self.btn_summarize)
        h_tool_btns.addStretch()
        h_tool_btns.addWidget(self.btn_open_dir)
        h_tool_btns.addWidget(self.btn_export_log)
        self.layout.addLayout(h_tool_btns)

        self.log_area = QPlainTextEdit()
        self.log_area.setReadOnly(True)
        self.log_area.setMaximumBlockCount(1500)
        self.prevent_scroll_propagation(self.log_area)
        self.layout.addWidget(self.log_area)

        self.lockable_widgets = [
            self.btn_run_eval, self.btn_stats_only, self.btn_summarize,
            self.edit_test_path, self.btn_browse_dir, self.btn_browse_file, self.chk_leakage,
            self.edit_model_path, self.chk_compare, self.edit_baseline, self.chk_stats,
            self.cb_quant, self.cb_prec, self.sp_win, self.sp_str, self.sp_inv,
            self.cb_theme, self.cb_lang, self.edit_out_dir,
        ]

    def _browse_test_dir(self):
        curr = self.edit_test_path.text()
        start = curr if os.path.exists(curr) else ""
        path = QFileDialog.getExistingDirectory(self, tr("選擇測試資料夾"), start)
        if path:
            self.edit_test_path.setText(path)

    def _browse_test_file(self):
        curr = self.edit_test_path.text()
        start = curr if os.path.exists(curr) else ""
        path, dummy_filter = QFileDialog.getOpenFileName(self, tr("選擇單一爬蟲 JSON 檔案"), start, "JSON Files (*.json);;All Files (*.*)")
        if path:
            self.edit_test_path.setText(path)

    def _resolved_out_dir(self):
        custom_dir = core_utils.clean_path(self.edit_out_dir.text())
        return custom_dir if custom_dir else str(DATA_DIR / "eval_reports")

    def _open_report_dir(self):
        target = self.last_run_dir if (self.last_run_dir and os.path.isdir(self.last_run_dir)) else self._resolved_out_dir()
        if os.path.isdir(target):
            QDesktopServices.openUrl(QUrl.fromLocalFile(target))
        else:
            QMessageBox.information(self, tr("提示"), tr("報告資料夾尚未建立：\n{path}").format(path=target))

    def stop_task(self):
        self.btn_stop.setEnabled(False)
        self._is_user_aborted = True
        self.lbl_status.setText(tr("狀態：正在安全中斷評測作業..."))
        if getattr(self, "current_worker", None) and hasattr(self.current_worker, "request_stop"):
            self.current_worker.request_stop(grace_ms=15000)

    def handle_custom_event(self, evt_name, evt_data):
        if evt_name != "EVAL_RESULT" or not isinstance(evt_data, dict):
            return
        run_dir = str(evt_data.get("run_dir", "") or "")
        if run_dir and os.path.isdir(run_dir):
            self.last_run_dir = run_dir

        action = evt_data.get("action")
        summary = evt_data.get("summary") or {}
        if action == "eval" and summary:
            snippets = [
                f"{name}: mIoU={vals['mean_tiou']:.3f}, 1-WD={vals['segmentation_agreement']:.3f}, F1@15s={vals['f1_15s']:.3f}"
                for name, vals in summary.items()
            ]
            self.lbl_status.setStyleSheet("color: #2CC985; font-weight: bold; font-size: 14px; padding: 4px;")
            self.lbl_status.setText(tr("狀態：評測完成 | {detail}").format(detail=" | ".join(snippets)))
        elif run_dir:
            self.lbl_status.setStyleSheet("color: #2CC985; font-weight: bold; font-size: 14px; padding: 4px;")
            self.lbl_status.setText(tr("狀態：作業完成 -> {path}").format(path=run_dir))

    def _start_task(self, action):
        test_dir = core_utils.clean_path(self.edit_test_path.text())
        model_path = core_utils.clean_model_ref(self.edit_model_path.text())
        baseline_model = core_utils.clean_model_ref(self.edit_baseline.text())

        if action == "eval":
            if not test_dir:
                return QMessageBox.warning(self, tr("警告"), tr("請先選擇爬蟲產出的測試資料夾或單一 JSON 檔案！"))
            if not model_path:
                return QMessageBox.warning(self, tr("警告"), tr("請先設定要評測的主測試模型路徑或 Hugging Face ID！"))
            if self.chk_compare.isChecked() and not baseline_model:
                return QMessageBox.warning(self, tr("警告"), tr("已勾選加入對照組模型，請填寫對照組模型路徑或 Hugging Face ID！"))

        train_state = ""
        if self.chk_leakage.isChecked():
            dataset_out = core_utils.clean_path(self.config.get("dataset_output_dir", ""))
            if dataset_out:
                cand_state = os.path.join(dataset_out, "dataset_state.json")
                if os.path.isfile(cand_state):
                    train_state = cand_state

        payload = {
            "action": action,
            "test_dir": test_dir,
            "train_state": train_state,
            "skip_leaked": bool(train_state),
            "model_path": model_path,
            "compare_baseline": bool(self.chk_compare.isChecked()),
            "baseline_model": baseline_model,
            "include_dataset_stats": bool(self.chk_stats.isChecked()),
            "quantization": self.cb_quant.currentData(),
            "precision": self.cb_prec.currentData(),
            "window_size": self.sp_win.value(),
            "stride": self.sp_str.value(),
            "min_interval": self.sp_inv.value(),
            "theme": self.cb_theme.currentData(),
            "lang": self.cb_lang.currentData(),
            "out_dir": self._resolved_out_dir(),
            "ui_language": self.config.get("ui_language", "zh-tw"),
        }

        self._is_user_aborted = False
        self.btn_stop.setEnabled(True)
        self.pbar_eval.setRange(0, 0)
        self.lbl_status.setStyleSheet("color: #E0C030; font-weight: bold; font-size: 14px; padding: 4px;")
        self.lbl_status.setText(tr("狀態：正在啟動背景評測引擎..."))
        self.log_area.appendPlainText(tr("🚀 開始執行評測與視覺化作業 ({act})...").format(act=action))

        def on_eval_progress(prog_data):
            if getattr(self, "_is_user_aborted", False):
                return
            curr = prog_data.get("step", 0)
            total = prog_data.get("total", 0)
            prog_msg = prog_data.get("msg", "")
            if total > 0:
                if self.pbar_eval.maximum() != total:
                    self.pbar_eval.setRange(0, total)
                self.pbar_eval.setValue(curr)
            else:
                if self.pbar_eval.maximum() != 0:
                    self.pbar_eval.setRange(0, 0)
            if prog_msg:
                self.lbl_status.setText(tr("狀態：{msg}").format(msg=prog_msg))

        def on_eval_finished(s, dummy_msg):
            self.btn_stop.setEnabled(False)
            self.current_worker = None
            self.pbar_eval.setRange(0, 100)
            self.pbar_eval.setValue(100 if s else 0)
            if self.chk_compare.isChecked():
                self.edit_baseline.setEnabled(True)
                if hasattr(self.edit_baseline, "browse_btn") and self.edit_baseline.browse_btn:
                    self.edit_baseline.browse_btn.setEnabled(True)
            else:
                self.edit_baseline.setEnabled(False)
                if hasattr(self.edit_baseline, "browse_btn") and self.edit_baseline.browse_btn:
                    self.edit_baseline.browse_btn.setEnabled(False)

        def finish_msg_handler(s, d, dummy_i):
            if getattr(self, "_is_user_aborted", False):
                self._is_user_aborted = False
                self.lbl_status.setStyleSheet("color: #4AA4FF; font-weight: bold; font-size: 14px; padding: 4px;")
                self.lbl_status.setText(tr("狀態：評測作業已安全中斷。"))
                QMessageBox.information(self, tr("作業中斷"), str(d) if d else tr("評測作業已由使用者安全中斷。"))
                return ""
            if s:
                return str(d) if d else tr("評測與圖表產出完成！")
            self.lbl_status.setStyleSheet("color: #D83C3C; font-weight: bold; font-size: 14px; padding: 4px;")
            self.lbl_status.setText(tr("狀態：評測作業發生錯誤已停止。"))
            return str(d)

        cmd = self.app.engine.build_worker_command("EVAL_TASK")
        self.current_worker = self.app.execute_task(
            self.lockable_widgets, tr("執行評測與出圖中"), cmd, args=payload,
            succ_msg_cb=finish_msg_handler,
            callbacks={
                "progress": on_eval_progress,
                "log": self.log_area.appendPlainText,
                "finished": on_eval_finished,
                "custom": self.handle_custom_event,
            },
        )
        if not self.current_worker:
            self.btn_stop.setEnabled(False)
            self.pbar_eval.setRange(0, 100)
            self.pbar_eval.setValue(0)
