"""Subtitle chapter-inference tab."""

from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from ..common import BaseTab
from ...i18n import tr


class TabInference(BaseTab):
    def __init__(self, main_app):
        super().__init__(main_app)
        self.make_title(tr("5. 語意分段與推論終端"))
        self._is_user_aborted = False

        grp_config = QGroupBox(tr("推論引擎與參數配置"))
        form_cfg = QFormLayout(grp_config)
        self.edit_model_path = self.make_path_row(
            form_cfg, "微調權重目錄 (LoRA Adapter / HF 模型)", "t5_model_path", False, "All",
            sync_type="inference_model", placeholder="指向 final_model、Checkpoints 目錄或 HF 模型...",
            allow_hub_id=True
        )
        self.edit_base_override = self.make_path_row(
            form_cfg, "基礎模型覆寫 (選填，離線用)", "t5_base_model_override", False, "All",
            placeholder="留空則自動從 adapter_config.json 讀取...",
            allow_hub_id=True
        )

        h_hw = QHBoxLayout()
        self.cb_quant, self.cb_prec = self.create_quant_precision_combos("t5_quantization", "t5_precision")
        h_hw.addWidget(QLabel(tr("量化模式:"))); h_hw.addWidget(self.cb_quant)
        h_hw.addWidget(QLabel(tr("運算精度:"))); h_hw.addWidget(self.cb_prec)
        h_hw.addStretch()
        form_cfg.addRow(tr("硬體適配:"), h_hw)

        h_params = QHBoxLayout()
        self.sp_win = QSpinBox(); self.sp_win.setRange(20, 200); self.sp_win.setValue(self.config.get("t5_window_size", 60))
        self.sp_str = QSpinBox(); self.sp_str.setRange(0, 100); self.sp_str.setValue(self.config.get("t5_stride", 15))
        self.sp_inv = QSpinBox(); self.sp_inv.setRange(5, 60); self.sp_inv.setSuffix(tr(" 秒")); self.sp_inv.setValue(self.config.get("t5_min_interval", 10))
        self.chk_mock = QCheckBox(tr("啟用 Mock 測試模式 (免權重極速驗收)"))
        self.chk_mock.setChecked(self.config.get("t5_use_mock", True))
        self.sp_win.valueChanged.connect(lambda v: self.config.set("t5_window_size", v))
        self.sp_str.valueChanged.connect(lambda v: self.config.set("t5_stride", v))
        self.sp_inv.valueChanged.connect(lambda v: self.config.set("t5_min_interval", v))
        self.chk_mock.toggled.connect(lambda s: self.config.set("t5_use_mock", s))
        self.block_wheelEvent(self.sp_win); self.block_wheelEvent(self.sp_str); self.block_wheelEvent(self.sp_inv)
        self.bind_window_stride_guard(self.sp_win, self.sp_str)
        h_params.addWidget(QLabel(tr("視窗大小:"))); h_params.addWidget(self.sp_win)
        h_params.addWidget(QLabel(tr("重疊步長:"))); h_params.addWidget(self.sp_str)
        h_params.addWidget(QLabel(tr("章節最小間隔:"))); h_params.addWidget(self.sp_inv)
        h_params.addWidget(self.chk_mock); h_params.addStretch()
        form_cfg.addRow(tr("推論參數:"), h_params)
        self.layout.addWidget(grp_config)

        h_main = QHBoxLayout()
        
        # 左欄：輸入與調度
        v_left = QVBoxLayout()
        v_left.addWidget(QLabel(tr("輸入：貼上原始字幕文字檔 (.srt / .vtt / 純文本)")))
        self.txt_input = QPlainTextEdit()
        self.txt_input.setPlaceholderText(tr("請在此貼上字幕，支援標準 SRT、WebVTT 或 YouTube 網頁逐字稿..."))
        self.prevent_scroll_propagation(self.txt_input)
        
        # 🛡️ UX 增強：即時診斷標籤
        self.lbl_input_diag = QLabel(tr("統計：尚未輸入內容"))
        self.lbl_input_diag.setStyleSheet("color: #4AA4FF; font-size: 12px; margin-bottom: 5px;")
        self.txt_input.textChanged.connect(self.update_diagnostic)
        
        v_left.addWidget(self.lbl_input_diag)
        v_left.addWidget(self.txt_input)
        
        h_left_tools = QHBoxLayout()
        self.btn_paste = QPushButton(tr("📋 貼上")); self.btn_paste.clicked.connect(lambda dummy_val: self.txt_input.setPlainText(QApplication.clipboard().text()))
        self.btn_load = QPushButton(tr("📁 載入檔案")); self.btn_load.clicked.connect(self.load_subtitle_file)
        self.btn_clear = QPushButton(tr("🧹 清空")); self.btn_clear.clicked.connect(self.txt_input.clear)
        self.btn_mock_data = QPushButton(tr("🧪 載入 Excel 範例")); self.btn_mock_data.clicked.connect(self.load_mock_data)
        
        h_left_tools.addWidget(self.btn_paste); h_left_tools.addWidget(self.btn_load); h_left_tools.addWidget(self.btn_clear)
        h_left_tools.addStretch(); h_left_tools.addWidget(self.btn_mock_data)
        v_left.addLayout(h_left_tools)
        
        h_act = QHBoxLayout()
        self.btn_infer = QPushButton(tr("▶ 開始智慧分段"))
        self.btn_infer.setStyleSheet("color: #4AA4FF; font-weight: bold; font-size: 15px; padding: 8px;")
        self.btn_infer.clicked.connect(self.run_inference)
        
        self.btn_stop = QPushButton(tr("⏹ 中斷"))
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("color: #D83C3C; font-weight: bold; font-size: 15px; padding: 8px;")
        self.btn_stop.clicked.connect(self.stop_inference)
        
        h_act.addWidget(self.btn_infer, 3); h_act.addWidget(self.btn_stop, 1)
        v_left.addLayout(h_act)
        h_main.addLayout(v_left, 1)
        
        # 右欄：產出與交付
        v_right = QVBoxLayout()
        v_right.addWidget(QLabel(tr("輸出：YouTube 說明欄章節目錄")))
        self.txt_output = QPlainTextEdit()
        self.txt_output.setReadOnly(True)
        self.txt_output.setPlaceholderText(tr("推論完成後，符合 YouTube 官方格式的說明欄章節目錄將顯示於此..."))
        self.prevent_scroll_propagation(self.txt_output)
        v_right.addWidget(self.txt_output)
        
        self.lbl_stats = QLabel(tr("狀態：等待推論指令..."))
        self.lbl_stats.setStyleSheet("color: #E0C030; font-weight: bold; padding: 4px;")
        v_right.addWidget(self.lbl_stats)
        
        h_right_tools = QHBoxLayout()
        btn_copy = QPushButton(tr("📋 複製為 YouTube 說明欄格式"))
        btn_copy.setStyleSheet("color: #2CC985; font-weight: bold; font-size: 14px; padding: 6px;")
        btn_copy.clicked.connect(self.copy_to_clipboard)
        
        btn_export = QPushButton(tr("💾 匯出為章節 TXT"))
        btn_export.clicked.connect(lambda dummy_val: self.export_log_from_widget(self.txt_output, "youtube_chapters"))
        
        h_right_tools.addWidget(btn_copy); h_right_tools.addWidget(btn_export)
        v_right.addLayout(h_right_tools)
        h_main.addLayout(v_right, 1)
        
        self.layout.addLayout(h_main)

    def update_diagnostic(self):
        text = self.txt_input.toPlainText()
        if not text.strip():
            self.lbl_input_diag.setText(tr("統計：尚未輸入內容"))
            return
            
        lines = len(text.splitlines())
        chars = len(text)
        w_size = self.sp_win.value()
        est_windows = max(1, lines // max(1, w_size))
        self.lbl_input_diag.setText(tr("統計：約 {lines} 行 / {chars} 字元 | 預估切分 {est} 個視窗").format(lines=lines, chars=chars, est=est_windows))

    def load_mock_data(self):
        sample_vtt = """WEBVTT
Kind: captions
Language: en

00:00:00.000 --> 00:00:04.500
Hi everyone, Kevin here. Today, we are going to learn how to use Microsoft Excel in just 15 minutes.

00:00:04.500 --> 00:00:10.000
Excel is the perfect tool to analyze and to get insights from your data, but there are so many different menus.

00:00:22.260 --> 00:00:28.000
Let's start with how you can even get Excel. There are two different ways that you can get started with Excel.

00:02:15.000 --> 00:02:22.000
Now, let's look at basic formulas and calculations. Entering formulas in Excel is extremely straightforward.

00:14:30.000 --> 00:14:45.000
That covers the essentials of Microsoft Excel. I hope you found this guide helpful. See you next time!"""
        self.txt_input.setPlainText(sample_vtt)
        self.chk_mock.setChecked(True)
        self.lbl_stats.setText(tr("狀態：已載入 Excel 測試字幕。"))
        self.lbl_stats.setStyleSheet("color: #4AA4FF; font-weight: bold; padding: 4px;")

    def load_subtitle_file(self):
        path, dummy_filter = QFileDialog.getOpenFileName(self, tr("選擇字幕檔案"), "", "Subtitle Files (*.srt *.vtt *.txt);;All Files (*.*)")
        if not path: return
        
        content = ""
        # 🛡️ 多編碼優雅降級讀取
        for enc in ['utf-8-sig', 'utf-8', 'cp950']:
            try:
                with open(path, 'r', encoding=enc) as f:
                    content = f.read()
                break
            except UnicodeDecodeError:
                continue
            except Exception as e:
                return QMessageBox.critical(self, tr("錯誤"), tr("讀取檔案時發生錯誤：{err}").format(err=str(e)))
                
        if not content:
            try:
                with open(path, 'r', encoding='utf-8', errors='replace') as f:
                    content = f.read()
            except Exception: pass
            
        if content:
            self.txt_input.setPlainText(content)
            self.lbl_stats.setText(tr("狀態：已載入本機字幕檔案。"))
            self.lbl_stats.setStyleSheet("color: #4AA4FF; font-weight: bold; padding: 4px;")
        else:
            QMessageBox.warning(self, tr("警告"), tr("檔案內容為空或無法解析其編碼格式。"))

    def copy_to_clipboard(self):
        text = self.txt_output.toPlainText().strip()
        if not text: return QMessageBox.warning(self, tr("警告"), tr("目前沒有任何結果可以複製！"))
        QApplication.clipboard().setText(text)
        QMessageBox.information(self, tr("成功"), tr("已成功複製到剪貼簿，可直接貼至 YouTube 影片說明欄！"))

    def stop_inference(self):
        self.btn_stop.setEnabled(False)
        self._is_user_aborted = True
        self.lbl_stats.setText(tr("狀態：正在中斷推論..."))
        if getattr(self, "current_worker", None) and hasattr(self.current_worker, 'request_stop'):
            self.current_worker.request_stop(grace_ms=15000)

    def handle_custom_event(self, evt_name, evt_data):
        if evt_name == "INFERENCE_RESULT":
            count = evt_data.get("count", 0)
            final_text = evt_data.get("text", "")
            
            # 🛡️ 單一真相來源：直接將文字排版寫入輸出框
            self.txt_output.setPlainText(final_text)
            self.lbl_stats.setText(tr("狀態：成功產出 {count} 個章節 | 已符合 YouTube 官方規範").format(count=count))
            self.lbl_stats.setStyleSheet("color: #2CC985; font-weight: bold; padding: 4px;")

    def run_inference(self):
        raw_text = self.txt_input.toPlainText().strip()
        if not raw_text: return QMessageBox.warning(self, tr("警告"), tr("請先在左側貼上字幕文字！"))

        use_mock = self.chk_mock.isChecked()
        model_path = self.edit_model_path.text().strip(' "\'')
        base_override = self.edit_base_override.text().strip(' "\'')
        if not use_mock and not model_path:
            return QMessageBox.critical(self, tr("錯誤"), tr("請先選擇微調權重目錄，或勾選「啟用 Mock 測試模式」。"))

        payload = {
            "raw_text": raw_text,
            "model_path": model_path,
            "base_model_override": base_override,
            "quantization": self.cb_quant.currentData(),
            "precision": self.cb_prec.currentData(),
            "window_size": self.sp_win.value(),
            "stride": self.sp_str.value(),
            "min_interval": self.sp_inv.value(),
            "use_mock": use_mock,
            "ui_language": self.config.get("ui_language", "zh-tw")
        }

        self._is_user_aborted = False
        self.txt_output.clear()
        self.btn_stop.setEnabled(True)
        self.lbl_stats.setStyleSheet("color: #E0C030; font-weight: bold; padding: 4px;")
        self.lbl_stats.setText(tr("狀態：推論轉譯引擎啟動中..."))
        cmd = self.app.engine.build_worker_command("INFERENCE_TASK")

        def on_infer_progress(prog_data):
            prog_msg = prog_data.get("msg", "")
            if prog_msg:
                self.lbl_stats.setText(tr("狀態：{msg}").format(msg=prog_msg))

        def finish_msg_handler(s, d, dummy_i):
            if getattr(self, "_is_user_aborted", False):
                self._is_user_aborted = False
                if s:
                    self.lbl_stats.setText(str(d) if d else tr("狀態：推論已由使用者安全中斷。"))
                    return ""
                self.lbl_stats.setStyleSheet("color: #D83C3C; font-weight: bold; padding: 4px;")
                self.lbl_stats.setText(tr("狀態：推論已被強制終止。"))
                return str(d)
            if not s:
                self.lbl_stats.setStyleSheet("color: #D83C3C; font-weight: bold; padding: 4px;")
                self.lbl_stats.setText(tr("狀態：推論執行失敗。"))
                return str(d)
            return ""

        def on_infer_log(text):
            if self.txt_output.toPlainText() or str(text).lstrip().startswith("[STDERR]"):
                return
            first_line = next((ln.strip() for ln in str(text).splitlines() if ln.strip()), "")
            if first_line:
                self.lbl_stats.setText(tr("狀態：{msg}").format(msg=first_line[:80]))

        self.current_worker = self.app.execute_task(
            [self.btn_infer, self.btn_mock_data, self.btn_paste, self.btn_load, self.btn_clear,
             self.sp_win, self.sp_str, self.sp_inv, self.chk_mock,
             self.cb_quant, self.cb_prec, self.edit_model_path, self.edit_base_override],
            tr("執行智慧分段中"), cmd, args=payload,
            succ_msg_cb=finish_msg_handler,
            callbacks={
                "progress": on_infer_progress,
                "log": on_infer_log,
                "finished": lambda s, m: [self.btn_stop.setEnabled(False), setattr(self, 'current_worker', None)],
                "custom": self.handle_custom_event
            }
        )
        if not self.current_worker:
            self.btn_stop.setEnabled(False)
