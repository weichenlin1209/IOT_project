"""Isolated subprocess test tab."""

from PySide6.QtWidgets import QGroupBox, QPlainTextEdit, QPushButton, QVBoxLayout

from ..common import BaseTab
from ...i18n import tr


class TabTraining(BaseTab):
    def __init__(self, main_app):
        super().__init__(main_app)
        self.make_title(tr("4. SLM 模型微調工坊"))
        
        grp = QGroupBox(tr("隔離層測試 (SubprocessWorker)"))
        vlay = QVBoxLayout(grp)
        
        self.btn_test = QPushButton(tr("▶ 啟動獨立子處理程序測試"))
        self.btn_test.clicked.connect(self.run_test)
        vlay.addWidget(self.btn_test)
        self.btn_stop = QPushButton(tr("⏹ 中止執行")); self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("color: #D83C3C; font-weight: bold;")
        self.btn_stop.clicked.connect(self.stop_test)
        vlay.addWidget(self.btn_stop)

        self.log_area = QPlainTextEdit()
        self.log_area.setReadOnly(True)
        self.prevent_scroll_propagation(self.log_area)
        vlay.addWidget(self.log_area)
        self.layout.addWidget(grp)

    def stop_test(self):
        self.log_area.appendPlainText(tr("使用者請求中止，正在結束處理程序..."))
        self.btn_stop.setEnabled(False) 
        
        # 🛡️ 修正：呼叫正確的 request_stop() 方法
        if getattr(self, "current_worker", None) and hasattr(self.current_worker, 'request_stop'):
            self.current_worker.request_stop()

    def run_test(self):
        self.log_area.appendPlainText(tr("準備啟動隔離環境..."))
        cmd = self.app.engine.build_worker_command("TEST_TASK")
        
        def on_prog(data): self.log_area.appendPlainText(tr("進度回報: {data}").format(data=str(data)))
        def on_log(text): self.log_area.appendPlainText(text)
        def on_fin(success, msg):
            self.log_area.appendPlainText(tr("處理程序已終止: {msg}").format(msg=msg))
            self.btn_stop.setEnabled(False)
            self.current_worker = None

        self.btn_stop.setEnabled(True)

        self.current_worker = self.app.execute_task(
            self.btn_test, 
            tr("執行隔離測試中"), 
            cmd,  
            # 🛡️ 修正：對齊共通的 (success, data, info) 三元引數簽章
            succ_msg_cb=lambda success_flag, data_msg, extra_info: data_msg,
            callbacks={"progress": on_prog, "log": on_log, "finished": on_fin}
        )
