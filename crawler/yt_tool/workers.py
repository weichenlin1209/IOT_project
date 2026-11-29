"""Qt thread-pool and subprocess worker adapters."""

import json
import os
import threading
import subprocess
from collections import deque
from traceback import format_exc

from PySide6.QtCore import QObject, QRunnable, QProcess, QTimer, Signal

from . import core_utils
from .i18n import tr


class WorkerSignals(QObject):
    progress = Signal(int, int, str)
    log_emitted = Signal(str)
    # 🛡️ 還原為三元回呼，確保與 MD_AstellarTool 原生引擎相容
    finished = Signal(bool, object, object)
    custom_event = Signal(str, object)


class TaskWorker(QRunnable):
    """處理純 CPU 或 I/O 任務 (不涉及 PyTorch)"""
    def __init__(self, engine_func, args):
        super().__init__()
        self.engine_func = engine_func
        self.args = args
        self.signals = WorkerSignals()
        self.cancel_event = threading.Event()  # 🛡️ 實體化合作式煞車權杖

    def request_cancel(self):
        """觸發煞車訊號"""
        self.cancel_event.set()

    def run(self):
        import inspect
        
        def prog_cb(*args):
            if len(args) == 1: self.signals.progress.emit(args[0], 0, "")
            elif len(args) == 2: self.signals.progress.emit(args[0], args[1], "")
            elif len(args) >= 3: self.signals.progress.emit(args[0], args[1], args[2])
            
        def fin_cb(success, data, extra=None):
            self.signals.finished.emit(success, data, extra)
        
        try:
            # 🛡️ 動態簽章適配：檢查目標函式是否接收煞車權杖與自訂通訊回呼
            use_cancel = False
            use_custom = False
            try:
                sig = inspect.signature(self.engine_func)
                if "cancel_event" in sig.parameters or "stop_event" in sig.parameters: use_cancel = True
                if "custom_cb" in sig.parameters: use_custom = True
            except (ValueError, TypeError):
                pass 

            def cust_cb(evt, data):
                self.signals.custom_event.emit(evt, data)

            kwargs = {}
            if use_cancel: kwargs["cancel_event"] = self.cancel_event
            if use_custom: kwargs["custom_cb"] = cust_cb

            self.engine_func(*self.args, prog_cb, fin_cb, **kwargs)
        except Exception as e:
            fin_cb(False, tr("系統執行緒崩潰: {err}").format(err=str(e)), format_exc())


class SubprocessWorker(QObject):
    """具備生命週期監控與 NDJSON 即時通訊的防禦型處理程序封裝"""
    progress_updated = Signal(dict)
    log_updated = Signal(str)
    process_finished = Signal(bool, str)
    custom_event_emitted = Signal(str, object)

    def __init__(self, command):
        super().__init__()
        self._is_finished_emitted = False 
        self._process_group_id = None
        self._pgid_capture_attempts = 0
        self.stderr_buffer = deque(maxlen=200)
        self.last_done_summary = ""  # ✨ 新增：用於快取 DONE 封包的摘要文字
        self.last_error_summary = ""
        self.assigned_payload_path = None
        self.process = QProcess()
        self.process.setProgram(command[0])
        self.process.setArguments(command[1:])
        
        self.process.readyReadStandardOutput.connect(self.handle_stdout)
        self.process.readyReadStandardError.connect(self.handle_stderr)
        self.process.finished.connect(self.handle_finished)
        self.process.errorOccurred.connect(self.handle_error)
        self.process.started.connect(self._capture_process_group)

    def start(self):
        self.process.start()
        QTimer.singleShot(0, self._capture_process_group)

    def _capture_process_group(self):
        """Record the worker's dedicated POSIX process group for descendant cleanup."""
        if os.name == "nt" or self._process_group_id is not None:
            return
        pid = int(self.process.processId())
        if pid <= 0:
            return
        try:
            pgid = os.getpgid(pid)
            if pgid == pid and pgid != os.getpgrp():
                self._process_group_id = pgid
                return
        except OSError:
            return

        # worker_main calls os.setpgrp() immediately after startup. Retry briefly
        # because QProcess.started can arrive before that line has run.
        if self.process.state() == QProcess.ProcessState.Running and self._pgid_capture_attempts < 40:
            self._pgid_capture_attempts += 1
            QTimer.singleShot(25, self._capture_process_group)

    def _kill_process_group(self):
        """Kill the dedicated worker group, even if its leader has already exited."""
        if os.name == "nt" or not self._process_group_id:
            return False
        if self._process_group_id == os.getpgrp():
            return False
        try:
            import signal
            os.killpg(self._process_group_id, signal.SIGKILL)
            self._process_group_id = None
            return True
        except ProcessLookupError:
            self._process_group_id = None
            return False
        except OSError:
            return False

    def request_stop(self, grace_ms=4000):
        """非阻塞中斷請求 (預設 4.0 秒優雅退場緩衝，可依任務延長)"""
        if self.process.state() == QProcess.ProcessState.Running:
            try:
                grace_ms = int(grace_ms)
            except (TypeError, ValueError, OverflowError):
                grace_ms = 4000
            if grace_ms < 0:
                grace_ms = 4000
            grace_ms = min(grace_ms, 2147483647)
            self.write_stdin({"cmd": "STOP"})
            QTimer.singleShot(grace_ms, self._force_terminate)

    def _force_terminate(self):
        """強制拔管防線"""
        if self._is_finished_emitted:
            return
        if self.process.state() == QProcess.ProcessState.Running:
            self.process.terminate()
            QTimer.singleShot(1000, self.force_kill)

    def _dispatch_line(self, text):
        """🛡️ DRY 核心：統一的 NDJSON 解碼與事件轉發器"""
        if not text: return
        packet = core_utils.parse_ndjson_line(text)
        evt = packet.get("event")
        if evt == "PROGRESS": self.progress_updated.emit(packet.get("data", {}))
        elif evt == "DONE": 
            self.last_done_summary = str(packet.get("data", "")) # ✨ 快取摘要
            self.log_updated.emit(tr("[完成] {msg}").format(msg=self.last_done_summary))
        elif evt == "ERROR":
            self.last_error_summary = str(packet.get("data", ""))
            self.log_updated.emit(tr("[錯誤] {msg}").format(msg=self.last_error_summary))
        elif evt == "STOPPED":
            self.last_done_summary = str(packet.get("data", ""))
            self.log_updated.emit(tr("[中止] {msg}").format(msg=self.last_done_summary))
        elif evt == "LOG": self.log_updated.emit(str(packet.get("data", text)))
        else: self.custom_event_emitted.emit(evt, packet.get("data", {}))

    def _cleanup_payload_file(self):
        """統一清理背景暫存參數檔 (DRY)"""
        if self.assigned_payload_path and os.path.exists(self.assigned_payload_path):
            try:
                os.remove(self.assigned_payload_path)
            except Exception:
                pass
        self.assigned_payload_path = None

    def force_kill(self):
        """強勢處理程序樹拔管 (無阻塞)，釋放顯示記憶體與 CPU"""
        from PySide6.QtCore import QProcess
        running = self.process.state() != QProcess.ProcessState.NotRunning
        if os.name == "nt":
            if running:
                try:
                    pid = self.process.processId()
                    if pid > 0:  # Guard against accidentally targeting PID 0.
                        CREATE_NO_WINDOW = 0x08000000
                        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, creationflags=CREATE_NO_WINDOW)
                except Exception:
                    self.process.kill()
        else:
            group_killed = self._kill_process_group()
            if running and not group_killed:
                self.process.kill()

        if running:
            self.process.waitForFinished(5000)
        self._cleanup_payload_file()

    def write_stdin(self, command_dict):
        """非同步雙向控制通道：向背景處理程序寫入指令"""
        if self.process.state() == QProcess.ProcessState.Running:
            payload = json.dumps(command_dict, ensure_ascii=False) + "\n"
            self.process.write(payload.encode("utf-8"))
            self.process.waitForBytesWritten() # 🛡️ 強制沖刷緩衝區，避免指令卡在管道

    def handle_stdout(self):
        while self.process.canReadLine():
            raw_line = self.process.readLine().data()
            try:
                text = raw_line.decode("utf-8", errors="replace").strip()
                self._dispatch_line(text)
            except Exception as e:
                self.log_updated.emit(tr("IPC 解析錯誤: {err}").format(err=str(e)))

    def handle_stderr(self):
        raw_data = self.process.readAllStandardError().data()
        try:
            err_text = raw_data.decode("utf-8", errors="replace")
            self.stderr_buffer.append(err_text) # 追加至緩衝區
            self.log_updated.emit("[STDERR] " + err_text)
        except: pass

    def handle_error(self, error):
        """攔截系統錯誤並強制解鎖 UI"""
        err_msg = tr("子處理程序發生系統級錯誤: {err}").format(err=str(error))
        full_err = err_msg + "\n" + "".join(self.stderr_buffer)
        self.log_updated.emit(full_err)
        self._kill_process_group()
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()
            self.process.waitForFinished(3000)
        self._cleanup_payload_file()
        if not self._is_finished_emitted:
            self._is_finished_emitted = True
            self.process_finished.emit(False, full_err)

    def handle_finished(self, exit_code, exit_status):
        from PySide6.QtCore import QProcess
        if self._is_finished_emitted: return 
        self._is_finished_emitted = True

        # DataLoader grandchildren can outlive a crashed worker leader. A
        # naturally completed training worker should already have joined them.
        self._kill_process_group()
        
        self._cleanup_payload_file()
            
        residual_output = self.process.readAllStandardOutput().data()
        try:
            residual_text = residual_output.decode("utf-8", errors="replace").strip()
            if residual_text:
                for line in residual_text.split('\n'):
                    self._dispatch_line(line.strip())
        except Exception: pass
        
        success = (exit_code == 0 and exit_status == QProcess.ExitStatus.NormalExit)
        
        # ✨ 優先使用擷取到的摘要，若無則回退預設訊息
        if success:
            msg = self.last_done_summary if self.last_done_summary else tr("任務成功結束")
        else:
            msg = self.last_error_summary if self.last_error_summary else tr("任務異常結束，代碼: {code}").format(code=exit_code)
        
        if not success and self.stderr_buffer:
            msg += "\n\n[詳細錯誤追蹤]:\n" + "".join(list(self.stderr_buffer)[-20:])
            
        self.process_finished.emit(success, msg)
