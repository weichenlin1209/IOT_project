"""SLM Fine-tuning Workshop tab."""

import math
import os
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import Qt, QTimer

from ..common import BaseTab
from ... import core_utils
from ...i18n import tr
from ...trainer import find_latest_resume_checkpoint, validate_resume_checkpoint


class TabTraining(BaseTab):
    def __init__(self, main_app):
        super().__init__(main_app)
        self.make_title(tr("4. SLM 模型微調工坊"))
        self._is_user_aborted = False
        self._settings_save_timer = QTimer(self)
        self._settings_save_timer.setSingleShot(True)
        self._settings_save_timer.setInterval(350)
        self._settings_save_timer.timeout.connect(self.config.save)
        
        # ==========================================
        # 區塊一：模型來源與輸出路徑設定
        # ==========================================
        grp_paths = QGroupBox(tr("基礎模型與匯出路徑"))
        form_paths = QFormLayout(grp_paths)
        
        self.cb_model_id = QComboBox()
        for model_name in [
            "meta-llama/Llama-3.2-3B-Instruct",
            "meta-llama/Llama-3.2-1B-Instruct",
            "microsoft/Phi-3.5-mini-instruct",
        ]:
            self.cb_model_id.addItem(model_name, model_name)
        self.cb_model_id.addItem(tr("【使用自訂本機模型路徑】"), "__CUSTOM__")
        self.cb_model_id.setEditable(True)

        saved_model_id = str(self.config.get("t4_model_id", "meta-llama/Llama-3.2-3B-Instruct")).strip()
        if saved_model_id == "__CUSTOM__":
            c_idx = self.cb_model_id.findData("__CUSTOM__")
            if c_idx >= 0:
                self.cb_model_id.setCurrentIndex(c_idx)
        else:
            p_idx = self.cb_model_id.findData(saved_model_id)
            if p_idx >= 0:
                self.cb_model_id.setCurrentIndex(p_idx)
            elif saved_model_id:
                self.cb_model_id.setCurrentText(saved_model_id)

        self.block_wheelEvent(self.cb_model_id)
        form_paths.addRow(tr("開源基礎模型:"), self.cb_model_id)

        self.wdg_custom_path = QWidget()
        form_custom = QFormLayout(self.wdg_custom_path)
        form_custom.setContentsMargins(0, 0, 0, 0)
        self.edit_custom_path = self.make_path_row(form_custom, "本機模型路徑", "t4_custom_model_path", False, "All")
        self.edit_custom_path.textChanged.connect(self._schedule_settings_save)
        form_paths.addRow(self.wdg_custom_path)

        def is_custom_selected():
            idx = self.cb_model_id.currentIndex()
            return (
                idx >= 0
                and self.cb_model_id.itemData(idx) == "__CUSTOM__"
                and self.cb_model_id.currentText().strip() == self.cb_model_id.itemText(idx).strip()
            )
        self._is_custom_model_selected = is_custom_selected

        def toggle_custom_path():
            is_custom = self._is_custom_model_selected()
            self.wdg_custom_path.setVisible(is_custom)
            self.config.set("t4_model_id", "__CUSTOM__" if is_custom else self.cb_model_id.currentText().strip())
        self.cb_model_id.currentTextChanged.connect(toggle_custom_path)
        self.cb_model_id.currentTextChanged.connect(self._schedule_settings_save)
        toggle_custom_path()

        self.edit_out_dir = self.make_path_row(form_paths, "微調權重儲存目錄", "t4_output_dir", sync_type="models")
        self.edit_out_dir.textChanged.connect(self._schedule_settings_save)
        self.edit_custom_path.editingFinished.connect(self._schedule_settings_save)
        self.edit_out_dir.editingFinished.connect(self._schedule_settings_save)

        self.chk_resume = self.bind_check("t4_resume_enabled", "從完整 checkpoint 繼續訓練")
        self.chk_resume.setToolTip(tr("勾選後會恢復模型、optimizer、scheduler 與訓練步數；未勾選則從頭訓練。"))
        form_paths.addRow(self.chk_resume)
        self.edit_resume_checkpoint = self.make_path_row(
            form_paths,
            "續訓 Checkpoint 資料夾",
            "t4_resume_checkpoint",
            placeholder="選擇包含 trainer_state.json、optimizer.pt 與 scheduler.pt 的 checkpoint-* 資料夾",
        )
        self.edit_resume_checkpoint.setToolTip(tr("選擇完整的 checkpoint-* 資料夾；不支援只有 adapter 權重的資料夾。"))
        self.edit_resume_checkpoint.textChanged.connect(self._schedule_settings_save)
        self.edit_resume_checkpoint.editingFinished.connect(self._schedule_settings_save)
        self.edit_out_dir.textChanged.connect(self._suggest_latest_resume_checkpoint)
        self._suggest_latest_resume_checkpoint()
        self.layout.addWidget(grp_paths)

        # ==========================================
        # 區塊二：硬體適配與量化精度面板
        # ==========================================
        grp_hw = QGroupBox(tr("硬體適配與精度控制"))
        grid_hw = QGridLayout(grp_hw)
        
        self.cb_quant, self.cb_prec = self.create_quant_precision_combos("t4_quantization", "t4_precision")
        self.cb_quant.currentIndexChanged.connect(self._schedule_settings_save)
        self.cb_prec.currentIndexChanged.connect(self._schedule_settings_save)
        
        self.cb_optim = QComboBox()
        self.cb_optim.addItems(["paged_adamw_8bit", "adamw_torch"])
        self.cb_optim.setCurrentText(self.config.get("t4_optimizer", "paged_adamw_8bit"))
        self.cb_optim.currentTextChanged.connect(lambda t: self.config.set("t4_optimizer", t))
        self.cb_optim.currentTextChanged.connect(self._schedule_settings_save)
        self.block_wheelEvent(self.cb_optim)

        self.sp_workers = QSpinBox(); self.sp_workers.setRange(0, 16)
        rocm_device_node = os.name != "nt" and os.path.exists("/dev/kfd")
        default_workers = 0 if os.name == "nt" or rocm_device_node else 4
        if rocm_device_node:
            # Forked DataLoader workers can keep ROCm contexts/VRAM alive after shutdown.
            self.config.set("t4_dataloader_workers", 0)
        self.sp_workers.setValue(0 if rocm_device_node else self.get_safe_int("t4_dataloader_workers", default_workers))
        if rocm_device_node:
            self.sp_workers.setEnabled(False)
            self.sp_workers.setToolTip(tr("ROCm 模式使用 0 個資料載入子程序，避免訓練結束後殘留 GPU 程序。"))
        self.sp_workers.valueChanged.connect(lambda v: self.config.set("t4_dataloader_workers", v))
        self.sp_workers.valueChanged.connect(self._schedule_settings_save)
        self.block_wheelEvent(self.sp_workers)

        self.chk_grad_chk = self.bind_check("t4_gradient_checkpointing", tr("啟用梯度檢查點 (大幅降低 VRAM 佔用，略增運算時間)"))
        self.chk_grad_chk.toggled.connect(self._schedule_settings_save)

        grid_hw.addWidget(QLabel(tr("量化模式:")), 0, 0); grid_hw.addWidget(self.cb_quant, 0, 1)
        grid_hw.addWidget(QLabel(tr("運算精度:")), 0, 2); grid_hw.addWidget(self.cb_prec, 0, 3)
        grid_hw.addWidget(QLabel(tr("優化器類型:")), 1, 0); grid_hw.addWidget(self.cb_optim, 1, 1)
        grid_hw.addWidget(QLabel(tr("資料載入執行緒:")), 1, 2); grid_hw.addWidget(self.sp_workers, 1, 3)
        grid_hw.addWidget(self.chk_grad_chk, 2, 0, 1, 4)
        self.layout.addWidget(grp_hw)

        # ==========================================
        # 區塊三：超參數與 LoRA 結構面板
        # ==========================================
        grp_hp = QGroupBox(tr("訓練超參數與 LoRA 架構"))
        grid_hp = QGridLayout(grp_hp)

        self.edit_lr = QLineEdit(self.config.get("t4_learning_rate", "2e-4"))
        self.edit_lr.textChanged.connect(lambda t: self.config.set("t4_learning_rate", t))
        self.edit_lr.textChanged.connect(self._schedule_settings_save)
        self.edit_lr.editingFinished.connect(self._schedule_settings_save)
        
        self.sp_epochs = QSpinBox(); self.sp_epochs.setRange(1, 2_147_483_647)
        self.sp_epochs.setKeyboardTracking(False)
        self.sp_epochs.setValue(max(1, self.get_safe_int("t4_epochs", 3)))
        self.sp_epochs.valueChanged.connect(lambda v: self.config.set("t4_epochs", v))
        self.sp_epochs.valueChanged.connect(self._schedule_settings_save)
        self.block_wheelEvent(self.sp_epochs)
        
        self.sp_batch = QSpinBox(); self.sp_batch.setRange(1, 2_147_483_647)
        self.sp_batch.setKeyboardTracking(False)
        self.sp_batch.setValue(max(1, self.get_safe_int("t4_batch_size", 2)))
        self.sp_batch.valueChanged.connect(lambda v: self.config.set("t4_batch_size", v))
        self.sp_batch.valueChanged.connect(self._schedule_settings_save)
        self.block_wheelEvent(self.sp_batch)
        
        self.sp_accum = QSpinBox(); self.sp_accum.setRange(1, 64); self.sp_accum.setValue(self.config.get("t4_grad_accum", 4))
        self.sp_accum.valueChanged.connect(lambda v: self.config.set("t4_grad_accum", v))
        self.sp_accum.valueChanged.connect(self._schedule_settings_save)
        self.block_wheelEvent(self.sp_accum)
        
        self.sp_seqlen = QSpinBox(); self.sp_seqlen.setRange(256, 4096); self.sp_seqlen.setSingleStep(128)
        self.sp_seqlen.setValue(self.config.get("t4_max_seq_len", 1024))
        self.sp_seqlen.valueChanged.connect(lambda v: self.config.set("t4_max_seq_len", v))
        self.sp_seqlen.valueChanged.connect(self._schedule_settings_save)
        self.block_wheelEvent(self.sp_seqlen)

        self.sp_lora_r = QSpinBox(); self.sp_lora_r.setRange(4, 128); self.sp_lora_r.setValue(self.config.get("t4_lora_r", 16))
        self.sp_lora_r.valueChanged.connect(lambda v: self.config.set("t4_lora_r", v))
        self.sp_lora_r.valueChanged.connect(self._schedule_settings_save)
        self.block_wheelEvent(self.sp_lora_r)
        
        self.sp_lora_a = QSpinBox(); self.sp_lora_a.setRange(8, 256); self.sp_lora_a.setValue(self.config.get("t4_lora_alpha", 32))
        self.sp_lora_a.valueChanged.connect(lambda v: self.config.set("t4_lora_alpha", v))
        self.sp_lora_a.valueChanged.connect(self._schedule_settings_save)
        self.block_wheelEvent(self.sp_lora_a)

        self.sp_lora_dropout = QDoubleSpinBox()
        self.sp_lora_dropout.setRange(0.0, 0.5)
        self.sp_lora_dropout.setSingleStep(0.01)
        self.sp_lora_dropout.setDecimals(2)
        self.sp_lora_dropout.setValue(float(self.config.get("t4_lora_dropout", 0.05)))
        self.sp_lora_dropout.valueChanged.connect(lambda v: self.config.set("t4_lora_dropout", v))
        self.sp_lora_dropout.valueChanged.connect(self._schedule_settings_save)
        self.block_wheelEvent(self.sp_lora_dropout)

        grid_hp.addWidget(QLabel(tr("學習率 (LR):")), 0, 0); grid_hp.addWidget(self.edit_lr, 0, 1)
        grid_hp.addWidget(QLabel(tr("訓練輪數 (Epochs):")), 0, 2); grid_hp.addWidget(self.sp_epochs, 0, 3)
        grid_hp.addWidget(QLabel(tr("批次大小 (Batch Size):")), 1, 0); grid_hp.addWidget(self.sp_batch, 1, 1)
        grid_hp.addWidget(QLabel(tr("梯度累積 (Grad Accum):")), 1, 2); grid_hp.addWidget(self.sp_accum, 1, 3)
        grid_hp.addWidget(QLabel(tr("最大序列長度 (Max Seq):")), 2, 0); grid_hp.addWidget(self.sp_seqlen, 2, 1)
        grid_hp.addWidget(QLabel(tr("LoRA Rank (r):")), 3, 0); grid_hp.addWidget(self.sp_lora_r, 3, 1)
        grid_hp.addWidget(QLabel(tr("LoRA Alpha (α):")), 3, 2); grid_hp.addWidget(self.sp_lora_a, 3, 3)
        grid_hp.addWidget(QLabel(tr("LoRA Dropout:")), 4, 0); grid_hp.addWidget(self.sp_lora_dropout, 4, 1)
        self.layout.addWidget(grp_hp)

        # ==========================================
        # 區塊四：即時訓練儀表板與狀態監控
        # ==========================================
        grp_dash = QGroupBox(tr("即時訓練儀表板"))
        v_dash = QVBoxLayout(grp_dash)
        
        self.lbl_stats = QLabel(tr("狀態：等待訓練啟動..."))
        self.lbl_stats.setStyleSheet("font-size: 15px; font-weight: bold; color: #EBEBEC;")
        
        self.lbl_vram = QLabel(tr("VRAM 佔用：尚未偵測"))
        self.lbl_vram.setStyleSheet("font-size: 14px; font-weight: bold; color: #2CC985;")
        self.lbl_vram.setAlignment(Qt.AlignmentFlag.AlignRight)
        
        h_dash_info = QHBoxLayout()
        h_dash_info.addWidget(self.lbl_stats); h_dash_info.addWidget(self.lbl_vram)
        v_dash.addLayout(h_dash_info)

        self.pbar_train = QProgressBar()
        self.pbar_train.setRange(0, 100)
        self.pbar_train.setValue(0)
        v_dash.addWidget(self.pbar_train)
        self.layout.addWidget(grp_dash)

        # ==========================================
        # 區塊五：操作流水線與日誌
        # ==========================================
        h_actions = QHBoxLayout()
        self.btn_train = QPushButton(tr("🚀 開始 SLM 模型微調"))
        self.btn_train.setStyleSheet("color: #4AA4FF; font-weight: bold; font-size: 15px; padding: 10px;")
        self.btn_train.clicked.connect(self.run_training)
        
        self.btn_stop = QPushButton(tr("⏹ 優雅中斷並保存權重"))
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("color: #D83C3C; font-weight: bold; font-size: 14px; padding: 10px;")
        self.btn_stop.clicked.connect(self.stop_training)
        
        self.btn_export = QPushButton(tr("📤 匯出訓練日誌"))
        self.btn_export.clicked.connect(lambda dummy_val: self.export_log_from_widget(self.log_area, "training_log"))
        
        h_actions.addWidget(self.btn_train, stretch=3)
        h_actions.addWidget(self.btn_stop, stretch=2)
        h_actions.addWidget(self.btn_export, stretch=1)
        self.layout.addLayout(h_actions)

        self.log_area = QPlainTextEdit()
        self.log_area.setReadOnly(True)
        self.log_area.setMaximumBlockCount(1500)
        self.prevent_scroll_propagation(self.log_area)
        self.layout.addWidget(self.log_area)
        
        # 儲存需互斥鎖定的控制項清單
        self.lockable_widgets = [
            self.btn_train, self.btn_export, self.cb_model_id, self.edit_custom_path, self.edit_out_dir,
            self.chk_resume, self.edit_resume_checkpoint,
            self.cb_quant, self.cb_prec, self.cb_optim, self.sp_workers, self.chk_grad_chk,
            self.edit_lr, self.sp_epochs, self.sp_batch, self.sp_accum, self.sp_seqlen, self.sp_lora_r, self.sp_lora_a, self.sp_lora_dropout
        ]
        if rocm_device_node:
            self.lockable_widgets.remove(self.sp_workers)
            self._schedule_settings_save()

    def _schedule_settings_save(self, *_args):
        """Debounce config writes while a training setting is being edited."""
        self._settings_save_timer.start()

    def _save_training_settings_now(self):
        """Persist the current form before dispatching a training worker."""
        self._settings_save_timer.stop()
        self.config.save()

    def _suggest_latest_resume_checkpoint(self, *_args):
        """Prefill the newest valid checkpoint without enabling resume implicitly."""
        if self.edit_resume_checkpoint.text().strip():
            return
        latest = find_latest_resume_checkpoint(self.edit_out_dir.text().strip())
        if latest:
            self.edit_resume_checkpoint.setText(latest["path"])

    def stop_training(self):
        self.log_area.appendPlainText(tr("使用者請求中斷，正在向背景發送煞車訊號並準備保存權重..."))
        self.btn_stop.setEnabled(False)
        self._is_user_aborted = True
        self.lbl_stats.setText(tr("狀態：正在優雅退場中..."))
        if getattr(self, "current_worker", None) and hasattr(self.current_worker, 'request_stop'):
            self.current_worker.request_stop(grace_ms=30000)

    def handle_custom_event(self, evt_name, data):
        if evt_name == "TRAIN_STEP":
            step = data.get("step", 0)
            total = data.get("total_steps", 0)
            loss = data.get("loss", 0.0)
            lr = data.get("lr", 0.0)
            epoch = data.get("epoch", 0.0)
            v_used = data.get("vram_used", 0.0)
            v_total = data.get("vram_total", 16.0)
            
            # 更新進度條
            if total > 0:
                self.pbar_train.setMaximum(total)
                self.pbar_train.setValue(step)
            
            # 更新數值儀表
            self.lbl_stats.setText(tr("輪數: {ep} | 步數: {s}/{ts} | Loss: {loss} | 學習率: {lr}").format(
                ep=epoch, s=step, ts=total, loss=loss, lr=f"{lr:.2e}"
            ))
            
            # 動態 VRAM 警示色
            v_ratio = v_used / max(0.1, v_total)
            v_color = "#D83C3C" if v_ratio > 0.85 else "#E0C030" if v_ratio > 0.65 else "#2CC985"
            self.lbl_vram.setText(tr("VRAM 佔用: {u} GB / {t} GB").format(u=v_used, t=v_total))
            self.lbl_vram.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {v_color};")

    def run_training(self):
        # Commit any partially typed spin-box value before building the worker payload.
        for spin in (
            self.sp_epochs, self.sp_batch, self.sp_accum, self.sp_seqlen,
            self.sp_lora_r, self.sp_lora_a,
        ):
            spin.interpretText()

        # 1. 取得並驗證輸入
        is_custom = self._is_custom_model_selected()
        raw_model_id = self.edit_custom_path.text() if is_custom else self.cb_model_id.currentText().strip()
        model_id = core_utils.clean_model_ref(raw_model_id)
        out_dir = self.app.engine.clean_path(self.edit_out_dir.text())
        dataset_dir = self.app.engine.clean_path(self.config.get("dataset_output_dir", ""))
        
        if not model_id: return QMessageBox.warning(self, tr("警告"), tr("請選擇或輸入有效的模型路徑！"))
        if not out_dir: return QMessageBox.warning(self, tr("警告"), tr("請設定微調權重儲存目錄！"))
        if not dataset_dir: return QMessageBox.warning(self, tr("警告"), tr("找不到資料集目錄，請先確認分頁 3 的設定。"))
            
        dataset_session_dir = os.path.join(dataset_dir, "active_session")
        if not os.path.exists(os.path.join(dataset_session_dir, "train.jsonl")) or not os.path.exists(os.path.join(dataset_session_dir, "val.jsonl")):
            return QMessageBox.warning(self, tr("警告"), tr("找不到編譯好的訓練集或驗證集 (train.jsonl / val.jsonl)！\n請先至分頁 3 執行「編譯訓練集」步驟。"))

        resume_checkpoint = None
        if self.chk_resume.isChecked():
            try:
                resume_checkpoint = validate_resume_checkpoint(self.edit_resume_checkpoint.text())["path"]
            except ValueError as exc:
                return QMessageBox.warning(self, tr("續訓 checkpoint 無效"), str(exc))

        try:
            lr_val = float(self.edit_lr.text().strip())
            if not math.isfinite(lr_val) or lr_val <= 0:
                raise ValueError
        except ValueError:
            return QMessageBox.warning(self, tr("警告"), tr("學習率格式錯誤，請輸入大於 0 的有效數字 (例如 2e-4)。"))

        payload = {
            "model_id": model_id,
            "output_dir": out_dir,
            "dataset_dir": dataset_session_dir,
            "quantization": self.cb_quant.currentData(),
            "precision": self.cb_prec.currentData(),
            "optimizer": self.cb_optim.currentText(),
            "dataloader_workers": self.sp_workers.value(),
            "gradient_checkpointing": self.chk_grad_chk.isChecked(),
            "learning_rate": lr_val,
            "epochs": self.sp_epochs.value(),
            "batch_size": self.sp_batch.value(),
            "grad_accum": self.sp_accum.value(),
            "max_seq_len": self.sp_seqlen.value(),
            "lora_r": self.sp_lora_r.value(),
            "lora_alpha": self.sp_lora_a.value(),
            "lora_dropout": self.sp_lora_dropout.value(),
            "resume_from_checkpoint": resume_checkpoint,
            "ui_language": self.config.get("ui_language", "zh-tw")
        }

        self._save_training_settings_now()

        self._is_user_aborted = False
        self.btn_stop.setEnabled(True)
        self.pbar_train.setValue(0)
        self.lbl_stats.setStyleSheet("font-size: 15px; font-weight: bold; color: #EBEBEC;")
        self.lbl_stats.setText(tr("狀態：正在啟動深度學習訓練引擎..."))
        self.log_area.appendPlainText(tr("🚀 準備發送訓練參數至背景工作站..."))
        
        cmd = self.app.engine.build_worker_command("TRAINING_TASK")
        
        def finish_msg_handler(s, d, dummy_i):
            if getattr(self, "_is_user_aborted", False):
                self._is_user_aborted = False
                if s:
                    self.lbl_stats.setStyleSheet("font-size: 15px; font-weight: bold; color: #4AA4FF;")
                    self.lbl_stats.setText(tr("狀態：微調訓練已安全中斷。"))
                    QMessageBox.information(self, tr("作業中斷"), str(d) if d else tr("微調訓練已由使用者安全中斷。"))
                else:
                    self.lbl_stats.setStyleSheet("font-size: 15px; font-weight: bold; color: #D83C3C;")
                    self.lbl_stats.setText(tr("狀態：微調訓練已被強制終止。"))
                    QMessageBox.warning(self, tr("作業中斷"), tr("微調訓練已被強制終止，未完成之權重可能未保存。\n{err}").format(err=str(d)))
                return ""
            if s:
                self.lbl_stats.setStyleSheet("font-size: 15px; font-weight: bold; color: #2CC985;")
                self.lbl_stats.setText(tr("狀態：微調訓練順利完成！"))
                return str(d) if d else tr("🎉 微調訓練順利完成！")
            self.lbl_stats.setStyleSheet("font-size: 15px; font-weight: bold; color: #D83C3C;")
            self.lbl_stats.setText(tr("狀態：微調訓練發生錯誤已停止。"))
            return str(d)

        self.current_worker = self.app.execute_task(
            self.lockable_widgets, tr("執行模型微調中"), cmd, args=payload,
            succ_msg_cb=finish_msg_handler,
            callbacks={
                "log": self.log_area.appendPlainText,
                "finished": lambda s, m: [self.btn_stop.setEnabled(False), setattr(self, 'current_worker', None)],
                "custom": self.handle_custom_event
            }
        )
        if not self.current_worker:
            self.btn_stop.setEnabled(False)
