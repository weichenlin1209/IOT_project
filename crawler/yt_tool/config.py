"""Qt-aware configuration facade for the desktop application."""

import json
import os
import threading
import time

from .config_defaults import DEFAULT_TABS
from .i18n import UI_LANG_DICT
from .paths import CONFIG_FILE, DATA_DIR, ESSENTIAL_DIR, SOFTWARE_DIR


_QT_SIGNALS_CLS = None


def _create_qt_signals():
    global _QT_SIGNALS_CLS
    if _QT_SIGNALS_CLS is None:
        from PySide6.QtCore import QObject, Signal

        class ConfigSignals(QObject):
            sync_root_dir = Signal(str)
            sync_crawler_out = Signal(str)
            sync_dataset_out = Signal(str)
            theme_changed = Signal()
            bg_changed = Signal()
            language_changed = Signal(str)
            append_log = Signal(str)
            sidebar_update_requested = Signal()
            send_queue_to_crawler = Signal(list)
            sync_queue_item_status = Signal(str, str)
            sync_duration_filter = Signal(int, int)
            sync_models_out = Signal(str)
            sync_inference_model = Signal(str)
            sync_eval_model = Signal(str)

        _QT_SIGNALS_CLS = ConfigSignals
    return _QT_SIGNALS_CLS()


class ConfigManager:
    def __init__(self, signals=None):
        self.data = self._get_default()
        self.signals = signals if signals is not None else _create_qt_signals()
        self._save_lock = threading.RLock() # 使用可重入鎖防死結
        
        # 🛡️ 擴充跨分頁同步群組 (加入未來實用的對照鍵值)
        self.group_root = ["root_workspace", "t1_root_dir", "t2_root_dir", "t3_root_dir", "t4_root_dir"]
        self.group_crawler_out = ["crawler_output_dir", "t2_out_dir"]
        self.group_dataset_out = ["dataset_output_dir", "t3_out_dir"]
        self.group_models_out = ["t4_output_dir", "t5_model_path", "t7_model_path"]
        
        self.ensure_directories()
        self.load()

    def ensure_directories(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        os.makedirs(os.path.join(ESSENTIAL_DIR, "Languages"), exist_ok=True)
        os.makedirs(os.path.join(ESSENTIAL_DIR, "Templates"), exist_ok=True)
        os.makedirs(os.path.join(ESSENTIAL_DIR, "Binaries"), exist_ok=True)
        os.makedirs(os.path.join(ESSENTIAL_DIR, "Temp"), exist_ok=True)

    def _atomic_write_json(self, data_dict):
        """🛡️ 原子化寫入：加入重試機制與安全退回防線"""
        with self._save_lock:
            tmp_file = f"{CONFIG_FILE}.tmp"
            try:
                with open(tmp_file, "w", encoding="utf-8") as f:
                    json.dump(data_dict, f, ensure_ascii=False, indent=4)
                
                success = False
                for dummy_retry in range(3):
                    try:
                        os.replace(tmp_file, CONFIG_FILE)
                        success = True
                        break
                    except Exception:
                        time.sleep(0.1)
                        
                if not success:
                    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                        json.dump(data_dict, f, ensure_ascii=False, indent=4)
                    try: os.remove(tmp_file)
                    except Exception: pass
            except Exception: pass

    def _get_default(self):
        return {
            "ui_language": "zh-tw", "ui_theme_color": "#2CC985", "ui_bg_color": "#1C1C1C", 
            "ui_text_color": "#EBEBEC", "ui_widget_bg_color": "#2B2B2B", "ui_border_color": "#444444",
            "bg_image": "", "bg_opacity": 1.0, "bg_brightness": 0.5, "bg_anchor": "center",
            "font_family": "", "sync_paths": True, "auto_switch_tab": False,
            "tab_order": [t["id"] for t in DEFAULT_TABS],
            "tab_names": {t["id"]: t["name"] for t in DEFAULT_TABS},
            "root_workspace": "", "crawler_output_dir": "", "dataset_output_dir": "",
            "t1_root_dir": "", "t2_root_dir": "", "t3_root_dir": "", "t4_root_dir": "",
            "max_threads": "Auto",
            "filter_min_len": 5, "filter_max_len": 60, "filter_keep_unknown": False,
            "sleep_min": 12, "sleep_max": 25,
            "t2_exclude_live": True, "t2_strict_en": True,
            "t2_batch_count": 10, "t2_cool_down_sec": 120,
            "t3_window_size": 60, "t3_stride": 15, 
            "t3_ratio_pos": 1, "t3_ratio_neg": 1, "t3_noise_filter": True,
            "t3_compile_mode": "MODE_FULL", "t3_train_ratio": 90,
            "t4_model_id": "meta-llama/Llama-3.2-3B-Instruct",
            "t4_custom_model_path": "",
            "t4_output_dir": "",
            "t4_quantization": "4-bit (QLoRA - 最省 VRAM)",
            "t4_precision": "bfloat16",
            "t4_optimizer": "paged_adamw_8bit",
            "t4_dataloader_workers": 0 if os.name == "nt" else 4,
            "t4_gradient_checkpointing": True,
            "t4_learning_rate": "2e-4",
            "t4_epochs": 3,
            "t4_batch_size": 2,
            "t4_grad_accum": 4,
            "t4_max_seq_len": 1024,
            "t4_lora_r": 16,
            "t4_lora_alpha": 32,
            "t4_lora_dropout": 0.05,
            "t5_model_path": "", "t5_window_size": 60, "t5_stride": 15, 
            "t5_min_interval": 10, "t5_use_mock": True,
            "t5_quantization": "4-bit (QLoRA - 最省 VRAM)",
            "t5_precision": "bfloat16",
            "t5_base_model_override": "",
            "t7_test_dir": "",
            "t7_use_leakage_guard": True,
            "t7_model_path": "",
            "t7_compare_baseline": False,
            "t7_baseline_model": "meta-llama/Llama-3.2-3B-Instruct",
            "t7_include_dataset_stats": True,
            "t7_out_dir": "",
            "t7_quantization": "4-bit (QLoRA - 最省 VRAM)",
            "t7_precision": "bfloat16",
            "t7_window_size": 60,
            "t7_stride": 15,
            "t7_min_interval": 10,
            "t7_theme": "dark",
            "t7_lang": "zh-tw",
        }

    def load(self):
        changed_paths = False
        if os.path.exists(CONFIG_FILE):
            try:
                # 🛡️ 檔案大小為 0 時視同損壞，交給 except 處理
                if os.path.getsize(CONFIG_FILE) == 0:
                    raise ValueError("Config file is empty.")
                    
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    self.data.update(json.load(f))
                    # 舊設定自動補齊新分頁
                    default_ids = [t["id"] for t in DEFAULT_TABS]
                    saved_ids = self.data.get("tab_order", [])
                    missing_ids = [tid for tid in default_ids if tid not in saved_ids]
                    for tid in missing_ids:
                        if "t6_settings" in saved_ids: saved_ids.insert(saved_ids.index("t6_settings"), tid)
                        else: saved_ids.append(tid)
                    self.data["tab_order"] = saved_ids
                    changed_paths = self._migrate_workspace_paths() or changed_paths
            except Exception:
                # 🛡️ 檔案損毀自癒：將壞檔備份，並把記憶體內的預設值強制寫入
                try:
                    os.replace(CONFIG_FILE, f"{CONFIG_FILE}.corrupted")
                except Exception: pass
                self.save()
        else:
            self.save()

        if changed_paths:
            self.save()
        
        ui_lang = str(self.data.get("ui_language", "zh-tw")).strip().lower()
        if ui_lang == "en-us":
            UI_LANG_DICT.update({
                "狀態：等待指令...": "Status: Waiting for commands...",
                "完成": "Done", "錯誤": "Error", "警告": "Warning",
                "任務成功結束": "Task completed successfully",
                "使用者請求中止，正在結束處理程序...": "User requested termination, stopping process..."
            })
            
        lang_file = os.path.join(ESSENTIAL_DIR, "Languages", f"{ui_lang}.json")
        if os.path.exists(lang_file):
            try:
                with open(lang_file, "r", encoding="utf-8") as lf:
                    custom_dict = json.load(lf)
                    if isinstance(custom_dict, dict):
                        UI_LANG_DICT.update(custom_dict)
            except Exception: pass

    def _migrate_workspace_paths(self):
        """Move settings that pointed at the old root YTDownload into data/."""
        old_root = os.path.normcase(os.path.normpath(str(SOFTWARE_DIR.parent / "YTDownload")))
        new_root = str(DATA_DIR / "YTDownload")
        changed = False
        path_keys = (
            "root_workspace", "t1_root_dir", "t2_root_dir", "t3_root_dir", "t4_root_dir",
            "crawler_output_dir", "dataset_output_dir", "t2_out_dir", "t3_out_dir",
            "t4_output_dir", "t5_model_path",
        )
        for key in path_keys:
            value = self.data.get(key)
            if not isinstance(value, str) or not value:
                continue
            normalized = os.path.normcase(os.path.normpath(value))
            if normalized == old_root:
                self.data[key] = new_root
                changed = True
            elif normalized.startswith(old_root + os.sep):
                suffix = os.path.relpath(value, str(SOFTWARE_DIR.parent / "YTDownload"))
                self.data[key] = os.path.join(new_root, suffix)
                changed = True
        return changed

    def save_single_key(self, key, value):
        """🛡️ 實作全範圍 RLock，防止多執行緒讀寫產生檔案死鎖"""
        with self._save_lock:
            self.data[key] = value
            disk_data = self.data.copy()
            if os.path.exists(CONFIG_FILE) and os.path.getsize(CONFIG_FILE) > 0:
                try:
                    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                        disk_data = json.load(f)
                except Exception: pass
                
            disk_data[key] = value
            self._atomic_write_json(disk_data)

    def save(self):
        save_data = self.data.copy()
        # 🛡️ 動態清除不應寫入硬碟的非持久化記憶體鍵值，防止 JSON 設定檔無限膨脹
        keys_to_remove = ["t1_queue_list", "t2_extraction_list", "t3_temp_log", "t5_infer_temp"]
        for k in keys_to_remove:
            save_data.pop(k, None)
        self._atomic_write_json(save_data)

    def get(self, key, default=None):
        return self.data.get(key, default)
        
    def set(self, key, value):
        if self.data.get(key) == value: return
        self.data[key] = value
        
        # 🛡️ 智慧時長過濾連動：只要修改，立即廣播給所有分頁
        if key in ("filter_min_len", "filter_max_len"):
            self.signals.sync_duration_filter.emit(
                self.data.get("filter_min_len", 5),
                self.data.get("filter_max_len", 60)
            )
            
        # 🛡️ 智慧路徑連動：若開啟同步，修改時觸發廣播
        if self.data.get("sync_paths", True):
            if key in self.group_root:
                for k in self.group_root: self.data[k] = value
                self.signals.sync_root_dir.emit(value)
                
                # 🛡️ 自動推導下游目錄 (安全檢查避免覆蓋使用者手動填寫的客製路徑)
                if value:
                    current_crawler = self.data.get("crawler_output_dir", "")
                    if not current_crawler or os.path.basename(current_crawler) == "Datasets_Raw":
                        new_crawler = os.path.join(value, "Datasets_Raw")
                        for k in self.group_crawler_out: self.data[k] = new_crawler
                        self.signals.sync_crawler_out.emit(new_crawler)

                    current_dataset = self.data.get("dataset_output_dir", "")
                    if not current_dataset or os.path.basename(current_dataset) == "Datasets_Processed":
                        new_dataset = os.path.join(value, "Datasets_Processed")
                        for k in self.group_dataset_out: self.data[k] = new_dataset
                        self.signals.sync_dataset_out.emit(new_dataset)

                    new_models = os.path.join(value, "Trained_Models", "Checkpoints")
                    current_models = self.data.get("t4_output_dir", "")
                    if not current_models or os.path.basename(os.path.dirname(os.path.normpath(current_models))) == "Trained_Models":
                        self.data["t4_output_dir"] = new_models
                        self.signals.sync_models_out.emit(new_models)

                    current_t5 = self.data.get("t5_model_path", "")
                    if not current_t5 or os.path.basename(os.path.dirname(os.path.normpath(current_t5))) == "Trained_Models":
                        self.data["t5_model_path"] = new_models
                        self.signals.sync_inference_model.emit(new_models)

                    current_t7 = self.data.get("t7_model_path", "")
                    if not current_t7 or os.path.basename(os.path.dirname(os.path.normpath(current_t7))) == "Trained_Models":
                        self.data["t7_model_path"] = new_models
                        self.signals.sync_eval_model.emit(new_models)

            elif key in self.group_crawler_out:
                for k in self.group_crawler_out: self.data[k] = value
                self.signals.sync_crawler_out.emit(value)
            elif key in self.group_dataset_out:
                for k in self.group_dataset_out: self.data[k] = value
                self.signals.sync_dataset_out.emit(value)
            elif key == "t4_output_dir":
                for k in self.group_models_out: self.data[k] = value
                self.signals.sync_models_out.emit(value)
                self.signals.sync_inference_model.emit(value)
                self.signals.sync_eval_model.emit(value)

        # 🛡️ 智慧多語系熱更新
        if key == "ui_language":
            ui_lang = str(value).strip().lower()
            lang_file = os.path.join(ESSENTIAL_DIR, "Languages", f"{ui_lang}.json")
            if os.path.exists(lang_file):
                try:
                    with open(lang_file, "r", encoding="utf-8") as lf:
                        custom_dict = json.load(lf)
                        if isinstance(custom_dict, dict):
                            UI_LANG_DICT.update(custom_dict)
                except Exception: pass
            self.signals.language_changed.emit(ui_lang)
