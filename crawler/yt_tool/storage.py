"""JSON-backed persistence managers used by crawler and queue workflows."""

import json
import os
import threading

from .paths import SOFTWARE_DIR


class HistoryManager:
    """歷史紀錄防護總管：負責 crawl_history.json 的原子化讀寫"""
    HISTORY_FILE = str(SOFTWARE_DIR / "crawl_history.json")
    _lock = threading.RLock()

    @classmethod
    def clear_history(cls):
        """🛡️ 歷史紀錄模組化刪除方法"""
        with cls._lock:
            if os.path.exists(cls.HISTORY_FILE):
                try: os.remove(cls.HISTORY_FILE)
                except Exception: pass

    @classmethod
    def load_history(cls):
        with cls._lock: # 🛡️ 全域讀取鎖定防衝突
            if not os.path.exists(cls.HISTORY_FILE): return {}
            try:
                with open(cls.HISTORY_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception: return {}

    @classmethod
    def get_history_count(cls):
        with cls._lock:
            if not os.path.exists(cls.HISTORY_FILE): return 0
            try:
                with open(cls.HISTORY_FILE, "r", encoding="utf-8") as f:
                    return len(json.load(f))
            except Exception: return 0

    @classmethod
    def save_history(cls, data_dict):
        import time
        with cls._lock:
            tmp_file = f"{cls.HISTORY_FILE}.tmp"
            try:
                with open(tmp_file, "w", encoding="utf-8") as f:
                    json.dump(data_dict, f, ensure_ascii=False, indent=4)
                
                success = False
                for dummy_retry in range(3):
                    try:
                        os.replace(tmp_file, cls.HISTORY_FILE)
                        success = True
                        break
                    except Exception:
                        time.sleep(0.1)
                        
                if not success:
                    with open(cls.HISTORY_FILE, "w", encoding="utf-8") as f:
                        json.dump(data_dict, f, ensure_ascii=False, indent=4)
                    try: os.remove(tmp_file)
                    except Exception: pass
            except Exception: pass

    @classmethod
    def record_status(cls, video_id, status, reason=""):
        """🛡️ 增量原子化寫入，支援多種狀態標記 (SUCCESS / SKIPPED_...)"""
        import time
        with cls._lock:
            current_history = cls.load_history()
            current_history[video_id] = {"status": status, "timestamp": time.time(), "reason": reason}
            cls.save_history(current_history)

    @classmethod
    def is_record_success(cls, record):
        """✨ 歷史紀錄綱要全相容相容層 (Legacy Schema Polyfill，零硬碟 I/O)"""
        if isinstance(record, dict):
            status = record.get("status")
            if status == "SUCCESS": return True
            # 🛡️ 容錯舊版無 status 字典，只要有時間戳且未被標為失敗即視為成功
            if "timestamp" in record and status != "ERROR" and "reason" not in record: return True
            return False
        if isinstance(record, (int, float)) and record > 0: return True
        if isinstance(record, bool) and record is True: return True
        if isinstance(record, str) and ("SUCCESS" in record.upper() or "完成" in record): return True
        return False


class QueueStateManager:
    """佇列狀態持久化總管：負責 current_queue.json 的原子化讀寫"""
    QUEUE_FILE = str(SOFTWARE_DIR / "current_queue.json")
    _lock = threading.RLock()

    @classmethod
    def load_queue(cls):
        with cls._lock:
            if not os.path.exists(cls.QUEUE_FILE): return []
            try:
                with open(cls.QUEUE_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception: return []

    @classmethod
    def save_queue(cls, queue_list):
        import time
        with cls._lock:
            tmp_file = f"{cls.QUEUE_FILE}.tmp"
            try:
                with open(tmp_file, "w", encoding="utf-8") as f:
                    json.dump(queue_list, f, ensure_ascii=False, indent=4)
                success = False
                for dummy_retry in range(3):
                    try:
                        os.replace(tmp_file, cls.QUEUE_FILE)
                        success = True
                        break
                    except Exception:
                        time.sleep(0.1)
                if not success:
                    with open(cls.QUEUE_FILE, "w", encoding="utf-8") as f:
                        json.dump(queue_list, f, ensure_ascii=False, indent=4)
                    try: os.remove(tmp_file)
                    except Exception: pass
            except Exception: pass


class ChannelHistoryManager:
    """模組二：頻道級歷史紀錄防護總管 (負責 channel_history.json 原子化讀寫)"""
    HISTORY_FILE = str(SOFTWARE_DIR / "channel_history.json")
    _lock = threading.RLock()

    @classmethod
    def clear_history(cls):
        """🛡️ 歷史紀錄模組化刪除方法"""
        with cls._lock:
            if os.path.exists(cls.HISTORY_FILE):
                try: os.remove(cls.HISTORY_FILE)
                except Exception: pass

    @classmethod
    def load_history(cls):
        with cls._lock:
            if not os.path.exists(cls.HISTORY_FILE): return {}
            try:
                with open(cls.HISTORY_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception: return {}

    @classmethod
    def save_history(cls, data_dict):
        import time
        with cls._lock:
            tmp_file = f"{cls.HISTORY_FILE}.tmp"
            try:
                with open(tmp_file, "w", encoding="utf-8") as f:
                    json.dump(data_dict, f, ensure_ascii=False, indent=4)
                success = False
                for dummy_retry in range(3):
                    try:
                        os.replace(tmp_file, cls.HISTORY_FILE)
                        success = True
                        break
                    except Exception:
                        time.sleep(0.1)
                if not success:
                    with open(cls.HISTORY_FILE, "w", encoding="utf-8") as f:
                        json.dump(data_dict, f, ensure_ascii=False, indent=4)
                    try: os.remove(tmp_file)
                    except Exception: pass
            except Exception: pass

    @classmethod
    def record_resolved(cls, url):
        import time
        with cls._lock:
            history = cls.load_history()
            history[url] = {"status": "RESOLVED", "timestamp": time.time()}
            cls.save_history(history)
