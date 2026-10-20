"""
================================================================================
ChapterSlm (YT 語意資料採集與 SLM 微調終端)
================================================================================
"""

import os
import sys
import json
import time
import argparse
import subprocess
import textwrap
import shutil
import multiprocessing
from traceback import format_exc

# =========================================================================
# 第零區：精確 CLI 參數路由器 (環境防護與多角色派發)
# =========================================================================
import threading
import queue

# =========================================================================
# 第一區：設定總管與跨分頁通訊網 (ConfigManager & DEFAULT_TABS)
# =========================================================================
CONFIG_FILE = "yt_tool_config.json"
ESSENTIAL_DIR = "YT_Tool_Essential"
UI_LANG_DICT = {}

DEFAULT_TABS = [
    {"id": "t0_guide", "name": "0. 新手指南與操作旅程"},
    {"id": "t1_queue", "name": "1. 來源解析與任務佇列"},
    {"id": "t2_crawler", "name": "2. 智慧篩選與慢速採集"},
    {"id": "t3_dataset", "name": "3. 資料清洗與微調集建構"},
    {"id": "t4_training", "name": "4. SLM 模型微調工坊"},
    {"id": "t5_inference", "name": "5. 語意分段與推論終端"},
    {"id": "t6_settings", "name": "6. 系統設定與外觀"}
]

def tr(text):
    """多語系翻譯引擎：預設回傳原文，若有字典對應則替換"""
    return UI_LANG_DICT.get(text, text)

def _init_worker(lang_dict):
    """供 multiprocessing 等子處理程序啟動時注入語系字典"""
    global UI_LANG_DICT
    UI_LANG_DICT.update(lang_dict)

# =========================================================================
# 第二區：純粹運算核心 (YTEngine - 靜態方法與 NDJSON 封裝)
# =========================================================================
class HistoryManager:
    """歷史紀錄防護總管：負責 crawl_history.json 的原子化讀寫"""
    HISTORY_FILE = "crawl_history.json"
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
    QUEUE_FILE = "current_queue.json"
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
    HISTORY_FILE = "channel_history.json"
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

class YTEngine:

    @staticmethod
    def canonicalize_url(url, force_videos=True):
        """模組一：網址正規化與剪枝器 (精確分流，絕不誤殺單一影片與清單)"""
        import urllib.parse
        url = url.strip()
        if "://" not in url: url = "https://" + url # 無協定網址補全
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        
        # 🛡️ 分流一：單一影片 (包含短網址 youtu.be)
        if parsed.netloc.endswith("youtu.be") or parsed.path.startswith("/watch"):
            vid = qs.get("v", [None])[0]
            if not vid and parsed.netloc.endswith("youtu.be"):
                vid = parsed.path.lstrip('/')
            if vid: 
                return f"https://www.youtube.com/watch?v={vid}"
                
        # 🛡️ 分流二：播放清單
        if parsed.path.startswith("/playlist") and "list" in qs:
            pid = qs.get("list", [None])[0]
            if pid: 
                return f"https://www.youtube.com/playlist?list={pid}"
        
        # 🛡️ 分流三：頻道網址 (僅在此套用 /videos 強制校正)
        if force_videos and parsed.netloc.endswith("youtube.com") and any(parsed.path.startswith(prefix) for prefix in ["/@", "/channel/", "/c/", "/user/"]):
            path_parts = [p for p in parsed.path.split('/') if p]
            if len(path_parts) > 0:
                base_path = f"/{path_parts[0]}"
                if path_parts[0] in ["channel", "c", "user"] and len(path_parts) > 1:
                    base_path = f"/{path_parts[0]}/{path_parts[1]}"
                return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, f"{base_path}/videos", "", "", ""))
                
        # 預設：去除所有 query 參數的乾淨網址
        return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))

    @staticmethod
    def clean_path(path_str):
        """🛡️ 原汁原味的極致淨化：徹底剝除引號並規範化路徑"""
        raw_text = str(path_str).strip(' "\'')
        if not raw_text: return ""
        return os.path.normpath(raw_text)

    @staticmethod
    def is_subpath(child_path, parent_path):
        """🛡️ 實體路徑結界判定：精準化解磁碟機根目錄帶來的邊界越權風險"""
        if not child_path or not parent_path: return False
        try:
            c_real = os.path.normcase(os.path.realpath(str(child_path))).rstrip(os.sep)
            p_real = os.path.normcase(os.path.realpath(str(parent_path))).rstrip(os.sep)
            if c_real == p_real: return True
            if c_real.startswith(p_real + os.sep): return True
            return False
        except Exception:
            return False

    @staticmethod
    def resolve_path(base_path, input_path):
        clean_input = YTEngine.clean_path(input_path)
        return clean_input if os.path.isabs(clean_input) else os.path.join(base_path, clean_input)

    @staticmethod
    def parse_workers(cfg_val):
        total = os.cpu_count() or 2
        if str(cfg_val).lower() == "auto" or not str(cfg_val).strip().isdigit():
            return max(1, total - 1) if total <= 4 else (total - 2 if total <= 8 else max(4, total - 4))
        return max(1, int(cfg_val))

    @staticmethod
    def get_optimal_workers(cfg_val="Auto"): return YTEngine.parse_workers(cfg_val)
    
    @staticmethod
    def get_heavy_task_workers(cfg_val="Auto"): return YTEngine.parse_workers(cfg_val)

    @staticmethod
    def safe_copy_file(src_path, dst_path):
        tmp_path = f"{dst_path}.tmp"
        shutil.copy2(src_path, tmp_path)
        os.replace(tmp_path, dst_path)
        
    @staticmethod
    def safe_write_bytes(dst_path, byte_data):
        tmp_path = f"{dst_path}.tmp"
        with open(tmp_path, "wb") as f: f.write(byte_data)
        os.replace(tmp_path, dst_path)

    @staticmethod
    def parse_ndjson_line(line_str):
        try: return json.loads(line_str.strip())
        except Exception: return {"event": "UNKNOWN", "data": line_str.strip()}

    @staticmethod
    def build_worker_command(task_type, payload_file=""):
        import sys, os
        
        # 🛡️ 跨平台啟動識別：直接檢查是否為純腳本環境
        is_frozen = getattr(sys, "frozen", False) or ("__compiled__" in globals())
        
        if not is_frozen:
            cmd = [sys.executable, "-u", os.path.abspath(__file__), "--worker-mode", "--task-type", task_type]
        else:
            cmd = [sys.executable, "--worker-mode", "--task-type", task_type]
            
        if payload_file: cmd.extend(["--payload-file", payload_file])
        return cmd

    @staticmethod
    def clean_temp_dir():
        temp_dir = os.path.join(ESSENTIAL_DIR, "Temp")
        if not os.path.exists(temp_dir): return
        
        current_time = time.time()
        try:
            for item in os.listdir(temp_dir):
                item_path = os.path.join(temp_dir, item)
                try:
                    if current_time - os.path.getmtime(item_path) > 86400:
                        if os.path.isdir(item_path): shutil.rmtree(item_path, ignore_errors=True)
                        else: os.remove(item_path)
                except Exception: pass
        except Exception: pass

    @staticmethod
    def task_generate_translation_template(source_file, out_dir, progress_cb=None, finish_cb=None):
        import ast
        try:
            if source_file and os.path.exists(source_file) and source_file.endswith('.py'):
                with open(source_file, "r", encoding="utf-8") as f:
                    tree = ast.parse(f.read())
                
                strings = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'tr':
                        if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                            strings.add(node.args[0].value)
                    elif isinstance(node, ast.keyword) and node.arg == 'placeholder':
                        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                            strings.add(node.value.value)
                    elif isinstance(node, ast.Dict):
                        for k, v in zip(node.keys, node.values):
                            if isinstance(k, ast.Constant) and k.value == "name":
                                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                                    strings.add(v.value)
                
                os.makedirs(out_dir, exist_ok=True)
                raw_path = os.path.join(out_dir, "raw.json")
                with open(raw_path, "w", encoding="utf-8") as f:
                    json.dump({s: "" for s in sorted(strings)}, f, ensure_ascii=False, indent=4)
                
                zhtw_path = os.path.join(out_dir, "zh-tw.json")
                zhtw_dict = {}
                if os.path.exists(zhtw_path):
                    try:
                        with open(zhtw_path, "r", encoding="utf-8-sig") as lf:
                            existing_data = json.load(lf)
                            if isinstance(existing_data, dict): zhtw_dict = existing_data
                    except Exception: pass
                
                for s in strings:
                    if s not in zhtw_dict or not zhtw_dict[s]: zhtw_dict[s] = s
                        
                zhtw_dict = {k: zhtw_dict[k] for k in sorted(zhtw_dict.keys())}
                with open(zhtw_path, "w", encoding="utf-8") as f:
                    json.dump(zhtw_dict, f, ensure_ascii=False, indent=4)
                
                if finish_cb: finish_cb(True, tr("已成功匯出 {count} 筆翻譯樣板至：\n{path}").format(count=len(strings), path=out_dir))
                return True
            
            fallback_json = os.path.join(os.getcwd(), ESSENTIAL_DIR, "Languages", "zh-tw.json")
            if os.path.exists(fallback_json):
                with open(fallback_json, "r", encoding="utf-8-sig") as f:
                    raw_dict = json.load(f)
                if isinstance(raw_dict, dict):
                    os.makedirs(out_dir, exist_ok=True)
                    out_path = os.path.join(out_dir, "raw.json")
                    with open(out_path, "w", encoding="utf-8") as f:
                        json.dump({k: "" for k in sorted(raw_dict.keys())}, f, ensure_ascii=False, indent=4)
                    
                    if finish_cb: finish_cb(True, tr("找不到 .py 原始碼，已從現有 zh-tw.json 還原出 {count} 筆樣板至：\n{path}").format(count=len(raw_dict.keys()), path=out_dir))
                    return True

            if finish_cb: finish_cb(False, tr("找不到 Python 原始碼 (.py) 或備用字典檔！"))
            return False
        except Exception as e:
            if finish_cb: finish_cb(False, str(e))
            return False

    @staticmethod
    def task_resolve_urls(url_text, sort_mode, skip_hist, force_videos, progress_cb, finish_cb, cancel_event=None, custom_cb=None):
        """✨ 核心引擎：無損輕量展平 YouTube 清單 (事務性原子邊界版，多層動態擾動)"""
        try:
            import yt_dlp
            import random
            import time
        except ImportError:
            return finish_cb(False, None, tr("缺少 yt-dlp 模組，請開啟終端機輸入：pip install yt-dlp"))

        raw_url_list = [line.strip() for line in url_text.splitlines() if line.strip()]
        if not raw_url_list:
            return finish_cb(False, None, tr("沒有偵測到任何網址。"))

        url_list = []
        for u in raw_url_list:
            clean_u = YTEngine.canonicalize_url(u, force_videos=force_videos)
            if clean_u not in url_list: url_list.append(clean_u)

        history = HistoryManager.load_history() if skip_hist else {}
        channel_history = ChannelHistoryManager.load_history()
        
        session_results = []
        total_urls = len(url_list)
        consecutive_blocks = 0 

        # 🛡️ 合作式 0 毫秒延遲中斷器
        def smart_sleep(seconds):
            if cancel_event:
                if cancel_event.wait(seconds): return False
            else:
                time.sleep(seconds)
            return True

        # 🛡️ 模組二：拔除無效程式碼 match_filter，並將 ignoreerrors 設為 True 確保容錯
        ydl_opts = {
            'extract_flat': True,
            'quiet': True,
            'no_warnings': True,
            'ignoreerrors': True, 
            'skip_download': True,
            'sleep_interval_requests': 0.5
        }

        cookie_file_path = os.path.join(ESSENTIAL_DIR, "Binaries", "cookies.txt")
        if os.path.exists(cookie_file_path):
            ydl_opts['cookiefile'] = cookie_file_path

        failed_urls_count = 0

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            for idx, url in enumerate(url_list):
                if cancel_event and cancel_event.is_set(): break
                
                # 🛡️ 模組四：全域 1-based 統一步進進度回報
                display_idx = idx + 1
                
                if progress_cb: progress_cb(display_idx, total_urls, tr("正在解析來源: {url}...").format(url=url[:40]))
                
                if skip_hist and url in channel_history and channel_history[url].get("status") == "RESOLVED":
                    if progress_cb: progress_cb(display_idx, total_urls, tr("已略過歷史完成頻道: {url}").format(url=url[:30]))
                    continue
                    
                channel_results = []
                channel_completed = False
                user_cancelled = False
                
                try:
                    # 🛡️ 模組三：智慧解構分流 (單一影片 process=True，清單 process=False)
                    is_single_video = ("/watch?v=" in url or "youtu.be/" in url)
                    info = ydl.extract_info(url, download=False, process=is_single_video)
                    if not info: continue
                    
                    raw_entries = info.get('entries')
                    iterator = [info] if raw_entries is None else raw_entries
                        
                    batch_threshold = random.randint(80, 130)
                    current_batch_count = 0
                    
                    for entry_idx, entry in enumerate(iterator):
                        if cancel_event and cancel_event.is_set(): 
                            user_cancelled = True
                            break
                            
                        if not smart_sleep(random.uniform(0.05, 0.20)):
                            user_cancelled = True
                            break
                        
                        if not entry: continue
                        vid = entry.get('id', "")
                        if not vid: continue
                        
                        raw_title = str(entry.get('title') or info.get('title') or tr("無標題")).replace('\n', ' ').strip()
                        if progress_cb: progress_cb(display_idx, total_urls, tr("展開中 (已獲取 {cnt}): {title}").format(cnt=entry_idx+1, title=raw_title[:30]))
                        
                        if skip_hist and vid in history:
                            continue
                            
                        duration_sec = entry.get('duration') or info.get('duration') or 0
                        dur_int = int(duration_sec) if duration_sec else 0
                        
                        if dur_int > 0:
                            m, s = divmod(dur_int, 60)
                            h, m = divmod(m, 60)
                            dur_str = f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"
                        else:
                            dur_str = tr("未知長度")

                        # 🛡️ 模組三：標準觀看網址強健構造，終結串流網址污染
                        final_url = f"https://www.youtube.com/watch?v={vid}"

                        raw_uploader = entry.get('uploader') or info.get('uploader') or info.get('channel') or tr("未知頻道")
                        safe_uploader = str(raw_uploader).strip()

                        item = {
                            'id': vid, 'title': raw_title, 'uploader': safe_uploader,
                            'duration': dur_str, 'duration_sec': dur_int, 'url': final_url, 'status': "PENDING"
                        }
                        
                        channel_results.append(item)
                            
                        current_batch_count += 1
                        if current_batch_count >= batch_threshold:
                            current_batch_count = 0
                            batch_threshold = random.randint(80, 130)
                            if progress_cb: progress_cb(display_idx, total_urls, tr("防護休眠中..."))
                            if not smart_sleep(random.uniform(2.0, 4.5)): 
                                user_cancelled = True
                                break
                    
                    if not user_cancelled:
                        channel_completed = True
                        consecutive_blocks = 0  # 🛡️ 實質完工才歸零風控計數
                    
                except Exception as e:
                    err_msg = str(e).lower()
                    # 🛡️ 模組五：智慧熔斷與極簡退避狀態機
                    if "429" in err_msg or "too many requests" in err_msg or "sign in to confirm" in err_msg or "captcha" in err_msg:
                        consecutive_blocks += 1
                        if consecutive_blocks >= 2:
                            return finish_cb(False, session_results, tr("🛡️ 智慧熔斷器啟動：連續偵測到 YouTube 伺服器拒絕連線，為保護您的 IP 已自動煞車。"))
                        else:
                            if progress_cb: progress_cb(display_idx, total_urls, tr("⚠️ 遭遇伺服器節流限制，進入深度防禦冷卻 60 秒..."))
                            if not smart_sleep(60.0): user_cancelled = True
                    else:
                        if progress_cb: progress_cb(display_idx, total_urls, tr("單一頻道發生網路例外 (已略過): {err}").format(err=str(e)))
                    failed_urls_count += 1
                
                # 🛡️ 事務性原子落地
                if channel_completed:
                    if channel_results:
                        if sort_mode == "MODE_OLDEST":
                            channel_results.reverse()
                        session_results.extend(channel_results)
                        
                    if custom_cb:
                        custom_cb("CHANNEL_RESOLVED", {"url": url, "items": channel_results, "is_channel": not is_single_video})
        if cancel_event and cancel_event.is_set():
            finish_cb(False, session_results, tr("解析作業已由使用者手動安全中斷。"))
        else:
            if len(session_results) == 0 and failed_urls_count >= total_urls:
                finish_cb(False, session_results, tr("所有輸入的來源網址皆無法解析，請檢查網址有效性或網路連線。"))
            elif len(session_results) == 0 and failed_urls_count < total_urls:
                finish_cb(True, session_results, tr("解析作業已完成，未發現符合條件的新影片（可能全數存在於歷史紀錄中）。"))
            else:
                finish_cb(True, session_results, tr("解析作業已全數順利完成！"))

    @staticmethod
    def search_queue_advanced(params, queue_data):
        """✨ 零延遲進階記憶體搜尋引擎 (支援 +必含 / -排除 / "精確" / 時長過濾)"""
        import re
        query = params.get("query", "").strip()
        inc_str = params.get("inc_words", "")
        exc_str = params.get("exc_words", "")
        
        min_sec = params.get("min_len", 5) * 60
        max_sec = params.get("max_len", 60) * 60
        keep_unknown = params.get("keep_unknown", False)
        
        includes = [w.strip().lower() for w in inc_str.split() if w.strip()]
        excludes = [w.strip().lower() for w in exc_str.split() if w.strip()]
        phrases = []
        
        for m in re.finditer(r'"([^"]+)"', query): phrases.append(m.group(1).lower())
        query = re.sub(r'"([^"]+)"', '', query)
        for m in re.finditer(r'(?:^|\s)-([^\s]+)', query): excludes.append(m.group(1).lower())
        query = re.sub(r'(?:^|\s)-([^\s]+)', '', query)
        for m in re.finditer(r'(?:^|\s)\+([^\s]+)', query): includes.append(m.group(1).lower())
        query = re.sub(r'(?:^|\s)\+([^\s]+)', '', query)
        
        normal_terms = [w.lower() for w in query.split() if w and w != '-']
        
        results = []
        for item in queue_data:
            # --- 1. 時長就地過濾 ---
            dur_sec = item.get('duration_sec', 0)
            if dur_sec <= 0:
                if not keep_unknown: continue
            else:
                if not (min_sec <= dur_sec <= max_sec): continue

            # --- 2. 關鍵字過濾 ---
            text_target = f"{item.get('title', '')} {item.get('uploader', '')} {item.get('id', '')}".lower()
            if excludes and any(exc in text_target for exc in excludes): continue
            if includes and not all(inc in text_target for inc in includes): continue
            if phrases and not all(ph in text_target for ph in phrases): continue
            if normal_terms and not all(term in text_target for term in normal_terms): continue
                
            results.append(item)
            
        return results

    @staticmethod
    def sanitize_filename(name, max_len=30, default_fallback="Untitled"):
        """🛡️ Windows 嚴格檔名淨化：防止 MAX_PATH 與保留字元崩潰，具備空字串防護"""
        import re
        clean_name = re.sub(r'[\\/*?:"<>|\r\n]+', "_", str(name))
        clean_name = clean_name.strip('. ')
        if clean_name.upper() in ["CON", "PRN", "AUX", "NUL"] or clean_name.upper().startswith("COM") or clean_name.upper().startswith("LPT"):
            clean_name = "_" + clean_name
            
        clean_name = clean_name[:max_len].strip()
        # 若淨化後變為空字串，強制給予保底名稱，防止路徑穿透
        return clean_name if clean_name else default_fallback

    @staticmethod
    def estimate_crawl_time(actionable_count, sleep_min, sleep_max, batch_count, cool_down):
        """✨ 精密預估時間演算法 (DRY 共用核心)：涵蓋隨機休眠、批次冷卻與網路延遲"""
        if actionable_count <= 0: return 0, 0, tr("0 秒")
        
        avg_sleep = (sleep_min + sleep_max) / 2.0
        t_sleep = actionable_count * avg_sleep
        
        c_times = (actionable_count - 1) // batch_count if batch_count > 0 else 0
        t_cooldown = c_times * cool_down
        
        t_network = actionable_count * 1.5 # 基礎網路與解析遲滯
        
        total_sec = int(t_sleep + t_cooldown + t_network)
        m, s = divmod(total_sec, 60)
        h, m = divmod(m, 60)
        
        if h > 0: time_str = tr("{h} 小時 {m} 分鐘").format(h=h, m=m)
        else: time_str = tr("{m} 分鐘 {s} 秒").format(m=m, s=s)
        
        return total_sec, c_times, time_str

    @staticmethod
    def download_and_extract_subtitles(en_subs, cancel_event=None):
        import urllib.request
        import json
        import re

        json3_url = next((fmt['url'] for fmt in en_subs if fmt.get('ext') == 'json3'), None)
        vtt_url = next((fmt['url'] for fmt in en_subs if fmt.get('ext') == 'vtt' or 'vtt' in fmt.get('url', '')), None)

        if json3_url:
            req = urllib.request.Request(json3_url, headers={'User-Agent': 'Mozilla/5.0'})
            try:
                with urllib.request.urlopen(req, timeout=5) as response:
                    data_bytes = bytearray()
                    while True:
                        if cancel_event and cancel_event.is_set(): return []
                        chunk = response.read(4096)
                        if not chunk: break
                        data_bytes.extend(chunk)
                data = json.loads(data_bytes.decode('utf-8'))
                parsed = []
                for event in data.get('events', []):
                    if 'segs' in event and 'tStartMs' in event:
                        start = event['tStartMs'] / 1000.0
                        duration = event.get('dDurationMs', 0) / 1000.0
                        text = "".join([seg.get('utf8', '') for seg in event['segs']]).strip()
                        if text: parsed.append({"start": start, "duration": duration, "text": text})
                if parsed: return parsed
            except Exception: pass

        if vtt_url:
            req = urllib.request.Request(vtt_url, headers={'User-Agent': 'Mozilla/5.0'})
            try:
                with urllib.request.urlopen(req, timeout=5) as response:
                    data_bytes = bytearray()
                    while True:
                        if cancel_event and cancel_event.is_set(): return []
                        chunk = response.read(4096)
                        if not chunk: break
                        data_bytes.extend(chunk)
                lines = data_bytes.decode('utf-8').splitlines()
                
                # ✨ 放寬的正規表示式：支援缺漏時數、逗點與點號毫秒，並只擷取時間本體
                time_pattern = re.compile(r'((?:\d{1,2}:)?\d{2}:\d{2}(?:[.,]\d+)?)\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}(?:[.,]\d+)?)')

                current_start = 0.0
                current_dur = 0.0
                current_text = []

                for line in lines:
                    line = line.strip()
                    if not line or line.startswith('WEBVTT') or line.startswith('Kind:') or line.startswith('Language:'):
                        continue

                    match = time_pattern.search(line)
                    if match:
                        if current_text:
                            clean_t = re.sub(r'<[^>]+>', '', " ".join(current_text)).strip()
                            if clean_t: parsed.append({"start": current_start, "duration": current_dur, "text": clean_t})
                            current_text = []
                            
                        # 🛡️ 貫徹 DRY：直接呼叫公用靜態時間轉換器
                        current_start = YTEngine.timestamp_to_seconds(match.group(1))
                        end_sec = YTEngine.timestamp_to_seconds(match.group(2))
                        current_dur = max(0.0, end_sec - current_start)
                    elif '-->' not in line:
                        current_text.append(line)
                        
                if current_text:
                    clean_t = re.sub(r'<[^>]+>', '', " ".join(current_text)).strip()
                    if clean_t: parsed.append({"start": current_start, "duration": current_dur, "text": clean_t})
                return parsed
            except Exception: pass

        return []

    @staticmethod
    def task_crawler_worker(payload, emit_cb, cancel_event):
        """✨ 核心引擎：兩道閘門與慢速呼吸排程採集器"""
        try:
            import yt_dlp
            import random
            import time
            import os
        except ImportError:
            return emit_cb("ERROR", tr("缺少 yt-dlp 模組，請安裝。"))

        queue_list = payload.get("queue", [])
        out_dir = payload.get("out_dir", "")
        if not out_dir: return emit_cb("ERROR", tr("未指定輸出目錄！"))

        # 🛡️ 實體路徑結界與權限防護預檢
        out_dir_abs = os.path.abspath(out_dir)
        try:
            os.makedirs(out_dir_abs, exist_ok=True)
            # 測試寫入權限
            test_file = os.path.join(out_dir_abs, ".write_test")
            with open(test_file, 'w') as dummy_f: pass
            os.remove(test_file)
        except Exception as e:
            return emit_cb("ERROR", tr("輸出目錄建立失敗或無寫入權限：{err}").format(err=str(e)))


        # 讀取排程與過濾參數
        min_len_sec = payload.get("min_len", 5) * 60
        max_len_sec = payload.get("max_len", 60) * 60
        min_chapters = payload.get("min_chapters", 3)
        exclude_live = payload.get("exclude_live", True)
        strict_en = payload.get("strict_en", True)
        sleep_min = payload.get("sleep_min", 12)
        sleep_max = payload.get("sleep_max", 25)
        batch_count = payload.get("batch_count", 10)
        cool_down = payload.get("cool_down", 120)

        history = HistoryManager.load_history()
        processed_batch = 0
        total_items = len(queue_list)

        pioneer_count = sum(1 for x in queue_list if x.get("pioneer", False))
        phase = 1 if pioneer_count > 0 else 2
        channel_stats = {}
        for x in queue_list:
            if x.get("pioneer"):
                up = x.get("uploader", "Unknown")
                if up not in channel_stats: channel_stats[up] = {"p_tot": 0, "p_suc": 0}
                channel_stats[up]["p_tot"] += 1
                
        def update_item_status(vid, status, current_idx, is_success=False):
            """🛡️ 狀態更新與期中考攔截器"""
            nonlocal pioneer_count, phase, queue_list
            emit_cb("UPDATE_STATUS", {"id": vid, "status": status})
            
            curr_item = queue_list[current_idx]
            if curr_item.get("pioneer") and not curr_item.get("_p_processed"):
                curr_item["_p_processed"] = True
                up = curr_item.get("uploader", "Unknown")
                if is_success: channel_stats[up]["p_suc"] += 1
                pioneer_count -= 1
                
                # 🚀 觸發全域結算與大洗牌
                if pioneer_count <= 0 and phase == 1:
                    phase = 2
                    log_rep = [tr("======================================================================")]
                    log_rep.append(tr("🏆 頻道先鋒探索結束！全域戰況結算與動態排程完成："))
                    log_t1 = [tr("【優等梯隊 (良率 >= 20% - 優先開採)】：")]
                    log_t2 = [tr("【後段競逐梯隊 (良率 < 20% - 依實力競爭排隊)】：")]
                    yield_map = {}
                    for u_name, stats in channel_stats.items():
                        pt = stats["p_tot"]
                        y = (stats["p_suc"] / pt) if pt > 0 else 0.0
                        yield_map[u_name] = y
                        if y >= 0.2: log_t1.append(tr("  * [{u}]：良率 {y:.1%} ➔ 優先開採剩餘項目").format(u=u_name, y=y))
                        else: log_t2.append(tr("  * [{u}]：良率 {y:.1%} ➔ 競爭排隊 (保留翻盤機會)").format(u=u_name, y=y))
                    
                    if len(log_t1) == 1: log_t1.append(tr("  (無)"))
                    if len(log_t2) == 1: log_t2.append(tr("  (無)"))
                    log_rep.extend(log_t1 + log_t2)
                    log_rep.append(tr("======================================================================"))
                    emit_cb("LOG", "\n".join(log_rep))
                    
                    # 執行零延遲記憶體切片洗牌 (僅重排尚未執行的項目)
                    remain = queue_list[current_idx + 1:]
                    def s_key(x):
                        yd = yield_map.get(x.get("uploader", "Unknown"), 0.0)
                        tier = 0 if yd >= 0.2 else 1
                        is_err = 1 if x.get("status") == "ERROR" else 0
                        return (tier, -yd, is_err, x.get("_orig_idx", 999999))
                    remain.sort(key=s_key)
                    queue_list[current_idx + 1:] = remain

        ydl_opts = {
            'quiet': True, 'no_warnings': True, 'ignoreerrors': True,
            'skip_download': True, 'writesubtitles': True, 'subtitleslangs': ['en', 'en-US', 'en-GB', 'en-CA']
        }

        cookie_file_path = os.path.join(ESSENTIAL_DIR, "Binaries", "cookies.txt")
        if os.path.exists(cookie_file_path):
            ydl_opts['cookiefile'] = cookie_file_path

        # 輔助函式：合作式微步休眠 (0.5秒一跳，即時監聽中斷)
        def micro_sleep(seconds):
            steps = int(seconds * 2)
            for dummy_idx in range(steps):
                if cancel_event.is_set(): return False
                time.sleep(0.5)
            return True

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # 🛡️ 迴圈改用 range 以支援 list 就地置換洗牌
            for idx in range(total_items):
                if cancel_event.is_set(): break
                item = queue_list[idx]
                vid = item.get('id')
                base_log = f"({idx+1}/{total_items}) [{vid}]"
                
                emit_cb("PROGRESS", {"step": idx+1, "total": total_items, "msg": tr("審查中: {title}").format(title=item.get('title', '')[:20])})

                # 【閘門一：輕量過濾】
                if vid in history:
                    record = history[vid]
                    if isinstance(record, dict) and str(record.get("status")).startswith("SKIPPED"):
                        emit_cb("LOG", tr("[略過] {log} 歷史已標記為略過: {reason}").format(log=base_log, reason=record.get('reason', '')))
                        update_item_status(vid, "SKIPPED", idx, is_success=False)
                        continue
                    elif vid in history and HistoryManager.is_record_success(history[vid]):
                        emit_cb("LOG", tr("[略過] {log} 已存在於成功歷史紀錄").format(log=base_log))
                        # 🛡️ 在歷史中成功也算作頻道的正面戰績！加分！
                        update_item_status(vid, "SKIPPED", idx, is_success=True)
                        continue

                dur_sec = item.get('duration_sec', 0)
                if dur_sec <= 0:
                    if exclude_live:
                        reason = tr('長度未知或偵測為直播')
                        emit_cb("LOG", tr("[略過] {log} {reason}").format(log=base_log, reason=reason))
                        update_item_status(vid, "SKIPPED", idx, is_success=False)
                        HistoryManager.record_status(vid, "SKIPPED_LIVE", reason)
                        continue
                elif not (min_len_sec <= dur_sec <= max_len_sec):
                    reason = tr("長度不符區間 ({dur}s)").format(dur=dur_sec)
                    emit_cb("LOG", tr("[略過] {log} {reason}").format(log=base_log, reason=reason))
                    update_item_status(vid, "SKIPPED", idx, is_success=False)
                    HistoryManager.record_status(vid, "SKIPPED_LENGTH", reason)
                    continue

                # 執行防封鎖休眠
                sleep_t = random.uniform(sleep_min, sleep_max)
                emit_cb("PROGRESS", {"step": idx+1, "total": total_items, "msg": tr("休眠呼吸中 ({time:.1f}s)...").format(time=sleep_t)})
                if not micro_sleep(sleep_t): break

                # 【閘門二：深檢無損中繼資料】
                try:
                    info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
                    if not info:
                        emit_cb("LOG", tr("[錯誤] {log} 無法取得中繼資料").format(log=base_log))
                        update_item_status(vid, "ERROR", idx, is_success=False)
                        continue

                    if exclude_live and (info.get('is_live') or info.get('was_live')):
                        reason = tr('偵測為直播存檔')
                        emit_cb("LOG", tr("[略過] {log} {reason}").format(log=base_log, reason=reason))
                        update_item_status(vid, "SKIPPED", idx, is_success=False)
                        HistoryManager.record_status(vid, "SKIPPED_LIVE", reason)
                        continue

                    chapters = info.get('chapters')
                    if not chapters or len(chapters) < min_chapters:
                        reason = tr("章節數量不足 (<{min_chapters})").format(min_chapters=min_chapters)
                        emit_cb("LOG", tr("[錯誤] {log} {reason}").format(log=base_log, reason=reason))
                        update_item_status(vid, "SKIPPED", idx, is_success=False)
                        HistoryManager.record_status(vid, "SKIPPED_NO_CHAPTERS", reason)
                        continue

                    subs = info.get('subtitles', {})
                    en_subs = subs.get('en', []) or subs.get('en-US', []) or subs.get('en-GB', [])
                    if strict_en and not en_subs:
                        reason = tr('無純人工英文字幕')
                        emit_cb("LOG", tr("[略過] ") + f"{base_log} {reason}")
                        update_item_status(vid, "SKIPPED", idx, is_success=False)
                        HistoryManager.record_status(vid, "SKIPPED_NO_EN_SUBS", reason)
                        continue

                    json3_url = next((fmt['url'] for fmt in en_subs if fmt.get('ext') == 'json3'), None)
                    vtt_url = next((fmt['url'] for fmt in en_subs if fmt.get('ext') == 'vtt' or 'vtt' in fmt.get('url', '')), None)
                    if not json3_url and not vtt_url:
                        reason = tr('找不到支援的 JSON3 或 VTT 字幕格式')
                        emit_cb("LOG", tr("[略過] ") + f"{base_log} {reason}")
                        update_item_status(vid, "SKIPPED", idx, is_success=False)
                        HistoryManager.record_status(vid, "SKIPPED_NO_FORMAT", reason)
                        continue

                    parsed_subs = YTEngine.download_and_extract_subtitles(en_subs, cancel_event)
                    if not parsed_subs:
                        reason = tr('字幕解析失敗 (找不到有效格式)')
                        emit_cb("LOG", tr("[錯誤] ") + f"{base_log} {reason}")
                        update_item_status(vid, "ERROR", idx, is_success=False)
                        HistoryManager.record_status(vid, "ERROR_PARSE", reason)
                        continue

                    # 【無損落地】
                    safe_uploader = YTEngine.sanitize_filename(info.get('uploader', ''), default_fallback="Unknown_Channel")
                    safe_title = YTEngine.sanitize_filename(info.get('title', ''), default_fallback="Untitled")
                    target_folder = os.path.join(out_dir, safe_uploader)
                    os.makedirs(target_folder, exist_ok=True)

                    out_path = os.path.join(target_folder, f"{safe_title}_{vid}.json")
                    
                    dataset_item = {
                        "video_id": vid,
                        "title": info.get('title', ''),
                        "uploader": info.get('uploader', ''),
                        "duration": info.get('duration', 0),
                        "webpage_url": info.get('webpage_url', ''),
                        "crawl_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "chapters": [{"start_time": c['start_time'], "end_time": c['end_time'], "title": c['title']} for c in chapters],
                        "subtitles": parsed_subs
                    }

                    YTEngine.safe_write_bytes(out_path, json.dumps(dataset_item, ensure_ascii=False, indent=2).encode('utf-8'))
                    HistoryManager.record_status(vid, "SUCCESS")

                    emit_cb("LOG", tr("[通過] {log} 成功寫入 {chaps} 個章節與 {subs} 句字幕").format(log=base_log, chaps=len(chapters), subs=len(parsed_subs)))
                    
                    # 🚀 正式採集成功！記錄戰果！
                    update_item_status(vid, "DONE", idx, is_success=True)

                    # 批次冷卻判定
                    processed_batch += 1
                    if processed_batch >= batch_count:
                        processed_batch = 0
                        emit_cb("PROGRESS", {"step": idx+1, "total": total_items, "msg": tr("批次深度冷卻中 ({time}s)...").format(time=cool_down)})
                        emit_cb("LOG", tr("[排程] 觸發深度冷卻 {time} 秒...").format(time=cool_down))
                        if not micro_sleep(cool_down): break

                except Exception as e:
                    emit_cb("LOG", tr("[錯誤] {log} {err}").format(log=base_log, err=str(e)))
                    update_item_status(vid, "ERROR", idx, is_success=False)

        emit_cb("DONE", tr("採集作業迴圈已結束"))

    @staticmethod
    def clean_subtitle_text(text, filter_noise=True):
        """🛡️ 文字純化器：消除不換行空白、連續多餘空白，可選剔除音樂標籤"""
        import re
        cleaned = str(text).replace('\u00a0', ' ').replace('\n', ' ')
        if filter_noise:
            # 移除 [Music], [Applause], ♪ 等標籤
            cleaned = re.sub(r'\[.*?\]', '', cleaned)
            cleaned = cleaned.replace('♪', '')
        return re.sub(r'\s+', ' ', cleaned).strip()

    @staticmethod
    def align_chapters_to_subtitles(chapters, subtitles):
        """✨ 二分搜尋章節錨定：以 O(log N) 毫秒級速度找出章節對應的字幕行號"""
        import bisect
        if not chapters or not subtitles: return {}
        
        sub_starts = [sub.get('start', 0.0) for sub in subtitles]
        alignment = {}
        
        for chap in chapters:
            c_start = chap.get('start_time', 0.0)
            # bisect_right 取得插入點，減 1 即為包含該時間點的字幕索引
            idx = bisect.bisect_right(sub_starts, c_start)
            target_idx = max(0, idx - 1)
            
            # 防呆：避免章節太過密集對齊到同一行
            if target_idx not in alignment:
                alignment[target_idx] = chap.get('title', 'Untitled Chapter')
                
        return alignment

    @staticmethod
    def slice_video_to_chunks(video_data, window_size, stride, ratio_pos, ratio_neg, filter_noise):
        """✨ 雙軌滑動視窗切分：支援 X:Y 動態相對抽樣與邊界防護"""
        import random
        subtitles = video_data.get('subtitles', [])
        chapters = video_data.get('chapters', [])
        if not subtitles: return []

        alignment = YTEngine.align_chapters_to_subtitles(chapters, subtitles)
        pos_chunks, neg_chunks = [], []
        total_subs = len(subtitles)
        step = max(1, window_size - stride)

        sys_prompt = "You are an expert video editor. Analyze the subtitle lines and identify where new chapters begin by outputting their local line index and a concise title. If no new chapter starts in this segment, output None."

        for start_idx in range(0, total_subs, step):
            end_idx = min(start_idx + window_size, total_subs)
            chunk_subs = subtitles[start_idx:end_idx]
            
            user_content_lines = []
            assistant_lines = []
            has_chapter = False

            for local_idx, sub in enumerate(chunk_subs):
                global_idx = start_idx + local_idx
                clean_text = YTEngine.clean_subtitle_text(sub.get('text', ''), filter_noise)
                if not clean_text: continue
                user_content_lines.append(f"[{local_idx}] {clean_text}")
                
                if global_idx in alignment:
                    has_chapter = True
                    assistant_lines.append(f"[{local_idx}] {alignment[global_idx]}")

            if not user_content_lines: continue

            user_content = "\n".join(user_content_lines)
            assistant_content = "\n".join(assistant_lines) if has_chapter else "None"

            chunk_obj = {
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content}
                ]
            }
            
            # 🛡️ 步驟 1：分類暫存 (攜帶原始索引確保排序)
            if has_chapter: pos_chunks.append((start_idx, chunk_obj))
            else: neg_chunks.append((start_idx, chunk_obj))
            
            if end_idx >= total_subs: break

        # 🛡️ 步驟 2：動態相對配比抽樣 (X : Y)
        final_chunks = list(pos_chunks)
        if len(pos_chunks) > 0:
            target_neg_count = round(len(pos_chunks) * (ratio_neg / max(1, ratio_pos)))
            sampled_neg = random.sample(neg_chunks, min(target_neg_count, len(neg_chunks)))
            final_chunks.extend(sampled_neg)
        else:
            # 影片完全無章節時，安全保留最多 Y 個負樣本
            sampled_neg = random.sample(neg_chunks, min(ratio_neg, len(neg_chunks)))
            final_chunks.extend(sampled_neg)

        # 🛡️ 步驟 3：還原時間軸原始順序
        final_chunks.sort(key=lambda x: x[0])
        return [c[1] for c in final_chunks]

    @staticmethod
    def task_dataset_builder_worker(payload, emit_cb, cancel_event):
        """🚀 工作站一：遍歷 Raw JSON、切塊並維護 dataset_state.json"""
        import os, json, time
        raw_dir = payload.get("raw_dir", "")
        out_dir = payload.get("out_dir", "")
        window_size = payload.get("window_size", 60)
        stride = payload.get("stride", 15)
        neg_ratio = payload.get("neg_ratio", 25)
        filter_noise = payload.get("filter_noise", True)

        if not raw_dir or not out_dir: return emit_cb("ERROR", tr("目錄路徑未設定！"))

        state_file = os.path.join(out_dir, "dataset_state.json")
        chunks_dir = os.path.join(out_dir, "video_chunks")
        os.makedirs(chunks_dir, exist_ok=True)

        state_data = {}
        if os.path.exists(state_file):
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    state_data = json.load(f)
            except Exception: pass

        raw_files = []
        for root, dummy_dirs, files in os.walk(raw_dir):
            for f in files:
                if f.endswith(".json"): raw_files.append(os.path.join(root, f))

        total_files = len(raw_files)
        newly_built = 0

        emit_cb("LOG", tr("開始盤點 {count} 份原始資料...").format(count=total_files))

        for idx, file_path in enumerate(raw_files):
            if cancel_event.is_set(): break
            
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    video_data = json.load(f)
                
                vid = video_data.get("video_id")
                if not vid: continue

                # 🛡️ 狀態核對：若已切塊則安全略過，節省算力
                chunk_file = os.path.join(chunks_dir, f"{vid}.jsonl")
                if vid in state_data and state_data[vid].get("status") in ("STAGED", "TRAINED") and os.path.exists(chunk_file):
                    continue

                emit_cb("PROGRESS", {"step": idx + 1, "total": total_files, "msg": tr("正在切塊: {title}").format(title=video_data.get('title', '')[:20])})
                
                ratio_pos = payload.get("ratio_pos", 1)
                ratio_neg = payload.get("ratio_neg", 1)
                chunks = YTEngine.slice_video_to_chunks(video_data, window_size, stride, ratio_pos, ratio_neg, filter_noise)
                
                if chunks:
                    with open(chunk_file, "w", encoding="utf-8") as cf:
                        for chunk in chunks:
                            cf.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    
                    state_data[vid] = {
                        "title": video_data.get("title", ""),
                        "chunks_count": len(chunks),
                        "status": "STAGED",
                        "processed_time": time.strftime("%Y-%m-%d %H:%M:%S")
                    }
                    newly_built += 1
                else:
                    # 🛡️ 邊界防禦：防止 0 切塊影片引發無限重切
                    state_data[vid] = {
                        "title": video_data.get("title", ""),
                        "chunks_count": 0,
                        "status": "EMPTY",
                        "processed_time": time.strftime("%Y-%m-%d %H:%M:%S")
                    }

            except Exception as e:
                emit_cb("LOG", tr("[錯誤] 解析 {file} 失敗: {err}").format(file=os.path.basename(file_path), err=str(e)))

        YTEngine.safe_write_bytes(state_file, json.dumps(state_data, ensure_ascii=False, indent=2).encode("utf-8"))
        emit_cb("DONE", tr("切塊作業完成！共新增 {count} 份影片切塊。").format(count=newly_built))
        emit_cb("UPDATE_DASHBOARD", state_data)

    @staticmethod
    def task_compile_session_worker(payload, emit_cb, cancel_event):
        """🚀 工作站二：讀取切塊、洗牌、劃分驗證集並秒級編譯 train.jsonl"""
        import os, json, random
        out_dir = payload.get("out_dir", "")
        train_ratio = payload.get("train_ratio", 90)
        mode = payload.get("mode", "MODE_FULL")
        
        state_file = os.path.join(out_dir, "dataset_state.json")
        chunks_dir = os.path.join(out_dir, "video_chunks")
        session_dir = os.path.join(out_dir, "active_session")
        os.makedirs(session_dir, exist_ok=True)

        if not os.path.exists(state_file): return emit_cb("ERROR", tr("找不到 dataset_state.json，請先執行切塊作業！"))
        
        try:
            with open(state_file, "r", encoding="utf-8") as f: state_data = json.load(f)
        except Exception as e: return emit_cb("ERROR", tr("讀取狀態表失敗: {err}").format(err=str(e)))

        target_vids = []
        if mode == "MODE_FULL":
            target_vids = [vid for vid, info in state_data.items() if info.get("status") in ("STAGED", "TRAINED")]
        else:
            # 增量模式 (80% 新資料 + 20% 舊資料抽樣回放)
            new_vids = [vid for vid, info in state_data.items() if info.get("status") == "STAGED"]
            old_vids = [vid for vid, info in state_data.items() if info.get("status") == "TRAINED"]
            replay_count = max(1, int(len(new_vids) * 0.25))
            replay_vids = random.sample(old_vids, min(replay_count, len(old_vids)))
            target_vids = new_vids + replay_vids

        if not target_vids: return emit_cb("ERROR", tr("沒有符合條件的切塊檔案可以編譯！"))

        # 🛡️ 嚴格以 Video ID 為單位 Shuffle，防止驗證集洩漏 (Data Leakage)
        random.shuffle(target_vids)
        if len(target_vids) == 1:
            # 防呆機制：若只有 1 部影片，嚴禁分割，全數投入訓練集
            train_vids = target_vids
            val_vids = []
            emit_cb("LOG", tr("⚠️ 警告：目前僅有 1 部影片！為防止資料洩漏，驗證集強制設為空，全數作為訓練集。"))
        else:
            split_idx = max(1, int(len(target_vids) * (train_ratio / 100.0)))
            train_vids = target_vids[:split_idx]
            val_vids = target_vids[split_idx:]
            if not val_vids: val_vids = train_vids[-1:] # 確保驗證集不為空，至少取最後一部

        emit_cb("LOG", tr("分流計畫：Train={train_cnt} 部, Val={val_cnt} 部").format(train_cnt=len(train_vids), val_cnt=len(val_vids)))

        def merge_chunks(vid_list, out_file):
            total_lines = 0
            with open(out_file, "w", encoding="utf-8") as out_f:
                for vid in vid_list:
                    if cancel_event.is_set(): return 0
                    chunk_path = os.path.join(chunks_dir, f"{vid}.jsonl")
                    if os.path.exists(chunk_path):
                        with open(chunk_path, "r", encoding="utf-8") as in_f:
                            content = in_f.read()
                            out_f.write(content)
                            total_lines += content.count('\n')
            return total_lines

        train_chunks = merge_chunks(train_vids, os.path.join(session_dir, "train.jsonl"))
        val_chunks = merge_chunks(val_vids, os.path.join(session_dir, "val.jsonl"))

        # 產出統計報告
        summary = {
            "compile_time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode,
            "train_videos": len(train_vids), "val_videos": len(val_vids),
            "train_chunks": train_chunks, "val_chunks": val_chunks
        }
        YTEngine.safe_write_bytes(os.path.join(out_dir, "dataset_summary.json"), json.dumps(summary, ensure_ascii=False, indent=4).encode("utf-8"))

        state_updated = False
        for vid in train_vids:
            if vid in state_data:
                state_data[vid]["status"] = "TRAINED"
                state_data[vid]["last_trained_version"] = time.strftime("%Y%m%d_%H%M")
                state_updated = True
                
        if state_updated:
            YTEngine.safe_write_bytes(state_file, json.dumps(state_data, ensure_ascii=False, indent=2).encode("utf-8"))
            emit_cb("UPDATE_DASHBOARD", state_data) # 觸發 UI 重繪

        emit_cb("DONE", tr("編譯成功！\nTrain 樣本數: {train_cnt}\nVal 樣本數: {val_cnt}").format(train_cnt=train_chunks, val_cnt=val_chunks))

    @staticmethod
    def timestamp_to_seconds(t_str):
        """✨ 通用時間碼轉換器：支援時、分、秒、點號與逗號毫秒"""
        if not t_str: return 0.0
        parts = t_str.strip().replace(',', '.').split(':')
        sec = 0.0
        for idx, p in enumerate(reversed(parts)):
            try: sec += float(p) * (60 ** idx)
            except ValueError: pass
        return sec

    @staticmethod
    def seconds_to_timestamp(sec_float, force_hours=False):
        """✨ 通用秒數格式化器：產出標準 YouTube 說明欄時間碼"""
        total_sec = max(0, int(round(sec_float)))
        m, s = divmod(total_sec, 60)
        h, m = divmod(m, 60)
        if h > 0 or force_hours:
            return f"{h:02d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    @staticmethod
    def parse_raw_subtitles_text(raw_text):
        """✨ 強健的多格式字幕解析器：支援 SRT、VTT 與網頁純文字"""
        import re
        parsed = []
        lines = raw_text.splitlines()
        time_pattern = re.compile(r'((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d+)?)(?:\s*-->\s*|\s+)?')
        
        current_start = -1.0
        current_text = []

        for line in lines:
            line = line.strip()
            if not line or line.isdigit() or line.startswith('WEBVTT') or line.startswith('Kind:') or line.startswith('Language:'):
                continue

            match = time_pattern.search(line)
            if match and (match.start() == 0 or '-->' in line):
                if current_start >= 0 and current_text:
                    clean_t = YTEngine.clean_subtitle_text(" ".join(current_text), filter_noise=True)
                    if clean_t: parsed.append({"start": current_start, "duration": 0.0, "text": clean_t})
                    current_text = []
                current_start = YTEngine.timestamp_to_seconds(match.group(1))
                
                # 🛡️ WebVTT 防禦：若該行有箭頭，剩餘文字絕對是排版標籤，直接拋棄
                if '-->' not in line:
                    remain_text = line[match.end():].strip()
                    if remain_text and not re.match(r'^(?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d+)?$', remain_text):
                        current_text.append(remain_text)
            else:
                if current_start >= 0:
                    current_text.append(line)
                    
        if current_start >= 0 and current_text:
            clean_t = YTEngine.clean_subtitle_text(" ".join(current_text), filter_noise=True)
            if clean_t: parsed.append({"start": current_start, "duration": 0.0, "text": clean_t})
            
        return parsed

    @staticmethod
    def slice_subtitles_for_inference(subtitles, window_size=60, stride=15):
        """✨ 推論滑動視窗切分器：將字幕切分為帶有局部編號與全域位移的推論請求"""
        total_subs = len(subtitles)
        if total_subs == 0: return []
        step = max(1, window_size - stride)
        chunks = []
        
        for start_idx in range(0, total_subs, step):
            end_idx = min(start_idx + window_size, total_subs)
            window_slice = subtitles[start_idx:end_idx]
            
            user_lines = []
            for local_idx, sub in enumerate(window_slice):
                user_lines.append(f"[{local_idx}] {sub['text']}")
                
            prompt = "\n".join(user_lines)
            chunks.append({
                "window_offset": start_idx,
                "local_count": len(window_slice),
                "user_prompt": prompt
            })
            if end_idx >= total_subs: break
            
        return chunks

    @staticmethod
    def map_predictions_to_timestamps(predictions_text, subtitles, window_offset):
        """✨ 反向精準查表：將模型預測的行號轉換回真實秒數"""
        import re
        results = []
        pattern = re.compile(r'\[(\d+)\]\s*(.+)')
        for line in predictions_text.splitlines():
            match = pattern.search(line)
            if match:
                local_idx = int(match.group(1))
                raw_title = match.group(2).strip()
                title = re.sub(r'^[\s*\"\'#]+|[\s*\"\'#]+$', "", raw_title).strip()
                if not title: title = tr("未命名章節")
                
                global_idx = window_offset + local_idx
                if 0 <= global_idx < len(subtitles):
                    target_sec = subtitles[global_idx]['start']
                    results.append({"start_time": target_sec, "title": title, "global_idx": global_idx})
        return results

    @staticmethod
    def sanitize_and_cluster_chapters(predicted_chapters, min_interval=10):
        """✨ YouTube 官方規範防禦校準：00:00保底、10秒容差聚合與時間碼輸出"""
        if not predicted_chapters:
            return "00:00 - Introduction", [{"start_time": 0.0, "title": "Introduction"}]
            
        predicted_chapters.sort(key=lambda x: x["start_time"])
        
        # 🛡️ YouTube 10 秒硬性規範就地校正：防止 00:00 與 00:04 的死亡衝突
        if predicted_chapters[0]["start_time"] < min_interval:
            predicted_chapters[0]["start_time"] = 0.0
        elif predicted_chapters[0]["start_time"] >= min_interval:
            predicted_chapters.insert(0, {"start_time": 0.0, "title": "Introduction"})
        
        clusters = []
        for chap in predicted_chapters:
            if not clusters:
                clusters.append(chap)
                continue
                
            last_chap = clusters[-1]
            if chap["start_time"] - last_chap["start_time"] < min_interval:
                if len(chap["title"]) > len(last_chap["title"]):
                    last_chap["title"] = chap["title"]
            else:
                clusters.append(chap)
                
        output_lines = []
        for cluster in clusters:
            ts_str = YTEngine.seconds_to_timestamp(cluster["start_time"])
            output_lines.append(f"{ts_str} - {cluster['title']}")
            
        return "\n".join(output_lines), clusters

    @staticmethod
    def task_inference_worker(payload, emit_cb, cancel_event):
        """🚀 工作站三：推論終端背景調度器 (支援 Mock 模擬與反向還原)"""
        import time
        import sys
        raw_text = payload.get("raw_text", "")
        window_size = payload.get("window_size", 60)
        stride = payload.get("stride", 15)
        min_interval = payload.get("min_interval", 10)
        use_mock = payload.get("use_mock", True)
        
        if not raw_text.strip(): 
            emit_cb("ERROR", tr("未提供任何字幕文字！"))
            sys.exit(1) # 🛡️ 防禦假成功
        
        emit_cb("LOG", tr("正在解析原始字幕文字..."))
        subtitles = YTEngine.parse_raw_subtitles_text(raw_text)
        if not subtitles: 
            emit_cb("ERROR", tr("無法從輸入中解析出任何有效字幕或時間戳記！"))
            sys.exit(1)
        
        emit_cb("LOG", tr("解析成功，共獲取 {cnt} 句字幕。正在進行滑動視窗切分...").format(cnt=len(subtitles)))
        chunks = YTEngine.slice_subtitles_for_inference(subtitles, window_size, stride)
        total_chunks = len(chunks)
        
        all_predicted_chapters = []
        
        for idx, chunk in enumerate(chunks):
            if cancel_event.is_set(): break
            emit_cb("PROGRESS", {"step": idx + 1, "total": total_chunks, "msg": tr("推論中：視窗 {curr}/{total}").format(curr=idx+1, total=total_chunks)})
            
            if use_mock:
                time.sleep(0.3)
                mock_lines = []
                if total_chunks == 1:
                    max_lines = len(chunk["user_prompt"].splitlines())
                    mock_lines.append("[0] Introduction")
                    mock_lines.append(f"[{max(1, max_lines // 2)}] Core Topic")
                    mock_lines.append(f"[{max(2, max_lines - 1)}] Summary")
                else:
                    if idx == 0: mock_lines.append("[0] Introduction")
                    elif idx == 1: mock_lines.append("[4] Get Excel")
                    elif idx == total_chunks - 1: mock_lines.append("[2] Summary and Outro")
                    else: mock_lines.append("None")
                model_output = "\n".join(mock_lines)
            else:
                model_output = "None"
            
            mapped_chaps = YTEngine.map_predictions_to_timestamps(model_output, subtitles, chunk["window_offset"])
            all_predicted_chapters.extend(mapped_chaps)

        if cancel_event.is_set(): 
            emit_cb("ERROR", tr("推論作業已由使用者中斷。"))
            sys.exit(1)

        emit_cb("LOG", tr("執行 YouTube 規範防禦與重疊聚類..."))
        final_text, final_clusters = YTEngine.sanitize_and_cluster_chapters(all_predicted_chapters, min_interval)

        emit_cb("DONE", final_text)
        emit_cb("INFERENCE_RESULT", {"text": final_text, "count": len(final_clusters)})

WINDOWS_JOB_OBJECT = None  # 🛡️ 宣告於頂層，確保生命週期與應用程式一致

def handle_cli_dispatch():
    """將 CLI 參數解析收攏至函式內，防止全域污染與單元測試干擾"""
    cli_parser = argparse.ArgumentParser(description="YT AstellarTool - Worker Router", add_help=False)
    cli_parser.add_argument("--worker-mode", action="store_true")
    cli_parser.add_argument("--task-type", type=str, default="NONE")
    cli_parser.add_argument("--payload-file", type=str, default="")
    cli_args, dummy_unknown = cli_parser.parse_known_args()

    if cli_args.worker_mode:
        def worker_main(task_type, payload_path):
            """純命令列背景工作站，具備 Nuitka 無主控台防護與持久化迴圈"""
            # 🛡️ 封裝安全輸出，徹底杜絕 Nuitka GUI 模式下 sys.stdout 為 None 造成的閃退
            def safe_emit(evt, data):
                if sys.stdout is not None:
                    try:
                        sys.stdout.write(json.dumps({"event": evt, "data": data}, ensure_ascii=False) + "\n")
                        sys.stdout.flush()
                    except Exception: pass

            try:
                # 🛡️ 跨平台核心級生命週期防護：建立獨立處理程序群組首領
                if os.name != 'nt':
                    try: os.setpgrp()
                    except Exception: pass

                # 🛡️ 安全重構編碼 (保護機制)
                if sys.stdout is not None:
                    try: sys.stdout.reconfigure(encoding='utf-8')
                    except Exception: pass
                if sys.stderr is not None:
                    try: sys.stderr.reconfigure(encoding='utf-8')
                    except Exception: pass
                
                payload_data = {}
                if payload_path and os.path.exists(payload_path):
                    try:
                        with open(payload_path, "r", encoding="utf-8") as f:
                            payload_data = json.load(f)
                    except Exception: pass

                # 🛡️ 擷取 Payload 帶來的語系設定，為背景處理程序注入多語系字典
                ui_lang = payload_data.get("ui_language", "zh-tw")
                lang_file = os.path.join("YT_Tool_Essential", "Languages", f"{ui_lang}.json")
                if os.path.exists(lang_file):
                    try:
                        with open(lang_file, "r", encoding="utf-8") as lf:
                            custom_dict = json.load(lf)
                            if isinstance(custom_dict, dict):
                                global UI_LANG_DICT
                                UI_LANG_DICT.update(custom_dict)
                    except Exception: pass

                safe_emit("LOG", f"Worker initialized with task: {task_type}, Payload status: {'Loaded' if payload_data else 'Empty'}")

                input_queue = queue.Queue()
                cancel_event = threading.Event() # 🛡️ 宣告安全煞車權杖

                def listen_stdin():
                    if sys.stdin is None: return
                    try:
                        while True:
                            line = sys.stdin.readline()
                            if line == "":  # 🛡️ 管線斷裂 (EOF)：代表父處理程序已消亡
                                cancel_event.set()
                                os._exit(0)
                                
                            input_queue.put(line)
                            try:
                                cmd_data = json.loads(line.strip())
                                if cmd_data.get("cmd") == "STOP":
                                    cancel_event.set()
                                    safe_emit("LOG", tr("收到中止指令，準備安全退出..."))
                            except Exception: pass
                    except (ValueError, OSError): # 🛡️ 捕捉 I/O 關閉例外 (連線消亡)
                        cancel_event.set()
                        os._exit(0)
                    except Exception: pass

                listener_thread = threading.Thread(target=listen_stdin, daemon=True)
                listener_thread.start()

                 # 🛡️ 任務派發路由器
                if task_type == "TEST_TASK":
                    for i in range(1, 6):
                        if cancel_event.is_set():
                            safe_emit("STOPPED", tr("測試任務已中止"))
                            return
                        safe_emit("PROGRESS", {"step": i, "total": 5, "msg": f"測試處理中 {i}/5"})
                        time.sleep(0.5)
                    safe_emit("DONE", tr("測試任務已成功完成"))

                elif task_type == "CRAWLER_TASK":
                    YTEngine.task_crawler_worker(payload_data, safe_emit, cancel_event)
                elif task_type == "DATASET_BUILD_TASK":
                    YTEngine.task_dataset_builder_worker(payload_data, safe_emit, cancel_event)
                elif task_type == "DATASET_COMPILE_TASK":
                    YTEngine.task_compile_session_worker(payload_data, safe_emit, cancel_event)
                elif task_type == "INFERENCE_TASK":
                    YTEngine.task_inference_worker(payload_data, safe_emit, cancel_event)

            except Exception as e:
                safe_emit("ERROR", f"Worker Fatal Error: {str(e)}")
                safe_emit("LOG", f"[Exception Traceback]\n{format_exc()}")
                sys.exit(1)  # 🛡️ 強制拋出非零結束碼，徹底杜絕假成功

        worker_main(cli_args.task_type, cli_args.payload_file)
        sys.exit(0)

# 🛡️ 提前執行攔截：若命中 Worker 模式，在此處即刻進入背景迴圈並退出，絕對不觸碰 PySide6
if "--worker-mode" in sys.argv:
    handle_cli_dispatch()

# =========================================================================
# 若非 Worker 模式，才安全載入 UI 函式庫，保護記憶體
# =========================================================================
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QFormLayout, QGroupBox, QPushButton, QLabel, QLineEdit, QCheckBox, 
    QComboBox, QStackedWidget, QPlainTextEdit, QProgressBar, QMessageBox,
    QScrollArea, QFileDialog, QSizePolicy, QListWidget, QListWidgetItem,
    QSlider, QColorDialog, QSpinBox, QMenu
)
from PySide6.QtCore import Qt, QObject, Signal, QRunnable, QThreadPool, QProcess, QTimer, QPoint, QEvent, QUrl
from PySide6.QtGui import QFont, QColor, QPainter, QPolygon, QFontDatabase, QIcon, QDesktopServices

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

class ConfigManager:
    def __init__(self):
        self.data = self._get_default()
        self.signals = ConfigSignals()
        import threading
        self._save_lock = threading.RLock() # 使用可重入鎖防死結
        
        # 🛡️ 擴充跨分頁同步群組 (加入未來實用的對照鍵值)
        self.group_root = ["root_workspace", "t1_root_dir", "t2_root_dir", "t3_root_dir", "t4_root_dir"]
        self.group_crawler_out = ["crawler_output_dir", "t2_out_dir"]
        self.group_dataset_out = ["dataset_output_dir", "t3_out_dir"]
        
        self.ensure_directories()
        self.load()

    def ensure_directories(self):
        os.makedirs(os.path.join(ESSENTIAL_DIR, "Languages"), exist_ok=True)
        os.makedirs(os.path.join(ESSENTIAL_DIR, "Templates"), exist_ok=True)
        os.makedirs(os.path.join(ESSENTIAL_DIR, "Binaries"), exist_ok=True)
        os.makedirs(os.path.join(ESSENTIAL_DIR, "Temp"), exist_ok=True)

    def _atomic_write_json(self, data_dict):
        """🛡️ 原子化寫入：加入重試機制與安全退回防線"""
        import time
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
            "t5_model_path": "", "t5_window_size": 60, "t5_stride": 15, 
            "t5_min_interval": 10, "t5_use_mock": True
        }

    def load(self):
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
            except Exception:
                # 🛡️ 檔案損毀自癒：將壞檔備份，並把記憶體內的預設值強制寫入
                try:
                    os.replace(CONFIG_FILE, f"{CONFIG_FILE}.corrupted")
                except Exception: pass
                self.save()
        else:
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

            elif key in self.group_crawler_out:
                for k in self.group_crawler_out: self.data[k] = value
                self.signals.sync_crawler_out.emit(value)
            elif key in self.group_dataset_out:
                for k in self.group_dataset_out: self.data[k] = value
                self.signals.sync_dataset_out.emit(value)

        # 🛡️ 智慧多語系熱更新
        if key == "ui_language":
            ui_lang = str(value).strip().lower()
            lang_file = os.path.join(ESSENTIAL_DIR, "Languages", f"{ui_lang}.json")
            if os.path.exists(lang_file):
                try:
                    with open(lang_file, "r", encoding="utf-8") as lf:
                        custom_dict = json.load(lf)
                        if isinstance(custom_dict, dict):
                            global UI_LANG_DICT
                            UI_LANG_DICT.update(custom_dict)
                except Exception: pass
            self.signals.language_changed.emit(ui_lang)

# =========================================================================
# 第三區：健全非同步調度 (TaskWorker & SubprocessWorker)
# =========================================================================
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
        from traceback import format_exc
        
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
            fin_cb(False, f"系統執行緒崩潰: {str(e)}", format_exc())

class SubprocessWorker(QObject):
    """具備生命週期監控與 NDJSON 即時通訊的防禦型處理程序封裝"""
    progress_updated = Signal(dict)
    log_updated = Signal(str)
    process_finished = Signal(bool, str)
    custom_event_emitted = Signal(str, dict)

    def __init__(self, command):
        super().__init__()
        from collections import deque
        self._is_finished_emitted = False 
        self.stderr_buffer = deque(maxlen=200)
        self.last_done_summary = ""  # ✨ 新增：用於快取 DONE 封包的摘要文字
        self.assigned_payload_path = None
        self.process = QProcess()
        self.process.setProgram(command[0])
        self.process.setArguments(command[1:])
        
        self.process.readyReadStandardOutput.connect(self.handle_stdout)
        self.process.readyReadStandardError.connect(self.handle_stderr)
        self.process.finished.connect(self.handle_finished)
        self.process.errorOccurred.connect(self.handle_error)

    def start(self):
        self.process.start()

    def request_stop(self):
        """非阻塞中斷請求 (4.0秒優雅退場緩衝)"""
        if self.process.state() == QProcess.ProcessState.Running:
            self.write_stdin({"cmd": "STOP"})
            QTimer.singleShot(4000, self._force_terminate)

    def _force_terminate(self):
        """強制拔管防線"""
        if self.process.state() == QProcess.ProcessState.Running:
            self.process.terminate()
            QTimer.singleShot(1000, self.force_kill)

    def _dispatch_line(self, text):
        """🛡️ DRY 核心：統一的 NDJSON 解碼與事件轉發器"""
        if not text: return
        packet = YTEngine.parse_ndjson_line(text)
        evt = packet.get("event")
        if evt == "PROGRESS": self.progress_updated.emit(packet.get("data", {}))
        elif evt == "DONE": 
            self.last_done_summary = str(packet.get("data", "")) # ✨ 快取摘要
            self.log_updated.emit(tr("[完成] {msg}").format(msg=self.last_done_summary))
        elif evt == "ERROR": self.log_updated.emit(tr("[錯誤] {msg}").format(msg=str(packet.get("data", ""))))
        elif evt == "LOG": self.log_updated.emit(str(packet.get("data", text)))
        else: self.custom_event_emitted.emit(evt, packet.get("data", {}))

    def force_kill(self):
        """強勢處理程序樹拔管 (無阻塞)，釋放顯示記憶體與 CPU"""
        import subprocess, os
        from PySide6.QtCore import QProcess
        if self.process.state() != QProcess.ProcessState.NotRunning:
            if os.name == 'nt':
                try:
                    pid = self.process.processId()
                    if pid > 0: # 🛡️ 嚴格防呆，防止殺除 PID 0
                        CREATE_NO_WINDOW = 0x08000000
                        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, creationflags=CREATE_NO_WINDOW)
                except Exception: pass
            else:
                try:
                    pid = self.process.processId()
                    if pid > 0:
                        import signal
                        pgid = os.getpgid(pid)
                        # 🛡️ 雙重防自殺結界：確保子程序已獨立門戶，且絕對不等於主程式群組
                        if pgid == pid and pgid != os.getpgrp():
                            os.killpg(pgid, signal.SIGKILL)
                        else:
                            self.process.kill()
                except Exception:
                    self.process.kill() # 最終退避備案
                
        if self.assigned_payload_path and os.path.exists(self.assigned_payload_path):
            try: os.remove(self.assigned_payload_path)
            except Exception: pass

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
        if not self._is_finished_emitted:
            self._is_finished_emitted = True
            self.process_finished.emit(False, full_err)

    def handle_finished(self, exit_code, exit_status):
        from PySide6.QtCore import QProcess
        if self._is_finished_emitted: return 
        self._is_finished_emitted = True
        
        if self.assigned_payload_path and os.path.exists(self.assigned_payload_path):
            try: os.remove(self.assigned_payload_path)
            except Exception: pass
            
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
            msg = tr("任務異常結束，代碼: {code}").format(code=exit_code)
        
        if not success and self.stderr_buffer:
            msg += "\n\n[詳細錯誤追蹤]:\n" + "".join(list(self.stderr_buffer)[-20:])
            
        self.process_finished.emit(success, msg)

# =========================================================================
# 第四區：通用 UI 基底與事件結界 (BaseTab & Helpers)
# =========================================================================
DARK_QSS = """
QMainWindow { background-color: #1C1C1C; }
QWidget { color: #EBEBEC; font-size: 14px; } 
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QGroupBox { border: 1px solid #444444; border-radius: 8px; margin-top: 15px; padding-top: 25px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; left: 15px; padding: 0 5px; color: #2CC985; }
QPushButton { background-color: #2B2B2B; border: 1px solid #444444; border-radius: 6px; padding: 8px; font-weight: bold;}
QPushButton:hover { background-color: #3B8E8E; border: 1px solid #2CC985; }
QPushButton:pressed { background-color: #2A6A6A; }
QPushButton:disabled { background-color: #1A1A1A; color: #666; border: 1px solid #333; }
QLineEdit, QPlainTextEdit, QComboBox { background-color: #2B2B2B; border: 1px solid #444444; border-radius: 6px; padding: 6px; }
QLineEdit:focus, QPlainTextEdit:focus { border: 1px solid #2CC985; }
QProgressBar { border: 1px solid #444444; border-radius: 6px; text-align: center; font-weight: bold; }
QProgressBar::chunk { background-color: #2CC985; border-radius: 4px; }
QCheckBox::indicator { width: 18px; height: 18px; border: 2px solid #444444; border-radius: 4px; background-color: #2B2B2B; }
QCheckBox::indicator:checked { background-color: #2CC985; border: 2px solid #2CC985; }
QScrollBar:vertical { background: #1C1C1C; width: 16px; margin: 0px; }
QScrollBar::handle:vertical { background: #444444; min-height: 30px; border-radius: 8px; margin: 2px; }
QScrollBar::handle:vertical:hover { background: #2CC985; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QScrollBar:horizontal { background: #1C1C1C; height: 16px; margin: 0px; }
QScrollBar::handle:horizontal { background: #444444; min-width: 30px; border-radius: 8px; margin: 2px; }
QScrollBar::handle:horizontal:hover { background: #2CC985; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
QListWidget::item { padding: 5px; border-radius: 4px; }
QListWidget::item:selected { background-color: #3B8E8E; color: white; }
QScrollArea > QWidget > QWidget, QScrollArea viewport { background: transparent; }
"""

from PySide6.QtGui import QPainter, QPolygon, QColor
from PySide6.QtCore import QPoint, QEvent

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
        from PySide6.QtWidgets import QSpinBox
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

    def make_path_row(self, form_layout, label_text, config_key, is_file=False, ftype="All", sync_type=None, placeholder=None):
        """DRY 核心：一鍵生成路徑綁定表單與跨分頁自動同步，支援副檔名過濾"""
        edit = QLineEdit()
        current_path = str(self.config.get(config_key) or "").strip(' "\'')
        edit.setText(current_path)
        edit.setPlaceholderText(tr(placeholder) if placeholder else tr("請輸入對應路徑..."))
        
        def on_text_changed(text):
            cleaned = YTEngine.clean_path(text)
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

    def prevent_scroll_propagation(self, widget):
        """結界防護：防止文字框滾到底時帶動外層視窗捲動"""
        old_wheel = widget.wheelEvent
        def blocked_wheel(event):
            old_wheel(event)
            event.accept()
        widget.wheelEvent = blocked_wheel

    def export_log_from_widget(self, log_widget, default_prefix):
        """✨ 通用極簡日誌安全匯出器 (DRY)"""
        import time
        content = log_widget.toPlainText().strip()
        if not content:
            from PySide6.QtWidgets import QMessageBox
            return QMessageBox.warning(self, tr("警告"), tr("目前沒有任何日誌可以匯出！"))
            
        default_filename = f"{default_prefix}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        path, dummy_filter = QFileDialog.getSaveFileName(self, tr("匯出終端日誌"), default_filename, "Text Files (*.txt)")
        
        if path:
            try:
                # 🛡️ 呼叫核心引擎原子化寫入，強制 UTF-8 避免 CP950 崩潰
                YTEngine.safe_write_bytes(path, content.encode("utf-8"))
                from PySide6.QtWidgets import QMessageBox
                QMessageBox.information(self, tr("成功"), tr("終端日誌已成功匯出至：\n{path}").format(path=path))
            except Exception as e:
                from PySide6.QtWidgets import QMessageBox
                QMessageBox.critical(self, tr("錯誤"), tr("匯出失敗：{err}").format(err=str(e)))

# =========================================================================
# 第五區：七大模組化分頁視圖
# =========================================================================
class TabGuide(BaseTab):
    def __init__(self, main_app):
        super().__init__(main_app)
        self.make_title(tr("0. 新手指南與操作旅程"))

        desc = QPlainTextEdit()
        desc.setReadOnly(True)
        
        # 🛡️ 針對隊友協作設計的高可讀性詳細教學指南
        guide_text = (
            "================================================================================\n"
            "📖 YouTube 語意資料採集與 SLM 微調終端 - 作業指南\n"
            "================================================================================\n\n"
            "【最高指導原則】\n"
            "1. 安全第一：平時採集絕不使用 Cookie；遇到機器人驗證時，嚴禁使用個人主力帳號！\n"
            "2. 保持呼吸：採集時務必維持預設的隨機休眠（12~25秒），切勿貪快導致 IP 被封鎖。\n"
            "3. 依序推進：請依照左側目錄由上至下（1 ➔ 2 ➔ 3）執行標準作業流程。\n\n"
            "--------------------------------------------------------------------------------\n"
            "📋 核心功能分頁說明\n"
            "--------------------------------------------------------------------------------\n"
            "【分頁 1：來源解析與任務佇列】\n"
            "  * 目的：低成本快速取得影片清單名冊（不消耗過多請求，幾十秒即可解析頻道）。\n"
            "  * 步驟：\n"
            "      1. 貼上目標影片、播放清單或頻道網址（例如 https://www.youtube.com/@Channel/videos）。\n"
            "      2. 點擊「🔍 解析網址並加入佇列」。\n"
            "      3. 利用上方「⚙️ 篩選」面板設定時長區間（例如 5~60 分鐘），或輸入關鍵字過濾。\n"
            "      4. 選取需要的影片，點擊「👉 傳送選取項目至採集器」；或直接點擊「🚀 傳送篩選結果至採集器」。\n\n"
            "【分頁 2：智慧篩選與慢速採集】\n"
            "  * 目的：深層檢查章節與純人工英文字幕，並以無損 JSON 格式保存中繼資料。\n"
            "  * 步驟：\n"
            "      1. 確認上方「中繼資料與字幕輸出目錄」已設定（預設為 工作目錄/Datasets_Raw）。\n"
            "      2. 確認篩選閘門：最少章節數量（預設 3）、嚴格人工英文字幕、排除直播存檔。\n"
            "      3. 點擊「▶ 開始慢速採集」，系統會自動休眠呼吸並逐一寫入合格資料。\n"
            "      4. 若需暫停，點擊「⏹ 緊急中斷」即可安全煞車，已抓取的進度不會遺失。\n\n"
            "【分頁 3：資料清洗與微調集建構】\n"
            "  * 目的：將抓下來的無損 JSON 進行滑動視窗切分與章節二分搜尋對齊，產出訓練集。\n"
            "  * 產出：train.jsonl 與 val.jsonl，供後續 SLM 模型微調工坊使用。\n\n"
            "--------------------------------------------------------------------------------\n"
            "🛡️ 帳號防護與 Cookie 深度手冊（極重要）\n"
            "--------------------------------------------------------------------------------\n"
            "Q1：Cookie 是做什麼用的？\n"
            "  * 它是你在瀏覽器登入 YouTube 後的身份憑證。攜帶 Cookie 能讓爬蟲以登入者的身份\n"
            "    索取資料，用以突破「未登入訪客驗證」與「年齡限制」。\n\n"
            "Q2：什麼時候「該用」？什麼時候「絕對不要用」？\n"
            "  * 【平常採集時】：絕對不要用！匿名抓取最安全，就算被 YouTube 節流也只會短暫鎖 IP，\n"
            "                    完全不會傷及你的 Google 帳號。\n"
            "  * 【只有在遇到】：日誌出現「Sign in to confirm you're not a bot」或目標為年齡限制\n"
            "                    影片時，才需要掛載 Cookie 進行突圍。\n\n"
            "Q3：致命風險警告：嚴禁使用主力帳號！\n"
            "  * 爬蟲屬於自動化腳本，若 YouTube 風控系統偵測到請求異常，可能會將該帳號停權！\n"
            "  * 若使用個人主要 Google 帳號，連帶的 Gmail、Google Drive、相簿可能全數損毀。\n"
            "  * 【唯一安全解法】：請註冊全新的「免洗測試小帳號」，只登入該小帳號來匯出 Cookie。\n\n"
            "Q4：如何匯出並掛載 cookies.txt？\n"
            "  步驟 1：使用瀏覽器登入你的「免洗測試小帳號」。\n"
            "  步驟 2：安裝開源擴充功能（如 Get cookies.txt LOCALLY）。\n"
            "  步驟 3：開啟 YouTube 首頁，點擊擴充功能，匯出為 Netscape 格式的文字檔。\n"
            "  步驟 4：將檔案重新命名為 cookies.txt，放入工具目錄下的：\n"
            "          YT_Tool_Essential/Binaries/cookies.txt\n"
            "  步驟 5：程式在啟動採集時會自動偵測並載入它。當日後過期失效時，重新匯出替換即可。\n\n"
            "--------------------------------------------------------------------------------\n"
            "⚠️ 常見問題與排錯指南\n"
            "--------------------------------------------------------------------------------\n"
            "1. 出現「[略過] ... 無純人工英文字幕」？\n"
            "   * 這是正常的保護機制！自動生成的字幕缺乏標點符號與大小寫，會嚴重破壞語言模型\n"
            "     的學習品質。只有創作者手動校對上傳的英文字幕才會被系統採納。\n\n"
            "2. 出現「Deprecated Feature: Support for Python 3.10...」警告？\n"
            "   * 這是 yt-dlp 印在標準錯誤輸出的非致命通知，完全不影響資料抓取，請放心忽略。\n\n"
            "3. 採集到一半被中斷或當機怎麼辦？\n"
            "   * 本工具內建 crawl_history.json 原子化紀錄庫。重新啟動後，已成功抓取的影片\n"
            "     會自動被略過，絕對不會重複抓取或覆蓋已完成的檔案。\n"
            "================================================================================"
        )
        
        desc.setPlainText(tr(guide_text))
        self.prevent_scroll_propagation(desc)
        self.layout.addWidget(desc)

class TabQueue(BaseTab):
    def __init__(self, main_app):
        super().__init__(main_app)
        self.make_title(tr("1. 來源解析與任務佇列"))

        # 🛡️ 初始化記憶體儲存區，並自動載入持久化檔案
        self.queue_data = QueueStateManager.load_queue()
        self.session_newly_added = 0
        self.session_duplicate_skipped = 0

        grp_src = QGroupBox(tr("來源網址輸入區"))
        form_src = QFormLayout(grp_src)
        self.edit_url = QPlainTextEdit()
        self.edit_url.setPlaceholderText(tr("支援單一影片、播放清單或頻道網址 (一行一個，支援貼上混合網址)"))
        self.edit_url.setMaximumHeight(100)
        self.prevent_scroll_propagation(self.edit_url)
        form_src.addRow(self.edit_url)
        
        box_opt = QHBoxLayout()
        self.cb_sort = QComboBox()
        self.cb_sort.addItem(tr("由新到舊 (預設 / Newest)"), "MODE_NEWEST")
        self.cb_sort.addItem(tr("由舊到新 (Oldest)"), "MODE_OLDEST")
        self.cb_sort.addItem(tr("隨機打亂 (Shuffle)"), "MODE_SHUFFLE")
        self.block_wheelEvent(self.cb_sort)
        
        box_opt.addWidget(QLabel(tr("佇列排序:"))); box_opt.addWidget(self.cb_sort)
        box_opt.addWidget(self.bind_check("t1_skip_history", tr("自動略過歷史紀錄 (crawl_history)")))
        
        chk_force_videos = QCheckBox(tr("自動校正為長影片 (/videos)"))
        chk_force_videos.setChecked(self.config.get("t1_force_videos", True))
        chk_force_videos.toggled.connect(lambda state: self.config.set("t1_force_videos", state))
        box_opt.addWidget(chk_force_videos)
        box_opt.addStretch() # 🛡️ 參數列加上彈性空間，把設定靠左對齊
        
        form_src.addRow(box_opt)

        # 🛡️ 獨立設立主要操作橫列
        h_parse_actions = QHBoxLayout()
        self.btn_parse = QPushButton(tr("🔍 解析網址並加入佇列"))
        self.btn_parse.setStyleSheet("color: #4AA4FF; font-weight: bold; font-size: 14px; padding: 6px;")
        self.btn_parse.clicked.connect(self.run_parse)
        
        self.btn_stop_parse = QPushButton(tr("⏹ 中斷解析"))
        self.btn_stop_parse.setStyleSheet("color: #D83C3C; font-weight: bold; font-size: 14px; padding: 6px;")
        self.btn_stop_parse.setEnabled(False)
        self.btn_stop_parse.clicked.connect(self.stop_parse)
        
        h_parse_actions.addWidget(self.btn_parse, stretch=3) # 🛡️ 設定權重，讓主要按鈕佔比較大
        h_parse_actions.addWidget(self.btn_stop_parse, stretch=1)
        form_src.addRow(h_parse_actions)
        self.layout.addWidget(grp_src)
        
        grp_q = QGroupBox(tr("佇列清單檢視"))
        vq = QVBoxLayout(grp_q)
        
        # ✨ 正式裝配進階搜尋與分頁過濾器
        self.search_widget = SearchFilterWidget(self.config, enable_batch_add=False)
        self.search_widget.signals.search_requested.connect(self.execute_search)
        self.search_widget.signals.page_display_updated.connect(self.update_list_display)
        vq.addWidget(self.search_widget)
        
        self.list_queue = QListWidget()
        self.list_queue.setMinimumHeight(250)
        self.list_queue.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.list_queue.setAutoScroll(False) # 關閉原生拖曳慣性
        self._drag_filter = LinearDragScrollFilter(self.list_queue, speed_boost=0.15)
        self.prevent_scroll_propagation(self.list_queue)
        
        # ✨ 掛載雙擊開啟網頁事件
        def open_video_url(item):
            vid = item.data(Qt.ItemDataRole.UserRole)
            if vid: QDesktopServices.openUrl(QUrl(f"https://www.youtube.com/watch?v={vid}"))
        self.list_queue.itemDoubleClicked.connect(open_video_url)

        # 覆寫按鍵事件：支援 Delete 鍵直接刪除
        old_keyPressEvent = self.list_queue.keyPressEvent
        def custom_keyPressEvent(event):
            if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
                self.remove_selected()
                event.accept()
            else:
                old_keyPressEvent(event)
        self.list_queue.keyPressEvent = custom_keyPressEvent

        # 實作右鍵選單
        self.list_queue.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        def show_context_menu(pos):
            item = self.list_queue.itemAt(pos)
            if not item: return
            menu = QMenu(self)
            action_open = menu.addAction(tr("🌐 開啟影片網頁"))
            action_copy = menu.addAction(tr("📋 複製網址"))
            menu.addSeparator()
            action_reset = menu.addAction(tr("🔄 重設狀態為待採集 (清除失敗紀錄)"))
            action_del = menu.addAction(tr("❌ 自佇列中移除"))

            action = menu.exec(self.list_queue.viewport().mapToGlobal(pos))
            if action == action_open:
                open_video_url(item)
            elif action == action_copy:
                vid = item.data(Qt.ItemDataRole.UserRole)
                if vid:
                    from PySide6.QtGui import QClipboard
                    QApplication.clipboard().setText(f"https://www.youtube.com/watch?v={vid}")
            elif action == action_reset:
                selected_items = self.list_queue.selectedItems()
                if selected_items:
                    ids_to_reset = {i.data(Qt.ItemDataRole.UserRole) for i in selected_items}
                    for q_item in self.queue_data:
                        if q_item['id'] in ids_to_reset:
                            q_item['status'] = "PENDING"
                            q_item.pop('retry_count', None) # 🛡️ 清除重試次數
                    QueueStateManager.save_queue(self.queue_data)
                    self.search_widget.trigger_search()
                    QMessageBox.information(self, tr("成功"), tr("已將選取項目的狀態重置為「待採集」。"))
        self.list_queue.customContextMenuRequested.connect(show_context_menu)
        
        vq.addWidget(self.list_queue)
        
        # 🛡️ 上層：清單資料管理列
        h_list_tools = QHBoxLayout()
        btn_import = QPushButton(tr("📥 匯入 TXT"))
        btn_import.clicked.connect(self.import_txt)
        btn_export = QPushButton(tr("📤 匯出佇列 TXT"))
        btn_export.clicked.connect(self.export_txt)
        btn_remove = QPushButton(tr("❌ 移除選取項目"))
        btn_remove.clicked.connect(self.remove_selected)
        btn_clear = QPushButton(tr("🧹 清空佇列"))
        btn_clear.setStyleSheet("color: #D83C3C;")
        btn_clear.clicked.connect(self.clear_queue)
        
        h_list_tools.addWidget(btn_import); h_list_tools.addWidget(btn_export)
        h_list_tools.addWidget(btn_remove); h_list_tools.addWidget(btn_clear)
        vq.addLayout(h_list_tools)
        
        # 🛡️ 下層：核心交付與歷史狀態列
        h_delivery_actions = QHBoxLayout()
        btn_hist_info = QPushButton(tr("📜 檢視歷史紀錄數量"))
        btn_hist_info.clicked.connect(lambda: QMessageBox.information(self, tr("歷史紀錄"), tr("目前已記錄 {count} 筆影片資料。").format(count=HistoryManager.get_history_count())))
        btn_hist_clear = QPushButton(tr("🧹 清空採集歷史"))
        btn_hist_clear.clicked.connect(self.clear_history_prompt)
        
        self.btn_send_selected = QPushButton(tr("👉 傳送選取項目至採集器"))
        self.btn_send_selected.setStyleSheet("font-size: 14px; padding: 8px; color: #4AA4FF; font-weight: bold;")
        self.btn_send_selected.clicked.connect(self.send_selected_to_crawler)
        
        self.btn_send_filtered = QPushButton(tr("🚀 傳送篩選結果至採集器"))
        self.btn_send_filtered.setStyleSheet("font-size: 14px; padding: 8px; color: #2CC985; font-weight: bold;")
        self.btn_send_filtered.clicked.connect(self.send_filtered_to_crawler)
        
        h_delivery_actions.addWidget(btn_hist_info); h_delivery_actions.addWidget(btn_hist_clear)
        h_delivery_actions.addStretch() # 🛡️ 將維護與交付按鈕物理推開
        h_delivery_actions.addWidget(self.btn_send_selected); h_delivery_actions.addWidget(self.btn_send_filtered)
        vq.addLayout(h_delivery_actions)
        
        self.layout.addWidget(grp_q)
        
        # 🛡️ 綁定跨分頁狀態同步接收器
        self.config.signals.sync_queue_item_status.connect(self.update_single_item_status)
        
        # 🛡️ 初始渲染：開啟軟體時立即顯示已存檔的清單
        self.search_widget.update_pagination_ui(self.queue_data, 200)

    def update_single_item_status(self, vid, new_status):
        """🛡️ 真相來源同步更新與 UI 就地替換"""
        target_item = None
        # 1. 更新主資料庫 (SSOT)
        for item in self.queue_data:
            if item['id'] == vid:
                item['status'] = new_status
                target_item = item
                break
                
        # 2. 同步更新搜尋過濾器的快取，確保翻頁不掉狀態
        for item in self.search_widget.all_matches:
            if item['id'] == vid:
                item['status'] = new_status
                break
                
        # 3. 保存
        QueueStateManager.save_queue(self.queue_data)
        
        # 4. 僅更新可見 UI 項目 (不重繪整個清單，消除閃爍)
        if not target_item: return
        status_map = {"PENDING": tr("待採集"), "DONE": tr("已完成"), "SKIPPED": tr("已略過"), "ERROR": tr("失敗"), "FAILED_FINAL": tr("已達重試上限")}
        tag = status_map.get(new_status, tr("待採集"))
        display_text = f"[{tag}] [{target_item['id']}] ({target_item['duration']}) {target_item['title']} - {target_item['uploader']}"
        
        for i in range(self.list_queue.count()):
            list_item = self.list_queue.item(i)
            if list_item.data(Qt.ItemDataRole.UserRole) == vid:
                list_item.setText(display_text)
                break

    def handle_custom_event(self, evt_name, data):
        """✨ 單一真相來源 (SSOT) 前景接收端：負責去重複與安全寫入磁碟"""
        if evt_name == "CHANNEL_RESOLVED":
            url = data.get("url", "")
            items = data.get("items", [])
            is_channel = data.get("is_channel", True)
            
            if items:
                seen_ids = {item['id'] for item in self.queue_data}
                added_count = 0
                dup_count = 0
                
                for item in items:
                    if item['id'] not in seen_ids:
                        self.queue_data.append(item)
                        seen_ids.add(item['id'])
                        added_count += 1
                    else:
                        dup_count += 1
                        
                # 累加至本次工作階段的統計儀表板
                self.session_newly_added += added_count
                self.session_duplicate_skipped += dup_count
                        
                if added_count > 0:
                    QueueStateManager.save_queue(self.queue_data)
                    self.search_widget.trigger_search()
                    
            if url and is_channel:
                ChannelHistoryManager.record_resolved(url)

    def stop_parse(self):
        if getattr(self, "current_worker", None) and hasattr(self.current_worker, "request_cancel"):
            self.current_worker.request_cancel()
            self.btn_stop_parse.setEnabled(False)
            self.app.status_lbl.setText(tr("正在中斷解析，請稍候..."))

    def clear_history_prompt(self):
        reply = QMessageBox.warning(self, tr("危險操作"), tr("確定要清空所有採集歷史紀錄嗎？\n清空後，未來解析將不再自動略過已處理的頻道與影片。"), QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if reply == QMessageBox.StandardButton.Yes:
            HistoryManager.clear_history()
            ChannelHistoryManager.clear_history() # 👈 修正：同步徹底清空頻道歷史
            QMessageBox.information(self, tr("成功"), tr("影片與頻道歷史紀錄已徹底清空。"))

    def _estimate_and_send(self, pending_data):
        if not pending_data:
            return QMessageBox.warning(self, tr("警告"), tr("無符合條件且尚未完成的影片可傳送！\n請修改搜尋過濾條件或在清單中選取項目。"))
            
        total_count = len(pending_data)
        sleep_min = self.config.get("sleep_min", 12)
        sleep_max = self.config.get("sleep_max", 25)
        batch_count = self.config.get("t2_batch_count", 10)
        cool_down = self.config.get("t2_cool_down_sec", 120)
        
        # 🛡️ 呼叫共用科學預估引擎
        dummy_sec, c_times, time_str = YTEngine.estimate_crawl_time(total_count, sleep_min, sleep_max, batch_count, cool_down)
        
        if total_count > 50:
            reply = QMessageBox.question(
                self, tr("時間成本預估確認"), 
                tr("本次預計傳送 {count} 部影片至採集器。\n包含 {c_times} 次深度冷卻與隨機休眠，預計耗時約 {time_str}。\n確定要傳送嗎？").format(count=total_count, c_times=c_times, time_str=time_str), 
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, 
                QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.No: return
                
        self.config.signals.send_queue_to_crawler.emit(pending_data)
        QMessageBox.information(self, tr("成功"), tr("已成功傳送 {count} 筆待處理影片至採集器！").format(count=total_count))
        self.app.select_tab("t2_crawler")

    def send_selected_to_crawler(self):
        selected_items = self.list_queue.selectedItems()
        if not selected_items:
            return QMessageBox.warning(self, tr("警告"), tr("請先在列表中以滑鼠選取想要傳送的影片！"))
            
        ids_to_send = {item.data(Qt.ItemDataRole.UserRole) for item in selected_items}
        pending_data = [dict(item) for item in self.queue_data if item['id'] in ids_to_send and item.get('status') not in ("DONE", "SKIPPED", "FAILED_FINAL")]
        self._estimate_and_send(pending_data)

    def send_filtered_to_crawler(self):
        if not self.queue_data: return QMessageBox.warning(self, tr("警告"), tr("目前佇列為空，無資料可傳送！"))
        source_list = self.search_widget.all_matches if self.search_widget.is_filtering_active() else self.queue_data
        pending_data = [dict(item) for item in source_list if item.get('status') not in ("DONE", "SKIPPED", "FAILED_FINAL")]
        self._estimate_and_send(pending_data)

    def run_parse(self):
        url_text = self.edit_url.toPlainText().strip()
        if not url_text:
            from PySide6.QtWidgets import QMessageBox
            return QMessageBox.warning(self, tr("錯誤"), tr("請先在上方輸入網址。"))
            
        sort_mode = self.cb_sort.currentData()
        skip_hist = self.config.get("t1_skip_history", False)
        force_videos = self.config.get("t1_force_videos", True)
        
        # 歸零本次解析的雙軌統計
        self.session_newly_added = 0
        self.session_duplicate_skipped = 0
        
        def on_parse_finish(success, session_results, msg):
            self.btn_stop_parse.setEnabled(False)
            
            # 🛡️ 模組二：型態安全防禦，防止 session_results 為 None 導致 TypeError
            safe_results = session_results if isinstance(session_results, list) else []
            total_parsed = len(safe_results)

            is_manual_abort = ("安全中斷" in msg or "使用者手動" in msg or "智慧熔斷器" in msg)

            # 情境 A：啟動即失敗 (如無效輸入或模組遺失)
            if not success and total_parsed == 0:
                if is_manual_abort:
                    from PySide6.QtWidgets import QMessageBox
                    QMessageBox.information(self, tr("作業中斷"), tr("解析作業已安全中斷，尚未加入任何新影片。"))
                    return ""
                return msg
            
            if sort_mode == "MODE_SHUFFLE" and safe_results:
                import random
                random.shuffle(self.queue_data)
                QueueStateManager.save_queue(self.queue_data)
                
            self.search_widget.trigger_search() 
                
            # 精確的雙軌統計回報
            final_msg = msg + "\n" + tr("本次共解析 {total} 筆影片資料 (其中 {new} 筆已加入佇列，{dup} 筆因重複已自動略過)。\n(進度已由前景安全落地儲存，支援斷點續傳)").format(
                total=total_parsed, new=self.session_newly_added, dup=self.session_duplicate_skipped
            )
            
            # 情境 C：全數順利完工
            if success and not self.config.get("auto_switch_tab"):
                from PySide6.QtWidgets import QMessageBox
                reply = QMessageBox.question(
                    self, tr("解析完成"), 
                    final_msg + "\n\n" + tr("是否立即前往「採集器」進行下載？"),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes
                )
                if reply == QMessageBox.StandardButton.Yes:
                    self.app.select_tab("t2_crawler")
                return "" 
            
            # 情境 B：中途手動中斷或熔斷，但已有資料落地
            if not success and total_parsed > 0:
                from PySide6.QtWidgets import QMessageBox
                QMessageBox.information(self, tr("作業中斷"), final_msg)
                return ""
            
            return final_msg

        self.btn_stop_parse.setEnabled(True)
        # 🛡️ 將下方傳送按鈕一併鎖定，徹底杜絕解析途中傳送半成品佇列的競態漏洞
        self.current_worker = self.app.execute_task(
            [self.btn_parse, self.btn_send_selected, self.btn_send_filtered], 
            tr("正在解析網址"),
            YTEngine.task_resolve_urls, 
            args=(url_text, sort_mode, skip_hist, force_videos), 
            succ_msg_cb=on_parse_finish,
            callbacks={
                "custom": self.handle_custom_event,
                "finished": lambda s, d: None 
            },
            next_tab_id="t2_crawler",
            is_chain=False
        )
        
        # 🛡️ 模組六：防禦回退機制，若任務啟動失敗則將中斷按鈕重設為禁用
        if not self.current_worker:
            self.btn_stop_parse.setEnabled(False)

    def execute_search(self, params):
        """處理由 SearchFilterWidget 傳來的搜尋請求"""
        filtered_data = YTEngine.search_queue_advanced(params, self.queue_data)
        self.search_widget.update_pagination_ui(filtered_data, params.get("limit_per_page", 200))

    def update_list_display(self, page_slice):
        """零延遲 0ms 記憶體切片更新 UI"""
        self.list_queue.clear()
        for item in page_slice:
            # 格式化顯示字串：[ID] (長度) 標題 - 作者
            status_map = {"PENDING": tr("待採集"), "DONE": tr("已完成"), "SKIPPED": tr("已略過"), "ERROR": tr("失敗")}
            tag = status_map.get(item.get('status', 'PENDING'), tr("待採集"))
            # 格式化顯示字串：[標籤] [ID] (長度) 標題 - 作者
            display_text = f"[{tag}] [{item['id']}] ({item['duration']}) {item['title']} - {item['uploader']}"
            list_item = QListWidgetItem(display_text)
            list_item.setData(Qt.ItemDataRole.UserRole, item['id'])
            # 加入提示框
            list_item.setToolTip(tr("雙擊可使用瀏覽器開啟此影片\nURL: {url}").format(url=item['url']))
            self.list_queue.addItem(list_item)

    def clear_queue(self):
        self.queue_data.clear()
        QueueStateManager.save_queue(self.queue_data) # 🛡️ 同步寫入硬碟
        self.search_widget.trigger_search()

    def remove_selected(self):
        selected_items = self.list_queue.selectedItems()
        if not selected_items: return
        ids_to_remove = {item.data(Qt.ItemDataRole.UserRole) for item in selected_items}
        self.queue_data = [item for item in self.queue_data if item['id'] not in ids_to_remove]
        QueueStateManager.save_queue(self.queue_data) # 🛡️ 同步寫入硬碟
        self.search_widget.trigger_search()

    def import_txt(self):
        path, dummy_filter = QFileDialog.getOpenFileName(self, tr("匯入網址清單"), "", "Text Files (*.txt);;All Files (*.*)")
        if path:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                current_text = self.edit_url.toPlainText().strip()
                self.edit_url.setPlainText((current_text + "\n" + content).strip() if current_text else content)
            except Exception as e:
                QMessageBox.critical(self, tr("錯誤"), tr("讀取檔案失敗：{err}").format(err=str(e)))

    def export_txt(self):
        if not self.queue_data:
            return QMessageBox.warning(self, tr("警告"), tr("目前佇列為空，沒有資料可匯出！"))
            
        path, dummy_filter = QFileDialog.getSaveFileName(self, tr("匯出佇列清單"), "queue_export.txt", "Text Files (*.txt)")
        if path:
            try:
                with open(path, "w", encoding="utf-8") as f:
                    for item in self.queue_data:
                        f.write(f"{item['url']}\n")
                QMessageBox.information(self, tr("成功"), tr("成功匯出 {count} 筆網址！").format(count=len(self.queue_data)))
            except Exception as e:
                QMessageBox.critical(self, tr("錯誤"), tr("讀取檔案失敗：{err}").format(err=str(e)))

class TabCrawler(BaseTab):
    def __init__(self, main_app):
        super().__init__(main_app)
        self.make_title(tr("2. 智慧篩選與慢速採集"))

        # 🛡️ 核心資料變數：強制提早至最頂端初始化，防止儀表板呼叫時暴斃
        self.pending_queue = []
        self._is_user_aborted = False

        # 狀態計數器
        self.stat_total = 0
        self.stat_pending = 0
        self.stat_success = 0
        self.stat_skipped = 0
        self.stat_error = 0

        grp_path = QGroupBox(tr("專案路徑設定"))
        form_p = QFormLayout(grp_path)
        self.make_path_row(form_p, "全域工作根目錄", "root_workspace", sync_type="root", placeholder="請選擇專案工作區...")
        self.make_path_row(form_p, "中繼資料與字幕輸出目錄", "crawler_output_dir", sync_type="crawler", placeholder="爬蟲檔案存放處...")
        self.layout.addWidget(grp_path)

        # 儀表看板
        self.lbl_queue_status = QLabel()
        self.recalculate_stats()
        self.lbl_queue_status.setStyleSheet("color: #E0C030; font-weight: bold; font-size: 15px; padding: 5px;")
        self.layout.addWidget(self.lbl_queue_status)
        
        grp_filter = QGroupBox(tr("就地過濾指標 (Gateway)"))
        form_f = QFormLayout(grp_filter)
        
        from PySide6.QtWidgets import QSpinBox
        box_len = QHBoxLayout()
        self.sp_min = QSpinBox(); self.sp_min.setRange(1, 300); self.sp_min.setSuffix(tr(" 分鐘")); self.sp_min.setValue(self.config.get("filter_min_len", 5))
        self.sp_max = QSpinBox(); self.sp_max.setRange(1, 600); self.sp_max.setSuffix(tr(" 分鐘")); self.sp_max.setValue(self.config.get("filter_max_len", 60))
        
        self.sp_min.valueChanged.connect(lambda v: self.config.set("filter_min_len", v))
        self.sp_max.valueChanged.connect(lambda v: self.config.set("filter_max_len", v))
        self.config.signals.sync_duration_filter.connect(self._sync_duration_ui)
        
        self.block_wheelEvent(self.sp_min); self.block_wheelEvent(self.sp_max)
        box_len.addWidget(QLabel(tr("下限:"))); box_len.addWidget(self.sp_min)
        box_len.addWidget(QLabel(tr("上限:"))); box_len.addWidget(self.sp_max)
        form_f.addRow(tr("影片長度限制 (已與第一頁連動):"), box_len)
        
        self.sp_chapters = QSpinBox(); self.sp_chapters.setRange(1, 50); self.sp_chapters.setValue(3)
        self.block_wheelEvent(self.sp_chapters)
        form_f.addRow(tr("最少章節數量閥值:"), self.sp_chapters)
        
        form_f.addRow(self.bind_check("t2_exclude_live", tr("強制排除直播存檔 (Live VOD) 與 Shorts")))
        form_f.addRow(self.bind_check("t2_strict_en", tr("嚴格人工英文字幕檢查 (無人工字幕則丟棄)")))
        self.layout.addWidget(grp_filter)
        
        grp_anti = QGroupBox(tr("反爬蟲排程與安全參數"))
        form_a = QFormLayout(grp_anti)
        box_sleep = QHBoxLayout()
        self.sp_sleep_min = QSpinBox(); self.sp_sleep_min.setRange(1, 100); self.sp_sleep_min.setValue(self.config.get("sleep_min", 12))
        self.sp_sleep_max = QSpinBox(); self.sp_sleep_max.setRange(1, 100); self.sp_sleep_max.setValue(self.config.get("sleep_max", 25))
        
        self.sp_sleep_min.valueChanged.connect(lambda v: self.config.set("sleep_min", v))
        self.sp_sleep_max.valueChanged.connect(lambda v: self.config.set("sleep_max", v))
        
        self.block_wheelEvent(self.sp_sleep_min); self.block_wheelEvent(self.sp_sleep_max)
        box_sleep.addWidget(QLabel(tr("隨機下限(秒):"))); box_sleep.addWidget(self.sp_sleep_min)
        box_sleep.addWidget(QLabel(tr("隨機上限(秒):"))); box_sleep.addWidget(self.sp_sleep_max)
        form_a.addRow(tr("單次下載間休眠:"), box_sleep)

        # 批次冷卻設定
        box_cool = QHBoxLayout()
        self.sp_batch_count = QSpinBox(); self.sp_batch_count.setRange(1, 100); self.sp_batch_count.setValue(self.config.get("t2_batch_count", 10))
        self.sp_cool_down = QSpinBox(); self.sp_cool_down.setRange(10, 600); self.sp_cool_down.setSuffix(tr(" 秒")); self.sp_cool_down.setValue(self.config.get("t2_cool_down_sec", 120))
        self.sp_batch_count.valueChanged.connect(lambda v: self.config.set("t2_batch_count", v))
        self.sp_cool_down.valueChanged.connect(lambda v: self.config.set("t2_cool_down_sec", v))
        self.block_wheelEvent(self.sp_batch_count); self.block_wheelEvent(self.sp_cool_down)
        
        box_cool.addWidget(QLabel(tr("每採集:"))); box_cool.addWidget(self.sp_batch_count); box_cool.addWidget(QLabel(tr("部影片，強制深度冷卻:")))
        box_cool.addWidget(self.sp_cool_down); box_cool.addStretch()
        form_a.addRow(tr("批次深度冷卻:"), box_cool)

        self.layout.addWidget(grp_anti)
        
        btn_box = QHBoxLayout()
        self.btn_start = QPushButton(tr("▶ 開始慢速採集")); self.btn_start.setStyleSheet("color: #2CC985; font-weight: bold;")
        self.btn_start.clicked.connect(self.run_task)
        self.btn_stop = QPushButton(tr("⏹ 緊急中斷")); self.btn_stop.setStyleSheet("color: #D83C3C; font-weight: bold;")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_task)
        self.btn_export = QPushButton(tr("📤 匯出終端日誌"))
        self.btn_export.clicked.connect(lambda dummy_val: self.export_log_from_widget(self.log_area, "crawler_log"))
        btn_box.addWidget(self.btn_start); btn_box.addWidget(self.btn_stop); btn_box.addWidget(self.btn_export)
        self.layout.addLayout(btn_box)

        self.log_area = QPlainTextEdit()
        self.log_area.setReadOnly(True)
        self.log_area.setMaximumBlockCount(1500) # 🛡️ 記憶體防護結界，防止無限撐爆 RAM
        self.prevent_scroll_propagation(self.log_area)
        self.layout.addWidget(self.log_area) # 🛡️ 補回遺漏的排版，讓終端日誌現身
        
        self.config.signals.send_queue_to_crawler.connect(self.receive_queue)

    def recalculate_stats(self):
        """✨ 單向推導儀表板計數器 (DRY，徹底根除數字失真)"""
        self.stat_total = len(self.pending_queue)
        self.stat_pending = sum(1 for item in self.pending_queue if item.get('status') == "PENDING")
        self.stat_success = sum(1 for item in self.pending_queue if item.get('status') == "DONE")
        self.stat_skipped = sum(1 for item in self.pending_queue if item.get('status') == "SKIPPED")
        self.stat_error = sum(1 for item in self.pending_queue if item.get('status') in ("ERROR", "FAILED_FINAL"))
        
        text = tr("佇列總數: {total}  |  待處理: {pending}  |  成功採集: {succ}  |  略過: {skip}  |  錯誤: {err}").format(
            total=self.stat_total, pending=self.stat_pending, succ=self.stat_success, skip=self.stat_skipped, err=self.stat_error)
        self.lbl_queue_status.setText(text)

    def _sync_duration_ui(self, min_val, max_val):
        """接收全域廣播，防死迴圈安全更新 UI"""
        self.sp_min.blockSignals(True)
        self.sp_max.blockSignals(True)
        self.sp_min.setValue(min_val)
        self.sp_max.setValue(max_val)
        self.sp_min.blockSignals(False)
        self.sp_max.blockSignals(False)

    def receive_queue(self, queue_list):
        existing_ids = {item['id'] for item in self.pending_queue}
        added_count = 0
        dup_count = 0
        
        for item in queue_list:
            if item['id'] not in existing_ids:
                self.pending_queue.append(item)
                existing_ids.add(item['id'])
                added_count += 1
            else:
                dup_count += 1
                
        # 🛡️ 改為單向推導
        self.recalculate_stats()
        
        msg = tr("📥 接收佇列完成：新加入 {added} 筆，略過重複 {dup} 筆，目前總計 {total} 筆待處理。").format(added=added_count, dup=dup_count, total=self.stat_pending)
        self.log_area.appendPlainText(msg)

    def stop_task(self):
        self.log_area.appendPlainText(tr("使用者請求中止，正在發送訊號..."))
        self.btn_stop.setEnabled(False) 
        self._is_user_aborted = True  # 👈 新增：標記使用者主動中斷
        if getattr(self, "current_worker", None) and hasattr(self.current_worker, 'request_stop'):
            self.current_worker.request_stop()

    def handle_custom_event(self, evt_name, data):
        """✨ 接收底層 UPDATE_STATUS，即時更新儀表板並廣播給分頁 1"""
        if evt_name == "UPDATE_STATUS":
            vid = data.get("id")
            status = data.get("status")
            
            for item in self.pending_queue:
                if item['id'] == vid:
                    # 🛡️ 實作重試計數器與 FAILED_FINAL 狀態轉換
                    if status == "ERROR":
                        item['retry_count'] = item.get('retry_count', 0) + 1
                        if item['retry_count'] >= 2:
                            status = "FAILED_FINAL"
                            self.log_area.appendPlainText(tr("⚠️ 影片 [{vid}] 已達重試上限，未來將不再嘗試。").format(vid=vid))
                    item['status'] = status
                    break
                    
            # 🛡️ 改為單向推導
            self.recalculate_stats()
            
            # 🛡️ 廣播給分頁 1 執行無閃爍就地更新
            self.config.signals.sync_queue_item_status.emit(vid, status)

    def run_task(self):
        if not self.pending_queue:
            return QMessageBox.warning(self, tr("錯誤"), tr("請先從分頁 1 傳送待處理佇列過來！"))

        # 🛡️ 四態優先權分配演算法：PENDING(0) -> ERROR(1) -> SKIPPED(2) -> DONE(3)
        def priority_key(item):
            st = item.get("status", "PENDING")
            if st == "PENDING": return 0
            if st == "ERROR": return 1
            if st == "SKIPPED": return 2
            return 3

        # 🛡️ 執行穩定排序 (影響介面儀表板與全域順序)
        self.pending_queue.sort(key=priority_key)

        # ==========================================================
        # 模組 A：先鋒部隊抽樣與標記 (Pioneer Sampling)
        # ==========================================================
        # 1. 保留原始排隊序號 (供 0% 頻道老影片互打防護使用)
        for i_idx, i_val in enumerate(self.pending_queue):
            if "_orig_idx" not in i_val: i_val["_orig_idx"] = i_idx
            
        actionable_queue = [item for item in self.pending_queue if item.get('status') in ("PENDING", "ERROR")]
        
        # 2. 以頻道分組
        uploader_groups = {}
        for item in actionable_queue:
            u_name = item.get("uploader", "Unknown")
            if u_name not in uploader_groups: uploader_groups[u_name] = []
            uploader_groups[u_name].append(item)
            
        # 3. 給予 10% 配額標籤 (保底 3 部，小頻道全數通融)
        for dummy_uname, items in uploader_groups.items():
            n_len = len(items)
            k_len = max(3, int(round(n_len * 0.1))) if n_len >= 3 else n_len
            for i_idx, item in enumerate(items):
                item["pioneer"] = (i_idx < k_len)
                
        # 4. 讓所有先鋒強制置頂排在最前面
        actionable_queue.sort(key=lambda x: (0 if x.get("pioneer") else 1, x.get("_orig_idx", 0)))
        # ==========================================================
        
        # 🛡️ 單一真相來源：原子化存檔 (消除向自己廣播的重複迴圈)
        QueueStateManager.save_queue(self.pending_queue)
        
        # ✨ 此處不需再重新萃取 actionable_queue，直接使用上方已排好的即可
        
        if not actionable_queue:
            return QMessageBox.information(self, tr("提示"), tr("目前佇列中無待處理或需重試的影片！(所有項目皆已採集完成、略過或達重試上限)"))
            
        out_dir = YTEngine.clean_path(self.config.get("crawler_output_dir"))
        if not out_dir:
            return QMessageBox.critical(self, tr("錯誤"), tr("請先設定「中繼資料與字幕輸出目錄」！"))

        # ✨ 預估時間計算
        dummy_sec, c_times, time_str = YTEngine.estimate_crawl_time(
            len(actionable_queue), 
            self.sp_sleep_min.value(), self.sp_sleep_max.value(), 
            self.sp_batch_count.value(), self.sp_cool_down.value()
        )
        
        self.log_area.appendPlainText(tr("✨ 佇列已四態重排，並同步寫入存檔。"))
        self.log_area.appendPlainText(tr("⏱️ 採集預估：本次將實質處理 {act} 部影片 (略過 {skip} 部已結案項目)。\n預計耗時約 {time_str} (含 {c_times} 次深度冷卻)。").format(
            act=len(actionable_queue), skip=len(self.pending_queue) - len(actionable_queue), 
            time_str=time_str, c_times=c_times
        ))

        # 打包 Payload (僅派發純淨清單給背景)
        payload = {
            "queue": actionable_queue,
            "out_dir": out_dir,
            "min_len": self.sp_min.value(),
            "max_len": self.sp_max.value(),
            "min_chapters": self.sp_chapters.value(),
            "exclude_live": self.config.get("t2_exclude_live", True),
            "strict_en": self.config.get("t2_strict_en", True),
            "sleep_min": self.sp_sleep_min.value(),
            "sleep_max": self.sp_sleep_max.value(),
            "batch_count": self.sp_batch_count.value(),
            "cool_down": self.sp_cool_down.value(),
            "ui_language": self.config.get("ui_language", "zh-tw") # 🛡️ 注入多語系標籤給 Worker
        }
        
        self.log_area.appendPlainText(tr("準備啟動採集引擎..."))
        cmd = YTEngine.build_worker_command("CRAWLER_TASK")
        
        def on_log(text): self.log_area.appendPlainText(text)
        def on_fin(success, msg):
            self.btn_stop.setEnabled(False)
            self.current_worker = None
            self.log_area.appendPlainText(tr("\n=== 作業結束 ===\n{msg}").format(msg=msg))

        self.btn_stop.setEnabled(True)
        
        # 🛡️ 修正：傳入的三元 lambda 判斷 success 旗標分流
        def finish_msg_handler(s, d, dummy_i):
            if s:
                self._is_user_aborted = False
                return tr("採集管線已順利完成！所有合格樣本皆已寫入 Datasets_Raw。")
                
            if getattr(self, "_is_user_aborted", False):
                self._is_user_aborted = False
                from PySide6.QtWidgets import QMessageBox
                QMessageBox.information(self, tr("作業中斷"), tr("採集作業已由使用者手動安全中斷。\n已完成的中繼資料皆已妥善保存。"))
                return ""
                
            return tr("採集作業發生異常中斷：{status}").format(status=str(d))

        self.current_worker = self.app.execute_task(
            self.btn_start, 
            tr("採集引擎執行中"), 
            cmd,  
            args=payload,
            succ_msg_cb=finish_msg_handler,
            callbacks={
                "log": on_log, 
                "finished": on_fin,
                "custom": self.handle_custom_event 
            }
        )

class TabDataset(BaseTab):
    def __init__(self, main_app):
        super().__init__(main_app)
        self.make_title(tr("3. 資料清洗與微調集建構"))
        
        grp_path = QGroupBox(tr("來源與匯出路徑"))
        form_p = QFormLayout(grp_path)
        self.make_path_row(form_p, "原始無損 JSON 來源", "crawler_output_dir", sync_type="crawler")
        self.make_path_row(form_p, "處理後 JSONL 匯出目錄", "dataset_output_dir", sync_type="dataset")
        self.layout.addWidget(grp_path)

        # 狀態儀表看板
        self.lbl_dashboard = QLabel(tr("狀態：尚未載入資料"))
        self.lbl_dashboard.setStyleSheet("color: #E0C030; font-weight: bold; font-size: 14px; padding: 5px;")
        self.layout.addWidget(self.lbl_dashboard)
        
        grp_opt = QGroupBox(tr("切分策略與過濾參數"))
        form_o = QFormLayout(grp_opt)
        
        from PySide6.QtWidgets import QSpinBox, QListWidget
        self.sp_window = QSpinBox(); self.sp_window.setRange(20, 200); self.sp_window.setValue(self.config.get("t3_window_size", 60))
        self.sp_stride = QSpinBox(); self.sp_stride.setRange(0, 100); self.sp_stride.setValue(self.config.get("t3_stride", 15))
        
        box_ratio = QHBoxLayout()
        self.sp_ratio_pos = QSpinBox(); self.sp_ratio_pos.setRange(1, 10); self.sp_ratio_pos.setValue(self.config.get("t3_ratio_pos", 1))
        self.sp_ratio_neg = QSpinBox(); self.sp_ratio_neg.setRange(0, 20); self.sp_ratio_neg.setValue(self.config.get("t3_ratio_neg", 1))
        
        self.lbl_ratio_hint = QLabel()
        self.lbl_ratio_hint.setStyleSheet("color: #4AA4FF; font-size: 12px;")
        
        def update_ratio_hint():
            p, n = self.sp_ratio_pos.value(), self.sp_ratio_neg.value()
            r = n / float(p)
            self.lbl_ratio_hint.setText(tr("提示：每 {p} 個章節片段，抽取 {n} 個無章節片段作對照 (比例 1 : {r:.2f})").format(p=p, n=n, r=r))
            
        self.sp_ratio_pos.valueChanged.connect(lambda v: [self.config.set("t3_ratio_pos", v), update_ratio_hint()])
        self.sp_ratio_neg.valueChanged.connect(lambda v: [self.config.set("t3_ratio_neg", v), update_ratio_hint()])
        update_ratio_hint()
        
        box_ratio.addWidget(QLabel(tr("正樣本 ["))); box_ratio.addWidget(self.sp_ratio_pos); box_ratio.addWidget(QLabel(tr("] : 負樣本 [")))
        box_ratio.addWidget(self.sp_ratio_neg); box_ratio.addWidget(QLabel("]")); box_ratio.addStretch()
        
        self.sp_window.valueChanged.connect(lambda v: self.config.set("t3_window_size", v))
        self.sp_stride.valueChanged.connect(lambda v: self.config.set("t3_stride", v))
        self.block_wheelEvent(self.sp_window); self.block_wheelEvent(self.sp_stride)
        self.block_wheelEvent(self.sp_ratio_pos); self.block_wheelEvent(self.sp_ratio_neg)

        form_o.addRow(tr("滑動視窗大小 (行數):"), self.sp_window)
        form_o.addRow(tr("重疊步長 (Overlap 行數):"), self.sp_stride)
        form_o.addRow(tr("動態相對配比 (正 : 負):"), box_ratio)
        form_o.addRow("", self.lbl_ratio_hint)
        
        self.chk_noise = self.bind_check("t3_noise_filter", tr("自動剔除 [Music] / [Applause] 等非語音標籤"))
        self.chk_noise.setChecked(self.config.get("t3_noise_filter", True))
        form_o.addRow(self.chk_noise)
        self.layout.addWidget(grp_opt)

        grp_compile = QGroupBox(tr("訓練集編譯與分次訓練模式"))
        form_c = QFormLayout(grp_compile)
        
        self.cb_mode = QComboBox()
        self.cb_mode.addItem(tr("全量累積編譯 (Full Recompile - 推薦，零災難性遺忘)"), "MODE_FULL")
        self.cb_mode.addItem(tr("經驗回放增量編譯 (Incremental - 混合20%舊資料)"), "MODE_INCREMENTAL")
        self.block_wheelEvent(self.cb_mode)
        
        self.sp_ratio = QSpinBox(); self.sp_ratio.setRange(50, 99); self.sp_ratio.setSuffix(tr("% (Train)")); self.sp_ratio.setValue(90)
        self.block_wheelEvent(self.sp_ratio)
        
        form_c.addRow(tr("編譯策略:"), self.cb_mode)
        form_c.addRow(tr("訓練資料佔比:"), self.sp_ratio)
        self.layout.addWidget(grp_compile)

        self.list_chunks = QListWidget()
        self.list_chunks.setMinimumHeight(150)
        self.list_chunks.setAutoScroll(False)
        self._drag_filter = LinearDragScrollFilter(self.list_chunks, speed_boost=0.15)
        self.prevent_scroll_propagation(self.list_chunks)
        self.layout.addWidget(self.list_chunks)

        self.list_chunks.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_chunks.customContextMenuRequested.connect(self.show_context_menu)

        # 🛡️ 第一階層：核心生產流水線
        h_pipeline_btns = QHBoxLayout()
        self.btn_build = QPushButton(tr("🚀 步驟一：洗淨與切塊 (僅處理新資料)"))
        self.btn_build.setStyleSheet("color: #4AA4FF; font-weight: bold; font-size: 14px;")
        self.btn_build.setFixedHeight(40)
        self.btn_build.clicked.connect(self.run_build_chunks)

        self.btn_compile = QPushButton(tr("📦 步驟二：編譯訓練集 (組裝 active_session)"))
        self.btn_compile.setStyleSheet("color: #2CC985; font-weight: bold; font-size: 14px;")
        self.btn_compile.setFixedHeight(40)
        self.btn_compile.clicked.connect(self.run_compile_session)

        h_pipeline_btns.addWidget(self.btn_build)
        h_pipeline_btns.addWidget(self.btn_compile)
        self.layout.addLayout(h_pipeline_btns)

        # 🛡️ 第二階層：輔助維護與安全工具列
        h_utility_btns = QHBoxLayout()
        btn_refresh = QPushButton(tr("🔄 掃描並同步狀態"))
        btn_refresh.clicked.connect(self.refresh_dashboard)
        
        self.btn_export = QPushButton(tr("📤 匯出終端日誌"))
        self.btn_export.clicked.connect(lambda dummy_val: self.export_log_from_widget(self.log_area, "dataset_log"))

        self.btn_stop = QPushButton(tr("⏹ 中斷當前作業"))
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("color: #D83C3C; font-weight: bold;")
        self.btn_stop.clicked.connect(self.stop_task)

        self.btn_reset_cache = QPushButton(tr("🧹 重置切塊與狀態"))
        self.btn_reset_cache.setStyleSheet("color: #E0C030; font-weight: bold;")
        self.btn_reset_cache.clicked.connect(self.reset_chunks_cache)

        h_utility_btns.addWidget(btn_refresh)
        h_utility_btns.addWidget(self.btn_export)
        h_utility_btns.addWidget(self.btn_stop)
        h_utility_btns.addStretch() # 🛡️ 高危險動作物理隔離
        h_utility_btns.addWidget(self.btn_reset_cache)
        
        self.layout.addLayout(h_utility_btns)

        self.log_area = QPlainTextEdit()
        self.log_area.setReadOnly(True)
        self.log_area.setMaximumBlockCount(1000)
        self.prevent_scroll_propagation(self.log_area)
        self.layout.addWidget(self.log_area)
        
        # 啟動時自動掃描一次
        QTimer.singleShot(200, self.refresh_dashboard)

    def refresh_dashboard(self):
        """✨ 三方狀態自癒與核對機制，刷新儀表板"""
        raw_dir = YTEngine.clean_path(self.config.get("crawler_output_dir"))
        out_dir = YTEngine.clean_path(self.config.get("dataset_output_dir"))
        
        raw_vids = set()
        if os.path.exists(raw_dir):
            for root, dummy_dirs, files in os.walk(raw_dir):
                for f in files:
                    if f.endswith(".json"):
                        # 解析檔名擷取 Video ID (假設結尾為 _vid.json)
                        base = os.path.splitext(f)[0]
                        parts = base.split('_')
                        if len(parts) > 1: raw_vids.add(parts[-1])
                        
        state_file = os.path.join(out_dir, "dataset_state.json")
        chunks_dir = os.path.join(out_dir, "video_chunks")
        state_data = {}
        state_updated = False
        
        if os.path.exists(state_file):
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    state_data = json.load(f)
            except Exception: pass

        # 🛡️ 自癒核對邏輯
        keys_to_remove = []
        for vid, info in state_data.items():
            if vid not in raw_vids:
                keys_to_remove.append(vid)
                continue
                
            chunk_file = os.path.join(chunks_dir, f"{vid}.jsonl")
            current_status = info.get("status")
            
            if current_status in ("STAGED", "TRAINED"):
                if not os.path.exists(chunk_file) or os.path.getsize(chunk_file) == 0:
                    info["status"] = "UNPROCESSED"
                    info["chunks_count"] = 0
                    state_updated = True
                    
        for vid in keys_to_remove:
            del state_data[vid]
            state_updated = True
            
        if state_updated:
            YTEngine.safe_write_bytes(state_file, json.dumps(state_data, ensure_ascii=False, indent=2).encode("utf-8"))

        raw_count = len(raw_vids)
        state_count = len(state_data)
        staged_chunks = sum(info.get("chunks_count", 0) for info in state_data.values() if info.get("status") in ("STAGED", "TRAINED"))
        pending_count = max(0, raw_count - state_count)
        
        self.lbl_dashboard.setText(tr("原始影片總數: {raw} 部  |  已完成切塊: {state} 部  |  待處理新影片: {pending} 部  |  總可用切塊: {chunks} 塊").format(
            raw=raw_count, state=state_count, pending=pending_count, chunks=staged_chunks))
            
        self.list_chunks.clear()
        for vid, info in state_data.items():
            status = info.get("status", "UNKNOWN")
            tag_color = "#D83C3C" if status == "EMPTY" else "#2CC985" if status == "TRAINED" else "#4AA4FF"
            title_str = info.get('title', "")
            display_text = f"[{status}] [{info.get('chunks_count', 0)} {tr('塊')}] {title_str}"
            
            item = QListWidgetItem(display_text)
            item.setData(Qt.ItemDataRole.UserRole, vid)
            item.setForeground(QColor(tag_color))
            # 新增 Tooltip 方便識別
            item.setToolTip(tr("影片 ID: {vid}\n狀態: {status}\n按右鍵可展開管理選單").format(vid=vid, status=status))
            self.list_chunks.addItem(item)
                
        self.log_area.appendPlainText(tr("🔄 狀態與清單已同步核對完畢。"))

    def stop_task(self):
        self.log_area.appendPlainText(tr("使用者請求中止，正在發送訊號..."))
        self.btn_stop.setEnabled(False) 
        if getattr(self, "current_worker", None) and hasattr(self.current_worker, 'request_stop'):
            self.current_worker.request_stop()

    def show_context_menu(self, pos):
        """✨ 單片重切控制選單與檔案探尋"""
        item = self.list_chunks.itemAt(pos)
        if not item: return
        vid = item.data(Qt.ItemDataRole.UserRole)
        
        from PySide6.QtWidgets import QMenu, QMessageBox
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        import os, json

        menu = QMenu(self)
        action_explore = menu.addAction(tr("🌐 在檔案總管中顯示切片檔案"))
        action_preview = menu.addAction(tr("👁️ 預覽首個切塊內容"))
        menu.addSeparator()
        action_reset = menu.addAction(tr("🔄 重新切分此部影片 (退回未處理)"))

        action = menu.exec(self.list_chunks.viewport().mapToGlobal(pos))
        
        out_dir = YTEngine.clean_path(self.config.get("dataset_output_dir"))
        chunk_file = os.path.join(out_dir, "video_chunks", f"{vid}.jsonl")

        if action == action_explore:
            if os.path.exists(chunk_file):
                # 🛡️ 安全跨平台呼叫，避免路徑溢位崩潰
                QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(chunk_file)))
            else:
                QMessageBox.warning(self, tr("警告"), tr("找不到該檔案：\n{path}").format(path=chunk_file))

        elif action == action_preview:
            if os.path.exists(chunk_file):
                try:
                    with open(chunk_file, "r", encoding="utf-8") as f:
                        first_line = f.readline()
                        if first_line:
                            data = json.loads(first_line.strip())
                            msgs = data.get("messages", [])
                            user_msg = next((m.get("content") for m in msgs if m.get("role") == "user"), tr("無題目"))
                            assistant_msg = next((m.get("content") for m in msgs if m.get("role") == "assistant"), tr("無答案"))
                            
                            preview_text = tr("【題目片段 (User)】\n{u}\n\n【標註答案 (Assistant)】\n{a}").format(u=user_msg[:300] + "...", a=assistant_msg)
                            QMessageBox.information(self, tr("切片預覽 - {vid}").format(vid=vid), preview_text)
                        else:
                            QMessageBox.warning(self, tr("警告"), tr("該切片檔案為空！"))
                except Exception as e:
                    QMessageBox.critical(self, tr("錯誤"), tr("預覽失敗：{err}").format(err=str(e)))
            else:
                QMessageBox.warning(self, tr("警告"), tr("找不到該檔案：\n{path}").format(path=chunk_file))

        elif action == action_reset:
            state_file = os.path.join(out_dir, "dataset_state.json")
            try:
                if os.path.exists(chunk_file): os.remove(chunk_file)
                if os.path.exists(state_file):
                    with open(state_file, "r", encoding="utf-8") as f: state_data = json.load(f)
                    if vid in state_data:
                        state_data[vid]["status"] = "UNPROCESSED"
                        YTEngine.safe_write_bytes(state_file, json.dumps(state_data, ensure_ascii=False, indent=2).encode("utf-8"))
                self.log_area.appendPlainText(tr("已移除單片快取並重置狀態：{vid}").format(vid=vid))
                self.refresh_dashboard()
            except Exception as e:
                QMessageBox.critical(self, tr("錯誤"), tr("重置失敗：{err}").format(err=str(e)))

    def reset_chunks_cache(self):
        """✨ 實體快取清除與狀態重置"""
        reply = QMessageBox.warning(
            self, tr("危險操作警告"), 
            tr("確定要清空所有已切塊的快取檔案嗎？\n這會將所有影片狀態重置為「待處理」，以便您套用新的視窗長度重新切塊。\n(此操作不會刪除原始 Raw JSON)"), 
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, 
            QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.No: return
        
        out_dir = YTEngine.clean_path(self.config.get("dataset_output_dir"))
        chunks_dir = os.path.join(out_dir, "video_chunks")
        session_dir = os.path.join(out_dir, "active_session")
        state_file = os.path.join(out_dir, "dataset_state.json")
        
        try:
            # 1. 刪除所有切塊與發射台
            if os.path.exists(chunks_dir): shutil.rmtree(chunks_dir, ignore_errors=True)
            if os.path.exists(session_dir): shutil.rmtree(session_dir, ignore_errors=True)
            os.makedirs(chunks_dir, exist_ok=True)
            
            # 2. 將狀態表內所有項目重置
            if os.path.exists(state_file):
                with open(state_file, "r", encoding="utf-8") as f: state_data = json.load(f)
                for vid in state_data.keys():
                    state_data[vid]["status"] = "UNPROCESSED"
                    state_data[vid]["chunks_count"] = 0
                YTEngine.safe_write_bytes(state_file, json.dumps(state_data, ensure_ascii=False, indent=2).encode("utf-8"))
                
            self.log_area.appendPlainText(tr("🧹 所有快取切塊已清空，影片狀態已全數重置為待處理。"))
            self.refresh_dashboard()
        except Exception as e:
            QMessageBox.critical(self, tr("錯誤"), tr("清空快取失敗：{err}").format(err=str(e)))

    def handle_custom_event(self, evt_name, data):
        """接收背景剛處理完的新狀態，立刻更新儀表板"""
        if evt_name == "UPDATE_DASHBOARD":
            self.refresh_dashboard()

    def run_build_chunks(self):
        raw_dir = YTEngine.clean_path(self.config.get("crawler_output_dir"))
        out_dir = YTEngine.clean_path(self.config.get("dataset_output_dir"))
        if not raw_dir or not out_dir:
            return QMessageBox.critical(self, tr("錯誤"), tr("請確認來源與匯出目錄皆已填寫！"))

        payload = {
            "raw_dir": raw_dir, "out_dir": out_dir,
            "window_size": self.sp_window.value(), "stride": self.sp_stride.value(),
            "ratio_pos": self.sp_ratio_pos.value(), "ratio_neg": self.sp_ratio_neg.value(),
            "filter_noise": self.chk_noise.isChecked()
        }
        
        self.btn_stop.setEnabled(True)
        self.log_area.appendPlainText(tr("🚀 啟動清洗與切塊管線..."))
        cmd = YTEngine.build_worker_command("DATASET_BUILD_TASK")
        
        self.current_worker = self.app.execute_task(
            [self.btn_build, self.btn_compile, self.btn_reset_cache], tr("執行切塊中"), cmd, args=payload,
            succ_msg_cb=lambda s, msg, dummy_info: msg,
            callbacks={
                "log": self.log_area.appendPlainText,
                "finished": lambda s, m: [self.btn_stop.setEnabled(False), setattr(self, 'current_worker', None)],
                "custom": self.handle_custom_event
            }
        )

    def run_compile_session(self):
        out_dir = YTEngine.clean_path(self.config.get("dataset_output_dir"))
        if not out_dir: return QMessageBox.critical(self, tr("錯誤"), tr("請確認匯出目錄已填寫！"))

        payload = {
            "out_dir": out_dir,
            "mode": self.cb_mode.currentData(),
            "train_ratio": self.sp_ratio.value()
        }
        
        self.btn_stop.setEnabled(True)
        self.log_area.appendPlainText(tr("📦 啟動動態編譯組裝器..."))
        cmd = YTEngine.build_worker_command("DATASET_COMPILE_TASK")
        
        self.current_worker = self.app.execute_task(
            [self.btn_build, self.btn_compile, self.btn_reset_cache], tr("編譯訓練集中"), cmd, args=payload,
            succ_msg_cb=lambda s, msg, dummy_info: msg,
            callbacks={
                "log": self.log_area.appendPlainText,
                "finished": lambda s, m: [self.btn_stop.setEnabled(False), setattr(self, 'current_worker', None)]
            }
        )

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
        cmd = YTEngine.build_worker_command("TEST_TASK")
        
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

class TabInference(BaseTab):
    def __init__(self, main_app):
        super().__init__(main_app)
        self.make_title(tr("5. 語意分段與推論終端"))
        
        grp_config = QGroupBox(tr("推論引擎與參數配置"))
        form_cfg = QFormLayout(grp_config)
        self.make_path_row(form_cfg, "微調權重路徑 (LoRA / GGUF)", "t5_model_path", True, "All")
        
        h_params = QHBoxLayout()
        from PySide6.QtWidgets import QSpinBox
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
        
        h_params.addWidget(QLabel(tr("視窗大小:"))); h_params.addWidget(self.sp_win)
        h_params.addWidget(QLabel(tr("重疊步長:"))); h_params.addWidget(self.sp_str)
        h_params.addWidget(QLabel(tr("章節最小間隔:"))); h_params.addWidget(self.sp_inv)
        h_params.addWidget(self.chk_mock)
        h_params.addStretch()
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
        btn_paste = QPushButton(tr("📋 貼上")); btn_paste.clicked.connect(lambda dummy_val: self.txt_input.setPlainText(QApplication.clipboard().text()))
        btn_load = QPushButton(tr("📁 載入檔案")); btn_load.clicked.connect(self.load_subtitle_file)
        btn_clear = QPushButton(tr("🧹 清空")); btn_clear.clicked.connect(self.txt_input.clear)
        btn_mock_data = QPushButton(tr("🧪 載入 Excel 範例")); btn_mock_data.clicked.connect(self.load_mock_data)
        
        h_left_tools.addWidget(btn_paste); h_left_tools.addWidget(btn_load); h_left_tools.addWidget(btn_clear)
        h_left_tools.addStretch(); h_left_tools.addWidget(btn_mock_data)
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
        self.lbl_stats.setText(tr("狀態：正在中斷推論..."))
        if getattr(self, "current_worker", None) and hasattr(self.current_worker, 'request_stop'):
            self.current_worker.request_stop()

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
        model_path = self.config.get("t5_model_path", "")
        if not use_mock and not model_path:
            return QMessageBox.critical(self, tr("錯誤"), tr("請先選擇微調權重路徑，或勾選「啟用 Mock 測試模式」。"))

        payload = {
            "raw_text": raw_text,
            "window_size": self.sp_win.value(),
            "stride": self.sp_str.value(),
            "min_interval": self.sp_inv.value(),
            "use_mock": use_mock
        }
        
        self.txt_output.clear()
        self.btn_stop.setEnabled(True)
        self.lbl_stats.setStyleSheet("color: #E0C030; font-weight: bold; padding: 4px;")
        self.lbl_stats.setText(tr("狀態：推論轉譯引擎啟動中..."))
        
        cmd = YTEngine.build_worker_command("INFERENCE_TASK")
        
        self.current_worker = self.app.execute_task(
            self.btn_infer, tr("執行智慧分段中"), cmd, args=payload,
            # 🛡️ 壓制完成對話框的干擾，完全交由 INFERENCE_RESULT 自訂事件刷新 UI
            succ_msg_cb=lambda s, msg, dummy_info: "", 
            callbacks={
                "finished": lambda s, m: [self.btn_stop.setEnabled(False), setattr(self, 'current_worker', None)],
                "custom": self.handle_custom_event
            }
        )

class TabSettings(BaseTab):
    def __init__(self, main_app):
        super().__init__(main_app)
        self.make_title(tr("6. 系統設定與外觀"))
        
        self.btn_save_top = QPushButton(tr("寫入 JSON 設定檔 (儲存所有變更)")); self.btn_save_top.clicked.connect(self.save_all)
        self.layout.addWidget(self.btn_save_top)

        grp_paths = QGroupBox(tr("專案全域工作路徑設定"))
        form_paths = QFormLayout(grp_paths)
        self.make_path_row(form_paths, "全域工作根目錄", "root_workspace", sync_type="root", placeholder="設定後將同步更新所有分頁的根目錄...")
        self.make_path_row(form_paths, "預設爬蟲輸出目錄", "crawler_output_dir", sync_type="crawler", placeholder="預設存放中繼資料與字幕的目錄...")
        self.make_path_row(form_paths, "預設資料集輸出目錄", "dataset_output_dir", sync_type="dataset", placeholder="預設存放清洗後 JSONL 的目錄...")
        self.layout.addWidget(grp_paths)
        
        grp1 = QGroupBox(tr("介面與全域行為"))
        form1 = QFormLayout(grp1)
        form1.addRow(self.bind_check("sync_paths", tr("跨分頁路徑同步")), self.bind_check("auto_switch_tab", tr("完成後自動切換分頁")))
        
        cb_lang = QComboBox()
        default_langs = ["zh-tw", "en-us"]
        lang_dir = os.path.join(os.getcwd(), ESSENTIAL_DIR, "Languages")
        if os.path.isdir(lang_dir):
            try:
                for f in os.listdir(lang_dir):
                    if f.lower().endswith(".json"):
                        lang_name = os.path.splitext(f)[0].lower()
                        if lang_name not in default_langs: default_langs.append(lang_name)
            except Exception: pass
            
        cb_lang.addItems(default_langs); cb_lang.setEditable(True)
        cb_lang.setCurrentText(self.config.get("ui_language"))

        def on_lang_change(t):
            new_lang = t.strip().lower()
            if new_lang != self.config.get("ui_language"):
                self.config.set("ui_language", new_lang)
                from PySide6.QtWidgets import QMessageBox
                reply = QMessageBox.question(self, tr("重新啟動"), tr("語言變更已保存。\n需要立即重新啟動軟體以套用完整語言介面嗎？"), QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
                if reply == QMessageBox.StandardButton.Yes:
                    self.config.save()
                    from PySide6.QtWidgets import QApplication
                    from PySide6.QtCore import QProcess
                    import sys, os
                    QApplication.quit()
                    # 🛡️ 判斷是否為打包環境，精確重啟
                    if getattr(sys, "frozen", False):
                        QProcess.startDetached(sys.executable, sys.argv[1:])
                    else:
                        QProcess.startDetached(sys.executable, [os.path.abspath(sys.argv[0])] + sys.argv[1:])
                    
        cb_lang.currentTextChanged.connect(on_lang_change)
        
        self.block_wheelEvent(cb_lang)
        
        btn_gen_raw = QPushButton(tr("📝 匯出待翻譯樣板 (raw.json)"))
        btn_gen_raw.clicked.connect(self.generate_raw_lang)
        box_lang = QHBoxLayout(); box_lang.addWidget(cb_lang); box_lang.addWidget(btn_gen_raw)
        
        cb_thread = QComboBox(); cb_thread.setEditable(True)
        max_cores = os.cpu_count() or 2
        cb_thread.addItems(["Auto"] + [str(i) for i in range(1, max_cores + 1)])
        cb_thread.setCurrentText(str(self.config.get("max_threads", "Auto")))
        self.block_wheelEvent(cb_thread)
        
        warn_lbl = QLabel(tr("⚠️ 警告：設定過高的執行緒可能導致記憶體耗盡。"))
        warn_lbl.setStyleSheet("color: #D83C3C; font-weight: bold;"); warn_lbl.setVisible(False)
        def on_thread_change():
            txt = cb_thread.currentText().strip()
            val = str(max(1, min(int(txt), max_cores))) if txt.isdigit() else "Auto"
            cb_thread.setCurrentText(val); self.config.set("max_threads", val)
            warn_lbl.setVisible(val != "Auto" and int(val) > 16)
        cb_thread.lineEdit().editingFinished.connect(on_thread_change)
        cb_thread.currentIndexChanged.connect(lambda dummy_idx: on_thread_change())
        
        form1.addRow(tr("最大算力(執行緒):"), cb_thread); form1.addRow(warn_lbl)
        
        cb_font = QComboBox()
        candidate_fonts = [
            "微軟正黑體", "Microsoft JhengHei", 
            "Noto Sans CJK TC", "Noto Sans TC", "WenQuanYi Zen Hei",
            "PingFang TC", "Heiti TC", 
            "Arial", "Consolas"
        ]
        fonts = [f for f in candidate_fonts if f in QFontDatabase.families()]
        curr_font = self.config.get("font_family", "") or "Microsoft JhengHei"
        if curr_font not in fonts: fonts.insert(0, curr_font)
        cb_font.addItems(fonts); cb_font.setCurrentText(curr_font)
        cb_font.currentTextChanged.connect(lambda t: self.config.set("font_family", t))
        self.block_wheelEvent(cb_font)
        
        form1.addRow(tr("語系 (重啟生效):"), box_lang); form1.addRow(tr("指定字體:"), cb_font)
        
        def pick_color(key, default_hex, label_title):
            init_color = QColor(self.config.get(key, default_hex))
            color = QColorDialog.getColor(init_color, self, label_title, QColorDialog.ColorDialogOption.ShowAlphaChannel)
            if color.isValid():
                self.config.set(key, color.name(QColor.NameFormat.HexArgb))
                self.app.apply_theme()
                
        btn_theme = QPushButton(tr("🎨 更改強調色")); btn_theme.clicked.connect(lambda: pick_color("ui_theme_color", "#2CC985", tr("選擇強調色")))
        btn_bg = QPushButton(tr("🎨 更改背景色")); btn_bg.clicked.connect(lambda: pick_color("ui_bg_color", "#1C1C1C", tr("選擇背景色")))
        btn_txt = QPushButton(tr("🎨 更改文字色")); btn_txt.clicked.connect(lambda: pick_color("ui_text_color", "#EBEBEC", tr("選擇文字顏色")))
        btn_wbg = QPushButton(tr("🎨 更改側邊欄背景色")); btn_wbg.clicked.connect(lambda: pick_color("ui_widget_bg_color", "#2B2B2B", tr("選擇側邊欄背景色")))
        btn_bor = QPushButton(tr("🎨 更改邊框色")); btn_bor.clicked.connect(lambda: pick_color("ui_border_color", "#444444", tr("選擇邊框與分界線顏色")))
        
        box_colors = QGridLayout()
        box_colors.addWidget(btn_theme, 0, 0); box_colors.addWidget(btn_bg, 0, 1)
        box_colors.addWidget(btn_txt, 1, 0); box_colors.addWidget(btn_wbg, 1, 1); box_colors.addWidget(btn_bor, 2, 0)
        form1.addRow(tr("自訂五維度調色盤:"), box_colors)
        self.layout.addWidget(grp1)
        
        grp_tab = QGroupBox(tr("側邊欄分頁排序與命名 (拖曳或按鈕調整排序)"))
        v_tab = QVBoxLayout(grp_tab)
        self.list_tab = QListWidget(); self.list_tab.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self.list_tab.setMinimumHeight(220); self.prevent_scroll_propagation(self.list_tab)
        self.list_tab.setSelectionRectVisible(True)
        self._drag_filter = LinearDragScrollFilter(self.list_tab, speed_boost=1.5)
        
        tab_ids = self.config.get("tab_order", [])
        names = self.config.get("tab_names", {})
        for tid in tab_ids:
            custom_name = names.get(tid)
            default_name = next((t["name"] for t in DEFAULT_TABS if t["id"] == tid), tid)
            display_name = tr(default_name) if custom_name == default_name or not custom_name else custom_name
            item = QListWidgetItem(display_name); item.setData(Qt.ItemDataRole.UserRole, tid)
            self.list_tab.addItem(item)
            
        box_t = QHBoxLayout()
        btn_up = QPushButton("▲"); btn_up.clicked.connect(lambda: UIHelper.move_list_items(self.list_tab, -1))
        btn_dn = QPushButton("▼"); btn_dn.clicked.connect(lambda: UIHelper.move_list_items(self.list_tab, 1))
        self.edit_ren = QLineEdit()
        btn_ren = QPushButton(tr("重命名")); btn_ren.clicked.connect(self.rename_tab)
        self.list_tab.itemClicked.connect(lambda i: self.edit_ren.setText(i.text()))
        box_t.addWidget(btn_up); box_t.addWidget(btn_dn); box_t.addWidget(self.edit_ren); box_t.addWidget(btn_ren)
        v_tab.addWidget(self.list_tab); v_tab.addLayout(box_t)
        self.layout.addWidget(grp_tab)
        
        grp2 = QGroupBox(tr("自訂背景與透明度"))
        form2 = QFormLayout(grp2)
        edit_bg = self.make_path_row(form2, tr("背景圖片"), "bg_image", True, "IMG")
        edit_bg.textChanged.connect(lambda dummy_val: self.config.signals.bg_changed.emit())
        
        sl_op = QSlider(Qt.Orientation.Horizontal); sl_op.setRange(0, 100); sl_op.setValue(int(self.config.get("bg_opacity", 1.0)*100))
        sl_op.valueChanged.connect(lambda v: [self.config.set("bg_opacity", v/100.0), self.app.apply_opacity()])
        sl_br = QSlider(Qt.Orientation.Horizontal); sl_br.setRange(10, 200); sl_br.setValue(int(self.config.get("bg_brightness", 0.5)*100))
        sl_br.valueChanged.connect(lambda v: [self.config.set("bg_brightness", v/100.0), self.config.signals.bg_changed.emit()])
        form2.addRow(tr("透明度:"), sl_op); form2.addRow(tr("亮度:"), sl_br)
        self.block_slider_wheel(sl_op); self.block_slider_wheel(sl_br)
        
        self.link_picker = LinkAnchorPicker(self.config.get("bg_anchor", "center"))
        self.link_picker.anchorChanged.connect(lambda a: [self.config.set("bg_anchor", a), self.config.signals.bg_changed.emit()])
        form2.addRow(tr("九宮格錨點:"), self.link_picker)
        self.layout.addWidget(grp2)
        
        self.btn_save_bottom = QPushButton(tr("寫入 JSON 設定檔 (儲存所有變更)")); self.btn_save_bottom.clicked.connect(self.save_all)
        self.layout.addWidget(self.btn_save_bottom)

    def rename_tab(self):
        row = self.list_tab.currentRow()
        if row != -1 and self.edit_ren.text().strip(): self.list_tab.item(row).setText(self.edit_ren.text().strip())

    def save_all(self):
        names = {}
        new_tab_ids = []
        for i in range(self.list_tab.count()): 
            item = self.list_tab.item(i)
            tid = item.data(Qt.ItemDataRole.UserRole)
            new_tab_ids.append(tid)
            default_name = next((t["name"] for t in DEFAULT_TABS if t["id"] == tid), tid)
            if item.text() != tr(default_name): names[tid] = item.text()
                
        self.config.set("tab_order", new_tab_ids)
        self.config.set("tab_names", names)
        self.config.save()
        self.config.signals.sidebar_update_requested.emit() # 觸發免重啟刷新
        QMessageBox.information(self, tr("完成"), tr("設定已成功保存至硬碟。側邊欄已即時更新，切換語系需重啟生效。"))

    def generate_raw_lang(self):
        source_file = sys.argv[0]
        if not source_file.endswith('.py'): source_file = os.path.join(os.getcwd(), "ChapterSlm.py")
        out_dir = os.path.join(os.getcwd(), ESSENTIAL_DIR, "Languages")
        success = YTEngine.task_generate_translation_template(source_file, out_dir)
        if success: QMessageBox.information(self, tr("成功"), tr("匯出成功！"))
        else: QMessageBox.critical(self, tr("錯誤"), tr("匯出失敗：找不到 Python 原始碼 (.py)！"))

# =========================================================================
# 第六區：主視窗核心調度器 (YTToolBoxApp)
# =========================================================================
class YTToolBoxApp(QMainWindow):
    def __init__(self, config_manager):
        super().__init__()
        self.config_mgr = config_manager
        self.thread_pool = QThreadPool()
        self._active_workers = set() # 🛡️ GC 防護結界
        
        self.setWindowTitle(tr("YT 語意採集與 SLM 微調終端"))
        self.resize(1200, 800)
        
        # 🛡️ 動態背景層掛載
        self.bg_label = QLabel(self)
        self.bg_label.lower()
        self.resize_timer = QTimer(self)
        self.resize_timer.setSingleShot(True)
        self.resize_timer.timeout.connect(self.update_bg_logic)
        self.config_mgr.signals.bg_changed.connect(lambda: self.resize_timer.start(50))
        self.config_mgr.signals.sidebar_update_requested.connect(self.rebuild_sidebar)
        
        self.init_ui()
        YTEngine.clean_temp_dir()

    def rebuild_sidebar(self):
        """動態重繪側邊欄，免重啟即時生效 (防閃爍)"""
        self.sidebar_frame.setUpdatesEnabled(False) # 🛡️ 暫停重繪，消除抖動
        tab_order = self.config_mgr.get("tab_order", [t["id"] for t in DEFAULT_TABS])
        tab_names = self.config_mgr.get("tab_names", {})
        
        # 依照 tab_order 順序，重新精確插入
        for index, tid in enumerate(tab_order):
            if tid in self.tab_btns:
                btn = self.tab_btns[tid]
                custom_name = tab_names.get(tid)
                default_name = next((t["name"] for t in DEFAULT_TABS if t["id"] == tid), tid)
                display_name = tr(default_name) if custom_name == default_name or not custom_name else custom_name
                
                btn.setText(textwrap.fill(display_name, width=22))
                self.sidebar_frame.layout().removeWidget(btn)
                # index + 1 是因為第 0 個元件是標題標籤 lbl_cat
                self.sidebar_frame.layout().insertWidget(index + 1, btn)
                
        self.sidebar_frame.setUpdatesEnabled(True)
        curr_tid = getattr(self, "current_tab_id", None)
        if curr_tid:
            self.select_tab(curr_tid)

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # 側邊欄
        self.sidebar_frame = QWidget() # 🛡️ 掛載為屬性以供 apply_opacity 調用
        self.sidebar_frame.setFixedWidth(240)
        vlay = QVBoxLayout(self.sidebar_frame)
        lbl_cat = QLabel(tr("功能目錄"))
        lbl_cat.setStyleSheet("font-size: 16px; font-weight: bold;")
        vlay.addWidget(lbl_cat)
        
        self.stacked = QStackedWidget()
        
        self.tabs = {
            "t0_guide": TabGuide(self),
            "t1_queue": TabQueue(self),
            "t2_crawler": TabCrawler(self),
            "t3_dataset": TabDataset(self),
            "t4_training": TabTraining(self),
            "t5_inference": TabInference(self),
            "t6_settings": TabSettings(self)
        }

        self.tab_btns = {}
        tab_order = self.config_mgr.get("tab_order", [t["id"] for t in DEFAULT_TABS])
        tab_names = self.config_mgr.get("tab_names", {})

        self.tab_wrappers = {} # 🛡️ 解耦容器字典
        
        for tid in tab_order:
            if tid not in self.tabs: continue
            
            custom_name = tab_names.get(tid)
            default_name = next((t["name"] for t in DEFAULT_TABS if t["id"] == tid), tid)
            display_name = tr(default_name) if custom_name == default_name or not custom_name else custom_name
            wrapped_name = textwrap.fill(display_name, width=22)
            
            btn = QPushButton(wrapped_name)
            btn.setStyleSheet("text-align: left; padding: 15px; border: none; background: transparent;")
            btn.clicked.connect(lambda dummy_checked=False, t=tid: self.select_tab(t))
            self.tab_btns[tid] = btn
            vlay.addWidget(btn)

            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(self.tabs[tid])
            self.stacked.addWidget(scroll)
            self.tab_wrappers[tid] = scroll
            
        vlay.addStretch()

        # 右側內容區
        self.content_frame = QWidget()
        content_layout = QVBoxLayout(self.content_frame)
        content_layout.addWidget(self.stacked)
        
        # 狀態列
        self.status_frame = QWidget()
        self.status_frame.setFixedHeight(45)
        slay = QHBoxLayout(self.status_frame)
        self.status_lbl = QLabel(tr("狀態：系統就緒。"))
        self.pbar = QProgressBar()
        self.pbar.setRange(0, 0)
        self.pbar.setFixedWidth(200)
        self.pbar.hide()
        slay.addWidget(self.status_lbl)
        slay.addWidget(self.pbar)
        
        content_layout.addWidget(self.status_frame)

        main_layout.addWidget(self.sidebar_frame)
        main_layout.addWidget(self.content_frame)
        
        self.apply_theme()
        if tab_order: self.select_tab(tab_order[0])
        self.update_bg_logic()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resize_timer.start(200)

    def apply_theme(self):
        c = self.config_mgr
        new_qss = DARK_QSS.replace("#2CC985", c.get("ui_theme_color", "#2CC985"))\
                          .replace("#1C1C1C", c.get("ui_bg_color", "#1C1C1C"))\
                          .replace("#EBEBEC", c.get("ui_text_color", "#EBEBEC"))\
                          .replace("#2B2B2B", c.get("ui_widget_bg_color", "#2B2B2B"))\
                          .replace("#444444", c.get("ui_border_color", "#444444"))
        self.setStyleSheet(new_qss)
        QTimer.singleShot(50, self.apply_opacity)

    def apply_opacity(self):
        """動態運算 Alpha 融合"""
        v = float(self.config_mgr.get("bg_opacity", 1.0))
        bg_hex = self.config_mgr.get("ui_bg_color", "#1C1C1C")
        widget_hex = self.config_mgr.get("ui_widget_bg_color", "#2B2B2B")
        
        def hex_to_rgba_str(h, opacity_multiplier, default_rgb_str):
            color = QColor(h)
            if color.isValid():
                final_alpha = (color.alpha() / 255.0) * opacity_multiplier
                return f"rgba({color.red()}, {color.green()}, {color.blue()}, {final_alpha})"
            return f"rgba({default_rgb_str}, {opacity_multiplier})"
            
        bg_rgba = hex_to_rgba_str(bg_hex, v, "28, 28, 28")
        widget_rgba = hex_to_rgba_str(widget_hex, v, "43, 43, 43")
        
        self.content_frame.setStyleSheet(f"background-color: {bg_rgba}; border-radius: 10px;")
        self.status_frame.setStyleSheet(f"background-color: {widget_rgba}; border-radius: 10px;")
        self.sidebar_frame.setStyleSheet(f"background-color: {widget_rgba};") # 🛡️ 套用側邊欄透明度
        # 🛡️ 強制刷新作用中按鈕的主題色
        current_tid = getattr(self, "current_tab_id", None)
        if current_tid:
            self.select_tab(current_tid)

    def update_bg_logic(self):
        """處理背景圖繪製與亮度遮罩"""
        from PySide6.QtGui import QImage, QPixmap, QPainter
        path = self.config_mgr.get("bg_image", "").strip(' "\'')
        if not os.path.exists(path): 
            self.bg_label.hide()
            return

        if getattr(self, "_cached_bg_path", "") != path or not getattr(self, "_cached_bg_img", None):
            self._cached_bg_path = path
            self._cached_bg_img = QImage(path)
        
        img = self._cached_bg_img
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0: return
        
        scaled = img.scaled(w, h, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
        b_val = float(self.config_mgr.get("bg_brightness", 0.5))
        
        tmp = QPixmap(scaled.size())
        tmp.fill(Qt.GlobalColor.transparent)
        p = QPainter(tmp)
        p.drawImage(0, 0, scaled)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceAtop)
        if b_val < 1.0: 
            p.fillRect(tmp.rect(), QColor(0, 0, 0, int(255*(1-b_val))))
        else: 
            p.fillRect(tmp.rect(), QColor(255, 255, 255, int(255*(b_val-1)/2)))
        p.end()
        
        self.bg_label.setPixmap(tmp)
        self.bg_label.setGeometry(0, 0, w, h)
        
        align_map = {
            "nw": Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, 
            "n": Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter, 
            "ne": Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight,
            "w": Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, 
            "center": Qt.AlignmentFlag.AlignCenter, 
            "e": Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            "sw": Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft, 
            "s": Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter, 
            "se": Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight
        }
        self.bg_label.setAlignment(align_map.get(self.config_mgr.get("bg_anchor", "center"), Qt.AlignmentFlag.AlignCenter))
        self.bg_label.show()
        self.bg_label.lower()

    def select_tab(self, tid):
        if tid not in self.tabs: return
        self.current_tab_id = tid # 🛡️ 記錄當前分頁錨點
        theme_color = self.config_mgr.get("ui_theme_color", "#2CC985")
        for k, b in self.tab_btns.items():
            b.setStyleSheet(f"text-align: left; padding: 15px; border: none; background: {theme_color if k == tid else 'transparent'};")
        self.stacked.setCurrentWidget(self.tab_wrappers[tid])

    def execute_task(self, btn_or_btns, msg, task_func_or_cmd, args=None, succ_msg_cb=None, callbacks=None, next_tab_id=None, is_chain=False):
        worker = None
        btns = btn_or_btns if isinstance(btn_or_btns, (list, tuple)) else ([btn_or_btns] if btn_or_btns else [])
        for b in btns: 
            if b: b.setEnabled(False)
            
        self.status_lbl.setText(tr("{message}... (準備啟動)").format(message=msg))
        self.pbar.setRange(0, 0)
        self.pbar.show()
        callbacks = callbacks or {}
        
        def common_finish(success, extra_data, extra_info, worker_ref, payload_path=None):
            self._active_workers.discard(worker_ref)
            self.pbar.hide()
            for b in btns: 
                if b: b.setEnabled(True)
            self.status_lbl.setText(tr("狀態：任務完成！") if success else tr("狀態：發生錯誤已停止。"))
            
            if "finished" in callbacks: callbacks["finished"](success, extra_data)
                
            if is_chain:
                if callable(succ_msg_cb): succ_msg_cb(success, extra_data, extra_info)
            else:
                if callable(succ_msg_cb):
                    # 🛡️ 回呼簽章相容性檢查
                    import inspect
                    try:
                        sig = inspect.signature(succ_msg_cb)
                        param_count = len(sig.parameters)
                    except (ValueError, TypeError):
                        param_count = 2
                        
                    if param_count >= 3: msg_text = succ_msg_cb(success, extra_data, extra_info)
                    else: msg_text = succ_msg_cb(extra_data, extra_info)
                    
                    if msg_text:
                        if success: QMessageBox.information(self, tr("完成"), msg_text)
                        else: QMessageBox.critical(self, tr("錯誤"), msg_text)
                        
                if success and next_tab_id and self.config_mgr.get("auto_switch_tab"):
                    self.select_tab(next_tab_id)

        try:
            payload_file = None
            if isinstance(task_func_or_cmd, list):
                cmd_copy = list(task_func_or_cmd)
                
                if isinstance(args, dict):
                    import uuid
                    temp_dir = os.path.join(ESSENTIAL_DIR, "Temp")
                    os.makedirs(temp_dir, exist_ok=True)
                    payload_file = os.path.join(temp_dir, f"payload_{uuid.uuid4().hex}.json")
                    with open(payload_file, "w", encoding="utf-8") as f:
                        json.dump(args, f, ensure_ascii=False)
                    cmd_copy.extend(["--payload-file", payload_file])

                worker = SubprocessWorker(cmd_copy)
                worker.assigned_payload_path = payload_file # 🛡️ 將生命週期綁定給 Worker
                self._active_workers.add(worker)
                
                def handle_sub_progress(prog_data):
                    curr = prog_data.get("step", 0)
                    total = prog_data.get("total", 0)
                    prog_msg = prog_data.get("msg", "")
                    if total > 0:
                        if self.pbar.maximum() != total: self.pbar.setRange(0, total)
                        self.pbar.setValue(curr)
                    else:
                        if self.pbar.maximum() != 0: self.pbar.setRange(0, 0) # 🛡️ 重置跑馬燈
                    self.status_lbl.setText(tr("{message}... ({prog_msg})").format(message=msg, prog_msg=prog_msg))
                    if "progress" in callbacks: callbacks["progress"](prog_data)

                def handle_sub_log(log_text):
                    if "log" in callbacks: callbacks["log"](log_text)

                def handle_custom(evt_name, evt_data): # 👈 新增：橋接自訂事件
                    if "custom" in callbacks: callbacks["custom"](evt_name, evt_data)

                # 🛡️ 綁定所有訊號並正式啟動子處理程序
                worker.progress_updated.connect(handle_sub_progress)
                worker.log_updated.connect(handle_sub_log)
                worker.custom_event_emitted.connect(handle_custom) # 👈 新增：綁定訊號
                worker.process_finished.connect(lambda s, msg, w=worker, p=payload_file: common_finish(s, msg, None, w, p))
                
                worker.start()
                    
                
            else:
                worker = TaskWorker(task_func_or_cmd, args or ())
                self._active_workers.add(worker)
                
                def on_prog(curr, total, prog_msg):
                    if total > 0:
                        if self.pbar.maximum() != total: self.pbar.setRange(0, total)
                        self.pbar.setValue(curr)
                    else:
                        if self.pbar.maximum() != 0: self.pbar.setRange(0, 0) # 🛡️ 重置跑馬燈
                    self.status_lbl.setText(tr("{message}... ({prog_msg})").format(message=msg, prog_msg=prog_msg))
                    if "progress" in callbacks: callbacks["progress"](curr, total, prog_msg)
                    
                worker.signals.progress.connect(on_prog)
                
                # 👈 新增：將 TaskWorker 的 custom_event 也橋接給前景回呼
                if "custom" in callbacks:
                    worker.signals.custom_event.connect(callbacks["custom"])
                    
                worker.signals.finished.connect(lambda s, d, e, w=worker: common_finish(s, d, e, w, None))
                
                _init_worker(UI_LANG_DICT)
                self.thread_pool.start(worker)
                
            return worker
            
        except Exception as e:
            for b in btns: 
                if b: b.setEnabled(True)
            self.pbar.hide()
            self.status_lbl.setText(tr("狀態：任務啟動失敗。"))
            QMessageBox.critical(self, tr("啟動錯誤"), tr("任務建立失敗：\n{err}").format(err=str(e)))
            return None

    def closeEvent(self, event):
        """🛡️ 終極防爆與優雅退場結界"""
        active_subprocesses = [w for w in list(self._active_workers) if isinstance(w, SubprocessWorker)]
        
        if active_subprocesses:
            self.status_lbl.setText(tr("正在安全終止背景處理程序，請稍候..."))
            
            for w in active_subprocesses:
                try: w.request_stop()
                except Exception: pass

            for w in active_subprocesses:
                try: 
                    if w.process.state() != QProcess.ProcessState.NotRunning:
                        w.process.terminate()
                        w.process.waitForFinished(400)
                except Exception: pass

            for w in active_subprocesses:
                try: w.force_kill()
                except Exception: pass
                
        # 🛡️ 階段四：呼叫標準煞車方法，通知所有 ThreadPool 內的純 CPU TaskWorker 準備煞車
        for w in list(self._active_workers):
            if isinstance(w, TaskWorker) and hasattr(w, 'request_cancel'):
                w.request_cancel()
                
        self.thread_pool.waitForDone(200)

        self.config_mgr.save()
        event.accept()

if __name__ == "__main__":
    multiprocessing.freeze_support()

    # 🛡️ 實作 Windows Job Object 安全結界
    if os.name == 'nt':
        import ctypes
        try:
            job = ctypes.windll.kernel32.CreateJobObjectW(None, None)
            if job:
                class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                                ("PerJobUserTimeLimit", ctypes.c_int64),
                                ("LimitFlags", ctypes.c_uint32),
                                ("MinimumWorkingSetSize", ctypes.c_size_t),
                                ("MaximumWorkingSetSize", ctypes.c_size_t),
                                ("ActiveProcessLimit", ctypes.c_uint32),
                                ("Affinity", ctypes.c_size_t),
                                ("PriorityClass", ctypes.c_uint32),
                                ("SchedulingClass", ctypes.c_uint32)]

                class IO_COUNTERS(ctypes.Structure):
                    _fields_ = [("ReadOperationCount", ctypes.c_uint64),
                                ("WriteOperationCount", ctypes.c_uint64),
                                ("OtherOperationCount", ctypes.c_uint64),
                                ("ReadTransferCount", ctypes.c_uint64),
                                ("WriteTransferCount", ctypes.c_uint64),
                                ("OtherTransferCount", ctypes.c_uint64)]

                class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                    _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                                ("IoInfo", IO_COUNTERS),
                                ("ProcessMemoryLimit", ctypes.c_size_t),
                                ("JobMemoryLimit", ctypes.c_size_t),
                                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                                ("PeakJobMemoryUsed", ctypes.c_size_t)]

                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
                JobObjectExtendedLimitInformation = 9

                info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE

                res = ctypes.windll.kernel32.SetInformationJobObject(
                    job, JobObjectExtendedLimitInformation,
                    ctypes.pointer(info), ctypes.sizeof(info))

                if res:
                    ctypes.windll.kernel32.AssignProcessToJobObject(job, ctypes.windll.kernel32.GetCurrentProcess())
                    WINDOWS_JOB_OBJECT = job  # 🛡️ 直接指派給頂層全域變數，防止被 GC 提早回收
        except Exception: pass

    app = QApplication(sys.argv)
    cfg = ConfigManager()
    win = YTToolBoxApp(cfg)
    win.show()
    sys.exit(app.exec())
