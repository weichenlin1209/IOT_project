"""
================================================================================
ChapterSlm (YT 語意資料採集與 SLM 微調終端)
================================================================================
"""

import os
import re
import sys
import json
import time
import argparse
import subprocess
import textwrap
import shutil
import multiprocessing
from pathlib import Path
from traceback import format_exc
from dotenv import load_dotenv

# 載入專案根目錄的本機環境設定；背景工作程序會繼承 HF_TOKEN。
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from .yt_tool import core_utils
from .yt_tool.config_defaults import DEFAULT_TABS
from .yt_tool.i18n import UI_LANG_DICT, _init_worker, tr
from .yt_tool.paths import CONFIG_FILE, ESSENTIAL_DIR, SOFTWARE_DIR
from .yt_tool.storage import ChannelHistoryManager, HistoryManager, QueueStateManager

# =========================================================================
# 第零區：精確 CLI 參數路由器 (環境防護與多角色派發)
# =========================================================================
import threading
import queue

# =========================================================================
# 第一區：設定總管與跨分頁通訊網 (ConfigManager & DEFAULT_TABS)
# =========================================================================
# =========================================================================
# 第二區：純粹運算核心 (YTEngine - 靜態方法與 NDJSON 封裝)
# =========================================================================
class YTEngine:
    CHAPTER_SYSTEM_PROMPT = core_utils.CHAPTER_SYSTEM_PROMPT
    canonicalize_url = staticmethod(core_utils.canonicalize_url)
    clean_path = staticmethod(core_utils.clean_path)
    is_subpath = staticmethod(core_utils.is_subpath)
    resolve_path = staticmethod(core_utils.resolve_path)
    parse_workers = staticmethod(core_utils.parse_workers)

    @staticmethod
    def get_optimal_workers(cfg_val="Auto"): return YTEngine.parse_workers(cfg_val)
    
    @staticmethod
    def get_heavy_task_workers(cfg_val="Auto"): return YTEngine.parse_workers(cfg_val)

    @staticmethod
    def increment_retry_count(item):
        try:
            retry_count = max(0, int(item.get("retry_count", 0)))
        except (TypeError, ValueError, OverflowError):
            retry_count = 0
        item["retry_count"] = retry_count + 1
        return item["retry_count"]

    safe_copy_file = staticmethod(core_utils.safe_copy_file)
    safe_write_bytes = staticmethod(core_utils.safe_write_bytes)
    parse_ndjson_line = staticmethod(core_utils.parse_ndjson_line)

    @staticmethod
    def build_worker_command(task_type, payload_file=""):
        import sys, os
        
        # 🛡️ 跨平台啟動識別：直接檢查是否為純腳本環境
        is_frozen = getattr(sys, "frozen", False) or ("__compiled__" in globals())
        
        if not is_frozen:
            cmd = [sys.executable, "-u", "-m", "crawler.application", "--worker-mode", "--task-type", task_type]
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
            target_files = []
            if source_file and os.path.exists(source_file):
                if os.path.isdir(source_file):
                    for root, dirs, files in os.walk(source_file):
                        dirs[:] = [d for d in dirs if d not in ("tests", "__pycache__", "data")]
                        for fname in sorted(files):
                            if fname.endswith(".py"):
                                target_files.append(os.path.join(root, fname))
                elif source_file.endswith(".py"):
                    target_files.append(source_file)

            if target_files:
                strings = set()
                for py_path in target_files:
                    with open(py_path, "r", encoding="utf-8") as f:
                        tree = ast.parse(f.read())

                    for node in ast.walk(tree):
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'tr':
                            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                                strings.add(node.args[0].value)
                        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "make_path_row":
                            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                                strings.add(node.args[1].value)
                            for kw in node.keywords:
                                if kw.arg == "label_text" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                    strings.add(kw.value.value)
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
            
            fallback_json = os.path.join(ESSENTIAL_DIR, "Languages", "zh-tw.json")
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

    sanitize_filename = staticmethod(core_utils.sanitize_filename)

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
            parsed = []
            req = urllib.request.Request(vtt_url, headers={'User-Agent': 'Mozilla/5.0'})
            try:
                with urllib.request.urlopen(req, timeout=5) as response:
                    data_bytes = bytearray()
                    while True:
                        if cancel_event and cancel_event.is_set(): return []
                        chunk = response.read(4096)
                        if not chunk: break
                        data_bytes.extend(chunk)
                lines = data_bytes.decode('utf-8-sig').splitlines()
                time_pattern = re.compile(r'((?:\d{1,2}:)?\d{2}:\d{2}(?:[.,]\d+)?)\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}(?:[.,]\d+)?)')
                current_start = -1.0
                current_dur = 0.0
                current_text = []

                def flush_vtt_cue():
                    if current_start >= 0 and current_text:
                        clean_t = YTEngine.clean_subtitle_text(" ".join(current_text), filter_noise=False)
                        if clean_t and (not parsed or clean_t != parsed[-1]["text"]):
                            parsed.append({"start": current_start, "duration": current_dur, "text": clean_t})

                for line in lines:
                    line = line.strip()
                    if (
                        not line or line.isdigit()
                        or line in ("WEBVTT", "NOTE", "STYLE")
                        or line.startswith(("WEBVTT ", "Kind:", "Language:", "NOTE ", "STYLE "))
                    ):
                        continue
                    match = time_pattern.search(line)
                    if match:
                        flush_vtt_cue()
                        current_text = []
                        current_start = YTEngine.timestamp_to_seconds(match.group(1))
                        end_sec = YTEngine.timestamp_to_seconds(match.group(2))
                        current_dur = max(0.0, end_sec - current_start)
                    elif '-->' not in line and current_start >= 0:
                        current_text.append(line)
                flush_vtt_cue()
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
                        return (is_err, tier, -yd, x.get("_orig_idx", 999999))
                    remain.sort(key=s_key)
                    queue_list[current_idx + 1:] = remain

        ydl_opts = {
            'quiet': True, 'no_warnings': True, 'ignoreerrors': True,
            'skip_download': True, 'writesubtitles': True, 'writeautomaticsub': (not strict_en), 'subtitleslangs': ['en', 'en-US', 'en-GB', 'en-CA']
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
                        emit_cb("LOG", tr("[略過] {log} {reason}").format(log=base_log, reason=reason))
                        update_item_status(vid, "SKIPPED", idx, is_success=False)
                        HistoryManager.record_status(vid, "SKIPPED_NO_CHAPTERS", reason)
                        continue

                    subs = info.get('subtitles') or {}
                    sub_sources = (subs,) if strict_en else (subs, info.get('automatic_captions') or {})
                    en_subs = next((src[lang] for src in sub_sources for lang in ydl_opts['subtitleslangs'] if src.get(lang)), [])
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

        if cancel_event.is_set():
            emit_cb("STOPPED", tr("採集作業已由使用者手動安全中斷。"))
        else:
            emit_cb("DONE", tr("採集作業迴圈已結束"))

    clean_subtitle_text = staticmethod(core_utils.clean_subtitle_text)
    align_chapters_to_subtitles = staticmethod(core_utils.align_chapters_to_subtitles)
    search_queue_advanced = staticmethod(core_utils.search_queue_advanced)
    slice_video_to_chunks = staticmethod(core_utils.slice_video_to_chunks)
    slice_subtitles_for_inference = staticmethod(core_utils.slice_subtitles_for_inference)
    sanitize_and_cluster_chapters = staticmethod(core_utils.sanitize_and_cluster_chapters)

    @staticmethod
    def task_dataset_builder_worker(payload, emit_cb, cancel_event):
        """🚀 工作站一：遍歷 Raw JSON、切塊並維護 dataset_state.json"""
        import os, json, time
        raw_dir = payload.get("raw_dir", "")
        out_dir = payload.get("out_dir", "")
        window_size = payload.get("window_size", 60)
        stride = payload.get("stride", 15)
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
                    chunks_payload = "\n".join(json.dumps(chunk, ensure_ascii=False) for chunk in chunks) + "\n"
                    YTEngine.safe_write_bytes(chunk_file, chunks_payload.encode("utf-8"))
                    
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
        emit_cb("UPDATE_DASHBOARD", state_data)
        if cancel_event.is_set():
            emit_cb("STOPPED", tr("切塊作業已安全中斷！已先保存 {count} 份已完成之影片切塊。").format(count=newly_built))
        else:
            emit_cb("DONE", tr("切塊作業完成！共新增 {count} 份影片切塊。").format(count=newly_built))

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
            if not new_vids:
                return emit_cb("ERROR", tr("增量編譯模式需要至少一部尚未訓練的新影片 (STAGED)！"))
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
            if not val_vids: val_vids = [train_vids.pop()] # 確保驗證集不為空且嚴格互斥

        emit_cb("LOG", tr("分流計畫：Train={train_cnt} 部, Val={val_cnt} 部").format(train_cnt=len(train_vids), val_cnt=len(val_vids)))

        def merge_chunks(vid_list, out_file):
            total_lines = 0
            tmp_file = f"{out_file}.tmp"
            try:
                with open(tmp_file, "w", encoding="utf-8") as out_f:
                    for vid in vid_list:
                        if cancel_event.is_set():
                            return None
                        chunk_path = os.path.join(chunks_dir, f"{vid}.jsonl")
                        if os.path.exists(chunk_path):
                            with open(chunk_path, "r", encoding="utf-8") as in_f:
                                content = in_f.read()
                                out_f.write(content)
                                total_lines += content.count('\n')
                os.replace(tmp_file, out_file)
                return total_lines
            except Exception:
                if os.path.exists(tmp_file):
                    try: os.remove(tmp_file)
                    except Exception: pass
                raise

        train_chunks = merge_chunks(train_vids, os.path.join(session_dir, "train.jsonl"))
        if train_chunks is None or cancel_event.is_set():
            if os.path.exists(os.path.join(session_dir, "train.jsonl.tmp")):
                try: os.remove(os.path.join(session_dir, "train.jsonl.tmp"))
                except Exception: pass
            return emit_cb("STOPPED", tr("編譯作業已由使用者安全中斷。"))

        val_chunks = merge_chunks(val_vids, os.path.join(session_dir, "val.jsonl"))
        if val_chunks is None or cancel_event.is_set():
            if os.path.exists(os.path.join(session_dir, "val.jsonl.tmp")):
                try: os.remove(os.path.join(session_dir, "val.jsonl.tmp"))
                except Exception: pass
            return emit_cb("STOPPED", tr("編譯作業已由使用者安全中斷。"))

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

    timestamp_to_seconds = staticmethod(core_utils.timestamp_to_seconds)
    seconds_to_timestamp = staticmethod(core_utils.seconds_to_timestamp)

    parse_raw_subtitles_text = staticmethod(core_utils.parse_raw_subtitles_text)
    map_predictions_to_timestamps = staticmethod(core_utils.map_predictions_to_timestamps)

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

        if not use_mock:
            emit_cb("ERROR", tr("真實權重推論引擎尚未載入實作，目前僅支援勾選 Mock 測試模式。"))
            sys.exit(1)
        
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
            
            mapped_chaps = YTEngine.map_predictions_to_timestamps(
                model_output, subtitles, chunk["window_offset"], local_count=chunk["local_count"]
            )
            all_predicted_chapters.extend(mapped_chaps)

        if cancel_event.is_set(): 
            emit_cb("STOPPED", tr("推論作業已由使用者安全中斷。"))
            sys.exit(0)

        emit_cb("LOG", tr("執行 YouTube 規範防禦與重疊聚類..."))
        final_text, final_clusters = YTEngine.sanitize_and_cluster_chapters(all_predicted_chapters, min_interval)

        emit_cb("INFERENCE_RESULT", {"text": final_text, "count": len(final_clusters)})
        emit_cb("DONE", tr("推論完成，共產出 {count} 個章節。").format(count=len(final_clusters)))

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
            multiprocessing.freeze_support()
            has_fatal_error = False
            # 🛡️ 封裝安全輸出，徹底杜絕 Nuitka GUI 模式下 sys.stdout 為 None 造成的閃退
            def safe_emit(evt, data):
                nonlocal has_fatal_error
                if evt == "ERROR":
                    has_fatal_error = True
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
                lang_file = os.path.join(ESSENTIAL_DIR, "Languages", f"{ui_lang}.json")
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
                elif task_type == "TRAINING_TASK":
                    from .yt_tool import trainer
                    trainer.task_training_worker(payload_data, safe_emit, cancel_event)
                elif task_type == "INFERENCE_TASK":
                    if payload_data.get("use_mock", True):
                        YTEngine.task_inference_worker(payload_data, safe_emit, cancel_event)
                    else:
                        from .yt_tool import inferencer
                        inferencer.task_real_inference_worker(payload_data, safe_emit, cancel_event)

                if has_fatal_error:
                    sys.exit(1)

            except Exception as e:
                safe_emit("ERROR", f"Worker Fatal Error: {str(e)}")
                safe_emit("LOG", f"[Exception Traceback]\n{format_exc()}")
                sys.exit(1)  # 🛡️ 強制拋出非零結束碼，徹底杜絕假成功

        worker_main(cli_args.task_type, cli_args.payload_file)
        sys.exit(0)

multiprocessing.freeze_support()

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
from .yt_tool.config import ConfigManager
from .yt_tool.workers import SubprocessWorker, TaskWorker, WorkerSignals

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

from .yt_tool.ui.common import (
    BaseTab,
    LinkAnchorPicker,
    LinearDragScrollFilter,
    SearchFilterSignals,
    SearchFilterWidget,
    UIHelper,
)

# =========================================================================
# 第五區：七大模組化分頁視圖
# =========================================================================
from .yt_tool.ui.tabs.guide import TabGuide


class TabQueue(BaseTab):
    def __init__(self, main_app):
        super().__init__(main_app)
        self.make_title(tr("1. 來源解析與任務佇列"))
        self._is_user_aborted = False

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
            if not item.isSelected():
                self.list_queue.clearSelection()
                item.setSelected(True)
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
            elif action == action_del:
                self.remove_selected()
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

    def _format_queue_item_text(self, item):
        status_map = {
            "PENDING": tr("待採集"),
            "DONE": tr("已完成"),
            "SKIPPED": tr("已略過"),
            "ERROR": tr("失敗"),
            "FAILED_FINAL": tr("已達重試上限"),
        }
        tag = status_map.get(item.get("status", "PENDING"), tr("待採集"))
        return f"[{tag}] [{item['id']}] ({item['duration']}) {item['title']} - {item['uploader']}"

    def update_single_item_status(self, vid, new_status):
        """🛡️ 真相來源同步更新與 UI 就地替換"""
        target_item = None
        # 1. 更新主資料庫 (SSOT)
        for item in self.queue_data:
            if item['id'] == vid:
                item['status'] = new_status
                if new_status in ("ERROR", "FAILED_FINAL"):
                    YTEngine.increment_retry_count(item)
                elif new_status == "DONE":
                    item.pop('retry_count', None)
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
        display_text = self._format_queue_item_text(target_item)
        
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
            self._is_user_aborted = True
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
        self._is_user_aborted = False
        
        def on_parse_finish(success, session_results, msg):
            self.btn_stop_parse.setEnabled(False)
            
            # 🛡️ 模組二：型態安全防禦，防止 session_results 為 None 導致 TypeError
            safe_results = session_results if isinstance(session_results, list) else []
            total_parsed = len(safe_results)

            is_manual_abort = getattr(self, "_is_user_aborted", False)
            self._is_user_aborted = False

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
            display_text = self._format_queue_item_text(item)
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
        existing_map = {item['id']: item for item in self.pending_queue}
        added_count = 0
        updated_count = 0
        dup_count = 0

        for item in queue_list:
            vid = item['id']
            if vid not in existing_map:
                self.pending_queue.append(item)
                existing_map[vid] = item
                added_count += 1
            else:
                existing_item = existing_map[vid]
                if item.get("status", "PENDING") == "PENDING" and existing_item.get("status") != "PENDING":
                    existing_item["status"] = "PENDING"
                    existing_item.pop("retry_count", None)
                    existing_item.pop("_orig_idx", None)
                    existing_item.pop("_p_processed", None)
                    existing_item.pop("pioneer", None)
                    updated_count += 1
                else:
                    dup_count += 1

        # 🛡️ 改為單向推導
        self.recalculate_stats()

        msg = tr("📥 接收佇列完成：新加入 {added} 筆，略過重複 {dup} 筆，目前總計 {total} 筆待處理。").format(added=added_count, dup=dup_count, total=self.stat_pending)
        if updated_count > 0:
            msg += "\n" + tr("🔄 已將 {updated} 筆既有項目依來源重設為待採集。").format(updated=updated_count)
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
                        retry_count = YTEngine.increment_retry_count(item)
                        if retry_count >= 2:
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
        self._is_user_aborted = False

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
            
        # 3. 給予 10% 配額標籤 (僅針對 PENDING 計算先鋒，ERROR 不得插隊)
        for dummy_uname, items in uploader_groups.items():
            pending_items = [it for it in items if it.get("status", "PENDING") == "PENDING"]
            n_len = len(pending_items)
            k_len = max(3, int(round(n_len * 0.1))) if n_len >= 3 else n_len
            for i_idx, item in enumerate(pending_items):
                item["pioneer"] = (i_idx < k_len)
            for item in items:
                if item.get("status", "PENDING") != "PENDING":
                    item["pioneer"] = False
                
        # 4. 強制確保 PENDING 永遠優先於 ERROR，內部才依先鋒與原序號排列
        actionable_queue.sort(key=lambda x: (0 if x.get("status", "PENDING") == "PENDING" else 1, 0 if x.get("pioneer") else 1, x.get("_orig_idx", 0)))
        # ==========================================================
        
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
        
        self.log_area.appendPlainText(tr("✨ 佇列已四態重排。"))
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
            if getattr(self, "_is_user_aborted", False):
                self._is_user_aborted = False
                QMessageBox.information(self, tr("作業中斷"), tr("採集作業已由使用者手動安全中斷。\n已完成的中繼資料皆已妥善保存。"))
                return ""

            if s:
                return tr("採集管線已順利完成！所有合格樣本皆已寫入 Datasets_Raw。")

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
        if not self.current_worker:
            self.btn_stop.setEnabled(False)

class TabDataset(BaseTab):
    def __init__(self, main_app):
        super().__init__(main_app)
        self.make_title(tr("3. 資料清洗與微調集建構"))
        self._is_user_aborted = False
        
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
        self.bind_window_stride_guard(self.sp_window, self.sp_stride)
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
        saved_mode_idx = self.cb_mode.findData(self.config.get("t3_compile_mode", "MODE_FULL"))
        if saved_mode_idx >= 0:
            self.cb_mode.setCurrentIndex(saved_mode_idx)
        self.cb_mode.currentIndexChanged.connect(lambda dummy_idx: self.config.set("t3_compile_mode", self.cb_mode.currentData()))
        self.block_wheelEvent(self.cb_mode)
        
        self.sp_ratio = QSpinBox(); self.sp_ratio.setRange(50, 99); self.sp_ratio.setSuffix(tr("% (Train)")); self.sp_ratio.setValue(self.get_safe_int("t3_train_ratio", 90))
        self.sp_ratio.valueChanged.connect(lambda v: self.config.set("t3_train_ratio", v))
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
        self.btn_refresh = QPushButton(tr("🔄 掃描並同步狀態"))
        self.btn_refresh.clicked.connect(self.refresh_dashboard)
        
        self.btn_export = QPushButton(tr("📤 匯出終端日誌"))
        self.btn_export.clicked.connect(lambda dummy_val: self.export_log_from_widget(self.log_area, "dataset_log"))

        self.btn_stop = QPushButton(tr("⏹ 中斷當前作業"))
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("color: #D83C3C; font-weight: bold;")
        self.btn_stop.clicked.connect(self.stop_task)

        self.btn_reset_cache = QPushButton(tr("🧹 重置切塊與狀態"))
        self.btn_reset_cache.setStyleSheet("color: #E0C030; font-weight: bold;")
        self.btn_reset_cache.clicked.connect(self.reset_chunks_cache)

        h_utility_btns.addWidget(self.btn_refresh)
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
        
        if not out_dir:
            self.lbl_dashboard.setText(tr("狀態：尚未設定資料集輸出目錄"))
            self.list_chunks.clear()
            return
        raw_dir_ready = bool(raw_dir) and os.path.isdir(raw_dir)
        raw_vids = set()
        if raw_dir_ready:
            for root, dummy_dirs, files in os.walk(raw_dir):
                for f in files:
                    if f.endswith(".json"):
                        # 解析檔名擷取 Video ID (假設結尾為 _vid.json)
                        base = os.path.splitext(f)[0]
                        m_vid = re.search(r'_([A-Za-z0-9_-]{11})$', base)
                        if m_vid:
                            raw_vids.add(m_vid.group(1))
                        elif '_' in base:
                            raw_vids.add(base.rsplit('_', 1)[-1])
                        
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
            if raw_dir_ready and vid not in raw_vids:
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
        state_count = sum(1 for info in state_data.values() if info.get("status") in ("STAGED", "TRAINED"))
        staged_chunks = sum(info.get("chunks_count", 0) for info in state_data.values() if info.get("status") in ("STAGED", "TRAINED"))
        pending_count = sum(1 for vid in raw_vids if state_data.get(vid, {}).get("status") not in ("STAGED", "TRAINED", "EMPTY"))
        
        if raw_dir_ready:
            self.lbl_dashboard.setText(tr("原始影片總數: {raw} 部  |  已完成切塊: {state} 部  |  待處理新影片: {pending} 部  |  總可用切塊: {chunks} 塊").format(
                raw=raw_count, state=state_count, pending=pending_count, chunks=staged_chunks))
        else:
            self.lbl_dashboard.setText(tr("原始資料目錄未設定或不存在（已保留既有切塊狀態）  |  已完成切塊: {state} 部  |  總可用切塊: {chunks} 塊").format(
                state=state_count, chunks=staged_chunks))
            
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
        self._is_user_aborted = True
        if getattr(self, "current_worker", None) and hasattr(self.current_worker, 'request_stop'):
            self.current_worker.request_stop()

    def _dataset_finish_msg(self, s, d, dummy_i):
        if getattr(self, "_is_user_aborted", False):
            self._is_user_aborted = False
            QMessageBox.information(self, tr("作業中斷"), str(d) if d else tr("作業已由使用者安全中斷。"))
            return ""
        return str(d) if d else ""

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
            if getattr(self, "current_worker", None):
                QMessageBox.warning(self, tr("警告"), tr("背景作業正在執行中，請先中斷或等待作業完成後再重置單片狀態。"))
                return
            state_file = os.path.join(out_dir, "dataset_state.json")
            try:
                if os.path.exists(chunk_file): os.remove(chunk_file)
                if os.path.exists(state_file):
                    with open(state_file, "r", encoding="utf-8") as f: state_data = json.load(f)
                    if vid in state_data:
                        state_data[vid]["status"] = "UNPROCESSED"
                        state_data[vid]["chunks_count"] = 0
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
        if not out_dir:
            return QMessageBox.warning(self, tr("警告"), tr("尚未設定資料集匯出目錄，無法執行重置操作！"))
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
            "filter_noise": self.chk_noise.isChecked(),
            "ui_language": self.config.get("ui_language", "zh-tw")
        }
        
        self._is_user_aborted = False
        self.btn_stop.setEnabled(True)
        self.log_area.appendPlainText(tr("🚀 啟動清洗與切塊管線..."))
        cmd = YTEngine.build_worker_command("DATASET_BUILD_TASK")
        
        self.current_worker = self.app.execute_task(
            [self.btn_build, self.btn_compile, self.btn_reset_cache, self.btn_refresh], tr("執行切塊中"), cmd, args=payload,
            succ_msg_cb=self._dataset_finish_msg,
            callbacks={
                "log": self.log_area.appendPlainText,
                "finished": lambda s, m: [self.btn_stop.setEnabled(False), setattr(self, 'current_worker', None)],
                "custom": self.handle_custom_event
            }
        )
        if not self.current_worker:
            self.btn_stop.setEnabled(False)

    def run_compile_session(self):
        out_dir = YTEngine.clean_path(self.config.get("dataset_output_dir"))
        if not out_dir: return QMessageBox.critical(self, tr("錯誤"), tr("請確認匯出目錄已填寫！"))

        payload = {
            "out_dir": out_dir,
            "mode": self.cb_mode.currentData(),
            "train_ratio": self.sp_ratio.value(),
            "ui_language": self.config.get("ui_language", "zh-tw")
        }
        
        self._is_user_aborted = False
        self.btn_stop.setEnabled(True)
        self.log_area.appendPlainText(tr("📦 啟動動態編譯組裝器..."))
        cmd = YTEngine.build_worker_command("DATASET_COMPILE_TASK")
        
        self.current_worker = self.app.execute_task(
            [self.btn_build, self.btn_compile, self.btn_reset_cache, self.btn_refresh], tr("編譯訓練集中"), cmd, args=payload,
            succ_msg_cb=self._dataset_finish_msg,
            callbacks={
                "log": self.log_area.appendPlainText,
                "finished": lambda s, m: [self.btn_stop.setEnabled(False), setattr(self, 'current_worker', None)],
                "custom": self.handle_custom_event
            }
        )
        if not self.current_worker:
            self.btn_stop.setEnabled(False)

from .yt_tool.ui.tabs.training import TabTraining


from .yt_tool.ui.tabs.inference import TabInference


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
        lang_dir = os.path.join(ESSENTIAL_DIR, "Languages")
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
            if not new_lang:
                cb_lang.setCurrentText(self.config.get("ui_language", "zh-tw"))
                return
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
                    if getattr(sys, "frozen", False) or ("__compiled__" in globals()):
                        QProcess.startDetached(sys.executable, sys.argv[1:])
                    else:
                        main_script = os.path.join(str(SOFTWARE_DIR.parent), "main.py")
                        QProcess.startDetached(sys.executable, [main_script] + sys.argv[1:])
                    
        cb_lang.lineEdit().editingFinished.connect(lambda: on_lang_change(cb_lang.currentText()))
        cb_lang.currentIndexChanged.connect(lambda dummy_idx: on_lang_change(cb_lang.currentText()))
        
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
        source_file = str(SOFTWARE_DIR)
        out_dir = os.path.join(ESSENTIAL_DIR, "Languages")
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
        self.engine = YTEngine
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
        if path and not os.path.isabs(path):
            path = os.path.join(str(SOFTWARE_DIR), path)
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

        def set_widgets_enabled(enabled):
            for b in btns:
                if b:
                    b.setEnabled(enabled)
                    if hasattr(b, "browse_btn") and b.browse_btn:
                        b.browse_btn.setEnabled(enabled)

        set_widgets_enabled(False)
            
        self.status_lbl.setText(tr("{message}... (準備啟動)").format(message=msg))
        self.pbar.setRange(0, 0)
        self.pbar.show()
        callbacks = callbacks or {}
        
        def common_finish(success, extra_data, extra_info, worker_ref, payload_path=None):
            self._active_workers.discard(worker_ref)
            self.pbar.hide()
            set_widgets_enabled(True)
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
                if not (getattr(sys, "frozen", False) or ("__compiled__" in globals())):
                    worker.process.setWorkingDirectory(str(SOFTWARE_DIR.parent))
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
            set_widgets_enabled(True)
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
