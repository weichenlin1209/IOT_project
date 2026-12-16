"""Low-coupling utility functions shared by the application and workers."""

import bisect
import html
import json
import os
import random
import re
import shutil
import sys
import threading
import time
import urllib.parse
import unicodedata

from .i18n import tr


def canonicalize_url(url, force_videos=True):
    """模組一：網址正規化與剪枝器 (精確分流，絕不誤殺單一影片與清單)"""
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


def clean_path(path_str):
    """🛡️ 原汁原味的極致淨化：徹底剝除引號並規範化路徑"""
    raw_text = str(path_str).strip(' "\'')
    if not raw_text: return ""
    return os.path.normpath(raw_text)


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


def resolve_path(base_path, input_path):
    clean_input = clean_path(input_path)
    return clean_input if os.path.isabs(clean_input) else os.path.join(base_path, clean_input)


def parse_workers(cfg_val):
    total = os.cpu_count() or 2
    if str(cfg_val).lower() == "auto" or not str(cfg_val).strip().isdigit():
        return max(1, total - 1) if total <= 4 else (total - 2 if total <= 8 else max(4, total - 4))
    return max(1, int(cfg_val))


def safe_copy_file(src_path, dst_path):
    tmp_path = f"{dst_path}.tmp"
    shutil.copy2(src_path, tmp_path)
    os.replace(tmp_path, dst_path)


def safe_write_bytes(dst_path, byte_data):
    tmp_path = f"{dst_path}.tmp"
    with open(tmp_path, "wb") as f: f.write(byte_data)
    os.replace(tmp_path, dst_path)


def parse_ndjson_line(line_str):
    try: return json.loads(line_str.strip())
    except Exception: return {"event": "UNKNOWN", "data": line_str.strip()}


def sanitize_filename(name, max_len=30, default_fallback="Untitled"):
    """🛡️ Windows 嚴格檔名淨化：防止 MAX_PATH 與保留字元崩潰，具備空字串防護"""
    clean_name = re.sub(r'[\\/*?:"<>|\r\n]+', "_", str(name))
    clean_name = clean_name.strip('. ')
    if clean_name.upper() in ["CON", "PRN", "AUX", "NUL"] or clean_name.upper().startswith("COM") or clean_name.upper().startswith("LPT"):
        clean_name = "_" + clean_name
        
    clean_name = clean_name[:max_len].strip()
    # 若淨化後變為空字串，強制給予保底名稱，防止路徑穿透
    return clean_name if clean_name else default_fallback


def timestamp_to_seconds(t_str):
    """✨ 通用時間碼轉換器：支援時、分、秒、點號與逗號毫秒"""
    if not t_str: return 0.0
    parts = t_str.strip().replace(',', '.').split(':')
    sec = 0.0
    for idx, p in enumerate(reversed(parts)):
        try: sec += float(p) * (60 ** idx)
        except ValueError: pass
    return sec


def seconds_to_timestamp(sec_float, force_hours=False):
    """✨ 通用秒數格式化器：產出標準 YouTube 說明欄時間碼"""
    total_sec = max(0, int(round(sec_float)))
    m, s = divmod(total_sec, 60)
    h, m = divmod(m, 60)
    if h > 0 or force_hours:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


CHAPTER_SYSTEM_PROMPT = (
    "You are an expert video editor. Analyze the subtitle lines and identify where new chapters begin "
    "by outputting their local line index and a concise, specific title. Do not repeat the same or a near-identical "
    "title in consecutive chapter entries; keep continuous discussion of the same subtopic in one chapter, and use "
    "more specific wording when the topic changes. If no new chapter starts in this segment, output None."
)


def clean_subtitle_text(text, filter_noise=True):
    """🛡️ 文字純化器：解碼 HTML 實體、剝除排版標籤與零寬字元，可選剔除音樂標籤"""
    cleaned = html.unescape(str(text))
    cleaned = re.sub(r'</?[a-zA-Z][^>]*>|<\d{1,2}:\d{2}[^>]*>', '', cleaned)
    cleaned = cleaned.replace('\u200b', '').replace('\ufeff', '').replace('\u00a0', ' ').replace('\n', ' ')
    if filter_noise:
        # 移除 [Music], [Applause], ♪ 等標籤
        cleaned = re.sub(r'\[.*?\]', '', cleaned)
        cleaned = cleaned.replace('♪', '')
    return re.sub(r'\s+', ' ', cleaned).strip()


def align_chapters_to_subtitles(chapters, subtitles):
    """✨ 二分搜尋章節錨定：以 O(log N) 毫秒級速度找出章節對應的字幕行號"""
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
            clean_title = clean_subtitle_text(chap.get('title', ''), filter_noise=False)
            alignment[target_idx] = clean_title if clean_title else 'Untitled Chapter'
            
    return alignment


def search_queue_advanced(params, queue_data):
    """✨ 零延遲進階記憶體搜尋引擎 (支援 +必含 / -排除 / "精確" / 時長過濾)"""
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


def slice_video_to_chunks(video_data, window_size, stride, ratio_pos, ratio_neg, filter_noise):
    """✨ 雙軌滑動視窗切分：先純化過濾再對齊，杜絕跳號斷層與章節吞噬"""
    raw_subtitles = video_data.get('subtitles', [])
    chapters = video_data.get('chapters', [])
    if not raw_subtitles: return []

    subtitles = []
    for sub in raw_subtitles:
        clean_text = clean_subtitle_text(sub.get('text', ''), filter_noise)
        if clean_text:
            subtitles.append({"start": sub.get('start', 0.0), "text": clean_text})
    if not subtitles: return []

    alignment = align_chapters_to_subtitles(chapters, subtitles)
    pos_chunks, neg_chunks = [], []
    total_subs = len(subtitles)
    step = max(1, window_size - stride)

    for start_idx in range(0, total_subs, step):
        end_idx = min(start_idx + window_size, total_subs)
        chunk_subs = subtitles[start_idx:end_idx]
        user_content_lines = []
        assistant_lines = []
        has_chapter = False

        for local_idx, sub in enumerate(chunk_subs):
            global_idx = start_idx + local_idx
            user_content_lines.append(f"[{local_idx}] {sub['text']}")
            if global_idx in alignment:
                has_chapter = True
                assistant_lines.append(f"[{local_idx}] {alignment[global_idx]}")

        if not user_content_lines: continue
        user_content = "\n".join(user_content_lines)
        assistant_content = "\n".join(assistant_lines) if has_chapter else "None"
        chunk_obj = {
            "messages": [
                {"role": "system", "content": CHAPTER_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content}
            ]
        }

        if has_chapter: pos_chunks.append((start_idx, chunk_obj))
        else: neg_chunks.append((start_idx, chunk_obj))
        if end_idx >= total_subs: break

    final_chunks = list(pos_chunks)
    if len(pos_chunks) > 0:
        target_neg_count = round(len(pos_chunks) * (ratio_neg / max(1, ratio_pos)))
        sampled_neg = random.sample(neg_chunks, min(target_neg_count, len(neg_chunks)))
        final_chunks.extend(sampled_neg)
    else:
        sampled_neg = random.sample(neg_chunks, min(ratio_neg, len(neg_chunks)))
        final_chunks.extend(sampled_neg)

    final_chunks.sort(key=lambda x: x[0])
    return [c[1] for c in final_chunks]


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

        current_title = _normalize_chapter_title(chap.get("title", ""))
        previous_title = _normalize_chapter_title(clusters[-1].get("title", ""))
        if current_title and current_title == previous_title:
            continue

        last_chap = clusters[-1]
        if chap["start_time"] - last_chap["start_time"] < min_interval:
            if len(chap["title"]) > len(last_chap["title"]):
                last_chap["title"] = chap["title"]
        else:
            clusters.append(chap)
            
    output_lines = []
    for cluster in clusters:
        ts_str = seconds_to_timestamp(cluster["start_time"])
        output_lines.append(f"{ts_str} - {cluster['title']}")
        
    return "\n".join(output_lines), clusters


def _normalize_chapter_title(title):
    """Normalize case, Unicode variants, whitespace, and punctuation for duplicate checks."""
    normalized = unicodedata.normalize("NFKC", str(title or "")).casefold()
    return re.sub(r"[\W_]+", "", normalized, flags=re.UNICODE)



def parse_raw_subtitles_text(raw_text):
    """✨ 強健的多格式字幕解析器：支援 SRT、VTT 與網頁純文字"""
    parsed = []
    lines = str(raw_text or "").lstrip('\ufeff').splitlines()
    time_pattern = re.compile(r'((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d+)?)(?:\s*-->\s*|\s+)?')
    current_start = -1.0
    current_text = []

    def flush_cue():
        if current_start >= 0 and current_text:
            clean_t = clean_subtitle_text(" ".join(current_text), filter_noise=True)
            if clean_t and (not parsed or clean_t != parsed[-1]["text"]):
                parsed.append({"start": current_start, "duration": 0.0, "text": clean_t})

    for line in lines:
        line = line.strip()
        if (
            not line
            or line.isdigit()
            or line in ("WEBVTT", "NOTE", "STYLE")
            or line.startswith(("WEBVTT ", "Kind:", "Language:", "NOTE ", "STYLE "))
        ):
            continue

        match = time_pattern.search(line)
        if match and (match.start() == 0 or '-->' in line):
            flush_cue()
            current_text = []
            current_start = timestamp_to_seconds(match.group(1))
            if '-->' not in line:
                remain_text = line[match.end():].strip()
                if remain_text and not re.match(r'^(?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d+)?$', remain_text):
                    current_text.append(remain_text)
        elif current_start >= 0:
            current_text.append(line)

    flush_cue()
    return parsed


def map_predictions_to_timestamps(predictions_text, subtitles, window_offset, local_count=None):
    """✨ 反向精準查表：將模型預測的行號轉換回真實秒數"""
    results = []
    pattern = re.compile(r'\[(\d+)\]\s*(.+)')
    for line in predictions_text.splitlines():
        match = pattern.search(line)
        if match:
            local_idx = int(match.group(1))
            if local_count is not None and not (0 <= local_idx < local_count):
                continue
            raw_title = match.group(2).strip()
            title = re.sub(r'^[\s*"\'#]+|[\s*"\'#]+$', "", raw_title).strip()
            if not title:
                title = tr("未命名章節")
            global_idx = window_offset + local_idx
            if 0 <= global_idx < len(subtitles):
                target_sec = subtitles[global_idx]['start']
                results.append({"start_time": target_sec, "title": title, "global_idx": global_idx})
    return results



def is_hub_repo_id(path_str):
    """判定字串是否為標準 Hugging Face Hub Repo ID (owner/repo)"""
    raw = str(path_str or "").strip(' "\'')
    return (
        bool(raw)
        and not os.path.isabs(raw)
        and ":" not in raw
        and "\\" not in raw
        and not raw.startswith((".", "/"))
        and raw.count("/") == 1
        and all(part.strip() for part in raw.split("/", 1))
    )


def clean_model_ref(path_str):
    """統一淨化模型參考：完整 Hub ID 保留正斜線，其餘路徑正規化"""
    raw = str(path_str or "").strip(' "\'')
    if not raw:
        return ""
    if is_hub_repo_id(raw) and not os.path.exists(raw):
        return raw
    return clean_path(raw)


def resolve_pad_token(tokenizer):
    """安全設定 pad_token：優先尋找不與 eos_token 衝突的填充標記，避免訓練遮罩結束符"""
    if getattr(tokenizer, "pad_token", None) is not None:
        return tokenizer.pad_token

    eos_tok = getattr(tokenizer, "eos_token", None)
    vocab = {}
    try:
        if hasattr(tokenizer, "get_vocab"):
            vocab = tokenizer.get_vocab() or {}
    except Exception:
        vocab = {}

    for candidate in ("<|finetune_right_pad_id|>", "<|pad|>", "<pad>"):
        if candidate in vocab and candidate != eos_tok:
            tokenizer.pad_token = candidate
            return candidate

    unk_tok = getattr(tokenizer, "unk_token", None)
    if unk_tok and unk_tok != eos_tok:
        tokenizer.pad_token = unk_tok
        return unk_tok

    tokenizer.pad_token = eos_tok
    return eos_tok


_SEQ_DIR_RE = re.compile(r"_seq(\d+)$")


def prepare_timestamped_dir(base_dir, tag, label="", max_label_len=32, default_fallback="run"):
    """在 base_dir 下建立不重複的時間戳子資料夾，回傳 (run_id, dir_path)。"""
    clean_base = clean_path(base_dir)
    os.makedirs(clean_base, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    base_id = f"{ts}_{tag}"
    if str(label or "").strip():
        safe_label = sanitize_filename(label, max_len=max_label_len, default_fallback=default_fallback)
        base_id = f"{base_id}_{safe_label}"

    seq = 1
    seq_prefix = f"{base_id}_seq"
    for entry in os.listdir(clean_base):
        if entry == base_id:
            seq = max(seq, 2)
        elif entry.startswith(seq_prefix):
            suffix = entry[len(seq_prefix):]
            if suffix.isdigit():
                seq = max(seq, int(suffix) + 1)

    while True:
        run_id = base_id if seq == 1 else f"{base_id}_seq{seq}"
        run_dir = os.path.join(clean_base, run_id)
        try:
            os.makedirs(run_dir, exist_ok=False)
            return run_id, run_dir
        except FileExistsError:
            seq += 1


def list_timestamped_dirs(base_dir, dir_pattern, seq_pattern=_SEQ_DIR_RE):
    """列舉符合 dir_pattern 的時間戳子資料夾並依新到舊降冪排序，回傳 [(entry, full_path), ...]。"""
    clean_base = clean_path(base_dir)
    if not clean_base or not os.path.isdir(clean_base):
        return []

    candidates = []
    for entry in os.listdir(clean_base):
        match = dir_pattern.match(entry)
        if not match:
            continue
        full_path = os.path.join(clean_base, entry)
        if not os.path.isdir(full_path):
            continue
        seq_match = seq_pattern.search(entry) if seq_pattern is not None else None
        seq_num = int(seq_match.group(1)) if seq_match else 1
        try:
            mtime_ns = os.stat(full_path).st_mtime_ns
        except OSError:
            mtime_ns = 0
        candidates.append((match.group(1), seq_num, mtime_ns, entry, full_path))

    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    return [(entry, full_path) for dummy_ts, dummy_seq, dummy_mtime, entry, full_path in candidates]


def prune_timestamped_dirs(base_dir, dir_pattern, seq_pattern=_SEQ_DIR_RE, keep_latest=10):
    """僅針對符合 dir_pattern 的時間戳子資料夾保留最新 keep_latest 筆，不動其他檔案或目錄。"""
    ordered = list_timestamped_dirs(base_dir, dir_pattern, seq_pattern=seq_pattern)
    removed = []
    for dummy_name, old_dir in ordered[max(0, int(keep_latest)):]:
        shutil.rmtree(old_dir, ignore_errors=True)
        removed.append(old_dir)
    return removed


def start_stdin_stop_listener(cancel_event, log_cb=None):
    """非阻塞監聽背景子程序 stdin：支援 STOP 指令與父程序斷管偵測，避免 Windows QProcess 管線阻塞原生模組載入。"""
    if sys.stdin is None:
        return None

    def _handle_line(line_text):
        cmd_data = parse_ndjson_line(line_text)
        if isinstance(cmd_data, dict) and cmd_data.get("cmd") == "STOP":
            cancel_event.set()
            if log_cb is not None:
                log_cb(tr("收到中止指令，準備安全退出..."))

    def _pump_bytes_lines(fd, read_once_fn):
        buf = bytearray()
        while True:
            chunk = read_once_fn(fd)
            if chunk is None:
                time.sleep(0.05)
                continue
            if chunk == b"":
                if buf:
                    _handle_line(buf.decode("utf-8", errors="replace"))
                cancel_event.set()
                os._exit(0)
            buf.extend(chunk)
            while b"\n" in buf:
                raw_line, dummy_sep, rest = buf.partition(b"\n")
                buf = bytearray(rest)
                _handle_line(raw_line.decode("utf-8", errors="replace"))

    def _listen():
        try:
            stdin_fd = sys.stdin.fileno()
        except Exception:
            stdin_fd = None

        try:
            if stdin_fd is not None and os.name == "nt":
                import ctypes
                import msvcrt
                from ctypes import wintypes

                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.GetFileType.argtypes = [wintypes.HANDLE]
                kernel32.GetFileType.restype = wintypes.DWORD
                kernel32.PeekNamedPipe.argtypes = [
                    wintypes.HANDLE,
                    wintypes.LPVOID,
                    wintypes.DWORD,
                    ctypes.POINTER(wintypes.DWORD),
                    ctypes.POINTER(wintypes.DWORD),
                    ctypes.POINTER(wintypes.DWORD),
                ]
                kernel32.PeekNamedPipe.restype = wintypes.BOOL

                try:
                    raw_handle = msvcrt.get_osfhandle(stdin_fd)
                except (ValueError, OSError):
                    return

                h_stdin = wintypes.HANDLE(raw_handle)
                file_type = kernel32.GetFileType(h_stdin)
                if file_type == 0:  # FILE_TYPE_UNKNOWN
                    return
                if file_type == 3:  # FILE_TYPE_PIPE (Qt QProcess 匿名管線)
                    avail = wintypes.DWORD(0)

                    def _read_nt_pipe(fd):
                        ok = kernel32.PeekNamedPipe(h_stdin, None, 0, None, ctypes.byref(avail), None)
                        if not ok:
                            return b""
                        if avail.value <= 0:
                            return None
                        return os.read(fd, min(avail.value, 65536))

                    _pump_bytes_lines(stdin_fd, _read_nt_pipe)
                    return

            elif stdin_fd is not None and os.name != "nt":
                import select

                def _read_posix_fd(fd):
                    readable, dummy_w, dummy_e = select.select([fd], [], [], 0.05)
                    if not readable:
                        return None
                    return os.read(fd, 4096)

                _pump_bytes_lines(stdin_fd, _read_posix_fd)
                return

            while True:
                line = sys.stdin.readline()
                if line == "":
                    cancel_event.set()
                    os._exit(0)
                _handle_line(line)
        except (ValueError, OSError):
            cancel_event.set()
            os._exit(0)
        except Exception:
            pass

    listener_thread = threading.Thread(target=_listen, daemon=True)
    listener_thread.start()
    return listener_thread
