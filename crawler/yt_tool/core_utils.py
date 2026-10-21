"""Low-coupling utility functions shared by the application and workers."""

import bisect
import json
import os
import random
import re
import shutil
import urllib.parse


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


def clean_subtitle_text(text, filter_noise=True):
    """🛡️ 文字純化器：消除不換行空白、連續多餘空白，可選剔除音樂標籤"""
    cleaned = str(text).replace('\u00a0', ' ').replace('\n', ' ')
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
            alignment[target_idx] = chap.get('title', 'Untitled Chapter')
            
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
    """✨ 雙軌滑動視窗切分：支援 X:Y 動態相對抽樣與邊界防護"""
    subtitles = video_data.get('subtitles', [])
    chapters = video_data.get('chapters', [])
    if not subtitles: return []

    alignment = align_chapters_to_subtitles(chapters, subtitles)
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
            clean_text = clean_subtitle_text(sub.get('text', ''), filter_noise)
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
