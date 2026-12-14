"""Pure-Python deterministic evaluation metrics for chapter segmentation and titling."""

import math
import re
from statistics import median

from .. import core_utils

_LINE_INDEX_PATTERN = re.compile(r"\[(\d+)\]\s*(.+)")
_WORD_PATTERN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
    "for", "from", "get", "go", "have", "here", "how", "i", "if", "in",
    "into", "is", "it", "just", "let", "lets", "like", "now", "of", "on",
    "or", "our", "out", "so", "that", "the", "then", "there", "these",
    "this", "to", "up", "we", "what", "when", "why", "will", "with", "you",
    "your",
})

_GENERIC_EXACT = frozenset({
    "chapter", "section", "part", "topic", "untitled", "untitled chapter",
    "next", "next part", "next topic", "new chapter", "new section",
    "video chapter", "overview", "summary", "conclusion", "outro", "end",
})
_GENERIC_NUMBERED_RE = re.compile(
    r"^(?:chapter|section|part|topic|segment|step)\s*\d+$",
    re.IGNORECASE,
)


def tokenize_title(text):
    """Tokenize chapter title into lowercase words/CJK chunks."""
    return _WORD_PATTERN.findall(str(text or "").lower())


def max_weight_assignment(weight_matrix):
    """Exact Hungarian O(N^3) maximum-weight 1-to-1 assignment without external deps."""
    if not weight_matrix or not weight_matrix[0]:
        return []

    rows = len(weight_matrix)
    cols = len(weight_matrix[0])
    dim = max(rows, cols)
    max_w = max(max(row) for row in weight_matrix)

    cost = [[max_w] * (dim + 1) for dummy_r in range(dim + 1)]
    for r_idx in range(rows):
        for c_idx in range(cols):
            cost[r_idx + 1][c_idx + 1] = max_w - float(weight_matrix[r_idx][c_idx])

    u = [0.0] * (dim + 1)
    v = [0.0] * (dim + 1)
    p = [0] * (dim + 1)
    way = [0] * (dim + 1)

    for i in range(1, dim + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (dim + 1)
        used = [False] * (dim + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, dim + 1):
                if not used[j]:
                    cur = cost[i0][j] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(dim + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs = []
    for col_1 in range(1, dim + 1):
        row_1 = p[col_1]
        if 1 <= row_1 <= rows and 1 <= col_1 <= cols:
            w = float(weight_matrix[row_1 - 1][col_1 - 1])
            if w > 0.0:
                pairs.append((row_1 - 1, col_1 - 1, w))
    pairs.sort(key=lambda item: (item[0], item[1]))
    return pairs


def inspect_prediction_lines(raw_windows):
    """Inspect raw window outputs for formatting compliance and out-of-window indices."""
    if not raw_windows:
        return {
            "total_windows": 0,
            "compliant_windows": 0,
            "format_compliance_rate": 0.0,
            "none_window_rate": 0.0,
            "valid_index_lines": 0,
            "out_of_window_lines": 0,
            "out_of_window_hallucination_rate": 0.0,
        }

    total_windows = len(raw_windows)
    compliant_windows = 0
    none_windows = 0
    valid_lines = 0
    out_of_window_lines = 0

    for win in raw_windows:
        raw_output = str(win.get("raw_output", "") or "")
        local_count = win.get("local_count")
        lines = [ln.strip() for ln in raw_output.splitlines() if ln.strip()]

        win_none = 0
        win_valid = 0
        win_oow = 0
        win_malformed = 0

        for line in lines:
            if line.rstrip(".").lower() == "none":
                win_none += 1
                continue
            match = _LINE_INDEX_PATTERN.search(line)
            if not match:
                win_malformed += 1
                continue
            local_idx = int(match.group(1))
            if local_count is not None and not (0 <= local_idx < int(local_count)):
                win_oow += 1
            else:
                win_valid += 1

        valid_lines += win_valid
        out_of_window_lines += win_oow

        if lines and win_malformed == 0:
            if (win_none == 1 and win_valid == 0 and win_oow == 0) or (win_none == 0 and (win_valid + win_oow) > 0):
                compliant_windows += 1
        if win_none > 0 and win_valid == 0 and win_oow == 0 and win_malformed == 0:
            none_windows += 1

    total_idx_lines = valid_lines + out_of_window_lines
    return {
        "total_windows": total_windows,
        "compliant_windows": compliant_windows,
        "format_compliance_rate": compliant_windows / total_windows,
        "none_window_rate": none_windows / total_windows,
        "valid_index_lines": valid_lines,
        "out_of_window_lines": out_of_window_lines,
        "out_of_window_hallucination_rate": (out_of_window_lines / total_idx_lines) if total_idx_lines > 0 else 0.0,
    }


def chapters_to_intervals(chapters, total_duration):
    """Convert sorted chapter starts into closed-open temporal intervals."""
    if not chapters:
        return []
    ordered = sorted(
        (
            {"start_time": max(0.0, float(c.get("start_time", 0.0))), "title": str(c.get("title", "")).strip()}
            for c in chapters
        ),
        key=lambda item: item["start_time"],
    )
    last_start = ordered[-1]["start_time"]
    end_bound = float(total_duration or 0.0)
    if end_bound <= last_start:
        end_bound = last_start + 60.0

    intervals = []
    for idx, chap in enumerate(ordered):
        start_t = chap["start_time"]
        end_t = ordered[idx + 1]["start_time"] if idx + 1 < len(ordered) else end_bound
        if end_t > start_t:
            intervals.append({"start": start_t, "end": end_t, "title": chap["title"]})
    return intervals


def compute_tiou(interval_a, interval_b):
    """Compute Temporal IoU between two [start, end] dicts."""
    inter = max(0.0, min(interval_a["end"], interval_b["end"]) - max(interval_a["start"], interval_b["start"]))
    if inter <= 0.0:
        return 0.0
    union = max(interval_a["end"], interval_b["end"]) - min(interval_a["start"], interval_b["start"])
    return inter / max(1e-9, union)


def compute_tiou_metrics(gt_intervals, pred_intervals, thresholds=(0.3, 0.5, 0.7, 0.8)):
    """Compute optimal 1-to-1 tIoU matching metrics."""
    if not gt_intervals or not pred_intervals:
        recalls = {f"recall_at_tiou_{t}": 0.0 for t in thresholds}
        return {"mean_tiou": 0.0, "matched_pairs": [], "f1_at_tiou_0.5": 0.0, **recalls}

    matrix = [[compute_tiou(g, p) for p in pred_intervals] for g in gt_intervals]
    pairs = max_weight_assignment(matrix)
    denom = max(len(gt_intervals), len(pred_intervals))
    mean_tiou = sum(score for dummy_g, dummy_p, score in pairs) / denom

    out = {"mean_tiou": mean_tiou, "matched_pairs": pairs}
    for thr in thresholds:
        hits = sum(1 for dummy_g, dummy_p, score in pairs if score >= thr)
        rec = hits / len(gt_intervals)
        out[f"recall_at_tiou_{thr}"] = rec
        if abs(thr - 0.5) < 1e-6:
            prec = hits / len(pred_intervals)
            out["f1_at_tiou_0.5"] = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return out


def compute_window_diff(gt_starts, pred_starts, total_duration, bin_sec=10.0):
    """Compute Pevzner & Hearst WindowDiff over fixed-duration timeline bins."""
    dur = float(total_duration or 0.0)
    if dur <= 0.0:
        all_starts = list(gt_starts) + list(pred_starts)
        dur = (max(all_starts) + 60.0) if all_starts else 60.0

    num_bins = max(2, int(math.ceil(dur / max(1.0, float(bin_sec)))))
    gt_cuts = {min(num_bins - 1, max(1, int(round(t / bin_sec)))) for t in gt_starts if t >= 1.0}
    pred_cuts = {min(num_bins - 1, max(1, int(round(t / bin_sec)))) for t in pred_starts if t >= 1.0}

    if num_bins <= 2:
        return 0.0 if gt_cuts == pred_cuts else 1.0

    gt_seg_count = max(1, len(gt_cuts) + 1)
    k = max(2, min(num_bins, int(round(0.5 * num_bins / gt_seg_count))))
    num_windows = num_bins - k + 1
    disagreements = 0

    for left in range(num_windows):
        right = left + k
        gt_in = sum(1 for cut in gt_cuts if left < cut < right)
        pred_in = sum(1 for cut in pred_cuts if left < cut < right)
        if gt_in != pred_in:
            disagreements += 1

    return disagreements / num_windows


def compute_tolerance_metrics(gt_starts, pred_starts, tolerances=(5, 10, 15, 20, 30)):
    """Compute 1-to-1 transition matching (excluding t < 1s 00:00 anchor) and offset errors."""
    gt_trans = sorted(float(t) for t in gt_starts if float(t) >= 1.0)
    pred_trans = sorted(float(t) for t in pred_starts if float(t) >= 1.0)

    results = {"gt_transitions": len(gt_trans), "pred_transitions": len(pred_trans), "by_tolerance": {}}
    max_tol = max(tolerances) if tolerances else 30.0

    def _match_at(tol):
        if not gt_trans or not pred_trans:
            return []
        weights = []
        for g in gt_trans:
            row = []
            for p in pred_trans:
                diff = abs(g - p)
                row.append((tol + 1.0 - diff) if diff <= tol else 0.0)
            weights.append(row)
        return [(g_idx, p_idx, abs(gt_trans[g_idx] - pred_trans[p_idx])) for g_idx, p_idx, dummy_w in max_weight_assignment(weights)]

    for tol in tolerances:
        matches = _match_at(float(tol))
        hits = len(matches)
        prec = (hits / len(pred_trans)) if pred_trans else (1.0 if not gt_trans else 0.0)
        rec = (hits / len(gt_trans)) if gt_trans else (1.0 if not pred_trans else 0.0)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        results["by_tolerance"][str(tol)] = {"precision": prec, "recall": rec, "f1": f1, "hits": hits}

    offset_matches = _match_at(float(max_tol))
    results["matched_offsets_sec"] = [diff for dummy_g, dummy_p, diff in offset_matches]
    return results


def compute_rouge_l_f1(ref_text, hyp_text):
    """Compute token-level ROUGE-L F1 score."""
    ref_toks = tokenize_title(ref_text)
    hyp_toks = tokenize_title(hyp_text)
    if not ref_toks or not hyp_toks:
        return 0.0

    m, n = len(ref_toks), len(hyp_toks)
    dp = [0] * (n + 1)
    for tok_r in ref_toks:
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if tok_r == hyp_toks[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = temp
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / n
    rec = lcs / m
    return 2 * prec * rec / (prec + rec)


def _is_generic_title(title, start_time):
    norm = re.sub(r"[^a-z0-9\s]", " ", str(title or "").lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    if not norm:
        return True
    if norm in _GENERIC_EXACT or _GENERIC_NUMBERED_RE.match(norm):
        return True
    if start_time >= 10.0 and norm in {"intro", "introduction"}:
        return True
    return False


def compute_title_metrics(gt_intervals, pred_intervals, tiou_pairs, subtitles):
    """Compute purely algorithmic title quality metrics (no human / no LLM judge)."""
    matched_rouge = [
        compute_rouge_l_f1(gt_intervals[g_i]["title"], pred_intervals[p_i]["title"])
        for g_i, p_i, score in tiou_pairs
        if score > 0.0
    ]
    denom = max(1, len(gt_intervals), len(pred_intervals))
    rouge_l = sum(matched_rouge) / denom

    sub_items = [
        (
            float(s.get("start", 0.0)),
            set(tokenize_title(core_utils.clean_subtitle_text(s.get("text", ""), filter_noise=True))),
        )
        for s in (subtitles or [])
    ]

    copy_rates = []
    generic_count = 0
    pred_word_counts = []

    for chap in pred_intervals:
        title = chap["title"]
        start_t = chap["start"]
        toks = tokenize_title(title)
        pred_word_counts.append(len(toks))

        if _is_generic_title(title, start_t):
            generic_count += 1

        content_toks = [tok for tok in toks if tok not in _STOPWORDS] or toks
        if content_toks and sub_items:
            near_toks = set()
            for s_time, s_set in sub_items:
                if abs(s_time - start_t) <= 15.0:
                    near_toks.update(s_set)
            if not near_toks:
                nearest = sorted(sub_items, key=lambda item: abs(item[0] - start_t))[:3]
                for dummy_t, s_set in nearest:
                    near_toks.update(s_set)
            copied = sum(1 for tok in content_toks if tok in near_toks)
            copy_rates.append(copied / len(content_toks))
        else:
            copy_rates.append(0.0)

    gt_word_counts = [len(tokenize_title(chap["title"])) for chap in gt_intervals]
    pred_cnt = max(1, len(pred_intervals))
    return {
        "rouge_l_f1": rouge_l,
        "extractive_copy_rate": (sum(copy_rates) / len(copy_rates)) if copy_rates else 0.0,
        "generic_title_rate": generic_count / pred_cnt,
        "pred_avg_title_words": (sum(pred_word_counts) / len(pred_word_counts)) if pred_word_counts else 0.0,
        "gt_avg_title_words": (sum(gt_word_counts) / len(gt_word_counts)) if gt_word_counts else 0.0,
    }


def evaluate_video(video_record, pred_record):
    """Evaluate one video across temporal, structural, title, and format dimensions."""
    gt_chapters = video_record.get("chapters") or []
    pred_chapters = pred_record.get("predicted_chapters") or []
    subtitles = video_record.get("subtitles") or []
    duration = float(video_record.get("duration") or 0.0)
    if duration <= 0.0:
        max_sub = (float(subtitles[-1].get("start", 0.0)) + 15.0) if subtitles else 0.0
        max_chap = max((float(c.get("start_time", 0.0)) for c in (gt_chapters + pred_chapters)), default=0.0) + 30.0
        duration = max(60.0, max_sub, max_chap)

    gt_intervals = chapters_to_intervals(gt_chapters, duration)
    pred_intervals = chapters_to_intervals(pred_chapters, duration)
    tiou_res = compute_tiou_metrics(gt_intervals, pred_intervals)

    gt_starts = [item["start"] for item in gt_intervals]
    pred_starts = [item["start"] for item in pred_intervals]
    window_diff = compute_window_diff(gt_starts, pred_starts, duration, bin_sec=10.0)
    tol_res = compute_tolerance_metrics(gt_starts, pred_starts)
    title_res = compute_title_metrics(gt_intervals, pred_intervals, tiou_res["matched_pairs"], subtitles)
    fmt_res = inspect_prediction_lines(pred_record.get("raw_windows") or [])

    ten_min_units = max(1e-6, duration / 600.0)
    gt_density = len(gt_intervals) / ten_min_units
    pred_density = len(pred_intervals) / ten_min_units

    return {
        "video_id": video_record.get("video_id", ""),
        "title": video_record.get("title", ""),
        "duration_sec": duration,
        "gt_chapter_count": len(gt_intervals),
        "pred_chapter_count": len(pred_intervals),
        "gt_density_per_10min": gt_density,
        "pred_density_per_10min": pred_density,
        "density_abs_err": abs(pred_density - gt_density),
        "is_degenerate": len(pred_intervals) <= 1,
        "is_over_segmented": bool(gt_intervals and len(pred_intervals) > 2 * len(gt_intervals)),
        "mean_tiou": tiou_res["mean_tiou"],
        "f1_at_tiou_0.5": tiou_res["f1_at_tiou_0.5"],
        "recall_at_tiou": {
            str(thr): tiou_res[f"recall_at_tiou_{thr}"]
            for thr in (0.3, 0.5, 0.7, 0.8)
        },
        "window_diff": window_diff,
        "segmentation_agreement": 1.0 - window_diff,
        "tolerance": tol_res["by_tolerance"],
        "matched_offsets_sec": tol_res["matched_offsets_sec"],
        "rouge_l_f1": title_res["rouge_l_f1"],
        "extractive_copy_rate": title_res["extractive_copy_rate"],
        "generic_title_rate": title_res["generic_title_rate"],
        "pred_avg_title_words": title_res["pred_avg_title_words"],
        "gt_avg_title_words": title_res["gt_avg_title_words"],
        "format": fmt_res,
        "elapsed_sec": float(pred_record.get("elapsed_sec") or 0.0),
    }


def _percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return sorted_vals[low]
    return sorted_vals[low] * (high - pos) + sorted_vals[high] * (pos - low)


def aggregate_video_metrics(per_video_results):
    """Aggregate per-video metrics into macro summary and plot-ready arrays."""
    count = len(per_video_results)
    if count == 0:
        return {"video_count": 0}

    def _avg(key):
        return sum(float(item[key]) for item in per_video_results) / count

    all_offsets = sorted(
        diff for item in per_video_results for diff in item.get("matched_offsets_sec", [])
    )
    tol_keys = list(per_video_results[0]["tolerance"].keys())
    tol_summary = {}
    for t_key in tol_keys:
        tol_summary[t_key] = {
            metric_name: sum(item["tolerance"][t_key][metric_name] for item in per_video_results) / count
            for metric_name in ("precision", "recall", "f1")
        }

    tiou_keys = list(per_video_results[0]["recall_at_tiou"].keys())
    tiou_rec_summary = {
        k: sum(item["recall_at_tiou"][k] for item in per_video_results) / count
        for k in tiou_keys
    }

    total_windows = sum(item["format"]["total_windows"] for item in per_video_results)
    compliant_windows = sum(item["format"]["compliant_windows"] for item in per_video_results)
    valid_lines = sum(item["format"]["valid_index_lines"] for item in per_video_results)
    oow_lines = sum(item["format"]["out_of_window_lines"] for item in per_video_results)

    return {
        "video_count": count,
        "mean_tiou": _avg("mean_tiou"),
        "f1_at_tiou_0.5": _avg("f1_at_tiou_0.5"),
        "recall_at_tiou": tiou_rec_summary,
        "window_diff": _avg("window_diff"),
        "segmentation_agreement": _avg("segmentation_agreement"),
        "tolerance": tol_summary,
        "matched_offsets_sec": all_offsets,
        "median_offset_sec": median(all_offsets) if all_offsets else 0.0,
        "p90_offset_sec": _percentile(all_offsets, 0.9),
        "gt_density_per_10min_list": [item["gt_density_per_10min"] for item in per_video_results],
        "pred_density_per_10min_list": [item["pred_density_per_10min"] for item in per_video_results],
        "density_mae": _avg("density_abs_err"),
        "degenerate_rate": sum(1 for item in per_video_results if item["is_degenerate"]) / count,
        "over_segmentation_rate": sum(1 for item in per_video_results if item["is_over_segmented"]) / count,
        "rouge_l_f1": _avg("rouge_l_f1"),
        "extractive_copy_rate": _avg("extractive_copy_rate"),
        "generic_title_rate": _avg("generic_title_rate"),
        "pred_avg_title_words": _avg("pred_avg_title_words"),
        "gt_avg_title_words": _avg("gt_avg_title_words"),
        "format_compliance_rate": (compliant_windows / total_windows) if total_windows > 0 else 0.0,
        "out_of_window_hallucination_rate": (oow_lines / (valid_lines + oow_lines)) if (valid_lines + oow_lines) > 0 else 0.0,
        "avg_infer_seconds_per_video": _avg("elapsed_sec"),
    }
