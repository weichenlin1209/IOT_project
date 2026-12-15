"""Collect crawler funnel, processed dataset distributions, and training logs."""

import ast
import math
import json
import os
import re

from ..storage import HistoryManager, QueueStateManager

_EVAL_TEXT_RE = re.compile(r"(?:eval_loss|驗證集評估\s*Loss)['\":\s]+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_LOSS_TEXT_RE = re.compile(r"(?<!eval_)loss['\":\s]+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def _load_json_safe(path, default):
    if not path or not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def collect_crawler_and_dataset_stats(
    raw_dir="", processed_dir="", queue_file="", history_file="", use_default_storage=True
):
    """Collect funnel statistics and feature distributions from existing project files."""
    queue_data = (
        _load_json_safe(queue_file, [])
        if queue_file
        else (QueueStateManager.load_queue() if use_default_storage else [])
    )
    history_data = (
        _load_json_safe(history_file, {})
        if history_file
        else (HistoryManager.load_history() if use_default_storage else {})
    )

    funnel = {
        "queue_total": len(queue_data) if isinstance(queue_data, list) else 0,
        "history_total": len(history_data) if isinstance(history_data, dict) else 0,
        "success": 0,
        "skipped_length": 0,
        "skipped_no_chapters": 0,
        "skipped_no_en_subs": 0,
        "skipped_no_format": 0,
        "skipped_live": 0,
        "skipped_other": 0,
        "error": 0,
        "pending_in_queue": 0,
    }

    if isinstance(queue_data, list):
        funnel["pending_in_queue"] = sum(
            1 for item in queue_data if isinstance(item, dict) and item.get("status", "PENDING") == "PENDING"
        )

    if isinstance(history_data, dict):
        for record in history_data.values():
            if HistoryManager.is_record_success(record):
                funnel["success"] += 1
                continue
            status = str(record.get("status", "") if isinstance(record, dict) else record).upper()
            if status == "SKIPPED_LENGTH":
                funnel["skipped_length"] += 1
            elif status == "SKIPPED_NO_CHAPTERS":
                funnel["skipped_no_chapters"] += 1
            elif status == "SKIPPED_NO_EN_SUBS":
                funnel["skipped_no_en_subs"] += 1
            elif status == "SKIPPED_NO_FORMAT":
                funnel["skipped_no_format"] += 1
            elif status == "SKIPPED_LIVE":
                funnel["skipped_live"] += 1
            elif status.startswith("ERROR"):
                funnel["error"] += 1
            else:
                funnel["skipped_other"] += 1

    durations_min = []
    chapters_per_video = []
    subtitles_per_video = []
    raw_video_count = 0

    if raw_dir and os.path.isdir(raw_dir):
        for root, dummy_dirs, files in os.walk(raw_dir):
            for fname in sorted(files):
                if not fname.endswith(".json"):
                    continue
                data = _load_json_safe(os.path.join(root, fname), None)
                if not isinstance(data, dict) or not isinstance(data.get("subtitles"), list):
                    continue
                raw_video_count += 1
                dur_sec = float(data.get("duration") or 0.0)
                if dur_sec > 0.0:
                    durations_min.append(dur_sec / 60.0)
                chapters_val = data.get("chapters")
                chapters_per_video.append(len(chapters_val) if isinstance(chapters_val, list) else 0)
                subtitles_per_video.append(len(data["subtitles"]))

    if funnel["success"] == 0 and raw_video_count > 0:
        funnel["success"] = raw_video_count

    chunks_per_video = []
    state_status_counts = {}
    summary_data = {}
    pos_chunks = 0
    neg_chunks = 0

    if processed_dir and os.path.isdir(processed_dir):
        state_data = _load_json_safe(os.path.join(processed_dir, "dataset_state.json"), {})
        if isinstance(state_data, dict):
            for info in state_data.values():
                if not isinstance(info, dict):
                    continue
                st = str(info.get("status", "UNKNOWN"))
                state_status_counts[st] = state_status_counts.get(st, 0) + 1
                if st in ("STAGED", "TRAINED"):
                    chunks_per_video.append(_safe_int(info.get("chunks_count"), 0))

        summary_data = _load_json_safe(os.path.join(processed_dir, "dataset_summary.json"), {})
        session_dir = os.path.join(processed_dir, "active_session")
        for jsonl_name in ("train.jsonl", "val.jsonl"):
            j_path = os.path.join(session_dir, jsonl_name)
            if os.path.isfile(j_path):
                with open(j_path, "r", encoding="utf-8") as f:
                    for line in f:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        try:
                            obj = json.loads(stripped)
                            msgs = obj.get("messages") if isinstance(obj, dict) else None
                            if not isinstance(msgs, list) or not msgs or not isinstance(msgs[-1], dict):
                                continue
                            ans = str(msgs[-1].get("content", "")).strip()
                            if ans == "None":
                                neg_chunks += 1
                            elif ans:
                                pos_chunks += 1
                        except Exception:
                            pass

    return {
        "funnel": funnel,
        "raw_video_count": raw_video_count,
        "durations_min": durations_min,
        "chapters_per_video": chapters_per_video,
        "subtitles_per_video": subtitles_per_video,
        "chunks_per_video": chunks_per_video,
        "state_status_counts": state_status_counts,
        "dataset_summary": summary_data if isinstance(summary_data, dict) else {},
        "pos_chunks": pos_chunks,
        "neg_chunks": neg_chunks,
    }


def resolve_train_log_target(source_path):
    if not source_path or not os.path.exists(source_path):
        return ""
    if not os.path.isdir(source_path):
        return source_path
    for rel_path in (
        "trainer_state.json",
        os.path.join("final_model", "trainer_state.json"),
        os.path.join("interrupted_checkpoint", "trainer_state.json"),
    ):
        candidate = os.path.join(source_path, rel_path)
        if os.path.isfile(candidate):
            return candidate
    ckpt_candidates = []
    for entry in os.listdir(source_path):
        if entry.startswith("checkpoint-"):
            cand = os.path.join(source_path, entry, "trainer_state.json")
            if os.path.isfile(cand):
                suffix = entry.split("-", 1)[1]
                ckpt_candidates.append((int(suffix) if suffix.isdigit() else 0, cand))
    if ckpt_candidates:
        ckpt_candidates.sort(key=lambda item: item[0], reverse=True)
        return ckpt_candidates[0][1]
    exported_log = os.path.join(source_path, "training_logs.json")
    if os.path.isfile(exported_log):
        return exported_log
    return ""


_resolve_train_log_target = resolve_train_log_target



def _load_adjacent_training_params(target_file):
    if not target_file:
        return {}
    tp_path = os.path.join(os.path.dirname(os.path.abspath(target_file)), "training_params.json")
    loaded = _load_json_safe(tp_path, {})
    return loaded if isinstance(loaded, dict) else {}


def compute_epoch_summary(train_steps, eval_steps):
    """依 step 區間彙整每個 Epoch 的 Train Loss、Eval Loss 與 Generalization Gap。"""
    if not eval_steps:
        return []
    ordered_train = sorted(train_steps, key=lambda item: item["step"])
    ordered_eval = sorted(eval_steps, key=lambda item: item["step"])
    summary = []
    prev_step = -1

    for idx, ev in enumerate(ordered_eval):
        ev_step = int(ev.get("step", 0))
        window_train = [item for item in ordered_train if prev_step < item["step"] <= ev_step]
        if not window_train:
            window_train = [item for item in ordered_train if item["step"] <= ev_step]
        prev_step = ev_step

        train_avg = (sum(item["loss"] for item in window_train) / len(window_train)) if window_train else None
        train_last = window_train[-1]["loss"] if window_train else None
        ev_loss = float(ev["eval_loss"])
        gap = (ev_loss - train_last) if train_last is not None else None
        ep_val = float(ev.get("epoch") or 0.0)

        summary.append({
            "epoch": round(ep_val, 2) if ep_val > 0.0 else float(idx + 1),
            "step": ev_step,
            "train_loss_avg": round(train_avg, 4) if train_avg is not None else None,
            "train_loss_last": round(train_last, 4) if train_last is not None else None,
            "eval_loss": round(ev_loss, 4),
            "generalization_gap": round(gap, 4) if gap is not None else None,
            "eval_mean_token_accuracy": ev.get("eval_mean_token_accuracy"),
        })
    return summary

def _finite_float(val, default=None):
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _safe_int(val, default=0):
    num = _finite_float(val, default=None)
    return int(num) if num is not None else default


def summarize_parsed_logs(parsed_logs):
    """從 parse_training_logs 結果擷取最佳驗證 Loss 與末輪訓練 Loss。"""
    t_steps = (parsed_logs or {}).get("train_steps") or []
    e_steps = (parsed_logs or {}).get("eval_steps") or []
    best_ev = min((float(item["eval_loss"]) for item in e_steps if "eval_loss" in item), default=None)
    final_tr = float(t_steps[-1]["loss"]) if t_steps and "loss" in t_steps[-1] else None
    return {
        "best_eval_loss": round(best_ev, 4) if best_ev is not None else None,
        "final_train_loss": round(final_tr, 4) if final_tr is not None else None,
    }


def parse_training_logs(source_path, run_name="", strict_run_name=False):
    """Parse HuggingFace trainer_state.json, exported training_logs.json, or TabTraining text logs."""
    target = _resolve_train_log_target(source_path)
    if not target:
        return {"train_steps": [], "eval_steps": [], "epoch_summary": [], "training_params": {}}

    train_steps = []
    eval_steps = []

    def _append_log_dict(entry_dict, default_step, lr_key="learning_rate"):
        step = _safe_int(entry_dict.get("step"), default_step)
        epoch = _finite_float(entry_dict.get("epoch"), 0.0)
        loss_val = _finite_float(entry_dict.get("loss"))
        if loss_val is not None:
            train_steps.append({
                "step": step,
                "epoch": epoch,
                "loss": loss_val,
                "learning_rate": _finite_float(entry_dict.get(lr_key), 0.0),
            })
        eval_loss_val = _finite_float(entry_dict.get("eval_loss"))
        if eval_loss_val is not None:
            eval_entry = {
                "step": step,
                "epoch": epoch,
                "eval_loss": eval_loss_val,
            }
            acc_val = _finite_float(entry_dict.get("eval_mean_token_accuracy"))
            if acc_val is not None:
                eval_entry["eval_mean_token_accuracy"] = acc_val
            eval_steps.append(eval_entry)

    if target.lower().endswith(".json"):
        data = _load_json_safe(target, {})
        if not isinstance(data, dict):
            return {"train_steps": [], "eval_steps": [], "epoch_summary": [], "training_params": {}}
        is_exported_log = (
            isinstance(data.get("runs_data"), dict)
            or isinstance(data.get("train_steps"), list)
            or (isinstance(data.get("eval_steps"), list) and "log_history" not in data)
        )
        if is_exported_log:
            selected = data
            runs_data = data.get("runs_data")
            if isinstance(runs_data, dict) and runs_data:
                if run_name and run_name in runs_data:
                    selected = runs_data[run_name]
                elif strict_run_name and run_name:
                    return {"train_steps": [], "eval_steps": [], "epoch_summary": [], "training_params": {}}
                else:
                    primary = str(data.get("primary_run") or "")
                    selected = runs_data.get(primary) or next(iter(runs_data.values()))
            elif strict_run_name and run_name and data.get("primary_run") and data.get("primary_run") != run_name:
                return {"train_steps": [], "eval_steps": [], "epoch_summary": [], "training_params": {}}

            if not isinstance(selected, dict):
                return {"train_steps": [], "eval_steps": [], "epoch_summary": [], "training_params": {}}
            raw_t_steps = selected.get("train_steps")
            raw_e_steps = selected.get("eval_steps")
            t_steps = [dict(item) for item in raw_t_steps if isinstance(item, dict)] if isinstance(raw_t_steps, list) else []
            e_steps = [dict(item) for item in raw_e_steps if isinstance(item, dict)] if isinstance(raw_e_steps, list) else []
            ep_sum = selected.get("epoch_summary")
            if not isinstance(ep_sum, list):
                ep_sum = compute_epoch_summary(t_steps, e_steps)
            t_params = selected.get("training_params")
            if not isinstance(t_params, dict):
                t_params = _load_adjacent_training_params(target)
            return {
                "train_steps": t_steps,
                "eval_steps": e_steps,
                "epoch_summary": ep_sum,
                "training_params": t_params,
            }

        log_hist = data.get("log_history")
        if isinstance(log_hist, list):
            for idx, item in enumerate(log_hist):
                if isinstance(item, dict):
                    _append_log_dict(item, default_step=idx + 1)

        return {
            "train_steps": train_steps,
            "eval_steps": eval_steps,
            "epoch_summary": compute_epoch_summary(train_steps, eval_steps),
            "training_params": _load_adjacent_training_params(target),
        }

    with open(target, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            parsed_dict = None
            dict_match = re.search(r"\{.*\}", stripped)
            if dict_match:
                candidate = dict_match.group(0)
                try:
                    parsed_dict = ast.literal_eval(candidate)
                except Exception:
                    try:
                        parsed_dict = json.loads(candidate)
                    except Exception:
                        parsed_dict = None
            if isinstance(parsed_dict, dict):
                if parsed_dict.get("event") == "TRAIN_STEP" and isinstance(parsed_dict.get("data"), dict):
                    _append_log_dict(parsed_dict["data"], default_step=len(train_steps) + 1, lr_key="lr")
                    continue
                has_loss = _finite_float(parsed_dict.get("loss")) is not None
                _append_log_dict(
                    parsed_dict,
                    default_step=(len(train_steps) + 1) if has_loss else (len(train_steps) or 1),
                )
                continue

            eval_m = _EVAL_TEXT_RE.search(stripped)
            if eval_m:
                eval_val = _finite_float(eval_m.group(1))
                if eval_val is not None:
                    eval_steps.append({
                        "step": train_steps[-1]["step"] if train_steps else (len(eval_steps) + 1),
                        "epoch": train_steps[-1]["epoch"] if train_steps else 0.0,
                        "eval_loss": eval_val,
                    })
                continue

            loss_m = _LOSS_TEXT_RE.search(stripped)
            if loss_m:
                loss_val = _finite_float(loss_m.group(1))
                if loss_val is not None:
                    train_steps.append({
                        "step": len(train_steps) + 1,
                        "epoch": 0.0,
                        "loss": loss_val,
                        "learning_rate": 0.0,
                    })

    return {
        "train_steps": train_steps,
        "eval_steps": eval_steps,
        "epoch_summary": compute_epoch_summary(train_steps, eval_steps),
        "training_params": _load_adjacent_training_params(target),
    }


def _interp_curve(points, target_x):
    if not points:
        return None
    if len(points) == 1:
        return points[0][1] if abs(points[0][0] - target_x) < 1e-6 else None
    if target_x < points[0][0] - 1e-6 or target_x > points[-1][0] + 1e-6:
        return None
    for idx in range(len(points) - 1):
        x0, y0 = points[idx]
        x1, y1 = points[idx + 1]
        if x0 - 1e-6 <= target_x <= x1 + 1e-6:
            if abs(x1 - x0) < 1e-9:
                return y1
            ratio = (target_x - x0) / (x1 - x0)
            return y0 + ratio * (y1 - y0)
    return points[-1][1]


def aggregate_cv_training_logs(named_log_paths, lookup_names=None):
    """彙整多組訓練或 K-Fold 紀錄，計算各組摘要與跨組 Eval Loss Mean ± Std。"""
    lookup_map = lookup_names or {}
    runs = []
    for name, path in named_log_paths:
        lookup_name = str(lookup_map.get(name) or name)
        parsed = parse_training_logs(path, run_name=lookup_name)
        t_steps = parsed["train_steps"]
        e_steps = parsed["eval_steps"]
        if not t_steps and not e_steps:
            continue

        max_step = max(
            [item["step"] for item in t_steps] + [item["step"] for item in e_steps] + [1]
        )
        eval_curve = [
            (round((item["step"] / max_step) * 100.0, 2), float(item["eval_loss"]))
            for item in sorted(e_steps, key=lambda item: item["step"])
        ]
        best_ev = min(e_steps, key=lambda item: item["eval_loss"]) if e_steps else None

        runs.append({
            "name": name,
            "source": path,
            "parsed": parsed,
            "eval_curve": eval_curve,
            "best_eval_loss": round(float(best_ev["eval_loss"]), 4) if best_ev else None,
            "best_epoch": round(float(best_ev.get("epoch") or 0.0), 2) if best_ev else None,
            "final_train_loss": round(float(t_steps[-1]["loss"]), 4) if t_steps else None,
            "training_params": parsed.get("training_params") or {},
        })

    curves_with_eval = [run["eval_curve"] for run in runs if run["eval_curve"]]
    mean_curve = []
    if len(curves_with_eval) >= 2:
        low_pct = max(curve[0][0] for curve in curves_with_eval)
        high_pct = min(curve[-1][0] for curve in curves_with_eval)
        if high_pct >= low_pct:
            grid = [low_pct] if abs(high_pct - low_pct) < 1e-6 else [
                round(low_pct + (high_pct - low_pct) * (i / 10.0), 2) for i in range(11)
            ]
            for pct in grid:
                vals = []
                for curve in curves_with_eval:
                    val = _interp_curve(curve, pct)
                    if val is not None:
                        vals.append(val)
                if vals:
                    mean_v = sum(vals) / len(vals)
                    std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / len(vals))
                    mean_curve.append({
                        "progress": pct,
                        "mean": round(mean_v, 4),
                        "std": round(std_v, 4),
                    })

    best_evals = [run["best_eval_loss"] for run in runs if run["best_eval_loss"] is not None]
    best_mean = (sum(best_evals) / len(best_evals)) if len(best_evals) >= 2 else None
    best_std = (
        math.sqrt(sum((v - best_mean) ** 2 for v in best_evals) / len(best_evals))
        if best_evals and best_mean is not None else None
    )

    return {
        "runs": runs,
        "mean_curve": mean_curve,
        "best_eval_mean": round(best_mean, 4) if best_mean is not None else None,
        "best_eval_std": round(best_std, 4) if best_std is not None else None,
    }
