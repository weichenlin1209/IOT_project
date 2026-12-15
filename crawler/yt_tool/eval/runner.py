"""Batch evaluation orchestration, leakage check, and report writers."""

import csv
import io
import json
import os
import re
import shutil
import time

from .. import core_utils
from .. import inferencer
from .. import trainer
from . import dataset_stats
from . import metrics


_RUN_DIR_RE = re.compile(r"^(\d{8}_\d{6})_(stats|eval|plot)(?:_.*)?$")
_RUN_SEQ_RE = re.compile(r"_seq(\d+)$")


class EvalCancelledError(Exception):
    """Raised when a batch evaluation run is cancelled by the user."""


def prepare_run_directory(base_out_dir, command, label=""):
    """在 base_out_dir 下建立不重複的時間戳子資料夾，回傳 (run_id, run_dir)。"""
    return core_utils.prepare_timestamped_dir(base_out_dir, command, label=label)


def prune_old_runs(base_out_dir, keep_latest=10):
    """依流程類型 (stats / eval / plot) 各自保留最新 keep_latest 筆，互不排擠亦不動其他目錄。"""
    removed = []
    for kind in ("stats", "eval", "plot"):
        kind_pattern = re.compile(rf"^(\d{{8}}_\d{{6}})_{kind}(?:_.*)?$")
        removed.extend(
            core_utils.prune_timestamped_dirs(
                base_out_dir, kind_pattern, seq_pattern=_RUN_SEQ_RE, keep_latest=keep_latest
            )
        )
    return removed


def save_run_params(run_dir, params_dict):
    """原子化寫出該次執行的 run_params.json 完整溯源紀錄。"""
    out_path = os.path.join(run_dir, "run_params.json")
    core_utils.safe_write_bytes(out_path, json.dumps(params_dict, ensure_ascii=False, indent=2).encode("utf-8"))
    return out_path


def extract_summary_metrics(eval_report):
    """精簡擷取各模型的核心指標快照供 run_params.json 查閱。"""
    out = {}
    for name, data in (eval_report.get("models") or {}).items():
        s = data.get("summary") or {}
        if s.get("video_count", 0) == 0:
            continue
        tol = s.get("tolerance") or {}
        out[name] = {
            "video_count": s["video_count"],
            "mean_tiou": round(s["mean_tiou"], 4),
            "f1_at_tiou_0.5": round(s["f1_at_tiou_0.5"], 4),
            "segmentation_agreement": round(s["segmentation_agreement"], 4),
            "f1_15s": round((tol.get("15") or {}).get("f1", 0.0), 4),
            "median_offset_sec": round(s["median_offset_sec"], 2),
            "rouge_l_f1": round(s["rouge_l_f1"], 4),
            "extractive_copy_rate": round(s["extractive_copy_rate"], 4),
            "format_compliance_rate": round(s["format_compliance_rate"], 4),
            "avg_infer_seconds_per_video": round(s["avg_infer_seconds_per_video"], 2),
        }
    return out



def discover_training_log_specs(models_provenance, explicit_logs=None):
    """優先使用明確指定的 --train-log；否則先找預測檔同目錄已封存的 training_logs.json，最後才查模型目錄。"""
    if explicit_logs:
        return list(explicit_logs)

    discovered = []
    seen_items = set()
    for name, prov in (models_provenance or {}).items():
        prov_dict = prov or {}
        src_pred = str(prov_dict.get("source_prediction_file", "") or "")
        if src_pred:
            sibling_log = os.path.join(os.path.dirname(os.path.abspath(src_pred)), "training_logs.json")
            if os.path.isfile(sibling_log):
                lookup_name = str(prov_dict.get("source_model_name") or name)
                parsed_sib = dataset_stats.parse_training_logs(sibling_log, run_name=lookup_name, strict_run_name=True)
                if parsed_sib["train_steps"] or parsed_sib["eval_steps"]:
                    key = (name, os.path.normcase(os.path.abspath(sibling_log)))
                    if key not in seen_items:
                        seen_items.add(key)
                        discovered.append((name, sibling_log))
                    continue

        resolved_dir = str(prov_dict.get("resolved_dir", "") or "")
        if not resolved_dir or not os.path.isdir(resolved_dir):
            continue
        state_file = dataset_stats.resolve_train_log_target(resolved_dir)
        if state_file:
            key = (name, os.path.normcase(os.path.abspath(state_file)))
            if key not in seen_items:
                seen_items.add(key)
                discovered.append((name, state_file))
    return discovered

def _load_train_video_ids(train_state_path):
    if not train_state_path or not os.path.exists(train_state_path):
        return set()
    try:
        with open(train_state_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return set(data.keys()) if isinstance(data, dict) else set()
    except Exception:
        return set()


def load_test_videos(test_path, train_state_path="", skip_leaked=False):
    """Load test JSON file(s) from a single file or directory and normalize subtitles."""
    clean_target = core_utils.clean_path(test_path)
    clean_train_state = core_utils.clean_path(train_state_path)
    if not clean_target or not os.path.exists(clean_target):
        raise FileNotFoundError(f"Test path not found: {test_path}")

    if os.path.isfile(clean_target):
        if not clean_target.lower().endswith(".json"):
            raise ValueError(f"Test file must be a crawled .json file with subtitles and chapters: {clean_target}")
        json_paths = [clean_target]
    elif os.path.isdir(clean_target):
        json_paths = [
            os.path.join(root, fname)
            for root, dummy_dirs, files in os.walk(clean_target)
            for fname in sorted(files)
            if fname.endswith(".json")
        ]
    else:
        raise FileNotFoundError(f"Test path is neither a file nor directory: {test_path}")

    train_vids = _load_train_video_ids(clean_train_state)
    videos = []
    seen_vids = set()
    leaked_ids = []

    for fpath in json_paths:
        fname = os.path.basename(fpath)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception:
            continue
        raw_subs = raw.get("subtitles") if isinstance(raw, dict) else None
        raw_chaps = raw.get("chapters") if isinstance(raw, dict) else None
        if not isinstance(raw_subs, list) or not isinstance(raw_chaps, list) or not raw_subs or not raw_chaps:
            continue

        vid = str(raw.get("video_id") or os.path.splitext(fname)[0])
        if vid in seen_vids:
            continue

        clean_subs = []
        for sub in raw_subs:
            if not isinstance(sub, dict):
                continue
            cleaned = core_utils.clean_subtitle_text(sub.get("text") or "", filter_noise=True)
            if cleaned:
                clean_subs.append({"start": float(sub.get("start") or 0.0), "text": cleaned})
        if not clean_subs:
            continue

        clean_chaps = [
            {
                "start_time": float(c.get("start_time") or 0.0),
                "title": core_utils.clean_subtitle_text(c.get("title") or "", filter_noise=False) or "Untitled Chapter",
            }
            for c in raw_chaps
            if isinstance(c, dict)
        ]
        if not clean_chaps:
            continue

        seen_vids.add(vid)
        if vid in train_vids:
            leaked_ids.append(vid)
            if skip_leaked:
                continue
        clean_chaps.sort(key=lambda item: item["start_time"])

        dur = float(raw.get("duration") or 0.0)
        if dur <= 0.0:
            dur = max(clean_subs[-1]["start"] + 15.0, clean_chaps[-1]["start_time"] + 30.0)

        videos.append({
            "video_id": vid,
            "title": str(raw.get("title", vid)),
            "uploader": str(raw.get("uploader", "")),
            "duration": dur,
            "chapters": clean_chaps,
            "subtitles": clean_subs,
        })

    return videos, leaked_ids


def run_model_on_test_videos(
    test_videos,
    model_path,
    base_model_override="",
    quantization="4-bit (QLoRA - 最省 VRAM)",
    precision="bfloat16",
    window_size=60,
    stride=15,
    min_interval=10,
    log_cb=None,
    run_id="",
    test_dir="",
    cancel_event=None,
    progress_cb=None,
):
    """Load model once, run inference across test videos, and collect provenance metadata."""
    session = None
    records = []
    model_metadata = {}
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise EvalCancelledError("Evaluation cancelled before model load.")
        if progress_cb is not None:
            progress_cb(0, len(test_videos), f"Loading model: {model_path}")
        session = inferencer.load_inference_session(
            model_path=model_path,
            base_model_override=base_model_override,
            quantization=quantization,
            precision=precision,
            log_cb=log_cb,
        )
        test_video_ids = [vid_obj["video_id"] for vid_obj in test_videos]
        model_metadata = {
            "run_id": run_id,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_path": model_path,
            "resolved_dir": session.get("resolved_dir", ""),
            "base_target": session.get("base_target", ""),
            "is_adapter": bool(session.get("is_adapter", False)),
            "base_model_override": base_model_override,
            "quantization": quantization,
            "precision": precision,
            "window_size": window_size,
            "stride": stride,
            "min_interval": min_interval,
            "test_dir": test_dir,
            "test_video_count": len(test_video_ids),
            "test_video_ids": test_video_ids,
            "adapter_config": session.get("adapter_config", {}),
            "training_params": session.get("training_params", {}),
        }

        total = len(test_videos)
        for idx, vid_obj in enumerate(test_videos):
            if cancel_event is not None and cancel_event.is_set():
                raise EvalCancelledError("Evaluation cancelled by user.")
            if progress_cb is not None:
                progress_cb(idx + 1, total, f"[{idx + 1}/{total}] {vid_obj['video_id']}")
            if log_cb:
                log_cb(f"[{idx + 1}/{total}] Inferring {vid_obj['video_id']} - {vid_obj['title'][:40]}")
            res = inferencer.infer_subtitles(
                session=session,
                subtitles=vid_obj["subtitles"],
                window_size=window_size,
                stride=stride,
                min_interval=min_interval,
                cancel_event=cancel_event,
            )
            if res.get("cancelled"):
                raise EvalCancelledError("Evaluation cancelled by user.")
            records.append({
                "video_id": vid_obj["video_id"],
                "title": vid_obj["title"],
                "duration": vid_obj["duration"],
                "predicted_chapters": res["clusters"],
                "predicted_text": res["text"],
                "raw_windows": res["raw_windows"],
                "elapsed_sec": res["elapsed_sec"],
            })
    finally:
        inferencer.close_inference_session(session)
    return records, model_metadata


def load_predictions_bundle(pred_path):
    with open(pred_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and isinstance(data.get("predictions"), list):
        meta = dict(data.get("metadata")) if isinstance(data.get("metadata"), dict) else {}
        if data.get("model") and "source_model_name" not in meta:
            meta["source_model_name"] = str(data["model"])
        return data["predictions"], meta
    if isinstance(data, list):
        return data, {}
    raise ValueError(f"Unsupported predictions JSON format: {pred_path}")


def load_predictions_file(pred_path):
    predictions, dummy_meta = load_predictions_bundle(pred_path)
    return predictions


def evaluate_models(test_videos, model_predictions_map):
    """Evaluate one or more models against ground-truth test videos."""
    video_by_id = {v["video_id"]: v for v in test_videos}
    models_report = {}

    for model_name, pred_list in model_predictions_map.items():
        pred_by_id = {str(p.get("video_id", "")): p for p in pred_list if isinstance(p, dict)}
        per_video = []
        for vid_id, vid_obj in video_by_id.items():
            pred_rec = pred_by_id.get(vid_id)
            if pred_rec is None:
                continue
            per_video.append(metrics.evaluate_video(vid_obj, pred_rec))
        models_report[model_name] = {
            "summary": metrics.aggregate_video_metrics(per_video),
            "per_video": per_video,
            "predictions_by_id": pred_by_id,
        }

    return {
        "test_video_count": len(test_videos),
        "models": models_report,
    }


def select_representative_videos(eval_report, top_n=2):
    """Pick representative highest and lowest mIoU videos for timeline case studies."""
    model_names = list(eval_report.get("models", {}).keys())
    if not model_names:
        return []
    primary = next(
        (eval_report["models"][name]["per_video"] for name in reversed(model_names) if eval_report["models"][name].get("per_video")),
        [],
    )
    if not primary:
        return []
    ordered = sorted(primary, key=lambda item: item["mean_tiou"], reverse=True)
    chosen = []
    for item in ordered[:top_n]:
        chosen.append(item["video_id"])
    for item in reversed(ordered):
        if len(chosen) >= top_n * 2:
            break
        if item["video_id"] not in chosen:
            chosen.append(item["video_id"])
    return chosen


_EVAL_CSV_HEADER = [
    "Run_ID", "Created_At", "Model", "Videos", "Mean_tIoU", "F1_tIoU_0.5", "1_minus_WindowDiff",
    "F1_10s", "F1_15s", "F1_30s", "Median_Offset_s", "P90_Offset_s",
    "ROUGE_L", "Copy_Rate", "Generic_Title_Rate", "Degenerate_Rate",
    "Format_Compliance", "Hallucination_Rate", "Avg_Infer_Sec",
    "Best_Eval_Loss", "Final_Train_Loss",
    "Base_Model", "Is_Adapter", "LoRA_r", "LoRA_Alpha", "Learning_Rate",
    "Epochs", "Quantization", "Precision", "Window_Size", "Stride",
]


def _build_eval_csv_rows(run_id, created_at, eval_report, models_provenance=None, train_summary_by_model=None):
    provenance = models_provenance or {}
    train_map = train_summary_by_model or {}
    rows = []
    for name, data in (eval_report.get("models") or {}).items():
        s = data.get("summary") or {}
        if s.get("video_count", 0) == 0:
            continue
        tol = s["tolerance"]
        prov = provenance.get(name) or {}
        tp = prov.get("training_params") or {}
        ac = prov.get("adapter_config") or {}
        t_sum = train_map.get(name) or {}
        rows.append([
            run_id,
            created_at,
            name,
            s["video_count"],
            round(s["mean_tiou"], 4),
            round(s["f1_at_tiou_0.5"], 4),
            round(s["segmentation_agreement"], 4),
            round(tol["10"]["f1"], 4),
            round(tol["15"]["f1"], 4),
            round(tol["30"]["f1"], 4),
            round(s["median_offset_sec"], 2),
            round(s["p90_offset_sec"], 2),
            round(s["rouge_l_f1"], 4),
            round(s["extractive_copy_rate"], 4),
            round(s["generic_title_rate"], 4),
            round(s["degenerate_rate"], 4),
            round(s["format_compliance_rate"], 4),
            round(s["out_of_window_hallucination_rate"], 4),
            round(s["avg_infer_seconds_per_video"], 2),
            "" if t_sum.get("best_eval_loss") is None else t_sum["best_eval_loss"],
            "" if t_sum.get("final_train_loss") is None else t_sum["final_train_loss"],
            prov.get("base_target", ""),
            prov.get("is_adapter", ""),
            ac.get("r", tp.get("lora_r", "")),
            ac.get("lora_alpha", tp.get("lora_alpha", "")),
            tp.get("learning_rate", ""),
            tp.get("epochs", ""),
            prov.get("quantization", tp.get("quantization", "")),
            prov.get("precision", tp.get("precision", "")),
            prov.get("window_size", ""),
            prov.get("stride", ""),
        ])
    return rows


def save_eval_outputs(
    out_dir,
    eval_report,
    test_videos,
    leaked_ids,
    run_id="",
    models_provenance=None,
    train_summary_by_model=None,
):
    """Atomically write eval_report.json, eval_summary.csv, and case_studies.md."""
    os.makedirs(out_dir, exist_ok=True)
    provenance = models_provenance or {}
    created_at = time.strftime("%Y-%m-%d %H:%M:%S")
    video_map = {v["video_id"]: v for v in test_videos}
    rep_ids = select_representative_videos(eval_report, top_n=3)

    representative_cases = []
    for vid in rep_ids:
        v_obj = video_map.get(vid)
        if not v_obj:
            continue
        representative_cases.append({
            "video_id": vid,
            "title": v_obj["title"],
            "duration": v_obj["duration"],
            "gt_chapters": v_obj["chapters"],
            "models": {
                m_name: {
                    "predicted_chapters": (data["predictions_by_id"].get(vid) or {}).get("predicted_chapters") or [],
                    "metrics": next((item for item in data["per_video"] if item["video_id"] == vid), None),
                }
                for m_name, data in eval_report["models"].items()
                if vid in data["predictions_by_id"]
            },
        })

    serializable = {
        "run_id": run_id,
        "created_at": created_at,
        "test_video_count": eval_report["test_video_count"],
        "leaked_video_ids": leaked_ids,
        "models_provenance": provenance,
        "train_summary_by_model": train_summary_by_model or {},
        "models": {
            name: {"summary": data["summary"], "per_video": data["per_video"]}
            for name, data in eval_report["models"].items()
        },
        "representative_cases": representative_cases,
    }
    core_utils.safe_write_bytes(
        os.path.join(out_dir, "eval_report.json"),
        json.dumps(serializable, ensure_ascii=False, indent=2).encode("utf-8"),
    )

    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(_EVAL_CSV_HEADER)
    writer.writerows(
        _build_eval_csv_rows(run_id, created_at, eval_report, provenance, train_summary_by_model)
    )
    core_utils.safe_write_bytes(os.path.join(out_dir, "eval_summary.csv"), csv_buf.getvalue().encode("utf-8-sig"))

    md_lines = ["# Case Study Side-by-Side Comparison", ""]
    for vid in rep_ids:
        v_obj = video_map.get(vid)
        if not v_obj:
            continue
        md_lines.append(f"## [{vid}] {v_obj['title']}")
        md_lines.append("")
        md_lines.append("### Ground Truth")
        for c in v_obj["chapters"]:
            md_lines.append(f"- `{core_utils.seconds_to_timestamp(c['start_time'])}` {c['title']}")
        md_lines.append("")
        for name, data in eval_report["models"].items():
            pred_rec = data["predictions_by_id"].get(vid)
            pv = next((item for item in data["per_video"] if item["video_id"] == vid), None)
            if not pred_rec:
                continue
            score_note = ""
            if pv:
                score_note = (
                    f" (mIoU={pv['mean_tiou']:.3f}, 1-WD={pv['segmentation_agreement']:.3f}, "
                    f"ROUGE-L={pv['rouge_l_f1']:.3f}, {pv['elapsed_sec']:.2f}s)"
                )
            md_lines.append(f"### {name}{score_note}")
            for c in pred_rec.get("predicted_chapters") or []:
                md_lines.append(f"- `{core_utils.seconds_to_timestamp(c['start_time'])}` {c['title']}")
            md_lines.append("")

    core_utils.safe_write_bytes(os.path.join(out_dir, "case_studies.md"), "\n".join(md_lines).encode("utf-8"))


def _build_training_csv_row(cycle_id, parsed, default_ckpt_type=""):
    """統一由 parse_training_logs 結果組裝 consolidated_training_table.csv 單列 (DRY)。"""
    tp = (parsed or {}).get("training_params") or {}
    t_sum = dataset_stats.summarize_parsed_logs(parsed)
    ds_sum = tp.get("dataset_summary") if isinstance(tp.get("dataset_summary"), dict) else {}
    return [
        cycle_id,
        tp.get("saved_at", ""),
        tp.get("checkpoint_type") or default_ckpt_type,
        tp.get("model_id", ""),
        tp.get("epochs", ""),
        tp.get("lora_r", ""),
        tp.get("lora_alpha", ""),
        tp.get("learning_rate", ""),
        tp.get("batch_size", ""),
        tp.get("grad_accum", ""),
        tp.get("max_seq_len", ""),
        ds_sum.get("train_chunks", ""),
        ds_sum.get("val_chunks", ""),
        len((parsed or {}).get("train_steps") or []),
        "" if t_sum["final_train_loss"] is None else t_sum["final_train_loss"],
        "" if t_sum["best_eval_loss"] is None else t_sum["best_eval_loss"],
    ]


def consolidate_runs(eval_reports_dir, out_dir="", training_history_dir="", fallback_history_dir=""):
    """彙整保留下來的多輪原始資料夾與訓練循環，產出統一對應總表 (不佔 10 輪名額)。"""
    clean_eval_dir = core_utils.clean_path(eval_reports_dir)
    target_out = core_utils.clean_path(out_dir) or clean_eval_dir
    os.makedirs(target_out, exist_ok=True)

    eval_rows = []
    discovered_history_dirs = []
    if clean_eval_dir and os.path.isdir(clean_eval_dir):
        for entry, run_dir in core_utils.list_timestamped_dirs(clean_eval_dir, _RUN_DIR_RE, seq_pattern=_RUN_SEQ_RE):
            report_data = dataset_stats._load_json_safe(os.path.join(run_dir, "eval_report.json"), None)
            if not isinstance(report_data, dict) or not report_data.get("models"):
                continue
            run_params = dataset_stats._load_json_safe(os.path.join(run_dir, "run_params.json"), {})
            provenance = report_data.get("models_provenance") or run_params.get("models_provenance") or {}
            train_map = dict(report_data.get("train_summary_by_model") or {})

            tlog_path = os.path.join(run_dir, "training_logs.json")
            if os.path.isfile(tlog_path):
                for m_name in report_data["models"].keys():
                    if m_name not in train_map:
                        parsed_m = dataset_stats.parse_training_logs(tlog_path, run_name=m_name, strict_run_name=True)
                        if parsed_m["train_steps"] or parsed_m["eval_steps"]:
                            train_map[m_name] = dataset_stats.summarize_parsed_logs(parsed_m)

            for prov in provenance.values():
                res_dir = str((prov or {}).get("resolved_dir", "") or "")
                if res_dir:
                    norm_res = os.path.normpath(res_dir)
                    for base_cand in (norm_res, os.path.dirname(norm_res)):
                        cand_hist = os.path.join(base_cand, "training_history")
                        if os.path.isdir(cand_hist) and cand_hist not in discovered_history_dirs:
                            discovered_history_dirs.append(cand_hist)

            eval_rows.extend(_build_eval_csv_rows(
                run_id=report_data.get("run_id") or entry,
                created_at=report_data.get("created_at") or run_params.get("created_at", ""),
                eval_report=report_data,
                models_provenance=provenance,
                train_summary_by_model=train_map,
            ))

    eval_csv_path = os.path.join(target_out, "consolidated_eval_table.csv")
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(_EVAL_CSV_HEADER)
    writer.writerows(eval_rows)
    core_utils.safe_write_bytes(eval_csv_path, csv_buf.getvalue().encode("utf-8-sig"))

    eval_md_path = os.path.join(target_out, "consolidated_eval_table.md")
    md_lines = [
        "| " + " | ".join(_EVAL_CSV_HEADER) + " |",
        "| " + " | ".join(["---"] * len(_EVAL_CSV_HEADER)) + " |",
    ]
    for row in eval_rows:
        md_lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
    core_utils.safe_write_bytes(eval_md_path, "\n".join(md_lines).encode("utf-8"))

    clean_hist_dir = core_utils.clean_path(training_history_dir)
    clean_fallback_hist = core_utils.clean_path(fallback_history_dir)
    if clean_hist_dir and os.path.isdir(clean_hist_dir):
        hist_dirs = [clean_hist_dir]
    elif discovered_history_dirs:
        hist_dirs = discovered_history_dirs
    elif clean_fallback_hist and os.path.isdir(clean_fallback_hist):
        hist_dirs = [clean_fallback_hist]
    else:
        hist_dirs = []
    train_header = [
        "Cycle_ID", "Saved_At", "Checkpoint_Type", "Model_ID", "Epochs",
        "LoRA_r", "LoRA_Alpha", "Learning_Rate", "Batch_Size", "Grad_Accum",
        "Max_Seq_Len", "Train_Chunks", "Val_Chunks", "Train_Steps",
        "Final_Train_Loss", "Best_Eval_Loss",
    ]
    train_rows = []
    for h_dir in hist_dirs:
        for entry, c_dir in core_utils.list_timestamped_dirs(h_dir, trainer._TRAIN_RUN_DIR_RE, seq_pattern=_RUN_SEQ_RE):
            parsed = dataset_stats.parse_training_logs(c_dir)
            tp = parsed.get("training_params") or {}
            if not tp and not parsed["train_steps"] and not parsed["eval_steps"]:
                continue
            train_rows.append(_build_training_csv_row(entry, parsed))

    if not train_rows and not (clean_hist_dir and os.path.isdir(clean_hist_dir)) and clean_eval_dir and os.path.isdir(clean_eval_dir):
        seen_tlogs = set()
        for entry, run_dir in core_utils.list_timestamped_dirs(clean_eval_dir, _RUN_DIR_RE, seq_pattern=_RUN_SEQ_RE):
            tlog_path = os.path.join(run_dir, "training_logs.json")
            if not os.path.isfile(tlog_path):
                continue
            raw_tlog = dataset_stats._load_json_safe(tlog_path, {})
            if not isinstance(raw_tlog, dict):
                continue
            runs_map = raw_tlog.get("runs_data") if isinstance(raw_tlog.get("runs_data"), dict) else None
            run_names = list(runs_map.keys()) if runs_map else [str(raw_tlog.get("primary_run") or "")]
            for r_name in run_names:
                parsed = dataset_stats.parse_training_logs(
                    tlog_path, run_name=r_name, strict_run_name=bool(r_name)
                )
                tp = parsed.get("training_params") or {}
                if not tp and not parsed["train_steps"] and not parsed["eval_steps"]:
                    continue
                t_sum = dataset_stats.summarize_parsed_logs(parsed)
                dedup_key = (
                    tp.get("model_id", ""),
                    tp.get("saved_at", ""),
                    len(parsed["train_steps"]),
                    t_sum["final_train_loss"],
                    t_sum["best_eval_loss"],
                )
                if dedup_key in seen_tlogs:
                    continue
                seen_tlogs.add(dedup_key)
                row_id = f"{entry}:{r_name}" if r_name else entry
                train_rows.append(_build_training_csv_row(row_id, parsed, default_ckpt_type="eval_archived"))

    train_csv_path = os.path.join(target_out, "consolidated_training_table.csv")
    t_buf = io.StringIO()
    t_writer = csv.writer(t_buf)
    t_writer.writerow(train_header)
    t_writer.writerows(train_rows)
    core_utils.safe_write_bytes(train_csv_path, t_buf.getvalue().encode("utf-8-sig"))

    return {
        "eval_csv": eval_csv_path,
        "eval_md": eval_md_path,
        "train_csv": train_csv_path,
        "eval_rows": len(eval_rows),
        "train_rows": len(train_rows),
    }
