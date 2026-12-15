"""CLI entrypoint for dataset visualization, batch evaluation, and offline re-plotting."""

import argparse
import json
import os
import shutil
import sys
import time
from traceback import format_exc

if __package__:
    from .yt_tool import core_utils
    from .yt_tool.i18n import tr
    from .yt_tool.paths import CONFIG_FILE, DATA_DIR
    from .yt_tool.eval import dataset_stats, plotting, runner
else:
    from yt_tool import core_utils
    from yt_tool.i18n import tr
    from yt_tool.paths import CONFIG_FILE, DATA_DIR
    from yt_tool.eval import dataset_stats, plotting, runner


def _parse_name_value(spec):
    if "=" in spec:
        name, value = spec.split("=", 1)
        name = name.strip()
        value = core_utils.clean_model_ref(value)
        if not name or not value:
            raise argparse.ArgumentTypeError(f"Expected non-empty Name=Value, got: {spec}")
        return name, value
    value = core_utils.clean_model_ref(spec)
    if not value:
        raise argparse.ArgumentTypeError(f"Expected non-empty path or Name=Value, got: {spec}")
    base = os.path.basename(value.rstrip("\\/")) or value
    if base.lower().endswith(".json"):
        base = os.path.splitext(base)[0]
    return base, value


def _deduplicate_specs(spec_list):
    seen = {}
    deduped = []
    for name, value in spec_list:
        count = seen.get(name, 0) + 1
        seen[name] = count
        unique_name = name if count == 1 else f"{name}_{count}"
        deduped.append((unique_name, value))
    return deduped


def _add_common_plot_args(parser):
    parser.add_argument("--out-dir", default=str(DATA_DIR / "eval_reports"), help="Output directory for reports and PNG charts.")
    parser.add_argument("--theme", choices=["dark", "light"], default="dark", help="Chart color theme.")
    parser.add_argument("--lang", choices=["zh-tw", "en"], default="zh-tw", help="Chart label language.")
    parser.add_argument("--font-path", default="", help="Optional path to a .ttf/.otf font file.")



def _add_optional_context_args(parser):
    parser.add_argument("--raw-dir", default="", help="Optional path to Datasets_Raw.")
    parser.add_argument("--processed-dir", default="", help="Optional path to Datasets_Processed.")
    parser.add_argument("--queue-file", default="", help="Optional path to current_queue.json.")
    parser.add_argument("--history-file", default="", help="Optional path to crawl_history.json.")
    parser.add_argument("--train-log", default=[], action="append", type=_parse_name_value, help="Training log Name=Path or Path (repeatable).")

def _load_test_videos_or_exit(args):
    try:
        test_videos, leaked_ids = runner.load_test_videos(
            args.test_dir, train_state_path=args.train_state, skip_leaked=args.skip_leaked
        )
    except (FileNotFoundError, ValueError) as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        sys.exit(1)
    if leaked_ids:
        print(f"[WARNING] Detected {len(leaked_ids)} video(s) overlapping with train_state: {leaked_ids}")
    if not test_videos:
        print("[ERROR] No valid test videos loaded.", file=sys.stderr)
        sys.exit(1)
    return test_videos, leaked_ids


def _export_eval_charts(eval_report, test_videos, out_dir, theme, font_path, lang):
    font_path = core_utils.clean_path(font_path)
    plotting.plot_eval_metrics_comparison(eval_report, os.path.join(out_dir, "04_eval_metrics_comparison.png"), theme=theme, font_path=font_path, lang=lang)
    plotting.plot_eval_timing_accuracy(eval_report, os.path.join(out_dir, "05_eval_timing_accuracy.png"), theme=theme, font_path=font_path, lang=lang)
    plotting.plot_eval_structure_and_titles(eval_report, os.path.join(out_dir, "06_eval_structure_and_titles.png"), theme=theme, font_path=font_path, lang=lang)

    video_map = {v["video_id"]: v for v in test_videos}
    rep_ids = runner.select_representative_videos(eval_report, top_n=2)
    for vid in rep_ids:
        v_obj = video_map.get(vid)
        if not v_obj:
            continue
        model_tracks = {}
        for m_name, data in eval_report["models"].items():
            pred_rec = data["predictions_by_id"].get(vid)
            pv = next((item for item in data["per_video"] if item["video_id"] == vid), None)
            if not pred_rec:
                continue
            note = f"(tIoU={pv['mean_tiou']:.2f}, {pv['elapsed_sec']:.1f}s)" if pv else ""
            model_tracks[m_name] = {"chapters": pred_rec.get("predicted_chapters") or [], "note": note}
        if model_tracks:
            safe_vid = core_utils.sanitize_filename(vid, max_len=48, default_fallback="video")
            plotting.plot_case_timeline(
                v_obj,
                model_tracks,
                os.path.join(out_dir, f"07_case_timeline_{safe_vid}.png"),
                theme=theme,
                font_path=font_path,
                lang=lang,
            )


def _read_saved_dirs():
    if not os.path.isfile(CONFIG_FILE):
        return "", ""
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return (
            core_utils.clean_path(cfg.get("crawler_output_dir", "")),
            core_utils.clean_path(cfg.get("dataset_output_dir", "")),
        )
    except Exception:
        return "", ""



def _validate_train_logs_or_exit(log_specs):
    for dummy_name, log_path in (log_specs or []):
        if log_path and not dataset_stats.resolve_train_log_target(log_path):
            print(f"[ERROR] Training log not found at: {log_path}", file=sys.stderr)
            sys.exit(1)


def _validate_optional_context_paths(args):
    checks = (
        ("--raw-dir", getattr(args, "raw_dir", ""), os.path.isdir, "directory"),
        ("--processed-dir", getattr(args, "processed_dir", ""), os.path.isdir, "directory"),
        ("--queue-file", getattr(args, "queue_file", ""), os.path.isfile, "file"),
        ("--history-file", getattr(args, "history_file", ""), os.path.isfile, "file"),
    )
    for flag, raw_val, check_fn, kind in checks:
        cleaned = core_utils.clean_path(raw_val)
        if cleaned and not check_fn(cleaned):
            print(f"[ERROR] {flag} {kind} not found: {cleaned}", file=sys.stderr)
            sys.exit(1)


def _export_optional_stats_and_training_charts(
    run_dir,
    args,
    models_provenance=None,
    fallback_to_saved_dirs=False,
    always_write_stats=False,
):
    """共用於 stats / eval / plot：在同一個 run_dir 內補齊資料統計 (01~02) 與訓練/CV 曲線 (03~03b)。"""
    font_path = core_utils.clean_path(args.font_path)
    cfg_raw, cfg_proc = _read_saved_dirs() if fallback_to_saved_dirs else ("", "")
    raw_dir = core_utils.clean_path(getattr(args, "raw_dir", "")) or cfg_raw
    processed_dir = core_utils.clean_path(getattr(args, "processed_dir", "")) or cfg_proc
    queue_file = core_utils.clean_path(getattr(args, "queue_file", ""))
    history_file = core_utils.clean_path(getattr(args, "history_file", ""))

    stats_meta = {}
    use_default_storage = bool(fallback_to_saved_dirs)
    has_stats_source = bool(raw_dir or processed_dir or queue_file or history_file)
    if always_write_stats or fallback_to_saved_dirs or has_stats_source:
        stats = dataset_stats.collect_crawler_and_dataset_stats(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            queue_file=queue_file,
            history_file=history_file,
            use_default_storage=use_default_storage,
        )
        has_stats_data = (
            stats["raw_video_count"] > 0
            or stats["funnel"]["queue_total"] > 0
            or stats["funnel"]["history_total"] > 0
            or bool(stats["chunks_per_video"])
        )
        if always_write_stats or has_stats_data:
            core_utils.safe_write_bytes(
                os.path.join(run_dir, "stats_summary.json"),
                json.dumps(stats, ensure_ascii=False, indent=2).encode("utf-8"),
            )
            plotting.plot_crawler_funnel(stats, os.path.join(run_dir, "01_crawler_funnel.png"), theme=args.theme, font_path=font_path, lang=args.lang)
            plotting.plot_dataset_distributions(stats, os.path.join(run_dir, "02_dataset_distributions.png"), theme=args.theme, font_path=font_path, lang=args.lang)
            stats_meta = {
                "inputs": {"raw_dir": raw_dir, "processed_dir": processed_dir, "queue_file": queue_file, "history_file": history_file},
                "funnel": stats["funnel"],
                "raw_video_count": stats["raw_video_count"],
                "pos_chunks": stats["pos_chunks"],
                "neg_chunks": stats["neg_chunks"],
            }

    explicit_logs = _deduplicate_specs(list(getattr(args, "train_log", None) or []))
    log_specs = runner.discover_training_log_specs(models_provenance or {}, explicit_logs=explicit_logs)
    train_meta = {}
    lookup_names = (
        {}
        if explicit_logs
        else {
            name: str((prov or {}).get("source_model_name") or name)
            for name, prov in (models_provenance or {}).items()
        }
    )

    def _write_single_train_outputs(run_name, log_path, logs):
        if not logs["train_steps"] and not logs["eval_steps"]:
            print(f"[WARNING] No training or eval loss entries parsed from: {log_path}", file=sys.stderr)
        enriched_logs = {**logs, "primary_run": run_name} if run_name else dict(logs)
        core_utils.safe_write_bytes(
            os.path.join(run_dir, "training_logs.json"),
            json.dumps(enriched_logs, ensure_ascii=False, indent=2).encode("utf-8"),
        )
        plotting.plot_training_curves(enriched_logs, os.path.join(run_dir, "03_training_curves.png"), theme=args.theme, font_path=font_path, lang=args.lang)
        run_summary = dataset_stats.summarize_parsed_logs(logs)
        return {
            "mode": "single",
            "primary_run": run_name,
            "sources": [{"name": run_name, "path": log_path}],
            "training_params": logs.get("training_params") or {},
            "epoch_summary": logs.get("epoch_summary") or [],
            "summary_by_model": {run_name: run_summary} if run_name else {},
            "train_steps_count": len(logs["train_steps"]),
            "eval_steps_count": len(logs["eval_steps"]),
        }

    if len(log_specs) == 1:
        run_name, log_path = log_specs[0]
        if models_provenance and run_name not in models_provenance:
            adapter_keys = [k for k, v in models_provenance.items() if (v or {}).get("is_adapter")]
            if len(models_provenance) == 1:
                run_name = next(iter(models_provenance))
            elif len(adapter_keys) == 1:
                run_name = adapter_keys[0]
        lookup_name = lookup_names.get(run_name, run_name)
        train_meta = _write_single_train_outputs(
            run_name, log_path, dataset_stats.parse_training_logs(log_path, run_name=lookup_name)
        )
    elif len(log_specs) >= 2:
        cv_data = dataset_stats.aggregate_cv_training_logs(log_specs, lookup_names=lookup_names)
        valid_runs = cv_data["runs"]
        if len(valid_runs) == 1:
            only_run = valid_runs[0]
            train_meta = _write_single_train_outputs(
                only_run["name"], only_run["source"], only_run["parsed"]
            )
        elif len(valid_runs) >= 2:
            serializable_cv = {
                "runs": [
                    {k: v for k, v in run.items() if k != "parsed"}
                    for run in valid_runs
                ],
                "mean_curve": cv_data["mean_curve"],
                "best_eval_mean": cv_data["best_eval_mean"],
                "best_eval_std": cv_data["best_eval_std"],
            }
            primary_run = valid_runs[-1]
            primary_logs = {**primary_run["parsed"], "primary_run": primary_run["name"]}
            runs_data = {run["name"]: run["parsed"] for run in valid_runs}
            core_utils.safe_write_bytes(
                os.path.join(run_dir, "training_logs.json"),
                json.dumps({**primary_logs, "runs_data": runs_data, "cv_comparison": serializable_cv}, ensure_ascii=False, indent=2).encode("utf-8"),
            )
            plotting.plot_training_curves(primary_logs, os.path.join(run_dir, "03_training_curves.png"), theme=args.theme, font_path=font_path, lang=args.lang)
            plotting.plot_cv_comparison(cv_data, os.path.join(run_dir, "03b_cv_comparison.png"), theme=args.theme, font_path=font_path, lang=args.lang)
            train_meta = {
                "mode": "multi_or_cv",
                "primary_run": primary_run["name"],
                "sources": [{"name": r["name"], "path": r["source"], "best_eval_loss": r["best_eval_loss"], "final_train_loss": r["final_train_loss"], "training_params": r["training_params"]} for r in valid_runs],
                "summary_by_model": {r["name"]: dataset_stats.summarize_parsed_logs(r["parsed"]) for r in valid_runs},
                "best_eval_mean": cv_data["best_eval_mean"],
                "best_eval_std": cv_data["best_eval_std"],
            }
        else:
            print("[WARNING] No training or eval loss entries parsed from the provided training logs.", file=sys.stderr)

    return stats_meta, train_meta


def _safe_export_optional_charts(
    run_dir,
    args,
    models_provenance=None,
    fallback_to_saved_dirs=False,
    log_cb=print,
):
    try:
        return _export_optional_stats_and_training_charts(
            run_dir,
            args,
            models_provenance=models_provenance,
            fallback_to_saved_dirs=fallback_to_saved_dirs,
            always_write_stats=False,
        )
    except Exception as exc:
        log_cb(f"[WARNING] 附加統計或訓練圖表產出失敗（不影響主要評測報表）: {exc}")
        return {}, {}


def _build_run_label(names):
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]}_vs_{names[1]}"
    return f"{names[0]}_vs_{names[1]}_plus{len(names) - 2}"


def _build_eval_run_params(run_id, command, args, test_videos, leaked_ids, models_provenance, eval_report):
    return {
        "run_id": run_id,
        "command": command,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "argv": list(getattr(args, "cli_argv", [])),
        "inputs": {
            "test_dir": core_utils.clean_path(args.test_dir),
            "train_state": core_utils.clean_path(args.train_state),
            "skip_leaked": bool(args.skip_leaked),
            "leaked_video_ids": leaked_ids,
            "test_video_count": len(test_videos),
            "test_video_ids": [v["video_id"] for v in test_videos],
        },
        "eval_params": {
            "window_size": getattr(args, "window_size", None),
            "stride": getattr(args, "stride", None),
            "min_interval": getattr(args, "min_interval", None),
            "quantization": getattr(args, "quantization", ""),
            "precision": getattr(args, "precision", ""),
            "base_override": core_utils.clean_model_ref(getattr(args, "base_override", "")),
        },
        "plot_params": {
            "theme": args.theme,
            "lang": args.lang,
            "font_path": core_utils.clean_path(args.font_path),
        },
        "models_provenance": models_provenance,
        "summary_metrics": runner.extract_summary_metrics(eval_report),
    }


def cmd_stats(args, log_cb=print):
    base_out_dir = core_utils.clean_path(args.out_dir)
    font_path = core_utils.clean_path(args.font_path)
    log_specs = _deduplicate_specs(list(getattr(args, "train_log", None) or []))
    _validate_train_logs_or_exit(log_specs)
    _validate_optional_context_paths(args)

    stats_label = ""
    if len(log_specs) == 1:
        preview = dataset_stats.parse_training_logs(log_specs[0][1])
        tp = preview.get("training_params") or {}
        if tp.get("model_id"):
            stats_label = os.path.basename(str(tp["model_id"]).rstrip("\\/"))
        else:
            stats_label = log_specs[0][0]
    elif len(log_specs) >= 2:
        stats_label = _build_run_label([name for name, dummy_p in log_specs])

    run_id, run_dir = runner.prepare_run_directory(base_out_dir, "stats", label=stats_label)
    try:
        has_explicit_dirs = bool(core_utils.clean_path(args.raw_dir) or core_utils.clean_path(args.processed_dir))
        has_explicit_data = bool(
            has_explicit_dirs
            or core_utils.clean_path(args.queue_file)
            or core_utils.clean_path(args.history_file)
        )
        has_explicit_logs = bool(log_specs)

        force_saved_stats = bool(getattr(args, "include_dataset_stats", False))
        stats_meta, train_meta = _export_optional_stats_and_training_charts(
            run_dir,
            args,
            fallback_to_saved_dirs=force_saved_stats or not (has_explicit_dirs or (has_explicit_logs and not has_explicit_data)),
            always_write_stats=has_explicit_data or force_saved_stats or (not has_explicit_logs),
        )
        if (
            stats_meta.get("raw_video_count", 0) == 0
            and (stats_meta.get("funnel") or {}).get("queue_total", 0) == 0
            and (stats_meta.get("funnel") or {}).get("history_total", 0) == 0
            and not log_specs
        ):
            print(
                "[ERROR] No crawler history, raw JSONs, or training log found; "
                "pass --raw-dir / --processed-dir / --history-file / --train-log explicitly.",
                file=sys.stderr,
            )
            sys.exit(1)

        runner.save_run_params(run_dir, {
            "run_id": run_id,
            "command": "stats",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "argv": list(getattr(args, "cli_argv", [])),
            "plot_params": {"theme": args.theme, "lang": args.lang, "font_path": font_path},
            "dataset_stats": stats_meta,
            "training_stats": train_meta,
        })
        runner.prune_old_runs(base_out_dir, keep_latest=10)
    except BaseException:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    log_cb(f"Dataset statistics and charts saved to: {run_dir}")
    return run_dir


def _cleanup_run_dir_if_empty_or_cancelled(run_dir, exc):
    if isinstance(exc, runner.EvalCancelledError):
        shutil.rmtree(run_dir, ignore_errors=True)
        return
    has_artifacts = os.path.isdir(run_dir) and any(
        filename == "eval_report.json" or filename.startswith("predictions_")
        for filename in os.listdir(run_dir)
    )
    if not has_artifacts:
        shutil.rmtree(run_dir, ignore_errors=True)


def cmd_eval(args, log_cb=print, progress_cb=None, cancel_event=None):
    if args.window_size <= 0 or args.stride < 0 or args.stride >= args.window_size or args.min_interval < 0:
        print(
            "[ERROR] Invalid parameters: require window_size > 0, 0 <= stride < window_size, and min_interval >= 0.",
            file=sys.stderr,
        )
        sys.exit(1)

    _validate_train_logs_or_exit(getattr(args, "train_log", None))
    _validate_optional_context_paths(args)
    base_out_dir = core_utils.clean_path(args.out_dir)
    base_override = core_utils.clean_model_ref(args.base_override)
    models = _deduplicate_specs(args.model)
    test_videos, leaked_ids = _load_test_videos_or_exit(args)

    label = _build_run_label([name for name, dummy_path in models])
    run_id, run_dir = runner.prepare_run_directory(base_out_dir, "eval", label=label)
    try:
        model_preds = {}
        models_provenance = {}
        used_pred_files = set()
        clean_test_dir = core_utils.clean_path(args.test_dir)
        total_models = len(models)
        total_videos = len(test_videos)
        for model_index, (name, path) in enumerate(models):
            if cancel_event is not None and cancel_event.is_set():
                raise runner.EvalCancelledError("Evaluation cancelled by user.")
            log_cb(f"=== Running model [{name}]: {path} ===")

            def _model_progress(step, total, msg, current_model=model_index, model_name=name):
                if progress_cb is None:
                    return
                if total <= 0:
                    progress_cb(0, 0, f"[{model_name}] {msg}")
                else:
                    progress_cb(
                        current_model * total_videos + step,
                        total_models * total_videos,
                        f"[{model_name}] {msg}",
                    )

            records, model_meta = runner.run_model_on_test_videos(
                test_videos=test_videos,
                model_path=path,
                base_model_override=base_override,
                quantization=args.quantization,
                precision=args.precision,
                window_size=args.window_size,
                stride=args.stride,
                min_interval=args.min_interval,
                log_cb=log_cb,
                run_id=run_id,
                test_dir=clean_test_dir,
                cancel_event=cancel_event,
                progress_cb=_model_progress,
            )
            base_safe = core_utils.sanitize_filename(name, max_len=48, default_fallback="model")
            safe_name = base_safe
            suffix_idx = 2
            while safe_name.lower() in used_pred_files:
                safe_name = f"{base_safe}_{suffix_idx}"
                suffix_idx += 1
            used_pred_files.add(safe_name.lower())
            pred_file = os.path.join(run_dir, f"predictions_{safe_name}.json")
            core_utils.safe_write_bytes(
                pred_file,
                json.dumps({"model": name, "metadata": model_meta, "predictions": records}, ensure_ascii=False, indent=2).encode("utf-8"),
            )
            model_preds[name] = records
            models_provenance[name] = {"prediction_file": pred_file, **model_meta}

        eval_report = runner.evaluate_models(test_videos, model_preds)
        if progress_cb is not None:
            progress_cb(0, 0, tr("正在計算指標並繪製圖表..."))
        stats_meta, train_meta = _safe_export_optional_charts(
            run_dir,
            args,
            models_provenance=models_provenance,
            fallback_to_saved_dirs=bool(getattr(args, "include_dataset_stats", False)),
            log_cb=log_cb,
        )
        runner.save_eval_outputs(
            run_dir, eval_report, test_videos, leaked_ids,
            run_id=run_id, models_provenance=models_provenance,
            train_summary_by_model=train_meta.get("summary_by_model"),
        )
        _export_eval_charts(eval_report, test_videos, run_dir, args.theme, args.font_path, args.lang)
        run_params = _build_eval_run_params(run_id, "eval", args, test_videos, leaked_ids, models_provenance, eval_report)
        if stats_meta:
            run_params["dataset_stats"] = stats_meta
        if train_meta:
            run_params["training_stats"] = train_meta

        runner.save_run_params(run_dir, run_params)
        runner.prune_old_runs(base_out_dir, keep_latest=10)
    except BaseException as exc:
        _cleanup_run_dir_if_empty_or_cancelled(run_dir, exc)
        if os.path.isdir(run_dir):
            log_cb(f"[WARNING] 後續步驟失敗，已保留既有輸出檔案於: {run_dir}")
        raise
    log_cb(f"Evaluation report and charts saved to: {run_dir}")
    return run_dir, runner.extract_summary_metrics(eval_report)

def cmd_plot(args):
    _validate_train_logs_or_exit(getattr(args, "train_log", None))
    _validate_optional_context_paths(args)
    base_out_dir = core_utils.clean_path(args.out_dir)
    preds = _deduplicate_specs(args.pred)
    test_videos, leaked_ids = _load_test_videos_or_exit(args)

    model_preds = {}
    models_provenance = {}
    for name, path in preds:
        clean_pred = core_utils.clean_path(path)
        try:
            records, pred_meta = runner.load_predictions_bundle(clean_pred)
        except (OSError, ValueError, json.JSONDecodeError) as err:
            print(f"[ERROR] Failed to load predictions ({clean_pred}): {err}", file=sys.stderr)
            sys.exit(1)
        model_preds[name] = records
        models_provenance[name] = {"source_prediction_file": clean_pred, **pred_meta}

    eval_report = runner.evaluate_models(test_videos, model_preds)
    if all(d["summary"].get("video_count", 0) == 0 for d in eval_report["models"].values()):
        print("[ERROR] No matching video_id found between --test and --pred files.", file=sys.stderr)
        sys.exit(1)

    label = _build_run_label([name for name, dummy_path in preds])
    run_id, run_dir = runner.prepare_run_directory(base_out_dir, "plot", label=label)
    try:
        stats_meta, train_meta = _safe_export_optional_charts(
            run_dir,
            args,
            models_provenance=models_provenance,
            fallback_to_saved_dirs=bool(getattr(args, "include_dataset_stats", False)),
        )
        runner.save_eval_outputs(
            run_dir, eval_report, test_videos, leaked_ids,
            run_id=run_id, models_provenance=models_provenance,
            train_summary_by_model=train_meta.get("summary_by_model"),
        )
        _export_eval_charts(eval_report, test_videos, run_dir, args.theme, args.font_path, args.lang)
        run_params = _build_eval_run_params(run_id, "plot", args, test_videos, leaked_ids, models_provenance, eval_report)
        if stats_meta:
            run_params["dataset_stats"] = stats_meta
        if train_meta:
            run_params["training_stats"] = train_meta

        runner.save_run_params(run_dir, run_params)
        runner.prune_old_runs(base_out_dir, keep_latest=10)
    except BaseException as exc:
        _cleanup_run_dir_if_empty_or_cancelled(run_dir, exc)
        if os.path.isdir(run_dir):
            print(f"[WARNING] 後續步驟失敗，已保留既有輸出檔案於: {run_dir}", file=sys.stderr)
        raise
    print(f"Offline evaluation report and charts saved to: {run_dir}")

def _prompt_eval_argv():
    test_path = input("請輸入測試檔案 (.json) 或測試資料夾路徑: ").strip()
    model_path = input("請輸入模型路徑 (Checkpoints / final_model / HF Hub ID): ").strip()
    base_compare = input("選填 - 對照組 Base 模型路徑 (直接按 Enter 略過): ").strip()
    if not test_path or not model_path:
        raise SystemExit("必須提供測試路徑與模型路徑。")
    argv = ["eval", "--test", test_path]
    if base_compare:
        argv.extend(["--model", base_compare])
    argv.extend(["--model", model_path])
    return argv


def cmd_summarize(args, log_cb=print):
    eval_dir = core_utils.clean_path(args.eval_dir)
    if not eval_dir or not os.path.isdir(eval_dir):
        print(f"[ERROR] Evaluation reports directory not found: {eval_dir}", file=sys.stderr)
        sys.exit(1)
    hist_dir = core_utils.clean_path(args.training_history)
    if hist_dir and not os.path.isdir(hist_dir):
        print(f"[ERROR] Training history directory not found: {hist_dir}", file=sys.stderr)
        sys.exit(1)
    fallback_hist = ""
    if not hist_dir:
        saved_cfg = dataset_stats._load_json_safe(CONFIG_FILE, {})
        t4_out = core_utils.clean_path(saved_cfg.get("t4_output_dir", "") if isinstance(saved_cfg, dict) else "")
        if t4_out:
            cand_hist = os.path.join(t4_out, "training_history")
            if os.path.isdir(cand_hist):
                fallback_hist = cand_hist
    res = runner.consolidate_runs(
        eval_dir,
        out_dir=args.out_dir,
        training_history_dir=hist_dir,
        fallback_history_dir=fallback_hist,
    )
    log_cb(f"Consolidated eval ({res['eval_rows']} rows) -> {res['eval_csv']}")
    log_cb(f"Consolidated training ({res['train_rows']} rows) -> {res['train_csv']}")
    return res


def run_worker_task(payload, emit_cb, cancel_event):
    """Background-worker entrypoint shared by the GUI evaluation tab and CLI."""
    if not isinstance(payload, dict):
        emit_cb("ERROR", tr("無效的評測參數配置！"))
        sys.exit(1)

    action = str(payload.get("action", "eval") or "eval").strip().lower()
    out_dir = core_utils.clean_path(payload.get("out_dir", "")) or str(DATA_DIR / "eval_reports")
    theme = str(payload.get("theme", "dark") or "dark")
    lang = str(payload.get("lang", "zh-tw") or "zh-tw")

    def _log(message):
        emit_cb("LOG", str(message))

    def _progress(step, total, message):
        emit_cb("PROGRESS", {"step": step, "total": total, "msg": str(message)})

    try:
        if action == "eval":
            test_dir = core_utils.clean_path(payload.get("test_dir", ""))
            model_path = core_utils.clean_model_ref(payload.get("model_path", ""))
            if not test_dir:
                emit_cb("ERROR", tr("請先選擇測試資料夾或單一爬蟲 JSON 檔案！"))
                sys.exit(1)
            if not model_path:
                emit_cb("ERROR", tr("請先選擇要評測的模型路徑或 Hugging Face ID！"))
                sys.exit(1)

            models = []
            if payload.get("compare_baseline"):
                baseline_ref = core_utils.clean_model_ref(payload.get("baseline_model", ""))
                if not baseline_ref:
                    emit_cb("ERROR", tr("已勾選對照組模型，請填寫對照組模型路徑或 Hugging Face ID！"))
                    sys.exit(1)
                models.append(("Base", baseline_ref))

            main_name, main_ref = _parse_name_value(model_path)
            if models and main_name == "Base":
                main_name = "Model"
            models.append((main_name, main_ref))

            args = argparse.Namespace(
                test_dir=test_dir,
                model=models,
                train_state=core_utils.clean_path(payload.get("train_state", "")),
                skip_leaked=bool(payload.get("skip_leaked", False)),
                base_override="",
                quantization=str(payload.get("quantization", "4-bit (QLoRA - 最省 VRAM)")),
                precision=str(payload.get("precision", "bfloat16")),
                window_size=int(payload.get("window_size", 60)),
                stride=int(payload.get("stride", 15)),
                min_interval=int(payload.get("min_interval", 10)),
                include_dataset_stats=bool(payload.get("include_dataset_stats", True)),
                raw_dir="",
                processed_dir="",
                queue_file="",
                history_file="",
                train_log=[],
                out_dir=out_dir,
                theme=theme,
                lang=lang,
                font_path="",
                cli_argv=["--worker-mode", "eval"],
            )
            run_dir, summary = cmd_eval(
                args,
                log_cb=_log,
                progress_cb=_progress,
                cancel_event=cancel_event,
            )
            emit_cb("EVAL_RESULT", {"action": "eval", "run_dir": run_dir, "summary": summary})
            emit_cb("DONE", tr("批次評測與畫圖完成！報告已儲存至：\n{path}").format(path=run_dir))

        elif action == "stats":
            _progress(0, 0, tr("正在統計資料集並繪製圖表..."))
            model_path = core_utils.clean_model_ref(payload.get("model_path", ""))
            train_logs = []
            if model_path and dataset_stats.resolve_train_log_target(model_path):
                train_logs.append(_parse_name_value(model_path))
            args = argparse.Namespace(
                raw_dir="",
                processed_dir="",
                queue_file="",
                history_file="",
                train_log=train_logs,
                include_dataset_stats=bool(payload.get("include_dataset_stats", True)),
                out_dir=out_dir,
                theme=theme,
                lang=lang,
                font_path="",
                cli_argv=["--worker-mode", "stats"],
            )
            run_dir = cmd_stats(args, log_cb=_log)
            emit_cb("EVAL_RESULT", {"action": "stats", "run_dir": run_dir, "summary": {}})
            emit_cb("DONE", tr("資料與訓練圖表已產出至：\n{path}").format(path=run_dir))

        elif action == "summarize":
            _progress(0, 0, tr("正在彙整歷次評測與訓練總表..."))
            args = argparse.Namespace(
                eval_dir=out_dir,
                training_history="",
                out_dir="",
                cli_argv=["--worker-mode", "summarize"],
            )
            result = cmd_summarize(args, log_cb=_log)
            emit_cb("EVAL_RESULT", {"action": "summarize", "run_dir": out_dir, "summary": result})
            emit_cb(
                "DONE",
                tr("歷次總表彙整完成（評測 {e} 筆 / 訓練 {t} 筆），儲存於：\n{path}").format(
                    e=result["eval_rows"], t=result["train_rows"], path=out_dir
                ),
            )
        else:
            emit_cb("ERROR", tr("不支援的評測作業類型：{act}").format(act=action))
            sys.exit(1)

    except runner.EvalCancelledError:
        emit_cb("STOPPED", tr("評測作業已由使用者安全中斷（未完成之半成品目錄已清除）。"))
    except SystemExit as error:
        if error.code not in (None, 0):
            emit_cb("ERROR", tr("評測參數或輸入檔案檢查失敗，請查看終端日誌。"))
            sys.exit(1)
    except Exception as error:
        emit_cb("LOG", f"[Exception Traceback]\n{format_exc()}")
        emit_cb("ERROR", str(error))
        sys.exit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description="ChapterSlm Evaluation & Visualization CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_stats = sub.add_parser("stats", help="Generate crawler funnel, dataset distributions, and training curve charts.")
    _add_optional_context_args(p_stats)
    p_stats.add_argument("--include-dataset-stats", action="store_true", help="Also bundle crawler funnel & dataset distribution charts using saved config dirs.")
    _add_common_plot_args(p_stats)
    p_stats.set_defaults(func=cmd_stats)

    p_eval = sub.add_parser("eval", help="Run batch inference on test JSONs, evaluate, and export charts.")
    p_eval.add_argument("--test", "--test-dir", dest="test_dir", required=True, help="Directory of held-out test .json files.")
    p_eval.add_argument("--model", required=True, action="append", type=_parse_name_value, help="Model spec Name=PathOrHubId (repeatable).")
    p_eval.add_argument("--train-state", default="", help="Optional dataset_state.json to detect data leakage.")
    p_eval.add_argument("--skip-leaked", action="store_true", help="Exclude test videos found in train_state.")
    p_eval.add_argument("--base-override", default="", help="Optional base model override.")
    p_eval.add_argument("--quantization", default="4-bit (QLoRA - 最省 VRAM)")
    p_eval.add_argument("--precision", default="bfloat16", choices=["bfloat16", "float16"])
    p_eval.add_argument("--window-size", type=int, default=60)
    p_eval.add_argument("--stride", type=int, default=15)
    p_eval.add_argument("--min-interval", type=int, default=10)
    p_eval.add_argument("--include-dataset-stats", action="store_true", help="Also bundle crawler funnel & dataset distribution charts using saved config dirs.")
    _add_optional_context_args(p_eval)
    _add_common_plot_args(p_eval)
    p_eval.set_defaults(func=cmd_eval)

    p_plot = sub.add_parser("plot", help="Evaluate saved predictions JSONs offline without GPU and export charts.")
    p_plot.add_argument("--test", "--test-dir", dest="test_dir", required=True, help="Directory of held-out test .json files.")
    p_plot.add_argument("--pred", required=True, action="append", type=_parse_name_value, help="Prediction file Name=predictions.json (repeatable).")
    p_plot.add_argument("--train-state", default="", help="Optional dataset_state.json to detect data leakage.")
    p_plot.add_argument("--skip-leaked", action="store_true", help="Exclude test videos found in train_state.")
    p_plot.add_argument("--include-dataset-stats", action="store_true", help="Also bundle crawler funnel & dataset distribution charts using saved config dirs.")
    _add_optional_context_args(p_plot)
    _add_common_plot_args(p_plot)
    p_plot.set_defaults(func=cmd_plot)

    p_sum = sub.add_parser("summarize", help="Consolidate saved raw eval/training runs into summary CSV/MD tables.")
    p_sum.add_argument("--eval-dir", default=str(DATA_DIR / "eval_reports"), help="Directory containing saved eval run folders.")
    p_sum.add_argument("--training-history", default="", help="Optional path to training_history directory.")
    p_sum.add_argument("--out-dir", default="", help="Output directory for consolidated tables (defaults to --eval-dir).")
    p_sum.set_defaults(func=cmd_summarize)


    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    if not raw_argv:
        raw_argv = _prompt_eval_argv()
    elif raw_argv[0].startswith("-") and raw_argv[0] not in ("-h", "--help"):
        raw_argv = ["eval"] + raw_argv

    args = parser.parse_args(raw_argv)
    args.cli_argv = raw_argv
    args.func(args)


if __name__ == "__main__":
    main()
