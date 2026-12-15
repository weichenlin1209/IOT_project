import csv
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import evaluate
from yt_tool import trainer
from yt_tool.eval import dataset_stats, runner
from yt_tool.storage import HistoryManager, QueueStateManager


class EvalRunnerAndCliTests(unittest.TestCase):
    def _sample_video_json(self, vid="vid_single_1"):
        return {
            "video_id": vid,
            "title": "Single Video Test",
            "duration": 300.0,
            "chapters": [
                {"start_time": 0.0, "title": "Intro"},
                {"start_time": 120.0, "title": "Main Part"},
                {"start_time": 240.0, "title": "Wrap Up"},
            ],
            "subtitles": [
                {"start": 0.0, "text": "Hello world."},
                {"start": 120.0, "text": "Now the main section."},
                {"start": 240.0, "text": "Final summary here."},
            ],
        }

    def _find_latest_run_dir(self, base_out_dir, command):
        matches = [
            os.path.join(base_out_dir, entry)
            for entry in sorted(os.listdir(base_out_dir))
            if os.path.isdir(os.path.join(base_out_dir, entry)) and f"_{command}" in entry
        ]
        self.assertGreaterEqual(len(matches), 1)
        return matches[-1]

    def test_load_test_videos_supports_single_json_and_leakage_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            single_file = os.path.join(tmp, "sample.json")
            with open(single_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_single_1"), f)

            videos, leaked = runner.load_test_videos(f' "{single_file}" ')
            self.assertEqual(len(videos), 1)
            self.assertEqual(videos[0]["video_id"], "vid_single_1")
            self.assertEqual(leaked, [])

            train_state = os.path.join(tmp, "dataset_state.json")
            with open(train_state, "w", encoding="utf-8") as f:
                json.dump({"vid_single_1": {"status": "TRAINED"}}, f)

            filtered_videos, leaked_ids = runner.load_test_videos(single_file, train_state_path=train_state, skip_leaked=True)
            self.assertEqual(filtered_videos, [])
            self.assertEqual(leaked_ids, ["vid_single_1"])

            bad_ext = os.path.join(tmp, "notes.txt")
            with open(bad_ext, "w", encoding="utf-8") as f:
                f.write("plain text")
            with self.assertRaises(ValueError):
                runner.load_test_videos(bad_ext)

    def test_load_test_videos_deduplicates_ids_and_normalizes_none_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            first_path = os.path.join(tmp, "first.json")
            duplicate_path = os.path.join(tmp, "duplicate.json")
            first_video = self._sample_video_json("vid_duplicate")
            duplicate_video = self._sample_video_json("vid_duplicate")
            duplicate_video["subtitles"][0]["start"] = None
            duplicate_video["chapters"][0]["start_time"] = None

            with open(first_path, "w", encoding="utf-8") as f:
                json.dump(first_video, f)
            with open(duplicate_path, "w", encoding="utf-8") as f:
                json.dump(duplicate_video, f)

            videos, leaked = runner.load_test_videos(tmp)

            self.assertEqual(len(videos), 1)
            self.assertEqual(videos[0]["video_id"], "vid_duplicate")
            self.assertEqual(leaked, [])

            only_nullable = os.path.join(tmp, "nullable.json")
            nullable_video = self._sample_video_json("vid_nullable")
            nullable_video["subtitles"][0]["start"] = None
            nullable_video["subtitles"].insert(1, {"start": 10.0, "text": None})
            nullable_video["chapters"][0]["start_time"] = None
            nullable_video["chapters"][0]["title"] = None
            with open(only_nullable, "w", encoding="utf-8") as f:
                json.dump(nullable_video, f)

            nullable_videos, nullable_leaked = runner.load_test_videos(only_nullable)
            self.assertEqual(nullable_videos[0]["subtitles"][0]["start"], 0.0)
            self.assertEqual(len(nullable_videos[0]["subtitles"]), 3)
            self.assertEqual(nullable_videos[0]["chapters"][0]["start_time"], 0.0)
            self.assertEqual(nullable_videos[0]["chapters"][0]["title"], "Untitled Chapter")
            self.assertEqual(nullable_leaked, [])

    def test_cli_eval_rejects_invalid_window_parameters_before_loading_test_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_file = os.path.join(tmp, "sample.json")
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_001"), f)

            with patch.object(runner, "load_test_videos") as mock_load:
                with self.assertRaises(SystemExit) as ctx:
                    evaluate.main([
                        "eval",
                        "--test", test_file,
                        "--model", "unused-model",
                        "--window-size", "10",
                        "--stride", "10",
                    ])

            self.assertEqual(ctx.exception.code, 1)
            mock_load.assert_not_called()

    def test_run_model_on_test_videos_and_cli_plain_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_file = os.path.join(tmp, "sample.json")
            out_dir = os.path.join(tmp, "reports")
            model_dir_a = os.path.join(tmp, "run1", "final_model")
            model_dir_b = os.path.join(tmp, "run2", "final_model")
            os.makedirs(model_dir_a)
            os.makedirs(model_dir_b)
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_001"), f)

            fake_res = {
                "text": "00:00 - Intro\n02:00 - Main Part\n04:00 - Wrap Up",
                "clusters": [
                    {"start_time": 0.0, "title": "Intro"},
                    {"start_time": 120.0, "title": "Main Part"},
                    {"start_time": 240.0, "title": "Wrap Up"},
                ],
                "raw_windows": [{"local_count": 3, "raw_output": "[1] Main Part\n[2] Wrap Up"}],
                "elapsed_sec": 1.25,
                "cancelled": False,
            }

            with patch("yt_tool.inferencer.load_inference_session", return_value={"mock": True}) as mock_load, \
                 patch("yt_tool.inferencer.infer_subtitles", return_value=fake_res) as mock_infer, \
                 patch("yt_tool.inferencer.close_inference_session") as mock_close:
                evaluate.main([
                    "--test", test_file,
                    "--model", model_dir_a,
                    "--model", model_dir_b,
                    "--out-dir", out_dir,
                    "--lang", "en",
                ])

            self.assertEqual(mock_load.call_count, 2)
            self.assertEqual(mock_infer.call_count, 2)
            self.assertEqual(mock_close.call_count, 2)

            run_dir = self._find_latest_run_dir(out_dir, "eval")
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "run_params.json")))
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "predictions_final_model.json")))
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "predictions_final_model_2.json")))
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "eval_report.json")))
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "eval_summary.csv")))
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "case_studies.md")))
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "04_eval_metrics_comparison.png")))
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "07_case_timeline_vid_001.png")))

    def test_select_representative_videos_skips_empty_last_model(self):
        report = {
            "models": {
                "Good": {"per_video": [{"video_id": "v1", "mean_tiou": 0.9}]},
                "Empty": {"per_video": []},
            }
        }
        self.assertEqual(runner.select_representative_videos(report), ["v1"])

    def test_cli_missing_test_path_exits_and_long_model_names_do_not_collide(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "not_found")
            with self.assertRaises(SystemExit) as ctx:
                evaluate.main(["--test", missing, "--model", "Base=meta-llama/Llama-3.2-3B-Instruct"])
            self.assertEqual(ctx.exception.code, 1)

            test_file = os.path.join(tmp, "sample.json")
            out_dir = os.path.join(tmp, "reports")
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_001"), f)

            fake_res = {
                "text": "00:00 - Intro",
                "clusters": [{"start_time": 0.0, "title": "Intro"}],
                "raw_windows": [{"local_count": 3, "raw_output": "None"}],
                "elapsed_sec": 0.5,
                "cancelled": False,
            }
            with patch("yt_tool.inferencer.load_inference_session", return_value={"mock": True}), \
                 patch("yt_tool.inferencer.infer_subtitles", return_value=fake_res), \
                 patch("yt_tool.inferencer.close_inference_session"):
                evaluate.main([
                    "--test", test_file,
                    "--model", "very_long_prefix_exceeding_48_characters_model_name_alpha_variant=modelA",
                    "--model", "very_long_prefix_exceeding_48_characters_model_name_beta_variant=modelB",
                    "--out-dir", out_dir,
                    "--lang", "en",
                ])

            run_dir = self._find_latest_run_dir(out_dir, "eval")
            pred_files = sorted(fn for fn in os.listdir(run_dir) if fn.startswith("predictions_"))
            self.assertEqual(len(pred_files), 2)

    def test_cli_stats_missing_train_log_exits_and_reads_config_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_log = os.path.join(tmp, "missing_trainer_state.json")
            with self.assertRaises(SystemExit) as ctx:
                evaluate.main(["stats", "--train-log", missing_log, "--out-dir", tmp, "--lang", "en"])
            self.assertEqual(ctx.exception.code, 1)

            raw_dir = os.path.join(tmp, "Datasets_Raw")
            proc_dir = os.path.join(tmp, "Datasets_Processed")
            out_dir = os.path.join(tmp, "reports")
            cfg_file = os.path.join(tmp, "yt_tool_config.json")
            queue_file = os.path.join(tmp, "queue.json")
            hist_file = os.path.join(tmp, "history.json")
            os.makedirs(raw_dir)
            os.makedirs(proc_dir)

            with open(os.path.join(raw_dir, "v1.json"), "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_cfg_1"), f)
            with open(cfg_file, "w", encoding="utf-8") as f:
                json.dump({"crawler_output_dir": raw_dir, "dataset_output_dir": proc_dir}, f)
            with open(queue_file, "w", encoding="utf-8") as f:
                json.dump([], f)
            with open(hist_file, "w", encoding="utf-8") as f:
                json.dump({}, f)

            with patch.object(evaluate, "CONFIG_FILE", cfg_file):
                evaluate.main([
                    "stats",
                    "--queue-file", queue_file,
                    "--history-file", hist_file,
                    "--out-dir", out_dir,
                    "--lang", "en",
                ])

            run_dir = self._find_latest_run_dir(out_dir, "stats")
            with open(os.path.join(run_dir, "stats_summary.json"), "r", encoding="utf-8") as f:
                summary = json.load(f)
            self.assertEqual(summary["raw_video_count"], 1)
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "run_params.json")))
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "01_crawler_funnel.png")))
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "02_dataset_distributions.png")))

    def test_cli_plot_missing_pred_and_id_mismatch_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_file = os.path.join(tmp, "sample.json")
            out_dir = os.path.join(tmp, "reports")
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_real_1"), f)

            missing_pred = os.path.join(tmp, "missing_pred.json")
            with self.assertRaises(SystemExit) as ctx_missing:
                evaluate.main(["plot", "--test", test_file, "--pred", f"LoRA={missing_pred}", "--out-dir", out_dir, "--lang", "en"])
            self.assertEqual(ctx_missing.exception.code, 1)

            mismatch_pred = os.path.join(tmp, "mismatch_pred.json")
            with open(mismatch_pred, "w", encoding="utf-8") as f:
                json.dump([{"video_id": "other_id", "predicted_chapters": [{"start_time": 0.0, "title": "Intro"}]}], f)
            with self.assertRaises(SystemExit) as ctx_mismatch:
                evaluate.main(["plot", "--test", test_file, "--pred", f"LoRA={mismatch_pred}", "--out-dir", out_dir, "--lang", "en"])
            self.assertEqual(ctx_mismatch.exception.code, 1)


    def test_eval_and_plot_preserve_provenance_across_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_file = os.path.join(tmp, "sample.json")
            out_dir = os.path.join(tmp, "reports")
            model_dir = os.path.join(tmp, "Checkpoints", "final_model")
            os.makedirs(model_dir)
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_trace_1"), f)

            mock_session = {
                "resolved_dir": model_dir,
                "base_target": "meta-llama/Llama-3.2-3B-Instruct",
                "is_adapter": True,
                "adapter_config": {"r": 16, "lora_alpha": 32},
                "training_params": {"epochs": 3, "learning_rate": 0.0002, "dataset_summary": {"train_chunks": 120}},
            }
            fake_res = {
                "text": "00:00 - Intro\n02:00 - Main Part\n04:00 - Wrap Up",
                "clusters": [
                    {"start_time": 0.0, "title": "Intro"},
                    {"start_time": 120.0, "title": "Main Part"},
                    {"start_time": 240.0, "title": "Wrap Up"},
                ],
                "raw_windows": [{"local_count": 3, "raw_output": "[1] Main Part\n[2] Wrap Up"}],
                "elapsed_sec": 1.5,
                "cancelled": False,
            }

            with patch("yt_tool.inferencer.load_inference_session", return_value=mock_session), \
                 patch("yt_tool.inferencer.infer_subtitles", return_value=fake_res), \
                 patch("yt_tool.inferencer.close_inference_session"):
                evaluate.main([
                    "eval",
                    "--test", test_file,
                    "--model", f"LoRA_v1={model_dir}",
                    "--window-size", "48",
                    "--stride", "12",
                    "--out-dir", out_dir,
                    "--lang", "en",
                ])

            eval_dir = self._find_latest_run_dir(out_dir, "eval")
            pred_path = os.path.join(eval_dir, "predictions_LoRA_v1.json")
            with open(pred_path, "r", encoding="utf-8") as f:
                pred_payload = json.load(f)
            self.assertEqual(pred_payload["metadata"]["window_size"], 48)
            self.assertEqual(pred_payload["metadata"]["training_params"]["epochs"], 3)
            self.assertEqual(pred_payload["metadata"]["adapter_config"]["r"], 16)

            evaluate.main([
                "plot",
                "--test", test_file,
                "--pred", f"LoRA_v1={pred_path}",
                "--out-dir", out_dir,
                "--lang", "en",
            ])
            plot_dir = self._find_latest_run_dir(out_dir, "plot")
            with open(os.path.join(plot_dir, "run_params.json"), "r", encoding="utf-8") as f:
                plot_params = json.load(f)
            prov = plot_params["models_provenance"]["LoRA_v1"]
            self.assertEqual(prov["base_target"], "meta-llama/Llama-3.2-3B-Instruct")
            self.assertEqual(prov["training_params"]["dataset_summary"]["train_chunks"], 120)
            self.assertIn("LoRA_v1", plot_params["summary_metrics"])

    def test_prune_old_runs_keeps_latest_ten_and_preserves_custom_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_dir = os.path.join(tmp, "custom_notes")
            os.makedirs(custom_dir)
            created_ids = []
            for dummy_idx in range(12):
                run_id, dummy_dir = runner.prepare_run_directory(tmp, "eval", label="demo")
                created_ids.append(run_id)

            runner.prune_old_runs(tmp, keep_latest=10)
            remaining = sorted(os.listdir(tmp))
            self.assertTrue(os.path.isdir(custom_dir))
            self.assertEqual(len([d for d in remaining if d != "custom_notes"]), 10)
            for old_id in created_ids[:2]:
                self.assertNotIn(old_id, remaining)
            for new_id in created_ids[2:]:
                self.assertIn(new_id, remaining)

    def test_stats_saves_run_params_and_training_logs_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "reports")
            trainer_state = os.path.join(tmp, "trainer_state.json")
            with open(trainer_state, "w", encoding="utf-8") as f:
                json.dump({"log_history": [{"step": 1, "epoch": 1.0, "loss": 1.45, "learning_rate": 1e-4}]}, f)

            evaluate.main([
                "stats",
                "--train-log", trainer_state,
                "--out-dir", out_dir,
                "--lang", "en",
            ])
            stats_dir = self._find_latest_run_dir(out_dir, "stats")
            self.assertTrue(os.path.isfile(os.path.join(stats_dir, "run_params.json")))
            self.assertTrue(os.path.isfile(os.path.join(stats_dir, "training_logs.json")))
            self.assertTrue(os.path.isfile(os.path.join(stats_dir, "03_training_curves.png")))
            with open(os.path.join(stats_dir, "training_logs.json"), "r", encoding="utf-8") as f:
                tlogs = json.load(f)
            self.assertEqual(tlogs["primary_run"], "trainer_state")
            with open(os.path.join(stats_dir, "run_params.json"), "r", encoding="utf-8") as f:
                rp = json.load(f)
            self.assertEqual(rp["training_stats"]["primary_run"], "trainer_state")

    def test_cli_stats_deduplicates_train_logs_and_skips_cv_chart_for_single_valid_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "reports")
            run1_dir = os.path.join(tmp, "exp1", "final_model")
            run2_dir = os.path.join(tmp, "exp2", "final_model")
            os.makedirs(run1_dir)
            os.makedirs(run2_dir)

            valid_state = os.path.join(run1_dir, "trainer_state.json")
            empty_state = os.path.join(run2_dir, "trainer_state.json")
            with open(valid_state, "w", encoding="utf-8") as f:
                json.dump({"log_history": [{"step": 1, "epoch": 1.0, "loss": 1.5, "eval_loss": 1.4}]}, f)
            with open(empty_state, "w", encoding="utf-8") as f:
                json.dump({"log_history": []}, f)

            evaluate.main([
                "stats",
                "--train-log", run1_dir,
                "--train-log", run2_dir,
                "--out-dir", out_dir,
                "--lang", "en",
            ])
            stats_dir = self._find_latest_run_dir(out_dir, "stats")
            self.assertIn("final_model_vs_final_model_2", os.path.basename(stats_dir))
            self.assertTrue(os.path.isfile(os.path.join(stats_dir, "03_training_curves.png")))
            self.assertFalse(os.path.isfile(os.path.join(stats_dir, "03b_cv_comparison.png")))
            with open(os.path.join(stats_dir, "run_params.json"), "r", encoding="utf-8") as f:
                rp = json.load(f)
            self.assertEqual(rp["training_stats"]["mode"], "single")

    def test_eval_handles_case_colliding_names_and_marks_primary_train_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_file = os.path.join(tmp, "sample.json")
            out_dir = os.path.join(tmp, "reports")
            model_a = os.path.join(tmp, "run_a", "final_model")
            model_b = os.path.join(tmp, "run_b", "final_model")
            os.makedirs(model_a)
            os.makedirs(model_b)
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_case_1"), f)

            for m_dir, loss_val in ((model_a, 1.8), (model_b, 1.4)):
                with open(os.path.join(m_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
                    json.dump({
                        "log_history": [
                            {"step": 1, "epoch": 1.0, "loss": loss_val, "learning_rate": 2e-4},
                            {"step": 1, "epoch": 1.0, "eval_loss": loss_val + 0.1},
                        ]
                    }, f)

            fake_res = {
                "text": "00:00 - Intro",
                "clusters": [{"start_time": 0.0, "title": "Intro"}],
                "raw_windows": [{"local_count": 3, "raw_output": "None"}],
                "elapsed_sec": 0.5,
                "cancelled": False,
            }

            def fake_load_session(model_path, **dummy_kwargs):
                return {"resolved_dir": model_path, "base_target": model_path, "is_adapter": True}

            with patch("yt_tool.inferencer.load_inference_session", side_effect=fake_load_session), \
                 patch("yt_tool.inferencer.infer_subtitles", return_value=fake_res), \
                 patch("yt_tool.inferencer.close_inference_session"):
                evaluate.main([
                    "eval",
                    "--test", test_file,
                    "--model", f"LoRA={model_a}",
                    "--model", f"lora={model_b}",
                    "--out-dir", out_dir,
                    "--lang", "en",
                ])

            eval_dir = self._find_latest_run_dir(out_dir, "eval")
            pred_files = [fn for fn in os.listdir(eval_dir) if fn.startswith("predictions_")]
            self.assertEqual(len(pred_files), 2)
            self.assertIn("predictions_LoRA.json", pred_files)
            self.assertIn("predictions_lora_2.json", pred_files)
            self.assertTrue(os.path.isfile(os.path.join(eval_dir, "03b_cv_comparison.png")))
            with open(os.path.join(eval_dir, "training_logs.json"), "r", encoding="utf-8") as f:
                tlogs = json.load(f)
            self.assertEqual(tlogs["primary_run"], "lora")

    def test_cli_rejects_missing_optional_context_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "reports")
            test_file = os.path.join(tmp, "sample.json")
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_001"), f)

            missing_raw = os.path.join(tmp, "missing_raw_dir")
            with self.assertRaises(SystemExit) as ctx_stats:
                evaluate.main(["stats", "--raw-dir", missing_raw, "--out-dir", out_dir, "--lang", "en"])
            self.assertEqual(ctx_stats.exception.code, 1)
            self.assertFalse(os.path.exists(out_dir))

            missing_hist = os.path.join(tmp, "missing_history.json")
            with self.assertRaises(SystemExit) as ctx_eval:
                evaluate.main([
                    "eval", "--test", test_file, "--model", "Base=unused",
                    "--history-file", missing_hist, "--out-dir", out_dir, "--lang", "en",
                ])
            self.assertEqual(ctx_eval.exception.code, 1)
            self.assertFalse(os.path.exists(out_dir))

    def test_eval_include_dataset_stats_works_without_config_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_file = os.path.join(tmp, "sample.json")
            out_dir = os.path.join(tmp, "reports")
            cfg_file = os.path.join(tmp, "empty_config.json")
            hist_file = os.path.join(tmp, "crawl_history.json")
            queue_file = os.path.join(tmp, "current_queue.json")
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_inc_1"), f)
            with open(cfg_file, "w", encoding="utf-8") as f:
                json.dump({"crawler_output_dir": "", "dataset_output_dir": ""}, f)
            with open(hist_file, "w", encoding="utf-8") as f:
                json.dump({"vid_inc_1": {"status": "SUCCESS"}, "vid_skip_1": {"status": "SKIPPED_NO_CHAPTERS"}}, f)
            with open(queue_file, "w", encoding="utf-8") as f:
                json.dump([], f)

            fake_res = {
                "text": "00:00 - Intro",
                "clusters": [{"start_time": 0.0, "title": "Intro"}],
                "raw_windows": [{"local_count": 3, "raw_output": "None"}],
                "elapsed_sec": 0.5,
                "cancelled": False,
            }
            with patch.object(evaluate, "CONFIG_FILE", cfg_file), \
                 patch.object(HistoryManager, "HISTORY_FILE", hist_file), \
                 patch.object(QueueStateManager, "QUEUE_FILE", queue_file), \
                 patch("yt_tool.inferencer.load_inference_session", return_value={"mock": True}), \
                 patch("yt_tool.inferencer.infer_subtitles", return_value=fake_res), \
                 patch("yt_tool.inferencer.close_inference_session"):
                evaluate.main([
                    "eval",
                    "--test", test_file,
                    "--model", "Base=meta-llama/Llama-3.2-3B-Instruct",
                    "--include-dataset-stats",
                    "--out-dir", out_dir,
                    "--lang", "en",
                ])

            eval_dir = self._find_latest_run_dir(out_dir, "eval")
            self.assertTrue(os.path.isfile(os.path.join(eval_dir, "stats_summary.json")))
            self.assertTrue(os.path.isfile(os.path.join(eval_dir, "01_crawler_funnel.png")))
            self.assertTrue(os.path.isfile(os.path.join(eval_dir, "02_dataset_distributions.png")))

    def test_cli_stats_raw_dir_isolates_from_global_storage_and_train_log_skips_empty_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = os.path.join(tmp, "Datasets_Test_Raw")
            proc_dir = os.path.join(tmp, "Datasets_Processed")
            out_dir_raw = os.path.join(tmp, "reports_raw")
            out_dir_log = os.path.join(tmp, "reports_log")
            cfg_file = os.path.join(tmp, "yt_tool_config.json")
            hist_file = os.path.join(tmp, "crawl_history.json")
            queue_file = os.path.join(tmp, "current_queue.json")
            trainer_state = os.path.join(tmp, "trainer_state.json")
            os.makedirs(raw_dir)
            os.makedirs(proc_dir)

            with open(os.path.join(raw_dir, "test_v1.json"), "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_isolated_1"), f)
            with open(os.path.join(proc_dir, "dataset_state.json"), "w", encoding="utf-8") as f:
                json.dump({"vid_train_only": {"status": "TRAINED", "chunks_count": 5}}, f)
            with open(cfg_file, "w", encoding="utf-8") as f:
                json.dump({"crawler_output_dir": raw_dir, "dataset_output_dir": proc_dir}, f)
            with open(hist_file, "w", encoding="utf-8") as f:
                json.dump({"vid_train_only": {"status": "SUCCESS"}}, f)
            with open(queue_file, "w", encoding="utf-8") as f:
                json.dump([{"id": "vid_train_only", "status": "PENDING"}], f)
            with open(trainer_state, "w", encoding="utf-8") as f:
                json.dump({"log_history": [{"step": 1, "epoch": 1.0, "loss": 1.5}]}, f)

            with patch.object(evaluate, "CONFIG_FILE", cfg_file), \
                 patch.object(HistoryManager, "HISTORY_FILE", hist_file), \
                 patch.object(QueueStateManager, "QUEUE_FILE", queue_file):
                evaluate.main(["stats", "--raw-dir", raw_dir, "--out-dir", out_dir_raw, "--lang", "en"])
                evaluate.main(["stats", "--train-log", trainer_state, "--out-dir", out_dir_log, "--lang", "en"])

            raw_run_dir = self._find_latest_run_dir(out_dir_raw, "stats")
            with open(os.path.join(raw_run_dir, "stats_summary.json"), "r", encoding="utf-8") as f:
                summary = json.load(f)
            self.assertEqual(summary["raw_video_count"], 1)
            self.assertEqual(summary["funnel"]["history_total"], 0)
            self.assertEqual(summary["funnel"]["queue_total"], 0)
            self.assertEqual(summary["chunks_per_video"], [])

            log_run_dir = self._find_latest_run_dir(out_dir_log, "stats")
            self.assertTrue(os.path.isfile(os.path.join(log_run_dir, "03_training_curves.png")))
            self.assertTrue(os.path.isfile(os.path.join(log_run_dir, "training_logs.json")))
            self.assertFalse(os.path.exists(os.path.join(log_run_dir, "stats_summary.json")))
            self.assertFalse(os.path.exists(os.path.join(log_run_dir, "01_crawler_funnel.png")))
            self.assertFalse(os.path.exists(os.path.join(log_run_dir, "02_dataset_distributions.png")))

    def test_cli_rejects_empty_train_log_dir_and_discovers_checkpoint_subdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = os.path.join(tmp, "empty_logs")
            out_dir = os.path.join(tmp, "reports")
            ckpt_root = os.path.join(tmp, "Checkpoints")
            ckpt_sub = os.path.join(ckpt_root, "checkpoint-50")
            os.makedirs(empty_dir)
            os.makedirs(ckpt_sub)
            expected_state = os.path.join(ckpt_sub, "trainer_state.json")
            with open(expected_state, "w", encoding="utf-8") as f:
                json.dump({"log_history": [{"step": 50, "epoch": 1.0, "loss": 1.2}]}, f)

            with self.assertRaises(SystemExit) as ctx:
                evaluate.main(["stats", "--train-log", empty_dir, "--out-dir", out_dir, "--lang", "en"])
            self.assertEqual(ctx.exception.code, 1)
            self.assertFalse(os.path.exists(out_dir))

            discovered = runner.discover_training_log_specs({"RunA": {"resolved_dir": ckpt_root}})
            self.assertEqual(discovered, [("RunA", expected_state)])

    def test_archive_training_cycle_keeps_latest_ten_and_preserves_params(self):
        with tempfile.TemporaryDirectory() as tmp:
            final_dir = os.path.join(tmp, "final_model")
            os.makedirs(final_dir)
            archived_dirs = []
            for cycle_idx in range(1, 13):
                with open(os.path.join(final_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
                    json.dump({
                        "log_history": [
                            {"step": cycle_idx, "epoch": 1.0, "loss": round(2.0 - cycle_idx * 0.05, 4)},
                            {"step": cycle_idx, "epoch": 1.0, "eval_loss": round(2.1 - cycle_idx * 0.05, 4)},
                        ]
                    }, f)
                with open(os.path.join(final_dir, "training_params.json"), "w", encoding="utf-8") as f:
                    json.dump({"cycle": cycle_idx, "epochs": 3, "lora_r": 16}, f)
                with open(os.path.join(final_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
                    json.dump({"r": 16}, f)
                cycle_dir = trainer.archive_training_cycle(tmp, final_dir, checkpoint_type="final_model", keep_latest=10)
                archived_dirs.append(os.path.basename(cycle_dir))

            history_root = os.path.join(tmp, "training_history")
            remaining = sorted(os.listdir(history_root))
            self.assertEqual(len(remaining), 10)
            for old_name in archived_dirs[:2]:
                self.assertNotIn(old_name, remaining)
            for new_name in archived_dirs[2:]:
                self.assertIn(new_name, remaining)

            latest_parsed = dataset_stats.parse_training_logs(os.path.join(history_root, archived_dirs[-1]))
            self.assertEqual(latest_parsed["training_params"]["cycle"], 12)
            self.assertEqual(latest_parsed["train_steps"][0]["step"], 12)

    def test_archive_training_cycle_reuses_single_dir_for_staged_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt1 = os.path.join(tmp, "checkpoint-10")
            ckpt2 = os.path.join(tmp, "checkpoint-20")
            final_dir = os.path.join(tmp, "final_model")
            for d, step, loss in ((ckpt1, 10, 1.8), (ckpt2, 20, 1.4), (final_dir, 30, 1.1)):
                os.makedirs(d)
                with open(os.path.join(d, "trainer_state.json"), "w", encoding="utf-8") as f:
                    json.dump({"log_history": [{"step": step, "epoch": 1.0, "loss": loss}]}, f)
                with open(os.path.join(d, "training_params.json"), "w", encoding="utf-8") as f:
                    json.dump({"step": step, "epochs": 3}, f)

            cycle_dir = trainer.archive_training_cycle(tmp, ckpt1, checkpoint_type="epoch_checkpoint", keep_latest=10)
            same_dir = trainer.archive_training_cycle(tmp, ckpt2, checkpoint_type="epoch_checkpoint", keep_latest=10, cycle_dir=cycle_dir)
            end_dir = trainer.archive_training_cycle(tmp, final_dir, checkpoint_type="final_model", keep_latest=10, cycle_dir=same_dir)

            self.assertEqual(cycle_dir, end_dir)
            self.assertEqual(len(os.listdir(os.path.join(tmp, "training_history"))), 1)
            parsed = dataset_stats.parse_training_logs(end_dir)
            self.assertEqual(parsed["train_steps"][0]["step"], 30)

    def test_offline_plot_uses_archived_training_logs_and_summarize_exports_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_file = os.path.join(tmp, "sample.json")
            out_dir = os.path.join(tmp, "reports")
            model_dir = os.path.join(tmp, "Checkpoints", "final_model")
            os.makedirs(model_dir)
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_sum_1"), f)
            with open(os.path.join(model_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
                json.dump({"log_history": [{"step": 1, "epoch": 1.0, "loss": 1.8, "eval_loss": 1.6}]}, f)
            with open(os.path.join(model_dir, "training_params.json"), "w", encoding="utf-8") as f:
                json.dump({"model_id": "meta-llama/Llama-3.2-3B-Instruct", "epochs": 3, "lora_r": 16, "lora_alpha": 32, "learning_rate": 2e-4}, f)
            trainer.archive_training_cycle(os.path.join(tmp, "Checkpoints"), model_dir, checkpoint_type="final_model", keep_latest=10)

            fake_res = {
                "text": "00:00 - Intro\n02:00 - Main Part\n04:00 - Wrap Up",
                "clusters": [{"start_time": 0.0, "title": "Intro"}, {"start_time": 120.0, "title": "Main Part"}, {"start_time": 240.0, "title": "Wrap Up"}],
                "raw_windows": [{"local_count": 3, "raw_output": "[1] Main Part\n[2] Wrap Up"}],
                "elapsed_sec": 1.0,
                "cancelled": False,
            }
            with patch("yt_tool.inferencer.load_inference_session", return_value={"resolved_dir": model_dir, "base_target": "meta-llama/Llama-3.2-3B-Instruct", "is_adapter": True, "adapter_config": {"r": 16, "lora_alpha": 32}, "training_params": {"epochs": 3, "learning_rate": 2e-4}}), \
                 patch("yt_tool.inferencer.infer_subtitles", return_value=fake_res), \
                 patch("yt_tool.inferencer.close_inference_session"):
                evaluate.main(["eval", "--test", test_file, "--model", f"LoRA_old={model_dir}", "--out-dir", out_dir, "--lang", "en"])

            eval_dir = self._find_latest_run_dir(out_dir, "eval")
            with open(os.path.join(model_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
                json.dump({"log_history": [{"step": 99, "epoch": 1.0, "loss": 9.9, "eval_loss": 9.9}]}, f)

            evaluate.main(["plot", "--test", test_file, "--pred", f"LoRA_old={os.path.join(eval_dir, 'predictions_LoRA_old.json')}", "--out-dir", out_dir, "--lang", "en"])
            plot_dir = self._find_latest_run_dir(out_dir, "plot")
            with open(os.path.join(plot_dir, "training_logs.json"), "r", encoding="utf-8") as f:
                re_logs = json.load(f)
            self.assertEqual(re_logs["eval_steps"][0]["eval_loss"], 1.6)

            evaluate.main(["summarize", "--eval-dir", out_dir])
            with open(os.path.join(out_dir, "consolidated_eval_table.csv"), "r", encoding="utf-8-sig") as f:
                eval_rows = list(csv.DictReader(f))
            self.assertEqual(len(eval_rows), 2)
            self.assertEqual(eval_rows[0]["Best_Eval_Loss"], "1.6")
            with open(os.path.join(out_dir, "consolidated_training_table.csv"), "r", encoding="utf-8-sig") as f:
                train_rows = list(csv.DictReader(f))
            self.assertEqual(len(train_rows), 1)
            self.assertEqual(train_rows[0]["Best_Eval_Loss"], "1.6")

    def test_cli_stats_empty_inputs_exits_and_removes_empty_run_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "reports")
            cfg_file = os.path.join(tmp, "empty_cfg.json")
            hist_file = os.path.join(tmp, "empty_hist.json")
            queue_file = os.path.join(tmp, "empty_queue.json")
            with open(cfg_file, "w", encoding="utf-8") as f:
                json.dump({}, f)
            with open(hist_file, "w", encoding="utf-8") as f:
                json.dump({}, f)
            with open(queue_file, "w", encoding="utf-8") as f:
                json.dump([], f)

            with patch.object(evaluate, "CONFIG_FILE", cfg_file), \
                 patch.object(HistoryManager, "HISTORY_FILE", hist_file), \
                 patch.object(QueueStateManager, "QUEUE_FILE", queue_file):
                with self.assertRaises(SystemExit) as ctx:
                    evaluate.main(["stats", "--out-dir", out_dir, "--lang", "en"])
            self.assertEqual(ctx.exception.code, 1)
            self.assertEqual(os.listdir(out_dir), [])


    def test_prune_old_runs_keeps_ten_per_kind_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_ids = [runner.prepare_run_directory(tmp, "eval", label="demo")[0] for dummy_idx in range(12)]
            plot_ids = [runner.prepare_run_directory(tmp, "plot", label="cmp")[0] for dummy_idx in range(3)]
            runner.prune_old_runs(tmp, keep_latest=10)
            remaining = set(os.listdir(tmp))
            self.assertEqual(len([d for d in remaining if "_eval_" in d]), 10)
            self.assertEqual(len([d for d in remaining if "_plot_" in d]), 3)
            for pid in plot_ids:
                self.assertIn(pid, remaining)
            for eid in eval_ids[2:]:
                self.assertIn(eid, remaining)

    def test_multi_model_eval_saves_runs_data_and_plot_preserves_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_file = os.path.join(tmp, "sample.json")
            out_dir = os.path.join(tmp, "reports")
            model_a = os.path.join(tmp, "run_a", "final_model")
            model_b = os.path.join(tmp, "run_b", "final_model")
            os.makedirs(model_a)
            os.makedirs(model_b)
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_multi_1"), f)

            for m_dir, loss_val, ev_val in ((model_a, 1.8, 1.9), (model_b, 1.2, 1.35)):
                with open(os.path.join(m_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
                    json.dump({
                        "log_history": [
                            {"step": 1, "epoch": 1.0, "loss": loss_val, "learning_rate": 2e-4},
                            {"step": 1, "epoch": 1.0, "eval_loss": ev_val},
                        ]
                    }, f)

            fake_res = {
                "text": "00:00 - Intro",
                "clusters": [{"start_time": 0.0, "title": "Intro"}],
                "raw_windows": [{"local_count": 3, "raw_output": "None"}],
                "elapsed_sec": 0.5,
                "cancelled": False,
            }
            with patch("yt_tool.inferencer.load_inference_session", side_effect=lambda model_path, **dummy_kw: {"resolved_dir": model_path, "base_target": model_path, "is_adapter": True}), \
                 patch("yt_tool.inferencer.infer_subtitles", return_value=fake_res), \
                 patch("yt_tool.inferencer.close_inference_session"):
                evaluate.main([
                    "eval", "--test", test_file,
                    "--model", f"LoRA_A={model_a}",
                    "--model", f"LoRA_B={model_b}",
                    "--out-dir", out_dir, "--lang", "en",
                ])

            eval_dir = self._find_latest_run_dir(out_dir, "eval")
            with open(os.path.join(eval_dir, "training_logs.json"), "r", encoding="utf-8") as f:
                saved_logs = json.load(f)
            self.assertIn("LoRA_A", saved_logs["runs_data"])
            self.assertIn("LoRA_B", saved_logs["runs_data"])

            for m_dir in (model_a, model_b):
                with open(os.path.join(m_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
                    json.dump({"log_history": [{"step": 99, "epoch": 1.0, "loss": 9.9, "eval_loss": 9.9}]}, f)

            evaluate.main([
                "plot", "--test", test_file,
                "--pred", f"AliasA={os.path.join(eval_dir, 'predictions_LoRA_A.json')}",
                "--pred", f"AliasB={os.path.join(eval_dir, 'predictions_LoRA_B.json')}",
                "--out-dir", out_dir, "--lang", "en",
            ])
            plot_dir = self._find_latest_run_dir(out_dir, "plot")
            with open(os.path.join(plot_dir, "eval_summary.csv"), "r", encoding="utf-8-sig") as f:
                rows = {row["Model"]: row for row in csv.DictReader(f)}
            self.assertEqual(rows["AliasA"]["Best_Eval_Loss"], "1.9")
            self.assertEqual(rows["AliasB"]["Best_Eval_Loss"], "1.35")

    def test_summarize_falls_back_to_config_training_history_when_no_eval_runs_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "reports")
            ckpt_root = os.path.join(tmp, "Checkpoints")
            final_dir = os.path.join(ckpt_root, "final_model")
            cfg_file = os.path.join(tmp, "yt_tool_config.json")
            os.makedirs(out_dir)
            os.makedirs(final_dir)
            with open(os.path.join(final_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
                json.dump({"log_history": [{"step": 1, "epoch": 1.0, "loss": 1.4, "eval_loss": 1.5}]}, f)
            with open(os.path.join(final_dir, "training_params.json"), "w", encoding="utf-8") as f:
                json.dump({"model_id": "meta-llama/Llama-3.2-3B-Instruct", "epochs": 3}, f)
            trainer.archive_training_cycle(ckpt_root, final_dir, checkpoint_type="final_model", keep_latest=10)
            with open(cfg_file, "w", encoding="utf-8") as f:
                json.dump({"t4_output_dir": ckpt_root}, f)

            with patch.object(evaluate, "CONFIG_FILE", cfg_file):
                evaluate.main(["summarize", "--eval-dir", out_dir])

            with open(os.path.join(out_dir, "consolidated_training_table.csv"), "r", encoding="utf-8-sig") as f:
                train_rows = list(csv.DictReader(f))
            self.assertEqual(len(train_rows), 1)
            self.assertEqual(train_rows[0]["Best_Eval_Loss"], "1.5")


    def test_eval_aligns_unnamed_train_log_to_single_adapter_and_plot_preserves_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_file = os.path.join(tmp, "sample.json")
            out_dir = os.path.join(tmp, "reports")
            base_dir = os.path.join(tmp, "base_model")
            lora_dir = os.path.join(tmp, "lora_only")
            external_state = os.path.join(tmp, "trainer_state.json")
            os.makedirs(base_dir)
            os.makedirs(lora_dir)
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_align_1"), f)
            with open(external_state, "w", encoding="utf-8") as f:
                json.dump({
                    "log_history": [
                        {"step": 1, "epoch": 1.0, "loss": 1.25, "learning_rate": 2e-4},
                        {"step": 1, "epoch": 1.0, "eval_loss": 1.42},
                    ]
                }, f)

            fake_res = {
                "text": "00:00 - Intro",
                "clusters": [{"start_time": 0.0, "title": "Intro"}],
                "raw_windows": [{"local_count": 3, "raw_output": "None"}],
                "elapsed_sec": 0.5,
                "cancelled": False,
            }

            def fake_load_session(model_path, **dummy_kw):
                return {
                    "resolved_dir": model_path,
                    "base_target": "meta-llama/Llama-3.2-3B-Instruct",
                    "is_adapter": (model_path == lora_dir),
                }

            with patch("yt_tool.inferencer.load_inference_session", side_effect=fake_load_session), \
                 patch("yt_tool.inferencer.infer_subtitles", return_value=fake_res), \
                 patch("yt_tool.inferencer.close_inference_session"):
                evaluate.main([
                    "eval", "--test", test_file,
                    "--model", f"Base={base_dir}",
                    "--model", f"LoRA={lora_dir}",
                    "--train-log", external_state,
                    "--out-dir", out_dir, "--lang", "en",
                ])

            eval_dir = self._find_latest_run_dir(out_dir, "eval")
            with open(os.path.join(eval_dir, "eval_summary.csv"), "r", encoding="utf-8-sig") as f:
                eval_rows = {row["Model"]: row for row in csv.DictReader(f)}
            self.assertEqual(eval_rows["Base"]["Best_Eval_Loss"], "")
            self.assertEqual(eval_rows["LoRA"]["Best_Eval_Loss"], "1.42")
            self.assertEqual(eval_rows["LoRA"]["Final_Train_Loss"], "1.25")

            evaluate.main([
                "plot", "--test", test_file,
                "--pred", f"LoRA_re={os.path.join(eval_dir, 'predictions_LoRA.json')}",
                "--out-dir", out_dir, "--lang", "en",
            ])
            plot_dir = self._find_latest_run_dir(out_dir, "plot")
            with open(os.path.join(plot_dir, "eval_summary.csv"), "r", encoding="utf-8-sig") as f:
                plot_rows = {row["Model"]: row for row in csv.DictReader(f)}
            self.assertEqual(plot_rows["LoRA_re"]["Best_Eval_Loss"], "1.42")

    def test_summarize_falls_back_to_eval_training_logs_when_no_training_history_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_file = os.path.join(tmp, "sample.json")
            out_dir = os.path.join(tmp, "reports")
            model_dir = os.path.join(tmp, "teammate_final_model")
            cfg_file = os.path.join(tmp, "empty_cfg.json")
            os.makedirs(model_dir)
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_fb_1"), f)
            with open(cfg_file, "w", encoding="utf-8") as f:
                json.dump({}, f)
            with open(os.path.join(model_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "log_history": [
                        {"step": 1, "epoch": 1.0, "loss": 1.35, "learning_rate": 2e-4},
                        {"step": 1, "epoch": 1.0, "eval_loss": 1.48},
                    ]
                }, f)
            with open(os.path.join(model_dir, "training_params.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "saved_at": "2026-12-11 22:00:00",
                    "model_id": "meta-llama/Llama-3.2-3B-Instruct",
                    "epochs": 3,
                    "lora_r": 16,
                }, f)

            fake_res = {
                "text": "00:00 - Intro",
                "clusters": [{"start_time": 0.0, "title": "Intro"}],
                "raw_windows": [{"local_count": 3, "raw_output": "None"}],
                "elapsed_sec": 0.5,
                "cancelled": False,
            }
            with patch("yt_tool.inferencer.load_inference_session", return_value={"resolved_dir": model_dir, "base_target": "meta-llama/Llama-3.2-3B-Instruct", "is_adapter": True}), \
                 patch("yt_tool.inferencer.infer_subtitles", return_value=fake_res), \
                 patch("yt_tool.inferencer.close_inference_session"):
                evaluate.main(["eval", "--test", test_file, "--model", f"LoRA={model_dir}", "--out-dir", out_dir, "--lang", "en"])

            eval_dir = self._find_latest_run_dir(out_dir, "eval")
            evaluate.main(["plot", "--test", test_file, "--pred", f"LoRA_alias={os.path.join(eval_dir, 'predictions_LoRA.json')}", "--out-dir", out_dir, "--lang", "en"])

            with patch.object(evaluate, "CONFIG_FILE", cfg_file):
                evaluate.main(["summarize", "--eval-dir", out_dir])

            with open(os.path.join(out_dir, "consolidated_training_table.csv"), "r", encoding="utf-8-sig") as f:
                train_rows = list(csv.DictReader(f))
            self.assertEqual(len(train_rows), 1)
            self.assertEqual(train_rows[0]["Best_Eval_Loss"], "1.48")
            self.assertEqual(train_rows[0]["Final_Train_Loss"], "1.35")
            self.assertEqual(train_rows[0]["LoRA_r"], "16")


    def test_eval_cancellation_cleans_up_partial_run_dir_and_emits_stopped(self):
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            test_file = os.path.join(tmp, "sample.json")
            out_dir = os.path.join(tmp, "reports")
            model_dir = os.path.join(tmp, "final_model")
            os.makedirs(model_dir)
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_cancel_1"), f)

            cancel_event = threading.Event()
            cancel_event.set()
            emitted = []

            def emit_cb(event_name, data):
                emitted.append((event_name, data))

            evaluate.run_worker_task(
                {
                    "action": "eval",
                    "test_dir": test_file,
                    "model_path": model_dir,
                    "out_dir": out_dir,
                    "include_dataset_stats": False,
                    "lang": "en",
                },
                emit_cb,
                cancel_event,
            )

            self.assertEqual([event_name for event_name, _ in emitted], ["STOPPED"])
            self.assertTrue(os.path.isdir(out_dir))
            self.assertEqual(os.listdir(out_dir), [])

    def test_run_worker_task_supports_eval_stats_and_summarize(self):
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            test_file = os.path.join(tmp, "sample.json")
            out_dir = os.path.join(tmp, "reports")
            model_dir = os.path.join(tmp, "final_model")
            os.makedirs(model_dir)
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(self._sample_video_json("vid_worker_1"), f)
            with open(os.path.join(model_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
                json.dump({"log_history": [{"step": 1, "epoch": 1.0, "loss": 1.4, "eval_loss": 1.5}]}, f)

            fake_result = {
                "text": "00:00 - Intro\n02:00 - Main Part\n04:00 - Wrap Up",
                "clusters": [
                    {"start_time": 0.0, "title": "Intro"},
                    {"start_time": 120.0, "title": "Main Part"},
                    {"start_time": 240.0, "title": "Wrap Up"},
                ],
                "raw_windows": [{"local_count": 3, "raw_output": "[1] Main Part\n[2] Wrap Up"}],
                "elapsed_sec": 0.8,
                "cancelled": False,
            }

            cancel_event = threading.Event()
            eval_events = []
            with patch("yt_tool.inferencer.load_inference_session", return_value={"resolved_dir": model_dir, "base_target": model_dir, "is_adapter": True}), \
                 patch("yt_tool.inferencer.infer_subtitles", return_value=fake_result), \
                 patch("yt_tool.inferencer.close_inference_session"):
                evaluate.run_worker_task(
                    {
                        "action": "eval",
                        "test_dir": test_file,
                        "model_path": model_dir,
                        "out_dir": out_dir,
                        "include_dataset_stats": False,
                        "lang": "en",
                    },
                    lambda event_name, data: eval_events.append((event_name, data)),
                    cancel_event,
                )

            self.assertIn("EVAL_RESULT", [event_name for event_name, _ in eval_events])
            self.assertIn("DONE", [event_name for event_name, _ in eval_events])
            eval_dir = self._find_latest_run_dir(out_dir, "eval")
            self.assertTrue(os.path.isfile(os.path.join(eval_dir, "03_training_curves.png")))
            self.assertTrue(os.path.isfile(os.path.join(eval_dir, "04_eval_metrics_comparison.png")))

            stats_events = []
            evaluate.run_worker_task(
                {"action": "stats", "model_path": model_dir, "out_dir": out_dir, "lang": "en"},
                lambda event_name, data: stats_events.append((event_name, data)),
                cancel_event,
            )
            self.assertIn("DONE", [event_name for event_name, _ in stats_events])

            summary_events = []
            evaluate.run_worker_task(
                {"action": "summarize", "out_dir": out_dir},
                lambda event_name, data: summary_events.append((event_name, data)),
                cancel_event,
            )
            self.assertIn("DONE", [event_name for event_name, _ in summary_events])
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "consolidated_eval_table.csv")))


if __name__ == "__main__":
    unittest.main()
