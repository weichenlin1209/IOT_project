import json
import os
import tempfile
import unittest
from unittest.mock import patch

from yt_tool.eval import dataset_stats
from yt_tool.storage import HistoryManager, QueueStateManager


class EvalStatsTests(unittest.TestCase):
    def test_collect_stats_and_parse_training_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = os.path.join(tmp, "Datasets_Raw")
            proc_dir = os.path.join(tmp, "Datasets_Processed")
            sess_dir = os.path.join(proc_dir, "active_session")
            os.makedirs(raw_dir)
            os.makedirs(sess_dir)

            with open(os.path.join(raw_dir, "v1.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "video_id": "v1",
                    "duration": 600,
                    "chapters": [{"start_time": 0, "title": "Intro"}, {"start_time": 300, "title": "Body"}],
                    "subtitles": [{"start": 0, "text": "hi"}, {"start": 300, "text": "body"}],
                }, f)

            queue_file = os.path.join(tmp, "queue.json")
            with open(queue_file, "w", encoding="utf-8") as f:
                json.dump([{"id": "v1", "status": "DONE"}, {"id": "v2", "status": "SKIPPED"}], f)

            hist_file = os.path.join(tmp, "history.json")
            with open(hist_file, "w", encoding="utf-8") as f:
                json.dump({
                    "v1": {"status": "SUCCESS"},
                    "v2": {"status": "SKIPPED_NO_CHAPTERS"},
                }, f)

            with open(os.path.join(proc_dir, "dataset_state.json"), "w", encoding="utf-8") as f:
                json.dump({"v1": {"status": "TRAINED", "chunks_count": 2}}, f)

            with open(os.path.join(sess_dir, "train.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"messages": [{"role": "assistant", "content": "[0] Intro"}]}) + "\n")
                f.write(json.dumps({"messages": [{"role": "assistant", "content": "None"}]}) + "\n")

            stats = dataset_stats.collect_crawler_and_dataset_stats(
                raw_dir=raw_dir, processed_dir=proc_dir, queue_file=queue_file, history_file=hist_file
            )
            self.assertEqual(stats["funnel"]["success"], 1)
            self.assertEqual(stats["funnel"]["skipped_no_chapters"], 1)
            self.assertEqual(stats["pos_chunks"], 1)
            self.assertEqual(stats["neg_chunks"], 1)

            trainer_state = os.path.join(tmp, "trainer_state.json")
            with open(trainer_state, "w", encoding="utf-8") as f:
                json.dump({
                    "log_history": [
                        {"step": 1, "epoch": 0.5, "loss": 2.1, "learning_rate": 2e-4},
                        {"step": 2, "epoch": 1.0, "eval_loss": 1.7},
                    ]
                }, f)
            parsed_json = dataset_stats.parse_training_logs(trainer_state)
            self.assertEqual(len(parsed_json["train_steps"]), 1)
            self.assertEqual(parsed_json["eval_steps"][0]["eval_loss"], 1.7)

            txt_log = os.path.join(tmp, "train_log.txt")
            with open(txt_log, "w", encoding="utf-8") as f:
                f.write("{'loss': 1.95, 'learning_rate': 0.00015, 'epoch': 0.5, 'step': 10}\n")
                f.write("📊 驗證集評估 Loss: 1.5432\n")
            parsed_txt = dataset_stats.parse_training_logs(txt_log)
            self.assertEqual(parsed_txt["train_steps"][0]["loss"], 1.95)
            self.assertEqual(parsed_txt["eval_steps"][0]["eval_loss"], 1.5432)

            ckpt_root = os.path.join(tmp, "Checkpoints")
            final_dir = os.path.join(ckpt_root, "final_model")
            os.makedirs(final_dir)
            with open(os.path.join(final_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
                json.dump({"log_history": [{"step": 5, "epoch": 1.0, "loss": 1.1}]}, f)
            parsed_dir = dataset_stats.parse_training_logs(ckpt_root)
            self.assertEqual(parsed_dir["train_steps"][0]["step"], 5)
            self.assertEqual(parsed_dir["train_steps"][0]["loss"], 1.1)

    def test_aggregate_cv_requires_at_least_two_eval_curves_for_mean_std(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_with_eval = os.path.join(tmp, "run1_trainer_state.json")
            log_train_only = os.path.join(tmp, "run2_trainer_state.json")
            with open(log_with_eval, "w", encoding="utf-8") as f:
                json.dump({
                    "log_history": [
                        {"step": 1, "epoch": 1.0, "loss": 2.0},
                        {"step": 1, "epoch": 1.0, "eval_loss": 1.8},
                    ]
                }, f)
            with open(log_train_only, "w", encoding="utf-8") as f:
                json.dump({
                    "log_history": [
                        {"step": 1, "epoch": 1.0, "loss": 1.9},
                    ]
                }, f)

            cv_res = dataset_stats.aggregate_cv_training_logs([
                ("Run1", log_with_eval),
                ("Run2", log_train_only),
            ])
            self.assertEqual(len(cv_res["runs"]), 2)
            self.assertEqual(cv_res["mean_curve"], [])
            self.assertIsNone(cv_res["best_eval_mean"])
            self.assertIsNone(cv_res["best_eval_std"])

    def test_parse_training_logs_skips_none_and_non_finite_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_state = os.path.join(tmp, "trainer_state.json")
            with open(bad_state, "w", encoding="utf-8") as f:
                f.write(
                    '{"log_history": ['
                    '{"step": null, "epoch": null, "loss": null, "learning_rate": null},'
                    '{"step": 2, "epoch": 0.5, "loss": NaN, "learning_rate": 1e-4},'
                    '{"step": 3, "epoch": 1.0, "loss": 1.25, "learning_rate": null},'
                    '{"step": 3, "epoch": 1.0, "eval_loss": 1.35}'
                    ']}'
                )
            parsed = dataset_stats.parse_training_logs(bad_state)
            self.assertEqual(len(parsed["train_steps"]), 1)
            self.assertEqual(parsed["train_steps"][0]["step"], 3)
            self.assertEqual(parsed["train_steps"][0]["learning_rate"], 0.0)
            self.assertEqual(len(parsed["eval_steps"]), 1)
            self.assertEqual(parsed["epoch_summary"][0]["generalization_gap"], 0.1)

    def test_collect_stats_respects_use_default_storage_and_uppercase_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = os.path.join(tmp, "Datasets_Test_Raw")
            os.makedirs(raw_dir)
            with open(os.path.join(raw_dir, "v_test.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "video_id": "v_test",
                    "duration": 300,
                    "chapters": [{"start_time": 0, "title": "Intro"}],
                    "subtitles": [{"start": 0, "text": "hello"}],
                }, f)

            hist_file = os.path.join(tmp, "global_history.json")
            queue_file = os.path.join(tmp, "global_queue.json")
            with open(hist_file, "w", encoding="utf-8") as f:
                json.dump({"v_train_1": {"status": "SUCCESS"}, "v_train_2": {"status": "SKIPPED_NO_CHAPTERS"}}, f)
            with open(queue_file, "w", encoding="utf-8") as f:
                json.dump([{"id": "v_train_1", "status": "DONE"}, {"id": "v_train_3", "status": "PENDING"}], f)

            with patch.object(HistoryManager, "HISTORY_FILE", hist_file), \
                 patch.object(QueueStateManager, "QUEUE_FILE", queue_file):
                isolated = dataset_stats.collect_crawler_and_dataset_stats(
                    raw_dir=raw_dir, use_default_storage=False
                )
                with_global = dataset_stats.collect_crawler_and_dataset_stats(
                    raw_dir=raw_dir, use_default_storage=True
                )

            self.assertEqual(isolated["funnel"]["history_total"], 0)
            self.assertEqual(isolated["funnel"]["queue_total"], 0)
            self.assertEqual(isolated["funnel"]["success"], 1)
            self.assertEqual(with_global["funnel"]["history_total"], 2)
            self.assertEqual(with_global["funnel"]["queue_total"], 2)

            upper_json = os.path.join(tmp, "TRAINER_STATE.JSON")
            with open(upper_json, "w", encoding="utf-8") as f:
                json.dump({
                    "log_history": [
                        {"step": 1, "epoch": 1.0, "loss": 1.4},
                        {"step": 1, "epoch": 1.0, "eval_loss": 1.5},
                    ]
                }, f, indent=2)

            parsed = dataset_stats.parse_training_logs(upper_json)
            self.assertEqual(len(parsed["train_steps"]), 1)
            self.assertEqual(parsed["eval_steps"][0]["eval_loss"], 1.5)

    def test_parse_training_logs_reads_exported_single_and_multi_run_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            exported = os.path.join(tmp, "training_logs.json")
            with open(exported, "w", encoding="utf-8") as f:
                json.dump({
                    "primary_run": "LoRA_B",
                    "train_steps": [{"step": 1, "epoch": 1.0, "loss": 1.2, "learning_rate": 1e-4}],
                    "eval_steps": [{"step": 1, "epoch": 1.0, "eval_loss": 1.3}],
                    "runs_data": {
                        "LoRA_A": {
                            "train_steps": [{"step": 1, "epoch": 1.0, "loss": 1.6, "learning_rate": 2e-4}],
                            "eval_steps": [{"step": 1, "epoch": 1.0, "eval_loss": 1.7}],
                            "training_params": {"lora_r": 8},
                        },
                        "LoRA_B": {
                            "train_steps": [{"step": 1, "epoch": 1.0, "loss": 1.2, "learning_rate": 1e-4}],
                            "eval_steps": [{"step": 1, "epoch": 1.0, "eval_loss": 1.3}],
                            "training_params": {"lora_r": 16},
                        },
                    },
                }, f)

            parsed_a = dataset_stats.parse_training_logs(exported, run_name="LoRA_A", strict_run_name=True)
            self.assertEqual(parsed_a["train_steps"][0]["loss"], 1.6)
            self.assertEqual(parsed_a["epoch_summary"][0]["generalization_gap"], 0.1)
            self.assertEqual(parsed_a["training_params"]["lora_r"], 8)

            parsed_missing = dataset_stats.parse_training_logs(exported, run_name="Base", strict_run_name=True)
            self.assertEqual(parsed_missing["train_steps"], [])


    def test_parse_training_logs_handles_hf_trainer_state_with_int_or_null_eval_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            for idx, eval_steps_value in enumerate((500, None)):
                state_path = os.path.join(tmp, f"hf_state_{idx}.json")
                with open(state_path, "w", encoding="utf-8") as f:
                    json.dump({
                        "epoch": 2.0,
                        "eval_steps": eval_steps_value,
                        "global_step": 100,
                        "log_history": [
                            {"step": 50, "epoch": 1.0, "loss": 1.6, "learning_rate": 2e-4},
                            {"step": 50, "epoch": 1.0, "eval_loss": 1.5},
                            {"step": 100, "epoch": 2.0, "loss": 1.2, "learning_rate": 1e-4},
                            {"step": 100, "epoch": 2.0, "eval_loss": 1.3},
                        ],
                    }, f)

                parsed = dataset_stats.parse_training_logs(state_path)
                self.assertEqual(len(parsed["train_steps"]), 2)
                self.assertEqual(len(parsed["eval_steps"]), 2)
                self.assertEqual(parsed["eval_steps"][1]["eval_loss"], 1.3)


if __name__ == "__main__":
    unittest.main()
