import unittest

from yt_tool import trainer


class _FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.assertions = (tokenize, add_generation_prompt)
        text = " ".join(message.get("content", "") for message in messages)
        return list(range(len(text.split())))


class TrainingPreflightTests(unittest.TestCase):
    def test_token_length_distribution_reports_p99_and_truncation_risk(self):
        report = trainer.token_length_distribution(range(1, 101), max_seq_len=50)
        self.assertEqual(report["sample_count"], 100)
        self.assertEqual(report["p99"], 99)
        self.assertEqual(report["max"], 100)
        self.assertEqual(report["over_limit_count"], 50)
        self.assertEqual(report["over_limit_rate"], 0.5)

    def test_checkpoint_strategy_uses_matched_step_intervals_and_best_eval_loss(self):
        with_validation = trainer.checkpoint_strategy_args(True, "evaluation_strategy")
        self.assertEqual(with_validation["evaluation_strategy"], "steps")
        self.assertEqual(with_validation["eval_steps"], 250)
        self.assertEqual(with_validation["save_strategy"], "steps")
        self.assertEqual(with_validation["save_steps"], 250)
        self.assertTrue(with_validation["load_best_model_at_end"])
        self.assertEqual(with_validation["metric_for_best_model"], "eval_loss")
        self.assertFalse(with_validation["greater_is_better"])

        without_validation = trainer.checkpoint_strategy_args(False)
        self.assertEqual(without_validation["eval_strategy"], "no")
        self.assertFalse(without_validation["load_best_model_at_end"])
        self.assertNotIn("eval_steps", without_validation)

    def test_inspection_reads_both_splits_without_modifying_samples(self):
        dataset = {
            "train": [
                {"messages": [
                    {"role": "user", "content": "one two"},
                    {"role": "assistant", "content": "three"},
                ]},
            ],
            "val": [
                {"messages": [
                    {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "two three four"},
                ]},
            ],
        }
        original = repr(dataset)
        report = trainer.inspect_dataset_token_lengths(dataset, _FakeTokenizer(), max_seq_len=3)
        self.assertEqual(report["train"]["max"], 3)
        self.assertEqual(report["train"]["over_limit_count"], 0)
        self.assertEqual(report["val"]["max"], 4)
        self.assertEqual(report["val"]["over_limit_count"], 1)
        self.assertEqual(repr(dataset), original)


if __name__ == "__main__":
    unittest.main()
