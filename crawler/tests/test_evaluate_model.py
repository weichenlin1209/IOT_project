import json
import tempfile
import unittest
from pathlib import Path

from yt_tool import evaluate_model, evaluation_metrics


class EvaluateModelTests(unittest.TestCase):
    def test_parse_completion_accepts_none_and_chapter_lines(self):
        none_result = evaluate_model.parse_completion("None", local_count=3)
        self.assertTrue(none_result["valid"])
        self.assertTrue(none_result["no_chapter"])
        self.assertEqual(none_result["chapters"], [])

        result = evaluate_model.parse_completion(
            "[0] Introduction\n[2] Main Experiment", local_count=3
        )
        self.assertTrue(result["valid"])
        self.assertEqual(
            result["chapters"],
            [
                {"index": 0, "title": "Introduction"},
                {"index": 2, "title": "Main Experiment"},
            ],
        )

    def test_parse_completion_marks_malformed_or_out_of_range_indices_invalid(self):
        malformed = evaluate_model.parse_completion("There are no chapters", local_count=3)
        out_of_range = evaluate_model.parse_completion("[3] Invalid", local_count=3)
        self.assertFalse(malformed["valid"])
        self.assertFalse(out_of_range["valid"])
        self.assertEqual(out_of_range["chapters"][0]["index"], 3)

    def test_load_records_counts_multiline_subtitle_indices(self):
        sample = {
            "messages": [
                {"role": "system", "content": "System prompt"},
                {"role": "user", "content": "[0] Opening\n[1] Topic\n[2] End"},
                {"role": "assistant", "content": "[2] Conclusion"},
            ]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset = Path(temp_dir) / "val.jsonl"
            dataset.write_text(json.dumps(sample) + "\n", encoding="utf-8")
            records = evaluate_model._load_records(dataset, limit=None)
        self.assertEqual(records[0]["local_count"], 3)
        self.assertEqual(records[0]["reference"]["chapters"][0]["index"], 2)

    def test_metrics_measure_boundaries_titles_and_none_classification(self):
        records = [
            {
                "prediction": {
                    "chapters": [
                        {"index": 0, "title": "Introduction"},
                        {"index": 3, "title": "Wrong Start"},
                    ],
                    "valid": True,
                },
                "reference": {
                    "chapters": [
                        {"index": 0, "title": " introduction! "},
                        {"index": 2, "title": "The Experiment"},
                    ],
                    "valid": True,
                },
            },
            {
                "prediction": {"chapters": [], "valid": True},
                "reference": {"chapters": [], "valid": True},
            },
        ]
        metrics = evaluate_model.calculate_metrics(records)
        boundary = metrics["chapter_boundary"]
        self.assertEqual(boundary["true_positive"], 1)
        self.assertEqual(boundary["false_positive"], 1)
        self.assertEqual(boundary["false_negative"], 1)
        self.assertEqual(boundary["precision"], 0.5)
        self.assertEqual(boundary["recall"], 0.5)
        self.assertEqual(boundary["f1"], 0.5)
        self.assertEqual(metrics["titles"]["exact_at_correct_boundary"], 1.0)
        self.assertEqual(metrics["titles"]["exact_of_all_reference_chapters"], 0.5)
        self.assertEqual(metrics["sample_exact_match"], 0.5)
        self.assertEqual(metrics["no_chapter_classification_accuracy"], 1.0)
        self.assertEqual(metrics["valid_response_rate"], 1.0)

    def test_fuzzy_metrics_use_one_to_one_boundary_matching(self):
        record = {
            "prediction": {"chapters": [{"index": 11, "title": "Main Topic"}], "valid": True},
            "reference": {"chapters": [{"index": 10, "title": "Main Topic"}], "valid": True},
        }
        metrics = evaluation_metrics.calculate_metrics(
            [record], cosine_similarity=lambda _left, _right: 0.8
        )
        self.assertEqual(metrics["boundary"]["exact"]["f1"], 0.0)
        self.assertEqual(metrics["boundary"]["plus_minus_1"]["f1"], 1.0)
        self.assertEqual(metrics["boundary"]["plus_minus_2"]["f1"], 1.0)
        self.assertEqual(metrics["titles"]["exact"]["matched_boundary_count"], 0)
        self.assertEqual(metrics["titles"]["within_plus_minus_2"]["mean_cosine_similarity"], 0.8)
        self.assertEqual(
            metrics["positive_samples_only"]["plus_minus_2"]["sample_boundary_hit_rate"],
            1.0,
        )

    def test_classification_confusion_matrix_counts_both_classes(self):
        records = [
            {"prediction": {"chapters": [{"index": 1, "title": "A"}], "valid": True},
             "reference": {"chapters": [{"index": 1, "title": "A"}], "valid": True}},
            {"prediction": {"chapters": [], "valid": True},
             "reference": {"chapters": [], "valid": True}},
            {"prediction": {"chapters": [{"index": 1, "title": "A"}], "valid": True},
             "reference": {"chapters": [], "valid": True}},
            {"prediction": {"chapters": [], "valid": True},
             "reference": {"chapters": [{"index": 1, "title": "A"}], "valid": True}},
        ]
        classification = evaluation_metrics.calculate_metrics(records)["classification"]
        self.assertEqual(classification["confusion_matrix"], {"tp": 1, "tn": 1, "fp": 1, "fn": 1})
        self.assertEqual(classification["has_chapter"], {"precision": 0.5, "recall": 0.5})
        self.assertEqual(classification["none"], {"precision": 0.5, "recall": 0.5})

    def test_error_buckets_classify_missed_extra_shift_semantic_and_other(self):
        records = [
            {"sample": 1, "prediction": {"chapters": [], "valid": True},
             "reference": {"chapters": [{"index": 2, "title": "A"}], "valid": True}},
            {"sample": 2, "prediction": {"chapters": [{"index": 1, "title": "A"}], "valid": True},
             "reference": {"chapters": [], "valid": True}},
            {"sample": 3, "prediction": {"chapters": [{"index": 4, "title": "A"}], "valid": True},
             "reference": {"chapters": [{"index": 1, "title": "A"}], "valid": True}},
            {"sample": 4, "prediction": {"chapters": [{"index": 5, "title": "Wrong"}], "valid": True},
             "reference": {"chapters": [{"index": 3, "title": "Reference"}], "valid": True}},
            {"sample": 5, "prediction": {"chapters": [{"index": 8, "title": "A"}], "valid": True},
             "reference": {"chapters": [{"index": 1, "title": "A"}], "valid": True}},
        ]
        errors = evaluation_metrics.build_error_buckets(
            records,
            cosine_similarity=lambda _left, _right: 0.2,
            max_per_bucket=1,
        )
        self.assertEqual(errors["counts"]["false_negative"], 1)
        self.assertEqual(errors["counts"]["false_positive"], 1)
        self.assertEqual(errors["counts"]["boundary_shift"], 2)
        self.assertEqual(errors["counts"]["semantic_mismatch"], 1)
        self.assertEqual(errors["counts"]["other_error"], 1)
        self.assertEqual(len(errors["buckets"]["boundary_shift"]), 1)


if __name__ == "__main__":
    unittest.main()
