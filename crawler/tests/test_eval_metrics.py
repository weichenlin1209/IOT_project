import unittest

from yt_tool.eval import metrics


class EvalMetricsTests(unittest.TestCase):
    def test_max_weight_assignment_finds_global_optimum(self):
        # Greedy picks 10 + 1 = 11; optimal picks 9 + 9 = 18.
        pairs = metrics.max_weight_assignment([[10.0, 9.0], [9.0, 1.0]])
        total = sum(weight for dummy_r, dummy_c, weight in pairs)
        self.assertAlmostEqual(total, 18.0)

    def test_perfect_vs_degenerate_predictions(self):
        video_record = {
            "video_id": "vid_ok",
            "title": "Sample Video",
            "duration": 600.0,
            "chapters": [
                {"start_time": 0.0, "title": "Introduction"},
                {"start_time": 200.0, "title": "Data Cleaning"},
                {"start_time": 400.0, "title": "Model Training"},
            ],
            "subtitles": [
                {"start": 0.0, "text": "Welcome to this tutorial."},
                {"start": 200.0, "text": "First let us talk about cleaning raw records."},
                {"start": 400.0, "text": "Next we train our lightweight language model."},
            ],
        }
        perfect_pred = {
            "video_id": "vid_ok",
            "predicted_chapters": [
                {"start_time": 0.0, "title": "Introduction"},
                {"start_time": 202.0, "title": "Data Cleaning"},
                {"start_time": 403.0, "title": "Model Training"},
            ],
            "raw_windows": [
                {"local_count": 2, "raw_output": "[0] Introduction"},
                {"local_count": 2, "raw_output": "[1] Data Cleaning"},
            ],
            "elapsed_sec": 3.5,
        }
        res_good = metrics.evaluate_video(video_record, perfect_pred)
        self.assertGreater(res_good["mean_tiou"], 0.95)
        self.assertEqual(res_good["window_diff"], 0.0)
        self.assertAlmostEqual(res_good["rouge_l_f1"], 1.0)
        self.assertEqual(res_good["format"]["format_compliance_rate"], 1.0)
        self.assertFalse(res_good["is_degenerate"])

        degenerate_pred = {
            "video_id": "vid_ok",
            "predicted_chapters": [{"start_time": 0.0, "title": "Introduction"}],
            "raw_windows": [
                {"local_count": 2, "raw_output": "None"},
                {"local_count": 2, "raw_output": "[9] Hallucinated Index"},
            ],
            "elapsed_sec": 2.0,
        }
        res_bad = metrics.evaluate_video(video_record, degenerate_pred)
        self.assertTrue(res_bad["is_degenerate"])
        self.assertGreater(res_bad["window_diff"], 0.0)
        self.assertEqual(res_bad["tolerance"]["15"]["f1"], 0.0)
        self.assertAlmostEqual(res_bad["format"]["out_of_window_hallucination_rate"], 1.0)

    def test_extractive_copy_and_generic_title_detection(self):
        gt_intervals = [{"start": 0.0, "end": 120.0, "title": "Setup Environment"}]
        pred_intervals = [{"start": 0.0, "end": 60.0, "title": "Welcome virtual environment setup"}, {"start": 60.0, "end": 120.0, "title": "Chapter 2"}]
        subtitles = [
            {"start": 2.0, "text": "Welcome to the virtual environment setup tutorial."},
            {"start": 62.0, "text": "Now let us move ahead."},
        ]
        title_res = metrics.compute_title_metrics(gt_intervals, pred_intervals, [(0, 0, 0.5)], subtitles)
        self.assertGreater(title_res["extractive_copy_rate"], 0.4)
        self.assertAlmostEqual(title_res["generic_title_rate"], 0.5)

        stopword_res = metrics.compute_title_metrics(
            [{"start": 0.0, "end": 60.0, "title": "Intro"}],
            [{"start": 0.0, "end": 60.0, "title": "What we do"}],
            [(0, 0, 1.0)],
            [{"start": 1.0, "text": "What we do next"}],
        )
        self.assertAlmostEqual(stopword_res["extractive_copy_rate"], 1.0)


    def test_evaluate_video_fallback_duration_covers_chapters_past_subtitles(self):
        video_record = {
            "video_id": "vid_dur_fallback",
            "title": "Duration Fallback",
            "duration": 0,
            "chapters": [
                {"start_time": 0.0, "title": "Intro"},
                {"start_time": 500.0, "title": "Late Chapter"},
            ],
            "subtitles": [
                {"start": 0.0, "text": "Start"},
                {"start": 480.0, "text": "Near end"},
            ],
        }
        pred_record = {
            "video_id": "vid_dur_fallback",
            "predicted_chapters": [
                {"start_time": 0.0, "title": "Intro"},
                {"start_time": 500.0, "title": "Late Chapter"},
            ],
            "raw_windows": [{"local_count": 2, "raw_output": "[0] Intro\n[1] Late Chapter"}],
        }
        res = metrics.evaluate_video(video_record, pred_record)
        self.assertGreaterEqual(res["duration_sec"], 530.0)
        self.assertEqual(res["window_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
