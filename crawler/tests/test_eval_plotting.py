import os
import tempfile
import unittest
from unittest.mock import patch

from matplotlib.axes import Axes
from matplotlib.colors import to_rgba

from yt_tool.eval import metrics, plotting, runner


class EvalPlottingTests(unittest.TestCase):
    def test_cross_platform_font_setup_and_all_charts_export(self):
        font_info = plotting.configure_plot_fonts(lang="en")
        self.assertTrue(len(font_info["fonts"]) >= 1)
        self.assertEqual(font_info["lang"], "en")

        stats = {
            "funnel": {
                "queue_total": 100, "success": 30, "skipped_no_chapters": 40,
                "skipped_no_en_subs": 20, "skipped_length": 10, "error": 0,
            },
            "durations_min": [10.0, 15.0, 22.0],
            "chapters_per_video": [4, 6, 8],
            "chunks_per_video": [12, 18, 24],
            "pos_chunks": 27,
            "neg_chunks": 27,
        }
        train_logs = {
            "train_steps": [
                {"step": 1, "epoch": 0.3, "loss": 2.3, "learning_rate": 2e-4},
                {"step": 2, "epoch": 0.6, "loss": 1.8, "learning_rate": 1.5e-4},
                {"step": 3, "epoch": 1.0, "loss": 1.4, "learning_rate": 1e-4},
            ],
            "eval_steps": [{"step": 3, "epoch": 1.0, "eval_loss": 1.5}],
        }

        test_videos = [{
            "video_id": "v_demo_001",
            "title": "Demo Lecture",
            "duration": 600.0,
            "chapters": [
                {"start_time": 0.0, "title": "Intro"},
                {"start_time": 200.0, "title": "Method"},
                {"start_time": 420.0, "title": "Summary"},
            ],
            "subtitles": [
                {"start": 0.0, "text": "Hello everyone."},
                {"start": 200.0, "text": "Here is our main method."},
                {"start": 420.0, "text": "To wrap up the video."},
            ],
        }]
        eval_report = runner.evaluate_models(test_videos, {
            "Base": [{
                "video_id": "v_demo_001",
                "predicted_chapters": [{"start_time": 0.0, "title": "Intro"}],
                "raw_windows": [{"local_count": 3, "raw_output": "None"}],
                "elapsed_sec": 3.0,
            }],
            "LoRA": [{
                "video_id": "v_demo_001",
                "predicted_chapters": [
                    {"start_time": 0.0, "title": "Intro"},
                    {"start_time": 205.0, "title": "Method"},
                    {"start_time": 425.0, "title": "Summary"},
                ],
                "raw_windows": [{"local_count": 3, "raw_output": "[1] Method\n[2] Summary"}],
                "elapsed_sec": 3.2,
            }],
        })

        with tempfile.TemporaryDirectory() as tmp:
            paths = [
                plotting.plot_crawler_funnel(stats, os.path.join(tmp, "01.png"), lang="en"),
                plotting.plot_dataset_distributions(stats, os.path.join(tmp, "02.png"), lang="en"),
                plotting.plot_training_curves(train_logs, os.path.join(tmp, "03.png"), lang="en"),
                plotting.plot_eval_metrics_comparison(eval_report, os.path.join(tmp, "04.png"), lang="en"),
                plotting.plot_eval_timing_accuracy(eval_report, os.path.join(tmp, "05.png"), lang="en"),
                plotting.plot_eval_structure_and_titles(eval_report, os.path.join(tmp, "06.png"), lang="en"),
                plotting.plot_case_timeline(
                    test_videos[0],
                    {"LoRA": {"chapters": eval_report["models"]["LoRA"]["predictions_by_id"]["v_demo_001"]["predicted_chapters"], "note": "(3.2s)"}},
                    os.path.join(tmp, "07.png"),
                    lang="en",
                ),
            ]
            for png in paths:
                self.assertTrue(os.path.isfile(png))
                self.assertGreater(os.path.getsize(png), 1000)

    def test_timing_accuracy_boxplot_preserves_model_color_when_first_model_empty(self):
        eval_report = {
            "models": {
                "Base": {
                    "summary": {
                        "video_count": 1,
                        "tolerance": {"15": {"f1": 0.0}},
                        "recall_at_tiou": {"0.5": 0.0},
                        "matched_offsets_sec": [],
                        "median_offset_sec": 0.0,
                        "p90_offset_sec": 0.0,
                    }
                },
                "LoRA": {
                    "summary": {
                        "video_count": 1,
                        "tolerance": {"15": {"f1": 1.0}},
                        "recall_at_tiou": {"0.5": 1.0},
                        "matched_offsets_sec": [2.0, 4.0],
                        "median_offset_sec": 3.0,
                        "p90_offset_sec": 3.8,
                    }
                },
            }
        }
        captured = []
        orig_boxplot = Axes.boxplot

        def spy_boxplot(ax_self, *args, **kwargs):
            res = orig_boxplot(ax_self, *args, **kwargs)
            captured.append(res)
            return res

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Axes, "boxplot", new=spy_boxplot):
                out_png = plotting.plot_eval_timing_accuracy(
                    eval_report, os.path.join(tmp, "05_color.png"), theme="dark", lang="en"
                )
            self.assertTrue(os.path.isfile(out_png))
            self.assertEqual(len(captured), 1)
            expected_rgb = to_rgba(plotting._THEMES["dark"]["palette"][1])[:3]
            self.assertEqual(captured[0]["boxes"][0].get_facecolor()[:3], expected_rgb)

    def test_funnel_prefers_history_total_and_multi_strategy_legends_render(self):
        stats = {
            "funnel": {
                "queue_total": 50,
                "history_total": 200,
                "success": 60,
                "skipped_no_chapters": 100,
                "skipped_no_en_subs": 40,
                "pending_in_queue": 50,
                "skipped_other": 10,
            }
        }
        base_summary = {
            "video_count": 1,
            "mean_tiou": 0.75,
            "segmentation_agreement": 0.80,
            "tolerance": {"5": {"f1": 0.5}, "10": {"f1": 0.7}, "15": {"f1": 0.8}, "20": {"f1": 0.85}, "30": {"f1": 0.9}},
            "recall_at_tiou": {"0.3": 0.9, "0.5": 0.8, "0.7": 0.6, "0.8": 0.4},
            "matched_offsets_sec": [3.0, 5.0],
            "median_offset_sec": 4.0,
            "p90_offset_sec": 4.8,
            "gt_density_per_10min_list": [3.0],
            "pred_density_per_10min_list": [3.0],
            "density_mae": 0.0,
            "rouge_l_f1": 0.70,
            "format_compliance_rate": 1.0,
            "extractive_copy_rate": 0.1,
            "generic_title_rate": 0.0,
            "out_of_window_hallucination_rate": 0.0,
            "degenerate_rate": 0.0,
            "pred_avg_title_words": 3.0,
            "gt_avg_title_words": 3.0,
            "avg_infer_seconds_per_video": 2.5,
        }
        multi_report = {
            "models": {
                "Base": {"summary": dict(base_summary)},
                "LoRA-1:1": {"summary": dict(base_summary)},
                "LoRA-1:2": {"summary": dict(base_summary)},
                "LoRA-r32": {"summary": dict(base_summary)},
            }
        }
        recorded_barh = []
        orig_barh = Axes.barh

        def spy_barh(ax_self, y, width, *args, **kwargs):
            recorded_barh.append((list(y), list(width)))
            return orig_barh(ax_self, y, width, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Axes, "barh", new=spy_barh):
                p1 = plotting.plot_crawler_funnel(stats, os.path.join(tmp, "funnel.png"), lang="en")
            p2 = plotting.plot_eval_metrics_comparison(multi_report, os.path.join(tmp, "cmp.png"), lang="en")
            p3 = plotting.plot_eval_structure_and_titles(multi_report, os.path.join(tmp, "struct.png"), lang="en")

            self.assertEqual(recorded_barh[0][0][-1], "Reviewed Total")
            self.assertEqual(recorded_barh[0][1][-1], 200)
            self.assertIn("Pending in Queue", recorded_barh[0][0])
            self.assertIn("Skip: Other", recorded_barh[0][0])
            for png in (p1, p2, p3):
                self.assertTrue(os.path.isfile(png))
                self.assertGreater(os.path.getsize(png), 1000)

    def test_timeline_staggers_dense_short_chapters_and_uses_contrasting_text(self):
        video = {
            "video_id": "dense_demo",
            "title": "Dense Timeline",
            "duration": 600.0,
            "chapters": [
                {"start_time": 0.0, "title": "First"},
                {"start_time": 10.0, "title": "Second"},
                {"start_time": 20.0, "title": "Third"},
            ],
        }
        recorded_text = []
        original_text = Axes.text

        def spy_text(ax_self, x, y, text, *args, **kwargs):
            recorded_text.append((x, y, text, kwargs.get("color")))
            return original_text(ax_self, x, y, text, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Axes, "text", new=spy_text):
                out_png = plotting.plot_case_timeline(
                    video, {}, os.path.join(tmp, "dense_timeline.png"), lang="en"
                )

            self.assertTrue(os.path.isfile(out_png))
            self.assertNotEqual(recorded_text[0][1], recorded_text[1][1])
            self.assertIn("#111111", [item[3] for item in recorded_text])

    def test_plot_cv_comparison_handles_runs_without_eval_loss(self):
        cv_data = {
            "runs": [
                {
                    "name": "Fold1",
                    "eval_curve": [],
                    "best_eval_loss": None,
                    "final_train_loss": 1.45,
                },
                {
                    "name": "Fold2",
                    "eval_curve": [],
                    "best_eval_loss": None,
                    "final_train_loss": 1.32,
                },
            ],
            "mean_curve": [],
            "best_eval_mean": None,
            "best_eval_std": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_png = plotting.plot_cv_comparison(
                cv_data, os.path.join(tmp, "03b_no_eval.png"), lang="en"
            )
            self.assertTrue(os.path.isfile(out_png))
            self.assertGreater(os.path.getsize(out_png), 1000)

    def test_plot_training_curves_uses_single_panel_when_only_eval_loss_exists(self):
        eval_only_logs = {
            "train_steps": [],
            "eval_steps": [
                {"step": 1, "epoch": 1.0, "eval_loss": 1.65},
                {"step": 2, "epoch": 2.0, "eval_loss": 1.42},
            ],
            "epoch_summary": [
                {"epoch": 1.0, "step": 1, "train_loss_avg": None, "train_loss_last": None, "eval_loss": 1.65, "generalization_gap": None},
                {"epoch": 2.0, "step": 2, "train_loss_avg": None, "train_loss_last": None, "eval_loss": 1.42, "generalization_gap": None},
            ],
        }
        recorded_axes_titles = []
        orig_set_title = Axes.set_title

        def spy_set_title(ax_self, label, *args, **kwargs):
            recorded_axes_titles.append(label)
            return orig_set_title(ax_self, label, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Axes, "set_title", new=spy_set_title):
                out_png = plotting.plot_training_curves(
                    eval_only_logs, os.path.join(tmp, "03_eval_only.png"), lang="en"
                )
            self.assertTrue(os.path.isfile(out_png))
            self.assertGreater(os.path.getsize(out_png), 1000)
            self.assertEqual(recorded_axes_titles, ["Training & Validation Convergence Curves"])

    def test_plot_cv_comparison_single_epoch_draws_errorbar(self):
        cv_data = {
            "runs": [
                {
                    "name": "Fold1",
                    "eval_curve": [(100.0, 1.65)],
                    "best_eval_loss": 1.65,
                    "final_train_loss": 1.50,
                },
                {
                    "name": "Fold2",
                    "eval_curve": [(100.0, 1.55)],
                    "best_eval_loss": 1.55,
                    "final_train_loss": 1.40,
                },
            ],
            "mean_curve": [{"progress": 100.0, "mean": 1.60, "std": 0.05}],
            "best_eval_mean": 1.60,
            "best_eval_std": 0.05,
        }
        errorbar_calls = []
        orig_errorbar = Axes.errorbar

        def spy_errorbar(ax_self, x, y, yerr=None, *args, **kwargs):
            errorbar_calls.append((list(x), list(y), list(yerr or [])))
            return orig_errorbar(ax_self, x, y, yerr=yerr, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Axes, "errorbar", new=spy_errorbar):
                out_png = plotting.plot_cv_comparison(
                    cv_data, os.path.join(tmp, "03b_single_epoch.png"), lang="en"
                )
            self.assertTrue(os.path.isfile(out_png))
            self.assertGreater(os.path.getsize(out_png), 1000)
            self.assertEqual(len(errorbar_calls), 1)
            self.assertEqual(errorbar_calls[0], ([100.0], [1.60], [0.05]))


    def test_five_fold_cv_and_high_best_eval_annotation_render(self):
        train_logs = {
            "train_steps": [
                {"step": 1, "epoch": 0.5, "loss": 1.20, "learning_rate": 2e-4},
                {"step": 2, "epoch": 1.0, "loss": 1.10, "learning_rate": 1.5e-4},
                {"step": 3, "epoch": 2.0, "loss": 1.00, "learning_rate": 1e-4},
            ],
            "eval_steps": [
                {"step": 1, "epoch": 1.0, "eval_loss": 1.65},
                {"step": 3, "epoch": 2.0, "eval_loss": 1.75},
            ],
            "epoch_summary": [
                {"epoch": 1.0, "step": 1, "train_loss_avg": 1.20, "train_loss_last": 1.20, "eval_loss": 1.65, "generalization_gap": 0.45},
                {"epoch": 2.0, "step": 3, "train_loss_avg": 1.05, "train_loss_last": 1.00, "eval_loss": 1.75, "generalization_gap": 0.75},
            ],
        }
        cv_data = {
            "runs": [
                {
                    "name": f"Fold{idx}",
                    "eval_curve": [(50.0, 1.70 + idx * 0.02), (100.0, 1.45 + idx * 0.02)],
                    "best_eval_loss": 1.45 + idx * 0.02,
                    "final_train_loss": 1.25 + idx * 0.02,
                }
                for idx in range(1, 6)
            ],
            "mean_curve": [
                {"progress": 50.0, "mean": 1.76, "std": 0.03},
                {"progress": 100.0, "mean": 1.51, "std": 0.03},
            ],
            "best_eval_mean": 1.51,
            "best_eval_std": 0.03,
        }
        annotate_offsets = []
        orig_annotate = Axes.annotate

        def spy_annotate(ax_self, text, xy, xytext=None, *args, **kwargs):
            annotate_offsets.append(xytext)
            return orig_annotate(ax_self, text, xy, xytext=xytext, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Axes, "annotate", new=spy_annotate):
                p_train = plotting.plot_training_curves(
                    train_logs, os.path.join(tmp, "03_high_eval.png"), lang="en"
                )
            p_cv = plotting.plot_cv_comparison(
                cv_data, os.path.join(tmp, "03b_five_folds.png"), lang="en"
            )
            self.assertEqual(annotate_offsets, [(0, -16)])
            for png in (p_train, p_cv):
                self.assertTrue(os.path.isfile(png))
                self.assertGreater(os.path.getsize(png), 1000)

    def test_single_point_training_curve_uses_marker_and_timeline_expands_for_late_chapters(self):
        single_point_logs = {
            "primary_run": "LoRA_single",
            "train_steps": [{"step": 1, "epoch": 1.0, "loss": 1.55, "learning_rate": 1e-4}],
            "eval_steps": [],
            "epoch_summary": [],
        }
        plot_kwargs_seen = []
        orig_plot = Axes.plot

        def spy_plot(ax_self, *args, **kwargs):
            plot_kwargs_seen.append(kwargs.get("marker"))
            return orig_plot(ax_self, *args, **kwargs)

        late_video = {
            "video_id": "late_chap_vid",
            "title": "Late Chapter",
            "duration": 100.0,
            "chapters": [{"start_time": 0.0, "title": "Intro"}],
        }
        late_preds = {"LoRA": {"chapters": [{"start_time": 120.0, "title": "Overrun"}], "note": ""}}
        xlim_seen = []
        orig_set_xlim = Axes.set_xlim

        def spy_set_xlim(ax_self, *args, **kwargs):
            res = orig_set_xlim(ax_self, *args, **kwargs)
            xlim_seen.append(ax_self.get_xlim())
            return res

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Axes, "plot", new=spy_plot):
                p_single = plotting.plot_training_curves(
                    single_point_logs, os.path.join(tmp, "03_single_pt.png"), lang="en"
                )
            with patch.object(Axes, "set_xlim", new=spy_set_xlim):
                p_late = plotting.plot_case_timeline(
                    late_video, late_preds, os.path.join(tmp, "07_late.png"), lang="en"
                )
            self.assertTrue(os.path.isfile(p_single))
            self.assertTrue(os.path.isfile(p_late))
            self.assertIn("o", plot_kwargs_seen)
            self.assertTrue(any(hi >= 135.0 for dummy_lo, hi in xlim_seen))

    def test_training_curves_places_legend_on_top_twinx_axis(self):
        train_logs = {
            "train_steps": [
                {"step": 1, "epoch": 0.5, "loss": 1.8, "learning_rate": 2e-4},
                {"step": 2, "epoch": 1.0, "loss": 1.4, "learning_rate": 1e-4},
            ],
            "eval_steps": [
                {"step": 2, "epoch": 1.0, "eval_loss": 1.5},
            ],
        }
        legend_axes = []
        orig_legend = Axes.legend

        def spy_legend(ax_self, *args, **kwargs):
            leg = orig_legend(ax_self, *args, **kwargs)
            legend_axes.append((ax_self, leg))
            return leg

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Axes, "legend", new=spy_legend):
                out_png = plotting.plot_training_curves(
                    train_logs, os.path.join(tmp, "03_legend_top.png"), lang="en"
                )
            self.assertTrue(os.path.isfile(out_png))
            self.assertEqual(len(legend_axes), 1)
            leg_ax, leg = legend_axes[0]
            self.assertEqual(leg_ax.yaxis.get_label_text(), "Learning Rate")
            self.assertGreaterEqual(leg.get_zorder(), 10)


if __name__ == "__main__":
    unittest.main()
