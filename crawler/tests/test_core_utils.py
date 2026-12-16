import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from yt_tool import core_utils, inferencer
from yt_tool.storage import ChannelHistoryManager, HistoryManager, QueueStateManager


class CoreUtilsTests(unittest.TestCase):
    def test_canonicalize_url_preserves_supported_url_types(self):
        self.assertEqual(
            core_utils.canonicalize_url("youtu.be/abc123"),
            "https://www.youtube.com/watch?v=abc123",
        )
        self.assertEqual(
            core_utils.canonicalize_url("https://www.youtube.com/@channel"),
            "https://www.youtube.com/@channel/videos",
        )
        self.assertEqual(
            core_utils.canonicalize_url("https://example.com/path?tracking=1"),
            "https://example.com/path",
        )

    def test_path_helpers_preserve_existing_behavior(self):
        self.assertEqual(core_utils.clean_path(' "folder/../data" '), "data")
        self.assertEqual(core_utils.resolve_path("/workspace", "data"), os.path.join("/workspace", "data"))
        self.assertTrue(core_utils.is_subpath("/workspace/data", "/workspace"))
        self.assertFalse(core_utils.is_subpath("/workspace-other", "/workspace"))

    def test_worker_count_and_filename_helpers(self):
        with patch("yt_tool.core_utils.os.cpu_count", return_value=8):
            self.assertEqual(core_utils.parse_workers("Auto"), 6)
        self.assertEqual(core_utils.parse_workers("3"), 3)
        self.assertEqual(core_utils.sanitize_filename("a/b:c"), "a_b_c")
        self.assertEqual(core_utils.sanitize_filename("CON"), "_CON")

    def test_time_and_subtitle_helpers(self):
        self.assertEqual(core_utils.timestamp_to_seconds("01:02:03,500"), 3723.5)
        self.assertEqual(core_utils.seconds_to_timestamp(3723.5), "01:02:04")
        self.assertEqual(core_utils.clean_subtitle_text(" Hello\u00a0 [Music]  world ♪ "), "Hello world")
        self.assertEqual(
            core_utils.clean_subtitle_text("It&#39;s <i>great</i> &amp; a < 5 and b > 3"),
            "It's great & a < 5 and b > 3",
        )
        self.assertEqual(core_utils.clean_subtitle_text("<00:01:23.450><c>Hello</c>\u200b"), "Hello")
        self.assertEqual(
            core_utils.align_chapters_to_subtitles(
                [{"start_time": 2.5, "title": "Chapter"}],
                [{"start": 1.0}, {"start": 3.0}],
            ),
            {0: "Chapter"},
        )

    def test_queue_search_uses_existing_filter_syntax(self):
        items = [
            {"id": "v1", "title": "Solar System tour", "uploader": "Science", "duration_sec": 900},
            {"id": "v2", "title": "Solar System clickbait", "uploader": "Science", "duration_sec": 900},
            {"id": "v3", "title": "Solar System tour", "uploader": "Science", "duration_sec": 0},
        ]
        results = core_utils.search_queue_advanced(
            {"query": '"solar system" +tour -clickbait', "keep_unknown": False},
            items,
        )
        self.assertEqual([item["id"] for item in results], ["v1"])

    def test_chunk_builders_preserve_output_shapes(self):
        subtitles = [
            {"start": 0.0, "text": "Opening"},
            {"start": 2.0, "text": "[Music] Main topic"},
            {"start": 4.0, "text": "Closing"},
        ]
        video_chunks = core_utils.slice_video_to_chunks(
            {
                "subtitles": subtitles,
                "chapters": [{"start_time": 2.0, "title": "Main Topic"}],
            },
            window_size=2,
            stride=0,
            ratio_pos=1,
            ratio_neg=1,
            filter_noise=True,
        )
        self.assertEqual(len(video_chunks), 2)
        self.assertEqual(video_chunks[0]["messages"][2]["content"], "[1] Main Topic")

        inference_chunks = core_utils.slice_subtitles_for_inference(subtitles, window_size=2, stride=1)
        self.assertEqual([chunk["window_offset"] for chunk in inference_chunks], [0, 1])
        self.assertEqual(inference_chunks[1]["user_prompt"], "[0] [Music] Main topic\n[1] Closing")

        music_chapter_chunks = core_utils.slice_video_to_chunks(
            {
                "subtitles": [
                    {"start": 0.0, "text": "[Music]"},
                    {"start": 3.0, "text": "Intro text"},
                    {"start": 8.0, "text": "Topic two"},
                ],
                "chapters": [
                    {"start_time": 0.0, "title": "Intro &amp; Setup"},
                    {"start_time": 8.0, "title": "Main"},
                ],
            },
            window_size=10, stride=0, ratio_pos=1, ratio_neg=1, filter_noise=True,
        )
        self.assertEqual(music_chapter_chunks[0]["messages"][1]["content"], "[0] Intro text\n[1] Topic two")
        self.assertEqual(music_chapter_chunks[0]["messages"][2]["content"], "[0] Intro & Setup\n[1] Main")

    def test_raw_subtitle_parser_and_reverse_mapper(self):
        vtt_sample = (
            "WEBVTT\n\n"
            "00:00:01.000 --> 00:00:03.000 align:start\n"
            "NOTES ON EXCEL\n\n"
            "00:00:04.000 --> 00:00:06.000\n"
            "NOTES ON EXCEL\n\n"
            "00:00:07.500 --> 00:00:10.000\n"
            "First step\n"
        )
        parsed = core_utils.parse_raw_subtitles_text(vtt_sample)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["text"], "NOTES ON EXCEL")
        mapped = core_utils.map_predictions_to_timestamps("[1] Getting Started", parsed, window_offset=0)
        self.assertEqual(mapped[0]["start_time"], 7.5)
        self.assertEqual(mapped[0]["title"], "Getting Started")
        bom_parsed = core_utils.parse_raw_subtitles_text("\ufeff00:00:01.000\nFirst line")
        self.assertEqual(bom_parsed, [{"start": 1.0, "duration": 0.0, "text": "First line"}])

    def test_chapter_clustering_keeps_existing_fallback_and_format(self):
        text, clusters = core_utils.sanitize_and_cluster_chapters(
            [
                {"start_time": 12.0, "title": "Second"},
                {"start_time": 3.0, "title": "Intro"},
            ]
        )
        self.assertEqual(text, "00:00 - Intro\n00:12 - Second")
        self.assertEqual([chapter["start_time"] for chapter in clusters], [0.0, 12.0])
        self.assertEqual(
            core_utils.sanitize_and_cluster_chapters([]),
            ("00:00 - Introduction", [{"start_time": 0.0, "title": "Introduction"}]),
        )

    def test_chapter_clustering_merges_adjacent_normalized_duplicate_titles(self):
        text, clusters = core_utils.sanitize_and_cluster_chapters(
            [
                {"start_time": 0.0, "title": "Proving the theorem"},
                {"start_time": 118.0, "title": " proving THE theorem! "},
                {"start_time": 300.0, "title": "Induction"},
                {"start_time": 500.0, "title": "Well-Ordering Property"},
                {"start_time": 700.0, "title": "induction"},
            ]
        )

        self.assertEqual(
            [(chapter["start_time"], chapter["title"]) for chapter in clusters],
            [
                (0.0, "Proving the theorem"),
                (300.0, "Induction"),
                (500.0, "Well-Ordering Property"),
                (700.0, "induction"),
            ],
        )
        self.assertNotIn("01:58 - proving THE theorem!", text)

    def test_ndjson_parser_and_atomic_bytes_writer(self):
        self.assertEqual(core_utils.parse_ndjson_line('{"event":"DONE"}'), {"event": "DONE"})
        self.assertEqual(core_utils.parse_ndjson_line("not json"), {"event": "UNKNOWN", "data": "not json"})
        with tempfile.TemporaryDirectory() as temp_dir:
            target = os.path.join(temp_dir, "result.bin")
            core_utils.safe_write_bytes(target, b"payload")
            with open(target, "rb") as file:
                self.assertEqual(file.read(), b"payload")
            self.assertFalse(os.path.exists(target + ".tmp"))

    def test_json_state_managers_keep_existing_formats(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_path = os.path.join(temp_dir, "crawl_history.json")
            queue_path = os.path.join(temp_dir, "current_queue.json")
            channel_path = os.path.join(temp_dir, "channel_history.json")
            with patch.object(HistoryManager, "HISTORY_FILE", history_path), \
                 patch.object(QueueStateManager, "QUEUE_FILE", queue_path), \
                 patch.object(ChannelHistoryManager, "HISTORY_FILE", channel_path):
                HistoryManager.record_status("video-1", "SUCCESS")
                self.assertEqual(HistoryManager.get_history_count(), 1)
                self.assertEqual(HistoryManager.load_history()["video-1"]["status"], "SUCCESS")
                self.assertTrue(HistoryManager.is_record_success({"status": "SUCCESS"}))

                QueueStateManager.save_queue([{"id": "video-1"}])
                self.assertEqual(QueueStateManager.load_queue(), [{"id": "video-1"}])

                ChannelHistoryManager.record_resolved("https://example.com/channel")
                self.assertEqual(
                    ChannelHistoryManager.load_history()["https://example.com/channel"]["status"],
                    "RESOLVED",
                )

    def test_map_predictions_filters_out_of_window_indices(self):
        subtitles = [{"start": float(i * 5), "text": f"line {i}"} for i in range(10)]
        predictions = "[1] Valid Chapter\n[5] Hallucinated Out Of Window"
        mapped = core_utils.map_predictions_to_timestamps(
            predictions, subtitles, window_offset=0, local_count=3
        )
        self.assertEqual(len(mapped), 1)
        self.assertEqual(mapped[0]["title"], "Valid Chapter")
        self.assertEqual(mapped[0]["global_idx"], 1)


    def test_model_ref_and_pad_token_helpers(self):
        self.assertTrue(core_utils.is_hub_repo_id("meta-llama/Llama-3.2-3B-Instruct"))
        self.assertFalse(core_utils.is_hub_repo_id("./local/model"))
        self.assertFalse(core_utils.is_hub_repo_id("C:\\models\\llama"))

        self.assertEqual(
            core_utils.clean_model_ref(' "meta-llama/Llama-3.2-3B-Instruct" '),
            "meta-llama/Llama-3.2-3B-Instruct",
        )
        self.assertEqual(core_utils.clean_model_ref(' "./local/model" '), os.path.normpath("local/model"))

        llama_tok = SimpleNamespace(
            pad_token=None,
            eos_token="<|eot_id|>",
            unk_token=None,
            get_vocab=lambda: {"<|finetune_right_pad_id|>": 128004, "<|eot_id|>": 128009},
        )
        self.assertEqual(core_utils.resolve_pad_token(llama_tok), "<|finetune_right_pad_id|>")
        self.assertEqual(llama_tok.pad_token, "<|finetune_right_pad_id|>")

        unk_tok = SimpleNamespace(pad_token=None, eos_token="</s>", unk_token="<unk>", get_vocab=lambda: {})
        self.assertEqual(core_utils.resolve_pad_token(unk_tok), "<unk>")

        preset_tok = SimpleNamespace(pad_token="<pad>", eos_token="</s>", unk_token="<unk>", get_vocab=lambda: {})
        self.assertEqual(core_utils.resolve_pad_token(preset_tok), "<pad>")

        fallback_tok = SimpleNamespace(pad_token=None, eos_token="</s>", unk_token="</s>", get_vocab=lambda: {})
        self.assertEqual(core_utils.resolve_pad_token(fallback_tok), "</s>")

    def test_inferencer_resolve_model_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            adapter_dir = os.path.join(temp_dir, "adapter_only")
            os.makedirs(adapter_dir)
            with open(os.path.join(adapter_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
                f.write("{}")
            self.assertEqual(inferencer._resolve_model_directory(adapter_dir), (adapter_dir, True))

            ckpt_root = os.path.join(temp_dir, "checkpoints")
            final_dir = os.path.join(ckpt_root, "final_model")
            os.makedirs(final_dir)
            with open(os.path.join(final_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
                f.write("{}")
            self.assertEqual(inferencer._resolve_model_directory(ckpt_root), (final_dir, True))

            hf_dir = os.path.join(temp_dir, "merged_hf")
            os.makedirs(hf_dir)
            with open(os.path.join(hf_dir, "config.json"), "w", encoding="utf-8") as f:
                f.write("{}")
            self.assertEqual(inferencer._resolve_model_directory(hf_dir), (hf_dir, False))

            self.assertEqual(
                inferencer._resolve_model_directory("meta-llama/Llama-3.2-3B-Instruct"),
                ("meta-llama/Llama-3.2-3B-Instruct", False),
            )
            self.assertEqual(inferencer._resolve_model_directory(os.path.join(temp_dir, "missing")), ("", False))


    def test_list_timestamped_dirs_orders_seq10_before_seq2(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pattern = core_utils.re.compile(r"^(\d{8}_\d{6})_eval(?:_.*)?$")
            created = []
            for dummy_idx in range(12):
                run_id, dummy_dir = core_utils.prepare_timestamped_dir(temp_dir, "eval", label="demo")
                created.append(run_id)
            ordered_names = [name for name, dummy_path in core_utils.list_timestamped_dirs(temp_dir, pattern)]
            self.assertEqual(ordered_names, list(reversed(created)))

    def test_stdin_stop_listener_does_not_block_empty_pipe_and_handles_stop(self):
        import subprocess
        import sys
        import textwrap

        script = textwrap.dedent(
            """
            import json, threading
            from yt_tool import core_utils

            cancel_event = threading.Event()
            core_utils.start_stdin_stop_listener(cancel_event)
            print("READY", flush=True)
            ok = cancel_event.wait(timeout=3.0)
            print(json.dumps({"stopped": ok}), flush=True)
            """
        )
        crawler_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.Popen(
            [sys.executable, "-u", "-c", script],
            cwd=crawler_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.assertEqual(proc.stdout.readline().strip(), "READY")
            proc.stdin.write('{"cmd": "STOP"}\n')
            proc.stdin.flush()
            self.assertEqual(proc.stdout.readline().strip(), '{"stopped": true}')
            proc.wait(timeout=3.0)
            self.assertEqual(proc.returncode, 0)
        finally:
            if proc.poll() is None:
                proc.kill()

        eof_script = textwrap.dedent(
            """
            import threading, time
            from yt_tool import core_utils

            cancel_event = threading.Event()
            core_utils.start_stdin_stop_listener(cancel_event)
            print("READY", flush=True)
            time.sleep(5.0)
            """
        )
        proc_eof = subprocess.Popen(
            [sys.executable, "-u", "-c", eof_script],
            cwd=crawler_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.assertEqual(proc_eof.stdout.readline().strip(), "READY")
            proc_eof.stdin.close()
            proc_eof.wait(timeout=3.0)
            self.assertEqual(proc_eof.returncode, 0)
        finally:
            if proc_eof.poll() is None:
                proc_eof.kill()


if __name__ == "__main__":
    unittest.main()
