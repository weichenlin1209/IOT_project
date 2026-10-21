import os
import tempfile
import unittest
from unittest.mock import patch

from yt_tool import core_utils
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
        self.assertEqual(core_utils.resolve_path("/workspace", "data"), "/workspace/data")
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


if __name__ == "__main__":
    unittest.main()
