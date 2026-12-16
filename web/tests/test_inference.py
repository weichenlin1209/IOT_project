import unittest

from app.inference import (
    map_predictions_to_timestamps,
    parse_raw_subtitles_text,
    sanitize_and_cluster_chapters,
    slice_subtitles_for_inference,
)


class SubtitleInferenceHelpersTests(unittest.TestCase):
    def test_parse_srt_preserves_timestamps_and_cleans_markup(self):
        subtitles = parse_raw_subtitles_text(
            """WEBVTT

00:00:00.000 --> 00:00:02.500
<i>Opening &amp; welcome</i>

00:00:03,000 --> 00:00:05,000
Second cue
"""
        )

        self.assertEqual(len(subtitles), 2)
        self.assertEqual(subtitles[0]["start"], 0)
        self.assertEqual(subtitles[0]["text"], "Opening & welcome")
        self.assertEqual(subtitles[1]["start"], 3)

    def test_parser_rejects_plain_text_without_timestamps(self):
        self.assertEqual(parse_raw_subtitles_text("just plain text\nwith no timecodes"), [])

    def test_sliding_windows_track_offsets_and_overlap(self):
        subtitles = [{"start": index, "text": f"line {index}"} for index in range(7)]

        chunks = slice_subtitles_for_inference(subtitles, window_size=4, stride=2)

        self.assertEqual([chunk["window_offset"] for chunk in chunks], [0, 2, 4])
        self.assertEqual([chunk["local_count"] for chunk in chunks], [4, 4, 3])
        self.assertIn("[0] line 2", str(chunks[1]["user_prompt"]))

    def test_predictions_map_local_lines_to_global_timestamps(self):
        subtitles = [{"start": 10.0, "text": "a"}, {"start": 30.0, "text": "b"}]

        chapters = map_predictions_to_timestamps("[1] Topic", subtitles, window_offset=0, local_count=2)

        self.assertEqual(chapters, [{"start_time": 30.0, "title": "Topic", "global_idx": 1}])
        self.assertEqual(map_predictions_to_timestamps("[2] Invalid", subtitles, 0, 2), [])

    def test_chapter_output_adds_intro_and_collapses_normalized_duplicates(self):
        text, chapters = sanitize_and_cluster_chapters(
            [
                {"start_time": 0.0, "title": "Opening"},
                {"start_time": 120.0, "title": " Main Topic! "},
                {"start_time": 250.0, "title": "main topic"},
            ]
        )

        self.assertEqual([chapter["title"] for chapter in chapters], ["Opening", " Main Topic! "])
        self.assertEqual(text, "00:00 - Opening\n02:00 -  Main Topic! ")


if __name__ == "__main__":
    unittest.main()
