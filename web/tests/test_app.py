import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app as web_app
from app.jobs import InferenceJobManager


class FakeLlamaClient:
    async def complete(self, system_prompt, user_prompt):
        return "[0] Introduction\n[2] Main topic"


class WebApiTests(unittest.TestCase):
    def test_upload_runs_job_streams_progress_and_downloads_results(self):
        manager = InferenceJobManager(FakeLlamaClient())
        subtitle_file = (
            "sample.srt",
            b"1\n00:00:00,000 --> 00:00:02,000\nOpening\n\n"
            b"2\n00:00:30,000 --> 00:00:32,000\nMiddle\n\n"
            b"3\n00:01:00,000 --> 00:01:02,000\nEnding\n",
            "application/x-subrip",
        )

        with patch.object(web_app, "job_manager", manager), TestClient(web_app.app) as client:
            response = client.post("/api/inference", files={"file": subtitle_file})
            self.assertEqual(response.status_code, 200)
            job_id = response.json()["job_id"]

            events = client.get(f"/api/jobs/{job_id}/events")
            self.assertEqual(events.status_code, 200)
            self.assertIn("event: progress", events.text)
            self.assertIn("event: completed", events.text)

            result = client.get(f"/api/jobs/{job_id}/result.txt")
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.text, "00:00 - Introduction\n01:00 - Main topic")

            structured = client.get(f"/api/jobs/{job_id}/result.json")
            self.assertEqual(structured.status_code, 200)
            self.assertEqual(structured.json()["subtitle_count"], 3)

    def test_pasted_timestamped_subtitles_run_the_same_inference_flow(self):
        manager = InferenceJobManager(FakeLlamaClient())
        subtitle_text = (
            "WEBVTT\n\n"
            "00:00:00.000 --> 00:00:02.000\nOpening\n\n"
            "00:00:30.000 --> 00:00:32.000\nMiddle\n\n"
            "00:01:00.000 --> 00:01:02.000\nEnding\n"
        )

        with patch.object(web_app, "job_manager", manager), TestClient(web_app.app) as client:
            response = client.post("/api/inference", files={"subtitle_text": (None, subtitle_text)})
            self.assertEqual(response.status_code, 200)
            job_id = response.json()["job_id"]

            events = client.get(f"/api/jobs/{job_id}/events")
            self.assertIn("event: completed", events.text)
            result = client.get(f"/api/jobs/{job_id}/result.json")
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["filename"], "pasted-subtitles.txt")
            self.assertEqual(result.json()["subtitle_count"], 3)

    def test_paste_rejects_text_without_timestamped_cues(self):
        with TestClient(web_app.app) as client:
            response = client.post(
                "/api/inference",
                files={"subtitle_text": (None, "This is plain text without timestamps.")},
            )
        self.assertEqual(response.status_code, 422)
        self.assertIn("時間碼", response.json()["detail"])

    def test_upload_and_paste_inputs_are_mutually_exclusive(self):
        subtitle_file = ("sample.srt", b"1\n00:00:00,000 --> 00:00:02,000\nOpening\n", "text/plain")
        with TestClient(web_app.app) as client:
            response = client.post(
                "/api/inference",
                files={"file": subtitle_file, "subtitle_text": (None, "00:00 Opening")},
            )
        self.assertEqual(response.status_code, 422)
        self.assertIn("一次只能使用一種", response.json()["detail"])

    def test_upload_rejects_unsupported_file_extensions(self):
        with TestClient(web_app.app) as client:
            response = client.post(
                "/api/inference",
                files={"file": ("transcript.doc", b"not a subtitle", "text/plain")},
            )
        self.assertEqual(response.status_code, 415)


if __name__ == "__main__":
    unittest.main()
