import asyncio
import unittest

from app.jobs import InferenceJobManager


class FakeLlamaClient:
    async def complete(self, system_prompt, user_prompt):
        return "[0] Introduction\n[2] Main topic"


class InferenceJobManagerTests(unittest.TestCase):
    def test_job_runs_chunks_and_returns_chapters(self):
        async def run_job():
            manager = InferenceJobManager(FakeLlamaClient())
            subtitles = [{"start": float(index * 30), "text": f"line {index}"} for index in range(5)]
            job = manager.submit("sample.srt", subtitles, window_size=60, stride=15, min_interval=10)
            assert job.task is not None
            await job.task
            return job

        job = asyncio.run(run_job())

        self.assertEqual(job.status, "completed")
        self.assertEqual(job.total, 1)
        assert job.result is not None
        self.assertEqual(job.result["text"], "00:00 - Introduction\n01:00 - Main topic")
        self.assertEqual(job.subtitles, [])
        self.assertEqual(job.events[-1]["type"], "completed")

    def test_only_one_active_inference_job_is_allowed(self):
        async def create_jobs():
            manager = InferenceJobManager(FakeLlamaClient())
            subtitles = [{"start": 0.0, "text": "line"}]
            first = manager.submit("first.srt", subtitles, 20, 0, 10)
            with self.assertRaises(RuntimeError):
                manager.submit("second.srt", subtitles, 20, 0, 10)
            assert first.task is not None
            await first.task

        asyncio.run(create_jobs())


if __name__ == "__main__":
    unittest.main()
