"""Single-worker inference queue and replayable server-sent events."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from .inference import (
    CHAPTER_SYSTEM_PROMPT,
    map_predictions_to_timestamps,
    sanitize_and_cluster_chapters,
    slice_subtitles_for_inference,
)
from .llama_client import LlamaCppClient


TERMINAL_STATES = {"completed", "failed", "cancelled"}


class CompletionClient(Protocol):
    async def complete(self, system_prompt: str, user_prompt: str) -> str: ...


@dataclass
class InferenceJob:
    job_id: str
    filename: str
    subtitles: list[dict[str, Any]]
    window_size: int
    stride: int
    min_interval: int
    status: str = "queued"
    step: int = 0
    total: int = 0
    message: str = "排入推論佇列"
    result: dict[str, Any] | None = None
    error: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    event_sequence: int = 0
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    created_at: float = field(default_factory=time.time)

    def publish(self, event_type: str, **data: Any) -> None:
        self.event_sequence += 1
        event = {"id": self.event_sequence, "type": event_type, "data": data}
        self.events.append(event)
        if len(self.events) > 2048:
            self.events.pop(0)
        self.changed.set()

    def snapshot(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "filename": self.filename,
            "status": self.status,
            "step": self.step,
            "total": self.total,
            "message": self.message,
            "error": self.error,
            "created_at": self.created_at,
        }


class InferenceJobManager:
    def __init__(self, client: CompletionClient | None = None) -> None:
        self.client = client or LlamaCppClient()
        self.jobs: dict[str, InferenceJob] = {}
        self.active_job_id: str | None = None

    def submit(
        self,
        filename: str,
        subtitles: list[dict[str, Any]],
        window_size: int,
        stride: int,
        min_interval: int,
    ) -> InferenceJob:
        self._prune_finished_jobs()
        if self.active_job_id:
            active = self.jobs.get(self.active_job_id)
            if active and active.status not in TERMINAL_STATES:
                raise RuntimeError("目前已有推論工作執行中，請稍後再試。")

        job = InferenceJob(
            job_id=uuid.uuid4().hex,
            filename=filename,
            subtitles=subtitles,
            window_size=window_size,
            stride=stride,
            min_interval=min_interval,
        )
        self.jobs[job.job_id] = job
        self.active_job_id = job.job_id
        job.task = asyncio.create_task(self._run(job))
        return job

    async def _run(self, job: InferenceJob) -> None:
        try:
            chunks = slice_subtitles_for_inference(job.subtitles, job.window_size, job.stride)
            if not chunks:
                raise ValueError("字幕檔沒有可推論的內容。")

            job.status = "running"
            job.total = len(chunks)
            job.message = "模型推論中"
            job.publish("started", total=job.total, message=job.message)

            predictions = []
            for index, chunk in enumerate(chunks, start=1):
                job.step = index
                job.message = f"推論中：視窗 {index}/{job.total}"
                job.publish("progress", step=index, total=job.total, message=job.message)
                output = await self.client.complete(CHAPTER_SYSTEM_PROMPT, str(chunk["user_prompt"]))
                predictions.extend(
                    map_predictions_to_timestamps(
                        output,
                        job.subtitles,
                        int(chunk["window_offset"]),
                        int(chunk["local_count"]),
                    )
                )

            text, chapters = sanitize_and_cluster_chapters(predictions, job.min_interval)
            job.result = {
                "filename": job.filename,
                "chapters": chapters,
                "text": text,
                "subtitle_count": len(job.subtitles),
            }
            job.status = "completed"
            job.message = "章節產生完成"
            job.publish("completed", result=job.result)
        except asyncio.CancelledError:
            job.status = "cancelled"
            job.message = "推論已中止"
            job.publish("cancelled", message=job.message)
        except Exception as error:  # noqa: BLE001 - surfaced to the browser as a job failure
            job.status = "failed"
            job.error = str(error)
            job.message = "推論失敗"
            job.publish("failed", message=job.message, error=job.error)
        finally:
            job.subtitles.clear()
            if self.active_job_id == job.job_id:
                self.active_job_id = None

    def get(self, job_id: str) -> InferenceJob | None:
        return self.jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job.status in TERMINAL_STATES or not job.task:
            return False
        if job.status == "queued":
            job.status = "cancelled"
            job.message = "推論已中止"
            job.publish("cancelled", message=job.message)
            job.subtitles.clear()
            if self.active_job_id == job_id:
                self.active_job_id = None
        job.task.cancel()
        return True

    def _prune_finished_jobs(self) -> None:
        finished = [job_id for job_id, job in self.jobs.items() if job.status in TERMINAL_STATES]
        for job_id in finished[:-20]:
            self.jobs.pop(job_id, None)
