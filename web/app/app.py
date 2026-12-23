"""FastAPI interface for uploading subtitles and generating YouTube chapters."""

from __future__ import annotations

import json
from pathlib import Path
import asyncio

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .inference import parse_raw_subtitles_text
from .jobs import InferenceJobManager, TERMINAL_STATES
from .llama_client import LlamaCppClient


APP_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_SUFFIXES = {".srt", ".vtt", ".txt"}

app = FastAPI(title="YouTube Chapter Generator", version="1.0.0")
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
llama_client = LlamaCppClient()
job_manager = InferenceJobManager(llama_client)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(APP_DIR / "templates" / "index.html")


@app.get("/health")
async def health() -> JSONResponse:
    llama_ready = await llama_client.health()
    return JSONResponse(
        {"web": "ok", "llama": "ok" if llama_ready else "unavailable"},
        status_code=200 if llama_ready else 503,
    )


@app.post("/api/inference")
async def start_inference(
    file: UploadFile | None = File(default=None),
    subtitle_text: str | None = Form(default=None),
    window_size: int = Form(default=60),
    stride: int = Form(default=15),
    min_interval: int = Form(default=10),
) -> dict:
    if not 20 <= window_size <= 200:
        raise HTTPException(status_code=422, detail="視窗大小必須介於 20 到 200 行。")
    if not 0 <= stride < window_size:
        raise HTTPException(status_code=422, detail="重疊步長必須小於視窗大小。")
    if not 5 <= min_interval <= 60:
        raise HTTPException(status_code=422, detail="章節最小間隔必須介於 5 到 60 秒。")

    pasted_text = subtitle_text or ""
    has_pasted_text = bool(pasted_text.strip())
    if file is not None and has_pasted_text:
        await file.close()
        raise HTTPException(status_code=422, detail="請選擇字幕檔或貼上文字，一次只能使用一種輸入方式。")
    if file is None and not has_pasted_text:
        raise HTTPException(status_code=422, detail="請選擇字幕檔或貼上字幕文字。")

    if file is not None:
        filename = Path(file.filename or "subtitle.srt").name
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            await file.close()
            raise HTTPException(status_code=415, detail="只接受 .srt、.vtt 或含時間碼的 .txt 字幕檔。")

        content = await file.read(MAX_UPLOAD_BYTES + 1)
        await file.close()
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="字幕檔大小不可超過 10 MiB。")
        if not content:
            raise HTTPException(status_code=422, detail="字幕檔是空的。")

        text = None
        for encoding in ("utf-8-sig", "utf-8", "cp950"):
            try:
                text = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise HTTPException(status_code=422, detail="無法辨識字幕檔編碼，請使用 UTF-8 或 Big5。")
    else:
        filename = "pasted-subtitles.txt"
        if len(pasted_text.encode("utf-8")) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="貼上的字幕文字不可超過 10 MiB。")
        text = pasted_text

    subtitles = parse_raw_subtitles_text(text)
    if not subtitles:
        raise HTTPException(
            status_code=422,
            detail="找不到有效字幕時間碼；請提供 SRT、WebVTT 或含時間碼的文字。",
        )

    try:
        job = job_manager.submit(filename, subtitles, window_size, stride, min_interval)
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return {"job_id": job.job_id, "status": job.status, "subtitle_count": len(subtitles)}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict:
    job = job_manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="找不到此推論工作。")
    return job.snapshot()


@app.get("/api/jobs/{job_id}/events")
async def stream_job_events(job_id: str, request: Request) -> StreamingResponse:
    job = job_manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="找不到此推論工作。")

    try:
        cursor = max(0, int(request.headers.get("last-event-id", "0")))
    except ValueError:
        cursor = 0

    async def event_stream():
        nonlocal cursor
        while True:
            job.changed.clear()
            pending = [event for event in job.events if event["id"] > cursor]
            for event in pending:
                cursor = event["id"]
                payload = json.dumps(event["data"], ensure_ascii=False)
                yield f"id: {cursor}\nevent: {event['type']}\ndata: {payload}\n\n"
            if job.status in TERMINAL_STATES and cursor >= job.event_sequence:
                return
            try:
                await asyncio.wait_for(job.changed.wait(), timeout=15)
            except TimeoutError:
                yield ": keep-alive\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict:
    job = job_manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="找不到此推論工作。")
    if not job_manager.cancel(job_id):
        raise HTTPException(status_code=409, detail="此工作已結束，無法中止。")
    return {"job_id": job_id, "status": "cancelling"}


@app.get("/api/jobs/{job_id}/result.json")
async def download_json(job_id: str) -> Response:
    result = _completed_result(job_id)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    return Response(
        payload,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="youtube-chapters.json"'},
    )


@app.get("/api/jobs/{job_id}/result.txt")
async def download_text(job_id: str) -> Response:
    result = _completed_result(job_id)
    text = str(result["text"])
    return Response(
        text,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="youtube-chapters.txt"'},
    )


def _completed_result(job_id: str) -> dict:
    job = job_manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="找不到此推論工作。")
    if job.status != "completed" or not job.result:
        raise HTTPException(status_code=409, detail="推論尚未完成。")
    return job.result
