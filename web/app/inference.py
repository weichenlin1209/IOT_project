"""Copied, Qt-free subtitle and chapter post-processing for the web service."""

from __future__ import annotations

import bisect
import html
import re
import unicodedata


CHAPTER_SYSTEM_PROMPT = (
    "You are an expert video editor. Analyze the subtitle lines and identify where new chapters begin "
    "by outputting their local line index and a concise, specific title. Do not repeat the same or a near-identical "
    "title in consecutive chapter entries; keep continuous discussion of the same subtopic in one chapter, and use "
    "more specific wording when the topic changes. If no new chapter starts in this segment, output None."
)


def timestamp_to_seconds(value: str) -> float:
    if not value:
        return 0.0
    seconds = 0.0
    for index, part in enumerate(reversed(value.strip().replace(",", ".").split(":"))):
        try:
            seconds += float(part) * (60**index)
        except ValueError:
            continue
    return seconds


def seconds_to_timestamp(seconds: float, force_hours: bool = False) -> str:
    total = max(0, int(round(seconds)))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0 or force_hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def clean_subtitle_text(text: str, filter_noise: bool = True) -> str:
    cleaned = html.unescape(str(text))
    cleaned = re.sub(r"</?[a-zA-Z][^>]*>|<\d{1,2}:\d{2}[^>]*>", "", cleaned)
    cleaned = cleaned.replace("\u200b", "").replace("\ufeff", "").replace("\u00a0", " ").replace("\n", " ")
    if filter_noise:
        cleaned = re.sub(r"\[.*?\]", "", cleaned).replace("♪", "")
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_raw_subtitles_text(raw_text: str) -> list[dict[str, float | str]]:
    """Parse SRT, WebVTT, and timestamped plain-text subtitle files."""
    parsed: list[dict[str, float | str]] = []
    lines = str(raw_text or "").lstrip("\ufeff").splitlines()
    time_pattern = re.compile(r"((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d+)?)(?:\s*-->\s*|\s+)?")
    current_start = -1.0
    current_text: list[str] = []

    def flush_cue() -> None:
        if current_start >= 0 and current_text:
            text = clean_subtitle_text(" ".join(current_text), filter_noise=True)
            if text and (not parsed or text != parsed[-1]["text"]):
                parsed.append({"start": current_start, "duration": 0.0, "text": text})

    for raw_line in lines:
        line = raw_line.strip()
        if (
            not line
            or line.isdigit()
            or line in ("WEBVTT", "NOTE", "STYLE")
            or line.startswith(("WEBVTT ", "Kind:", "Language:", "NOTE ", "STYLE "))
        ):
            continue

        match = time_pattern.search(line)
        if match and (match.start() == 0 or "-->" in line):
            flush_cue()
            current_text = []
            current_start = timestamp_to_seconds(match.group(1))
            if "-->" not in line:
                remainder = line[match.end() :].strip()
                if remainder and not re.fullmatch(r"(?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d+)?", remainder):
                    current_text.append(remainder)
        elif current_start >= 0:
            current_text.append(line)

    flush_cue()
    return parsed


def slice_subtitles_for_inference(
    subtitles: list[dict[str, float | str]], window_size: int = 60, stride: int = 15
) -> list[dict[str, int | str]]:
    if window_size < 1 or stride < 0 or stride >= window_size:
        raise ValueError("window_size must be positive and stride must be smaller than window_size")
    chunks = []
    step = max(1, window_size - stride)
    for start in range(0, len(subtitles), step):
        end = min(start + window_size, len(subtitles))
        prompt = "\n".join(f"[{i}] {sub['text']}" for i, sub in enumerate(subtitles[start:end]))
        chunks.append({"window_offset": start, "local_count": end - start, "user_prompt": prompt})
        if end >= len(subtitles):
            break
    return chunks


def map_predictions_to_timestamps(
    predictions_text: str,
    subtitles: list[dict[str, float | str]],
    window_offset: int,
    local_count: int | None = None,
) -> list[dict[str, float | str | int]]:
    results = []
    pattern = re.compile(r"\[(\d+)\]\s*(.+)")
    for line in predictions_text.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        local_index = int(match.group(1))
        if local_count is not None and not 0 <= local_index < local_count:
            continue
        title = re.sub(r"^[\s\"'#]+|[\s\"'#]+$", "", match.group(2).strip()).strip()
        global_index = window_offset + local_index
        if title and 0 <= global_index < len(subtitles):
            results.append(
                {"start_time": float(subtitles[global_index]["start"]), "title": title, "global_idx": global_index}
            )
    return results


def _normalize_chapter_title(title: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(title or "")).casefold()
    return re.sub(r"[\W_]+", "", normalized, flags=re.UNICODE)


def sanitize_and_cluster_chapters(
    predicted_chapters: list[dict[str, float | str | int]], min_interval: int = 10
) -> tuple[str, list[dict[str, float | str | int]]]:
    if not predicted_chapters:
        chapters = [{"start_time": 0.0, "title": "Introduction"}]
        return "00:00 - Introduction", chapters

    predicted_chapters.sort(key=lambda chapter: float(chapter["start_time"]))
    if float(predicted_chapters[0]["start_time"]) < min_interval:
        predicted_chapters[0]["start_time"] = 0.0
    else:
        predicted_chapters.insert(0, {"start_time": 0.0, "title": "Introduction"})

    clusters: list[dict[str, float | str | int]] = []
    for chapter in predicted_chapters:
        if not clusters:
            clusters.append(chapter)
            continue
        if _normalize_chapter_title(str(chapter.get("title", ""))) == _normalize_chapter_title(
            str(clusters[-1].get("title", ""))
        ):
            continue
        if float(chapter["start_time"]) - float(clusters[-1]["start_time"]) < min_interval:
            if len(str(chapter.get("title", ""))) > len(str(clusters[-1].get("title", ""))):
                clusters[-1]["title"] = chapter["title"]
        else:
            clusters.append(chapter)

    text = "\n".join(
        f"{seconds_to_timestamp(float(chapter['start_time']))} - {chapter['title']}" for chapter in clusters
    )
    return text, clusters
