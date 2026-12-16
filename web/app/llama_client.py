"""Async client for the OpenAI-compatible llama.cpp server API."""

from __future__ import annotations

import os
from urllib.parse import urlsplit

import httpx


class LlamaCppClient:
    def __init__(self, base_url: str | None = None, timeout_seconds: float = 900) -> None:
        self.base_url = (base_url or os.getenv("LLAMA_API_URL", "http://llama:8081/v1/chat/completions")).rstrip("/")
        self.timeout = httpx.Timeout(timeout_seconds, connect=15.0)

    async def health(self) -> bool:
        parts = urlsplit(self.base_url)
        health_url = f"{parts.scheme}://{parts.netloc}/health"
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                response = await client.get(health_url)
            return response.is_success
        except httpx.HTTPError:
            return False

    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": "chapter-model",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "max_tokens": 256,
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self.base_url, json=payload)
        response.raise_for_status()
        result = response.json()
        try:
            return str(result["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("llama.cpp returned an unexpected completion response") from error
