"""
Provider-agnostic LLM client wrapper.
"""

import os
from typing import AsyncGenerator, Optional

import aiohttp


class LLMClient:
    def __init__(self, api_key: str, api_base: Optional[str] = None, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.api_base = api_base or os.getenv("LLM_API_BASE", "https://api.openai.com/v1/chat/completions")
        self.model = model

    async def complete(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                self.api_base,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
            ) as resp:
                resp.raise_for_status()
                data = await resp.json()
                return data["choices"][0]["message"]["content"]

    async def stream(self, prompt: str) -> AsyncGenerator[str, None]:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                self.api_base,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.content:
                    chunk = line.decode().strip()
                    if chunk:
                        yield chunk

