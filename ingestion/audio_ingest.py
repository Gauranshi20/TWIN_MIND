"""
Asynchronous audio ingestion pipeline for mp3/m4a inputs.
"""

import asyncio
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp
import numpy as np

from db.vector_store import VectorStore

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@dataclass
class AudioIngestResult:
    text: str
    chunks: List[str]
    metadata: List[Dict[str, Any]]


class AudioIngestor:
    """
    Async-friendly audio ingestion leveraging a Whisper-compatible API.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        whisper_api_url: str,
        whisper_api_key: Optional[str] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ) -> None:
        self.vector_store = vector_store
        self.whisper_api_url = whisper_api_url
        self.whisper_api_key = whisper_api_key or os.getenv("WHISPER_API_KEY")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    async def ingest(self, audio_path: str, user_id: Optional[str] = None) -> AudioIngestResult:
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        transcription = await self._transcribe(path)
        cleaned = self._clean_text(transcription)
        chunks = self._chunk_text(cleaned)
        embeddings = await self._embed_chunks(chunks)
        metadata = self._build_metadata(chunks, user_id=user_id, source_name=path.name)
        await self.vector_store.add_embeddings(embeddings=embeddings, metadata=metadata)
        return AudioIngestResult(text=cleaned, chunks=chunks, metadata=metadata)

    async def _transcribe(self, path: Path) -> str:
        headers = {"Authorization": f"Bearer {self.whisper_api_key}"} if self.whisper_api_key else {}
        data = aiohttp.FormData()
        data.add_field("file", path.read_bytes(), filename=path.name)
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(self.whisper_api_url, headers=headers, data=data) as resp:
                    resp.raise_for_status()
                    payload = await resp.json()
                    return payload.get("text", "")
        except Exception as exc:
            logger.exception("Transcription failed")
            raise RuntimeError(f"Transcription failed: {exc}") from exc

    def _clean_text(self, text: str) -> str:
        return " ".join(text.replace("\n", " ").split())

    def _chunk_text(self, text: str) -> List[str]:
        words = text.split()
        chunks: List[str] = []
        start = 0
        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            start = end - self.chunk_overlap
            if start < 0:
                start = 0
        return [c for c in chunks if c.strip()]

    async def _embed_chunks(self, chunks: List[str]) -> np.ndarray:
        loop = asyncio.get_running_loop()
        # Placeholder deterministic embedding for scaffold; replace with real model.
        def fake_embed() -> np.ndarray:
            return np.array([[hash(chunk) % 1000 for _ in range(384)] for chunk in chunks], dtype="float32")

        return await loop.run_in_executor(None, fake_embed)

    def _build_metadata(self, chunks: List[str], user_id: Optional[str], source_name: str) -> List[Dict[str, Any]]:
        return [
            {
                "user_id": user_id,
                "source_type": "audio",
                "source_name": source_name,
                "chunk_id": idx,
            }
            for idx, _ in enumerate(chunks)
        ]

