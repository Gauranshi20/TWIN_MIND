"""
Reusable document ingestion for PDF and Markdown sources.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pdfplumber

from db.vector_store import VectorStore

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@dataclass
class DocumentIngestResult:
    chunks: List[str]
    metadata: List[Dict[str, Any]]


class DocumentIngestor:
    """
    Extracts text from PDFs or Markdown, cleans it, chunks, embeds, and persists.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
    ) -> None:
        self.vector_store = vector_store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    async def ingest(self, path: str, user_id: Optional[str] = None) -> DocumentIngestResult:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        raw_text = await self._extract_text(file_path)
        cleaned = self._clean_text(raw_text)
        chunks = self._chunk_text(cleaned)
        embeddings = await self._embed_chunks(chunks)
        metadata = self._build_metadata(
            chunks,
            user_id=user_id,
            source_type=file_path.suffix.lower(),
            source_name=file_path.name,
        )
        await self.vector_store.add_embeddings(embeddings=embeddings, metadata=metadata)
        return DocumentIngestResult(chunks=chunks, metadata=metadata)

    async def _extract_text(self, path: Path) -> str:
        if path.suffix.lower() == ".pdf":
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, self._extract_pdf, path)
        if path.suffix.lower() in {".md", ".markdown"}:
            return path.read_text(encoding="utf-8")
        raise ValueError("Unsupported document type. Use PDF or Markdown.")

    def _extract_pdf(self, path: Path) -> str:
        with pdfplumber.open(path) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        return "\n".join(pages)

    def _clean_text(self, text: str) -> str:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return " ".join(lines)

    def _chunk_text(self, text: str) -> List[str]:
        words = text.split()
        chunks: List[str] = []
        start = 0
        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            chunks.append(" ".join(words[start:end]))
            start = end - self.chunk_overlap
            if start < 0:
                start = 0
        return [c for c in chunks if c.strip()]

    async def _embed_chunks(self, chunks: List[str]) -> np.ndarray:
        loop = asyncio.get_running_loop()

        def fake_embed() -> np.ndarray:
            return np.array([[hash(chunk) % 1000 for _ in range(384)] for chunk in chunks], dtype="float32")

        return await loop.run_in_executor(None, fake_embed)

    def _build_metadata(
        self,
        chunks: List[str],
        user_id: Optional[str],
        source_type: str,
        source_name: str,
    ) -> List[Dict[str, Any]]:
        now = datetime.utcnow().isoformat()
        return [
            {
                "chunk_id": idx,
                "user_id": user_id,
                "source_type": source_type,
                "source_name": source_name,
                "created_at": now,
            }
            for idx, _ in enumerate(chunks)
        ]

