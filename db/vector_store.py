"""
FAISS-based vector store abstraction for embeddings and metadata.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np


class VectorStore:
    def __init__(self, index_path: str, dimension: int = 384) -> None:
        self.index_path = Path(index_path)
        self.dimension = dimension
        self.index = self._load_or_create_index()
        self.metadata: List[Dict[str, Any]] = self._load_metadata()

    def _load_or_create_index(self) -> faiss.IndexFlatIP:
        if self.index_path.exists():
            return faiss.read_index(str(self.index_path))
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        return faiss.IndexFlatIP(self.dimension)

    def _load_metadata(self) -> List[Dict[str, Any]]:
        meta_path = self.index_path.with_suffix(".meta.json")
        if meta_path.exists():
            return json.loads(meta_path.read_text())
        return []

    def _persist(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        meta_path = self.index_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(self.metadata, indent=2))

    async def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension mismatch. Expected {self.dimension}")
        self.index.add(embeddings)
        self.metadata.extend(metadata)
        self._persist()

    async def similarity_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        if query_embedding.shape[-1] != self.dimension:
            raise ValueError(f"Query embedding dimension mismatch. Expected {self.dimension}")

        scores, indices = self.index.search(query_embedding.reshape(1, -1), top_k)
        results: List[Tuple[Dict[str, Any], float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            if metadata_filter and not self._metadata_matches(meta, metadata_filter):
                continue
            results.append((meta, float(score)))
        return results

    def _metadata_matches(self, meta: Dict[str, Any], filt: Dict[str, Any]) -> bool:
        return all(meta.get(k) == v for k, v in filt.items())

