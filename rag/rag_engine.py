"""
Retrieval-Augmented Generation engine with clear retrieval/generation separation.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from db.vector_store import VectorStore
from db.metadata_store import MetadataStore
from rag.llm_client import LLMClient
from rag.time_parser import TimeParser


@dataclass
class RAGResult:
    answer: str
    context: List[Dict[str, Any]]


class RAGEngine:
    def __init__(
        self,
        vector_store: VectorStore,
        metadata_store: MetadataStore,
        llm_client: LLMClient,
        time_parser: TimeParser,
    ) -> None:
        self.vector_store = vector_store
        self.metadata_store = metadata_store
        self.llm_client = llm_client
        self.time_parser = time_parser

    async def answer_query(self, query: str, user_id: Optional[str], limit: int = 5) -> RAGResult:
        time_filter = self._maybe_parse_time(query)
        query_embedding = self._embed_query(query)
        metadata_filter = {"user_id": user_id} if user_id else None
        retrieved = await self.vector_store.similarity_search(
            query_embedding=query_embedding, top_k=limit, metadata_filter=metadata_filter
        )
        context = self._rank_and_truncate(retrieved, limit)
        prompt = self._build_prompt(query, context, time_filter)
        answer = await self.llm_client.complete(prompt)
        return RAGResult(answer=answer, context=context)

    def _maybe_parse_time(self, query: str) -> Optional[Dict[str, Any]]:
        try:
            start, end = self.time_parser.parse(query)
            return {"start": start.isoformat(), "end": end.isoformat()}
        except ValueError:
            return None

    def _embed_query(self, query: str) -> np.ndarray:
        # Deterministic placeholder; replace with shared embedding model.
        vec = np.array([hash(query) % 1000 for _ in range(self.vector_store.dimension)], dtype="float32")
        return vec

    def _rank_and_truncate(
        self, results: List[Any], limit: int
    ) -> List[Dict[str, Any]]:
        sorted_results = sorted(results, key=lambda x: x[1], reverse=True)[:limit]
        return [
            {**meta, "score": score}
            for meta, score in sorted_results
        ]

    def _build_prompt(self, query: str, context: List[Dict[str, Any]], time_filter: Optional[Dict[str, Any]]) -> str:
        context_str = "\n".join([f"- ({c.get('score', 0):.3f}) {c.get('source_name')}: {c.get('chunk_id')}" for c in context])
        time_str = f"\nTime filter: {time_filter['start']} to {time_filter['end']}" if time_filter else ""
        return (
            "You are a personal knowledge assistant. "
            "Answer only with the provided context. "
            "If information is missing, say so.\n"
            f"Query: {query}\nContext:\n{context_str}{time_str}\nAnswer:"
        )

