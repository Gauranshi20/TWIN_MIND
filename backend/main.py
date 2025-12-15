import os
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag.rag_engine import RAGEngine
from rag.time_parser import TimeParser
from rag.llm_client import LLMClient
from db.vector_store import VectorStore
from db.metadata_store import MetadataStore


class QueryRequest(BaseModel):
    query: str
    user_id: Optional[str] = None
    limit: int = 5


class QueryResponse(BaseModel):
    answer: str
    context: list[Dict[str, Any]]


def get_vector_store() -> VectorStore:
    return VectorStore(index_path=os.getenv("VECTOR_INDEX_PATH", "data/faiss/index"))


def get_metadata_store() -> MetadataStore:
    return MetadataStore(database_url=os.getenv("METADATA_DB_URL", "sqlite:///data/metadata.db"))


def get_llm_client() -> LLMClient:
    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        raise RuntimeError("LLM_API_KEY environment variable is required")
    return LLMClient(api_key=api_key, api_base=os.getenv("LLM_API_BASE"))


def get_rag_engine(
    vector_store: VectorStore = Depends(get_vector_store),
    metadata_store: MetadataStore = Depends(get_metadata_store),
    llm_client: LLMClient = Depends(get_llm_client),
) -> RAGEngine:
    return RAGEngine(
        vector_store=vector_store,
        metadata_store=metadata_store,
        llm_client=llm_client,
        time_parser=TimeParser(),
    )


def create_app() -> FastAPI:
    """
    Build and configure the FastAPI application for the Second Brain AI system.
    """
    app = FastAPI(title="Second Brain AI", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[os.getenv("FRONTEND_ORIGIN", "*")],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.post("/query", response_model=QueryResponse)
    async def query(
        payload: QueryRequest,
        rag_engine: RAGEngine = Depends(get_rag_engine),
    ) -> QueryResponse:
        try:
            result = await rag_engine.answer_query(
                query=payload.query, user_id=payload.user_id, limit=payload.limit
            )
            return QueryResponse(answer=result.answer, context=result.context)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


app = create_app()

