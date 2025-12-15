# Second Brain AI Companion

Production-ready scaffold for a personal knowledge "second brain" with FastAPI backend, Next.js frontend, FAISS vector search, and OpenAI-compatible LLMs.

## Project Structure
- `backend/` — FastAPI app, HTTP surfaces, dependency wiring.
- `frontend/` — Next.js (App Router) chat UI and API client utilities.
- `ingestion/` — Pipelines for audio/doc ingestion and embedding.
- `rag/` — Retrieval and generation logic (time parsing, LLM client, RAG engine).
- `db/` — Vector index (FAISS) and metadata store abstractions.
- `prompts/` — Prompt templates used across the system.
- `scripts/` — Operational or setup scripts (placeholder).

## Architecture
Event flow: ingestion produces embeddings → `db/vector_store` stores vectors + metadata → `rag/rag_engine` retrieves + builds prompts → `rag/llm_client` calls an OpenAI-compatible API → `backend/main.py` exposes `/query` → `frontend` streams responses to users.

## Tech Stack
- Backend: FastAPI, Pydantic, SQLAlchemy
- Ingestion: pdfplumber, aiohttp, numpy, faiss
- RAG: FAISS similarity search + simple time intent parser
- Frontend: Next.js (App Router), Tailwind-ready UI
- Database: SQLite by default for metadata (extensible to Postgres)

## Setup

### Prerequisites
- Python 3.8+
- Node.js 16+
- OpenAI API key (or compatible LLM provider)

### Backend Setup
1) Create and activate virtual environment:
```bash
python -m venv .venv
.venv/Scripts/activate  # On Windows
# source .venv/bin/activate  # On macOS/Linux
```

2) Install Python dependencies:
```bash
pip install -r requirements.txt
```

3) Configure environment variables:
```bash
cp .env.example .env
# Edit .env and add your API keys
```

4) Run the backend:
```bash
uvicorn backend.main:app --reload --port 8000
```

### Frontend Setup
1) Install Node.js from https://nodejs.org/ (LTS version recommended)

2) Install frontend dependencies:
```bash
cd frontend
npm install
```

3) Create `.env.local` in the frontend folder (copy from root `.env`):
```bash
NEXT_PUBLIC_API_URL=http://localhost:8000
```

4) Run the frontend:
```bash
npm run dev
```

Visit `http://localhost:3000` in your browser.

## Demo Flow
1) Ingest PDFs/Markdown via `DocumentIngestor.ingest`.
2) Ingest audio via `AudioIngestor.ingest`.
3) Ask questions from the chat UI; backend performs RAG and streams answers.

## Trade-offs & Future Work
- Placeholder embedding functions; swap with shared embedding model service.
- Basic prompt + context formatting; add grounding and citations.
- Simple time parser; replace with richer temporal NLP.
- SQLite metadata; migrate to Postgres for multi-user scale.
- Minimal error handling in UI; expand retries and structured errors.

