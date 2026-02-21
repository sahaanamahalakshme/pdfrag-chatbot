# Unified RAG Knowledge Assistant

A full-stack prototype that provides a **single conversational interface** over:

- Unstructured documents: PDF, DOCX, PPTX, TXT, MD
- Semi-structured content: JSON, XML
- Structured data: CSV + SQLite databases

## Stack

- **Frontend:** Streamlit
- **Backend:** FastAPI
- **LLM:** Groq Chat Completions API

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# add your GROQ_API_KEY in .env
```

## Run

Terminal 1 (backend):
```bash
uvicorn backend.main:app --reload --port 8000
```

Terminal 2 (frontend):
```bash
streamlit run frontend/app.py --server.port 8501
```

Open `http://localhost:8501`.

## API overview

- `POST /ingest` with multipart files to index content.
- `POST /query` with `{ "question": "..." }` to query across all indexed sources.
- `GET /health` for health checks.

## Notes

- CSV files are loaded into an in-memory SQLite database.
- SQLite uploads are attached in read-only mode for querying.
- Retrieval uses TF-IDF chunk matching for simplicity.
- Responses cite source names used for context.
