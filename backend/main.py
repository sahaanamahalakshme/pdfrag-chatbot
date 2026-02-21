from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from backend.services.knowledge_base import KnowledgeBase
from backend.services.rag_engine import RAGEngine

load_dotenv()

app = FastAPI(title="Unified RAG Knowledge Assistant")
kb = KnowledgeBase()
rag = RAGEngine(kb)


class QueryRequest(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    ingested = []
    for uploaded in files:
        content = await uploaded.read()
        if not content:
            continue
        kb.ingest_file(uploaded.filename, content)
        ingested.append(uploaded.filename)

    return {"ingested": ingested, "total": len(ingested)}


@app.post("/query")
def query(payload: QueryRequest) -> dict:
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question is required")

    answer = rag.answer(payload.question)
    return answer
