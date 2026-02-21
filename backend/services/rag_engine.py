from __future__ import annotations

import json
import os

from groq import Groq

from backend.services.knowledge_base import KnowledgeBase


class RAGEngine:
    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY")) if os.getenv("GROQ_API_KEY") else None
        self.model = os.getenv("GROQ_MODEL", "mixtral-8x7b-32768")

    def answer(self, question: str) -> dict:
        context_chunks = self.kb.search(question, top_k=5)
        context_text = "\n\n".join(f"[{c.source}] {c.content}" for c in context_chunks)
        schema = self.kb.schema_overview()

        sql_results = []
        sql_used = None
        if "No structured tables available" not in schema:
            sql_used = self._generate_sql(question, schema)
            if sql_used:
                try:
                    sql_results = self.kb.run_sql(sql_used)
                except Exception:
                    sql_results = []

        answer_text = self._compose_answer(question, context_text, schema, sql_results)
        return {
            "answer": answer_text,
            "sources": sorted({c.source for c in context_chunks}),
            "sql_query": sql_used,
            "sql_rows": sql_results[:10],
        }

    def _generate_sql(self, question: str, schema: str) -> str | None:
        if not self.client:
            return None

        prompt = (
            "You generate a single SQLite SELECT query for the user question. "
            "Use only listed tables/columns. Return only SQL with no markdown.\n\n"
            f"Schema:\n{schema}\n\nQuestion: {question}"
        )
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        sql = response.choices[0].message.content.strip().strip("`")
        if not sql.lower().startswith("select"):
            return None
        return sql

    def _compose_answer(self, question: str, context: str, schema: str, sql_rows: list[dict]) -> str:
        if not self.client:
            fallback = "Groq API key not configured.\n\n"
            if context:
                fallback += f"Retrieved context:\n{context[:1200]}"
            if sql_rows:
                fallback += f"\n\nStructured rows:\n{json.dumps(sql_rows[:5], indent=2)}"
            return fallback

        prompt = (
            "You are a unified knowledge assistant. Answer using provided context and SQL rows. "
            "If information is missing, say so clearly.\n\n"
            f"Question: {question}\n\n"
            f"Retrieved text context:\n{context or 'None'}\n\n"
            f"Structured schema:\n{schema}\n\n"
            f"Structured rows:\n{json.dumps(sql_rows[:10], indent=2)}"
        )
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content.strip()
