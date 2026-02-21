from __future__ import annotations

import io
import json
import re
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
from docx import Document
from pypdf import PdfReader
from pptx import Presentation
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    source: str
    content: str


class KnowledgeBase:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = None
        self.sqlite_conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.sqlite_conn.row_factory = sqlite3.Row

    def ingest_file(self, filename: str, content: bytes) -> None:
        suffix = Path(filename).suffix.lower()
        if suffix in {".txt", ".md"}:
            self._add_text_chunks(filename, content.decode("utf-8", errors="ignore"))
        elif suffix == ".pdf":
            self._add_text_chunks(filename, self._extract_pdf(content))
        elif suffix == ".docx":
            self._add_text_chunks(filename, self._extract_docx(content))
        elif suffix == ".pptx":
            self._add_text_chunks(filename, self._extract_pptx(content))
        elif suffix == ".json":
            self._add_text_chunks(filename, self._extract_json(content))
        elif suffix == ".xml":
            self._add_text_chunks(filename, self._extract_xml(content))
        elif suffix == ".csv":
            self._ingest_csv(filename, content)
        elif suffix in {".db", ".sqlite", ".sqlite3"}:
            self._ingest_sqlite(filename, content)
        else:
            self._add_text_chunks(filename, content.decode("utf-8", errors="ignore"))

        if self.chunks:
            corpus = [c.content for c in self.chunks]
            self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, top_k: int = 5) -> list[Chunk]:
        if not self.chunks or self.matrix is None:
            return []
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix)[0]
        best_idx = scores.argsort()[::-1][:top_k]
        return [self.chunks[i] for i in best_idx if scores[i] > 0]

    def schema_overview(self) -> str:
        rows = self.sqlite_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        if not rows:
            return "No structured tables available."

        parts = []
        for row in rows:
            table = row[0]
            cols = self.sqlite_conn.execute(f"PRAGMA table_info('{table}')").fetchall()
            column_defs = ", ".join(f"{c[1]} ({c[2]})" for c in cols)
            parts.append(f"- {table}: {column_defs}")
        return "\n".join(parts)

    def run_sql(self, sql: str) -> list[dict]:
        statement = sql.strip().lower()
        if not statement.startswith("select"):
            raise ValueError("Only SELECT queries are allowed.")
        rows = self.sqlite_conn.execute(sql).fetchall()
        return [dict(r) for r in rows[:100]]

    def _add_text_chunks(self, source: str, text: str, chunk_size: int = 800) -> None:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return
        for i in range(0, len(cleaned), chunk_size):
            self.chunks.append(Chunk(source=source, content=cleaned[i : i + chunk_size]))

    def _extract_pdf(self, content: bytes) -> str:
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    def _extract_docx(self, content: bytes) -> str:
        doc = Document(io.BytesIO(content))
        return "\n".join(p.text for p in doc.paragraphs)

    def _extract_pptx(self, content: bytes) -> str:
        prs = Presentation(io.BytesIO(content))
        lines = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    lines.append(shape.text)
        return "\n".join(lines)

    def _extract_json(self, content: bytes) -> str:
        data = json.loads(content.decode("utf-8", errors="ignore"))
        return json.dumps(data, indent=2)

    def _extract_xml(self, content: bytes) -> str:
        root = ET.fromstring(content.decode("utf-8", errors="ignore"))
        return ET.tostring(root, encoding="unicode")

    def _ingest_csv(self, filename: str, content: bytes) -> None:
        table = self._safe_table_name(Path(filename).stem)
        df = pd.read_csv(io.BytesIO(content))
        df.to_sql(table, self.sqlite_conn, if_exists="replace", index=False)
        self._add_text_chunks(filename, df.head(20).to_csv(index=False))

    def _ingest_sqlite(self, filename: str, content: bytes) -> None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".db") as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        source_conn = sqlite3.connect(tmp_path)
        tables = source_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()

        for (table_name,) in tables:
            table = self._safe_table_name(f"{Path(filename).stem}_{table_name}")
            df = pd.read_sql_query(f"SELECT * FROM '{table_name}'", source_conn)
            df.to_sql(table, self.sqlite_conn, if_exists="replace", index=False)
            self._add_text_chunks(filename, f"Imported table: {table} with {len(df)} rows")

        source_conn.close()

    @staticmethod
    def _safe_table_name(name: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", name)
        return cleaned.lower()
