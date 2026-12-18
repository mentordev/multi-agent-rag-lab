"""pgvector vector store adapter (Phase 2).

Needs a reachable PostgreSQL server with the vector extension.
Connection string comes from PGVECTOR_DSN or DATABASE_URL.
"""

import json
import os
import uuid

from components.interfaces import VectorStore


class PgVectorStore(VectorStore):
    def __init__(self, collection_name: str = "rag", dsn: str | None = None, persist_path: str | None = None):
        import psycopg

        self.dsn = dsn or os.environ.get("PGVECTOR_DSN") or os.environ.get("DATABASE_URL")
        if not self.dsn:
            raise RuntimeError(
                "pgvector requires PGVECTOR_DSN or DATABASE_URL. "
                "Run PostgreSQL with the pgvector extension (see README Docker notes)."
            )
        self.collection_name = collection_name
        self.conn = psycopg.connect(self.dsn)
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                "CREATE TABLE IF NOT EXISTS rag_chunks ("
                "id text PRIMARY KEY, collection text, source text, "
                "chunk_text text, metadata jsonb, embedding vector)"
            )
        self.conn.commit()

    @staticmethod
    def _vec_literal(vector) -> str:
        return "[" + ",".join(str(float(x)) for x in vector) + "]"

    def add(self, chunks: list[dict], vectors: list[list[float]]) -> None:
        import psycopg

        rows = [
            (
                uuid.uuid4().hex, self.collection_name,
                chunk.get("metadata", {}).get("source", ""),
                chunk.get("text", ""),
                psycopg.types.json.Jsonb(chunk.get("metadata", {})),
                self._vec_literal(vector),
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        with self.conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO rag_chunks (id, collection, source, chunk_text, metadata, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s::vector)",
                rows,
            )
        self.conn.commit()

    def search(self, vector: list[float], k: int) -> list[dict]:
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT chunk_text, metadata, embedding <=> %s::vector AS dist "
                "FROM rag_chunks WHERE collection = %s ORDER BY dist LIMIT %s",
                (self._vec_literal(vector), self.collection_name, k),
            )
            rows = cur.fetchall()
        return [
            {"text": row[0], "metadata": row[1] or {}, "distance": float(row[2])}
            for row in rows
        ]

    def delete(self, source: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                "DELETE FROM rag_chunks WHERE collection = %s AND source = %s",
                (self.collection_name, source),
            )
        self.conn.commit()

    def close(self):
        self.conn.close()
