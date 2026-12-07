"""Persistent pgvector storage used by the deployed API."""

import json
from collections.abc import Iterable
from typing import Optional

from sqlalchemy import inspect, text

from database import engine


def uses_pgvector() -> bool:
    return engine.dialect.name == "postgresql"


def is_ready() -> bool:
    return uses_pgvector() and inspect(engine).has_table("document_chunks")


def _vector_literal(values: Iterable[float]) -> str:
    return "[" + ",".join(f"{float(value):.8g}" for value in values) + "]"


def upsert_chunks(chunks: list[dict]) -> None:
    """Write embedded chunks to Postgres, replacing identical source chunks."""
    if not uses_pgvector():
        raise RuntimeError("DATABASE_URL must point to Postgres to ingest vectors.")

    statement = text(
        """
        insert into document_chunks (collection, content, metadata, source_hash, embedding)
        values (
            :collection,
            :content,
            cast(:metadata as jsonb),
            :source_hash,
            cast(:embedding as extensions.vector)
        )
        on conflict (source_hash) do update set
            collection = excluded.collection,
            content = excluded.content,
            metadata = excluded.metadata,
            embedding = excluded.embedding
        """
    )
    rows = [
        {
            "collection": chunk["collection"],
            "content": chunk["content"],
            "metadata": json.dumps(chunk.get("metadata", {})),
            "source_hash": chunk["source_hash"],
            "embedding": _vector_literal(chunk["embedding"]),
        }
        for chunk in chunks
    ]
    with engine.begin() as connection:
        connection.execute(statement, rows)


def clear_chunks() -> None:
    if not uses_pgvector():
        raise RuntimeError("DATABASE_URL must point to Postgres to clear vectors.")
    with engine.begin() as connection:
        connection.execute(text("delete from document_chunks"))


def search_chunks(
    collection: str,
    embedding: Iterable[float],
    limit: int = 3,
    state: Optional[str] = None,
) -> list[str]:
    if not is_ready():
        return []

    statement = text(
        """
        select content
        from document_chunks
        where collection = :collection
          and (:state is null or metadata ->> 'state' ilike :state)
        order by embedding <=> cast(:embedding as extensions.vector)
        limit :limit
        """
    )
    with engine.connect() as connection:
        rows = connection.execute(
            statement,
            {
                "collection": collection,
                "embedding": _vector_literal(embedding),
                "limit": limit,
                "state": state,
            },
        ).scalars().all()
    return list(rows)
