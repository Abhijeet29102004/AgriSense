"""Build the deployed pgvector knowledge base from tracked source files.

Run locally after applying migrations:
    python ingest_vectors.py --reset
"""

import argparse
import hashlib
from pathlib import Path

import pandas as pd
from langchain.document_loaders import PyPDFLoader
from langchain.embeddings import HuggingFaceEmbeddings

from config import BASE_DIR
from vector_store import clear_chunks, upsert_chunks, uses_pgvector


EMBEDDING_MODEL = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
CHUNK_SIZE = 1_200
CHUNK_OVERLAP = 200
BATCH_SIZE = 32


def split_text(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP
    return chunks


def csv_documents() -> list[tuple[str, str, dict]]:
    documents = []
    for path in sorted((BASE_DIR / "data_csv").glob("*.csv")):
        frame = pd.read_csv(path).fillna("")
        rows = [
            " | ".join(f"{column}: {row[column]}" for column in frame.columns)
            for _, row in frame.iterrows()
        ]
        documents.append(("general", "\n".join(rows), {"source": path.name}))
    return documents


def seed_documents() -> list[tuple[str, str, dict]]:
    documents = []
    for path in sorted((BASE_DIR / "data_pdf").glob("*.pdf")):
        pages = PyPDFLoader(str(path)).load()
        documents.append(
            ("seeds", "\n".join(page.page_content for page in pages), {"source": path.name})
        )
    for path in sorted((BASE_DIR / "data_pdf").glob("*.csv")):
        frame = pd.read_csv(path).fillna("")
        rows = [
            " | ".join(f"{column}: {row[column]}" for column in frame.columns)
            for _, row in frame.iterrows()
        ]
        documents.append(("seeds", "\n".join(rows), {"source": path.name}))
    return documents


def state_documents() -> list[tuple[str, str, dict]]:
    documents = []
    for path in sorted((BASE_DIR / "data_states").glob("*.txt")):
        documents.append(
            (
                "states",
                path.read_text(encoding="utf-8"),
                {"source": path.name, "state": path.stem},
            )
        )
    return documents


def build_chunks() -> list[dict]:
    chunks = []
    for collection, document, metadata in (
        csv_documents() + seed_documents() + state_documents()
    ):
        for index, content in enumerate(split_text(document)):
            source_hash = hashlib.sha256(
                f"{collection}|{metadata['source']}|{index}|{content}".encode("utf-8")
            ).hexdigest()
            chunks.append(
                {
                    "collection": collection,
                    "content": content,
                    "metadata": metadata,
                    "source_hash": source_hash,
                }
            )
    return chunks


def ingest(reset: bool) -> None:
    if not uses_pgvector():
        raise RuntimeError("Set DATABASE_URL to your Supabase Postgres connection first.")
    if reset:
        clear_chunks()

    chunks = build_chunks()
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        embeddings = EMBEDDING_MODEL.embed_documents(
            [chunk["content"] for chunk in batch]
        )
        for chunk, embedding in zip(batch, embeddings):
            chunk["embedding"] = embedding
        upsert_chunks(batch)
        print(f"Ingested {min(start + len(batch), len(chunks))}/{len(chunks)} chunks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reset", action="store_true", help="replace all existing document chunks"
    )
    ingest(reset=parser.parse_args().reset)
