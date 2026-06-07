"""Ingest a PDF into the local Qdrant RAG store.

Example:
    python ingest_pdf.py /downloads/space2016_MPP_finalSubmission.pdf \
        --collection "2016-Breaking Cryptographic Implementations Using Deep Learning"
"""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Iterable

import fitz
from qdrant_client.models import Distance, PointStruct, VectorParams

from config.settings import EMBED_MODEL, QDRANT_PATH
from rag.client import get_embeddings, get_qdrant_client


DEFAULT_CHUNK_SIZE = 1_200
DEFAULT_OVERLAP = 200


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    doc = fitz.open(pdf_path)
    pages: list[tuple[int, str]] = []

    for page_number, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append((page_number, text))

    return pages


def chunk_text(text: str, chunk_size: int, overlap: int) -> Iterable[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    start = 0
    while start < len(text):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            yield chunk
        start += chunk_size - overlap


def stable_point_id(source_file: str, page_number: int, chunk_index: int, text: str) -> str:
    raw = f"{source_file}:{page_number}:{chunk_index}:{text}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))


def ensure_collection(collection_name: str, vector_size: int, recreate: bool) -> None:
    client = get_qdrant_client()
    existing = {collection.name for collection in client.get_collections().collections}

    if collection_name in existing and recreate:
        client.delete_collection(collection_name=collection_name)
        existing.remove(collection_name)

    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def build_points(
    pdf_path: Path,
    collection_name: str,
    chunk_size: int,
    overlap: int,
) -> list[PointStruct]:
    embeddings = get_embeddings()
    points: list[PointStruct] = []

    for page_number, page_text in extract_pages(pdf_path):
        for chunk_index, chunk in enumerate(chunk_text(page_text, chunk_size, overlap)):
            vector = embeddings.embed_query(chunk)
            points.append(
                PointStruct(
                    id=stable_point_id(pdf_path.name, page_number, chunk_index, chunk),
                    vector=vector,
                    payload={
                        "title": collection_name,
                        "text": chunk,
                        "source_file": pdf_path.name,
                        "page": page_number,
                        "chunk": chunk_index,
                        "embedding_model": EMBED_MODEL,
                    },
                )
            )

    return points


def upsert_in_batches(collection_name: str, points: list[PointStruct], batch_size: int) -> None:
    client = get_qdrant_client()

    for start in range(0, len(points), batch_size):
        batch = points[start : start + batch_size]
        client.upsert(collection_name=collection_name, points=batch)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Path to the PDF to ingest")
    parser.add_argument(
        "--collection",
        required=True,
        help="Qdrant collection name to create or append to",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size in characters (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help=f"Chunk overlap in characters (default: {DEFAULT_OVERLAP})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Number of points to upsert per batch (default: 64)",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection before ingesting",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pdf_path = args.pdf.resolve()

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    points = build_points(
        pdf_path=pdf_path,
        collection_name=args.collection,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    if not points:
        raise ValueError(f"No extractable text found in PDF: {pdf_path}")

    vector_size = len(points[0].vector)
    ensure_collection(args.collection, vector_size=vector_size, recreate=args.recreate)
    upsert_in_batches(args.collection, points, batch_size=args.batch_size)

    print(f"Qdrant path: {QDRANT_PATH}")
    print(f"Collection: {args.collection}")
    print(f"Ingested points: {len(points)}")


def close_qdrant_client() -> None:
    if get_qdrant_client.cache_info().currsize:
        get_qdrant_client().close()
        get_qdrant_client.cache_clear()


if __name__ == "__main__":
    try:
        main()
    finally:
        close_qdrant_client()
