"""Ingest structured JSON knowledge entries into the local Qdrant RAG store.

The RAG search (rag/search.py) expects each point to carry a `title` and a `text`
payload. This script converts long-term-memory style JSON files -- lists of
{"title", "steps": [{"step", "detail"}], optional "description"} entries -- into
that payload shape and upserts them into a Qdrant collection (default:
`long_term_memory`, the collection the search boosts).

Point IDs are content-stable (uuid5), so re-ingesting the same file is idempotent
and will not create duplicates.

Examples:
    python ingest_kb.py rag_data/long_term_memory_cpa.json
    python ingest_kb.py rag_data/long_term_memory_kyber.json rag_data/long_term_memory_cpa.json
    python ingest_kb.py rag_data/long_term_memory.json --collection long_term_memory
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

from qdrant_client.models import Distance, PointStruct, VectorParams

from config.settings import EMBED_MODEL, LTM_COLLECTION, QDRANT_PATH
from rag.client import get_embeddings, get_qdrant_client


def _entry_to_text(entry: dict[str, Any]) -> str:
    """Flatten one knowledge entry into a single searchable text block."""
    parts: list[str] = []
    title = str(entry.get("title", "")).strip()
    if title:
        parts.append(title)
    description = str(entry.get("description", "")).strip()
    if description:
        parts.append(description)
    for step in entry.get("steps", []) or []:
        if isinstance(step, dict):
            label = str(step.get("step", "")).strip()
            detail = str(step.get("detail", "")).strip()
            line = ": ".join(p for p in (label, detail) if p)
            if line:
                parts.append(line)
        elif step:
            parts.append(str(step).strip())
    return "\n".join(parts).strip()


def load_entries(json_path: Path) -> list[dict[str, Any]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of entries in {json_path}, got {type(data)}")
    return [e for e in data if isinstance(e, dict)]


def stable_point_id(source_file: str, index: int, title: str, text: str) -> str:
    raw = f"{source_file}:{index}:{title}:{text}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))


def build_points(json_path: Path) -> list[PointStruct]:
    embeddings = get_embeddings()
    entries = load_entries(json_path)
    points: list[PointStruct] = []

    for index, entry in enumerate(entries):
        text = _entry_to_text(entry)
        if not text:
            continue
        title = str(entry.get("title", "")).strip()
        vector = embeddings.embed_query(text)
        points.append(
            PointStruct(
                id=stable_point_id(json_path.name, index, title, text),
                vector=vector,
                payload={
                    "title": title,
                    "text": text,
                    "source_file": json_path.name,
                    "entry_index": index,
                    "embedding_model": EMBED_MODEL,
                },
            )
        )

    return points


def ensure_collection(collection_name: str, vector_size: int) -> None:
    client = get_qdrant_client()
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def upsert_in_batches(collection_name: str, points: list[PointStruct], batch_size: int = 64) -> None:
    client = get_qdrant_client()
    for start in range(0, len(points), batch_size):
        client.upsert(collection_name=collection_name, points=points[start : start + batch_size])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("json", type=Path, nargs="+", help="One or more knowledge JSON files to ingest")
    parser.add_argument(
        "--collection",
        default=LTM_COLLECTION,
        help=f"Qdrant collection to ingest into (default: {LTM_COLLECTION})",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    all_points: list[PointStruct] = []
    for json_path in args.json:
        resolved = json_path.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Knowledge file not found: {resolved}")
        pts = build_points(resolved)
        print(f"{resolved.name}: {len(pts)} entries")
        all_points.extend(pts)

    if not all_points:
        raise ValueError("No ingestable entries found.")

    vector_size = len(all_points[0].vector)
    ensure_collection(args.collection, vector_size=vector_size)
    upsert_in_batches(args.collection, all_points, batch_size=args.batch_size)

    print(f"Qdrant path: {QDRANT_PATH}")
    print(f"Collection: {args.collection}")
    print(f"Ingested points: {len(all_points)}")


def close_qdrant_client() -> None:
    if get_qdrant_client.cache_info().currsize:
        get_qdrant_client().close()
        get_qdrant_client.cache_clear()


if __name__ == "__main__":
    try:
        main()
    finally:
        close_qdrant_client()
