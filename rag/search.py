"""
Vector search over the SCA-GPT Qdrant knowledge base.
Adapted from SCA-GPT/RAG/qdrant_data_search.py.
Applies long-term-memory priority boosting (LTM collection ranked higher).
"""
from typing import List, Tuple, Optional, Dict

import numpy as np
from qdrant_client import QdrantClient
from langchain_huggingface import HuggingFaceEmbeddings

from config.settings import LTM_COLLECTION, LTM_BOOST, TITLE_SIM_WEIGHT, RAG_TOP_K
from rag.client import get_qdrant_client, get_embeddings, get_all_collections


def _cosine(a, b) -> float:
    va, vb = np.array(a), np.array(b)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _normalize_score(raw_score: float, distance_mode: str) -> float:
    if distance_mode.lower() in ("euclid", "euclidean", "l2"):
        return 1.0 / (1.0 + max(float(raw_score), 0.0))
    return float(raw_score)


def search(
    query: str,
    k: int = RAG_TOP_K,
    distance_mode: str = "cosine",
    collection_boosts: Optional[Dict[str, float]] = None,
    title_sim_weight: float = TITLE_SIM_WEIGHT,
    per_collection_fetch: int = 10,
) -> List[Tuple[float, str, str, str]]:
    """
    Search the knowledge base and return top-K results.

    Returns a list of (score, title, text, collection) tuples, ranked by score.
    Long-term-memory entries receive a configurable boost so procedural expert
    knowledge is prioritised over raw document chunks.
    """
    client: QdrantClient = get_qdrant_client()
    embeddings: HuggingFaceEmbeddings = get_embeddings()
    collections = get_all_collections(client)
    boosts = collection_boosts or {LTM_COLLECTION: LTM_BOOST}

    qvec = embeddings.embed_query(query)
    title_cache: Dict[str, list] = {}
    candidates: List[Tuple[float, str, str, str]] = []

    for col in collections:
        response = client.query_points(
            collection_name=col,
            query=qvec,
            limit=per_collection_fetch,
            with_payload=True,
        )
        results = response.points

        is_ltm = col == LTM_COLLECTION

        for pt in results:
            payload = pt.payload or {}
            title = payload.get("title", "")
            text  = payload.get("text", "")
            base  = _normalize_score(float(getattr(pt, "score", 0.0)), distance_mode)

            if is_ltm:
                if title not in title_cache:
                    title_cache[title] = embeddings.embed_query(title)
                title_sim = _cosine(qvec, title_cache[title])
                boost = float(boosts.get(col, 0.0))
                final = base * (1.0 + boost) * (1.0 + title_sim_weight * title_sim)
            else:
                final = base

            candidates.append((final, title, text, col))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[:k]


def format_results(results: List[Tuple[float, str, str, str]]) -> str:
    """Format search results as a readable string for the LLM context."""
    if not results:
        return "No relevant knowledge found in the knowledge base."
    lines = []
    for i, (score, title, text, col) in enumerate(results, 1):
        lines.append(f"[{i}] {title} (source: {col}, score: {score:.3f})\n{text.strip()}")
    return "\n\n---\n\n".join(lines)
