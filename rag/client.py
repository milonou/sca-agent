"""
Initialises the Qdrant client and HuggingFace embedding model.
Reuses the pre-built vector store from SCA-GPT (Qdrant_Data/).
"""
from functools import lru_cache

from qdrant_client import QdrantClient
from langchain_huggingface import HuggingFaceEmbeddings

from config.settings import QDRANT_PATH, EMBED_MODEL


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    return QdrantClient(path=QDRANT_PATH)


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_all_collections(client: QdrantClient) -> list[str]:
    return [c.name for c in client.get_collections().collections]
