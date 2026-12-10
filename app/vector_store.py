"""Opens the local Chroma vector database stored in storage/chroma."""

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from app.config import CHROMA_DIR

COLLECTION_NAME = "qamru_docs"


class KnowledgeBaseError(Exception):
    """Raised when the documents or the vector database are missing."""


def get_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_collection() -> chromadb.Collection:
    """Return the knowledge-base collection, or explain how to build it."""
    try:
        # embedding_function=None: we always pass our own vectors (see embeddings.py).
        collection = get_client().get_collection(COLLECTION_NAME, embedding_function=None)
    except NotFoundError:
        raise KnowledgeBaseError("The knowledge base is empty. Build it first with: python -m app.ingest") from None
    if collection.count() == 0:
        raise KnowledgeBaseError("The knowledge base is empty. Build it first with: python -m app.ingest")
    return collection
