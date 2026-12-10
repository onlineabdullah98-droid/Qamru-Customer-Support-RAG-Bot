"""Turns text into vectors (embeddings) with a free, local multilingual model.

intfloat/multilingual-e5-small is small enough for a laptop CPU, was trained on
about 100 languages (Urdu included) and reads up to 512 tokens per text.
"""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# e5 models were trained with these prefixes, and the model card asks for them.
# The model's own config leaves them empty, so we add them ourselves.
QUERY_PREFIX = "query: "
DOCUMENT_PREFIX = "passage: "


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    # The first call downloads the model (about 470 MB) into the Hugging Face cache.
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_documents(texts: list[str]) -> list[list[float]]:
    vectors = get_model().encode_document(texts, prompt=DOCUMENT_PREFIX, normalize_embeddings=True)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    vector = get_model().encode_query(text, prompt=QUERY_PREFIX, normalize_embeddings=True)
    return vector.tolist()
