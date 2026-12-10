"""Finds the document chunks most relevant to a question.

Run: python -m app.retriever                          (ask questions one by one)
     python -m app.retriever "How long does delivery take?"
"""

import sys
from dataclasses import dataclass

from app.embeddings import embed_query
from app.vector_store import KnowledgeBaseError, get_collection

DEFAULT_TOP_K = 4


@dataclass
class RetrievedChunk:
    text: str
    title: str
    section: str
    source: str
    file: str  # the doc file it came from, e.g. "returns-refunds.md"
    score: float  # cosine similarity: closer to 1.0 means closer in meaning


def search(question: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
    result = get_collection().query(
        query_embeddings=[embed_query(question)],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    # Chroma returns one list per query; we sent a single query, hence [0].
    return [
        RetrievedChunk(
            text=text,
            title=meta["title"],
            section=meta["section"],
            source=meta["source"],
            file=meta["file"],
            score=round(1 - distance, 3),  # Chroma gives cosine distance = 1 - similarity
        )
        for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
    ]


def print_results(question: str) -> None:
    results = search(question)
    print(f"\nQuestion: {question}")
    for rank, chunk in enumerate(results, start=1):
        preview = chunk.text.split("\n", 1)[-1].replace("\n", " ")[:160]
        print(f"\n  {rank}. [{chunk.score:.3f}] {chunk.title} > {chunk.section}")
        print(f"     {preview}...")
        print(f"     Source: {chunk.source}")


def main() -> None:
    try:
        if len(sys.argv) > 1:
            print_results(" ".join(sys.argv[1:]))
            return
        print("Ask a question in English, Urdu or Roman Urdu (press Enter on an empty line to quit).")
        while question := input("\n> ").strip():
            print_results(question)
    except KnowledgeBaseError as error:
        print(f"Error: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
