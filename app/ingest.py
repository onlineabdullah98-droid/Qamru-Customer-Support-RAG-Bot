"""Builds the knowledge base: read docs -> split into chunks -> embed -> save in Chroma.

Run: python -m app.ingest
"""

import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from chromadb.errors import NotFoundError

from app.config import DOCS_DIR
from app.embeddings import embed_documents
from app.vector_store import COLLECTION_NAME, KnowledgeBaseError, get_client

MAX_CHUNK_CHARS = 1200


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict


def load_document_paths(docs_dir: Path = DOCS_DIR) -> list[Path]:
    paths = sorted(docs_dir.glob("*.md"))
    if not paths:
        raise KnowledgeBaseError(f"No .md documents found in {docs_dir}")
    return paths


def split_long_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split text on line breaks into pieces no longer than max_chars."""
    pieces, current = [], ""
    for line in text.splitlines():
        if current and len(current) + len(line) + 1 > max_chars:
            pieces.append(current.strip())
            current = ""
        current += line + "\n"
    if current.strip():
        pieces.append(current.strip())
    return pieces


def chunk_document(path: Path) -> list[Chunk]:
    """Split one markdown doc into chunks, one per '## ' section.

    Each doc starts with '# Title' and 'Source: URL'. Every chunk's text begins
    with "Title > Section" so the chunk still makes sense on its own.
    """
    text = path.read_text(encoding="utf-8")
    title_match = re.search(r"^# (.+)$", text, re.MULTILINE)
    source_match = re.search(r"^Source: (\S+)", text, re.MULTILINE)
    if not title_match or not source_match:
        raise KnowledgeBaseError(f"{path.name} must start with '# Title' and a 'Source: URL' line")
    title, source = title_match.group(1).strip(), source_match.group(1)

    # Text between the header and the first '## ' (dates, intro) becomes the "Overview".
    # The Source line is dropped from the text because it is already in the metadata.
    body = text[title_match.end():].replace(source_match.group(0), "", 1)
    sections = re.split(r"^## ", body, flags=re.MULTILINE)
    named_sections = [("Overview", sections[0])]
    for section in sections[1:]:
        heading, _, content = section.partition("\n")
        named_sections.append((heading.strip(), content))

    chunks = []
    for heading, content in named_sections:
        for piece in split_long_text(content.strip()):
            chunks.append(Chunk(
                id=f"{path.stem}-{len(chunks)}",
                text=f"{title} > {heading}\n{piece}",
                metadata={"title": title, "section": heading, "source": source, "file": path.name},
            ))
    return chunks


def build_knowledge_base() -> list[Chunk]:
    chunks = [chunk for path in load_document_paths() for chunk in chunk_document(path)]
    vectors = embed_documents([chunk.text for chunk in chunks])

    client = get_client()
    # Rebuild from scratch, so edited or deleted docs never leave old chunks behind.
    try:
        client.delete_collection(COLLECTION_NAME)
    except NotFoundError:
        pass
    collection = client.create_collection(
        COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    collection.add(
        ids=[chunk.id for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        metadatas=[chunk.metadata for chunk in chunks],
        embeddings=vectors,
    )
    return chunks


def main() -> None:
    start = time.perf_counter()
    try:
        chunks = build_knowledge_base()
    except KnowledgeBaseError as error:
        print(f"Error: {error}")
        sys.exit(1)

    files = sorted({chunk.metadata["file"] for chunk in chunks})
    for file in files:
        count = sum(chunk.metadata["file"] == file for chunk in chunks)
        print(f"  {file:<28} {count} chunks")
    print(f"\nStored {len(chunks)} chunks from {len(files)} documents in {time.perf_counter() - start:.1f}s.")
    print('Try it: python -m app.retriever "How long does delivery take?"')


if __name__ == "__main__":
    main()
