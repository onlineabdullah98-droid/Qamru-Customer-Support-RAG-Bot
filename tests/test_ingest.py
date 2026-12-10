import pytest

from app.ingest import chunk_document, load_document_paths, split_long_text
from app.vector_store import KnowledgeBaseError

DOC = """# Test Policy
Source: https://qamru.com/test/
Effective date: January 1, 2026

Intro line.

## First section
Alpha.

## Second section
Beta.
"""


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_one_chunk_per_section_each_starting_with_title_and_section(tmp_path):
    chunks = chunk_document(write(tmp_path, "test-policy.md", DOC))

    assert [c.metadata["section"] for c in chunks] == ["Overview", "First section", "Second section"]
    assert chunks[1].text.startswith("Test Policy > First section\n")
    assert all(c.metadata["source"] == "https://qamru.com/test/" for c in chunks)
    assert "Source:" not in chunks[0].text  # the URL is kept in the metadata, not repeated in the text
    assert chunks[0].id == "test-policy-0"


def test_overview_is_skipped_when_it_only_had_the_source_line(tmp_path):
    chunks = chunk_document(write(tmp_path, "x.md", "# X\nSource: https://qamru.com/x\n\n## A\nText\n"))
    assert [c.metadata["section"] for c in chunks] == ["A"]


def test_a_doc_without_a_source_line_is_rejected(tmp_path):
    with pytest.raises(KnowledgeBaseError):
        chunk_document(write(tmp_path, "bad.md", "# Bad\n\n## A\nText\n"))


def test_long_text_is_split_into_pieces_under_the_limit():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(100))
    pieces = split_long_text(text, max_chars=500)

    assert len(pieces) > 1
    assert all(len(piece) <= 500 for piece in pieces)
    assert sum(piece.count("line ") for piece in pieces) == 100  # nothing lost


def test_every_real_qamru_doc_parses():
    paths = load_document_paths()
    assert len(paths) >= 10
    for path in paths:
        assert chunk_document(path), f"{path.name} produced no chunks"
