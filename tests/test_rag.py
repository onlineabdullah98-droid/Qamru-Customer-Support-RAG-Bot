from app import rag
from app.retriever import RetrievedChunk


def make_chunks(count: int = 3) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(text=f"Doc {i} > S\nbody", title=f"Doc {i}", section="S",
                       source=f"https://qamru.com/{i}", file=f"doc{i}.md", score=0.8)
        for i in range(1, count + 1)
    ]


def claude_replies(monkeypatch, reply):
    monkeypatch.setattr(rag, "ask_for_json", lambda *args, **kwargs: reply)


def test_sources_follow_claudes_ids_without_duplicates_or_invalid_ids(monkeypatch):
    claude_replies(monkeypatch, rag.ModelAnswer(source_ids=[2, 2, 9, 1], found_answer=True, answer="ok"))
    result = rag.generate_answer("question", make_chunks())
    assert [chunk.title for chunk in result.sources] == ["Doc 2", "Doc 1"]


def test_no_sources_are_shown_when_the_answer_was_not_found(monkeypatch):
    claude_replies(monkeypatch, rag.ModelAnswer(source_ids=[1], found_answer=False, answer="I don't know"))
    result = rag.generate_answer("question", make_chunks())
    assert result.found_answer is False
    assert result.sources == []


def test_safe_fallback_when_claude_declines_or_is_cut_off(monkeypatch):
    claude_replies(monkeypatch, None)
    result = rag.generate_answer("question", make_chunks())
    assert result.answer == rag.FALLBACK_ANSWER
    assert result.found_answer is False


def test_passages_are_numbered_from_one():
    text = rag.format_passages(make_chunks(2))
    assert '<passage id="1">' in text
    assert '<passage id="2">' in text
