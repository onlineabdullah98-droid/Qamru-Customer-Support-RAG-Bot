"""Basic RAG: find the relevant Qamru doc chunks, then let Claude answer from them only.

The agent (app/agent.py) reuses generate_answer(). This file also works on its own:
Run: python -m app.rag                                (ask questions one by one)
     python -m app.rag "Can I pay cash on delivery?"
"""

import sys
from dataclasses import dataclass

from pydantic import BaseModel, Field

from app.llm import LLMError, ask_for_json
from app.retriever import RetrievedChunk, search
from app.vector_store import KnowledgeBaseError

SYSTEM_PROMPT = """You are the customer support assistant for Qamru (qamru.com), a marketplace in Karachi, Pakistan.

Each customer question comes with numbered passages from Qamru's own documents. Answer using ONLY those passages.
- If the passages do not answer the question, set found_answer to false and politely say you don't know and that Qamru's support team can help. Never guess prices, fees, dates, phone numbers or policies.
- If the passages answer only part of the question, answer that part and say which part you don't know.
- Reply in the customer's language and script: English, Urdu (Urdu script) or Roman Urdu (Urdu written in English letters).
- Keep it short and friendly: at most 4 sentences or a few bullet points.
- Do not mention "passages" or "documents" in your reply; just answer naturally.
- In source_ids, list the numbers of the passages your answer is based on.
- An earlier conversation may be included only to explain what the customer means. Facts must still come from the passages."""

FALLBACK_ANSWER = "Sorry, I can't help with that here. Please contact Qamru support."


class ModelAnswer(BaseModel):
    """The JSON shape Claude must reply with. Structured outputs enforce it.

    Field order matters: Claude first picks its sources, then decides if they
    answer the question, and only then writes the reply.
    """

    source_ids: list[int] = Field(description="Numbers of the passages the answer is based on. Empty if none.")
    found_answer: bool = Field(description="True only if the passages actually answer the question.")
    answer: str = Field(description="The reply to the customer, in the customer's language.")


@dataclass
class RagAnswer:
    answer: str
    found_answer: bool
    sources: list[RetrievedChunk]


def format_passages(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f'<passage id="{number}">\n{chunk.text}\n</passage>' for number, chunk in enumerate(chunks, start=1)
    )


def generate_answer(question: str, chunks: list[RetrievedChunk], conversation: str = "") -> RagAnswer:
    """Let Claude answer the question from the given chunks only."""
    prompt = f"{format_passages(chunks)}\n\nCustomer question: {question}"
    if conversation:
        prompt = f"Earlier conversation:\n{conversation}\n\n{prompt}"
    result = ask_for_json(SYSTEM_PROMPT, prompt, ModelAnswer)
    if result is None:
        return RagAnswer(answer=FALLBACK_ANSWER, found_answer=False, sources=[])

    # Keep only valid passage numbers, without duplicates, in the order Claude gave them.
    valid_ids = [i for i in dict.fromkeys(result.source_ids) if 1 <= i <= len(chunks)]
    sources = [chunks[i - 1] for i in valid_ids] if result.found_answer else []
    return RagAnswer(answer=result.answer, found_answer=result.found_answer, sources=sources)


def answer_question(question: str) -> RagAnswer:
    return generate_answer(question, search(question))


def print_answer(question: str) -> None:
    result = answer_question(question)
    print(f"\n{result.answer}")
    if result.sources:
        print("\nSources:")
        for title, url in dict.fromkeys((chunk.title, chunk.source) for chunk in result.sources):
            print(f"  - {title} ({url})")
    else:
        print("\n(No answer found in Qamru's documents.)")


def main() -> None:
    try:
        if len(sys.argv) > 1:
            print_answer(" ".join(sys.argv[1:]))
            return
        print("Ask Qamru support a question (press Enter on an empty line to quit).")
        while question := input("\n> ").strip():
            print_answer(question)
    except (KnowledgeBaseError, LLMError) as error:
        print(f"Error: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
