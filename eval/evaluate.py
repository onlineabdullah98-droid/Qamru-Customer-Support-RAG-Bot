"""Measures how well the Qamru support agent works, on the 20 questions in eval/questions.json.

Run: python -m eval.evaluate

1. Retrieval hit rate (free, no API key): is a correct document among the top 4 chunks?
2. With an API key, it also runs the full agent on every question and checks:
   - behaviour: did it answer, check the order, escalate or decline as expected?
   - answer correctness: an LLM judge compares each answer with the expected facts
     and checks that the reply is in the customer's language.
The results are printed and saved to eval/report.md.

Optional: set JUDGE_MODEL in .env to judge with a different (stronger) model than the agent uses.
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Literal

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from app import tools
from app.agent import build_graph
from app.config import get_settings
from app.llm import LLMError, ask_for_json
from app.retriever import search
from app.vector_store import KnowledgeBaseError

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = EVAL_DIR / "questions.json"
REPORT_FILE = EVAL_DIR / "report.md"
TOP_K = 4

JUDGE_PROMPT = """You grade answers from Qamru's customer support assistant.
You get the customer's question, the expected facts (the ground truth from Qamru's documents) and the assistant's answer.
- verdict "correct": the answer states the key expected facts and adds nothing that contradicts them.
- verdict "partial": the answer is on the right track but misses an important expected fact.
- verdict "wrong": the answer contradicts the expected facts, makes up information, or does not answer.
- language_ok: true if the answer is in the same language and script as the question (English, Urdu script, or Roman Urdu).
Judge only against the expected facts, not your own knowledge."""


class JudgeVerdict(BaseModel):
    reason: str = Field(description="One short sentence explaining the verdict.")
    verdict: Literal["correct", "partial", "wrong"]
    language_ok: bool


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))


def evaluate_retrieval(questions: list[dict]) -> list[dict]:
    """Search with the customer's exact words (no LLM) and check the expected documents come back."""
    rows = []
    for q in questions:
        if not q["expected_sources"]:
            continue
        files = [chunk.file for chunk in search(q["question"], TOP_K)]
        rows.append({
            "id": q["id"],
            "language": q["language"],
            "hit_at_1": files[0] in q["expected_sources"],
            "hit_at_k": any(file in q["expected_sources"] for file in files),
        })
    return rows


def actual_behaviour(state: dict) -> str:
    """Describe what the agent did, in the same words the questions file uses."""
    if state.get("ticket"):
        return "escalate"
    if state.get("intent") in ("order_status", "out_of_scope", "greeting"):
        return state["intent"]
    return "answer" if state.get("answer") else "no_answer"


def judge(question: dict, answer: str, model: str | None) -> JudgeVerdict | None:
    prompt = (
        f"Question: {question['question']}\n"
        f"Expected facts: {question['expected_facts']}\n"
        f"Assistant's answer: {answer}"
    )
    return ask_for_json(JUDGE_PROMPT, prompt, JudgeVerdict, max_tokens=1024, model=model)


def evaluate_agent(questions: list[dict]) -> list[dict]:
    """Run the full agent on every question, each in its own fresh session, and grade it."""
    graph = build_graph()
    judge_model = os.getenv("JUDGE_MODEL", "").strip() or None
    rows = []
    for q in questions:
        start = time.perf_counter()
        state = graph.invoke(
            {"messages": [HumanMessage(content=q["question"])]},
            config={"configurable": {"thread_id": f"eval-{q['id']}"}},
        )
        behaviour = actual_behaviour(state)
        row = {
            "id": q["id"],
            "language": q["language"],
            "expected": q["expected"],
            "behaviour": behaviour,
            "behaviour_ok": behaviour == q["expected"],
            "path": " > ".join(step.split(":")[0] for step in state.get("trace", [])),
            "seconds": round(time.perf_counter() - start, 1),
            "agent_hit": None,
            "verdict": "",
            "language_ok": None,
            "reason": "",
        }
        if q["expected_sources"] and state.get("chunks"):
            row["agent_hit"] = any(chunk["file"] in q["expected_sources"] for chunk in state["chunks"])
        if q["expected"] in ("answer", "order_status") and state.get("answer"):
            verdict = judge(q, state["answer"], judge_model)
            if verdict:
                row.update(verdict=verdict.verdict, language_ok=verdict.language_ok, reason=verdict.reason)
        rows.append(row)
        print(f"  {q['id']} [{row['seconds']:>4}s] expected={q['expected']:<12} got={behaviour:<12} {row['verdict']}")
    return rows


def percent(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "n/a"


def write_report(questions: list[dict], retrieval: list[dict], agent: list[dict] | None) -> str:
    lines = [
        "# Evaluation report",
        "",
        f"{len(questions)} questions, model: {get_settings().anthropic_model}, top {TOP_K} chunks.",
        "",
        "## Retrieval with the customer's exact words (no LLM)",
        "",
        f"- Hit@1: {percent(sum(r['hit_at_1'] for r in retrieval), len(retrieval))}",
        f"- Hit@{TOP_K}: {percent(sum(r['hit_at_k'] for r in retrieval), len(retrieval))}",
    ]
    for language in ("english", "roman_urdu", "urdu"):
        subset = [r for r in retrieval if r["language"] == language]
        lines.append(f"  - {language}: {percent(sum(r['hit_at_k'] for r in subset), len(subset))}")
    misses = [r["id"] for r in retrieval if not r["hit_at_k"]]
    if misses:
        lines.append(f"- Missed: {', '.join(misses)}")

    if agent is None:
        lines += ["", "Full agent evaluation skipped: no ANTHROPIC_API_KEY in .env."]
    else:
        graded = [r for r in agent if r["verdict"]]
        searched = [r for r in agent if r["agent_hit"] is not None]
        lines += [
            "",
            "## Full agent",
            "",
            f"- Retrieval after the router rewrites the query, Hit@{TOP_K}: "
            f"{percent(sum(r['agent_hit'] for r in searched), len(searched))}",
            f"- Correct behaviour (answer / order / escalate / decline): "
            f"{percent(sum(r['behaviour_ok'] for r in agent), len(agent))}",
            f"- Answers judged correct: {percent(sum(r['verdict'] == 'correct' for r in graded), len(graded))} "
            f"(partial: {sum(r['verdict'] == 'partial' for r in graded)}, "
            f"wrong: {sum(r['verdict'] == 'wrong' for r in graded)})",
            f"- Replied in the customer's language: {percent(sum(bool(r['language_ok']) for r in graded), len(graded))}",
            f"- Average time per question: {sum(r['seconds'] for r in agent) / len(agent):.1f}s",
            "",
            "| id | language | expected | got | verdict | path | judge's note |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in agent:
            note = r["reason"].replace("|", "/")
            lines.append(
                f"| {r['id']} | {r['language']} | {r['expected']} | {r['behaviour']} "
                f"| {r['verdict'] or '-'} | {r['path']} | {note} |"
            )
    report = "\n".join(lines) + "\n"
    REPORT_FILE.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    questions = load_questions()
    try:
        print(f"Checking retrieval on {len(questions)} questions...")
        retrieval = evaluate_retrieval(questions)
        agent = None
        if get_settings().anthropic_api_key:
            print("Running the full agent on every question (this calls Claude)...")
            tools.TICKETS_DB = Path(tempfile.mkdtemp()) / "eval_tickets.db"  # keep test tickets out of the real DB
            agent = evaluate_agent(questions)
    except (KnowledgeBaseError, LLMError) as error:
        print(f"Error: {error}")
        sys.exit(1)
    print("\n" + write_report(questions, retrieval, agent))
    print(f"Saved to {REPORT_FILE}")


if __name__ == "__main__":
    main()
