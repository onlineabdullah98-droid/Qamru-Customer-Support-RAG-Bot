"""Checks that the LangGraph agent takes the right path for each kind of message.

Claude and the vector search are faked, so these tests test the graph's logic only.
"""

import pytest
from langchain_core.messages import HumanMessage

from app import agent, rag, replies
from app.retriever import RetrievedChunk

FAKE_CHUNK = RetrievedChunk(
    text="Help & Support FAQ > COD\n2% fee", title="Help & Support FAQ", section="COD",
    source="https://qamru.com/support/", file="help-support-faq.md", score=0.8,
)


def decision(intent, language="english", query="", order_id="", name=""):
    return agent.RouteDecision(
        intent=intent, language=language, search_query=query, order_id=order_id,
        customer_name=name, customer_contact="", issue_summary="test issue",
    )


class FakeClaude:
    """Stands in for Claude: gives a scripted reply for each kind of request."""

    def __init__(self, routes, grades=(True,), answer_found=True):
        self.routes = list(routes) if isinstance(routes, list) else [routes]
        self.grades = list(grades)
        self.answer_found = answer_found
        self.router_prompts = []

    def __call__(self, system, prompt, output_model, **kwargs):
        if output_model is agent.RouteDecision:
            self.router_prompts.append(prompt)
            return self.routes.pop(0) if len(self.routes) > 1 else self.routes[0]
        if output_model is agent.GradeDecision:
            return agent.GradeDecision(relevant=self.grades.pop(0))
        if output_model is agent.RewrittenQuery:
            return agent.RewrittenQuery(search_query="rewritten query")
        if output_model is rag.ModelAnswer:
            return rag.ModelAnswer(source_ids=[1], found_answer=self.answer_found, answer="Fake answer")
        raise AssertionError(f"Unexpected request for {output_model.__name__}")


@pytest.fixture
def chat(monkeypatch):
    """Returns chat(fake_claude, *messages, session=...) -> the agent's final state."""
    searches = []

    def fake_search(query, top_k=4):
        searches.append(query)
        return [FAKE_CHUNK]

    monkeypatch.setattr(agent, "search", fake_search)
    graph = agent.build_graph()

    def run(fake_claude, *messages, session="test-session"):
        monkeypatch.setattr(agent, "ask_for_json", fake_claude)
        monkeypatch.setattr(rag, "ask_for_json", fake_claude)
        state = None
        for message in messages:
            state = graph.invoke(
                {"messages": [HumanMessage(content=message)]},
                config={"configurable": {"thread_id": session}},
            )
        return state

    run.searches = searches
    return run


def steps(state) -> list[str]:
    return [line.split(":")[0] for line in state["trace"]]


def test_greeting_gets_a_fixed_reply(chat):
    state = chat(FakeClaude(decision("greeting")), "hi")
    assert steps(state) == ["route", "reply"]
    assert state["answer"] == replies.greeting("english")


def test_off_topic_question_is_declined_in_the_customers_language(chat):
    state = chat(FakeClaude(decision("out_of_scope", "roman_urdu")), "cricket match kaun jeeta?")
    assert steps(state) == ["route", "reply"]
    assert state["answer"] == replies.out_of_scope("roman_urdu")


def test_policy_question_is_answered_with_sources(chat):
    state = chat(FakeClaude(decision("policy_question", query="cash on delivery fee")), "COD fee?")
    assert steps(state) == ["route", "retrieve", "grade", "generate"]
    assert chat.searches == ["cash on delivery fee"]  # the router's English query is what gets searched
    assert state["answer"] == "Fake answer"
    assert state["sources"] == [{"title": "Help & Support FAQ", "url": "https://qamru.com/support/"}]
    assert state["ticket"] is None


def test_failed_search_is_rewritten_once_then_answered(chat):
    state = chat(FakeClaude(decision("policy_question", query="first query"), grades=[False, True]), "question")
    assert steps(state) == ["route", "retrieve", "grade", "rewrite", "retrieve", "grade", "generate"]
    assert chat.searches == ["first query", "rewritten query"]


def test_question_not_in_docs_escalates_after_one_rewrite(chat, whatsapp_number):
    state = chat(FakeClaude(decision("policy_question", query="ac repair price"), grades=[False, False]), "AC rate?")
    assert steps(state) == ["route", "retrieve", "grade", "rewrite", "retrieve", "grade", "escalate"]
    assert state["ticket"] == "QT-0001"
    assert f"wa.me/{whatsapp_number}" in state["answer"]


def test_answer_not_found_by_generator_escalates(chat):
    state = chat(FakeClaude(decision("policy_question", query="q"), answer_found=False), "question")
    assert steps(state) == ["route", "retrieve", "grade", "generate", "escalate"]
    assert state["ticket"] == "QT-0001"


def test_request_for_a_human_creates_a_ticket_with_the_customers_name(chat):
    state = chat(FakeClaude(decision("human_request", "roman_urdu", name="Ali")), "insaan se baat karni hai")
    assert steps(state) == ["route", "escalate"]
    assert state["ticket"] == "QT-0001"
    assert state["customer_name"] == "Ali"
    assert "QT-0001" in state["answer"]


def test_if_the_router_fails_the_customer_is_handed_to_a_human(chat):
    state = chat(lambda *args, **kwargs: None, "something")
    assert steps(state) == ["route", "escalate"]
    assert "router could not classify" in state["trace"][-1]


def test_order_id_is_asked_for_then_remembered_in_the_same_language(chat):
    fake = FakeClaude([decision("order_status", "roman_urdu"), decision("order_status", "english")])
    first = chat(fake, "mera order kahan hai?")
    assert first["answer"] == replies.ask_order_id("roman_urdu")

    second = chat(fake, "QM-TEST-1002")  # no words, so the previous turn's language is kept
    assert "rawana ho chuka hai" in second["answer"]
    assert "mera order kahan hai?" in fake.router_prompts[1]  # memory: the router saw the earlier turn
    assert len(second["messages"]) == 4


def test_unknown_order_id(chat):
    state = chat(FakeClaude(decision("order_status")), "Where is QM-TEST-9999?")
    assert state["answer"] == replies.order_not_found("english", "QM-TEST-9999")


def test_order_id_regex_wins_over_the_llm(chat):
    state = chat(FakeClaude(decision("order_status", order_id="WRONG-ID")), "status of QM-TEST-1003 please")
    assert state["order_id"] == "QM-TEST-1003"
    assert "delivered" in state["answer"].lower()


def test_separate_sessions_do_not_share_memory(chat):
    fake = FakeClaude(decision("greeting"))
    chat(fake, "hi", session="customer-a")
    state = chat(fake, "hello", session="customer-b")
    assert len(state["messages"]) == 2


@pytest.mark.parametrize(
    ("relevant", "rewrites", "next_node"),
    [(True, 0, "generate"), (False, 0, "rewrite"), (False, 1, "escalate")],
)
def test_after_grade_decides_the_next_step(relevant, rewrites, next_node):
    assert agent.after_grade({"relevant": relevant, "rewrites": rewrites}) == next_node
