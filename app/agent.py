"""The Qamru support agent: a LangGraph workflow with routing, self-checking RAG, tools and memory.

    route ──> reply (greeting / out of scope)
          ──> check_order (order-status tool)
          ──> escalate (ticket + WhatsApp link)
          ──> retrieve ──> grade ──> generate
                 ^           │           └──> escalate (if the answer wasn't found)
                 └─ rewrite <┘ (once, then escalate)

Run: python -m app.agent      (chat in the terminal and watch each step the agent takes)
"""

import logging
import re
import sys
import uuid
from dataclasses import asdict, dataclass
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from app import replies
from app.llm import LLMError, ask_for_json
from app.rag import format_passages, generate_answer
from app.retriever import RetrievedChunk, search
from app.tools import create_support_ticket, get_order_status, whatsapp_link
from app.vector_store import KnowledgeBaseError

log = logging.getLogger("qamru.agent")

MAX_REWRITES = 1  # rewrite a failed search query once, then hand over to a human
HISTORY_MESSAGES = 6  # how many earlier messages the LLM sees for context
ORDER_ID_PATTERN = re.compile(r"\bQM-[A-Z0-9]+-\d+\b", re.IGNORECASE)


class AgentState(TypedDict, total=False):
    # add_messages appends new messages instead of replacing the list: this is the memory.
    messages: Annotated[list[AnyMessage], add_messages]
    # Everything below is reset by the router at the start of every turn.
    intent: str
    language: str
    search_query: str
    order_id: str | None
    customer_name: str | None
    customer_contact: str | None
    issue: str
    chunks: list[dict]
    relevant: bool
    rewrites: int
    escalation_reason: str
    answer: str
    sources: list[dict]
    ticket: str | None
    trace: list[str]  # one line per step: the agent's reasoning path for this turn


# ---------- What we ask Claude for (structured outputs) ----------

class RouteDecision(BaseModel):
    intent: Literal["policy_question", "order_status", "human_request", "greeting", "out_of_scope"]
    language: Literal["english", "urdu", "roman_urdu"]
    search_query: str = Field(description="For policy_question: a short standalone English search query. Otherwise empty.")
    order_id: str = Field(description="The order ID if the customer gave one, else empty.")
    customer_name: str = Field(description="The customer's name if they gave it, else empty.")
    customer_contact: str = Field(description="The customer's phone number or email if they gave it, else empty.")
    issue_summary: str = Field(description="One English sentence describing what the customer needs.")


class GradeDecision(BaseModel):
    relevant: bool = Field(description="True only if the passages contain the information needed to answer.")


class RewrittenQuery(BaseModel):
    search_query: str = Field(description="A different short English search query for the same need.")


ROUTER_PROMPT = """You route messages for the customer support assistant of Qamru (qamru.com), a marketplace in Karachi with a shop, services, delivery, travel and Request Products (post what you need and vendors send offers).

Classify the customer's LATEST message. Use the earlier conversation only for context.
- policy_question: asks how something at Qamru works: delivery, payments, cash on delivery, returns, refunds, disputes, vendors, selling, services, travel, accounts, fees.
- order_status: wants to know where their own order is, or is sending an order ID after being asked for one. Asking HOW tracking works in general ("how do I track an order?") is policy_question.
- human_request: asks for a human or wants to complain, or reports their own problem that needs action (damaged or wrong item, payment problem). Asking how a policy works is policy_question, not human_request.
- greeting: hello, thanks, bye or small talk without a question.
- out_of_scope: anything not about Qamru (cricket, homework, news, coding help, and so on).

language is the language of the latest message: "urdu" means Urdu script, "roman_urdu" means Urdu written in English letters.
search_query: turn the question into a short standalone English search query, and resolve words like "it" or "uski" using the earlier conversation. For example, "aur uski fee?" after a question about cash on delivery becomes "cash on delivery fee"."""

GRADER_PROMPT = """You check search results for Qamru's support assistant. Decide whether the numbered passages contain the information needed to answer the customer's question.
Be strict: passages on a related topic are not enough. The specific answer must be in them."""

REWRITE_PROMPT = """A search of Qamru's help documents did not find the answer to a customer's question. Write a different short English search query for the same need, using other words, synonyms or a broader topic.
The documents cover: shipping and delivery, returns and refunds, Trade Room disputes, the help FAQ (cash on delivery, tracking, payment safety, password reset, account deletion), terms of service (fees, payments, prohibited items), about Qamru, vendor verification, selling on Qamru, travel, services, and Request Products."""


# ---------- Helpers ----------

def latest_message(state: AgentState) -> str:
    return state["messages"][-1].content


def conversation_text(state: AgentState) -> str:
    """The earlier conversation (without the latest message) as plain text."""
    earlier = state["messages"][:-1][-HISTORY_MESSAGES:]
    lines = [f"{'Customer' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}" for m in earlier]
    return "\n".join(lines)


def add_step(state: AgentState, text: str) -> list[str]:
    log.info(text)
    return [*state.get("trace", []), text]


def finish(state: AgentState, text: str, step: str, **extra) -> dict:
    """End the turn: save the reply in memory and record the last step."""
    return {"answer": text, "messages": [AIMessage(content=text)], "trace": add_step(state, step), **extra}


# ---------- Nodes ----------

def route(state: AgentState) -> dict:
    message = latest_message(state)
    history = conversation_text(state)
    prompt = f"Earlier conversation:\n{history or '(none)'}\n\nLatest customer message: {message}"
    decision = ask_for_json(ROUTER_PROMPT, prompt, RouteDecision, max_tokens=1024)
    escalation_reason = ""
    if decision is None:  # Claude declined or was cut off: safest is a human
        escalation_reason = "the router could not classify the message"
        decision = RouteDecision(
            intent="human_request", language="english", search_query="", order_id="",
            customer_name="", customer_contact="", issue_summary=message,
        )

    # A regex is more reliable than the LLM for exact IDs, so it wins when it finds one.
    match = ORDER_ID_PATTERN.search(message)
    order_id = match.group(0).upper() if match else (decision.order_id.strip().upper() or None)

    # A message like "QM-TEST-1002" has no words to detect a language from: keep the previous turn's.
    language = decision.language
    has_words = re.search(r"[^\W\d_]", ORDER_ID_PATTERN.sub("", message))
    if not has_words and state.get("language"):
        language = state["language"]

    step = f"route: intent={decision.intent}, language={language}"
    if decision.intent == "policy_question":
        step += f", search_query='{decision.search_query}'"
    log.info(step)
    return {
        "intent": decision.intent,
        "language": language,
        "search_query": decision.search_query or message,
        "order_id": order_id,
        "customer_name": decision.customer_name or None,
        "customer_contact": decision.customer_contact or None,
        "issue": decision.issue_summary or message,
        "chunks": [],
        "relevant": False,
        "rewrites": 0,
        "escalation_reason": escalation_reason,
        "answer": "",
        "sources": [],
        "ticket": None,
        "trace": [step],
    }


def reply(state: AgentState) -> dict:
    if state["intent"] == "greeting":
        return finish(state, replies.greeting(state["language"]), "reply: greeting")
    return finish(state, replies.out_of_scope(state["language"]), "reply: out of scope, politely declined")


def check_order(state: AgentState) -> dict:
    language, order_id = state["language"], state.get("order_id")
    if not order_id:
        return finish(state, replies.ask_order_id(language), "check_order: no order ID yet, asked the customer")
    order = get_order_status(order_id)
    if order is None:
        return finish(state, replies.order_not_found(language, order_id), f"check_order: {order_id} not found")
    return finish(state, replies.order_status(language, order), f"check_order: {order_id} is {order['status']}")


def retrieve(state: AgentState) -> dict:
    chunks = search(state["search_query"])
    top = f"{chunks[0].title} > {chunks[0].section}" if chunks else "nothing"
    step = f"retrieve: {len(chunks)} chunks for '{state['search_query']}' (top: {top})"
    return {"chunks": [asdict(chunk) for chunk in chunks], "trace": add_step(state, step)}


def grade(state: AgentState) -> dict:
    chunks = [RetrievedChunk(**chunk) for chunk in state["chunks"]]
    prompt = f"{format_passages(chunks)}\n\nCustomer question: {latest_message(state)}\nSearch query: {state['search_query']}"
    decision = ask_for_json(GRADER_PROMPT, prompt, GradeDecision, max_tokens=1024)
    relevant = bool(decision and decision.relevant)
    step = "grade: passages answer the question" if relevant else "grade: passages do NOT answer the question"
    return {
        "relevant": relevant,
        "escalation_reason": "" if relevant else "the documents don't cover it",
        "trace": add_step(state, step),
    }


def rewrite(state: AgentState) -> dict:
    prompt = f"Customer question: {latest_message(state)}\nSearch query that failed: {state['search_query']}"
    result = ask_for_json(REWRITE_PROMPT, prompt, RewrittenQuery, max_tokens=1024)
    new_query = result.search_query if result else latest_message(state)
    return {
        "search_query": new_query,
        "rewrites": state["rewrites"] + 1,
        "trace": add_step(state, f"rewrite: trying '{new_query}'"),
    }


def generate(state: AgentState) -> dict:
    chunks = [RetrievedChunk(**chunk) for chunk in state["chunks"]]
    result = generate_answer(latest_message(state), chunks, conversation_text(state))
    if not result.found_answer:
        return {
            "escalation_reason": "the answer was not in the passages",
            "trace": add_step(state, "generate: answer not found in the passages"),
        }
    sources = [{"title": title, "url": url} for title, url in dict.fromkeys((c.title, c.source) for c in result.sources)]
    return finish(state, result.answer, f"generate: answered with {len(sources)} source(s)", sources=sources)


def escalate(state: AgentState, config: RunnableConfig) -> dict:
    customer_asked = state["intent"] == "human_request"
    issue = f"{state.get('issue', '')} | Customer wrote: {latest_message(state)}"
    ticket = create_support_ticket(
        state.get("customer_name"),
        state.get("customer_contact"),
        issue,
        session_id=config["configurable"].get("thread_id"),
    )
    reason = state.get("escalation_reason") or ("customer asked for help" if customer_asked else "not confident")
    text = replies.escalation(state["language"], ticket, whatsapp_link(ticket), customer_asked)
    return finish(state, text, f"escalate: created ticket {ticket} ({reason})", ticket=ticket)


# ---------- Edges: which node runs next ----------

def after_route(state: AgentState) -> str:
    return {
        "policy_question": "retrieve",
        "order_status": "check_order",
        "human_request": "escalate",
    }.get(state["intent"], "reply")


def after_grade(state: AgentState) -> str:
    if state["relevant"]:
        return "generate"
    return "rewrite" if state["rewrites"] < MAX_REWRITES else "escalate"


def after_generate(state: AgentState) -> str:
    return END if state.get("answer") else "escalate"


def build_graph(checkpointer=None):
    graph = StateGraph(AgentState)
    graph.add_node("route", route)
    graph.add_node("reply", reply)
    graph.add_node("check_order", check_order)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("generate", generate)
    graph.add_node("escalate", escalate)

    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", after_route, ["retrieve", "check_order", "escalate", "reply"])
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "escalate"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_conditional_edges("generate", after_generate, ["escalate", END])
    for node in ["reply", "check_order", "escalate"]:
        graph.add_edge(node, END)

    # The checkpointer saves the state after every step, per thread_id (= one chat session).
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


# ---------- Public API (used by the CLI now and by FastAPI in Phase 4) ----------

@dataclass
class AgentReply:
    answer: str
    sources: list[dict]
    ticket: str | None
    path: list[str]


_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_graph()
    return _agent


def chat(message: str, session_id: str) -> AgentReply:
    state = get_agent().invoke(
        {"messages": [HumanMessage(content=message)]},
        config={"configurable": {"thread_id": session_id}},
    )
    return AgentReply(
        answer=state["answer"],
        sources=state.get("sources", []),
        ticket=state.get("ticket"),
        path=state.get("trace", []),
    )


def main() -> None:
    logging.basicConfig(format="   [agent] %(message)s", level=logging.WARNING)
    log.setLevel(logging.INFO)  # show our own steps, but not the libraries' logs

    session_id = f"cli-{uuid.uuid4().hex[:8]}"
    print(f"Qamru Support Agent (session {session_id})")
    print("Type a message in English, Urdu or Roman Urdu. Press Enter on an empty line to quit.")
    try:
        while message := input("\nYou: ").strip():
            result = chat(message, session_id)
            print(f"\nQamru: {result.answer}")
            for source in result.sources:
                print(f"   Source: {source['title']} ({source['url']})")
    except (KnowledgeBaseError, LLMError) as error:
        print(f"Error: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
