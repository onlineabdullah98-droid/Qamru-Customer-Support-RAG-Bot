import pytest
from fastapi.testclient import TestClient

from app import api
from app.agent import AgentReply
from app.llm import LLMError

# Not used as a context manager, so the startup step (loading the embedding model) does not run.
client = TestClient(api.app)


@pytest.fixture(autouse=True)
def fresh_rate_limit():
    api._recent_messages.clear()


def agent_replies(monkeypatch, reply=None, error=None):
    calls = []

    def fake_chat(message, session_id):
        calls.append((message, session_id))
        if error:
            raise error
        return reply

    monkeypatch.setattr(api, "chat", fake_chat)
    return calls


def test_chat_returns_the_answer_and_starts_a_new_session(monkeypatch):
    reply = AgentReply(answer="Hi!", sources=[{"title": "FAQ", "url": "https://qamru.com/support/"}],
                       ticket=None, path=["route: greeting"])
    agent_replies(monkeypatch, reply)

    response = client.post("/chat", json={"message": "hello"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Hi!"
    assert body["session_id"]
    assert body["sources"] == [{"title": "FAQ", "url": "https://qamru.com/support/"}]


def test_the_session_id_is_passed_to_the_agent(monkeypatch):
    calls = agent_replies(monkeypatch, AgentReply(answer="ok", sources=[], ticket=None, path=[]))
    response = client.post("/chat", json={"message": "  hello  ", "session_id": "abc"})
    assert response.json()["session_id"] == "abc"
    assert calls == [("hello", "abc")]  # message is trimmed


@pytest.mark.parametrize("payload", [{"message": "   "}, {"message": ""}, {}, {"message": "x" * 2001}])
def test_bad_messages_are_rejected(payload):
    assert client.post("/chat", json=payload).status_code == 422


def test_a_missing_api_key_gives_a_clear_503(monkeypatch):
    agent_replies(monkeypatch, error=LLMError("ANTHROPIC_API_KEY is missing."))
    response = client.post("/chat", json={"message": "hi"})
    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]


def test_too_many_messages_from_one_visitor_are_refused(monkeypatch):
    agent_replies(monkeypatch, AgentReply(answer="ok", sources=[], ticket=None, path=[]))
    monkeypatch.setattr(api, "RATE_LIMIT_MESSAGES", 2)
    codes = [client.post("/chat", json={"message": "hi"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_chat_page_and_health_check():
    assert client.get("/health").json() == {"status": "ok"}
    page = client.get("/")
    assert page.status_code == 200
    assert "<form" in page.text
