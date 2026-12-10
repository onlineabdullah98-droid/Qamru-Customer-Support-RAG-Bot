"""HTTP API for the Qamru support agent, plus the chat page.

Run:  uvicorn app.api:app --reload
Then open http://127.0.0.1:8000 for the chat page, or http://127.0.0.1:8000/docs to try the API.
"""

import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.agent import chat
from app.config import WEB_DIR, get_settings
from app.embeddings import get_model
from app.llm import LLMError
from app.vector_store import KnowledgeBaseError, get_collection

logging.basicConfig(format="%(asctime)s [%(name)s] %(message)s", datefmt="%H:%M:%S", level=logging.WARNING)
logging.getLogger("qamru").setLevel(logging.INFO)  # show the agent's steps in the server console
log = logging.getLogger("qamru.api")

# Each message costs Claude API money, so one visitor (IP address) gets at most
# RATE_LIMIT_MESSAGES messages per RATE_LIMIT_WINDOW_SECONDS.
RATE_LIMIT_MESSAGES = 20
RATE_LIMIT_WINDOW_SECONDS = 600
_recent_messages: dict[str, deque] = defaultdict(deque)
_rate_limit_lock = threading.Lock()  # requests run in several threads at once


def check_rate_limit(client_ip: str) -> None:
    now = time.monotonic()
    with _rate_limit_lock:
        times = _recent_messages[client_ip]
        while times and now - times[0] > RATE_LIMIT_WINDOW_SECONDS:
            times.popleft()
        if len(times) >= RATE_LIMIT_MESSAGES:
            raise HTTPException(status_code=429, detail="Too many messages. Please wait a few minutes and try again.")
        times.append(now)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the embedding model once at startup, so the first customer doesn't wait for it.
    get_model()
    try:
        get_collection()
    except KnowledgeBaseError as error:
        log.warning("%s", error)
    yield


app = FastAPI(title="Qamru Support Agent", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(get_settings().allowed_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000, examples=["COD pe kitni fees lagti hai?"])
    session_id: str | None = Field(default=None, max_length=100, description="Leave empty to start a new chat.")


class Source(BaseModel):
    title: str
    url: str


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: list[Source]
    ticket: str | None
    path: list[str]  # the steps the agent took, for debugging and demos


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(body: ChatRequest, request: Request) -> ChatResponse:
    # A plain "def" (not "async def"): FastAPI runs it in a worker thread, because the agent blocks while it works.
    message = body.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="The message is empty.")
    check_rate_limit(request.client.host if request.client else "unknown")
    session_id = body.session_id or uuid.uuid4().hex
    try:
        reply = chat(message, session_id)
    except (LLMError, KnowledgeBaseError) as error:
        log.error("%s", error)
        raise HTTPException(status_code=503, detail=str(error)) from None
    return ChatResponse(
        answer=reply.answer,
        session_id=session_id,
        sources=reply.sources,
        ticket=reply.ticket,
        path=reply.path,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
