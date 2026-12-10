# Qamru Support Agent

An agentic RAG customer-support assistant for [Qamru.com](https://qamru.com), a multi-module marketplace in Karachi (shop, services, delivery, travel and a reverse marketplace where buyers post what they need).

It answers customers in **English, Urdu and Roman Urdu** from Qamru's own policies and cites its sources, checks order status, and when it isn't sure it **says so and hands over to a human** with a support ticket and a WhatsApp link, instead of making things up.

> Portfolio project. The knowledge base is rewritten from Qamru's public policy pages; the orders are fake test data (`QM-TEST-...`).

## What it does

- **Answers from documents, with sources.** Every answer comes only from retrieved passages of Qamru's documents, and lists the pages it used.
- **Says "I don't know".** If the documents don't cover a question (for example a service price), it does not guess.
- **Uses tools.** Looks up an order by ID, and creates a support ticket in SQLite.
- **Escalates to a human.** Creates a ticket and returns a `wa.me` link with the ticket number already typed.
- **Speaks the customer's language.** English, Urdu (Urdu script) or Roman Urdu, detected per message.
- **Remembers the conversation** within a session, so "QM-TEST-1002" works as a reply to "which order?".
- **Shows its reasoning path.** Every step is logged (`route > retrieve > grade > generate`) and returned by the API.

## Architecture

```mermaid
flowchart TD
    U["Customer (chat page or API)"] -->|POST /chat| API["FastAPI: app/api.py"]
    API --> ROUTE{"route (Claude): intent, language, English search query"}
    ROUTE -->|greeting or off-topic| REPLY["reply: fixed text in EN / UR / Roman Urdu"]
    ROUTE -->|order status| ORDER["check_order: tool reads data/orders.json"]
    ROUTE -->|human or complaint| ESC["escalate: SQLite ticket + WhatsApp link"]
    ROUTE -->|policy question| RET["retrieve: top 4 chunks"]
    RET --> GRADE{"grade (Claude): do the chunks answer it?"}
    GRADE -->|yes| GEN["generate (Claude): answer only from chunks, with citations"]
    GRADE -->|no, first time| RW["rewrite the search query"]
    RW --> RET
    GRADE -->|no, again| ESC
    GEN -->|answer not found| ESC

    subgraph KB["Knowledge base (built once with python -m app.ingest)"]
        DOCS["data/docs/*.md"] --> ING["chunk by section + embed with multilingual-e5-small"]
        ING --> CHROMA[("ChromaDB")]
    end
    CHROMA -.-> RET
    MEM[("LangGraph memory per session_id")] -.-> ROUTE
```

**How one message flows**

1. **route**: one Claude call classifies the message (policy question, order status, human request, greeting, off-topic), detects the language, extracts an order ID or name, and rewrites the question as a short standalone English search query. A regex catches order IDs more reliably than the LLM.
2. Greetings and off-topic messages get **fixed replies** in the customer's language (free, instant, can't hallucinate).
3. Order questions go to the **`get_order_status`** tool. If there is no ID, the bot asks for one and remembers the conversation.
4. Policy questions go through **corrective RAG**: retrieve 4 chunks, let Claude **grade** them, **rewrite** the query once if they don't answer it, then **generate** an answer from the chunks only.
5. Anything the bot can't answer confidently is **escalated**: `create_support_ticket` saves it in SQLite and the customer gets a WhatsApp link with the ticket number.

## Tech stack

| Part | Choice | Why |
|---|---|---|
| Agent workflow | LangGraph | Explicit graph with routing, retry loop and per-session memory (checkpointer) |
| LLM | Claude via the Anthropic API (`claude-haiku-5-5` by default) | Cheap and fast; structured outputs guarantee JSON replies |
| Embeddings | `intfloat/multilingual-e5-small` (sentence-transformers, local) | Free, runs on a laptop CPU, handles Urdu; compared against two other models |
| Vector store | ChromaDB (local, persistent) | No server to run; cosine similarity |
| Tickets | SQLite | Built into Python; enough for one service |
| API and UI | FastAPI + one plain HTML/JS page | Simple, typed, auto docs at `/docs`; the page can be embedded on qamru.com |
| Tests | pytest with fakes for Claude and search | Fast, free and repeatable |
| Packaging | Docker, Render Blueprint (`render.yaml`) | One command to build and deploy |

## Project structure

```
app/
  config.py        settings from .env, setup check (python -m app.config)
  ingest.py        load docs > chunk > embed > store in Chroma
  embeddings.py    local multilingual embedding model
  vector_store.py  opens the Chroma collection
  retriever.py     top-k search (python -m app.retriever)
  llm.py           Claude client, structured outputs, error handling
  rag.py           answer from chunks with citations (python -m app.rag)
  agent.py         the LangGraph agent (python -m app.agent)
  tools.py         get_order_status, create_support_ticket, whatsapp_link
  replies.py       fixed replies in English, Urdu and Roman Urdu
  api.py           FastAPI: POST /chat, GET /health, the chat page
data/docs/         Qamru knowledge base (11 markdown docs)
data/orders.json   fake orders for the order tool
web/index.html     chat page
eval/              20 test questions and the evaluation script
tests/             pytest suite
Dockerfile, render.yaml
```

## Run it locally

You need Python 3.11+ and an [Anthropic API key](https://platform.claude.com).

**Windows (Command Prompt)**
```
git clone https://github.com/onlineabdullah98-droid/Qamru-Customer-Support-RAG-Bot.git
cd Qamru-Customer-Support-RAG-Bot
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
notepad .env
```

**macOS / Linux**
```
git clone https://github.com/onlineabdullah98-droid/Qamru-Customer-Support-RAG-Bot.git
cd Qamru-Customer-Support-RAG-Bot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
nano .env
```

In `.env`, add your `ANTHROPIC_API_KEY` and the support `SUPPORT_WHATSAPP` number (digits only, e.g. `92XXXXXXXXXX`). Then:

```
python -m app.config      # checks your setup
python -m app.ingest      # builds the knowledge base (first run downloads a ~470 MB model)
```

## Use it

- **Chat in the terminal**, and watch each step: `python -m app.agent`
- **Web app**: `uvicorn app.api:app --reload`, then open http://127.0.0.1:8000 (API docs at `/docs`)
- **API**:
  ```
  curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d "{\"message\": \"COD pe kitni fees lagti hai?\"}"
  ```
  Returns `answer`, `session_id` (send it back to continue the conversation), `sources`, `ticket` and `path`.

## Evaluation and tests

```
pytest                      # 38 tests, about 5 seconds, no API key or internet needed
python -m eval.evaluate     # evaluation on 20 questions; writes eval/report.md
```

`eval/questions.json` has 20 questions: 15 policy questions (7 English, 6 Roman Urdu, 2 Urdu), 1 order lookup, 2 that must be escalated and 2 that must be declined (one is a prompt-injection attempt). The script measures:

- **Retrieval hit rate**: is a correct document in the top 4 chunks? Free, no API key.
- **Behaviour**: did the agent answer, look up the order, escalate or decline as expected?
- **Answer correctness**: an LLM judge compares each answer with the expected facts and checks the reply language. Set `JUDGE_MODEL` to judge with a different model.

| Metric (retrieval with the customer's exact words) | Result |
|---|---|
| Hit@1 | 14/15 (93%) |
| Hit@4 | 15/15 (100%), including all Roman Urdu and Urdu questions |

Full-agent results (behaviour, judged correctness, language) are in [`eval/report.md`](eval/report.md) after running the evaluation with an API key.

The tests replace Claude and the vector search with small fakes, and a guard fails any test that tries to call the real API. To check that the tests catch real bugs, the rewrite limit was broken on purpose (`MAX_REWRITES = 0`): 3 tests failed.

## Design decisions

- **A fixed graph, not a free agent loop.** Support needs predictable behaviour. Each path (answer, order, escalate, decline) is explicit, testable and cheap: a greeting costs one LLM call.
- **Translate the query, not the documents.** Roman Urdu was the weakest case in the early retrieval tests, so the router writes a standalone English search query. This also resolves follow-ups like "aur uski fee?". `eval/report.md` compares retrieval with the customer's words and with the router's query.
- **Structured outputs everywhere.** Router, grader, rewriter, generator and judge all return JSON enforced by the API, so the control flow never depends on parsing free text.
- **Citations come from passage IDs.** Claude returns the numbers of the passages it used; the code maps them to real titles and URLs, so the model can't invent a source.
- **Corrective RAG with one retry.** A strict grader, one query rewrite, then escalation. More retries cost more and rarely help when the documents simply don't cover the question.
- **Fixed replies where the LLM adds nothing.** Greetings, order status and escalation messages are templates in three languages.
- **Local embeddings.** Free and private. multilingual-e5-small, multilingual-e5-base and paraphrase-multilingual-MiniLM were compared on 18 questions: similar accuracy, but MiniLM truncates at 128 tokens and e5-base is 2.4x bigger, so e5-small won.
- **Safety basics.** Input length limits, a per-visitor rate limit (20 messages per 10 minutes) to protect the API budget, HTML-escaped output in the chat page (no XSS), CORS limited to qamru.com, secrets only in environment variables.

## Deployment

**Docker**
```
docker build -t qamru-support-agent .
docker run -p 8000:10000 --env-file .env qamru-support-agent
```
The image uses CPU-only PyTorch and downloads the model and builds the knowledge base at build time, so the container starts without downloading anything. Open http://127.0.0.1:8000.

**Render**
1. Push this repo to GitHub.
2. In the Render Dashboard: **New > Blueprint**, select the repo. Render reads `render.yaml`.
3. Enter `ANTHROPIC_API_KEY` and `SUPPORT_WHATSAPP` when asked, then **Apply**.
4. When the deploy finishes, open `https://<your-service>.onrender.com/health`, then the chat page.
5. Set a monthly spend limit for your API key in the Claude Console.

**Memory needs a 2 GB plan.** The app was measured at about 1.2 GB: PyTorch, ChromaDB and the other libraries take about 520 MB before the model even loads. Render's free and 512 MB plans run out of memory, so `render.yaml` uses the `1c-2g` plan. Loading the model in bfloat16 did not reduce memory. Options to fit a smaller plan: a hosted embedding API instead of a local model, or running the model with ONNX Runtime instead of PyTorch.

**Embedding on qamru.com:** the simplest way is an iframe of the deployed chat page:
```html
<iframe src="https://<your-service>.onrender.com" style="width:400px;height:640px;border:0"></iframe>
```

## Limitations

- **Memory and state live in one process.** Conversations are lost on restart, and the rate limit only works with one server instance. Production would use a database-backed checkpointer (Postgres) and Redis.
- **Tickets are stored in a local SQLite file**, which is lost when a Render service is redeployed. Production would use a managed database.
- **Order lookup only needs the ID.** A real system must verify the customer (for example their phone number) before showing order details.
- **The evaluation set is small and written by the developer** after reading the documents, so it is easier than real customer messages. The LLM judge can also be wrong.
- **The documents are a snapshot** of Qamru's policy pages. Some pages (for example service cancellations) have no policy yet, so those questions are escalated.

## What I learned

- How RAG quality depends on chunking: one chunk per section, each starting with "Title > Section", and measuring it with hit@k instead of guessing.
- To check a library's real API instead of assuming: the e5 model's query/passage prefixes are empty in its config, so I add them myself.
- Why routing and query rewriting matter for multilingual users: Roman Urdu was the weakest case for retrieval, so the router turns every question into an English search query.
- How structured outputs make an LLM safe to put inside control flow, and why citations should come from IDs, not from the model's text.
- How to build an agent as a LangGraph state machine with memory, tools and an escalation path, and when a fixed graph beats a free agent loop.
- How to test LLM apps: fake the model in unit tests, check that the tests catch a deliberate bug, and use an LLM judge only for what code can't check.
- That deployment has real constraints: measuring memory showed that a local transformer model does not fit a free 512 MB server.

## Credits

Built by Abdullah Shaikh, with Claude (Anthropic) as a mentor and pair programmer.
