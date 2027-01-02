# pHR: AI Employee Helpdesk

An HR and IT helpdesk with text chat and live voice. Policy questions are answered with RAG and cited sources; questions about your own records are read from PostgreSQL through an MCP server. All data is synthetic.

[![Next.js](https://img.shields.io/badge/Frontend-Next.js-000000?logo=next.js&logoColor=white)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C)](https://langchain-ai.github.io/langgraph/)
[![PostgreSQL](https://img.shields.io/badge/Data-PostgreSQL-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![LiveKit](https://img.shields.io/badge/Voice-LiveKit-00A8E8)](https://livekit.io/)

## Demo

Watch the product walkthrough: **[pHR demo video](https://drive.google.com/file/d/1_tyr0mSWxan4KkpWvHU-DJtUdAJCOWed/view?usp=drive_link)**

## Contents

- [Features](#features)
- [Tech stack](#tech-stack)
- [Architecture](#architecture)
- [Agent flowchart](#agent-flowchart)
- [Folder structure](#folder-structure)
- [How to run](#how-to-run-windows-powershell)
- [Latency and startup](#latency-and-startup)
- [Tickets](#tickets)
- [Chat history](#chat-history-text-only)
- [PII and redaction](#pii-and-redaction)
- [Tests](#tests)
- [Documentation](#documentation)

## Features

- **Text chat** with live progress, tool activity, and policy citations
- **Persistent chat history**: conversations are stored in PostgreSQL, listed in a sidebar, and can be reopened and continued
- **Voice mode**: the agent greets first, with live transcript, waveform, and mute/stop controls
- **Low-latency first turn**: background startup warmup, reused RAG connections, and one persistent MCP stdio process
- **Concise, direct answers**: no filler acknowledgements such as “Good question.” before replies
- **Unified agent and security pipeline** for both text and voice
- **Role-based access control** for Employee, HR, IT, and Admin roles
- **Helpdesk tickets**: raise HR or IT tickets by text or voice, with explicit user confirmation
- **Defense in depth**: input guardrails (validation, prompt-injection detection, PII redaction, rate limits) and output checks (schema validation, citation checks, prompt-leak detection, PII redaction)

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | Next.js, LiveKit client |
| Backend | FastAPI |
| Agent | LangGraph, NeMo Guardrails |
| Voice | LiveKit Agents (VAD, STT, TTS, turn detection) |
| Retrieval | Weaviate Cloud (dense + BM25), Cohere embeddings |
| Data | Neon PostgreSQL with row-level security, FastMCP server |
| LLMs | Gemini, Groq, NVIDIA NIM (primary + fallback) |

## Architecture

```mermaid
flowchart LR
    U([Employee]) --> FE[Next.js web app]
    FE -->|"REST + SSE"| API[FastAPI backend]
    FE <-->|"audio + data"| LK[LiveKit Cloud]
    LK <--> W[Voice worker]
    W -->|"internal endpoint"| API
    API --> SEC[Security pipeline]
    SEC --> AG[LangGraph agent]
    AG --> RAG[(Weaviate policies)]
    AG --> MCP[MCP server]
    MCP -->|read-only| DB[(PostgreSQL)]
    API -->|"auth and sessions"| DB
    AG --> LLM[LLM providers]
```

The browser only talks to FastAPI through a same-origin Next.js proxy, which blocks `/internal/*`. Identity and role come from the authenticated session, never from the message.

## Agent flowchart

```mermaid
flowchart TD
    A([Message: text or voice]) --> B["Validate input and rate limit"]
    B --> C{"Prompt injection?"}
    C -->|yes| X([Fixed refusal])
    C -->|no| D[Redact PII]
    D --> E{Intent router}
    E -->|"small talk, clarify, reject"| F[Fixed reply]
    E -->|ticket| T["Collect, confirm, create ticket"]
    T --> K
    E -->|policy| G["RAG retrieval (role filtered)"]
    E -->|own records| H[MCP tool call]
    E -->|both| I["RAG + MCP in parallel"]
    G --> J["Generate grounded answer"]
    H --> J
    I --> J
    F --> K[Validate output]
    J --> K
    K -->|fail| L([Safe error])
    K -->|pass| M["Validate schema and citations, redact PII"]
    M --> N([Reply on screen, spoken in voice mode])
```

The compiled LangGraph graph (regenerate with `python backend\scripts\show_graph.py` from the project root or `python scripts\show_graph.py` from `backend`):

![Compiled LangGraph agent graph](assets/langgraph_agent.png)

## Folder structure

```
pHR/
├── backend/
│   ├── app/
│   │   ├── auth/            login, JWT, CSRF, roles
│   │   ├── chat/            streaming chat API
│   │   ├── security/        input and output guardrails
│   │   ├── voice/           voice sessions, internal endpoint, LiveKit worker
│   │   ├── startup_warmup.py background warmup for agent, guard, RAG, and MCP
│   │   └── main.py          FastAPI entry point
│   ├── db/                  connection, ticket and conversation stores, migrations
│   ├── langgraph_agent/     graph, nodes, routing, prompts
│   ├── mcp/                 MCP server, client, DB scripts
│   ├── rag/                 load, chunk, embed, retrieve, evaluate
│   ├── services/            agent service, persistent and in-memory session context
│   ├── tests/
│   └── utils/               LLM config, timing, and helpers
├── frontend/
│   └── app/
│       ├── api/backend/     proxy to FastAPI
│       ├── components/      app shell, chat sidebar, text chat, voice mode, waveform
│       └── page.tsx
├── assets/                  diagrams and images used in this README
├── data/
│   ├── policies/            HR and IT policy documents
│   └── database/            schema, row-level security, seed data
└── .env.example
```

## How to run (Windows, PowerShell)

### Prerequisites

- Python 3.11
- Node.js
- Neon PostgreSQL (or local PostgreSQL 14+)
- Accounts and API keys for Weaviate Cloud, Cohere, LiveKit, Google AI, Groq, and NVIDIA

### 1. Install dependencies

```powershell
cd D:\pHR
python -m venv backend\venv
.\backend\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
cd frontend
npm install
cd ..
```

### 2. Configure environment

```powershell
Copy-Item .env.example .env
```

Fill in `.env`. For local development, check these settings:

| Setting | Value |
|---|---|
| `COOKIE_SECURE` | `false` (local HTTP) |
| `JWT_SECRET`, `CSRF_SECRET`, `INTERNAL_SERVICE_TOKEN` | Random secrets, see below |
| `DATABASE_URL` | Neon pooled (`-pooler`) URL; `postgresql://` is normalized to `postgresql+psycopg://` |
| `DATABASE_URL_UNPOOLED` | Neon unpooled URL (migrations and session-level advisory locks) |
| `MCP_DATABASE_URL` | Read-only `phr_mcp_ro` role on the Neon pooled host |
| `SEED_USER_PASSWORD` | 12+ characters |
| Service keys | `WEAVIATE_URL`, `WEAVIATE_API_KEY`, `COHERE_API_KEY`, `LIVEKIT_*`, `GOOGLE_API_KEY`, `GROQ_API_KEY`, `NVIDIA_API_KEY` |

Generate each secret with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

### 3. Set up the database (once)

The app expects a Neon project with its **pooled** connection string in
`DATABASE_URL` and its **unpooled** connection string in
`DATABASE_URL_UNPOOLED`. Both need `?sslmode=require`. Schema creation,
migrations, and session-level advisory locks use the unpooled connection;
normal app traffic uses the pooler (with psycopg prepared statements disabled
for PgBouncer compatibility).

In the Neon SQL Editor (or `psql` with the unpooled URL), create the read-only
MCP role:

```sql
CREATE ROLE phr_mcp_ro LOGIN PASSWORD 'REPLACE_WITH_A_STRONG_PASSWORD';
```

Create and seed the tables from the project root:

```powershell
python backend\mcp\scripts\init_db.py
python backend\mcp\scripts\seed_db.py
python backend\mcp\scripts\verify_db.py
```

Grant read-only access in the Neon SQL Editor:

```sql
GRANT CONNECT ON DATABASE neondb TO phr_mcp_ro;
GRANT USAGE ON SCHEMA public TO phr_mcp_ro;
GRANT SELECT ON employees, leave_balances, leave_requests TO phr_mcp_ro;
ALTER ROLE phr_mcp_ro SET default_transaction_read_only = on;
```

Put that role's password into `MCP_DATABASE_URL` using the pooled host, then
apply row-level security by running `data\database\rls.sql` in the Neon SQL
Editor (or via `psql` with the unpooled connection string).

For local PostgreSQL instead of Neon, create `phr_app` / `phr_mcp_ro` on
`phr_db`, put the local URLs in `.env`, and leave `DATABASE_URL_UNPOOLED`
unset; direct operations fall back to `DATABASE_URL`.

### 4. Load the policies (once)

```powershell
python backend\rag\pipeline.py
```

### 5. Start the app

Use three terminals. Activate the virtual environment in the first two.

```powershell
# Terminal 1: API (http://localhost:8000)
cd D:\pHR\backend
uvicorn app.main:app --reload

# Terminal 2: voice worker
cd D:\pHR\backend
python -m app.voice.worker dev

# Terminal 3: web app (http://localhost:3000)
cd D:\pHR\frontend
npm run dev
```

Open http://localhost:3000 and sign in with a seeded account (see `data/database/seed_data.json`; the password is `SEED_USER_PASSWORD`). One persistent MCP server process starts automatically over stdio. The voice worker is only needed for voice mode.

## Latency and startup

On FastAPI startup, a background task warms the LangGraph app and shared security pipeline, builds the NeMo injection guard, initializes the reusable Cohere embedder and Weaviate client (validating the policy collection once), and starts the persistent MCP stdio session. Startup is not blocked on warmup; failures are logged and normal lazy initialization still applies. Warmup is skipped under pytest/TestClient and can be disabled with `PHR_DISABLE_STARTUP_WARMUP=1`.

RAG retrieval reuses one process-wide Weaviate client instead of reconnecting per query, runs blocking retrieval off the event loop, and uses async retry backoff. Watch for `startup_warmup stage=...` and `agent_turn_timing turn=... total_ms=...` logs to compare first-turn and later-turn latency; only fixed stage names and durations are logged, never transcripts, answers, prompts, PII, or secrets.

Voice mode uses `VOICE_FILLER_DELAY_SECONDS` (default `0.6`, overridable in `.env`) before speaking a short filler while waiting for the first backend event.

## Tickets

Tickets are stored in PostgreSQL and managed entirely within pHR.

For an existing database, add the table once (safe to re-run). A fresh database already gets it from `schema.sql`.

```powershell
python backend\db\migrations\apply_tickets.py
```

**Behaviour.** Ask to raise a ticket, or report a fault or HR problem. The agent asks for anything missing, shows a summary, and creates the ticket only after a clear "yes". "No" or "cancel" discards it, a change such as "make it urgent" asks again, and an unrelated message drops the draft. Ask to see the tickets you raised and the agent lists your own open tickets (an unconfirmed draft is dropped). "How do I..." questions are still answered from policy.

**Input** (`create_ticket`, extra fields rejected): `title` (3-120), `description` (10-2000), `category` (`HR`, `IT`), `priority` (`low`, `medium`, `high`, `urgent`).

**Output:** `success`, `ticket_id` (`PHR-1001` onwards), `status`, `category`, `priority`, `message`.

**Persistence.** Table `tickets`, written through `DATABASE_URL`. One transaction takes a per-employee advisory lock, returns a matching open ticket (same category and title, ignoring case) or inserts a new one. For text chats, the unconfirmed draft is stored in the conversation row and survives restarts; voice sessions keep their draft in memory.

**Security.** `employee_id` comes only from the signed-in session. Any role may raise tickets for itself only; there is no new permission. Every read filters by `employee_id`, the MCP role has no access to the table, square brackets are removed from the text, and database errors are never shown.

**Testing.** From `backend\` with the venv active, run `python -m pytest tests\langgraph_agent\test_tickets.py -v` (34 tests using fake LLMs and a fake table). The same behaviour is covered through the real LangGraph wiring.

## Chat history (text only)

Text conversations and their messages are stored in PostgreSQL (`conversations` and `messages`). The sidebar lists the signed-in employee's chats newest first; opening one loads its transcript, and sending a follow-up continues the same `conversation_id`. Voice mode uses the in-memory session store.

For an existing database, add the tables once (safe to re-run). A fresh database already gets them from `schema.sql`.

```powershell
python backend\db\migrations\apply_conversations.py
```

**Behaviour.** Each turn loads only the last `SESSION_MAX_MESSAGES` messages (default 12) into the agent context and keeps the full transcript in the database. A conversation is auto-titled from its first user message. Messages, citations, partial/failed-source flags, and any unconfirmed ticket draft are committed together. Turns on the same conversation are serialized with a PostgreSQL advisory lock.

**Endpoints.** `GET /conversations` lists owned chats, `GET /conversations/{id}/messages` returns the transcript, `PATCH /conversations/{id}` renames it, and `DELETE /conversations/{id}` deletes it. All reads filter by the authenticated `employee_id`; another employee's conversation returns 404. Mutations require the existing Origin and CSRF checks.

**Testing.** Run `python -m pytest tests\chat\test_conversation_history.py -v` (7 tests using a fake conversation table, covering restart continuation, ownership, ticket draft persistence, serialized turns, HTTP sidebar/transcript/mutations, and sidebar ordering). `tests\chat\test_chat_integration.py` covers the in-memory store used by voice.

## PII and redaction

Input messages and generated answers pass through deterministic PII redaction (`backend/app/security/pii.py`). Email addresses, US-style phone numbers, Indian mobile and landline numbers (including `+91`/`0091`, `0`-prefixed mobile and STD-code formats), SSNs, and Luhn-valid payment card numbers are replaced with `[REDACTED_*]` markers. Employee IDs such as `E102`, dates, UUIDs, and ordinary amounts are left unchanged.

Team contacts published in the policy documents remain visible: `finance@acme.example`, `hr@acme.example`, `it-support@acme.example`, `payroll@acme.example`, `security@acme.example`, and the emergency helpdesk number `+91-80-0000-1911`. Every other email address or phone number is redacted. If a policy publishes a new team contact, add it to `_PUBLIC_EMAILS` or `_PUBLIC_PHONES` in `backend/app/security/pii.py`.

Redaction runs before the agent sees the message and before the reply is returned. Stored text-chat history is also redacted, so reopening a chat shows the masked PII.

**Testing.** Run `python -m pytest tests\security\test_pii.py -v`. The redaction sections in [chat.md](chat.md) show the live web-chat behavior for input PII and published IT support contacts.

## Tests

```powershell
cd D:\pHR\backend
.\venv\Scripts\Activate.ps1
python -m pytest tests
```

Some tests call live services and require real API keys in `.env`.

## Documentation

- [chat.md](chat.md): captured conversations from the web chat across Employee, HR, IT, and Admin accounts, including tool activity, sources, and access behavior
- [Demo video](https://drive.google.com/file/d/1_tyr0mSWxan4KkpWvHU-DJtUdAJCOWed/view?usp=drive_link): end-to-end product walkthrough
