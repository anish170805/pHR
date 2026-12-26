# pHR

HR/IT helpdesk assistant (in development). Policy questions are answered with RAG; employee-specific questions are answered from PostgreSQL through an MCP server. All data is synthetic.

## Status

| Part | State |
|---|---|
| Design docs (`context/`) | Done |
| RAG: ingestion, hybrid retrieval, role filter | Done (`allowed_roles` field-tokenized; re-ingest required for older collections) |
| RAG: evaluation | Partial (Recall@K, Precision@K; 22-query eval + 8 held-out; MRR/nDCG pending) |
| PostgreSQL schema, seed data, roles, RLS | Done |
| MCP server + client | Done, manually checked |
| LangGraph agent: router, RAG/MCP nodes, fixed replies, bounded retries | Implemented (routing eval 13/14 section-11, 5/5 adversarial) |
| LangGraph graph routing, parallel RAG+MCP, response and partial failures | Implemented; 33 focused tests pass |
| LangGraph Agent Service and session context | Session context implemented and live-tested (10 focused tests pass); event emission not started |
| FastAPI auth + authorization | Login/logout/me, JWT sessions, CSRF, login rate limiting/lockout and centralized RBAC implemented; 43 auth tests pass (AUTH-27–AUTH-35 acceptance, CSRF, rate limiting) and synthetic-account HTTP integration passed |
| Shared backend security pipeline | Implemented and tested (input validation, NeMo injection rail, structured PII redaction, chat rate limit, deterministic output checks) |
| Chat/voice API routes, frontend | Not started; no public `/chat` route exists yet |

## Architecture

```
Policy question   -> RAG: Weaviate (dense + BM25)
Employee question -> MCP client -> MCP server -> PostgreSQL (read-only)
```

The router dispatches RAG-only and MCP-only requests to their own nodes. A
combined request runs both branches concurrently and waits for both before
response generation. When one branch has no usable result, the answer uses the
available branch and discloses the missing source; when neither is usable, the
graph returns a controlled failure. Output validation checks citation integrity
and reports `SUCCESS`, `PARTIAL`, or `FAILED`. `run_agent()` in
`backend/services/agent_service.py` is the single text/voice turn entry point:
it adds bounded in-memory per-conversation history through `SessionStore` and
maps graph state to `AgentResponse`. Event emission and FastAPI chat/voice wiring
are not implemented yet. The authentication app is in `backend/app/`.

## Layout

```
backend/
  app/                 FastAPI entrypoint, config, auth, and shared security pipeline
  db/connection.py     SQLAlchemy engine (DATABASE_URL)
  db/migrations/       additive auth session and credential timestamp migrations
  rag/                 load, chunk, embed, retrieve, evaluate
  mcp/                 server.py, queries.py, client.py
  mcp/scripts/         init_db.py, seed_db.py, verify_db.py
  langgraph_agent/     graph.py, models/, node_logics/, nodes/ (router, branch, response, validation)
  services/            agent_service.py (run_agent), session_store.py (bounded in-memory session context)
  scripts/             test_graph.py, try_graph.py graph CLI checks
  tests/auth/          AUTH-27–AUTH-35 acceptance, CSRF, rate-limit, lockout, RBAC, MCP authorization tests
  tests/security/      input validation, NeMo rail, PII, rate-limit, output, and pipeline tests
  tests/rag/           RAG tests (incl. offline schema check)
  tests/langgraph_agent/  route, partial-failure, citation, output and node tests
  tests/services/      session context tests
  utils/               config.py (LLM provider/model config), recreate_collection.py, verify_collection.py
data/
  policies/            HR and IT policy PDFs
  database/            schema.sql, rls.sql, seed_data.json
context/               design docs, progress.json, file-linking.json
```

Do not add `__init__.py` to `backend/mcp/`: it would shadow the `mcp` SDK.

## Setup (Windows, PowerShell)

Needs Python 3.11, PostgreSQL 14+, a Weaviate Cloud cluster and a Cohere API key.

### 1. Install

```powershell
cd D:\pHR
python -m venv backend\venv
.\backend\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

### 2. Create database and roles

In `psql` as `postgres`:

```sql
CREATE ROLE phr_app LOGIN;
\password phr_app
CREATE DATABASE phr_db OWNER phr_app;
CREATE ROLE phr_mcp_ro LOGIN;
\password phr_mcp_ro
```

### 3. Configure `.env`

Copy `.env.example` to `.env` and set:

```env
APP_ENV=development
DATABASE_URL=postgresql+psycopg://phr_app:APP_PASS@localhost:5432/phr_db
MCP_DATABASE_URL=postgresql+psycopg://phr_mcp_ro:RO_PASS@localhost:5432/phr_db
SEED_USER_PASSWORD=   # 12+ characters
WEAVIATE_URL=
WEAVIATE_API_KEY=
COHERE_API_KEY=
```

### 4. Create tables and seed

```powershell
python backend\mcp\scripts\init_db.py
python backend\mcp\scripts\seed_db.py
python backend\mcp\scripts\verify_db.py
```

### 5. Grants and row-level security

In `psql` as `postgres`:

```sql
\c phr_db
GRANT CONNECT ON DATABASE phr_db TO phr_mcp_ro;
GRANT USAGE ON SCHEMA public TO phr_mcp_ro;
GRANT SELECT ON employees, leave_balances, leave_requests TO phr_mcp_ro;
ALTER ROLE phr_mcp_ro SET default_transaction_read_only = on;
```

Then:

```powershell
psql -U phr_app -d phr_db -h localhost -f data\database\rls.sql
```

If `psql` is not on PATH, use `& "C:\Program Files\PostgreSQL\<version>\bin\psql.exe"`.

## Authentication and authorization

Implemented in `backend/app/auth/` and wired through `backend/app/main.py`:

- Endpoints: `GET /auth/csrf`, `POST /auth/login`, `POST /auth/logout`, `GET /auth/me`.
- Argon2id password hashes; short-lived HS256 JWT in an HttpOnly cookie with issuer,
  audience, expiry and session-id validation against server-side `auth_sessions`.
- Login failures return a generic `401`; disabled accounts and locked accounts are
  rejected. Five failed passwords lock the account for 15 minutes (configurable).
- Per-IP login limit: 5 attempts/minute (configurable), returning `429` with `Retry-After`.
- CSRF: login and logout require exact configured `Origin` and matching `X-CSRF-Token`;
  login CSRF is bound to the pre-login flow and rotated to the JWT session on success.
  Cookie-authenticated state-changing routes use `get_current_user_for_state_change`
  (authentication + Origin + session-bound CSRF).
- Logout revokes the server-side session and clears both cookies; replayed tokens fail.
- Roles: Employee, HR, IT, Admin permissions are centralized in `app/auth/permissions.py`.
  Role is always read from PostgreSQL for each authenticated request. Privileged endpoints
  and unauthorized cross-employee records return `403`; non-owned/nonexistent conversations
  return `404`.
- `.env` settings (`JWT_SECRET`, `CSRF_SECRET`, cookie names/flags, JWT TTL, lockout and
  login rate limit) are documented in `.env.example`.

## RAG

```powershell
python backend\rag\pipeline.py --dry-run   # load and chunk only
python backend\rag\pipeline.py             # ingest DATA_DIR into Weaviate
```

- Heading-aware token-based chunking (default 500/75 tokens; configurable via `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_TOKENS` / `CHUNK_TOKEN_ENCODING`), Cohere embeddings (1024 dims).
- Hybrid search: BM25 on `text` and `section_path` + dense vectors, rank fusion, alpha 0.7 (`RETRIEVAL_HYBRID_ALPHA`), top 3 by default.
- Only `active` chunks allowed for the caller's role are returned. `allowed_roles` uses Weaviate `Tokenization.FIELD`, so single-word role values such as `IT` are kept exact and not dropped as English stopwords. Collections created with the previous word-tokenized schema are rejected on access and must be recreated and re-ingested (`recreate_collection.py` + `pipeline.py`).
- A per-query evidence gate computes the best dense cosine similarity over up to 20 candidates (`GATE_CANDIDATES`) and rejects the whole result set when it is below `RETRIEVAL_MIN_SIMILARITY` (default 0.35), then slices to `k`.
- Live role-filter check after re-ingest: all roles retrieve open HR/IT queries; IT retrieves restricted `IT-101`/`IT-102` chunks; Employee requests for restricted content return only general-role chunks or no results. Use `python backend\utils\verify_collection.py <old> <new>` for a read-only chunk comparison after migration.
- After changing chunking settings, delete and re-ingest the collection:
  ```powershell
  python backend\utils\recreate_collection.py
  python backend\rag\pipeline.py
  ```

### Retrieval evaluation

```powershell
python backend\tests\rag\test_metrics.py 5   # or 3
```

Evaluates 12 answerable + 10 unanswerable queries plus 8 held-out paraphrases, logs best cosine per query, compares dense / BM25 / hybrid alpha 0.5 vs 0.7, and sweeps the per-query gate. At k=5: dense P@5 0.73 / R@5 1.00, BM25 0.60 / 0.96, hybrid alpha 0.7 0.68 / 1.00. At gate 0.35 all 12 answerable queries and all 8 held-out checks pass; 9/10 calibration unanswerables are rejected (the travel-visa query at 0.3898 passes).

## MCP server

| Tool | Allowed roles |
|---|---|
| `get_my_profile` | all |
| `get_my_leave_balance` | employee, hr, admin |
| `get_my_leave_history` | employee, hr, admin |
| `get_my_leave_request_status` | employee, hr, admin (own requests) |
| `get_employee_leave_balance` | hr, admin |

```powershell
python backend\mcp\client.py E102        # manual check as employee E102
```

Security:

- Identity is passed in request `_meta`, never as a model-visible argument.
- The caller's role is read from the database.
- Parameterized queries, read-only DB role, row-level security.
- Errors are codes only: `FORBIDDEN`, `NOT_FOUND`, `INVALID_ARGUMENT`, `UPSTREAM_ERROR`.

Uses the official `mcp` SDK 1.x (`>=1.23,<2`); 2.x renames `FastMCP` and needs code changes.

Checked manually: employee reads own profile, balance and history; employee is refused another's balance; HR lookup works. `get_my_leave_request_status` is not yet tested.

## LLM configuration

Defaults configured in `backend/utils/config.py` and loaded from `.env`:

| Role | Provider | Model |
|---|---|---|
| Router | `groq` | `openai/gpt-oss-20b` |
| Primary answer | `gemini` | `gemini-3.5-flash` |
| Fallback answer | `nvidia` (NIM) | `nemotron` |

LangChain chat models are created by `configure_llms()` / `build_chat_model()` in
that module (`ChatGroq`, `ChatGoogleGenerativeAI`, and `ChatOpenAI` pointed at the
NVIDIA NIM OpenAI-compatible endpoint). The Groq base URL is `https://api.groq.com`
(the SDK appends `/openai/v1`).

Router behavior: structured `RouteDecision`, application-side route-combination
validation, up to three total LLM attempts for transient failures or bad output
(`ROUTER_MAX_ATTEMPTS`, default `3`), no provider-SDK retry layer, empty `routes`
on controlled failure (validation reason for bad output, unavailable reason for
provider errors), and type-only LLM error logs. MCP tool and RAG retrieval node
calls are also bounded to three total attempts for transient failures. Terminal replies for
`REJECT`/`CLARIFY`/failure come from `fixed_response.py` with empty citations.

Provider fields, API keys (`GROQ_API_KEY`, `GOOGLE_API_KEY`, `NVIDIA_API_KEY`),
base URLs, temperature, and timeout are configurable via `.env`; see
`.env.example` for bounded attempt settings.

## Session context

`backend/services/agent_service.py` wraps graph execution with
`backend/services/session_store.py`, keyed by `conversation_id`:

- Single-process, in-memory, not durable or shared between instances.
- Owner check (`SessionAccessError`, map to 404), per-conversation lock, lazy
  cleanup per turn plus periodic sweep via `SessionStore.lifecycle()` (run in
  FastAPI lifespan; wipes sessions on shutdown).
- `clear()` ends one conversation, `clear_employee()` ends all of an employee's
  sessions (logout), `clear_all()` wipes everything. A session closed mid-turn
  does not append history.
- History is bounded by `SESSION_MAX_MESSAGES` (default 12),
  `SESSION_MAX_MESSAGE_CHARS` (default 1000), `SESSION_TTL_SECONDS` (default
  1800), `SESSION_MAX_SESSIONS` (default 1000), and
  `SESSION_CLEANUP_INTERVAL_SECONDS` (default 60); see `.env.example`.
- Failed, blocked, and `REJECT` turns are not remembered. Role changes reset the
  session. Context is never trusted for identity, authorization, or evidence.

Live-tested with real Gemini/MCP/PostgreSQL: multi-turn continuation, TTL expiry
and sweep, lifecycle wipe on exit, and mid-turn logout via `clear_employee()`.

## Tests

```powershell
# Auth acceptance (AUTH-27–AUTH-35, CSRF, rate limiting, RBAC)
.\backend\venv\Scripts\python.exe -m pytest backend\tests\auth -q

# Full backend suite (some tests call live Groq/Cohere/Weaviate)
.\backend\venv\Scripts\python.exe -m pytest backend\tests

# RAG threshold tests only
.\backend\venv\Scripts\python.exe -m pytest backend\tests\rag\test_threshold.py
.\backend\venv\Scripts\python.exe -m pytest backend\tests\rag\test_schema.py -q
python backend\tests\rag\test_metrics.py 5

# Agent Service session context (mocked graph)
.\backend\venv\Scripts\python.exe -m pytest backend\tests\services\test_session_context.py -q

# Shared security pipeline, auth, graph contracts, and session context
.\backend\venv\Scripts\python.exe -m pytest backend\tests\security backend\tests\auth backend\tests\langgraph_agent\test_context.py backend\tests\langgraph_agent\test_mcp_selection.py backend\tests\langgraph_agent\test_graph_contracts.py backend\tests\langgraph_agent\test_partial_failures.py backend\tests\services\test_session_context.py -q

# Graph routes, branch failures, citations, and malformed output (mocked services)
.\backend\venv\Scripts\python.exe -m pytest backend\tests\langgraph_agent\test_graph_contracts.py backend\tests\langgraph_agent\test_partial_failures.py -q

# Local graph fan-out/fan-in check (mocked branches)
.\backend\venv\Scripts\python.exe backend\scripts\test_graph.py
```

`pytest` must be installed in the venv (`pip install pytest`). Live routing tests
require real provider keys in `.env` and a current `GROQ_API_KEY`; they never print
keys. `test_metrics.py` needs live Weaviate/Cohere credentials in `.env`.

## Known gaps

- The approved role matrix is implemented centrally. IT asset permissions remain unavailable because the MCP server has no asset operations; HR-103 retains its document-level HR/IT/Admin RAG exception.
- No live MCP/database integration tests; graph authorization behavior is covered with mocked MCP calls.
- MRR and nDCG are not implemented.
- The evidence gate is cosine-only; one calibration unanswerable (travel visas, 0.3898) passes at 0.35.
- Live routing eval: 13/14 section-11 cases and 5/5 adversarial. `"Can I take leave next week?"` returns `['RAG', 'MCP']` instead of `CLARIFY`.
- Live IT-role retrieval ranking quirks: restricted `IT-102` Triage outranks the `IT Support Policy > Ticket priority` section for a P1 response-time query; `How often are laptops replaced?` drops `Hardware Policy > Hardware replacement` from the IT top 3; `How do I raise an IT support ticket?` ranks the exact section second.
- The shared Agent Service security pipeline is implemented, but no public FastAPI `/chat` route or voice route exists yet. Chat rate limiting is process-local; voice-session/history route limits, shared multi-worker rate storage, concurrency limits, request timeouts, Agent Service event emission, voice, and frontend remain pending. PII detection currently covers email, phone, SSN, and Luhn-valid payment-card patterns; it does not identify names or arbitrary contextual PII. NeMo injection tests use the real NeMo rail with a deterministic fake model; a live provider-backed injection evaluation has not been run. Auth acceptance tests (`backend/tests/auth`, 43 passed) cover AUTH-27–AUTH-35, CSRF and login rate limiting with mocked/in-memory persistence; live login/logout/revocation and inactive-account checks passed. Account-lockout threshold tests use a mocked transaction to avoid locking a live synthetic account. The complete backend test suite has not been run.
