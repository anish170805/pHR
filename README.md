# pHR

HR/IT helpdesk assistant (in development). Policy questions are answered with RAG; employee-specific questions are answered from PostgreSQL through an MCP server. All data is synthetic.

## Status

| Part | State |
|---|---|
| Design docs (`context/`) | Done |
| RAG: ingestion, hybrid retrieval, role filter | Done |
| RAG: evaluation | Partial (Recall@K, Precision@K; 22-query eval + 8 held-out; MRR/nDCG pending) |
| PostgreSQL schema, seed data, roles, RLS | Done |
| MCP server + client | Done, manually checked |
| LangGraph agent: router, RAG/MCP nodes, fixed replies, bounded retries | Implemented (routing eval 13/14 section-11, 5/5 adversarial) |
| LangGraph graph routing, parallel RAG+MCP, response and partial failures | Implemented; 33 focused tests pass |
| LangGraph Agent Service and event emission | Not started |
| FastAPI + JWT, guardrails, voice, frontend | Not started |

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
and reports `SUCCESS`, `PARTIAL`, or `FAILED`. The Agent Service and event
emission are not implemented yet.

## Layout

```
backend/
  db/connection.py     SQLAlchemy engine (DATABASE_URL)
  rag/                 load, chunk, embed, retrieve, evaluate
  mcp/                 server.py, queries.py, client.py
  mcp/scripts/         init_db.py, seed_db.py, verify_db.py
  langgraph_agent/     graph.py, models/, node_logics/, nodes/ (router, branch, response, validation)
  scripts/             test_graph.py, try_graph.py graph CLI checks
  tests/rag/           RAG tests
  tests/langgraph_agent/  route, partial-failure, citation, output and node tests
  utils/               config.py (LLM provider/model config), recreate_collection.py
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

## RAG

```powershell
python backend\rag\pipeline.py --dry-run   # load and chunk only
python backend\rag\pipeline.py             # ingest DATA_DIR into Weaviate
```

- Heading-aware token-based chunking (default 500/75 tokens; configurable via `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_TOKENS` / `CHUNK_TOKEN_ENCODING`), Cohere embeddings (1024 dims).
- Hybrid search: BM25 on `text` and `section_path` + dense vectors, rank fusion, alpha 0.7 (`RETRIEVAL_HYBRID_ALPHA`), top 3 by default.
- Only `active` chunks allowed for the caller's role are returned. A per-query evidence gate computes the best dense cosine similarity over up to 20 candidates (`GATE_CANDIDATES`) and rejects the whole result set when it is below `RETRIEVAL_MIN_SIMILARITY` (default 0.35), then slices to `k`.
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

## Tests

```powershell
# Full backend suite (some tests call live Groq/Cohere/Weaviate)
.\backend\venv\Scripts\python.exe -m pytest backend\tests

# RAG threshold tests only
.\backend\venv\Scripts\python.exe -m pytest backend\tests\rag\test_threshold.py
python backend\tests\rag\test_metrics.py 5

# Graph routes, branch failures, citations, and malformed output (mocked services)
.\backend\venv\Scripts\python.exe -m pytest backend\tests\langgraph_agent\test_graph_contracts.py backend\tests\langgraph_agent\test_partial_failures.py -q

# Local graph fan-out/fan-in check (mocked branches)
.\backend\venv\Scripts\python.exe backend\scripts\test_graph.py
```

`pytest` must be installed in the venv (`pip install pytest`). Live routing tests
require real provider keys in `.env` and a current `GROQ_API_KEY`; they never print
keys. `test_metrics.py` needs live Weaviate/Cohere credentials in `.env`.

## Known gaps

- IT/Admin permissions are still provisional.
- No live MCP/database integration tests; graph authorization behavior is covered with mocked MCP calls.
- MRR and nDCG are not implemented.
- The evidence gate is cosine-only; one calibration unanswerable (travel visas, 0.3898) passes at 0.35.
- Live routing eval: 13/14 section-11 cases and 5/5 adversarial. `"Can I take leave next week?"` returns `['RAG', 'MCP']` instead of `CLARIFY`.
- One stale test (`test_routing_validation.py`) still expects the old `["CLARIFY"]` router-failure fallback instead of `[]`.
- Agent Service/event emission, FastAPI, guardrails, voice, and frontend are not built yet.
