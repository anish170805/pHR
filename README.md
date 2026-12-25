# pHR

HR/IT helpdesk assistant (in development). Policy questions are answered with RAG; employee-specific questions are answered from PostgreSQL through an MCP server. All data is synthetic.

## Status

| Part | State |
|---|---|
| Design docs (`context/`) | Done |
| RAG: ingestion, hybrid retrieval, role filter | Done |
| RAG: evaluation | Partial (Recall@K, Precision@K only) |
| PostgreSQL schema, seed data, roles, RLS | Done |
| MCP server + client | Done, manually checked |
| LangGraph agent, FastAPI + JWT, guardrails, voice, frontend | Not started |

## Architecture

```
Policy question   -> RAG: Weaviate (dense + BM25)
Employee question -> MCP client -> MCP server -> PostgreSQL (read-only)
```

The agent that routes between these two is not built yet.

## Layout

```
backend/
  db/connection.py     SQLAlchemy engine (DATABASE_URL)
  rag/                 load, chunk, embed, retrieve, evaluate
  mcp/                 server.py, queries.py, client.py
  mcp/scripts/         init_db.py, seed_db.py, verify_db.py
  tests/rag/           RAG tests
  utils/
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

- Heading-aware chunking (500/75), Cohere embeddings (1024 dims).
- Hybrid search: BM25 on `text` and `section_path` + dense vectors, rank fusion, alpha 0.5, top 3 by default.
- Only `active` chunks allowed for the caller's role are returned.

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

## Known gaps

- RAG roles are `Employee/HR/IT/Admin`; database roles are lowercase. The agent must map them.
- IT/Admin permissions are still provisional.
- No automated MCP or database tests.
- MRR and nDCG are not implemented.
