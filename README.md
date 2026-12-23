# pHR

HR/IT helpdesk assistant (in development). Policy questions are answered with RAG. Employee-specific questions will be answered from PostgreSQL through an MCP server (not started yet). All data is synthetic.

## Status

| Part | State |
|---|---|
| Design docs (`context/`) | Done |
| RAG: ingestion, hybrid retrieval, role filter | Done |
| RAG: evaluation | Partial (Recall@K, Precision@K only) |

## Architecture

```
Policy question -> RAG: Weaviate (dense + BM25)
```

## Layout

```
backend/
  rag/                 load, chunk, embed, retrieve, evaluate
  tests/rag/           RAG tests
  utils/               Weaviate collection helper
data/
  policies/            HR and IT policy PDFs
  policy_master_spec.pdf, validation_report.pdf   reference only, not ingested
```

## Setup (Windows, PowerShell)

Needs Python 3.11, a Weaviate Cloud cluster and a Cohere API key.

### 1. Install

```powershell
cd D:\pHR
python -m venv backend\venv
.\backend\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

### 2. Configure `.env`

Copy `.env.example` to `.env` and set at least:

```env
WEAVIATE_URL=
WEAVIATE_API_KEY=
COHERE_API_KEY=
```

### 3. Ingest policies

```powershell
python backend\rag\pipeline.py --dry-run   # load and chunk only
python backend\rag\pipeline.py             # ingest DATA_DIR into Weaviate
```

- Heading-aware chunking (500/75), Cohere embeddings (1024 dims).
- Hybrid search: BM25 on `text` and `section_path` + dense vectors, rank fusion, alpha 0.5, top 3 by default.
- Only `active` chunks allowed for the caller's role are returned.

## Known gaps

- Evaluation currently reports Recall@K and Precision@K only; MRR and nDCG are not implemented.
