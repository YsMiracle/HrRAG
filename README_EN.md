**English** | [简体中文](README.md)

# HrRAG (Epistis) — Hierarchical Retrieval-Augmented Q&A Platform for Standards Documents

HrRAG is an open-source RAG question-answering and evaluation platform built for **standards & specification documents** (e.g., national-standard PDFs).
It parses PDFs into a hierarchical knowledge base (document → chapter → clause/table, aka *PageIndex*),
then combines vector recall, keyword search, attribute routing, and knowledge-graph retrieval (GraphRAG) with reranking
to deliver high-quality answers with traceable page/clause-level evidence.

> **Runs end-to-end with a single model API key** (Alibaba Cloud Model Studio / DashScope by default).
> Uses local Chroma vector store + SQLite by default — zero external service dependencies; pgvector / PostgreSQL / Redis are all optional.

## Features

- **Knowledge base building**: PDF upload → VLM page parsing → hierarchical chunking (clauses/tables) → vectorization; supports incremental builds and multi-KB isolation
- **Hybrid retrieval QA**: vector recall + keyword index + attribute routing + GraphRAG retrieval, reranked, streamed via SSE
- **Answer traceability**: clause-level evidence citations with page-image highlight localization (local OCR row matching, zero extra API cost); page screenshots are stored locally by default (`data/page_images/`, served via signed backend endpoint), OSS storage optional
- **Evaluation center**: batch test-case evaluation, multi-model comparison, LLM-as-judge scoring, retrieval context export for analysis
- **Model management**: freely switch OpenAI-compatible endpoints (Model Studio / OpenAI / DeepSeek / local vLLM, etc.) with a visual admin UI
- **Engineering**: Redis caching (optional, auto-fallback to in-process LRU), startup warm-up, full-chain LLM logging, permission management

## Architecture

**End-to-end RAG knowledge-query architecture** (intent routing · dual-lane knowledge bases · retrieval · answering · evaluation):

![RAG full-chain knowledge query architecture](docs/architecture.png)

```mermaid
graph TB
    A[React + Vite Frontend] --> B[FastAPI Backend]
    B --> C[Retrieval Engine: Vector + Keyword + Attribute Routing + GraphRAG]
    C --> D[(Vector Store: Chroma by default / pgvector optional)]
    B --> E[(App DB: SQLite by default / PostgreSQL optional)]
    B --> F[LLM Service: OpenAI-compatible API<br/>Alibaba Cloud Model Studio by default]
    B --> G[KB Building: PDF → PageIndex → Vectorization]
```

## Results Highlights

Platform capabilities are validated by **4 ablation groups × 2,000 questions** and **6 comparative groups × 100 questions** (10,000+ LLM-as-judge verdicts in total, same judge model and criteria):

| Experiment | Result |
|------------|--------|
| Small model + full RAG chain vs strongest web-search LLM | Accuracy **83% vs 55%** (+28pp), hallucination rate **2% vs 36%**, quality score 7.33 vs 3.94 |
| Wiki intent routing (ablation-verified) | Net accuracy gain **+7.9pp** (per-question win/loss 590 : 215) |
| A-RAG agentic second-round recall (ablation-verified) | Net accuracy gain **+3.2pp** (per-question win/loss 459 : 227) |
| GraphRAG independent chain (ablation-verified) | Accuracy **+11.0pp** (high precision, high cost: 86.4% success rate, ×3.6 latency) |
| Stability | **99.08%** success rate over 8,000 real calls; zero empty answers on main API successful samples |

> Web-search direct answering suffers 36%–51% hallucination on numeric table-lookup questions (stale data / mixed sources / fabrication),
> which is unacceptable for industrial numeric scenarios; the platform's four-step traceability chain
> (inline 【Source N】 citations → source-number mapping → evidence images → original-page localization) keeps every number auditable.

## Quick Start

### Option 1: Docker Compose (recommended)

```bash
# 1. Configure the model API key
cp backend/.env.example backend/.env
# Edit backend/.env and set LLM_API_KEY (Model Studio key: https://bailian.console.aliyun.com/)

# 2. Build and start
docker compose up -d --build

# 3. Open
#   Web:       http://localhost:8080
#   API docs:  http://localhost:8000/docs
```

> Build faster in China: uncomment the `PIP_INDEX_URL` / `NPM_REGISTRY` build args in docker-compose.yml.

### Option 2: Windows one-click scripts

```bat
:: 1. Copy backend\.env.example to backend\.env and set LLM_API_KEY
:: 2. Run in a terminal or double-click:
start_server.bat      :: backend (auto-installs deps, http://localhost:8000)
start_frontend.bat    :: frontend (auto npm install, http://localhost:5173)
```

### Option 3: Manual start (cross-platform)

```bash
# Backend (Python 3.10+)
cd backend
pip install -r requirements.txt
cp .env.example .env        # set LLM_API_KEY
python server.py --host 0.0.0.0 --port 8000

# Frontend (Node 18+)
cd frontend
npm ci
npm run dev                 # http://localhost:5173 (/api proxied to 8000)
```

### Default Accounts

Local accounts are created automatically on first startup (change the passwords for production):

| Account | Password | Role | Password env var |
|---------|----------|------|------------------|
| admin | admin123 | Administrator | `ADMIN_INITIAL_PASSWORD` |
| demo | demo123 | Regular user | `DEMO_INITIAL_PASSWORD` |

### First Run

1. Log in as admin → "Knowledge Base" → upload standard PDFs → build the knowledge base (VLM parsing + vectorization)
2. Once built, go to "Chat" and ask questions — answers come with clause/page-level evidence
3. Use the "Evaluation Center" to run batch test cases and compare models

## Model Configuration

All models default to [Alibaba Cloud Model Studio](https://bailian.console.aliyun.com/) (DashScope) OpenAI-compatible endpoints —
**you only need to set `LLM_API_KEY` in `backend/.env`**:

| Purpose | Env var | Default model |
|---------|---------|---------------|
| Main QA model | `LLM_MODEL` | qwen-plus |
| Embedding | `EMBED_MODEL` | text-embedding-v4 |
| Rerank | `RERANK_MODEL` | gte-rerank-v2 |
| PDF page parsing (VLM) | `VLM_MODEL` | qwen-vl-plus |
| Query understanding | `QUERY_LLM_MODEL` | qwen-flash |
| Evaluation judge | `EVAL_MODEL` | qwen-plus |

To switch providers: set `LLM_API_BASE` (any OpenAI-compatible endpoint) and the model names,
or configure visually in the admin UI under "Model Access". Config priority: Nacos (optional) > environment variables > `backend/.env` > code defaults.
The frontend model dropdown is generated dynamically from the actual configuration: custom `LLM_MODEL` etc. automatically appear first;
for non-DashScope endpoints only the actually configured models are listed, avoiding unavailable options.

## Optional Integrations

All optional integrations are **disabled by default** and degrade gracefully when unconfigured — core features are unaffected:

| Integration | Purpose | How to enable |
|-------------|---------|---------------|
| pgvector | Production-grade vector store (replaces local Chroma) | `docker compose --profile pgvector up -d`, set `VECTOR_STORE_BACKEND=polar` + `POLARDB_*` in `.env` |
| PostgreSQL app DB | Replaces SQLite (sessions/users/eval history) | Set `APP_DB_HOST` etc. in `.env` |
| Redis | Cross-process cache / queues | Set `REDIS_URL` in `.env` (auto-fallback to in-process LRU when unreachable) |
| Nacos | Config center (centralized sensitive config) | Set `NACOS_SERVER` etc. in `.env` |
| Alibaba Cloud OSS | Bulk KB source-file import / OSS storage for page images (optional; local by default) | Set `OSS_*` in `.env`; for page images via OSS also set `PAGE_IMAGE_STORAGE=oss` |

## Cloud Resource Integration (Alibaba Cloud)

With cloud resources available, **no code changes are needed** — just fill in `backend/.env` (or push via Nacos) per the table below:

| Cloud resource | Configuration | Notes |
|----------------|---------------|-------|
| Model Studio (DashScope) | `LLM_API_KEY` | Pre-adapted by default — just set the key |
| PolarDB PostgreSQL / RDS PostgreSQL | `VECTOR_STORE_BACKEND=polar` + `POLARDB_HOST/PORT/DATABASE/USER/PASSWORD/SCHEMA` | Requires the pgvector extension; tables are auto-created on first connect (account needs schema-level CREATE privilege); `POLARDB_VECTOR_DIM` must match the embedding model dimension (text-embedding-v4 = 1024) |
| Same as above (app DB) | `APP_DB_HOST/PORT/NAME/USER/PASSWORD` | Sessions/users/eval history; may share the instance with the vector store; auto-falls back to SQLite when unreachable |
| MSE Nacos / self-hosted Nacos | `NACOS_SERVER/NAMESPACE/DATA_ID/GROUP` + auth (`NACOS_USERNAME/PASSWORD` or MSE RAM `NACOS_AK/NACOS_SK`) | See the YAML structure at the top of `backend/nacos_config.py`; priority Nacos > env vars > .env; auto-degrades when unreachable |
| Cloud Redis / Tair | `REDIS_URL=redis://:password@host:6379/0` | Auto-fallback to in-process LRU when unreachable |
| OSS | `OSS_ENDPOINT/OSS_BUCKET/OSS_ACCESS_KEY/OSS_ACCESS_SECRET` | Bulk source-file import / uploaded-file persistence; page images stored locally by default, set `PAGE_IMAGE_STORAGE=oss` to upload to OSS |
| Tablestore (optional) | `pip install -r requirements-extras.txt` + Nacos `page_snapshot.ots` | Page-snapshot traceability (written by an external OCR platform); local rendering by default |

**Integration notes**

- **Network address selection**: VPC internal addresses are only reachable within the same VPC (use them for ECS/ACK deployments — low latency, no traffic fees);
  machines outside the VPC (e.g., your local dev box) must use the instance's **public address** with an IP whitelist. The two are not interchangeable.
- **Connection limits**: for multi-replica deployments, ensure `replicas × POLARDB_VECTOR_POOL_MAX < max_connections`
  (same for the app DB pool `APP_DB_POOL_SIZE`).
- **Data migration**: to switch from local SQLite to a remote PG app DB after running locally, use
  `python backend/migrate_sqlite_to_polardb.py` to import historical data (users/sessions/evaluations).
- **Container deployment (ECS Docker / ACK)**: frontend and backend Dockerfiles are ready; health check at `GET /api/health`;
  mount a persistent volume for the backend data directory `/app/data` (Chroma/SQLite/uploads);
  inject sensitive config via environment variables or Nacos — never bake it into the image.

## Project Structure

```
├── backend/               # FastAPI backend
│   ├── server.py          # Service entry point
│   ├── config.py          # Global config (.env / env vars / Nacos)
│   ├── app/               # Routes, auth, app database
│   ├── knowledge_base/    # PDF parsing, PageIndex, page images
│   ├── kb_framework/      # Incremental knowledge-base build framework
│   ├── retrieval/         # Hybrid retrieval engine
│   ├── graph_rag/         # Knowledge-graph build & retrieval
│   ├── evaluation/        # Evaluation center
│   ├── vector_store/      # Vector store abstraction (chroma / polar backends)
│   ├── infra/             # Cache, queues and other infrastructure
│   └── .env.example       # Config template (copy to .env)
├── frontend/              # React + Vite + TypeScript frontend
├── docs/                  # Architecture diagram & doc assets
├── docker-compose.yml     # One-command deploy (backend + frontend + optional pgvector)
├── start_server.bat       # Windows one-click backend start
└── start_frontend.bat     # Windows one-click frontend start
```

## API Documentation

After the service is up, visit `http://localhost:8000/docs` (Swagger UI).
All `/api/*` endpoints require a Bearer Token (obtained via login, valid 24 hours by default;
the local page-image endpoint `/api/kb/page-image/*` is exempt and uses its own HMAC signature check),
and support programmatic access: Q&A, retrieval context, recall, knowledge-base file management, etc.

## Tech Stack

- **Backend**: Python / FastAPI / SQLAlchemy / ChromaDB / pgvector / NetworkX / PyMuPDF / RapidOCR
- **Frontend**: React 18 / TypeScript / Vite / ECharts
- **Deployment**: Docker Compose / Nginx

## License

[MIT](LICENSE)
