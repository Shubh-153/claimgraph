# ClaimGraph

**Scientific Claim-Graph Explorer, GraphRAG Copilot & Thesis Gap Finder**

ClaimGraph turns arXiv research papers in a focused subfield (**LLM Post-Training Quantization** — covering GPTQ, AWQ, SmoothQuant, QLoRA, LLM.int8(), PB-LLM, ARB-LLM, FPTQ, AWEQ, and MXFP) into an auditable knowledge graph of atomic claims connected by `SUPPORTS`, `CONTRADICTS`, and `CONDITIONAL_NUANCE` relationships, powered by Google Gemini (`google-genai`), Neo4j, PostgreSQL (`pgvector`), Celery/Redis, FastAPI, and React 19.

---

## Key Capabilities

- **Graph Explorer & Evidence Inspector**: Interactive SVG knowledge graph (`Paper`, `Claim`, `Method`, `Dataset` nodes; color-coded `SUPPORTS`, `CONTRADICTS`, and `CONDITIONAL_NUANCE` edges) with year/method/dataset/contradiction filters and an Evidence Card displaying verbatim PostgreSQL chunks, experimental `conditions`, `condition_delta` comparisons, and arXiv PDF links.
- **Multi-Hop GraphRAG Copilot (SSE)**: Combines pgvector dense cosine search + PostgreSQL `tsvector` BM25 via Reciprocal Rank Fusion (`k=60`) with strictly parameterized Neo4j Cypher traversals (`hops <= 3`, `LIMIT <= 30`). Streams grounded tokens with clickable `[arXiv:ID, Sec. X]` badges that highlight canvas nodes and strip sentences containing unverified citations.
- **Live Gemini Reasoning Trace Drawer**: Collapsible telemetry inspector across Explorer, Gap Finder, and Reviewer #2 showing model routing badges (`gemini-3.5-flash-lite`, `gemini-4-hydrogen`, `gemini-3.8-flash` fallback), step-by-step tool calls (`hybrid_search`, `cypher_expand`, `find_contradictions`), grounding guard counts, token usage, and latency (`ms`).
- **Structural-Hole Thesis Gap Finder & Exports**: Parameterized Neo4j Cypher queries detect unexplored `(Method, Dataset)` combinations (ranked by centrality) and high-conflict/limitation clusters, synthesizing 3–5 defensible thesis proposals via structured Gemini output with one-click **Markdown** and **BibTeX** exports stored via S3 / `data/local_s3/`.
- **Reviewer #2 Draft Auditor**: Accepts a pasted abstract or uploaded draft PDF (`%PDF-`, max 25 MB), extracts methods/datasets/metrics/hypotheses, identifies missing competing baselines and contradicting literature claims with `condition_delta`, and outputs ready-to-compile `@article{...}` BibTeX entries.
- **Live PDF Ingestion & Resumable Seed Batching**: Drag-and-drop PDF upload (`POST /papers/upload`) queued to Celery with real-time 5-stage SSE updates (`stored -> extracted -> resolved -> classified -> inserted`), plus a resumable batch CLI (`python -m app.ingest.batch_seed`) backed by S3/local JSON extraction caching.

---

## Architecture

| Layer | Technology | Responsibility |
| --- | --- | --- |
| **Frontend** | React 19, Vite, TypeScript, Nginx | Interactive graph workbench, SSE trace & job steppers, `/api/` SSE-safe reverse proxy (`proxy_buffering off`) |
| **API & Retrieval** | FastAPI, Pydantic v2, `google-genai`, SQLAlchemy | Hybrid RRF search, bounded Neo4j traversals, citation grounding guard, SSE streams |
| **Async Worker** | Celery, Redis | Background 5-stage ingestion (`stored -> extracted -> resolved -> classified -> inserted`) & Redis pub/sub events |
| **Relational + Vector Store** | PostgreSQL 16 + `pgvector` | Paper metadata, verbatim section chunks (`tsvector` + HNSW `768`-d embeddings), atomic claims, entity aliases, job state |
| **Knowledge Graph** | Neo4j 5 Community | `:Paper`, `:Claim`, `:Method`, `:Dataset`, `:Metric` graph with `SUPPORTS` / `CONTRADICTS` (`CONDITIONAL_NUANCE`) edges |
| **Object Storage** | AWS S3 / `data/local_s3/` fallback | PDFs (`papers/`), cached extraction JSON (`artifacts/`), and generated reports (`exports/`) |

### Gemini Gateway & Resilience

Implemented in [`backend/app/gemini/gateway.py`](backend/app/gemini/gateway.py):
- `extract_paper_pdf`: Uploads PDFs via `client.aio.files.upload()` (with guaranteed cleanup in `finally`), structured JSON (`ExtractedPaper`), `AutomaticFunctionCallingConfig(disable=True)`, and automatic `429`/`503` fallback cascade (`gemini-4-hydrogen -> gemini-3.8-flash -> gemini-3.5-flash-lite`).
- `classify_fast`: Low-latency structured output (`gemini-3.5-flash-lite`) for query intent routing, alias equivalence, and pairwise contradiction classification.
- `stream_agent_synthesis` & `generate_structured_synthesis`: Tool-calling SSE streaming and schema-validated synthesis with fallback cascade and `TraceCollector` telemetry.
- `embed_texts`: Batched 768-dimensional embeddings (`gemini-embedding-001` / configured embed model).

---

## Quick Start (Local Docker Compose)

1. **Configure environment variables**:
   ```bash
   cp .env.example .env
   # Set GEMINI_API_KEY (and optional SEMANTIC_SCHOLAR_API_KEY) in .env
   ```

2. **Boot the full stack** (`frontend`, `backend`, `worker`, `neo4j`, `postgres`, `redis`):
   ```bash
   docker compose -f infra/docker-compose.yml up -d --build
   ```

3. **Apply PostgreSQL migrations and Neo4j constraints**:
   ```bash
   docker compose -f infra/docker-compose.yml exec -T backend alembic upgrade head
   docker compose -f infra/docker-compose.yml exec -T neo4j cypher-shell -u neo4j -p claimgraph_neo4j_password \
     < backend/migrations/neo4j/constraints.cypher
   ```

4. **Ingest seed papers cleanly (resumable & cached)**:
   ```bash
   docker compose -f infra/docker-compose.yml exec -T backend \
     python -m app.ingest.batch_seed --target 12 --batch-size 6
   ```

5. **Open ClaimGraph**:
   - **Workbench UI**: `http://localhost`
   - **Direct API / Docs**: `http://localhost:8000/docs`
   - **Health Check**: `http://localhost/api/health`
   - **Neo4j Browser**: `http://localhost:7474`

---

## API Surface

| Method & Path | Description |
| --- | --- |
| `GET /health` | Async readiness checks for PostgreSQL (`pgvector`), Neo4j Bolt, and Redis |
| `GET /graph` | Filtered Neo4j claim subgraph (`year_min`, `year_max`, `method`, `dataset`, `edge_type`, `limit`) |
| `GET /claims/{claim_id}` | Full claim metadata, Neo4j edges, verbatim chunk, experimental conditions, and PDF link |
| `POST /query` | Streaming SSE Multi-Hop GraphRAG endpoint (`intent`, `tool_call`, `tool_result`, `token`, `grounding`, `done`) |
| `POST /papers/upload` | Multipart PDF upload (`%PDF-`, max 25 MB) queuing background ingestion |
| `GET /jobs/{job_id}/events` | Live SSE progress stream (`stored -> extracted -> resolved -> classified -> inserted`) |
| `POST /gaps` | Structural-hole + conflict-cluster discovery & grounded thesis proposals |
| `POST /review` | Reviewer #2 draft audit (JSON abstract or multipart PDF) + missing baselines, counter-claims & BibTeX |
| `GET / POST /export/{kind}` | Generate & store `markdown` briefing or `bibtex` bibliography via S3/local fallback |

---

## Local Development, CI & Evaluation

### Backend Checks

```bash
cd backend
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

ruff check app tests
black --check app tests
pytest -v
PYTHONPATH=. python tests/eval_benchmark.py --mode offline
```

### Live Stack Evaluation Benchmark

With Docker services running and papers ingested:

```bash
cd backend
PYTHONPATH=. .venv/bin/python tests/eval_benchmark.py --mode live
```

Verified benchmark results on our 13-paper corpus (`30` multi-hop questions + `30` verified pairs):

| Metric | Target | Offline CI | Live Stack |
| --- | --- | --- | --- |
| `citation_faithfulness` | `100.0%` | `1.0` (`100%`) | `1.0` (`100%`) |
| `multi_hop_path_recall` | `>= 0.80` | `1.0` | `1.0` |
| `contradiction_precision` | `>= 0.80` | `0.9048` | `0.875` |
| `contradiction_recall` | `>= 0.70` | `1.0` | `0.7368` |
| `graphrag_p50_latency` | `< 4.0s` | `< 0.01s` | `0.6853s` |

### Frontend Build

```bash
cd frontend
npm install
npm run build   # tsc -b && vite build
```

### Production Image Sizes & Compose Validation

```bash
docker build -t claimgraph-backend:test backend/     # manifest size ~105.7 MB (< 250 MB)
docker build -t claimgraph-frontend:test frontend/   # manifest size ~27.8 MB (< 35 MB)
docker compose -f infra/docker-compose.prod.yml config --no-env-resolution --quiet
```

---

## Project Layout

```text
claimgraph/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routers: graph, query, papers, gaps, review
│   │   ├── db/             # PostgreSQL ORM, Neo4j async driver, S3/local disk storage
│   │   ├── gaps/           # Structural-hole & conflict-cluster synthesis
│   │   ├── gemini/         # Unified google-genai gateway, schemas, prompts
│   │   ├── ingest/         # arXiv discovery/fetch, extract, chunk_embed, resolve, contradictions, batch_seed
│   │   ├── retrieval/      # Hybrid RRF search, bounded Cypher templates, GraphRAG agent, grounding guard
│   │   └── worker/         # Celery app & 5-stage ingestion task with Redis SSE publishing
│   ├── migrations/         # Alembic Postgres migrations & Neo4j uniqueness constraints
│   └── tests/              # Unit, integration, E2E consistency, 30-item fixtures & eval_benchmark.py
├── frontend/
│   ├── nginx.conf          # Unbuffered SSE reverse proxy for /api/
│   └── src/                # React 19 UI (GraphCanvas, ClaimCard, TraceDrawer, Explorer, GapFinder, Reviewer, Ingest)
├── infra/                  # Local & production Docker Compose, deploy scripts, IAM policy templates
├── data/                   # 120-paper quantization seed_list.csv & gitignored local_s3/ cache
└── .github/workflows/      # CI (ruff, black, pytest, eval_benchmark, Vite, gitleaks, Trivy) & ECR/EC2 CD
```

## Documentation

- [System Design & Project Docs](./ClaimGraph%20%E2%80%94%20System%20Design%20%26%20Project%20Docs.md)
- [Project Blueprint & Requirements](./claimgraph_project_blueprint_requirements.md)
