# ClaimGraph — System Design & Project Docs

Dec 3, 2026 · @Shubh Gupta

## System Design

ClaimGraph runs as one Docker Compose stack on a single EC2 host. Gemini, S3, SSM and CloudWatch are reached over the network, and GitHub Actions deploys SHA-tagged images through ECR.

### Backend architecture

&#91;embedded content: backend architecture · 7 containers, 4 AWS services, CI/CD\]

The API and worker share one Python codebase and one `gemini_gateway`; they differ only in entrypoint. Neo4j and Postgres stay on the private `claimgraph-net` network, with no public ports in production.

### Data flow

&#91;embedded content: data flow · ingestion and query paths\]

Both paths meet at the same records: ingestion writes a `claim_id` into Postgres and Neo4j, and the grounding guard only lets through answers whose citations resolve to those records.

### Directory structure

One monorepo with the API and worker in a single Python package, the React app beside it, and infrastructure files at the root.

```text
claimgraph/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app, routers, /health
│   │   ├── config.py               # settings from env / SSM, model IDs
│   │   ├── api/                    # route handlers
│   │   │   ├── papers.py           # upload, job SSE
│   │   │   ├── graph.py            # subgraph + claim detail
│   │   │   ├── query.py            # GraphRAG chat (SSE)
│   │   │   ├── gaps.py             # thesis gap finder
│   │   │   └── review.py           # Reviewer #2
│   │   ├── gemini/
│   │   │   ├── gateway.py          # client, routing, retries, token logging
│   │   │   ├── schemas.py          # Pydantic response_schema models
│   │   │   └── prompts/            # extraction, classify, synthesis prompts
│   │   ├── ingest/
│   │   │   ├── arxiv_fetch.py      # arXiv + Semantic Scholar, 3 s delay
│   │   │   ├── extract.py          # PDF → claims
│   │   │   ├── chunk_embed.py      # chunks + embeddings
│   │   │   ├── resolve.py          # alias resolution
│   │   │   └── contradictions.py   # bucketed pair classification
│   │   ├── retrieval/
│   │   │   ├── hybrid.py           # dense + tsvector, RRF
│   │   │   ├── cypher_templates.py # parameterised traversals only
│   │   │   ├── agent.py            # tool-calling loop
│   │   │   └── grounding.py        # citation guard
│   │   ├── gaps/structural_holes.py
│   │   ├── db/
│   │   │   ├── postgres.py         # async SQLAlchemy / asyncpg
│   │   │   ├── neo4j.py            # driver, MERGE helpers
│   │   │   └── s3.py               # upload, presigned URLs
│   │   └── worker/tasks.py         # Celery / RQ tasks, progress events
│   ├── migrations/
│   │   ├── postgres/               # Alembic versions
│   │   └── neo4j/constraints.cypher
│   ├── tests/
│   │   ├── unit/
│   │   ├── integration/
│   │   ├── fixtures/               # 30 benchmark Qs, 30 verified pairs
│   │   └── eval_benchmark.py
│   ├── pyproject.toml
│   └── Dockerfile                  # multi-stage, non-root, < 250 MB
├── frontend/
│   ├── src/
│   │   ├── pages/                  # Explorer, GapFinder, Reviewer, Ingest
│   │   ├── components/             # GraphCanvas, ClaimCard, TraceDrawer, …
│   │   ├── design/tokens.css       # from the design system canvas
│   │   ├── api/                    # typed client, SSE hooks
│   │   └── main.tsx
│   ├── nginx.conf
│   └── Dockerfile                  # Node 20 build → nginx:alpine, < 35 MB
├── infra/
│   ├── docker-compose.yml          # local
│   ├── docker-compose.prod.yml     # EC2: awslogs, no DB ports
│   ├── scripts/
│   │   ├── deploy.sh               # pull SHA, compose up, smoke test, rollback
│   │   └── fetch_secrets.sh        # SSM → env at startup
│   └── aws/iam-policies/           # OIDC role, EC2 instance profile
├── .github/workflows/
│   ├── ci.yml                      # ruff, black, pytest, eval, Trivy, gitleaks
│   └── deploy.yml                  # OIDC → ECR push → SSM Run Command
├── data/seed_list.csv              # the 120 arXiv IDs
├── .env.example
└── README.md
```

## PRD — Product Requirements

ClaimGraph turns 100–150 arXiv papers into a graph of atomic claims and their SUPPORTS, CONTRADICTS and CONDITIONAL\_NUANCE relationships. Researchers use it to see where the literature disagrees, find untested Method × Dataset combinations, and stress-test their own drafts.

### Problem

- **Citation blindness:** students cite headline numbers without knowing later work refuted them.
- **Apples-to-oranges benchmarks:** conflicting numbers on the same dataset come from different quantization, context or splits, and vector RAG loses that detail.
- **Redundant thesis topics:** weeks of reading before discovering a topic is solved or rests on a debunked baseline.
- **Missing baselines:** workshop drafts get desk-rejected for skipping competing methods or counter-claims.

### Target users

| Persona | Need | Primary feature |
| --- | --- | --- |
| Early-stage grad / final-year student | A defensible, unclaimed thesis topic | Gap Finder (FR-07) |
| Student writing a workshop paper | No missing baselines or ignored counter-claims | Reviewer #2 (FR-08) |
| Researcher doing a literature review | Where results agree, conflict and why | GraphRAG chat + canvas (FR-05, FR-06) |
| Hackathon judge | Clear, visible use of Gemini | Agent reasoning trace (FR-09) |

### Goals

1. Every claim shown in the UI links to its exact arXiv ID, section and chunk.
2. Contradictions are detected only between comparable claims, with the reason numbers differ.
3. A user gets 3–5 concrete thesis statements with metrics and baselines in under a minute.
4. A new PDF dropped in during a demo appears in the graph in under 20 seconds.

### Non-goals

- Full-text search over all of arXiv; the corpus is one focused subfield.
- Writing papers for users; Reviewer #2 audits, it does not draft.
- Multi-user accounts, sharing or billing in v1.
- Peer-review-grade verification of claims; ClaimGraph surfaces evidence, humans judge it.

### User stories

| ID | As a… | I want to… | So that… |
| --- | --- | --- | --- |
| FR-01 | maintainer | batch-load arXiv + Semantic Scholar papers with 3 s rate limiting | the seed graph is ready before the demo |
| FR-02 | user | upload a new PDF and watch extraction progress live | I can add papers the seed corpus lacks |
| FR-03 | user | see each claim with type, methods, datasets, metrics, conditions and section | I know exactly what was claimed and under what settings |
| FR-04 | user | see claims grouped by Method, Dataset and Metric and labelled supports, contradicts or nuance | I can spot disagreements and why they happen |
| FR-05 | user | ask questions in natural language and get answers citing \[arXiv:ID, Sec. X\] | I can trust and verify the answer |
| FR-06 | user | filter the graph by year, dataset, method or edge type and open the PDF evidence | I can audit any edge myself |
| FR-07 | student | get 3–5 thesis problem statements from untested Method × Dataset pairs | I pick a topic that is not already solved |
| FR-08 | student | paste my abstract and get missing baselines and counter-claims as BibTeX | my draft survives review |
| FR-09 | judge / user | see the tool calls, model routing, tokens and latency | I understand how Gemini produced the answer |

### Success metrics

| Metric | Target | Measured by |
| --- | --- | --- |
| Citation faithfulness | 100% of inline citations match a stored chunk | `tests/eval_benchmark.py` |
| Multi-hop path recall | ≥ 80% on 30 benchmark questions | eval suite |
| Contradiction precision / recall | ≥ 0.80 / ≥ 0.70 on 30 verified pairs | eval suite |
| GraphRAG latency | < 4.0 s total, first token < 1.2 s | CloudWatch + trace |
| Live ingest latency | < 20 s per PDF | SSE timings |
| Seed graph render | < 500 ms | browser timing |

The recall and precision targets are my proposals; the blueprint names the benchmarks but not the pass marks.

## Tech Spec / Design Doc

ClaimGraph is a FastAPI backend with an async worker. It writes claims to two stores: Neo4j holds the structure (who supports or contradicts whom), and Postgres + pgvector holds text, embeddings and the grounding record. Gemini sits behind one gateway module, so model names, retries and token accounting live in one place.

### Components

| Component | Runtime | Responsibility |
| --- | --- | --- |
| `frontend` | React + Vite, served by Nginx | Graph canvas (React Flow or Cytoscape.js), chat, gap finder, Reviewer #2, trace drawer |
| `backend` (API) | FastAPI + Uvicorn, Python 3.11 | REST + SSE endpoints, GraphRAG agent loop, grounding guard |
| `worker` | Celery or RQ on Redis | PDF ingestion, arXiv batch fetch, alias resolution, contradiction clustering |
| `gemini_gateway` | Python module in API + worker | Model routing, structured outputs, retries, rate limits, token/latency logging |
| Neo4j 5 + APOC | container on EC2 | Claim graph: Paper, Claim, Method, Dataset, Metric nodes and edges |
| Postgres 16 + pgvector | container or RDS | Papers, chunks, claim embeddings, tsvector, entity aliases, jobs, traces |
| Redis | container | Job queue + SSE progress pub/sub |
| S3 | AWS | Raw PDFs, extracted artifacts, BibTeX / Markdown exports |

Redis is not in the blueprint's container list; it is the simplest queue for Celery/RQ and for fanning progress events out to SSE.

### API surface (v1)

| Method | Path | Purpose | Returns |
| --- | --- | --- | --- |
| GET | `/health` | Readiness: API, Neo4j Bolt, Postgres, Redis | 200 / 503 + per-dependency status |
| POST | `/papers/upload` | Upload PDF → S3, enqueue ingest job | `{job_id, arxiv_id}` |
| GET | `/jobs/{id}/events` | SSE stream of ingest stages | `stored → extracted → resolved → classified → inserted` |
| GET | `/graph` | Subgraph by filters (year, method, dataset, edge type) | nodes + edges JSON |
| GET | `/claims/{id}` | Claim with conditions, edges and evidence | claim + presigned PDF URL + page/section |
| POST | `/query` | GraphRAG chat (SSE) | streamed tokens, citations, trace events |
| POST | `/gaps` | Structural-hole thesis generation | 3–5 thesis cards + subgraph |
| POST | `/review` | Reviewer #2 audit of abstract or draft PDF | missing baselines, counter-claims, BibTeX |
| GET | `/export/{kind}` | Markdown / BibTeX export | file via presigned URL |

### Ingestion pipeline

1. **Store:** PDF lands in `s3://claimgraph-artifacts-<env>/papers/<arxiv_id>.pdf`; a `papers` row is written with `ingestion_status = 'queued'`.
2. **Extract:** the PDF is sent natively to the extraction model with a Pydantic `response_schema` (`ExtractedPaper` → list of `Claim`). Each claim carries `statement`, `claim_type`, `methods`, `datasets`, `metrics`, `conditions`, `quantitative_value`, `section_ref`. Section text is chunked and stored in `document_chunks`.
3. **Embed:** claims, chunks and entity names are embedded (768 dims) into pgvector.
4. **Resolve aliases:** each new Method / Dataset name is compared with existing canonical names. Cosine ≥ 0.90 merges automatically, 0.82–0.90 goes to the fast model for a yes/no, < 0.82 creates a new node.
5. **Classify:** new claims join their `(Method, Dataset, Metric)` bucket (3–15 claims). Only new × existing pairs in that bucket are classified, as SUPPORTS, CONTRADICTS or CONDITIONAL\_NUANCE with `condition_delta`.
6. **Insert:** nodes and edges are written to Neo4j with `MERGE` in one transaction; status becomes `completed`.

Each stage publishes an event to Redis; the SSE endpoint relays it to the browser. A failed stage marks the job `failed` with the stage name and keeps everything already stored, so a retry resumes rather than restarts.

### GraphRAG query path

1. The fast model classifies intent: `lookup`, `compare`, `contradictions`, `gap`, `out_of_scope`.
2. **Anchor search:** hybrid score = dense cosine + `ts_rank` over `search_tsv`, merged by reciprocal rank fusion, top 10 claims.
3. **Traversal:** the agent model calls tools — `cypher_expand(anchor_ids, hops≤3, edge_types)`, `vector_search(text, k)`, `get_claim(id)` — to pull replications and counter-claims.
4. **Synthesis:** streamed answer with inline `[arXiv:ID, Sec. X]` citations.
5. **Grounding guard:** before each sentence is sent to the UI, every citation is checked against `(arxiv_id, chunk_id)` in Postgres. A sentence with an unresolved citation is dropped and counted in the trace.

Cypher tools take parameters only, from a fixed set of query templates. The model never writes raw Cypher, which avoids injection and runaway traversals.

### Gemini usage

| Stage | Model (per blueprint) | Settings |
| --- | --- | --- |
| PDF claim extraction | `gemini-4-hydrogen` | native PDF input, `response_schema`, thinking MEDIUM |
| Embeddings | `gemini-embedding-2` | 768 dims, text + figures |
| Alias check + intent routing | `gemini-3.5-flash-lite` | structured JSON, low latency |
| GraphRAG, gap synthesis, Reviewer #2 | `gemini-4-hydrogen` | function calling, thinking HIGH, streaming |

Model IDs live in config (`GEMINI_MODEL_EXTRACT`, `GEMINI_MODEL_FAST`, `GEMINI_MODEL_AGENT`, `GEMINI_MODEL_EMBED`) so they can be swapped without a code change.

### Data model additions

On top of the blueprint's `papers` and `document_chunks` tables:

```sql
CREATE TABLE claims (
    claim_id UUID PRIMARY KEY,
    arxiv_id VARCHAR(32) REFERENCES papers(arxiv_id) ON DELETE CASCADE,
    chunk_id UUID REFERENCES document_chunks(chunk_id),
    statement TEXT NOT NULL,
    claim_type VARCHAR(24) NOT NULL,
    conditions JSONB,
    embedding VECTOR(768)
);

CREATE TABLE entity_aliases (
    alias TEXT PRIMARY KEY,
    kind VARCHAR(16) NOT NULL,          -- method | dataset | metric
    canonical_name TEXT NOT NULL,
    embedding VECTOR(768),
    resolved_by VARCHAR(16)             -- auto | llm | manual
);

CREATE TABLE jobs (
    job_id UUID PRIMARY KEY,
    arxiv_id VARCHAR(32),
    stage VARCHAR(24),
    status VARCHAR(16),
    error TEXT,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE query_traces (
    trace_id UUID PRIMARY KEY,
    query TEXT,
    events JSONB,                       -- tool calls, model, tokens, ms
    created_at TIMESTAMPTZ DEFAULT NOW()
);
```

`claim_id` is shared between Postgres and Neo4j, so either store can find the other's record.

### Deployment

One EC2 `t3.large` (Ubuntu 24.04) runs the compose stack. Images are pulled from ECR, tagged with the Git SHA. Secrets come from SSM Parameter Store through the instance role; logs go to CloudWatch with the `awslogs` driver. GitHub Actions uses OIDC: lint + tests + eval + Trivy → build and push → SSM Run Command `docker compose up -d` → `/health` smoke test, rolling back to the previous SHA on failure.

### Alternatives considered

| Decision | Chosen | Rejected | Why |
| --- | --- | --- | --- |
| Graph store | Neo4j | Postgres only (recursive CTEs, Apache AGE) | Cypher makes 2–3 hop traversal and structural-hole queries short and readable |
| Vector store | pgvector | Pinecone, Qdrant | One less service; joins with chunks and papers for grounding |
| PDF parsing | Native Gemini PDF input | GROBID, PyMuPDF + regex | Handles two-column layouts, tables and equations without a parser to maintain |
| Contradiction search | Bucket by (Method, Dataset, Metric) | All pairs | \~2,900 claims would be \~4.2M pairs; buckets cut it to a few thousand |
| Hosting | Single EC2 + compose | ECS / EKS | Fits student credits; same compose file runs locally |

## Scope

The MVP is the seed graph, live upload, GraphRAG chat with grounding, and the Gap Finder. Reviewer #2, figure embeddings and full CI/CD rollback are stretch goals if time allows.

| Area | MVP (must ship) | Stretch | Out of scope |
| --- | --- | --- | --- |
| Corpus | 120 papers, one subfield (LLM post-training quantization) | 150 papers; Semantic Scholar citation edges | Multiple subfields, all of arXiv |
| Ingestion | FR-01 seed batch, FR-02 live upload with SSE | Figure extraction to S3 | OCR of scanned PDFs |
| Extraction | FR-03 atomic claims with conditions | Figure + table embeddings | Equation-level reasoning |
| Graph | FR-04 bucketed contradictions, alias resolution | Manual alias override UI | Cross-subfield entity linking |
| Retrieval | FR-05 GraphRAG chat, grounding guard | Query caching | Multi-turn memory across sessions |
| UI | FR-06 canvas + evidence panel, FR-09 trace | Split-pane PDF diff with highlights | Mobile app |
| Research tools | FR-07 Gap Finder + Markdown export | FR-08 Reviewer #2 + BibTeX | Writing or rewriting drafts |
| Platform | Docker compose, EC2, S3, SSM, CloudWatch, CI with tests + Trivy | OIDC CD with auto-rollback, RDS | Kubernetes, multi-region, auth / multi-tenant |
| Quality | Eval suite: citation faithfulness | Path recall + contradiction P/R at full 30 items | Human user study |

### Assumptions

- Gemini API quota covers \~120 PDF extractions plus a few thousand classification calls for seed ingestion.
- The model IDs in the blueprint are available on the team's API key.
- arXiv PDFs in the chosen subfield are text-based and under Gemini's PDF size and page limits.
- AWS student credits or free tier cover one `t3.large` for the build period.

### Constraints

- Hackathon / capstone timeline (see Schedule); small team.
- No secrets in the repo; all keys through `.env` locally and SSM in production.
- Latency SLAs from the blueprint: seed render < 500 ms, query < 4 s, live ingest < 20 s.

## Risk Register

The three highest risks are extraction quality, false contradictions and Gemini quota during seed ingestion. Each one has a fallback that keeps the demo working.

| ID | Risk | Likelihood | Impact | Mitigation | Owner |
| --- | --- | --- | --- | --- | --- |
| R1 | Extracted claims are vague, miss conditions or hallucinate numbers | Medium | High | Strict Pydantic schema; require `section_ref` + verbatim span; spot-check 20 papers by hand; re-prompt failures | ML / Gemini |
| R2 | Contradiction classifier flags differences in settings as CONTRADICTS | High | High | Force a `condition_delta` field; default to CONDITIONAL\_NUANCE when settings differ; tune on the 30 verified pairs | ML / Gemini |
| R3 | API quota or rate limits stall seed ingestion | High | Medium | Ingest seed corpus weeks early; exponential backoff; cache all raw responses in S3 so re-runs cost nothing | Backend |
| R4 | Blueprint model IDs unavailable or renamed on the team's key | Medium | High | Model IDs in config; verify on day 1; keep a tested fallback model per stage | ML / Gemini |
| R5 | GraphRAG misses the 4 s / 1.2 s first-token SLA | High | Medium | Fixed Cypher templates with hop + node limits; HNSW index; stream early; route simple intents to the fast model | Backend |
| R6 | Alias resolution merges distinct entities (e.g. two "Llama" sizes) | Medium | Medium | Never auto-merge across sizes or versions; log every merge to `entity_aliases.resolved_by`; manual override | ML / Gemini |
| R7 | Live demo upload fails (network, PDF too large, timeout) | Medium | High | Pre-test 3 demo PDFs; show cached result if the live job exceeds 30 s; seed graph never depends on live ingest | Frontend |
| R8 | AWS costs exceed credits (EC2 left running, large EBS) | Medium | Medium | CloudWatch billing alarm; stop instance outside demo windows; 5-tag ECR lifecycle | DevOps |
| R9 | Secrets leaked in repo or image | Low | High | SSM SecureString only; `gitleaks` in CI; OIDC instead of static AWS keys | DevOps |
| R10 | Neo4j and Postgres drift (claim in one store, not the other) | Medium | Medium | Shared `claim_id`; Postgres written first, Neo4j `MERGE` idempotent; nightly consistency check script | Backend |

Owners are roles, not names; swap in teammates once roles are assigned.

## Schedule

The five blueprint stages fit a 10-week plan ending in a demo on Feb 14, 2027. The start date is an assumption; shift every row once the hackathon or capstone deadline is fixed.

&#91;embedded content: build schedule · 5 stages, 3 milestones\]

Stages overlap on purpose. Extraction starts once the databases run, the APIs start on the first ingested papers, and the UI is built against a mocked API before the real one lands.

| Milestone | Exit criteria |
| --- | --- |
| Seed graph frozen (Jan 10) | 120 papers ingested; aliases resolved; contradiction buckets classified; citation-faithfulness check passes |
| Feature freeze (Feb 7) | FR-01 to FR-07 and FR-09 working end to end on staging; query p50 < 4 s |
| Demo day (Feb 14) | Deployed on EC2 via CI; 3 rehearsed live uploads; eval report generated |

## Status Reports

Post one report every Friday in the format below, newest first. Report #1 records where the project stands today.

### Template

```markdown
### Status #N — week of YYYY-MM-DD
Overall: On track | At risk | Off track

**Done this week**
- …

**Next week**
- …

**Metrics** (once the eval suite runs)
| Metric | Target | Actual |
| --- | --- | --- |
| Citation faithfulness | 100% | |
| Path recall | ≥ 80% | |
| Query latency (p50) | < 4.0 s | |
| Live ingest | < 20 s | |

**Risks / blockers** (link Risk Register IDs)
- R# — what changed, what is needed

**Decisions made**
- …
```

### Status #1 — week of 2026-11-30

Overall: **On track** (planning phase)

**Done this week**

- Blueprint and functional requirements (FR-01 to FR-09) written.
- Design system canvas: foundations, components and the Graph Workbench screen.
- PRD, tech spec, scope, risk register and schedule drafted in this doc.

**Next week**

- Stage 1: `docker-compose.yml` with Neo4j, Postgres + pgvector, Redis, API and worker; schema migrations.
- Confirm the Gemini model IDs and quota on the team's key (R4).
- Pick the subfield and freeze the 120-paper seed list.

**Risks / blockers**

- R4 — model IDs not yet verified.
- R3 — quota for seed ingestion unknown until the first batch runs.

**Decisions made**

- Neo4j + pgvector, single EC2 host, native Gemini PDF extraction (see Alternatives considered).
