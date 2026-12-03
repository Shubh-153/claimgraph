# ClaimGraph: AI Research Paper Claim-Graph Explorer & Thesis Gap Finder

> **Target Track:** Best Use of the Google Gemini API (Hackathon & Capstone Blueprint)  
> **Core Stack:** Google Gemini API (`google-genai`), Neo4j, PostgreSQL (`pgvector`), FastAPI, React, Docker, GitHub Actions CI/CD, AWS Console (EC2, ECR, RDS, S3, CloudWatch)

---

## 1. Executive Summary & Problem Statement

### The Problem
Academic research is an adversarial, rapidly evolving web of conditional findings, yet students and researchers rely on manual PDF reading or naive "Chat-with-PDF" wrappers that treat papers as isolated documents. This creates four critical bottlenecks:
1. **Citation Blindness:** Students cite headline metrics without realizing follow-up studies refuted or failed to replicate those claims under realistic constraints.
2. **Apples-to-Oranges Benchmark Confusion:** Two papers report conflicting numbers on the same dataset because of differing quantization levels, context windows, or train-test splits—nuances lost in standard vector RAG.
3. **Wasted Months on Redundant Thesis Topics:** Early-stage researchers spend weeks reading papers only to discover their proposed topic was already solved or relies on a debunked baseline.
4. **Desk Rejections from Missing Baselines:** Student workshop and conference drafts frequently overlook competing methods or unaddressed counter-claims.

### The Solution: ClaimGraph
**ClaimGraph** transforms 100+ unstructured arXiv PDFs into an auditable, multi-hop **Scientific Knowledge Graph** powered by **Google Gemini**, **Neo4j**, and **PostgreSQL (`pgvector`)**. Instead of retrieving isolated text chunks, ClaimGraph extracts atomic, falsifiable claims bound to exact experimental conditions, maps cross-paper `SUPPORTS` and `CONTRADICTS` edges, detects unexplored `Method × Dataset` structural holes to generate novel thesis topics, and stress-tests student abstracts against opposing literature.

---

## 2. Elaborated System Architecture & Core Modules

### Module A: Multimodal PDF-to-Graph Ingestion Engine
* **Pre-Loaded Seed Corpus + Live Drop-In:** Ships with **100–150 pre-ingested real arXiv PDFs** in a high-debate subfield (e.g., *Post-Training LLM Quantization* or *Long-Context LLMs vs. RAG*) for sub-second dashboard loading, while allowing users to upload any brand-new arXiv PDF live during a demo.
* **Native PDF Multimodal Extraction:** Passes raw PDFs directly to `gemini-4-hydrogen` via the `google-genai` SDK using strict Pydantic structured outputs. Gemini parses two-column layouts, tables, and mathematical equations natively without brittle regex scrapers.
* **Object Storage Integration:** Stores raw PDFs and extracted figure artifacts in **Amazon S3** with presigned URLs for one-click source verification.

### Module B: Canonical Entity Resolution & Contradiction Engine
* **Unified Vector Deduplication:** Embeds extracted `Method` and `Dataset` names with `gemini-embedding-2` into `pgvector`. Candidates with cosine similarity between `0.82` and `0.90` are routed to `gemini-3.5-flash-lite` to merge aliases (e.g., unifying `"ILSVRC-2012"` and `"ImageNet-1K"` onto a single Neo4j node).
* **Bucketed Contradiction Classification:** Groups claims in Neo4j sharing the identical `(Method, Dataset, Metric)` subgraph—shrinking pairwise checks to small clusters of 3–15 claims. `gemini-4-hydrogen` classifies pairs into:
  * `SUPPORTS`: Replicates the finding within statistical margin.
  * `CONTRADICTS`: Reports opposite scaling laws or refuted assumptions under comparable settings.
  * `CONDITIONAL_NUANCE`: Explains *why* numbers diverge due to hardware, quantization, or dataset split differences.

### Module C: Hybrid Multi-Hop GraphRAG Explorer
* **Two-Stage Retrieval Pipeline:**
  1. **Semantic Entry Search (`pgvector`):** Combines dense `gemini-embedding-2` cosine similarity + PostgreSQL `tsvector` BM25 lexical search to locate top-10 anchor `Claim` nodes.
  2. **Bounded Cypher Traversal (`Neo4j`):** Expands 2–3 hops outward from anchor claims to pull connected replications, extensions, and counter-claims.
* **Interactive Graph Workbench:** React + React Flow / Cytoscape.js canvas rendering `SUPPORTS` edges in green and `CONTRADICTS` edges in red, paired with a split-pane PDF evidence viewer.

### Module D: Automated Research Gap & Thesis Topic Finder
* **Graph Structural Hole Detection:** Queries Neo4j to identify:
  1. **Unexplored Combinations:** `(Method)` and `(Dataset)` nodes within the same topic cluster with zero `(Claim)-[:EVALUATED_ON]` edges between them.
  2. **High-Conflict Clusters:** Subgraphs with the highest density of `CONTRADICTS` edges and repeated `limitation` claims.
* **Thesis Hypothesis Synthesis:** Feeds the structural hole subgraph to `gemini-4-hydrogen` (`thinking_level="HIGH"`) to generate **3–5 concrete, defensible thesis problem statements**, target evaluation metrics, and starter baselines.

### Module E: Live "Reviewer #2" Draft Stress-Tester
* **Pre-Submission Audit:** Users paste a rough abstract or upload a draft PDF. Gemini extracts the draft's claims and queries Neo4j to surface **missing higher-scoring baselines** on the same dataset and **unaddressed counter-claims**, exporting ready-to-compile BibTeX entries.

---

## 3. Google Gemini API Integration Matrix

| Pipeline Stage | Gemini Model | API Capabilities Used | Engineering Purpose |
| :--- | :--- | :--- | :--- |
| **PDF Claim Extraction** | `gemini-4-hydrogen` | Native PDF Multimodal Input, Pydantic Structured Outputs (`response_schema`), `thinking_level="MEDIUM"` | Parses two-column PDFs, tables, and equations into atomic JSON claims with experimental constraints |
| **Multimodal Embeddings** | `gemini-embedding-2` | Text & Figure Unified Vector Space (`768` dims) | Indexes claims, chunks, and entity aliases in `pgvector` for hybrid semantic + lexical search |
| **Alias & Query Routing** | `gemini-3.5-flash-lite` | Low-Latency Classification & Structured JSON | Resolves borderline entity aliases (`0.82–0.90` cosine similarity) and classifies user query intent |
| **Multi-Hop GraphRAG & Gap Synthesis** | `gemini-4-hydrogen` | Function Calling (Tools), `thinking_level="HIGH"`, SSE Streaming | Orchestrates Neo4j Cypher + `pgvector` SQL tool calls and synthesizes cited literature reviews & thesis gaps |

---

## 4. Containerization Architecture (Docker)

Every service in ClaimGraph is containerized with multi-stage builds, non-root execution users, health checks, and deterministic networking so local development mirrors AWS production identically.

### Container Topology (`docker-compose.yml`)
1. **`frontend` (`nginx:alpine` + React static bundle):** Multi-stage Node 20 build compiled into lightweight static assets served via Nginx reverse proxy (`port 80/443`).
2. **`backend` (`python:3.11-slim` + FastAPI + Uvicorn):** Runs async REST/SSE endpoints, `google-genai` orchestration, and database drivers (`port 8000`) with a `/health` readiness probe.
3. **`worker` (`python:3.11-slim` + Celery/RQ or FastAPI background worker):** Handles asynchronous PDF ingestion, batch arXiv fetching, and contradiction clustering without blocking API threads.
4. **`neo4j` (`neo4j:5-community`):** Graph database container with APOC plugin enabled, persistent volumes (`/data`, `/logs`), and Cypher shell health checks (`ports 7474, 7687`).
5. **`postgres` (`pgvector/pgvector:pg16`):** Relational + vector store pre-configured with `CREATE EXTENSION vector;` and HNSW indexes (`port 5432`).

### Docker Best Practices Applied
* **Multi-Stage Dockerfiles:** Separates build dependencies (`gcc`, `npm`) from slim runtime images, keeping backend images under 250 MB and frontend images under 35 MB.
* **Named Volumes & Custom Bridge Network (`claimgraph-net`):** Isolates database traffic from external public ports in production.
* **Environment Injection:** Zero hardcoded secrets; all keys (`GEMINI_API_KEY`, `NEO4J_URI`, `DATABASE_URL`, `AWS_S3_BUCKET`) injected via `.env` locally and AWS Secrets Manager / SSM Parameter Store in production.

---

## 5. AWS Console Cloud Deployment Blueprint

The entire stack can be provisioned and managed visually through the **AWS Management Console** using AWS Free Tier / student cloud credits:

| AWS Service (Console) | Role in ClaimGraph | Console Configuration & Security Setup |
| :--- | :--- | :--- |
| **Amazon ECR** *(Elastic Container Registry)* | Stores versioned Docker images (`claimgraph-backend`, `claimgraph-frontend`) | Create private repositories with **Scan on Push** enabled for container vulnerability checks and lifecycle policies keeping the last 5 image tags. |
| **Amazon EC2** *(Elastic Compute Cloud)* | Hosts the containerized application stack (`t3.medium` or `t3.large`, Ubuntu 24.04 LTS) | Attach an IAM Instance Profile (no static AWS keys on disk), configure Security Groups allowing inbound `80/443` (HTTP/HTTPS) and `22` (restricted SSH), and attach a 30 GB EBS gp3 volume for Neo4j persistence. |
| **Amazon RDS for PostgreSQL** *(Optional managed DB or containerized `pgvector`)* | Managed PostgreSQL 16 instance with `pgvector` extension enabled | Deploy in a private subnet inside the default VPC; restrict inbound port `5432` strictly to the EC2 Security Group. |
| **Amazon S3** *(Simple Storage Service)* | Stores uploaded user PDFs, parsed Markdown artifacts, and exported BibTeX/literature matrices | Create private bucket `claimgraph-artifacts-<env>`, block all public access, enforce SSE-S3 encryption, and serve PDFs via short-lived presigned URLs. |
| **AWS Systems Manager (Parameter Store)** | Stores `GEMINI_API_KEY`, Neo4j credentials, and DB connection strings securely | Store secrets as `SecureString` parameters and fetch them at container startup via the EC2 IAM role. |
| **Amazon CloudWatch** | Centralized container logs, latency alarms, and API health monitoring | Stream Docker container logs (`awslogs` driver) to CloudWatch Log Groups and configure billing/CPU threshold alarms. |

---

## 6. DevOps & CI/CD Pipeline Architecture

ClaimGraph implements end-to-end DevOps automation using **GitHub Actions**, automated quality gates, and zero-downtime container rollouts:

```text
[Developer Push / PR]
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ 1. CI Quality & Security Gate (GitHub Actions)           │
│    • Ruff / Black linting & Pytest unit tests            │
│    • GraphRAG Citation Grounding Benchmark check         │
│    • Trivy container image vulnerability scan            │
└──────┬───────────────────────────────────────────────────┘
       │ (On merge to `main`)
       ▼
┌──────────────────────────────────────────────────────────┐
│ 2. Build & Push to Amazon ECR                            │
│    • Authenticate via GitHub OIDC (role-to-assume)       │
│    • Build multi-arch Docker images tagged with Git SHA  │
│    • Push `backend:${SHA}` & `frontend:${SHA}` to ECR    │
└──────┬───────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ 3. Automated CD Rollout to AWS EC2                       │
│    • Trigger deployment via AWS SSM Run Command          │
│    • Pull new ECR image tags on EC2                      │
│    • `docker compose up -d --remove-orphans`             │
│    • Run `/health` smoke test; auto-rollback on failure  │
└──────────────────────────────────────────────────────────┘
```

### Key DevOps Practices Included
1. **Keyless AWS Authentication (OIDC):** GitHub Actions assumes an AWS IAM Role via OpenID Connect rather than storing long-lived `AWS_ACCESS_KEY_ID` secrets.
2. **Immutable Image Tagging:** Every production container is tagged with its exact Git commit SHA (`${{ github.sha }}`), enabling instant one-command rollbacks if a health check fails.
3. **Container Vulnerability Scanning:** Trivy scans Docker images in CI before pushing to Amazon ECR, failing the build on `CRITICAL` CVEs.
4. **Automated Smoke Tests & Health Checks:** Post-deploy script verifies FastAPI `/health`, Neo4j Bolt connectivity, and `pgvector` readiness before marking the pipeline green.

---

## 7. Functional Requirements

| ID | Module | Functional Requirement |
| :--- | :--- | :--- |
| **FR-01** | **Seed Corpus Ingestion** | System shall batch-fetch metadata, citation links, and PDFs from arXiv and Semantic Scholar APIs with polite rate limiting (3s delay) and populate Neo4j and `pgvector`. |
| **FR-02** | **Live PDF Upload** | Users shall upload new arXiv PDFs via the web UI, store them in Amazon S3, stream extraction progress via Server-Sent Events (SSE), and view new nodes in the live graph. |
| **FR-03** | **Atomic Claim Extraction** | Every extracted claim shall record `statement`, `claim_type` (`empirical_result`, `theoretical_bound`, `limitation`, `hypothesis`), `methods`, `datasets`, `metrics`, `conditions`, and `section_ref`. |
| **FR-04** | **Contradiction Detection** | System shall cluster claims sharing `(Method, Dataset, Metric)` subgraphs and classify pairs as `SUPPORTS`, `CONTRADICTS`, or `CONDITIONAL_NUANCE` with a `condition_delta` explanation. |
| **FR-05** | **Multi-Hop GraphRAG Chat** | Users shall query the corpus in natural language; `gemini-4-hydrogen` shall execute Neo4j Cypher and `pgvector` tool calls and cite `[arXiv:ID, Sec. X]` inline. |
| **FR-06** | **Interactive Graph Canvas** | UI shall render a filterable graph (by year, dataset, method, or contradiction edges) with a split-pane PDF evidence diff viewer when clicking any edge or node. |
| **FR-07** | **Research Gap Finder** | System shall run Neo4j structural hole queries to detect untested `Method × Dataset` pairs and generate 3–5 defensible thesis problem statements exportable to Markdown/BibTeX. |
| **FR-08** | **Reviewer #2 Draft Auditor** | Users shall paste an abstract or upload a draft PDF to identify missing baselines and unaddressed counter-claims from the graph. |
| **FR-09** | **Agent Reasoning Trace** | UI shall render a live collapsible trace displaying Gemini tool calls, model routing (`flash-lite` vs. `hydrogen`), token usage, and query latency. |

---

## 8. Database Schema Specifications

### A. Neo4j Property Graph Ontology
* **Nodes:**
  * `(:Paper {arxiv_id, title, year, venue, core_contribution, s3_key, arxiv_url})`
  * `(:Claim {claim_id, statement, claim_type, conditions, quantitative_value, section_ref, chunk_id})`
  * `(:Method {canonical_name, aliases, category})`
  * `(:Dataset {canonical_name, domain, modality})`
  * `(:Metric {name, unit, higher_is_better})`
* **Relationships:**
  * `(Paper)-[:PROPOSES]->(Claim)`
  * `(Paper)-[:CITES]->(Paper)`
  * `(Claim)-[:USES_METHOD]->(Method)`
  * `(Claim)-[:EVALUATED_ON {score, split}]->(Dataset)`
  * `(Claim)-[:MEASURES]->(Metric)`
  * `(Claim)-[:SUPPORTS {confidence, explanation}]->(Claim)`
  * `(Claim)-[:CONTRADICTS {conflict_type, condition_delta}]->(Claim)`

### B. PostgreSQL + `pgvector` Relational Schema
```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE papers (
    arxiv_id VARCHAR(32) PRIMARY KEY,
    title TEXT NOT NULL,
    authors JSONB NOT NULL,
    published_date DATE,
    abstract TEXT,
    s3_pdf_key TEXT,
    ingestion_status VARCHAR(24) DEFAULT 'completed',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE document_chunks (
    chunk_id UUID PRIMARY KEY,
    arxiv_id VARCHAR(32) REFERENCES papers(arxiv_id) ON DELETE CASCADE,
    section_ref VARCHAR(64),
    content TEXT NOT NULL,
    embedding VECTOR(768),
    search_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

CREATE INDEX idx_chunks_embedding_hnsw ON document_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_chunks_tsv_gin ON document_chunks USING gin (search_tsv);
```

---

## 9. Non-Functional & Evaluation Requirements

* **Performance & Latency SLAs:**
  * Pre-loaded seed graph & contradiction cluster rendering: **< 500 ms**.
  * Multi-hop GraphRAG query with tool calls: **< 4.0 seconds** (first token streamed via SSE in < 1.2s).
  * Live single-PDF upload, S3 storage, Gemini extraction, and Neo4j insertion: **< 20 seconds**.
* **Zero-Hallucination Grounding Guardrail:** Every generated claim in synthesis outputs must resolve to a verified `(arxiv_id, chunk_id)` record in PostgreSQL; ungrounded citations are blocked prior to UI rendering.
* **Automated Evaluation Suite (`tests/eval_benchmark.py`):**
  1. **Multi-Hop Path Recall:** Measures retrieval accuracy across 30 benchmark questions requiring 2–3 graph hops.
  2. **Contradiction Precision/Recall:** Benchmarked against 30 manually verified conflicting claim pairs.
  3. **Citation Faithfulness:** Automated check ensuring 100% of inline `[arXiv:ID]` references match source chunks.

---

## 10. Implementation Roadmap

1. **Stage 1 — Local Docker Stack & Database Setup:** Build `docker-compose.yml` (`frontend`, `backend`, `neo4j`, `postgres` with `pgvector`) and run schema migrations.
2. **Stage 2 — Seed Data & Gemini Extraction Pipeline:** Fetch 120 real arXiv papers in one focused subfield, extract claims via `gemini-4-hydrogen`, deduplicate aliases via `gemini-embedding-2` + `gemini-3.5-flash-lite`, and compute bucketed contradictions.
3. **Stage 3 — GraphRAG, Gap Finder & Reviewer #2 APIs:** Implement FastAPI endpoints for hybrid retrieval, Neo4j structural hole thesis generation, and live PDF drop-in ingestion.
4. **Stage 4 — React Workbench & Reasoning Telemetry:** Build the interactive graph visualizer, split-pane evidence viewer, BibTeX exporter, and live Gemini trace drawer.
5. **Stage 5 — AWS Console Provisioning & GitHub Actions CI/CD:** Set up Amazon ECR, EC2, S3, Parameter Store, and CloudWatch in the AWS Console, then connect GitHub Actions OIDC CI/CD for automated container builds and deployments.