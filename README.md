# ResearchLoop

> **Core principle:** *The LLM proposes; deterministic code and human researchers verify.*

ResearchLoop is an interactive, human-in-the-loop literature synthesis and research-gap discovery platform built on FastAPI, PostgreSQL (`pgvector`), LangGraph, Gemini structured outputs, local CPU embeddings (`fastembed`), and React + `@xyflow/react`.

Instead of asking a monolithic LLM *"what is the research gap in topic X?"*, ResearchLoop orchestrates a checkpointed multi-stage research pipeline that discovers real papers, verifies extracted claims word-for-word against PDF page text, surfaces cross-paper contradictions and qualifications in an interactive evidence graph, counter-searches candidate gaps to attempt disproof, and compiles a cited Markdown synthesis whose bibliography is rendered solely from PostgreSQL records.

---

## The Problem Solved

Plain LLMs and naive RAG pipelines fail systematically on open-ended scientific synthesis:

| Failure Mode | Why It Happens in Standard LLMs | How ResearchLoop Eliminates It |
| --- | --- | --- |
| **Invented references & URLs** | Token prediction fabricates plausible titles, authors, and DOIs from memory | Fetches real metadata from arXiv & OpenAlex; reports cite only integer `paper_id`s, and Python renders the reference list directly from PostgreSQL |
| **Hallucinated findings or altered numbers** | Abstractive summaries drop page provenance and silently alter metrics | Every extracted claim requires a `paper_id`, 1-indexed `page_number`, and verbatim `quote` verified deterministically against normalized page text (`PyMuPDF`); failing claims are logged and excluded from synthesis |
| **Missed cross-paper disagreements** | Naive RAG concatenates top-*k* chunks into one prompt without structured comparison | Embeds verified claims locally (`BAAI/bge-small-en-v1.5`) and compares each claim against its 3 nearest claims from *other* papers via `pgvector` HNSW cosine distance (`supports`, `contradicts`, `qualifies`, `insufficient`) |
| **Fake novelty gaps** | LLMs equate *"not in my prompt context"* with *"nobody has ever done this"* | Builds a structured **Method × Dataset** coverage matrix, words gaps strictly as *"not found in the retrieved corpus of N papers"*, stores all queries used, and runs an external non-OA OpenAlex counter-search per gap |
| **Runaway automation** | Unchecked early errors compound across retrieval, synthesis, and planning | LangGraph `PostgresSaver` pauses at 3 `interrupt()` gates (`approve_plan`, `approve_papers`, `approve_gap`), and the React UI lets researchers accept, edit, or reject relations, gaps, and experiment plans |
| **Indirect prompt injection in PDFs** | Malicious or stray directives inside downloaded papers hijack model instructions | All paper text, chunks, and claims are delimited in prompts (`<<<BEGIN_UNTRUSTED_PAPER>>>`) and responses must pass strict Pydantic JSON schemas |

---

## Architecture & Pipeline

### Workflow Orchestration (`LangGraph + PostgresSaver`)

Every run starts with a research question and progresses through 10 nodes with 3 durable human approval interrupts backed by PostgreSQL checkpoints (`thread_id = session-<id>`):

```mermaid
flowchart TD
    Q["Research Question"] --> P["1. plan: Generate Queries & Scope"]
    P --> G1{"Gate 1: Approve / Edit Plan"}
    G1 --> D["2. discover: Search arXiv & OpenAlex + Deduplicate"]
    D --> G2{"Gate 2: Pick Candidate Papers"}
    G2 --> A["3. analyze: Download PDFs, Extract Pages & Claims + Deterministic Quote Check"]
    A --> S["4. relate: Pair 3 Nearest Cross-Paper Claims & Classify Tensions"]
    S --> GP["5. gaps: Method x Dataset Matrix + External Counter-Search"]
    GP --> G3{"Gate 3: Select Candidate Gap"}
    G3 --> E["6. experiment: Draft Hypothesis, Variables, Dataset & Protocol"]
    E --> R["7. report: Synthesize Verified Claims + Render DB References"]
```

Resumed LangGraph nodes re-execute from line 1, so approval nodes execute `interrupt(...)` **before** any PostgreSQL mutation or API call. A session paused at any gate survives complete backend restarts.

### Tech Stack

| Layer | Technology | Rationale |
| --- | --- | --- |
| **API & Backend** | Python 3.13, FastAPI, SQLAlchemy 2, Alembic | Flat, direct function-based pipeline with `uv` lockfile reproducibility |
| **Database & Vectors** | PostgreSQL 17 + `pgvector` (Docker) | Single ACID store for relational provenance, HNSW cosine indexes (`chunks`, `claims`), and LangGraph checkpoints |
| **Workflow** | `langgraph==1.3.3`, `langgraph-checkpoint-postgres` | Durable `interrupt()` human gates surviving server restarts |
| **Embeddings** | `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim) | Runs locally on CPU with zero API cost (`CPUExecutionProvider`) |
| **LLM** | Gemini via `google-genai` (`gemini-3.5-flash-lite` bulk, `gemini-3.8-flash` smart) | Single centralized gateway (`llm.py`) with SHA-256 disk cache, throttling, exponential backoff, and token logging |
| **PDF & Academic Search** | PyMuPDF (`pymupdf`), arXiv Atom API, OpenAlex API | Preserves 1-indexed page numbers; reconstructs OpenAlex `abstract_inverted_index` |
| **Frontend** | React 19, Vite 7, TypeScript, Tailwind CSS v4, `@xyflow/react`, `bun` | Interactive evidence graph with edge drawer (side-by-side quotes & verdict overrides) |
| **MCP Integration** | Official `mcp>=2,<3` SDK (`MCPServer`) | Exposes corpus search, verified claims, candidate gaps, and paper pages over `stdio` or `streamable-http` |

### Repository Layout

```text
ResearchLoop/
├── AGENTS.md                        # Engineering rules and non-negotiables
├── README.md
├── docker-compose.yml               # pgvector/pgvector:pg17 container
├── .env.example                     # Configuration template (no secrets)
├── backend/
│   ├── pyproject.toml & uv.lock
│   ├── migrations/versions/         # Alembic schema revisions 0001–0006
│   ├── tests/                       # 38 offline unit & API tests (zero live API calls)
│   └── app/
│       ├── main.py                  # FastAPI routes & CORS + lifespan setup
│       ├── config.py                # Pydantic settings loaded from .env
│       ├── db.py                    # SQLAlchemy 2 models & pgvector health probe
│       ├── schemas.py               # Pydantic schemas for API & structured LLM output
│       ├── llm.py                   # Single Gemini entrypoint: disk cache, backoff, logs
│       ├── search.py                # arXiv + OpenAlex search, dedup, candidate storage
│       ├── pdf.py                   # Atomic PDF download & PyMuPDF 1-indexed extraction
│       ├── embeddings.py            # Page chunking, local fastembed, pgvector HNSW query
│       ├── planner.py               # Initial query & scoping generation
│       ├── analysis.py              # Claim extraction & deterministic quote verification
│       ├── synthesis.py             # Cross-paper k-NN pairing & batched classification
│       ├── gaps.py                  # Method x Dataset matrix & non-OA counter-search
│       ├── experiment.py            # Editable structured validation experiment planning
│       ├── report.py                # Full cited report + DB reference rendering + ablations
│       ├── graph.py                 # LangGraph StateGraph & PostgresSaver checkpointing
│       ├── baseline.py              # Plain top-k RAG baseline for Phase 7 comparison
│       └── mcp_server.py            # MCP v2 server (MCPServer)
├── frontend/src/
│   ├── App.tsx                      # Main workspace, verified claims, baseline vs full compare
│   ├── api.ts & types.ts            # Typed FastAPI client
│   └── components/
│       ├── WorkflowGatePanel.tsx    # Live approval gates (plan, papers, gap)
│       ├── ClaimGraph.tsx           # @xyflow/react interactive evidence graph & verdict editor
│       └── GapsAndExperimentPanel.tsx
├── evaluation/
│   ├── questions.json               # 12 domain questions in GNNs / network intrusion detection
│   ├── metrics.py                   # Inline citation checker, P/R/F1, kappa, survey recall
│   ├── run_ablation.py              # Compares baseline, 2 ablations & full system
│   ├── run_retrieval_recall.py      # Evaluates discovery against a published survey's refs
│   ├── audit_tools.py               # Exports blind human-audit CSVs & scores kappa / F1
│   ├── labels/                      # Generated unlabelled human-audit CSV templates
│   └── results/                     # Saved real JSON & Markdown benchmark outputs
└── docs/
    ├── decisions.md                 # Library & API checks with sources and dates
    ├── progress.md                  # Phase-by-phase build log & live verification metrics
    ├── proposed.pdf                 # Original project build guide & evaluation spec
    └── walkthrough/phase-0..7.md    # First-principles walkthroughs & viva Q&As
```

---

## Measured Evaluation Results (`Session 1`)

All four configurations were evaluated on the exact same **15 extracted papers** (`"graph neural networks for network intrusion detection"`) and the exact same smart model (`gemini-3.8-flash`), comparing 110 total claims (`95` quote-verified, `15` unverified dropped), `234` non-rejected cross-paper relations (`3` contradictions), and `3` candidate gaps (`2` survived counter-search, `1` weakened):

| Configuration | Report | Cited Papers | Valid `[Paper, p.]` | Quote-Backed Pages | Contradictions Surfaced | Corpus / Counter-Search Scope | Tokens (In / Out) | Latency (s) |
| --- | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **1. Plain RAG Baseline** | `#1` | 7 | `10/10` (`100.0%`) | `7/10` (`70.0%`) | `0` | No | `3277 / 844` | `56.83` |
| **2. Full w/o Quote Verification** | `#4` | 15 | `38/38` (`100.0%`) | `35/38` (`92.1%`) | `3` | Yes | `16311 / 2435` | `83.88` |
| **3. Full w/o Cross-Paper Relations** | `#5` | 15 | `30/30` (`100.0%`) | `30/30` (`100.0%`) | `0` | Yes | `11989 / 2721` | `79.17` |
| **4. Full ResearchLoop System** | `#3` | 13 | `37/37` (`100.0%`) | `37/37` (`100.0%`) | `3` | Yes | `14481 / 2219` | `38.50` |

**Key automated findings:**
- **Quote verification (`#3` vs `#4`):** Turning off the quote check allowed all `15` unverified claims (`13.6%` of extracted claims) into synthesis and caused `3` inline page citations in `#4` to land on pages lacking any verified verbatim quote (`92.1%` vs `100.0%`).
- **Plain RAG vs Full (`#1` vs `#3`):** Plain RAG cited fewer papers (`7` vs `13`), had only `70.0%` quote-backed page citations, surfaced `0` cross-paper contradictions, and lacked counter-search gap qualification.
- **Survey retrieval recall (`evaluation/results/retrieval_recall.json`):** Tested against *"Graph Neural Networks for Intrusion Detection: A Survey"* (`2023`, IEEE Access, `130` resolved OpenAlex references): `3/130` (`2.31%`) appeared in the 15-paper extracted corpus and `5/130` (`3.85%`) in a single-query 69-candidate pool, showing honestly how single-query + open-access-only filtering misses foundational background citations and paywalled IEEE/ACM papers.
- **Human evaluation templates (`evaluation/labels/`):** Blank templates for manual unsupported-claim verification (`30` claims), dual-rater relation grading (`100` pairs for Cohen's $\kappa$), and blind report rubric scoring (`4` anonymized systems) are exported without fabricated scores.

---

## How to Run Locally

### Prerequisites
- Docker & Docker Compose (`pgvector/pgvector:pg17`)
- [`uv`](https://docs.astral.sh/uv/) (Python >= 3.13)
- [`bun`](https://bun.sh/) (for the React + Vite frontend)
- A Gemini API key from Google AI Studio (and an optional free OpenAlex API key)

### One-Command Startup (Recommended)
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=... (and OPENALEX_API_KEY=... if available)

./start.sh
```
This starts PostgreSQL (`pgvector`), runs `alembic upgrade head`, launches FastAPI on `http://127.0.0.1:8000`, and starts the Vite React UI on `http://127.0.0.1:5173`. Pass `--with-mcp` to also launch the MCP v2 HTTP server, or `--stop-db-on-exit` to stop Postgres on `Ctrl+C`.

### Manual Setup (Step-by-Step)
#### 1. Configure Environment & Start PostgreSQL
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=... (and OPENALEX_API_KEY=... if available)

docker compose up -d
```

### 2. Install Backend Dependencies & Run Migrations
```bash
cd backend
uv sync
uv run alembic upgrade head
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
API docs will be available at `http://127.0.0.1:8000/docs`, and health check at `http://127.0.0.1:8000/health`.

### 3. Start the React Frontend
In a second terminal from the repository root:
```bash
cd frontend
bun install
bun run dev
```
Open `http://127.0.0.1:5173`. Vite proxies `/api/*` requests directly to `http://127.0.0.1:8000`.

### 4. Run Tests, Linting, and Frontend Build
```bash
cd backend
uv run ruff format --check . ../evaluation
uv run ruff check . ../evaluation
uv run pytest -v

cd ../frontend
bun run build
```

### 5. Run Evaluation Scripts & Audit Tooling
```bash
cd backend
# Compare baseline RAG, both ablations, and full system (reuses DB reports unless --fresh is passed)
uv run python ../evaluation/run_ablation.py --session-id 1

# Measure survey retrieval recall via OpenAlex
uv run python ../evaluation/run_retrieval_recall.py --session-id 1

# Export blank human audit CSVs or score filled rater sheets
uv run python ../evaluation/audit_tools.py export --session-id 1 --claim-limit 30 --pair-limit 100
# After manually filling evaluation/labels/relation_audit_rater1.csv and rater2.csv:
uv run python ../evaluation/audit_tools.py score-kappa ../evaluation/labels/relation_audit_rater1.csv ../evaluation/labels/relation_audit_rater2.csv
```

### 6. Optional: Run the MCP v2 Server
```bash
cd backend
uv run python -m app.mcp_server --transport stdio
# Or HTTP transport:
uv run python -m app.mcp_server --transport streamable-http
```

---

## Known Limitations & Disclosures

- **Corpus-relative novelty:** A gap strictly means *"not found in the retrieved open-access corpus and external counter-search sample"*, never *"nobody has studied this"*.
- **PDF parsing scope:** PyMuPDF plain-text extraction can miss quantitative metrics rendered solely inside embedded figures or complex multi-column tables.
- **Imperfect automated labels:** Relation labels (`supports`, `contradicts`, `qualifies`, `insufficient`) and quote-verified claims require human inspection for semantic entailment; users can reject or edit every relation, gap, and experiment in the UI.
- **Dependency licensing:** PDF extraction relies on PyMuPDF (`AGPL-3.0`), which should be accounted for when distributing derivatives.
