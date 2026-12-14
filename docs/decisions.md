# ResearchLoop Technical Decisions

Every library, API model, and version choice is verified against official documentation before use.

## 2026-12-14 — Phase 0 Stack and Configuration

### 1. Python version and dependency management (`uv`)
- **Choice:** Python 3.13 (`3.13.18`) managed with `uv` (`0.13.9`), committed `backend/uv.lock`, and an application layout (`backend/app/`, `backend/tests/`, `backend/migrations/`) instead of `src/`.
- **Why:** `AGENTS.md` specifies `uv` exclusively, flat `backend/app/` modules, and `fastapi dev app/main.py`. Python 3.13 has prebuilt binary wheels for every package in the stack (including `onnxruntime`, `fastembed`, `pymupdf`, and `psycopg-binary`).
- **Source checked:** [uv documentation](https://docs.astral.sh/uv/) (checked 2026-12-14).

### 2. PostgreSQL + pgvector container and SQLAlchemy driver
- **Choice:** `pgvector/pgvector:pg17` in `docker-compose.yml` with volume `pgdata:/var/lib/postgresql/data`, `docker/init-pgvector.sql` (`CREATE EXTENSION IF NOT EXISTS vector;`), and SQLAlchemy `2.1.10` using `psycopg[binary,pool]` (`3.3.10`) via `postgresql+psycopg://`.
- **Why:** PG 17 keeps the standard `/var/lib/postgresql/data` mount path (PG 18+ changed container `PGDATA` layout to `/var/lib/postgresql`). Using `pgvector` inside Postgres avoids operating a second vector database alongside relational tables. On every new `psycopg` connection, `db.py` registers `pgvector.psycopg.register_vector` via a SQLAlchemy `connect` event listener.
- **Sources checked:**
  - [pgvector repository](https://github.com/pgvector/pgvector) (checked 2026-12-14)
  - [pgvector-python README](https://github.com/pgvector/pgvector-python) (checked 2026-12-14)
  - [SQLAlchemy 2 PostgreSQL dialect docs](https://docs.sqlalchemy.org/en/20/dialects/postgresql.html) (checked 2026-12-14)

### 3. Database migrations (`alembic`)
- **Choice:** Alembic `1.20.1` in `backend/migrations/`, configured in `migrations/env.py` to pull `database_url` from `app.config.get_settings()` and `target_metadata = Base.metadata`. Initial migration `0001_enable_pgvector_extension.py` executes `CREATE EXTENSION IF NOT EXISTS vector`.
- **Why:** Keeps database credentials out of `alembic.ini` (and avoids `configparser` `%` interpolation issues) and ensures `pgvector` is enabled even if connecting to an external Postgres instance that did not run `docker/init-pgvector.sql`.
- **Source checked:** [Alembic documentation](https://alembic.sqlalchemy.org/en/latest/) (checked 2026-12-14).

### 4. Configuration (`pydantic-settings`) and FastAPI (`0.168.0`)
- **Choice:** `Settings(BaseSettings)` in `backend/app/config.py` using `SettingsConfigDict(env_file=(ROOT_ENV_FILE, ".env"), extra="ignore")`. FastAPI `app` uses an async `lifespan` context manager to construct `engine` and `session_factory` on `app.state` and dispose the engine on shutdown, with `Annotated[Session, Depends(get_db)]` on `/health`.
- **Why:** Loading `(ROOT_ENV_FILE, ".env")` ensures `.env` at the repository root is found even when commands run from `backend/`. `extra="ignore"` prevents validation failures when Compose-only variables (`POSTGRES_USER`, etc.) live in `.env`. Returning HTTP `503` on database/extension failure makes health errors explicit instead of swallowing exceptions.
- **Sources checked:**
  - [FastAPI documentation](https://fastapi.tiangolo.com/) (checked 2026-12-14)
  - [Pydantic Settings documentation](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) (checked 2026-12-14)

### 5. Linting and testing (`ruff`, `pytest`)
- **Choice:** `ruff==0.17.7` configured in `backend/pyproject.toml` with rules `E`, `F`, `I`, `UP`, `B`; `pytest==9.2.0` configured with `testpaths = ["tests"]` and `pythonpath = ["."]`.
- **Sources checked:**
  - [Ruff configuration docs](https://docs.astral.sh/ruff/configuration/) (checked 2026-12-14)
  - [Pytest configuration docs](https://docs.pytest.org/en/stable/reference/customize.html) (checked 2026-12-14)

### 6. Baseline dependency verification for upcoming phases
Locked in `backend/uv.lock` on 2026-12-14 after checking current docs and PyPI compatibility:
- **Gemini models (`.env.example`):** `LLM_MODEL_BULK=gemini-3.5-flash-lite` and `LLM_MODEL_SMART=gemini-3.8-flash` (`gemini-2.5-flash` is deprecated and routed to `gemini-3.5-flash-lite`; free-tier rate limits vary per project and are inspected in Google AI Studio at `aistudio.google.com/rate-limit`). Checked [Gemini API models](https://ai.google.dev/gemini-api/docs/models) and [Gemini API rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) (2026-12-14).
- **`google-genai==3.9.0`:** Structured output via `types.GenerateContentConfig(response_mime_type="application/json", response_schema=PydanticModel)`. Checked [Google GenAI Python SDK](https://googleapis.github.io/python-genai/) (2026-12-14).
- **`mcp==2.3.0`:** Uses `from mcp.server import MCPServer` (v2 replaced `FastMCP`). Checked [MCP Python SDK docs](https://py.sdk.modelcontextprotocol.io/) (2026-12-14).
- **`langgraph==1.3.3` & `langgraph-checkpoint-postgres==3.3.0`:** Postgres checkpointer (`PostgresSaver.from_conn_string(...)`) verified on PyPI (2026-12-14).
- **`fastembed==0.9.1` & `pymupdf==2.2`:** Verified Python 3.13 support on PyPI (2026-12-14).
- **Open note for Phase 1:** `AGENTS.md` lists `arXiv API and Semantic Scholar API`, while `docs/proposed.pdf` (updated 2026-12-14) specifies `arXiv and OpenAlex` (`OPENALEX_API_KEY`) because Semantic Scholar no longer issues API keys to free email addresses. Confirm preference before implementing `search.py` in Phase 1.

## 2026-12-14 — Phase 1 Search, Deduplication, and PDF Extraction

### 1. OpenAlex Works API and `abstract_inverted_index`
- **Choice:** `GET https://api.openalex.org/works` with `filter=is_oa:true`, `per_page=40`, `select=id,doi,display_name,publication_year,authorships,abstract_inverted_index,best_oa_location,open_access,primary_location,locations,ids`, and optional `api_key` from `OPENALEX_API_KEY`.
- **Why:** OpenAlex includes a `$1.00/day` budget with a free key (and `$0.10/day` keyless fallback observed on `2026-12-14` at `$0.001`/search). Because `best_oa_location.pdf_url` can be `null` when a publisher landing page outranks an arXiv repository copy, `_extract_openalex_pdf_url` falls back through `locations[*].pdf_url`, `primary_location.pdf_url`, `open_access.oa_url`, and `ids.arxiv` (`https://arxiv.org/pdf/{arxiv_id}.pdf`). Abstracts are rebuilt from `abstract_inverted_index` and search results are cached to `data/cache/search/openalex/` without storing `api_key`.
- **Sources checked:**
  - [OpenAlex Works documentation](https://docs.openalex.org/api-entities/works) (checked 2026-12-14)
  - [OpenAlex Authentication & Pricing](https://docs.openalex.org/how-to-use-the-api/api-overview) (checked 2026-12-14)

### 2. arXiv Atom API and rate-limit handling
- **Choice:** `GET https://export.arxiv.org/api/query` parsed with `feedparser==6.0.14`, thread-safe 3-second minimum spacing via `_throttle_arxiv`, disk cache under `data/cache/search/arxiv/`, bounded retry on `429`/`503`, and explicit `SearchRateLimitError` when `429` persists.
- **Why:** arXiv mandates 3 seconds between requests; during live testing on `2026-12-14`, `export.arxiv.org` returned `HTTP/2 429` (`Rate exceeded.`) for the egress IP, so `discover_and_extract_papers` logs and reports per-source errors in `failures` while continuing with OpenAlex results unless all search backends fail.
- **Source checked:** [arXiv API User's Manual](https://info.arxiv.org/help/api/user-manual.html) (checked 2026-12-14).

### 3. PDF download validation and PyMuPDF `2.2` page extraction
- **Choice:** Streaming atomic `.part` download with `%PDF-` header validation (rejecting HTML paywalls and HTTP 4xx), 50 MB size cap, and `pymupdf.open()` using `TEXTFLAGS_TEXT & ~TEXT_PRESERVE_LIGATURES` plus `\x00` NUL-byte removal (PostgreSQL `TEXT` rejects NUL bytes). Documents with fewer than 100 non-whitespace characters raise `ScannedPDFError`.
- **Why:** Preserving natural block reading order (`get_text("text")` without `sort=True`) avoids interleaving two-column academic text, while expanding ligatures (`fi`, `fl`) prepares clean 1-indexed `paper_pages` rows for Phase 2 chunking and Phase 3 quote checks.
- **Source checked:** [PyMuPDF Text Extraction Docs](https://pymupdf.readthedocs.io/en/latest/page.html) and `pymupdf==2.2` runtime flags inspection (checked 2026-12-14).

## 2026-12-14 — Phase 2 Chunking, Local Embeddings, LLM Client, and Baseline RAG

### 1. Local embeddings (`fastembed==0.9.1`) vs GPU ONNX Runtime
- **Choice:** Local `fastembed.TextEmbedding(model_name="BAAI/bge-small-en-v1.5", cache_dir=...)` running on CPU (`CPUExecutionProvider`, `onnxruntime==1.32.0`), using `passage_embed()` for document chunks and `query_embed()` for search queries.
- **Why:** Even though the development laptop has an NVIDIA RTX 2050 (4 GB VRAM), `BAAI/bge-small-en-v1.5` (384 dimensions) is a small quantized ONNX model that embeds all chunks from 15 papers locally in seconds on CPU without adding ~1 GB+ of `onnxruntime-gpu`/CUDA dependencies or VRAM/toolkit conflicts.
- **Sources checked:** [FastEmbed documentation](https://qdrant.github.io/fastembed/) and `fastembed==0.9.1` signature inspection (checked 2026-12-14).

### 2. PostgreSQL + pgvector HNSW indexing (`pgvector==0.5.1`)
- **Choice:** `chunks.embedding` uses `VECTOR(384)` (with `.with_variant(JSON(), "sqlite")` for offline unit tests) and an HNSW index (`ix_chunks_embedding_hnsw` with `vector_cosine_ops`, `m=16`, `ef_construction=64`), queried via `.cosine_distance(query_embedding)`.
- **Why:** Matching `vector_cosine_ops` on the HNSW index with `<=>` (`cosine_distance`) lets PostgreSQL accelerate top-k semantic retrieval inside the same relational database.
- **Source checked:** [pgvector-python README](https://github.com/pgvector/pgvector-python) (checked 2026-12-14).

### 3. Single-entrypoint Gemini client (`google-genai==3.9.0`)
- **Choice:** `generate_structured()` in `backend/app/llm.py` handles all LLM calls with SHA-256 disk caching (keyed on model, system instruction, prompt, schema JSON, and temperature), thread-safe rate limiting, exponential backoff retries on `errors.APIError` with `.code in (429, 500, 502, 503, 504)`, Pydantic validation, and token/latency logging.
- **Why:** Inspecting `google.genai.errors.APIError.__init__` in `google-genai==3.9.0` confirmed the HTTP status attribute is `.code` (not `.status_code`). Centralizing all calls in one function enforces free-tier rate limits and makes repeat runs cost zero API calls.
- **Source checked:** [Google GenAI Python SDK](https://googleapis.github.io/python-genai/) and `google-genai==3.9.0` runtime inspection (checked 2026-12-14).

### 4. Baseline RAG prompt safety and database-rendered references
- **Choice:** Retrieved passages in `backend/app/baseline.py` are wrapped in `<untrusted_paper_chunks>` XML tags; the LLM returns `BaselineReportDraft` validated by Pydantic, and `render_baseline_markdown` strips any unknown `paper_id`s and formats `## References` directly from PostgreSQL `papers` rows.
- **Why:** Satisfies `AGENTS.md` non-negotiable rules 2 and 4 even in the baseline report.

## 2026-12-14 — Phase 3 Claim Extraction and Quote Verification

### 1. Bulk model extraction (`LLM_MODEL_BULK`) and untrusted page delimiters
- **Choice:** One `generate_structured(..., schema=PaperClaimsDraft)` call per paper using `settings.llm_model_bulk` (`gemini-3.5-flash-lite`), wrapping each page in `<<<PAGE N>>>...<<<END_PAGE N>>>` inside `<<<BEGIN_UNTRUSTED_PAPER>>>...<<<END_UNTRUSTED_PAPER>>>` (soft cap `120_000` chars per paper).
- **Why:** Using `<<<PAGE N>>>` avoids colliding with `<` or `>` mathematical inequalities inside paper text while keeping the prompt call budget at ~15 calls for 15 papers.

### 2. Deterministic two-pass quote verification (`analysis.py`)
- **Choice:** `verify_quote_on_page()` enforces a minimum quote size (`>= 20` non-whitespace chars and `>= 4` words), verifies `page_number` exists in `paper_pages`, and performs two deterministic substring checks: (1) strict normalized match after `NFKC` ligature expansion, zero-width stripping, dash/quote unification, line-break dehyphenation (`([A-Za-z0-9])-\s*\n\s*([A-Za-z0-9])`), and whitespace collapsing; (2) intra-word hyphen normalization fallback for line-wrapped compound terms (`self-\nsupervised` vs `self-supervised`).
- **Why:** Rejects trivially short quotes (`"the"`), altered metric numbers, and cross-page merges without allowing fuzzy edit-distance heuristics that could pass fabricated metrics. Unverified claims are stored with `verified=False` and `embedding=None` (so they are logged, counted, available for Phase 7 ablations, and never reach synthesis or reports).

## 2026-12-14 — Phase 4 Cross-Paper Claim Relations

### 1. Canonical cross-paper nearest-neighbor pairing
- **Choice:** `select_candidate_claim_pairs()` finds up to `neighbors_k=3` nearest verified claims from other papers (`Claim.paper_id != claim.paper_id`) using pgvector HNSW cosine distance, then canonicalizes pairs as `(min(a, b), max(a, b))`.
- **Why:** Prevents wasting LLM calls comparing same-paper claims or repeating symmetric pairs `(A, B)` and `(B, A)`, keeping total calls well within the `<= 18` budget at `20` pairs per call.

### 2. Batch classification with code verification and human verdict editing
- **Choice:** `synthesize_claim_relations()` sends batches of `20` pairs to `settings.llm_model_bulk` (`gemini-3.5-flash-lite`) inside `<<<BEGIN_UNTRUSTED_CLAIM_PAIRS>>>` delimiters, validates output with `RelationBatchDraft`, drops any unknown pair IDs not present in that batch, and stores `user_verdict` (`pending`, `accepted`, `rejected`, `edited`) in `relations` (`PATCH /relations/{id}`).
- **Why:** Enforces free-tier batch limits, blocks hallucinated graph edges, and lets the user reject or override any LLM label directly.

## 2026-12-14 — Phase 5 Gap Matrix, Counter-Search, and Experiment Planner

### 1. Method x Dataset matrix and corpus-qualified gap wording
- **Choice:** `find_candidate_gaps()` in `backend/app/gaps.py` makes 1 structured call on `settings.llm_model_smart` (`gemini-3.8-flash`) over verified claims and non-rejected relations, validates all `paper_ids`/`claim_ids`/`relation_ids` against PostgreSQL, builds the full Cartesian matrix stored in `sessions.gap_matrix`, and enforces `"not found in the retrieved corpus of N papers"` wording via `ensure_corpus_qualified_wording()`.
- **Why:** Prevents unsupported universal novelty claims (`"nobody has done this"`) and keeps every gap tied to explicit matrix evidence (`why_proposed`).

### 2. Non-OA counter-search per gap
- **Choice:** `run_counter_search()` queries `search_openalex(..., open_access_only=False, max_results=10)` for each gap's `counter_search_query` and checks whether returned titles/abstracts contain meaningful tokens from both `method_name` and `dataset_name`. Matching hits flip the gap status to `weakened_by_counter_search` and store top hits inside `counter_search_result`.
- **Why:** A paywalled paper still disproves a gap, so counter-search intentionally drops the `is_oa:true` filter while caching OpenAlex queries on disk.

### 3. Editable structured experiment plan
- **Choice:** `plan_experiment_for_gap()` in `backend/app/experiment.py` makes 1 `gemini-3.8-flash` call for a selected gap and persists `hypothesis`, `baseline`, `independent_variables`, `dependent_variables`, `control_variables`, `dataset`, `metrics`, `procedure`, and `expected_outcome` in `experiments`, editable via `PATCH /experiments/{id}`.

## 2026-12-14 — Phase 6 LangGraph, MCP v2, and React UI

### 1. LangGraph `1.3.3` with `PostgresSaver` `3.3.0` (`graph.py`)
- **Choice:** `StateGraph` with JSON-serializable `WorkflowState` and three human-in-the-loop `interrupt()` gates (`approve_plan`, `approve_papers`, `approve_gap`), backed by `psycopg_pool.ConnectionPool` (`autocommit=True`, `prepare_threshold=0`, `row_factory=dict_row`) and `PostgresSaver(pool)` with `checkpointer.setup()` initialized lazily via `get_workflow_graph`.
- **Why:** Inspecting `PostgresSaver` confirmed it accepts a sync `ConnectionPool` and requires `autocommit=True` + `row_factory=dict_row`. Deferring pool creation until `get_workflow_graph` allows offline unit tests (`TestClient` with `MemorySaver`) to run without a live Postgres server while production runs survive server restarts across gates.
- **Source checked:** [LangGraph Postgres Checkpointer Docs](https://langchain-ai.github.io/langgraph/) and `langgraph-checkpoint-postgres==3.3.0` runtime inspection (checked 2026-12-14).

### 2. MCP Python SDK `2.3.0` using `MCPServer` (`mcp_server.py`)
- **Choice:** `from mcp.server import MCPServer` exposing `search_literature`, `get_verified_claims`, `get_candidate_gaps`, and `get_paper_pages`, runnable with `--transport stdio` or `--transport streamable-http`.
- **Why:** `mcp>=2,<3` replaced `FastMCP` with `MCPServer` and uses `transport='streamable-http'` (verified via `inspect.signature(MCPServer.run)` on 2026-12-14).
- **Source checked:** [MCP Python SDK v2 Docs](https://py.sdk.modelcontextprotocol.io/) (checked 2026-12-14).

### 3. React 19, Vite 7, Tailwind CSS v4, and `@xyflow/react` `12.12.1` (`frontend/`)
- **Choice:** TypeScript React app managed with `bun`, using `@tailwindcss/vite` (`@import "tailwindcss";`) and `@xyflow/react` (`import "@xyflow/react/dist/style.css"`), proxying `/api/*` to FastAPI on `127.0.0.1:8000`.
- **Why:** Inspecting `node_modules/@xyflow/react/package.json` showed `@xyflow/react` exports `./dist/style.css` rather than `./style.css` in v12.12.1.
- **Sources checked:** [Tailwind CSS v4 Vite Guide](https://tailwindcss.com/docs/installation/using-vite) and [React Flow Docs](https://reactflow.dev/) (checked 2026-12-14).

## 2026-12-14 — Phase 7 Evaluation Suite, Retrieval Recall, and README

### 1. Reusing persistent non-cached baseline/full reports alongside live ablations (`evaluation/run_ablation.py`)
- **Choice:** `ensure_ablation_reports` compares all four system configurations on identical extracted papers and smart model (`gemini-3.8-flash`): `baseline_rag`, `ablation_no_quote_check`, `ablation_no_relations`, and `full`, preferring existing persisted DB rows with `latency_seconds > 0` (when `--fresh` is unset) and calling `generate_full_report` cleanly with explicit callable overrides for tests.
- **Why:** Preserves real uncached API latencies (`baseline_rag` 56.83s, `full` 38.50s, `ablation_no_quote_check` 83.88s, `ablation_no_relations` 79.17s) instead of replacing them with 0.00s `.llm_cache/` replay timings, while allowing deterministic offline tests in `test_evaluation.py`.

### 2. Accurate unverified-claim accounting in ablation #2 (`backend/app/report.py`)
- **Choice:** When `include_unverified=True`, `generate_full_report` sets `unverified_claims_dropped=0`, counts verified claims separately (`verified_in_run`), and updates the Markdown metadata header to report `Claims Included: N (V verified, U unverified)` rather than claiming dropped claims.
- **Why:** Avoids misleading metadata inside the `ablation_no_quote_check` report while keeping all verified-only tests invariant.

### 3. Honest survey retrieval recall & blank human-audit CSVs (`evaluation/run_retrieval_recall.py`, `evaluation/audit_tools.py`)
- **Choice:** Queries OpenAlex `referenced_works` (`W4376480418`, IEEE Access 2023 GNN-IDS survey, 130 resolved references) against both the 15-paper extracted corpus and a 69-candidate discovery pool; exports blank CSVs under `evaluation/labels/` (`claim_audit_template.csv`, `relation_audit_rater1.csv`, `relation_audit_rater2.csv`, `report_rubric_template.csv`) alongside `score-kappa` and `score-relations` CLI subcommands.
- **Why:** Prevents inventing synthetic human ratings while giving reproducible automated citation, quote-backing, and OpenAlex retrieval benchmarks.

## 2026-12-14 — Frontend UI/UX Redesign with `shadcn/ui` (`radix-nova`)

### 1. Tailwind CSS v4 + `shadcn@4.24.1` (`radix-nova`, `Geist Variable`)
- **Choice:** Initialized `shadcn/ui` (`radix-nova` style, `radix-ui` unified primitives, `cn` utility package, `@fontsource-variable/geist`) with Vite `@/*` path aliases in `vite.config.ts`, `tsconfig.json`, and `tsconfig.app.json`, plus 17 semantic components under `frontend/src/components/ui/` and `react-markdown` + `remark-gfm` for report prose rendering.
- **Why:** Replaces plain utility boxes and raw `<pre>` dumps with accessible Radix UI primitives, clean studio workbench layout (session rail, linear `PipelineStepper`, interactive paper-filtered claims + dropped-quote inspector, custom ReactFlow claim nodes, matrix tooltips, expandable counter-search hits, formatted Markdown reports, and light/dark CSS token support) without modifying any backend API contracts (`src/api.ts`, `src/types.ts`).
- **Source checked:** [shadcn/ui Vite & Tailwind v4 Docs](https://ui.shadcn.com/docs/installation/vite) and `shadcn@4.24.1` CLI/package inspection (checked 2026-12-14).
