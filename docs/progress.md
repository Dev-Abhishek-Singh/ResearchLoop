# ResearchLoop Progress

## Phase 0: Setup — Complete (2026-12-14)

### Completed
- Initialized git repository with `.gitignore`, `.env.example`, `docker-compose.yml`, and `docker/init-pgvector.sql` (`pgvector/pgvector:pg17` on `127.0.0.1:5432`).
- Set up `backend/` Python `3.13` environment with `uv`, pinned project dependencies, and committed `backend/uv.lock`.
- Configured Alembic migrations in `backend/alembic.ini` and `backend/migrations/` with initial revision `0001_enable_pgvector_extension.py`.
- Implemented `backend/app/config.py` (`Settings`, `get_settings`), `backend/app/db.py` (`Base`, `create_db_engine`, `create_session_factory`, `get_db`, `check_database_health`), and `backend/app/main.py` (`lifespan`, `GET /health`).
- Added unit tests in `backend/tests/test_health.py` covering healthy `200`, database-failure `503`, and default configuration.
- Recorded library and model verification in `docs/decisions.md` and Phase 0 explanation + viva prep in `docs/walkthrough/phase-0.md`.

### Verification
- `uv run ruff check .` and `uv run ruff format --check .`: passed.
- `uv run pytest -v`: 3 passed.
- Live run: `docker compose up -d --wait`, `uv run alembic upgrade head`, `uv run fastapi dev app/main.py --host 127.0.0.1 --port 8000`, and `curl -i -sS http://127.0.0.1:8000/health` returned `HTTP/1.1 200 OK` with `{"status":"ok","database":"ok","pgvector":true}`.

## Phase 1: Search, Deduplication, PDF Download, and Page Extraction — Complete (2026-12-14)

### Completed
- Added ORM models `ResearchSession`, `Paper`, `SessionPaper`, and `PaperPage` in `backend/app/db.py` with Alembic revision `0002_add_sessions_papers_and_pages.py`.
- Added Pydantic data contracts in `backend/app/schemas.py` (`PaperCandidate`, `PageText`, `DiscoverRequest`, `DiscoverResponse`, `PaperSummary`, `PaperDetail`, `PaperFailure`).
- Implemented `backend/app/search.py` (`search_arxiv` with 3-second throttling, `search_openalex` with `abstract_inverted_index` reconstruction and disk caching, `deduplicate_candidates`, and `discover_and_extract_papers`).
- Implemented `backend/app/pdf.py` (`download_pdf` with atomic `.part` writes, `%PDF-` validation, and retry handling; `extract_pages` using PyMuPDF with `~TEXT_PRESERVE_LIGATURES`, NUL-byte sanitization, and `ScannedPDFError` detection).
- Added routes `POST /sessions/discover`, `GET /sessions/{session_id}/papers`, and `GET /papers/{paper_id}` in `backend/app/main.py`.
- Added fixture-based unit and API tests in `backend/tests/test_pdf.py` and `backend/tests/test_search.py`.
- Updated `docs/decisions.md` and wrote `docs/walkthrough/phase-1.md`.

### Verification
- `uv run ruff format --check .` and `uv run ruff check .`: passed.
- `uv run pytest -v`: 15 passed.
- Live run: `POST /sessions/discover` for `"graph neural networks for network intrusion detection"` (`target_papers=15`) found `80` raw candidates across arXiv and OpenAlex, deduplicated to `72`, downloaded and extracted `15` papers (`243` total pages stored in `paper_pages`, `0` failures).

### Next
- Wait for user approval before starting Phase 2 (chunking, embeddings, and baseline RAG report).

## Phase 2: Chunking, Local Embeddings, LLM Client, and Baseline RAG — Complete (2026-12-14)

### Completed
- Added `Chunk` (`chunks` with `VECTOR(384)` + HNSW `vector_cosine_ops` index) and `Report` (`reports`) in `backend/app/db.py` with Alembic migration `0003_add_chunks_and_reports.py`.
- Implemented page-aware overlapping chunking (`chunk_text`, `chunk_pages`) in `backend/app/pdf.py`.
- Implemented local 384-d embeddings (`BAAI/bge-small-en-v1.5` via `fastembed` on CPU), idempotent session indexing (`index_session_chunks`), and `pgvector` cosine retrieval (`retrieve_similar_chunks`) in `backend/app/embeddings.py`.
- Implemented single-entrypoint structured Gemini wrapper (`generate_structured`) in `backend/app/llm.py` with SHA-256 disk cache, rate limiting, exponential backoff on 429, Pydantic validation, and token/latency logging.
- Implemented plain RAG baseline (`build_baseline_prompt`, `render_baseline_markdown`, `run_baseline_rag`) in `backend/app/baseline.py` and wired `POST /sessions/{session_id}/baseline` and `GET /sessions/{session_id}/reports` in `backend/app/main.py`.
- Added offline fixture/fake-LLM tests in `backend/tests/test_embeddings.py`, `backend/tests/test_llm.py`, and `backend/tests/test_baseline.py`.
- Updated `docs/decisions.md` and wrote `docs/walkthrough/phase-2.md`.

### Verification
- `uv run ruff format --check .` and `uv run ruff check .`: passed.
- `uv run pytest -v`: 23 passed.
- Live run: `uv run alembic upgrade head` (`0002 -> 0003`), then `POST /sessions/1/baseline` (`top_k=12`) indexed `1014` chunks locally across the 15 stored papers, retrieved `12` chunks via `pgvector`, and generated report `id=1` (`gemini-3.8-flash`, `prompt_tokens=3277`, `output_tokens=844`, `56.83s`) citing `[1, 2, 3, 4, 9, 11, 12]` with database-rendered references; repeat call verified `chunks_indexed=0`, `cached=True`, `latency_seconds=0.0`.

### Next
- Wait for user approval before starting Phase 3 (claim extraction and quote verification).

## Phase 3: Claim Extraction and Quote Verification — Complete (2026-12-14)

### Completed
- Added `Claim` (`claims` table with `paper_id`, `page_number`, `quote`, `verified`, `verification_reason`, and HNSW-indexed `VECTOR(384)` `embedding`) in `backend/app/db.py` with Alembic migration `0004_add_claims.py`.
- Added Phase 3 Pydantic schemas (`ExtractedClaimDraft`, `PaperClaimsDraft`, `ClaimSummary`, `ExtractClaimsRequest`, `ExtractClaimsResponse`) in `backend/app/schemas.py` and increased default `llm.py` retry budget to `max_retries=4`.
- Implemented `backend/app/analysis.py` (`normalize_for_quote_match`, `verify_quote_on_page`, `build_claim_extraction_prompt`, `extract_and_verify_claims`) using `gemini-3.5-flash-lite` (`LLM_MODEL_BULK`), `<<<PAGE N>>>` untrusted delimiters, deterministic two-pass quote checking, and local embedding only for verified claims.
- Wired `POST /sessions/{session_id}/claims` and `GET /sessions/{session_id}/claims` (`verified_only=True` default) in `backend/app/main.py`.
- Added offline unit and API tests in `backend/tests/test_analysis.py`.
- Updated `docs/decisions.md` and wrote `docs/walkthrough/phase-3.md`.

### Verification
- `uv run ruff format --check .` and `uv run ruff check .`: passed.
- `uv run pytest -v`: 26 passed.
- Live run: `uv run alembic upgrade head` (`0003 -> 0004`), then `POST /sessions/1/claims` processed all `15` papers (`gemini-3.5-flash-lite`, `prompt_tokens=256226`, `output_tokens=12322`), extracted `110` candidate claims, verified and embedded `95` (`95/95`), and dropped `15` unverified claims (`0` embedded); `GET /sessions/1/claims` returned `95` verified claims and repeat `POST` was idempotent (`papers_processed=0`, `prompt_tokens=0`).

### Next
- Wait for user approval before starting Phase 4 (cross-paper claim relations).

## Phase 4: Cross-Paper Claim Relations — Complete (2026-12-14)

### Completed
- Added `ClaimRelation` (`relations` table storing `claim_a_id`, `claim_b_id`, `label`, `reason`, `similarity`, `user_verdict`) in `backend/app/db.py` with Alembic migration `0005_add_relations.py`.
- Added relation configuration (`relation_neighbors_k=3`, `relation_batch_size=20`) in `backend/app/config.py` and Pydantic schemas (`ClaimRelationDraft`, `RelationBatchDraft`, `RelateClaimsRequest`, `RelationUpdateRequest`, `RelationDetail`, `RelateClaimsResponse`) in `backend/app/schemas.py`.
- Implemented `backend/app/synthesis.py` (`select_candidate_claim_pairs`, `build_relation_batch_prompt`, `synthesize_claim_relations`, `list_session_relations`, `update_relation_verdict`) pairing each verified claim with up to 3 nearest cross-paper neighbors, classifying batches of 20 via `gemini-3.5-flash-lite`, rejecting unknown LLM pair IDs, and supporting user edits/rejections.
- Wired `POST /sessions/{session_id}/relations`, `GET /sessions/{session_id}/relations`, and `PATCH /relations/{relation_id}` in `backend/app/main.py`.
- Added offline tests in `backend/tests/test_synthesis.py`.
- Updated `docs/decisions.md` and wrote `docs/walkthrough/phase-4.md`.

### Verification
- `uv run ruff format --check .` and `uv run ruff check .`: passed.
- `uv run pytest -v`: 29 passed.
- Live run: `uv run alembic upgrade head` (`0004 -> 0005`), then `POST /sessions/1/relations` paired `95` verified claims into `234` cross-paper pairs across `12` batches (`gemini-3.5-flash-lite`, `prompt_tokens=68181`, `output_tokens=16783`), producing `supports=85`, `insufficient=136`, `qualifies=10`, `contradicts=3`; `GET /sessions/1/relations?label=contradicts` returned all `3` contradictions with both source papers, pages, and quotes, and repeat `POST` was idempotent (`batches_sent=0`, `relations_created=0`).

### Next
- Wait for user approval before starting Phase 5 (gap matrix, counter-search, and experiment plan).

## Phase 5: Gap Matrix, Counter-Search, and Experiment Plan — Complete (2026-12-14)

### Completed
- Added `Gap` (`gaps`), `ExperimentPlan` (`experiments`), and `ResearchSession.gap_matrix` in `backend/app/db.py` with Alembic migration `0006_add_gaps_and_experiments.py` and Phase 5 schemas in `backend/app/schemas.py`.
- Implemented `backend/app/gaps.py` (`ensure_corpus_qualified_wording`, `run_counter_search`, `build_gap_prompt`, `find_candidate_gaps`, `list_session_gaps`, `update_gap`) using `gemini-3.8-flash` (`LLM_MODEL_SMART`), strict ID validation against Postgres records, corpus-qualified wording enforcement, and non-OA OpenAlex counter-search per gap.
- Implemented `backend/app/experiment.py` (`build_experiment_prompt`, `plan_experiment_for_gap`, `list_session_experiments`, `update_experiment_plan`) using `gemini-3.8-flash` with full edit/accept/reject support.
- Wired `POST/GET /sessions/{session_id}/gaps`, `PATCH /gaps/{gap_id}`, `POST /sessions/{session_id}/experiment`, `GET /sessions/{session_id}/experiments`, and `PATCH /experiments/{experiment_id}` in `backend/app/main.py`.
- Added offline tests in `backend/tests/test_gaps_and_experiment.py`.
- Updated `docs/decisions.md` and wrote `docs/walkthrough/phase-5.md`.

### Verification
- `uv run ruff format --check .` and `uv run ruff check .`: passed.
- `uv run pytest -v`: 31 passed.
- Live run: `uv run alembic upgrade head` (`0005 -> 0006`), `POST /sessions/1/gaps` (`gemini-3.8-flash`, `prompt_tokens=9711`, `output_tokens=1266`) built a `6x5` matrix (`9/30` covered cells) and proposed `3` corpus-qualified gaps (`2` survived OpenAlex counter-search as `candidate`, `1` flagged `weakened_by_counter_search`); `POST /sessions/1/experiment` (`gemini-3.8-flash`, `prompt_tokens=858`, `output_tokens=680`, `30.54s`) generated experiment `id=1` targeting gap `1` with a 6-step protocol.

## Phase 6: LangGraph Workflow, Approval Routes, React UI, Claim Graph, MCP Server
Status: complete (awaiting user approval before Phase 7).

### Implemented
- `backend/app/planner.py`: added `generate_research_plan` and `PlannerSessionNotFoundError` for structured research plan generation.
- `backend/app/report.py`: added `build_full_report_prompt`, `render_full_report_markdown`, and `generate_full_report` (excludes unverified claims from synthesis by default, logs dropped unverified claims, enforces corpus-qualified wording, and renders references solely from PostgreSQL `papers` rows).
- `backend/app/search.py`: added `search_and_store_candidates` and `ingest_approved_papers` for two-step paper approval and PDF ingestion.
- `backend/app/graph.py`: implemented the 10-node LangGraph `StateGraph` (`WorkflowState`, `thread_id_for`, `to_psycopg_conn_string`, `create_checkpointer_pool`, `build_workflow_graph`, `start_workflow_session`, `get_workflow_status`, `resume_workflow_session`) with `PostgresSaver` checkpointing and three `interrupt()` gates (`approve_plan`, `approve_papers`, `approve_gap`), keeping nodes free of pre-interrupt DB side effects.
- `backend/app/mcp_server.py`: implemented `MCPServer("ResearchLoop")` (`mcp>=2,<3`) exposing `search_literature`, `get_verified_claims`, `get_candidate_gaps`, and `get_paper_pages` over `stdio` or `streamable-http`.
- `backend/app/schemas.py` and `backend/app/main.py`: added `CORSMiddleware`, lazy Postgres workflow initialization, `GET /sessions`, `POST /sessions/{id}/report`, `POST /workflows/start`, `GET /sessions/{id}/workflow`, and `POST /sessions/{id}/workflow/resume`.
- `backend/tests/test_graph_report_mcp.py`: added unit tests for full cited report reference rendering/filtering, LangGraph `interrupt()` checkpoint survival across graph rebuilds, and `MCPServer` tool registration.
- `frontend/`: built the React, TypeScript, Vite, Tailwind, and `@xyflow/react` workspace (`WorkflowGatePanel`, `ClaimGraph` with relation accept/edit/reject, `GapsAndExperimentPanel`, and `/api` Vite proxy).
- `docs/decisions.md` and `docs/walkthrough/phase-6.md`: documented Phase 6 dependency verification notes and first-principles walkthrough with five viva questions and answers.

### Verified
- Live full cited report on Session 1 (`POST /sessions/1/report`): `HTTP 200`, `report_id=3`, `kind='full'`, `model='gemini-3.8-flash'`, `corpus_size=15`, `verified_claims_count=95`, `unverified_claims_dropped=15`, `relations_count=234`, `cited_paper_ids=[1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15]`, `prompt_tokens=14481`, `output_tokens=2219`, `latency_seconds=38.496`.
- Live server-restart survival on Session 2: `POST /workflows/start` paused at `approve_plan` (`status='planning'`); after killing and restarting the FastAPI server, `GET /sessions/2/workflow` returned `thread_id='session-2'`, `paused=True`, `pending_gate='approve_plan'`; `POST /sessions/2/workflow/resume` resumed cleanly to `status='papers_discovered'`, `pending_gate='approve_papers'` with `17` candidate papers.
- Live MCP v2 check (`uv run python -m app.mcp_server --help` and live calls): Session 1 returned `95` verified claims and `3` gaps.
- Live Vite frontend + proxy (`http://127.0.0.1:5173/` and `/api/sessions`): `HTTP/1.1 200 OK` and returned both sessions `[(2, 'papers_discovered'), (1, 'completed')]`.
- Backend lint/tests (`uv run ruff format --check .`, `uv run ruff check .`, `uv run pytest -v`) and frontend production build (`bun run build`) passed cleanly.

### Next
- Proceeded to Phase 7 upon user approval.

## Phase 7: Evaluation Suite, Ablations, README, and Repository Packaging
Status: complete.

### Implemented
- `backend/app/report.py`: updated `generate_full_report` and `render_full_report_markdown` so `ablation_no_quote_check` accurately sets `unverified_claims_dropped=0` and disambiguates verified vs. unverified included claims in the Markdown header.
- `evaluation/questions.json`: curated 12 domain research questions in network intrusion detection and graph representation learning.
- `evaluation/metrics.py`: implemented `parse_inline_citations`, `evaluate_report_grounding`, `compute_precision_recall_f1`, `compute_cohens_kappa`, and `compute_retrieval_recall` (reusing `normalize_doi` and `normalize_title` from `app.search`).
- `evaluation/run_ablation.py`: compares `baseline_rag`, `ablation_no_quote_check`, `ablation_no_relations`, and `full` under identical corpus papers and `gemini-3.8-flash`, persisting `evaluation/results/ablation_results.json` and `evaluation/results/ablation_summary.md`.
- `evaluation/run_retrieval_recall.py`: compares extracted corpus and discovery candidates against OpenAlex `referenced_works` of a published survey (`evaluation/results/retrieval_recall.json`).
- `evaluation/audit_tools.py`: exports blank blind human-audit CSV templates under `evaluation/labels/` and scores completed sheets via `score-kappa` and `score-relations`.
- `backend/tests/test_evaluation.py`: added 4 unit tests covering inline citation parsing, F1/kappa math, retrieval recall matching, and end-to-end 4-configuration ablation scoring with fake LLM/embeddings.
- `README.md`, `docs/decisions.md`, `docs/walkthrough/phase-7.md`: documented problem solved, Mermaid workflow diagram, flat architecture, measured Session 1 ablation/recall results, setup instructions, evaluation commands, and five viva Q&As.

### Verified
- Live 4-configuration ablation on Session 1 (`uv run python ../evaluation/run_ablation.py --session-id 1`, model `gemini-3.8-flash`, 15 papers / 95 verified / 15 unverified dropped / 234 relations / 3 contradictions / 3 gaps):
  - `baseline_rag` (`#1`): 7 cited papers, `10/10` (`100.0%`) valid `[Paper, p.]`, `7/10` (`70.0%`) quote-backed pages, `0` contradictions surfaced, no corpus/counter-search provenance (`3277/844` tokens, `56.83s`, `707` words).
  - `ablation_no_quote_check` (`#4`): 15 cited papers, `38/38` valid `[Paper, p.]`, `35/38` (`92.1%`) quote-backed pages (3 citations landed on unverified-only pages), `3` contradictions surfaced (`16311/2435` tokens, `83.88s`, `2268` words).
  - `ablation_no_relations` (`#5`): 15 cited papers, `30/30` (`100.0%`) quote-backed pages, `0` contradictions surfaced (`11989/2721` tokens, `79.17s`, `2221` words).
  - `full` (`#3`): 13 cited papers, `37/37` (`100.0%`) quote-backed pages, `3` contradictions highlighted, full corpus/counter-search provenance (`14481/2219` tokens, `38.50s`, `2011` words).
- Live survey retrieval recall (`uv run python ../evaluation/run_retrieval_recall.py --session-id 1` against `https://openalex.org/W4376480418`, IEEE Access 2023 GNN-IDS survey, `130` resolved references): `3/130` (`2.31%`) extracted corpus recall, `5/130` (`3.85%`) single-query 69-candidate discovery recall.
- Audit CSV export (`uv run python ../evaluation/audit_tools.py export --session-id 1 --claim-limit 30 --pair-limit 100`): generated 4 blank human-annotation CSVs in `evaluation/labels/`.

### Next
- Complete human grading templates in `evaluation/labels/` when ready for viva scoring with `evaluation/audit_tools.py score-kappa` and `score-relations`.

## UI/UX Redesign (`shadcn/ui` Workbench)
Status: built and type-checked (`tsc -b && vite build` clean); API contracts (`src/api.ts`, `src/types.ts`) unchanged. Live Chrome inspection in the browser subagent could not run in this session because `chrome_devtools` MCP was not attached.

### Implemented
- `frontend/components.json`, `frontend/vite.config.ts`, `frontend/tsconfig*.json`, `frontend/src/index.css`: configured `@/` path aliases and `shadcn@4.24.1` (`radix-nova`, `radix-ui`, `@fontsource-variable/geist`, CSS OKLCH theme tokens, Light/Dark mode, and `.research-prose` Markdown typography).
- `frontend/src/components/ui/`: added `shadcn/ui` primitives (`alert`, `badge`, `button`, `card`, `checkbox`, `dialog`, `input`, `label`, `radio-group`, `scroll-area`, `select`, `separator`, `sheet`, `table`, `tabs`, `textarea`, `tooltip`).
- `frontend/src/App.tsx`, `PipelineStepper.tsx`, `WorkflowGatePanel.tsx`, `ClaimGraph.tsx`, `GapsAndExperimentPanel.tsx`, `MarkdownReport.tsx`: built two-column session workbench shell, `New Workflow` dialog, interactive stage stepper, searchable Gate 2 curation list, custom `@xyflow/react` `ClaimNodeView` + MiniMap + adjudication panel, clickable paper->claims filter + dropped-claim inspector, Method x Dataset matrix with hover tooltips and counter-search hit drilldowns, and formatted vs. raw Markdown reports with clipboard copy.
