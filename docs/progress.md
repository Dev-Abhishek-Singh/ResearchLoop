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

### Next
- Wait for user approval before starting Phase 6 (LangGraph workflow, approvals, React UI, claim graph, and MCP server).
