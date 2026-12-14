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
