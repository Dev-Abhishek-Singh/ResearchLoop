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

### Next
- Wait for user approval before starting Phase 1 (search, deduplication, PDF download, and page-level extraction).
