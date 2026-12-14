# Phase 0 Walkthrough: Project Skeleton, Config, Database, and Health Check

This walkthrough explains every piece built in Phase 0 from first principles so you can explain and defend each design decision.

## What Phase 0 Built

Phase 0 establishes the foundation before any research logic exists:

1. **Reproducible Python environment (`backend/pyproject.toml`, `backend/uv.lock`, `backend/.python-version`):**
   `uv` pins Python `3.13` and locks exact versions of every dependency in `uv.lock`. Anyone cloning the repo runs `uv sync` to get the exact same environment.
2. **PostgreSQL + pgvector container (`docker-compose.yml`, `docker/init-pgvector.sql`):**
   Runs PostgreSQL 17 with the `pgvector` extension preinstalled on `127.0.0.1:5432` and enables the `vector` extension automatically on first boot via `/docker-entrypoint-initdb.d/01-pgvector.sql`.
3. **Configuration without secrets in code (`.env.example`, `backend/app/config.py`):**
   Reads `DATABASE_URL`, model names, and API keys from environment variables or the repo-root `.env` file via `pydantic-settings`.
4. **Database engine, session management, and migrations (`backend/app/db.py`, `backend/alembic.ini`, `backend/migrations/`):**
   Creates the SQLAlchemy 2 engine, attaches pgvector type registration per connection, provides request-scoped `Session` objects, and sets up Alembic with an initial `0001` migration that runs `CREATE EXTENSION IF NOT EXISTS vector`.
5. **FastAPI entrypoint and health endpoint (`backend/app/main.py`):**
   Starts and cleans up the database pool in a FastAPI `lifespan` handler and exposes `GET /health`.
6. **Automated tests (`backend/tests/test_health.py`):**
   Verifies `GET /health` returns HTTP `200` when the database and pgvector are ready, returns HTTP `503` when the database fails, and loads safe defaults when `.env` has no secrets.

## How `GET /health` Works Step by Step

1. When FastAPI starts, `lifespan()` in `backend/app/main.py` calls `get_settings()` (cached with `@lru_cache` so `.env` is read once).
2. `lifespan()` calls `create_db_engine(settings.database_url)` and `create_session_factory(engine)`, storing both on `app.state`.
3. When a client sends `GET /health`, FastAPI resolves `Depends(get_db)`:
   - `get_db(request)` grabs `request.app.state.session_factory`, opens a SQLAlchemy `Session`, yields it to the route, and guarantees `session.close()` in `finally`.
4. `health_check()` calls `check_database_health(session)`:
   - First runs `SELECT 1` to prove PostgreSQL accepts queries.
   - Then checks `SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')` to prove `pgvector` is installed in this database.
5. On success, it returns HTTP `200` with `{"status": "ok", "database": "ok", "pgvector": True}`.
6. If SQLAlchemy raises `SQLAlchemyError`, the route logs the traceback and returns HTTP `503` (`Service Unavailable`) with the failure detail rather than hiding the error or returning a fake `"ok"`.
7. When FastAPI shuts down, the `finally` block in `lifespan()` calls `engine.dispose()` to close pooled TCP connections cleanly.

## Why `register_vector` Uses a `connect` Event Listener

PostgreSQL extensions like `vector` are custom types created per database. Standard `psycopg` knows `int`, `text`, and `jsonb`, but does not automatically convert PostgreSQL `vector` columns into Python lists. Calling `register_vector(dbapi_connection)` on SQLAlchemy's `"connect"` event teaches each new connection how to serialize and deserialize `vector` values.

There is a subtle ordering rule: `register_vector` queries PostgreSQL's `pg_type` catalog for the `vector` type, so `CREATE EXTENSION IF NOT EXISTS vector` must already exist in that database before pooled app connections open. That is why both `docker/init-pgvector.sql` (for Docker) and Alembic migration `0001` (which connects with an unhooked engine in `migrations/env.py`) create the extension upfront.

---

## Five Likely Viva Questions and Answers

### 1. Why did you choose PostgreSQL with `pgvector` instead of SQLite plus a separate vector database like Chroma or FAISS?
A research session links structured relational records (sessions, papers, claims, evidence relations, gaps, experiments) directly to vector similarity search (finding nearest chunks for RAG and nearest claims across papers). Putting both in PostgreSQL + `pgvector` lets us run relational joins and vector distance queries inside one ACID database, in one backup/container, and even share Postgres with LangGraph's `PostgresSaver` checkpointer in Phase 6.

### 2. Why does `config.py` use `ROOT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"` and `extra="ignore"`?
Developers and scripts often run commands from `backend/` (like `uv run fastapi dev app/main.py` or `uv run pytest`) rather than the repository root. If `pydantic-settings` only looked for `".env"` in the current working directory, it would miss `.env` at the repo root. Setting `env_file=(ROOT_ENV_FILE, ".env")` finds the root `.env` reliably, and `extra="ignore"` prevents Pydantic from crashing on Compose-only keys like `POSTGRES_USER` or `POSTGRES_DB`.

### 3. Why initialize the database engine in FastAPI `lifespan` instead of at module import time?
Creating the engine inside `lifespan` avoids side effects on module import, ensures `engine.dispose()` runs cleanly on shutdown so connections do not leak, and keeps tests decoupled from a live Postgres server. In `tests/test_health.py`, `app.dependency_overrides[get_db]` swaps in lightweight session doubles so unit tests verify both healthy (`200`) and failing (`503`) paths in milliseconds without needing external services.

### 4. Why does `GET /health` return HTTP `503` when the database fails instead of returning `200 {"status": "error"}` or letting an unhandled exception return `500`?
Monitoring probes, Docker health checks, and reverse proxies look at the HTTP status code: `200` means ready to serve traffic, while `503 Service Unavailable` tells callers the service is temporarily unable to handle database-backed requests. Catching `SQLAlchemyError` explicitly logs the real root cause and returns structured JSON diagnostics without swallowing the failure.

### 5. Why use `uv` and commit `uv.lock`, and why pin Python 3.13?
`uv` manages both the Python version and dependencies in one tool, replacing `pip` + `venv` + `requirements.txt`. `pyproject.toml` lists direct dependencies (for example, `mcp>=2,<3`), while `uv.lock` records the exact resolved versions and hashes of all transitive packages so builds are identical across machines. Python 3.13 ensures every compiled wheel in the stack (`onnxruntime`, `fastembed`, `pymupdf`, `psycopg-binary`) installs cleanly without compiling C extensions from source.
