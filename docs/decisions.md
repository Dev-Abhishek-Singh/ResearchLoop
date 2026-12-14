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
