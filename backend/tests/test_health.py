"""Tests for the Phase 0 health route and configuration."""

from collections.abc import Iterator

from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from app.config import Settings
from app.db import get_db
from app.main import app


class FakeHealthySession:
    """Minimal session double simulating PostgreSQL with pgvector installed."""

    def execute(self, statement: object) -> object:
        query = str(statement)

        class _ScalarResult:
            def __init__(self, value: object) -> None:
                self._value = value

            def scalar_one(self) -> object:
                return self._value

        if "pg_extension" in query:
            return _ScalarResult(True)
        return _ScalarResult(1)

    def get_bind(self) -> object:
        class _Dialect:
            name = "postgresql"

        class _Bind:
            dialect = _Dialect()

        return _Bind()


class FakeBrokenSession:
    """Minimal session double simulating an unreachable database."""

    def execute(self, statement: object) -> object:
        raise OperationalError(
            str(statement),
            params=None,
            orig=OSError("connection refused"),
        )


def test_health_returns_ok_when_database_and_pgvector_are_ready() -> None:
    """GET /health returns 200 and pgvector=True when the DB probe succeeds."""

    def _override_db() -> Iterator[FakeHealthySession]:
        yield FakeHealthySession()

    app.dependency_overrides[get_db] = _override_db
    try:
        with TestClient(app) as client:
            response = client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "database": "ok",
        "pgvector": True,
    }


def test_health_returns_503_when_database_is_unreachable() -> None:
    """GET /health returns 503 explicitly rather than swallowing DB failures."""

    def _override_broken_db() -> Iterator[FakeBrokenSession]:
        yield FakeBrokenSession()

    app.dependency_overrides[get_db] = _override_broken_db
    try:
        with TestClient(app) as client:
            response = client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["database"] == "error"
    assert payload["pgvector"] is False
    assert "connection refused" in payload["detail"]


def test_settings_defaults_load_without_secrets() -> None:
    """Settings construct cleanly using safe local defaults."""
    settings = Settings(_env_file=None)
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_dimensions == 384
    assert settings.gemini_api_key == ""
    assert text("SELECT 1").text == "SELECT 1"
