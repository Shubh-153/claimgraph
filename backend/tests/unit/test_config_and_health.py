"""Unit tests for application settings and /health endpoint."""

from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_default_model_ids_match_blueprint() -> None:
    """Verify default Gemini model configuration."""
    settings = Settings()
    assert settings.gemini_model_extract == "gemini-4-hydrogen"
    assert settings.gemini_model_agent == "gemini-4-hydrogen"
    assert settings.gemini_model_fast == "gemini-3.5-flash-lite"
    assert settings.gemini_model_embed == "gemini-embedding-2"
    assert settings.gemini_embed_dims == 768


def test_health_returns_200_when_all_dependencies_ok() -> None:
    """Health endpoint should return 200 when Postgres, Neo4j, and Redis respond."""
    app = create_app()
    with (
        patch("app.main.check_postgres_health", new=AsyncMock(return_value=True)),
        patch("app.main.check_neo4j_health", new=AsyncMock(return_value=True)),
        patch("app.main._check_redis_health", new=AsyncMock(return_value=True)),
    ):
        client = TestClient(app)
        resp = client.get("/health")

    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "dependencies": {
            "api": "ok",
            "postgres": "ok",
            "neo4j": "ok",
            "redis": "ok",
        },
    }


def test_health_returns_503_when_dependency_down() -> None:
    """Health endpoint should return 503 when any backing service is unavailable."""
    app = create_app()
    with (
        patch("app.main.check_postgres_health", new=AsyncMock(return_value=True)),
        patch("app.main.check_neo4j_health", new=AsyncMock(return_value=False)),
        patch("app.main._check_redis_health", new=AsyncMock(return_value=True)),
    ):
        client = TestClient(app)
        resp = client.get("/health")

    assert resp.status_code == 503
    assert resp.json()["status"] == "degraded"
    assert resp.json()["dependencies"]["neo4j"] == "unavailable"
