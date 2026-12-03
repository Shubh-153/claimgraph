"""FastAPI entrypoint, router registration, and readiness probe."""

import asyncio
from contextlib import asynccontextmanager
from typing import Any

import redis.asyncio as aioredis
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import gaps, graph, papers, query, review
from app.config import get_settings
from app.db.neo4j import check_neo4j_health, close_neo4j_driver
from app.db.postgres import check_postgres_health, close_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup and shutdown of shared database connections."""
    yield
    await close_neo4j_driver()
    await close_engine()


def create_app() -> FastAPI:
    """Build and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title="ClaimGraph API",
        version="0.1.0",
        description="AI Research Paper Claim-Graph Explorer & Thesis Gap Finder",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=(
            ["*"] if settings.app_env == "development" or settings.environment == "local" else []
        ),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(papers.router, tags=["papers"])
    app.include_router(graph.router, tags=["graph"])
    app.include_router(query.router, tags=["query"])
    app.include_router(gaps.router, tags=["gaps"])
    app.include_router(review.router, tags=["review"])

    @app.get("/health")
    async def health() -> JSONResponse:
        """Readiness probe verifying Postgres (SELECT 1 + vector), Neo4j Bolt, and Redis."""
        postgres_ok, neo4j_ok, redis_ok = await asyncio.gather(
            check_postgres_health(),
            check_neo4j_health(),
            _check_redis_health(settings.redis_url),
        )

        dependencies: dict[str, str] = {
            "api": "ok",
            "postgres": "ok" if postgres_ok else "unavailable",
            "neo4j": "ok" if neo4j_ok else "unavailable",
            "redis": "ok" if redis_ok else "unavailable",
        }
        all_ok = postgres_ok and neo4j_ok and redis_ok
        payload: dict[str, Any] = {
            "status": "ok" if all_ok else "degraded",
            "dependencies": dependencies,
        }
        return JSONResponse(status_code=200 if all_ok else 503, content=payload)

    return app


async def _check_redis_health(redis_url: str) -> bool:
    """Ping Redis to verify queue and pub/sub availability."""
    client = aioredis.from_url(redis_url)
    try:
        return bool(await client.ping())
    except Exception:
        return False
    finally:
        await client.aclose()


app = create_app()
