"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for ClaimGraph API and worker."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = "local"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Google Gemini API
    gemini_api_key: str = ""
    gemini_api_keys: str = ""
    gemini_model_extract: str = "gemini-4-hydrogen"
    gemini_model_extract_fallback: str = "gemini-3.8-flash"
    gemini_model_agent: str = "gemini-4-hydrogen"
    gemini_model_fast: str = "gemini-3.5-flash-lite"
    gemini_model_embed: str = "gemini-embedding-2"
    gemini_embed_dims: int = 768

    # PostgreSQL + pgvector
    database_url: str = (
        "postgresql+asyncpg://claimgraph:claimgraph_dev_password@postgres:5432/claimgraph"
    )

    # Neo4j
    neo4j_uri: str = "bolt://neo4j:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "claimgraph_neo4j_password"

    # Redis
    redis_url: str = "redis://redis:6379/0"

    # AWS / S3 (empty bucket or ENVIRONMENT=local uses local_s3_dir fallback)
    aws_region: str = "us-east-1"
    aws_s3_bucket: str = ""
    s3_presign_ttl_seconds: int = 900
    local_s3_dir: str = "data/local_s3"

    # Ingestion & Retrieval limits
    arxiv_rate_limit_seconds: float = 3.0
    semantic_scholar_api_key: str = ""
    seed_list_path: str = "data/seed_list.csv"
    alias_auto_merge_threshold: float = 0.90
    alias_llm_check_threshold: float = 0.82
    max_cypher_hops: int = 3

    def resolved_gemini_api_keys(self) -> list[str]:
        """Return ordered unique Gemini API keys from GEMINI_API_KEYS or fallback GEMINI_API_KEY."""
        keys: list[str] = []
        if self.gemini_api_keys.strip():
            for raw in self.gemini_api_keys.split(","):
                cleaned = raw.strip()
                if cleaned and cleaned not in keys:
                    keys.append(cleaned)
        if not keys and self.gemini_api_key.strip():
            keys.append(self.gemini_api_key.strip())
        return keys


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
