"""Initial PostgreSQL + pgvector schema for ClaimGraph.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-03
"""

from alembic import op

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create pgvector extension, core tables, and HNSW/GIN indexes."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS papers (
            arxiv_id VARCHAR(32) PRIMARY KEY,
            title TEXT NOT NULL,
            authors JSONB NOT NULL,
            published_date DATE,
            abstract TEXT,
            s3_pdf_key TEXT,
            ingestion_status VARCHAR(24) DEFAULT 'completed',
            created_at TIMESTAMPTZ DEFAULT NOW()
        );
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS document_chunks (
            chunk_id UUID PRIMARY KEY,
            arxiv_id VARCHAR(32) REFERENCES papers(arxiv_id) ON DELETE CASCADE,
            section_ref VARCHAR(64),
            content TEXT NOT NULL,
            embedding VECTOR(768),
            search_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
        );
        """
    )

    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
            ON document_chunks USING hnsw (embedding vector_cosine_ops);
        """
    )
    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
            ON document_chunks USING gin (search_tsv);
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS claims (
            claim_id UUID PRIMARY KEY,
            arxiv_id VARCHAR(32) REFERENCES papers(arxiv_id) ON DELETE CASCADE,
            chunk_id UUID REFERENCES document_chunks(chunk_id),
            statement TEXT NOT NULL,
            claim_type VARCHAR(24) NOT NULL,
            conditions JSONB,
            embedding VECTOR(768)
        );
        """
    )

    op.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_claims_embedding_hnsw
            ON claims USING hnsw (embedding vector_cosine_ops);
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS entity_aliases (
            alias TEXT PRIMARY KEY,
            kind VARCHAR(16) NOT NULL,
            canonical_name TEXT NOT NULL,
            embedding VECTOR(768),
            resolved_by VARCHAR(16)
        );
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            job_id UUID PRIMARY KEY,
            arxiv_id VARCHAR(32),
            stage VARCHAR(24),
            status VARCHAR(16),
            error TEXT,
            updated_at TIMESTAMPTZ DEFAULT NOW()
        );
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS query_traces (
            trace_id UUID PRIMARY KEY,
            query TEXT,
            events JSONB,
            created_at TIMESTAMPTZ DEFAULT NOW()
        );
        """
    )


def downgrade() -> None:
    """Drop all ClaimGraph tables in reverse dependency order."""
    op.execute("DROP TABLE IF EXISTS query_traces;")
    op.execute("DROP TABLE IF EXISTS jobs;")
    op.execute("DROP TABLE IF EXISTS entity_aliases;")
    op.execute("DROP TABLE IF EXISTS claims;")
    op.execute("DROP TABLE IF EXISTS document_chunks;")
    op.execute("DROP TABLE IF EXISTS papers;")
