"""Unit tests for local S3 fallback, AWS S3 mode, and DB health checks."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import Settings
from app.db.neo4j import check_neo4j_health
from app.db.postgres import check_postgres_health
from app.db.s3 import (
    create_presigned_url,
    download_bytes,
    is_local_s3,
    upload_bytes,
)


def test_is_local_s3_conditions() -> None:
    """Local fallback triggers when ENVIRONMENT=local or AWS_S3_BUCKET is empty."""
    assert is_local_s3(Settings(environment="local", aws_s3_bucket="my-bucket")) is True
    assert is_local_s3(Settings(environment="production", aws_s3_bucket="")) is True
    assert is_local_s3(Settings(environment="production", aws_s3_bucket="my-bucket")) is False


def test_local_s3_upload_download_and_url(tmp_path: Path) -> None:
    """Local fallback should write, read, and return a file URI under local_s3_dir."""
    cfg = Settings(environment="local", aws_s3_bucket="", local_s3_dir=str(tmp_path))
    with patch("app.db.s3.get_settings", return_value=cfg):
        key = upload_bytes("papers/2306.00978.pdf", b"%PDF-1.4 sample")
        assert key == "papers/2306.00978.pdf"
        assert download_bytes(key) == b"%PDF-1.4 sample"
        url = create_presigned_url(key)
        assert url.startswith("file://")
        assert url.endswith("papers/2306.00978.pdf")


def test_local_s3_blocks_path_traversal(tmp_path: Path) -> None:
    """Local fallback must reject keys escaping local_s3_dir."""
    cfg = Settings(environment="local", aws_s3_bucket="", local_s3_dir=str(tmp_path))
    with patch("app.db.s3.get_settings", return_value=cfg):
        with pytest.raises(ValueError):
            upload_bytes("../../etc/passwd", b"nope")


def test_aws_s3_production_calls_boto3() -> None:
    """Production mode with a bucket configured should delegate to boto3 S3 client."""
    cfg = Settings(environment="production", aws_s3_bucket="prod-bucket", aws_region="us-east-1")
    mock_client = MagicMock()
    mock_client.generate_presigned_url.return_value = "https://s3.amazonaws.com/signed"
    mock_client.get_object.return_value = {"Body": MagicMock(read=lambda: b"pdf-bytes")}

    with (
        patch("app.db.s3.get_settings", return_value=cfg),
        patch("app.db.s3._get_s3_client", return_value=mock_client),
    ):
        upload_bytes("papers/test.pdf", b"pdf-bytes")
        mock_client.put_object.assert_called_once_with(
            Bucket="prod-bucket",
            Key="papers/test.pdf",
            Body=b"pdf-bytes",
            ContentType="application/pdf",
            ServerSideEncryption="AES256",
        )
        assert download_bytes("papers/test.pdf") == b"pdf-bytes"
        assert create_presigned_url("papers/test.pdf", expires_in=300) == (
            "https://s3.amazonaws.com/signed"
        )


async def test_check_postgres_health_requires_vector_extension() -> None:
    """Postgres health check passes only when SELECT 1 and vector extension check succeed."""
    mock_conn = AsyncMock()
    vector_result = MagicMock()
    vector_result.scalar.return_value = 1
    mock_conn.execute.side_effect = [MagicMock(), vector_result]

    mock_ctx = AsyncMock()
    mock_ctx.__aenter__.return_value = mock_conn
    mock_engine = MagicMock()
    mock_engine.connect.return_value = mock_ctx

    with patch("app.db.postgres.get_engine", return_value=mock_engine):
        assert await check_postgres_health() is True

    vector_result.scalar.return_value = None
    mock_conn.execute.side_effect = [MagicMock(), vector_result]
    with patch("app.db.postgres.get_engine", return_value=mock_engine):
        assert await check_postgres_health() is False


async def test_check_neo4j_health_runs_return_1() -> None:
    """Neo4j health check should run RETURN 1 over Bolt."""
    mock_result = AsyncMock()
    mock_result.single.return_value = {"ok": 1}
    mock_session = AsyncMock()
    mock_session.run.return_value = mock_result
    mock_ctx = AsyncMock()
    mock_ctx.__aenter__.return_value = mock_session
    mock_driver = MagicMock()
    mock_driver.session.return_value = mock_ctx

    with patch("app.db.neo4j.get_neo4j_driver", return_value=mock_driver):
        assert await check_neo4j_health() is True
        mock_session.run.assert_awaited_once_with("RETURN 1 AS ok")
