"""Object storage helpers with AWS S3 support and local disk fallback."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

from app.config import Settings, get_settings


def is_local_s3(settings: Settings | None = None) -> bool:
    """Return True when local disk storage should be used instead of AWS S3."""
    cfg = settings or get_settings()
    return cfg.environment.strip().lower() == "local" or not cfg.aws_s3_bucket.strip()


def get_local_s3_root(settings: Settings | None = None) -> Path:
    """Resolve the root directory for local S3 fallback storage."""
    cfg = settings or get_settings()
    configured = Path(cfg.local_s3_dir)
    if configured.is_absolute():
        return configured

    module_path = Path(__file__).resolve()
    for ancestor_idx in (2, 3):
        if ancestor_idx < len(module_path.parents):
            candidate_base = module_path.parents[ancestor_idx]
            if (candidate_base / "data").exists():
                return candidate_base / configured

    return Path.cwd() / configured


def _safe_local_path(root: Path, key: str) -> Path:
    """Resolve a storage key inside the local S3 root without path traversal."""
    normalized_key = key.lstrip("/")
    if not normalized_key:
        raise ValueError("Storage key must not be empty.")
    root_resolved = root.resolve()
    target = (root_resolved / normalized_key).resolve()
    target.relative_to(root_resolved)
    return target


@lru_cache
def _get_s3_client(region_name: str) -> Any:
    return boto3.client("s3", region_name=region_name)


def object_exists(key: str) -> bool:
    """Return True if an object already exists in local fallback or AWS S3."""
    settings = get_settings()
    if is_local_s3(settings):
        target = _safe_local_path(get_local_s3_root(settings), key)
        return target.is_file()

    try:
        _get_s3_client(settings.aws_region).head_object(
            Bucket=settings.aws_s3_bucket,
            Key=key,
        )
        return True
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return False
        raise


def upload_bytes(key: str, data: bytes, content_type: str = "application/pdf") -> str:
    """Upload raw bytes to AWS S3 or local disk fallback and return the key."""
    settings = get_settings()
    if is_local_s3(settings):
        target = _safe_local_path(get_local_s3_root(settings), key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return key

    _get_s3_client(settings.aws_region).put_object(
        Bucket=settings.aws_s3_bucket,
        Key=key,
        Body=data,
        ContentType=content_type,
        ServerSideEncryption="AES256",
    )
    return key


def download_bytes(key: str) -> bytes:
    """Read raw bytes for a key from local disk fallback or AWS S3."""
    settings = get_settings()
    if is_local_s3(settings):
        target = _safe_local_path(get_local_s3_root(settings), key)
        return target.read_bytes()

    response = _get_s3_client(settings.aws_region).get_object(
        Bucket=settings.aws_s3_bucket,
        Key=key,
    )
    return bytes(response["Body"].read())


def create_presigned_url(key: str, expires_in: int | None = None) -> str:
    """Return a file URI for local disk fallback or a presigned S3 GET URL."""
    settings = get_settings()
    if is_local_s3(settings):
        target = _safe_local_path(get_local_s3_root(settings), key)
        return target.as_uri()

    ttl = expires_in if expires_in is not None else settings.s3_presign_ttl_seconds
    return str(
        _get_s3_client(settings.aws_region).generate_presigned_url(
            "get_object",
            Params={"Bucket": settings.aws_s3_bucket, "Key": key},
            ExpiresIn=ttl,
        )
    )
