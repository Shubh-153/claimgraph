# syntax=docker/dockerfile:1

FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY app ./app

RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.11-slim AS runtime

RUN groupadd --gid 10001 claimgraph \
    && useradd --uid 10001 --gid claimgraph --shell /bin/bash --create-home claimgraph

WORKDIR /app

COPY --from=builder /install /usr/local
COPY --chown=claimgraph:claimgraph app ./app
COPY --chown=claimgraph:claimgraph migrations ./migrations
COPY --chown=claimgraph:claimgraph alembic.ini ./alembic.ini

USER claimgraph

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
