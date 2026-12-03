"""Integration smoke tests for core FastAPI routers."""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import create_app


def test_query_sse_endpoint_streams_done_event() -> None:
    """POST /query should return an SSE stream ending with a done event."""
    mock_session = MagicMock()
    mock_ctx = MagicMock()
    mock_ctx.__aenter__ = MagicMock(return_value=mock_session)
    mock_ctx.__aexit__ = MagicMock(return_value=None)

    async def _async_ctx():
        return mock_session

    async def _fake_agent(*_args, **_kwargs):
        yield {"type": "intent", "intent": "compare", "entities": ["GPTQ", "AWQ"]}
        yield {"type": "done", "trace_id": "t-1", "telemetry": {"calls": 1}}

    session_ctx = MagicMock()
    session_ctx.__aenter__.side_effect = _async_ctx

    async def _aexit(*_args):
        return False

    session_ctx.__aexit__.side_effect = _aexit
    mock_factory = MagicMock(return_value=session_ctx)

    app = create_app()
    client = TestClient(app)
    with (
        patch("app.api.query.get_session_factory", return_value=mock_factory),
        patch("app.api.query.stream_graphrag_agent", side_effect=_fake_agent),
    ):
        resp = client.post("/query", json={"query": "Compare GPTQ and AWQ on WikiText2"})

    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert '"type": "done"' in resp.text
