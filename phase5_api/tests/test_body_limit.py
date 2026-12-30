import asyncio
import json

from arasum.api import BodyLimitMiddleware


class Inner:
    def __init__(self, respond=True):
        self.calls = 0
        self.respond = respond

    async def __call__(self, scope, receive, send):
        self.calls += 1
        if self.respond and scope["type"] == "http":
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})


def run(inner, headers, scope_type="http", limit=1000):
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": scope_type, "method": "POST", "path": "/v1/summarize", "headers": headers}
    asyncio.run(BodyLimitMiddleware(inner, max_bytes=limit)(scope, receive, send))
    return sent


def test_oversize_returns_413_and_skips_app():
    inner = Inner()
    sent = run(inner, [(b"content-length", b"1001")])
    assert sent[0]["status"] == 413
    body = json.loads(sent[1]["body"])
    assert body["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert body["error"]["details"] == {"max_bytes": 1000}
    assert inner.calls == 0


def test_exact_limit_passes():
    inner = Inner()
    sent = run(inner, [(b"content-length", b"1000")])
    assert sent[0]["status"] == 200 and inner.calls == 1


def test_missing_or_non_numeric_header_passes():
    for headers in ([], [(b"content-length", b"abc")]):
        inner = Inner()
        sent = run(inner, headers)
        assert sent[0]["status"] == 200 and inner.calls == 1


def test_non_http_scope_passes_through():
    inner = Inner()
    assert run(inner, [], scope_type="lifespan") == []
    assert inner.calls == 1


def test_app_returning_without_response_raises_nothing():
    inner = Inner(respond=False)
    assert run(inner, [(b"content-length", b"10")]) == []
    assert inner.calls == 1
