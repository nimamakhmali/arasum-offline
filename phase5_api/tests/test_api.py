from fastapi.testclient import TestClient

from arasum.api import create_app
from arasum.config import Settings
from arasum.summarizer import Summarizer
from helpers import BusyEngine, FakeEngine, make_text


def client(engine=None, **kw):
    s = Settings(**kw)
    return TestClient(create_app(Summarizer(s, engine=engine or FakeEngine()), preload=False))


def test_health_and_info():
    c = client()
    assert c.get("/health").json()["status"] == "ok"
    j = c.get("/v1/info").json()
    assert j["limits"]["min_words"] == 300 and j["limits"]["max_words"] == 3000
    assert j["limits"]["max_ratio"] == 0.3 and j["model_loaded"] is True


def test_docs_available():
    c = client()
    assert c.get("/docs").status_code == 200
    paths = c.get("/openapi.json").json()["paths"]
    assert "/v1/summarize" in paths and "/health" in paths


def test_summarize_ok():
    r = client().post("/v1/summarize", json={"text": make_text(600), "ratio": 0.2, "details": True})
    assert r.status_code == 200
    j = r.json()
    assert j["input_words"] == 600 and j["chunks"] == 7 and len(j["sections"]) == 7
    assert j["summary"] and "elapsed_seconds" in j


def test_sections_omitted_by_default():
    j = client().post("/v1/summarize", json={"text": make_text(600)}).json()
    assert "sections" not in j and j["requested_ratio"] == 0.2


def test_error_codes():
    c = client()
    cases = [
        ({"text": make_text(100)}, "TEXT_TOO_SHORT"),
        ({"text": make_text(3500)}, "TEXT_TOO_LONG"),
        ({"text": "   "}, "EMPTY_TEXT"),
        ({"text": " ".join(["hello"] * 400)}, "NOT_ARABIC"),
        ({"text": make_text(400), "ratio": 0.9}, "INVALID_RATIO"),
    ]
    for body, code in cases:
        r = c.post("/v1/summarize", json=body)
        assert r.status_code == 422, (body.get("ratio"), r.text)
        assert r.json()["error"]["code"] == code


def test_malformed_requests():
    c = client()
    r = c.post("/v1/summarize", content="not json", headers={"content-type": "application/json"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_REQUEST"
    r = c.post("/v1/summarize", json={"ratio": 0.2})
    assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_REQUEST"
    r = c.post("/v1/summarize", json={"text": make_text(400), "format": "xml"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_REQUEST"
    assert make_text(400)[:20] not in r.text


def test_api_key():
    c = client(api_key="secret")
    body = {"text": make_text(400)}
    assert c.get("/health").status_code == 200
    r = c.post("/v1/summarize", json=body)
    assert r.status_code == 401 and r.json()["error"]["code"] == "UNAUTHORIZED"
    assert c.post("/v1/summarize", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/v1/summarize", json=body, headers={"X-API-Key": "secret"}).status_code == 200


def test_busy_is_503_with_retry_after():
    r = client(BusyEngine()).post("/v1/summarize", json={"text": make_text(400)})
    assert r.status_code == 503 and r.json()["error"]["code"] == "SERVER_BUSY"
    assert r.headers["retry-after"] == "5"


def test_payload_too_large():
    c = client(max_body_bytes=1000)
    r = c.post("/v1/summarize", json={"text": make_text(400)})
    assert r.status_code == 413 and r.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
