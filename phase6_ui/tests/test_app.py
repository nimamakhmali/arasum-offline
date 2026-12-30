import json
from pathlib import Path

from fastapi.testclient import TestClient
from helpers import make_summarizer, make_text

import arasum_ui
from arasum import Settings
from arasum.text import clean_text, count_words
from arasum_ui.app import build_app


def test_routes_and_assets():
    app = build_app(summarizer=make_summarizer(), preload=False)
    with TestClient(app) as c:
        r = c.get("/")
        assert r.status_code == 200 and "text/html" in r.headers["content-type"]
        assert c.get("/health").json()["status"] == "ok"
        assert c.get("/docs").status_code == 200
        assert c.get("/ui-assets/style.css").status_code == 200
        assert c.get("/ui-assets/app.js").status_code == 200
        assert c.get("/ui-assets/fonts/NotoNaskhArabic-Regular.ttf").status_code == 200
        r = c.post("/v1/summarize", json={"text": make_text(40), "ratio": 0.2})
        assert r.status_code == 200 and r.json()["chunks"] >= 2


def test_api_only_mode_has_no_ui():
    app = build_app(summarizer=make_summarizer(), preload=False, ui=False)
    with TestClient(app) as c:
        assert c.get("/").status_code == 404
        assert c.get("/health").status_code == 200


def test_examples_file_is_valid():
    p = Path(arasum_ui.__file__).parent / "assets" / "examples.json"
    ex = json.loads(p.read_text(encoding="utf-8"))
    s = Settings()
    assert len(ex) >= 1
    for e in ex:
        n = count_words(clean_text(e["text"]))
        assert n == e["words"] and s.min_words <= n <= s.max_words
