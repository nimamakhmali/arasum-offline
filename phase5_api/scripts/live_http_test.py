"""Live HTTP test: starts a real server (python -m arasum serve) and talks to it over TCP.

  python scripts/live_http_test.py
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "phase4_optimization" / "data" / "test.jsonl"
RESULTS = []


def check(name, ok, info=""):
    RESULTS.append((name, bool(ok)))
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, info), flush=True)


def load_articles(n=12, seed=0):
    rows = []
    with open(DATA, encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            if len(t.split()) >= 300:
                rows.append(t)
    random.Random(seed).shuffle(rows)
    return rows[:n]


def start(port, log_path, env_extra=None, key=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    log = open(log_path, "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "arasum", "serve", "--host", "127.0.0.1", "--port", str(port)],
        stdout=log, stderr=subprocess.STDOUT, env=env)
    base = "http://127.0.0.1:%d" % port
    hdr = {"X-API-Key": key} if key else None
    t0 = time.time()
    while time.time() - t0 < 180:
        if proc.poll() is not None:
            log.flush()
            print(open(log_path, encoding="utf-8", errors="replace").read()[-2000:])
            raise SystemExit("server exited early, see %s" % log_path)
        try:
            httpx.get(base + "/health", headers=hdr, timeout=2)
            return proc, base, time.time() - t0
        except httpx.HTTPError:
            time.sleep(0.5)
    proc.terminate()
    raise SystemExit("server did not come up in 180 s")


def stop(proc):
    proc.terminate()
    try:
        proc.wait(15)
    except subprocess.TimeoutExpired:
        proc.kill()


def post(base, body, headers=None, timeout=300):
    return httpx.post(base + "/v1/summarize", json=body, headers=headers, timeout=timeout)


def err_code(r):
    try:
        return r.json()["error"]["code"]
    except Exception:  # noqa: BLE001
        return None


def expect_error(name, r, statuses, codes):
    code = err_code(r)
    check(name, r.status_code in statuses and code in codes, "status=%s code=%s" % (r.status_code, code))


def main_checks(base, arts, conc):
    r = httpx.get(base + "/health", timeout=10)
    check("GET /health", r.status_code == 200, r.text[:120])
    r = httpx.get(base + "/v1/info", timeout=10)
    check("GET /v1/info", r.status_code == 200, r.text[:300])
    r = httpx.get(base + "/docs", timeout=10)
    check("GET /docs (Swagger UI)", r.status_code == 200 and "swagger" in r.text.lower(), "status=%s" % r.status_code)
    r = httpx.get(base + "/openapi.json", timeout=10)
    ok = r.status_code == 200 and "/v1/summarize" in r.json().get("paths", {})
    check("GET /openapi.json has /v1/summarize", ok)

    art = arts[0]
    t0 = time.perf_counter()
    r = post(base, {"text": art, "ratio": 0.2, "details": True})
    wall = time.perf_counter() - t0
    j = r.json() if r.status_code == 200 else {}
    check("POST summarize ok", r.status_code == 200 and "summary" in j and "achieved_ratio" in j,
          "status=%s keys=%s" % (r.status_code, sorted(j)[:14]))
    if j:
        print("     input_words=%s summary_words=%s achieved=%s chunks=%s elapsed=%s wall=%.2fs" % (
            j.get("input_words"), j.get("summary_words"), j.get("achieved_ratio"),
            j.get("chunks"), j.get("elapsed_seconds"), wall))
        check("details=true returns sections", bool(j.get("sections")))
    r2 = post(base, {"text": art, "ratio": 0.2, "details": True})
    check("deterministic (same request -> same summary)", r2.status_code == 200 and r2.json().get("summary") == j.get("summary"))
    r = post(base, {"text": art, "ratio": 0.3, "format": "bullets"})
    check("format=bullets", r.status_code == 200 and "\u2022" in r.json().get("summary", ""), "status=%s" % r.status_code)
    t0 = time.perf_counter()
    r = post(base, {"text": art, "ratio": 0.2, "mbr": True})
    check("mbr=true", r.status_code == 200, "status=%s wall=%.2fs" % (r.status_code, time.perf_counter() - t0))

    words = []
    for a in arts:
        words.extend(a.split())
    while len(words) < 3100:
        words.extend(words)
    long_text = " ".join(words[:3100])
    short_text = " ".join(art.split()[:100])
    english = "hello world this is some english text " * 60

    expect_error("empty text", post(base, {"text": ""}), (422,), ("EMPTY_TEXT", "INVALID_REQUEST"))
    expect_error("whitespace text", post(base, {"text": "   \n  "}), (422,), ("EMPTY_TEXT", "INVALID_REQUEST"))
    expect_error("too short (100 words)", post(base, {"text": short_text}), (422,), ("TEXT_TOO_SHORT",))
    expect_error("too long (3100 words)", post(base, {"text": long_text}), (422,), ("TEXT_TOO_LONG",))
    expect_error("ratio 0.5", post(base, {"text": art, "ratio": 0.5}), (422,), ("INVALID_RATIO", "INVALID_REQUEST"))
    expect_error("ratio 0.05", post(base, {"text": art, "ratio": 0.05}), (422,), ("INVALID_RATIO", "INVALID_REQUEST"))
    expect_error("format xml", post(base, {"text": art, "format": "xml"}), (422,), ("INVALID_FORMAT", "INVALID_REQUEST"))
    expect_error("missing text field", post(base, {}), (422,), ("INVALID_REQUEST",))
    expect_error("english text", post(base, {"text": english}), (422,), ("NOT_ARABIC",))
    r = httpx.post(base + "/v1/summarize", content="not json", headers={"Content-Type": "application/json"}, timeout=30)
    expect_error("malformed JSON", r, (400, 422), ("INVALID_REQUEST",))
    try:
        r = httpx.post(base + "/v1/summarize", json={"text": "a" * 5_200_000}, timeout=60)
        expect_error("payload > 5 MB", r, (413,), ("PAYLOAD_TOO_LARGE",))
    except httpx.HTTPError as e:
        check("payload > 5 MB", False, "client exception %s" % type(e).__name__)
    r = httpx.get(base + "/v1/summarize", timeout=10)
    check("GET on POST-only route -> 405", r.status_code == 405, "status=%s" % r.status_code)
    r = httpx.get(base + "/nope", timeout=10)
    check("unknown path -> 404", r.status_code == 404, "status=%s" % r.status_code)

    serial = []
    for i in range(3):
        t0 = time.perf_counter()
        rr = post(base, {"text": arts[i], "ratio": 0.2})
        serial.append((rr.status_code, time.perf_counter() - t0))
    print("     serial latencies: %s" % ["%.2f" % x[1] for x in serial])

    def one(i):
        t0 = time.perf_counter()
        rr = post(base, {"text": arts[i % len(arts)], "ratio": 0.2})
        return rr.status_code, time.perf_counter() - t0

    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(conc) as ex:
        res = list(ex.map(one, range(conc)))
    wall = time.perf_counter() - t0
    lat = sorted(x[1] for x in res)
    check("%d concurrent requests all 200" % conc, all(s == 200 for s, _ in res),
          "statuses=%s wall=%.2fs latencies min/median/max=%.2f/%.2f/%.2f" % (
              sorted(set(s for s, _ in res)), wall, lat[0], statistics.median(lat), lat[-1]))
    r = httpx.get(base + "/health", timeout=10)
    check("health after load", r.status_code == 200)


def auth_checks(base, art, key):
    body = {"text": art, "ratio": 0.2}
    r = post(base, body)
    expect_error("auth: no key", r, (401,), ("UNAUTHORIZED",))
    r = post(base, body, headers={"X-API-Key": "wrong"})
    expect_error("auth: wrong key", r, (401,), ("UNAUTHORIZED",))
    r = post(base, body, headers={"X-API-Key": key})
    check("auth: correct key", r.status_code == 200, "status=%s" % r.status_code)
    print("     (info) without key: /health=%s /docs=%s /v1/info=%s" % (
        httpx.get(base + "/health", timeout=10).status_code,
        httpx.get(base + "/docs", timeout=10).status_code,
        httpx.get(base + "/v1/info", timeout=10).status_code))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--concurrency", type=int, default=6)
    a = ap.parse_args()
    arts = load_articles()
    logs = ROOT / "reports"
    logs.mkdir(exist_ok=True)

    proc, base, load_s = start(a.port, logs / "live_server_main.log")
    print("server up in %.1fs at %s" % (load_s, base))
    try:
        main_checks(base, arts, a.concurrency)
    finally:
        stop(proc)
    tb = open(logs / "live_server_main.log", encoding="utf-8", errors="replace").read().count("Traceback")
    check("no Traceback in server log", tb == 0, "count=%d (log: reports/live_server_main.log)" % tb)

    key = "test-key-123"
    proc, base, _ = start(a.port + 1, logs / "live_server_auth.log", {"ARASUM_API_KEY": key}, key=key)
    try:
        auth_checks(base, arts[0], key)
    finally:
        stop(proc)

    bad = [n for n, ok in RESULTS if not ok]
    print("\n%d checks, %d passed, %d failed" % (len(RESULTS), len(RESULTS) - len(bad), len(bad)))
    for n in bad:
        print("  FAILED:", n)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
