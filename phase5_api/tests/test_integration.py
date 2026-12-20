"""Real-model tests. Run with: pytest -m integration -s"""
import json
from pathlib import Path

import pytest

from arasum.config import Settings, default_model_dir
from arasum.summarizer import Summarizer
from arasum.text import arabic_fraction

ROOT = Path(__file__).resolve().parents[2]
TEST = ROOT / "phase4_optimization" / "data" / "test.jsonl"
REF = ROOT / "phase4_optimization" / "results" / "result_ct2_int8.json"
MODEL = default_model_dir()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not (MODEL / "ct2_model" / "model.bin").exists() or not TEST.exists(),
                       reason="model or Phase 4 data not found"),
]


@pytest.fixture(scope="module")
def rows():
    return [json.loads(l) for l in open(TEST, encoding="utf-8") if l.strip()]


@pytest.fixture(scope="module")
def engine():
    from arasum.engine import CT2Engine
    return CT2Engine(Settings(threads=2))


def test_parity_with_phase4_beam_outputs(engine, rows):
    ref = json.load(open(REF, encoding="utf-8"))["modes"]["beam"][:10]
    same = sum(engine.generate([rows[int(r["id"])]["text"]], mbr=False)[0] == r["pred"] for r in ref)
    print("\nPARITY with Phase 4 CT2 beam outputs: %d/%d identical" % (same, len(ref)))
    assert same >= 8


def test_end_to_end(engine, rows):
    text = next(r["text"] for r in rows if 400 <= len(r["text"].split()) <= 800)
    s = Summarizer(Settings(threads=2), engine=engine)
    a = s.summarize(text, ratio=0.2, details=True)
    b = s.summarize(text, ratio=0.2)
    lo = s.summarize(text, ratio=0.1)
    hi = s.summarize(text, ratio=0.3)
    print("\nwords=%d  achieved: r0.1=%.3f r0.2=%.3f r0.3=%.3f  chunks=%d/%d/%d  time(0.2)=%.2fs" % (
        a.input_words, lo.achieved_ratio, a.achieved_ratio, hi.achieved_ratio,
        lo.chunks, a.chunks, hi.chunks, a.elapsed_seconds))
    print(a.summary)
    assert a.summary == b.summary
    assert arabic_fraction(a.summary) > 0.8
    assert lo.achieved_ratio < hi.achieved_ratio
    assert 0.05 <= a.achieved_ratio <= 0.40
