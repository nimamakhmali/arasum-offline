import math

import pytest

from arasum.config import Settings
from arasum.errors import (EmptyText, InvalidFormat, InvalidRatio, NotArabic, TextTooLong,
                           TextTooShort)
from arasum.summarizer import Summarizer
from helpers import ConstEngine, FakeEngine, make_text


def mk(engine=None):
    return Summarizer(Settings(), engine=engine or FakeEngine())


def test_basic_result():
    eng = FakeEngine()
    r = mk(eng).summarize(make_text(600), ratio=0.2)
    assert len(eng.calls) == 1 and len(eng.calls[0][0]) == 7
    assert r.chunks == 7 and r.input_words == 600 and r.mbr is False
    assert r.summary_words == 70 and r.achieved_ratio == round(70 / 600, 4)
    assert r.requested_ratio == 0.2 and r.model == "fake"
    assert r.sections is None


def test_default_ratio_and_mbr_flag():
    eng = FakeEngine()
    r = mk(eng).summarize(make_text(600), mbr=True)
    assert r.requested_ratio == 0.2 and eng.calls[0][1] is True and r.mbr is True


def test_order_preserved_and_details():
    r = mk().summarize(make_text(600), ratio=0.2, details=True)
    assert len(r.sections) == r.chunks
    nums = [int(s.summary.split()[0].replace("\u0643\u0644\u0645\u0629", "")) for s in r.sections]
    assert nums == sorted(nums)
    assert r.to_dict()["sections"][0]["index"] == 0


def test_bullets():
    r = mk().summarize(make_text(600), ratio=0.2, fmt="bullets")
    lines = r.summary.split("\n")
    assert len(lines) == r.chunks and all(x.startswith("\u2022 ") for x in lines)


def test_dedupe_identical_summaries():
    r = mk(ConstEngine()).summarize(make_text(600), ratio=0.2, details=True)
    assert len(r.sections) == 1


def test_word_limits_boundaries():
    s = mk()
    s.summarize(make_text(300), ratio=0.1)
    s.summarize(make_text(3000), ratio=0.3)
    with pytest.raises(TextTooShort) as e:
        s.summarize(make_text(299))
    assert e.value.details["words"] == 299
    with pytest.raises(TextTooLong):
        s.summarize(make_text(3001))


def test_other_validation():
    s = mk()
    for bad in ("", "   \n ", None, 5):
        with pytest.raises(EmptyText):
            s.summarize(bad)
    with pytest.raises(NotArabic):
        s.summarize(" ".join(["hello"] * 400))
    for bad in (0.05, 0.31, 0, 1, -0.2, float("nan"), float("inf"), True, "0.2"):
        with pytest.raises(InvalidRatio):
            s.summarize(make_text(400), ratio=bad)
    with pytest.raises(InvalidFormat):
        s.summarize(make_text(400), fmt="xml")
    s.summarize(make_text(400), ratio=0.1)
    s.summarize(make_text(400), ratio=0.3)


def test_deterministic_and_engine_not_called_on_error():
    eng = FakeEngine()
    s = mk(eng)
    assert s.summarize(make_text(500)).summary == s.summarize(make_text(500)).summary
    n = len(eng.calls)
    with pytest.raises(TextTooShort):
        s.summarize(make_text(10))
    assert len(eng.calls) == n


def test_settings_validation():
    with pytest.raises(ValueError):
        Settings(min_words=500, max_words=100)
    with pytest.raises(ValueError):
        Settings(threads=0)
    assert math.isclose(Settings().default_ratio, 0.2)
