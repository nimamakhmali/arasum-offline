import pytest
from helpers import make_text

from arasum.chunking import DEFAULT_CURVE, expected_words, plan_chunks, target_chunks
from arasum.text import to_units


def test_expected_words_interpolation_and_flat_ends():
    assert expected_words(10, DEFAULT_CURVE) == DEFAULT_CURVE[0][1]
    assert expected_words(10000, DEFAULT_CURVE) == DEFAULT_CURVE[-1][1]
    (x0, y0), (x1, y1) = DEFAULT_CURVE[0], DEFAULT_CURVE[1]
    assert expected_words((x0 + x1) / 2, DEFAULT_CURVE) == pytest.approx((y0 + y1) / 2)


def test_chunks_increase_with_ratio():
    for n in (300, 1000, 3000):
        ks = [target_chunks(n, r, 18, 450, curve=DEFAULT_CURVE) for r in (0.1, 0.2, 0.3)]
        assert ks == sorted(ks) and ks[0] < ks[-1]


def test_predicted_ratio_close_for_long_texts():
    for n in (1000, 3000):
        for r in (0.1, 0.2, 0.3):
            k = target_chunks(n, r, 18, 450, curve=DEFAULT_CURVE)
            pred = k * expected_words(n / k, DEFAULT_CURVE) / n
            assert abs(pred - r) / r <= 0.10


def test_plan_chunks_with_curve_keeps_all_words():
    units = to_units(make_text(1000), 80)
    chunks = plan_chunks(units, 0.3, 18, 450, curve=DEFAULT_CURVE)
    assert len(chunks) == target_chunks(1000, 0.3, 18, 450, curve=DEFAULT_CURVE)
    assert sum(c.words for c in chunks) == 1000
