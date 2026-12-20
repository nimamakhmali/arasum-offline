"""Ratio-driven chunking. The model was trained on short (1-2 sentence) summaries,
so a 10-30% summary of a long text is built by summarising several contiguous
chunks and concatenating the results in the original order. The number of chunks
is the length control.

DEFAULT_CURVE maps mean chunk size (words) -> mean model output (words). It was
measured by scripts/calibrate.py (30 XL-Sum test articles >= 300 words, seed 0,
beam 8, see reports/calibration_default.txt). Output length saturates at
~18-19 words for chunks >= 90 words and shrinks for smaller chunks.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

DEFAULT_CURVE = (
    (30.1, 14.0),
    (44.8, 15.4),
    (60.2, 16.7),
    (90.2, 18.5),
    (151.8, 18.7),
    (254.5, 19.0),
    (450.9, 17.9),
)


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    words: int


def expected_words(chunk_words, curve):
    """Expected model output length (words) for a chunk of the given size."""
    if chunk_words <= curve[0][0]:
        return curve[0][1]
    if chunk_words >= curve[-1][0]:
        return curve[-1][1]
    for (xa, ya), (xb, yb) in zip(curve, curve[1:]):
        if xa <= chunk_words <= xb:
            return ya + (yb - ya) * (chunk_words - xa) / (xb - xa)
    return curve[-1][1]


def target_chunks(n_words, ratio, words_per_summary, max_chunk_words, curve=None):
    k_cap = max(1, math.ceil(n_words / max_chunk_words))
    if curve is None:
        k_len = max(1, round(n_words * ratio / words_per_summary))
        return max(k_len, k_cap)
    goal = n_words * ratio
    k_max = max(k_cap, n_words // 20)
    return min(range(k_cap, k_max + 1),
               key=lambda k: abs(k * expected_words(n_words / k, curve) - goal))


def partition(counts, k):
    """Split a list of unit word-counts into k contiguous groups with near-equal word totals."""
    n = len(counts)
    k = max(1, min(k, n))
    total = sum(counts)
    cum = list(itertools.accumulate(counts))
    bounds = [0]
    prev = 0
    for g in range(1, k):
        goal = total * g / k
        lo, hi = prev + 1, n - (k - g)
        best = min(range(lo, hi + 1), key=lambda e: abs(cum[e - 1] - goal))
        bounds.append(best)
        prev = best
    bounds.append(n)
    return [(bounds[i], bounds[i + 1]) for i in range(k)]


def plan_chunks(units, ratio, words_per_summary, max_chunk_words, curve=None):
    counts = [len(u.split()) for u in units]
    n_words = sum(counts)
    k = target_chunks(n_words, ratio, words_per_summary, max_chunk_words, curve=curve)
    chunks = []
    for i, (a, b) in enumerate(partition(counts, k)):
        chunks.append(Chunk(index=i, text=" ".join(units[a:b]), words=sum(counts[a:b])))
    return chunks
