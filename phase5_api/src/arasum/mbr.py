"""Minimum-Bayes-Risk selection (same logic as the Phase 4 package, pure python, no torch)."""
from __future__ import annotations

import re
from collections import Counter

_DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_WORD = re.compile(r"\w+", re.UNICODE)


def tok_words(s):
    return _WORD.findall(_DIAC.sub("", s or "").lower())


def _ngrams(t, n):
    return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


def _prf(ov, pn, rn):
    if ov <= 0 or pn <= 0 or rn <= 0:
        return 0.0, 0.0, 0.0
    p, r = ov / pn, ov / rn
    return p, r, 2 * p * r / (p + r)


def _lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else (prev[j] if prev[j] > cur[j - 1] else cur[j - 1]))
        prev = cur
    return prev[-1]


def _util(a, b):
    f = []
    for n in (1, 2):
        pc, rc = _ngrams(a, n), _ngrams(b, n)
        f.append(_prf(sum((pc & rc).values()), sum(pc.values()), sum(rc.values()))[2])
    f.append(_prf(_lcs(a, b), len(a), len(b))[2])
    return sum(f) / 3.0


def mbr_select(cands):
    if len(cands) == 1:
        return 0
    uniq = {}
    for i, c in enumerate(cands):
        uniq.setdefault(tuple(tok_words(c)), []).append(i)
    keys = list(uniq.keys())
    w = [len(uniq[k]) for k in keys]
    m = len(keys)
    if m == 1:
        return 0
    u = [[0.0] * m for _ in range(m)]
    for a in range(m):
        for b in range(a + 1, m):
            u[a][b] = u[b][a] = _util(list(keys[a]), list(keys[b]))
    best, best_s = 0, -1.0
    for a in range(m):
        s = (w[a] - 1) * 1.0 + sum(w[b] * u[a][b] for b in range(m) if b != a)
        if len(keys[a]) == 0:
            s = -1.0
        if s > best_s:
            best, best_s = a, s
    return uniq[keys[best]][0]
