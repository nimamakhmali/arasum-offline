"""Arabic text helpers: cleaning, counting, language check, sentence splitting."""
from __future__ import annotations

import math
import re

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_HSPACE = re.compile(r"[^\S\n]+")
_NL_SPACES = re.compile(r" ?\n ?")
_MANY_NL = re.compile(r"\n{2,}")
_WS = re.compile(r"\s+")
_SENT_SPLIT = re.compile(r"(?<=[.!?\u061f\u061b\u2026])\s+")
_DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_WORD = re.compile(r"\w+", re.UNICODE)


def clean_text(text):
    """Remove control/zero-width chars and normalise whitespace. Letters are NOT altered."""
    t = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    t = _CONTROL.sub("", t)
    t = _HSPACE.sub(" ", t)
    t = _NL_SPACES.sub("\n", t)
    t = _MANY_NL.sub("\n", t)
    return t.strip()


def collapse_ws(text):
    """Exactly the model-input cleaning used in the Phase 4 benchmark."""
    return _WS.sub(" ", (text or "").strip())


def count_words(text):
    return len((text or "").split())


def _is_arabic(ch):
    o = ord(ch)
    return (0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF
            or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF)


def arabic_fraction(text):
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _is_arabic(c)) / len(letters)


def split_sentences(text):
    out = []
    for line in (text or "").split("\n"):
        for part in _SENT_SPLIT.split(line):
            part = part.strip()
            if part:
                out.append(part)
    return out


def explode_long(sentence, max_words):
    """Split a very long unpunctuated sentence into near-equal word windows."""
    words = sentence.split()
    n = len(words)
    if n <= max_words:
        return [sentence]
    parts = math.ceil(n / max_words)
    size = math.ceil(n / parts)
    return [" ".join(words[i:i + size]) for i in range(0, n, size)]


def to_units(text, max_sentence_words):
    units = []
    for s in split_sentences(text):
        units.extend(explode_long(s, max_sentence_words))
    return units


def word_set(text):
    return set(_WORD.findall(_DIAC.sub("", text or "").lower()))


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
