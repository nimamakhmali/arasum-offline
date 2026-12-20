"""Core library API: validate -> chunk by ratio -> generate -> assemble."""
from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import asdict, dataclass
from typing import List, Optional

from .chunking import plan_chunks, DEFAULT_CURVE
from .config import Settings
from .errors import (EmptyText, GenerationFailed, InvalidFormat, InvalidRatio, NotArabic,
                     TextTooLong, TextTooShort)
from .text import arabic_fraction, clean_text, count_words, jaccard, to_units, word_set

log = logging.getLogger("arasum")
FORMATS = ("paragraph", "bullets")


@dataclass
class Section:
    index: int
    source_words: int
    summary: str


@dataclass
class SummaryResult:
    summary: str
    input_words: int
    summary_words: int
    requested_ratio: float
    achieved_ratio: float
    chunks: int
    mbr: bool
    elapsed_seconds: float
    model: str
    sections: Optional[List[Section]] = None

    def to_dict(self):
        d = asdict(self)
        if self.sections is None:
            d.pop("sections")
        return d


def _dedupe(sections, threshold=0.8):
    kept, sets = [], []
    for s in sections:
        ws = word_set(s.summary)
        if any(jaccard(ws, o) >= threshold for o in sets):
            continue
        kept.append(s)
        sets.append(ws)
    return kept


class Summarizer:
    def __init__(self, settings=None, engine=None):
        self.settings = settings or Settings.from_env()
        self._engine = engine
        self._lock = threading.Lock()

    @property
    def engine(self):
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    from .engine import CT2Engine
                    self._engine = CT2Engine(self.settings)
        return self._engine

    @property
    def loaded(self):
        return self._engine is not None

    def load(self):
        return self.engine

    def validate(self, text, ratio):
        s = self.settings
        if not isinstance(text, str) or not text.strip():
            raise EmptyText("Input text is empty.")
        if (isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio)
                or ratio < s.min_ratio - 1e-9 or ratio > s.max_ratio + 1e-9):
            raise InvalidRatio("ratio must be a number between %.2f and %.2f." % (s.min_ratio, s.max_ratio),
                               min_ratio=s.min_ratio, max_ratio=s.max_ratio, got=repr(ratio))
        cleaned = clean_text(text)
        frac = arabic_fraction(cleaned)
        if frac < s.min_arabic_fraction:
            raise NotArabic("Input does not look like Arabic text.",
                            arabic_letter_fraction=round(frac, 3), required=s.min_arabic_fraction)
        n = count_words(cleaned)
        if n < s.min_words:
            raise TextTooShort("Text has %d words; minimum is %d." % (n, s.min_words),
                               words=n, min_words=s.min_words)
        if n > s.max_words:
            raise TextTooLong("Text has %d words; maximum is %d." % (n, s.max_words),
                              words=n, max_words=s.max_words)
        return cleaned, n

    def summarize(self, text, ratio=None, mbr=False, fmt="paragraph", details=False):
        t0 = time.perf_counter()
        s = self.settings
        ratio = s.default_ratio if ratio is None else ratio
        if fmt not in FORMATS:
            raise InvalidFormat("format must be one of %s." % (list(FORMATS),), got=repr(fmt))
        cleaned, n_words = self.validate(text, ratio)
        units = to_units(cleaned, s.max_sentence_words)
        chunks = plan_chunks(units, float(ratio), s.words_per_summary, s.max_chunk_words, curve=DEFAULT_CURVE)
        outs = self.engine.generate([c.text for c in chunks], mbr=bool(mbr))
        sections = [Section(c.index, c.words, o.strip()) for c, o in zip(chunks, outs) if o and o.strip()]
        sections = _dedupe(sections)
        if not sections:
            raise GenerationFailed("The model produced an empty summary.")
        if fmt == "bullets":
            summary = "\n".join("\u2022 " + x.summary for x in sections)
        else:
            summary = " ".join(x.summary for x in sections)
        sw = sum(len(x.summary.split()) for x in sections)
        elapsed = time.perf_counter() - t0
        log.info("summarize words=%d ratio=%.2f chunks=%d mbr=%s out_words=%d elapsed=%.2fs",
                 n_words, ratio, len(chunks), bool(mbr), sw, elapsed)
        return SummaryResult(
            summary=summary, input_words=n_words, summary_words=sw,
            requested_ratio=round(float(ratio), 4), achieved_ratio=round(sw / n_words, 4),
            chunks=len(chunks), mbr=bool(mbr), elapsed_seconds=round(elapsed, 3),
            model=getattr(self.engine, "name", "unknown"),
            sections=sections if details else None)
