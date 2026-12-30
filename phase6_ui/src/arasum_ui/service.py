"""UI orchestration without Gradio: input state, summarisation, source<->summary links."""
from __future__ import annotations

import logging
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from arasum import SummarizerError
from arasum import __version__ as ARASUM_VERSION
from arasum.chunking import DEFAULT_CURVE, plan_chunks
from arasum.text import arabic_fraction, clean_text, count_words, to_units

from . import render
from .messages import friendly_error

log = logging.getLogger("arasum_ui")


@dataclass
class InputState:
    words: int
    state: str  # empty | not_arabic | short | ok | long
    min_words: int
    max_words: int


@dataclass
class LinkedSection:
    index: int
    display_no: int
    summary: str
    source: Optional[str]


@dataclass
class ChunkView:
    index: int
    text: str
    words: int
    display_no: Optional[int]


@dataclass
class View:
    result: object
    sections: List[LinkedSection]
    chunks: List[ChunkView]
    source_text: str
    link_ok: bool


@dataclass
class UiResult:
    html: str
    plain: str
    file: Optional[str]
    ok: bool


class UiService:
    def __init__(self, summarizer, export_dir=None, keep_files=20):
        self.summ = summarizer
        self._dir = Path(export_dir) if export_dir else Path(tempfile.mkdtemp(prefix="arasum_ui_"))
        self._dir.mkdir(parents=True, exist_ok=True)
        self._keep = keep_files

    @property
    def settings(self):
        return self.summ.settings

    def analyze(self, text):
        s = self.settings
        cleaned = clean_text(text or "")
        if not cleaned.strip():
            return InputState(0, "empty", s.min_words, s.max_words)
        n = count_words(cleaned)
        if arabic_fraction(cleaned) < s.min_arabic_fraction:
            state = "not_arabic"
        elif n < s.min_words:
            state = "short"
        elif n > s.max_words:
            state = "long"
        else:
            state = "ok"
        return InputState(n, state, s.min_words, s.max_words)

    def model_info(self):
        if not self.summ.loaded:
            return None
        fn = getattr(self.summ.engine, "info", None)
        try:
            return fn() if fn else None
        except Exception:
            return None

    def header_html(self):
        return render.header_html(self.summ.loaded, self.model_info())

    def footer_html(self):
        return render.footer_html(ARASUM_VERSION, self.model_info())

    def build_view(self, text, ratio, res):
        s = self.settings
        cleaned = clean_text(text)
        chunks = []
        try:
            units = to_units(cleaned, s.max_sentence_words)
            chunks = plan_chunks(units, float(ratio), s.words_per_summary, s.max_chunk_words, curve=DEFAULT_CURVE)
        except Exception:
            log.exception("could not rebuild chunks for the comparison view")
        by_idx = {c.index: c for c in chunks}
        link_ok = bool(res.sections) and bool(chunks)
        secs = []
        for no, sec in enumerate(res.sections or [], start=1):
            c = by_idx.get(sec.index)
            src = c.text if (c is not None and c.words == sec.source_words) else None
            if src is None:
                link_ok = False
            secs.append(LinkedSection(sec.index, no, sec.summary, src))
        numbers = {x.index: x.display_no for x in secs} if link_ok else {}
        cviews = [ChunkView(c.index, c.text, c.words, numbers.get(c.index)) for c in chunks]
        return View(res, secs, cviews, cleaned, link_ok)

    def run(self, text, pct, fmt="paragraph", mbr=False):
        ratio = float(pct) / 100.0
        res = self.summ.summarize(text, ratio=ratio, mbr=bool(mbr), fmt=fmt, details=True)
        return self.build_view(text, ratio, res)

    def export(self, res):
        path = self._dir / ("summary_%d.txt" % int(time.time() * 1000))
        path.write_text(res.summary + "\n", encoding="utf-8")
        files = sorted(self._dir.glob("summary_*.txt"), key=lambda p: p.stat().st_mtime)
        for old in files[:-self._keep]:
            old.unlink(missing_ok=True)
        return str(path)

    def run_for_ui(self, text, pct, fmt="paragraph", mbr=False):
        try:
            view = self.run(text, pct, fmt, mbr)
        except SummarizerError as e:
            payload = e.to_payload()
            title, body = friendly_error(payload)
            code = str(payload.get("error", {}).get("code", ""))
            return UiResult(render.error_html(title, body, code), "", None, False)
        except Exception:
            log.exception("unexpected error in UI run")
            return UiResult(render.error_html("خطای غیرمنتظره", "پردازش ناموفق بود. جزئیات در لاگ سرور ثبت شد."),
                            "", None, False)
        return UiResult(render.result_html(view, fmt), view.result.summary, self.export(view.result), True)
