import dataclasses
from pathlib import Path

from helpers import make_summarizer, make_text

from arasum.text import clean_text, count_words
from arasum_ui import service as service_mod
from arasum_ui.service import UiService


def test_analyze_states():
    svc = UiService(make_summarizer())
    assert svc.analyze("").state == "empty"
    assert svc.analyze("hello world " * 200).state == "not_arabic"
    assert svc.analyze(make_text(5)).state == "short"
    assert svc.analyze(make_text(40)).state == "ok"
    assert svc.analyze(make_text(200)).state == "long"


def test_run_links_every_section_and_covers_the_text():
    svc = UiService(make_summarizer())
    text = make_text(40)
    view = svc.run(text, 20, "paragraph", False)
    assert view.link_ok and len(view.sections) == view.result.chunks >= 2
    assert all(s.source for s in view.sections)
    assert sum(c.words for c in view.chunks) == count_words(clean_text(text))


def test_dropped_sections_become_unlinked_chunks():
    view = UiService(make_summarizer("same")).run(make_text(40), 20, "paragraph", False)
    assert len(view.sections) == 1 and view.link_ok
    assert any(c.display_no is None for c in view.chunks)


def test_mismatch_disables_links(monkeypatch):
    real = service_mod.plan_chunks

    def bad(*a, **k):
        return [dataclasses.replace(c, words=c.words + 1) for c in real(*a, **k)]

    monkeypatch.setattr(service_mod, "plan_chunks", bad)
    view = UiService(make_summarizer()).run(make_text(40), 20, "paragraph", False)
    assert view.link_ok is False and all(s.source is None for s in view.sections)


def test_run_for_ui_error_and_success(tmp_path):
    svc = UiService(make_summarizer(), export_dir=tmp_path)
    bad = svc.run_for_ui(make_text(5), 20, "paragraph", False)
    assert not bad.ok and "TEXT_TOO_SHORT" in bad.html and bad.file is None
    good = svc.run_for_ui(make_text(40), 20, "paragraph", False)
    assert good.ok and Path(good.file).read_text(encoding="utf-8").strip() == good.plain.strip()


def test_export_prunes_old_files(tmp_path):
    svc = UiService(make_summarizer(), export_dir=tmp_path, keep_files=3)
    for _ in range(6):
        svc.run_for_ui(make_text(40), 20, "paragraph", False)
    assert len(list(tmp_path.glob("summary_*.txt"))) == 3
