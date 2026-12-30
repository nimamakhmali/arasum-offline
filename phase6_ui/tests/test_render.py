import re

from helpers import make_summarizer, make_text

from arasum_ui import render
from arasum_ui.messages import fmt_num, friendly_error
from arasum_ui.service import UiService


def _view(mode="unique", fmt="paragraph"):
    svc = UiService(make_summarizer(mode))
    return svc.run(make_text(40), 20, fmt, False)


def test_fmt_num():
    assert fmt_num(1234, group=True) == "1,234"
    assert fmt_num(19.84, 1) == "19.8"
    assert fmt_num(7) == "7"


def test_html_is_escaped():
    out = render.result_html(_view("xss"), "paragraph")
    assert "<script>" not in out and "&lt;script&gt;" in out


def test_every_summary_link_has_a_source_link():
    out = render.result_html(_view(), "paragraph")
    s = re.findall(r'class="sx c\d" data-link="(\d+)"', out)
    t = re.findall(r'class="src linked c\d" data-link="(\d+)"', out)
    assert s and s == t


def test_bullets_vs_paragraph():
    assert "<li " in render.result_html(_view(fmt="bullets"), "bullets")
    assert "<li " not in render.result_html(_view(), "paragraph")


def test_counter_states():
    from arasum_ui.service import InputState
    for state, cls in [("empty", "empty"), ("short", "short"), ("ok", "ok"), ("long", "long"), ("not_arabic", "bad")]:
        h = render.counter_html(InputState(500, state, 300, 3000), 20)
        assert 'class="counter %s"' % cls in h


def test_error_mapping():
    t, b = friendly_error({"error": {"code": "TEXT_TOO_SHORT", "message": "x", "details": {"words": 10, "min_words": 300}}})
    assert "10" in b and "300" in b
    t, b = friendly_error({"error": {"code": "WEIRD", "message": "boom"}})
    assert "WEIRD" in t and b == "boom"
