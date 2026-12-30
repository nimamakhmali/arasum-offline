import re

from arasum_ui import render
from arasum_ui.messages import fmt_num, friendly_error

NON_LATIN = re.compile("[\u0660-\u0669\u06f0-\u06f9\u066a-\u066c]")


def test_fmt_num_is_latin():
    assert fmt_num(1234, group=True) == "1,234"
    assert fmt_num(19.84, 1) == "19.8"
    assert fmt_num(7) == "7"


def test_ratio_html_shows_latin_digits():
    h = render.ratio_html(20)
    assert "<b>20</b>" in h and "<span>%</span>" in h
    assert not NON_LATIN.search(h)
    assert "<b>25</b>" in render.ratio_html(24.6)


def test_static_html_has_no_indic_digits():
    for h in (render.empty_html(), render.loading_html(), render.header_html(True, {"compute_type": "int8"}),
              render.footer_html("1.0.1")):
        assert not NON_LATIN.search(h)


def test_error_messages_use_latin_digits_and_percent():
    cases = [
        ("TEXT_TOO_SHORT", {"words": 10, "min_words": 300}),
        ("TEXT_TOO_LONG", {"words": 4000, "max_words": 3000}),
        ("INVALID_RATIO", {"min_ratio": 0.1, "max_ratio": 0.3}),
        ("NOT_ARABIC", {"arabic_letter_fraction": 0.12}),
    ]
    for code, d in cases:
        title, body = friendly_error({"error": {"code": code, "message": "x", "details": d}})
        assert not NON_LATIN.search(title + body), code
    _, body = friendly_error({"error": {"code": "INVALID_RATIO", "message": "x",
                                        "details": {"min_ratio": 0.1, "max_ratio": 0.3}}})
    assert "10%" in body and "30%" in body
