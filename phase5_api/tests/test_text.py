from arasum.text import (arabic_fraction, clean_text, count_words, explode_long, jaccard,
                         split_sentences, to_units, word_set)


def test_clean_text():
    raw = "  \u0645\u0631\u062d\u0628\u0627   \u0628\u0643\u0645 \r\n\r\n\r\n  \u0641\u064a   \u0627\u0644\u0639\u0627\u0644\u0645\u200b "
    assert clean_text(raw) == "\u0645\u0631\u062d\u0628\u0627 \u0628\u0643\u0645\n\u0641\u064a \u0627\u0644\u0639\u0627\u0644\u0645"


def test_clean_text_does_not_touch_letters():
    t = "\u0623\u0625\u0622 \u0629 \u0649 \u064e"
    assert clean_text(t) == t


def test_count_words():
    assert count_words("a b  c\nd") == 4
    assert count_words("") == 0


def test_split_sentences():
    t = "\u062c\u0627\u0621 \u0627\u0644\u0648\u0644\u062f. \u0630\u0647\u0628\u062a \u0627\u0644\u0628\u0646\u062a\u061f \u0646\u0639\u0645!\n\u0633\u0637\u0631 \u062c\u062f\u064a\u062f"
    assert len(split_sentences(t)) == 4


def test_decimal_not_split():
    assert len(split_sentences("\u0628\u0644\u063a 3.8 \u0645\u0644\u064a\u0627\u0631 \u062f\u0648\u0644\u0627\u0631.")) == 1


def test_arabic_fraction():
    assert arabic_fraction("\u0645\u0631\u062d\u0628\u0627 \u0628\u0643\u0645") == 1.0
    assert arabic_fraction("hello world") == 0.0
    assert arabic_fraction("12345 !!!") == 0.0
    assert abs(arabic_fraction("\u0645\u0631\u062d\u0628\u0627 hello") - 0.5) < 1e-9


def test_explode_long():
    s = " ".join("w%d" % i for i in range(200))
    parts = explode_long(s, 80)
    assert len(parts) == 3 and all(len(p.split()) <= 80 for p in parts)
    assert " ".join(parts) == s
    assert explode_long("a b c", 80) == ["a b c"]


def test_to_units_and_sets():
    assert len(to_units("\u0623. \u0628. \u062c.", 80)) == 3
    assert jaccard(word_set("a b c"), word_set("a b d")) == 0.5
    assert jaccard(set(), {"a"}) == 0.0
