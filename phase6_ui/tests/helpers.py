import arasum_ui  # noqa: F401  (sets env before gradio import)
from itertools import product

from arasum import Settings, Summarizer

SENT = "قال المتحدث باسم الحكومة إن الاجتماع الذي عقد أمس ناقش خطة جديدة لتطوير الخدمات العامة في المدن الكبرى."
_LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
_WORDS = ["".join(p) for p in product(_LETTERS, repeat=3)]


def make_text(n_sent=40):
    return " ".join([SENT] * n_sent)


class FakeEngine:
    """mode: unique (distinct output per chunk) | same | xss"""
    name = "fake-engine"

    def __init__(self, mode="unique"):
        self.mode = mode

    def generate(self, texts, mbr=False):
        if self.mode == "same":
            return ["ملخص واحد مكرر بكلمات ثابتة لا تتغير أبدا"] * len(texts)
        if self.mode == "xss":
            return ["<script>alert(1)</script> نص تجريبي"] * len(texts)
        return [" ".join(_WORDS[i * 6:(i + 1) * 6]) + "." for i in range(len(texts))]

    def info(self):
        return {"name": self.name, "compute_type": "int8", "backend": "fake"}


def make_summarizer(mode="unique"):
    return Summarizer(Settings(threads=1), engine=FakeEngine(mode))
