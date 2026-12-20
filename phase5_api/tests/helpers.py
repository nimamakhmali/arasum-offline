from arasum.errors import ServerBusy


def make_text(n_words, sentence_len=12):
    """Deterministic Arabic-script text with n unique words, sentences of `sentence_len` words."""
    out = []
    for i in range(n_words):
        w = "\u0643\u0644\u0645\u0629%d" % i
        if (i + 1) % sentence_len == 0 or i == n_words - 1:
            w += "."
        out.append(w)
    return " ".join(out)


class FakeEngine:
    name = "fake"

    def __init__(self, words=10):
        self.words = words
        self.calls = []

    def generate(self, texts, mbr=False):
        self.calls.append((list(texts), mbr))
        return [" ".join(t.split()[:self.words]).rstrip(".") + "." for t in texts]

    def info(self):
        return {"name": "fake"}


class ConstEngine(FakeEngine):
    def generate(self, texts, mbr=False):
        self.calls.append((list(texts), mbr))
        return ["\u062c\u0645\u0644\u0629 \u062b\u0627\u0628\u062a\u0629 \u0645\u0643\u0631\u0631\u0629 \u0647\u0646\u0627."] * len(texts)


class BusyEngine(FakeEngine):
    def generate(self, texts, mbr=False):
        raise ServerBusy("busy")
