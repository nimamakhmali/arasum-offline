"""Write source + summary pairs to reports/review_samples.md for HUMAN review.

  python scripts/review_samples.py --n 5 --ratio 0.2
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_ratio import ROOT, holdout  # noqa: E402

from arasum.summarizer import Summarizer  # noqa: E402


def quote(text):
    return "\n".join("> " + ln for ln in text.splitlines() if ln.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    arts = holdout(a.n, 300, 30, 0, a.seed)
    summ = Summarizer()
    out = ["# Human review samples (not yet reviewed)", "",
           "ratio=%.2f, held-out XL-Sum test articles, beam decoding. Fill the table by hand." % a.ratio, ""]
    for i, t in enumerate(arts, 1):
        r = summ.summarize(t, ratio=a.ratio, details=True)
        out += ["## Sample %d  (input %d words, summary %d words, achieved %.3f, chunks %d)" % (
            i, r.input_words, r.summary_words, r.achieved_ratio, r.chunks), "",
            "### Source", "", quote(t), "", "### Summary", "", quote(r.summary), "",
            "### Per-chunk summaries", ""]
        out += ["%d. %s" % (k, s.summary) for k, s in enumerate(r.sections, 1)]
        out += ["", "### Review (fill by hand)", "",
                "| criterion | score 1-5 | note |", "|---|---|---|",
                "| faithful to source (no invented facts) | | |",
                "| fluent Arabic | | |",
                "| covers main points | | |",
                "| no repetition | | |", ""]
    dst = ROOT / "reports" / "review_samples.md"
    dst.write_text("\n".join(out), encoding="utf-8")
    print("saved:", dst)


if __name__ == "__main__":
    main()
