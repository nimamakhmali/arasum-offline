"""Hold-out check of the achieved ratio, end to end through Summarizer.

  python scripts/validate_ratio.py --mode curve --n-articles 20
  python scripts/validate_ratio.py --mode old   --n-articles 20   # constant words_per_summary
"""
import argparse
import json
import random
import statistics
from pathlib import Path

import arasum.summarizer as S
from arasum.summarizer import Summarizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "phase4_optimization" / "data" / "test.jsonl"


def holdout(n, min_words, calib_n, calib_seed, seed):
    rows = []
    with open(DATA, encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            if len(t.split()) >= min_words:
                rows.append(t)
    calib = set(random.Random(calib_seed).sample(rows, min(calib_n, len(rows))))
    rest = [t for t in rows if t not in calib]
    return random.Random(seed).sample(rest, min(n, len(rest)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["curve", "old"], default="curve")
    ap.add_argument("--n-articles", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    if a.mode == "old":
        assert hasattr(S, "DEFAULT_CURVE")
        S.DEFAULT_CURVE = None

    arts = holdout(a.n_articles, 300, 30, 0, a.seed)
    summ = Summarizer()
    summ.engine.generate([arts[0][:600]])  # warm-up
    print("mode=%s  held-out articles: %d  words min/median/max: %d/%d/%d" % (
        a.mode, len(arts), min(len(t.split()) for t in arts),
        statistics.median(len(t.split()) for t in arts), max(len(t.split()) for t in arts)))

    report = {}
    print("%6s %8s %8s %8s %12s %9s %9s %9s %8s" % (
        "ratio", "mean", "median", "std", "min-max", "mean|err|", "in+-20%", "dropped", "sec"))
    for r in (0.1, 0.2, 0.3):
        ach, rel, drop, sec = [], [], [], []
        for t in arts:
            res = summ.summarize(t, ratio=r, details=True)
            ach.append(res.achieved_ratio)
            rel.append(abs(res.achieved_ratio - r) / r)
            drop.append(1 - len(res.sections) / res.chunks)
            sec.append(res.elapsed_seconds)
        within = sum(1 for x in rel if x <= 0.2) / len(rel)
        report[str(r)] = {"achieved": ach, "rel_err": rel, "dropped_frac": drop, "seconds": sec}
        print("%6.2f %8.3f %8.3f %8.3f %5.3f-%-6.3f %9.3f %8.0f%% %8.3f %8.2f" % (
            r, statistics.mean(ach), statistics.median(ach), statistics.pstdev(ach),
            min(ach), max(ach), statistics.mean(rel), 100 * within,
            statistics.mean(drop), statistics.mean(sec)))
    out = ROOT / "reports" / ("validate_%s.json" % (a.tag or a.mode))
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"args": vars(a), "report": report}, f, ensure_ascii=False, indent=1)
    print("saved:", out)


if __name__ == "__main__":
    main()
