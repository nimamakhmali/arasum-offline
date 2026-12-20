"""Measure model output length as a function of chunk size (read-only experiment).

Usage:
  python scripts/calibrate.py --n-articles 30
  python scripts/calibrate.py --n-articles 5 --sizes 60,150     # quick check
"""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

from arasum.chunking import partition
from arasum.summarizer import Summarizer
from arasum.text import clean_text, to_units

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "phase4_optimization" / "data" / "test.jsonl"


def load_articles(n, min_words, seed):
    if not DATA.exists():
        raise SystemExit("data file not found: %s" % DATA)
    rows = []
    with open(DATA, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if len(r["text"].split()) >= min_words:
                rows.append(r["text"])
    rng = random.Random(seed)
    return rng.sample(rows, min(n, len(rows))), len(rows)


def interpolate_crossings(table, target):
    pts = sorted((t["mean_in"], t["ratio"]) for t in table)
    found = []
    for (xa, ra), (xb, rb) in zip(pts, pts[1:]):
        if ra != rb and (ra - target) * (rb - target) <= 0:
            found.append(xa + (xb - xa) * (target - ra) / (rb - ra))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-articles", type=int, default=30)
    ap.add_argument("--sizes", default="30,45,60,90,150,250,450")
    ap.add_argument("--min-words", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lp", type=float, default=None, help="override length_penalty")
    ap.add_argument("--min-len", type=int, default=None, help="override min_length (tokens)")
    ap.add_argument("--tag", default="default")
    a = ap.parse_args()
    sizes = [int(x) for x in a.sizes.split(",")]

    arts, pool = load_articles(a.n_articles, a.min_words, a.seed)
    print("articles: %d (pool >=%d words: %d)  sizes: %s" % (len(arts), a.min_words, pool, sizes))

    summ = Summarizer()
    eng = summ.engine
    if a.lp is not None:
        eng.decode["length_penalty"] = a.lp
    if a.min_len is not None:
        eng.decode["min_length"] = a.min_len
    print("decode config in use:", dict(eng.decode))

    eng.generate([arts[0][:600]])  # warm-up

    rows = []
    for size in sizes:
        t_size = time.perf_counter()
        for art in arts:
            units = to_units(clean_text(art), summ.settings.max_sentence_words)
            counts = [len(u.split()) for u in units]
            k = max(1, round(sum(counts) / size))
            parts = partition(counts, k)
            texts = [" ".join(units[x:y]) for x, y in parts]
            outs = eng.generate(texts)
            for t, o in zip(texts, outs):
                rows.append({"size": size, "in": len(t.split()), "out": len(o.split()), "text_out": o})
        print("size %4d done in %.1fs" % (size, time.perf_counter() - t_size), flush=True)

    table = []
    for size in sizes:
        rs = [r for r in rows if r["size"] == size]
        ins = [r["in"] for r in rs]
        outs = [r["out"] for r in rs]
        table.append({
            "size": size, "n": len(rs),
            "mean_in": statistics.mean(ins), "mean_out": statistics.mean(outs),
            "median_out": statistics.median(outs),
            "std_out": statistics.pstdev(outs),
            "min_out": min(outs), "max_out": max(outs),
            "ratio": sum(outs) / sum(ins),
        })

    print()
    print("%6s %5s %8s %8s %8s %7s %9s %7s" % ("size", "n", "mean_in", "mean_out", "median", "std", "min-max", "ratio"))
    for t in table:
        print("%6d %5d %8.1f %8.1f %8.1f %7.1f %4d-%-4d %7.3f" % (
            t["size"], t["n"], t["mean_in"], t["mean_out"], t["median_out"], t["std_out"],
            t["min_out"], t["max_out"], t["ratio"]))

    print()
    for target in (0.10, 0.20, 0.30):
        c = interpolate_crossings(table, target)
        if c:
            print("ratio %.2f reached at chunk size ~ %s words (linear interpolation between tested sizes)"
                  % (target, ", ".join("%.0f" % x for x in c)))
        else:
            best = min(table, key=lambda t: abs(t["ratio"] - target))
            print("ratio %.2f NOT reached in tested range; nearest: size %d -> ratio %.3f"
                  % (target, best["size"], best["ratio"]))

    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / ("calibration_%s.json" % a.tag)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"args": vars(a), "decode": dict(eng.decode), "table": table, "rows": rows},
                  f, ensure_ascii=False, indent=1)
    print("\nsaved:", out_file)


if __name__ == "__main__":
    main()
