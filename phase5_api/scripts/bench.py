"""Timing benchmark on this machine.

Texts longer than one article are concatenations of unrelated articles:
valid for time and length only, NOT for quality.

  python scripts/bench.py --threads 2,4,6 --sizes 1000 --ratios 0.3 --reps 3 --tag threads
  python scripts/bench.py --threads 4 --sizes 300,1000,2000,3000 --ratios 0.1,0.2,0.3 --reps 3 --tag sizes
"""
import argparse
import dataclasses
import gc
import json
import os
import random
import resource
import statistics
from pathlib import Path

from arasum.summarizer import Summarizer
from arasum.text import count_words

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "phase4_optimization" / "data" / "test.jsonl"


def load_pool(seed):
    rows = []
    with open(DATA, encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"]
            if len(t.split()) >= 300:
                rows.append(t)
    random.Random(seed).shuffle(rows)
    return rows


def build_text(pool, n_words):
    words, i = [], 0
    while len(words) < n_words + 100:
        words.extend(pool[i % len(pool)].split())
        i += 1
    k = n_words
    text, c = "", 0
    for _ in range(10):
        text = " ".join(words[:k])
        c = count_words(text)
        if c == n_words:
            break
        k += n_words - c
    return text, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", default="4")
    ap.add_argument("--batch-sizes", default="")
    ap.add_argument("--sizes", default="300,1000,2000,3000")
    ap.add_argument("--ratios", default="0.1,0.2,0.3")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="bench")
    a = ap.parse_args()

    threads = [int(x) for x in a.threads.split(",")]
    sizes = [int(x) for x in a.sizes.split(",")]
    ratios = [float(x) for x in a.ratios.split(",")]
    pool = load_pool(a.seed)
    base = Summarizer().settings
    batches = [int(x) for x in a.batch_sizes.split(",")] if a.batch_sizes else [base.batch_size]
    texts = {n: build_text(pool, n) for n in sizes}
    print("cpu_count=%s  texts (target -> counted words): %s" % (
        os.cpu_count(), {n: texts[n][1] for n in sizes}))

    rows = []
    hdr = "%7s %5s %6s %6s %7s %7s %8s %8s %8s %9s %s"
    print(hdr % ("threads", "batch", "words", "ratio", "chunks", "achiev", "median_s", "min_s", "max_s", "s/1000w", ""))
    for t in threads:
        for b in batches:
            st = dataclasses.replace(base, threads=t, batch_size=b)
            summ = Summarizer(settings=st)
            summ.engine.generate([pool[0][:600]])  # warm-up
            for n in sizes:
                text, counted = texts[n]
                for r in ratios:
                    ts, res = [], None
                    for _ in range(a.reps):
                        res = summ.summarize(text, ratio=r)
                        ts.append(res.elapsed_seconds)
                    med = statistics.median(ts)
                    flag = "OVER 15s" if med > 15 else ""
                    rows.append({"threads": t, "batch_size": b, "words": counted, "ratio": r,
                                 "chunks": res.chunks, "achieved": res.achieved_ratio, "times": ts})
                    print(hdr % (t, b, counted, r, res.chunks, "%.3f" % res.achieved_ratio,
                                 "%.2f" % med, "%.2f" % min(ts), "%.2f" % max(ts),
                                 "%.2f" % (med / counted * 1000), flag), flush=True)
            del summ
            gc.collect()

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print("\npeak RSS of this process (all configs above): %.0f MB" % peak_mb)
    out = ROOT / "reports" / ("bench_%s.json" % a.tag)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"args": vars(a), "cpu_count": os.cpu_count(), "peak_rss_mb": peak_mb, "rows": rows},
                  f, ensure_ascii=False, indent=1)
    print("saved:", out)


if __name__ == "__main__":
    main()
