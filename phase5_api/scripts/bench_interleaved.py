"""Interleaved timing of several (threads, batch_size) configs on one text.

Configs are run round-robin (rotated each round) so drift/throttling is spread
over all configs. Texts are concatenated unrelated articles: valid for time only.

  python scripts/bench_interleaved.py --configs 2:16,4:16,6:16,2:8 --size 1000 --ratio 0.3 --rounds 6
  python scripts/bench_interleaved.py --configs 2:16,4:16 --cpus 0-3 --tag pinned
"""
import argparse
import dataclasses
import glob
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import build_text, load_pool  # noqa: E402

from arasum.summarizer import Summarizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def parse_cpus(spec):
    out = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def read_state():
    freq = temp = None
    try:
        fs = [int(open(p).read()) for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")]
        freq = max(fs) / 1000.0 if fs else None
    except Exception:  # noqa: BLE001
        pass
    try:
        ts = [int(open(p).read()) for p in glob.glob("/sys/class/thermal/thermal_zone*/temp")]
        temp = max(ts) / 1000.0 if ts else None
    except Exception:  # noqa: BLE001
        pass
    return freq, temp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="2:16,4:16,6:16,2:8")
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--cpus", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="interleaved")
    a = ap.parse_args()

    if a.cpus:
        os.sched_setaffinity(0, parse_cpus(a.cpus))
    print("affinity:", sorted(os.sched_getaffinity(0)))

    cfgs = [tuple(int(v) for v in c.split(":")) for c in a.configs.split(",")]
    pool = load_pool(a.seed)
    text, counted = build_text(pool, a.size)
    base = Summarizer().settings
    summs = {}
    for t, b in cfgs:
        s = Summarizer(settings=dataclasses.replace(base, threads=t, batch_size=b))
        s.engine.generate([pool[0][:600]])
        summs[(t, b)] = s
    print("words=%d ratio=%.2f configs=%s rounds=%d" % (counted, a.ratio, cfgs, a.rounds))
    print("%5s %8s %8s %9s %7s" % ("round", "config", "sec", "maxMHz", "maxC"))

    rows = []
    for r in range(a.rounds):
        k = r % len(cfgs)
        for cfg in cfgs[k:] + cfgs[:k]:
            res = summs[cfg].summarize(text, ratio=a.ratio)
            freq, temp = read_state()
            rows.append({"round": r, "threads": cfg[0], "batch": cfg[1],
                         "sec": res.elapsed_seconds, "chunks": res.chunks, "mhz": freq, "temp": temp})
            print("%5d %8s %8.2f %9s %7s" % (r, "%d:%d" % cfg, res.elapsed_seconds,
                  "%.0f" % freq if freq else "-", "%.0f" % temp if temp else "-"), flush=True)

    print("\n%8s %6s %8s %8s %8s" % ("config", "n", "median", "min", "max"))
    for cfg in cfgs:
        v = [x["sec"] for x in rows if (x["threads"], x["batch"]) == cfg]
        print("%8s %6d %8.2f %8.2f %8.2f" % ("%d:%d" % cfg, len(v), statistics.median(v), min(v), max(v)))

    out = ROOT / "reports" / ("bench_%s.json" % a.tag)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"args": vars(a), "words": counted, "rows": rows}, f, ensure_ascii=False, indent=1)
    print("saved:", out)


if __name__ == "__main__":
    main()
