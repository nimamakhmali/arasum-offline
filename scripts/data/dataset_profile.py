# ═══════════════════════════════════════════════════════════════
# DATASET PROFILER — قبل از Training اجرا کن
# ═══════════════════════════════════════════════════════════════
import json
import numpy as np
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer

KAGGLE_INPUT = Path("/kaggle/input")
tokenizer    = AutoTokenizer.from_pretrained("moussaKam/AraBART", use_fast=True)

# ── پیدا کردن dataset ───────────────────────────────────────
def find_dataset_dir(root: Path) -> Path:
    hits = list(root.rglob("combination_metadata.json"))
    if hits:
        return hits[0].parent
    hits = list(root.rglob("train.jsonl"))
    if hits:
        return hits[0].parent
    raise FileNotFoundError("dataset پیدا نشد")

DATA_DIR = find_dataset_dir(KAGGLE_INPUT)
print(f"Dataset: {DATA_DIR}\n")

# ── بارگذاری ────────────────────────────────────────────────
def load_jsonl(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                if r.get("text") and r.get("summary"):
                    recs.append(r)
            except Exception:
                pass
    return recs

splits_raw = {}
for name in ["train", "validation", "test"]:
    path = DATA_DIR / f"{name}.jsonl"
    if path.exists():
        splits_raw[name] = load_jsonl(path)
        print(f"  {name:12s}: {len(splits_raw[name]):>7,} نمونه")

# ── تابع آمار ───────────────────────────────────────────────
def stats(arr, label):
    arr = np.array(arr)
    print(f"\n  {label}:")
    print(f"    mean={arr.mean():.1f}  median={np.median(arr):.1f}  "
          f"P90={np.percentile(arr,90):.1f}  "
          f"P95={np.percentile(arr,95):.1f}  "
          f"max={arr.max():.0f}")
    return arr

# ── آنالیز هر split ─────────────────────────────────────────
THRESHOLDS = [512, 1024, 2048]

for split_name, records in splits_raw.items():
    print(f"\n{'='*55}")
    print(f"  {split_name.upper()}  ({len(records):,} نمونه)")
    print(f"{'='*55}")

    # source distribution
    if "source" in records[0]:
        src_counts = Counter(r["source"] for r in records)
        print(f"\n  توزیع source:")
        for src, cnt in sorted(src_counts.items()):
            print(f"    {src:15s}: {cnt:>7,}  ({cnt/len(records)*100:.1f}%)")

    # word counts
    src_words = [len(r["text"].split())    for r in records]
    sum_words = [len(r["summary"].split()) for r in records]

    src_arr = stats(src_words, "طول متن (کلمه)")
    sum_arr = stats(sum_words, "طول خلاصه (کلمه)")

    # compression ratio
    ratios = [sw/max(tw,1) for tw, sw in zip(src_words, sum_words)]
    ratio_arr = np.array(ratios)
    print(f"\n  نسبت فشرده‌سازی (summary/text):")
    print(f"    mean={ratio_arr.mean()*100:.1f}%  "
          f"median={np.median(ratio_arr)*100:.1f}%  "
          f"P90={np.percentile(ratio_arr,90)*100:.1f}%")
    in_target = np.mean((ratio_arr >= 0.10) & (ratio_arr <= 0.30)) * 100
    print(f"    در بازه هدف 10%-30%: {in_target:.1f}%")

    # token analysis (فقط روی نمونه برای سرعت)
    sample_size = min(2000, len(records))
    sample_recs = records[:sample_size]

    print(f"\n  آنالیز token (نمونه {sample_size:,}):")
    token_lens = []
    for r in sample_recs:
        ids = tokenizer(
            r["text"],
            truncation=False,
            add_special_tokens=True,
        )["input_ids"]
        token_lens.append(len(ids))

    tok_arr = np.array(token_lens)
    print(f"    mean={tok_arr.mean():.1f}  "
          f"median={np.median(tok_arr):.1f}  "
          f"P90={np.percentile(tok_arr,90):.1f}  "
          f"P95={np.percentile(tok_arr,95):.1f}  "
          f"max={tok_arr.max():.0f}")

    for th in THRESHOLDS:
        pct_over = np.mean(tok_arr > th) * 100
        print(f"    بالاتر از {th:4d} token: {pct_over:.1f}%  "
              f"({'⚠️ مشکل‌دار' if pct_over > 20 else '✓ قابل قبول'})")

    # تعداد نمونه‌های خارج از بازه 300-3000 کلمه
    out_of_range = np.mean((src_arr < 300) | (src_arr > 3000)) * 100
    print(f"\n  خارج از بازه 300-3000 کلمه: {out_of_range:.1f}%")

print(f"\n{'='*55}")
print("✅ Profiling کامل شد")
print(f"{'='*55}")