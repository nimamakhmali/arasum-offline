# scripts/data/analyze_target_length_truncation.py
"""
بررسی میزان truncation در MAX_TARGET_LENGTH فعلی (128) روی خلاصه‌های
دیتاست ترکیبی، به‌تفکیک منبع — قبل از قطعی‌کردن مقدار نهایی.

نکته‌ی معماری: decoder در MBart دارای positional embeddings مستقل با
همان سقف max_position_embeddings=1024 است (طبق تایید عملی قبلی روی
config مدل). چون خلاصه‌ها بسیار کوتاه‌تر از این سقف هستند، افزایش
MAX_TARGET_LENGTH ریسک معماری ندارد (برخلاف MAX_SOURCE_LENGTH).
"""
import json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

MODEL_ID = "moussaKam/AraBART"
COMBINED_DIR = Path("data/training_ready/combined_v2")
CANDIDATE_MAX_TARGET_LENGTHS = [128, 192, 256, 320]

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)


def load_jsonl(path: Path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


train_records = load_jsonl(COMBINED_DIR / "train.jsonl")

report = {}
for source_name in ["xlsum", "easc", "wikilingua", "ALL"]:
    subset = train_records if source_name == "ALL" else [
        r for r in train_records if r["source"] == source_name
    ]
    if not subset:
        continue

    lens = np.array([
        len(tokenizer(r["summary"], truncation=False)["input_ids"])
        for r in subset
    ])

    stats = {
        "n": len(subset),
        "mean": float(lens.mean()),
        "median": float(np.median(lens)),
        "p90": float(np.percentile(lens, 90)),
        "p95": float(np.percentile(lens, 95)),
        "p99": float(np.percentile(lens, 99)),
        "max": int(lens.max()),
    }
    for cand in CANDIDATE_MAX_TARGET_LENGTHS:
        stats[f"pct_truncated_at_{cand}"] = round(float((lens > cand).mean() * 100), 2)
    report[source_name] = stats

    print(f"\n📊 {source_name} (n={len(subset):,}):")
    print(f"  میانگین توکن خلاصه: {stats['mean']:.0f} | میانه: {stats['median']:.0f} | p95: {stats['p95']:.0f}")
    for cand in CANDIDATE_MAX_TARGET_LENGTHS:
        print(f"  % truncate @ {cand} توکن: {stats[f'pct_truncated_at_{cand}']:.2f}%")

Path("reports/dataset_analysis").mkdir(parents=True, exist_ok=True)
with open("reports/dataset_analysis/target_length_truncation_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print("\n✓ گزارش ذخیره شد: reports/dataset_analysis/target_length_truncation_report.json")