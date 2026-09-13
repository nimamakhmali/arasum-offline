# scripts/data/analyze_token_truncation.py
"""
تحلیل میزان truncation واقعی در MAX_SOURCE_LENGTH=1024 روی دیتاست فعلی.
هدف: قبل از هر تصمیم معماری، شواهد عددی داشته باشیم.
"""
import json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

MODEL_ID = "moussaKam/AraBART"
DATA_DIR = Path("data/training_ready/xlsum_arabic")
MAX_SOURCE_LENGTH = 1024

def load_jsonl(path: Path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

report = {}
for split in ["train", "validation", "test"]:
    path = DATA_DIR / f"{split}.jsonl"
    if not path.exists():
        continue
    records = load_jsonl(path)

    token_lengths = []
    word_lengths = []
    for r in records:
        text = r.get("text", "")
        ids = tokenizer(text, truncation=False)["input_ids"]
        token_lengths.append(len(ids))
        word_lengths.append(len(text.split()))

    token_lengths = np.array(token_lengths)
    word_lengths = np.array(word_lengths)
    pct_truncated = float((token_lengths > MAX_SOURCE_LENGTH).mean() * 100)

    stats = {
        "n_samples": len(records),
        "token_length": {
            "mean": float(token_lengths.mean()),
            "median": float(np.median(token_lengths)),
            "p90": float(np.percentile(token_lengths, 90)),
            "p95": float(np.percentile(token_lengths, 95)),
            "p99": float(np.percentile(token_lengths, 99)),
            "max": int(token_lengths.max()),
        },
        "word_length": {
            "mean": float(word_lengths.mean()),
            "median": float(np.median(word_lengths)),
            "p90": float(np.percentile(word_lengths, 90)),
        },
        "pct_exceeding_max_source_length": round(pct_truncated, 2),
    }
    report[split] = stats

    print(f"\n📊 {split}:")
    print(f"  میانگین طول (توکن): {stats['token_length']['mean']:.0f} | میانه: {stats['token_length']['median']:.0f}")
    print(f"  صدک ۹۰: {stats['token_length']['p90']:.0f} | صدک ۹۵: {stats['token_length']['p95']:.0f} | صدک ۹۹: {stats['token_length']['p99']:.0f}")
    print(f"  ⚠️ درصد نمونه‌های truncate‌شده در {MAX_SOURCE_LENGTH} توکن: {pct_truncated:.2f}%")

with open("reports/dataset_analysis/token_truncation_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print(f"\n✓ گزارش ذخیره شد: reports/dataset_analysis/token_truncation_report.json")