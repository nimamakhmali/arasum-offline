# scripts/data/analyze_wikilingua_before_cap.py
"""
قبل از نهایی‌کردن ترکیب، توزیع طول و نسبت فشرده‌سازی WikiLingua را
جداگانه بررسی می‌کنیم — همان اصل «measure first» که برای XL-Sum انجام شد.
"""
import json
from pathlib import Path
import numpy as np

COMBINED_DIR = Path("data/training_ready/combined_v2")


def load_jsonl(path: Path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


train_records = load_jsonl(COMBINED_DIR / "train.jsonl")

for source_name in ["xlsum", "easc", "wikilingua"]:
    subset = [r for r in train_records if r["source"] == source_name]
    if not subset:
        continue
    word_lens = np.array([len(r["text"].split()) for r in subset])
    ratios = np.array([
        len(r["summary"].split()) / max(len(r["text"].split()), 1) for r in subset
    ])
    print(f"\n📊 {source_name} (n={len(subset):,}):")
    print(f"  طول متن (کلمه) → میانگین: {word_lens.mean():.0f} | میانه: {np.median(word_lens):.0f} | p90: {np.percentile(word_lens,90):.0f}")
    print(f"  نسبت خلاصه/متن → میانگین: {ratios.mean()*100:.2f}% | میانه: {np.median(ratios)*100:.2f}%")
    pct_in_target = float(np.mean((ratios >= 0.10) & (ratios <= 0.30)) * 100)
    print(f"  درصد داخل بازه‌ی هدف ۱۰-۳۰٪: {pct_in_target:.1f}%")