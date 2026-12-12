# scripts/data/check_train_eval_leakage.py
"""بررسی نشتی: آیا نمونه‌ای در train دقیقاً با val/test یکسان است؟"""
import json, hashlib
from pathlib import Path

COMBINED_DIR = Path("data/training_ready/combined_v2")

def norm_hash(text):
    return hashlib.sha256(" ".join(text.strip().split()).encode("utf-8")).hexdigest()

def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

train = load_jsonl(COMBINED_DIR / "train.jsonl")
val = load_jsonl(COMBINED_DIR / "validation.jsonl")
test = load_jsonl(COMBINED_DIR / "test.jsonl")

eval_hashes = {norm_hash(r["text"]) for r in val} | {norm_hash(r["text"]) for r in test}
leaked = [i for i, r in enumerate(train) if norm_hash(r["text"]) in eval_hashes]
print(f"نشتی پیداشده: {len(leaked)} از {len(train):,}")

if leaked:
    clean = [r for i, r in enumerate(train) if i not in set(leaked)]
    with open(COMBINED_DIR / "train.jsonl", "w", encoding="utf-8") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"✓ حذف شد. train جدید: {len(clean):,}")
else:
    print("✓ نشتی‌ای نیست، train امن است.")