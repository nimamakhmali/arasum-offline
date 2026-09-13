# scripts/data/build_combined_dataset.py
"""
ادغام XL-Sum (موجود) + EASC + WikiLingua-Arabic در یک دیتاست ترکیبی،
با حفظ ردیابی منبع هر رکورد و بدون دست‌کاری در test اصلی XL-Sum.
"""
import json
import hashlib
from pathlib import Path
from datasets import load_dataset

OUTPUT_DIR = Path("data/training_ready/combined_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

XLSUM_DIR = Path("data/training_ready/xlsum_arabic")


def normalize_for_hash(text: str) -> str:
    return " ".join(text.strip().split())


def load_jsonl(path: Path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_xlsum():
    out = {}
    for split in ["train", "validation", "test"]:
        recs = load_jsonl(XLSUM_DIR / f"{split}.jsonl")
        for r in recs:
            r["source"] = "xlsum"
        out[split] = recs
    return out


def load_easc():
    # هشدار: باید دقت شود که ساختار واقعی arbml/easc تایید فیلدها را نیاز دارد؛
    # قبل از اجرای نهایی، خروجی این تابع را دستی چک کنید.
    ds = load_dataset("arbml/easc")
    records = []
    for split_name in ds.keys():
        for row in ds[split_name]:
            text = row.get("article") or row.get("text")
            summary = row.get("summary") or row.get("Summary")
            if text and summary:
                records.append({"text": text, "summary": summary, "source": "easc"})
    print(f"✓ EASC: {len(records)} نمونه بارگذاری شد")
    return records


def load_wikilingua_ar():
    # نکته: نام کانفیگ صحیح "arabic" است، نه "ar" (تایید شده از خطای واقعی HuggingFace).
    # trust_remote_code=True لازم است چون این دیتاست از loading script قدیمی استفاده می‌کند.
    ds = load_dataset("wiki_lingua", "arabic", trust_remote_code=True)

    # ── قدم اول: ساختار واقعی را چاپ می‌کنیم، فرض نمی‌کنیم ──
    print("\n🔍 بررسی ساختار واقعی یک نمونه از WikiLingua-Arabic:")
    sample = ds[list(ds.keys())[0]][0]
    print(sample)
    print(f"کلیدهای سطح بالا: {list(sample.keys())}")

    records = []
    for split_name in ds.keys():
        for row in ds[split_name]:
            doc = row.get("article", {})
            # ساختار wiki_lingua: article شامل دیکشنری‌ای با کلیدهای
            # 'document' و 'summary' است که هر کدام لیستی از بخش‌هاست
            # (چون هر صفحه‌ی WikiHow می‌تواند چند بخش/پاراگراف داشته باشد)
            texts = doc.get("document") if isinstance(doc, dict) else None
            summaries = doc.get("summary") if isinstance(doc, dict) else None
            if not texts or not summaries:
                continue
            # هر بخش را به‌عنوان یک نمونه‌ی مجزا اضافه می‌کنیم
            if isinstance(texts, list) and isinstance(summaries, list):
                for t, s in zip(texts, summaries):
                    if t and s and len(t.split()) >= 30:  # فیلتر حداقلی طول
                        records.append({"text": t, "summary": s, "source": "wikilingua"})
            elif isinstance(texts, str) and isinstance(summaries, str):
                records.append({"text": texts, "summary": summaries, "source": "wikilingua"})

    print(f"✓ WikiLingua-AR: {len(records)} نمونه بارگذاری شد")
    return records

def dedup_by_hash(records: list) -> list:
    seen = set()
    unique = []
    for r in records:
        h = hashlib.sha256(normalize_for_hash(r["text"]).encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(r)
    return unique

import random

WIKILINGUA_MAX_SAMPLES = 20000  # تقریباً هم‌سطح با حجم XL-Sum train (19,783)
                                  # هدف: جلوگیری از غرق‌شدن دامنه‌ی خبری هدف پروژه


def main():
    xlsum = load_xlsum()
    easc_records = load_easc()
    wikilingua_records = load_wikilingua_ar()

    # ── Cap کردن WikiLingua برای جلوگیری از عدم‌تعادل دامنه ──
    # دلیل: سبک خلاصه‌ی WikiLingua (دستورالعمل‌های امری) با سبک XL-Sum
    # (خبری، روایی) که معیار نهایی ارزیابی (test) بر پایه‌ی آن است، تفاوت
    # ماهوی دارد. استفاده‌ی کامل از ۲۸,۸۲۲ رکورد می‌تواند مدل را از دامنه‌ی
    # هدف اصلی پروپوزال (اخبار/اسناد رسمی) دور کند.
    random.seed(SEED := 42)
    if len(wikilingua_records) > WIKILINGUA_MAX_SAMPLES:
        wikilingua_records = random.sample(wikilingua_records, WIKILINGUA_MAX_SAMPLES)
    print(f"✓ WikiLingua پس از cap: {len(wikilingua_records):,} نمونه (از حداکثر {WIKILINGUA_MAX_SAMPLES:,})")

    final_test = xlsum["test"]
    combined_train = xlsum["train"] + easc_records + wikilingua_records
    combined_val = xlsum["validation"]

    combined_train = dedup_by_hash(combined_train)

    source_counts = {}
    for r in combined_train:
        source_counts[r["source"]] = source_counts.get(r["source"], 0) + 1

    print(f"\n📊 خلاصه‌ی دیتاست ترکیبی (v2, capped):")
    print(f"  train (بعد از dedup): {len(combined_train):,}")
    for src, cnt in source_counts.items():
        print(f"    - {src}: {cnt:,} ({cnt/len(combined_train)*100:.1f}%)")
    print(f"  validation: {len(combined_val):,}")
    print(f"  test (دست‌نخورده، فقط XL-Sum): {len(final_test):,}")

    for name, data in [("train", combined_train), ("validation", combined_val), ("test", final_test)]:
        with open(OUTPUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    metadata = {
        "train_size": len(combined_train),
        "validation_size": len(combined_val),
        "test_size": len(final_test),
        "train_source_breakdown": source_counts,
        "wikilingua_capped_at": WIKILINGUA_MAX_SAMPLES,
        "wikilingua_cap_reason": (
            "جلوگیری از عدم‌تعادل دامنه به نفع سبک WikiHow (دستورالعملی) "
            "در برابر سبک خبری XL-Sum که معیار نهایی test بر پایه‌ی آن است."
        ),
        "test_note": "test.jsonl کاملاً از XL-Sum اصلی و دست‌نخورده است.",
        "known_correction": (
            "AraBench مذکور در پروپوزال اولیه یک دیتاست ترجمه است، نه خلاصه‌سازی. "
            "به‌جای آن از WikiLingua-Arabic (config='arabic') استفاده شد."
        ),
        "known_architectural_limit": (
            "AraBART (MBart) دارای max_position_embeddings=1024 است. "
            "23.51% از نمونه‌های XL-Sum train بیش از این طول دارند و truncate می‌شوند. "
            "این یک محدودیت معماری مدل پایه است، نه باگ پروژه؛ راه‌حل (chunking) "
            "به فاز Productization موکول شده است."
        ),
    }
    with open(OUTPUT_DIR / "combination_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n✓ دیتاست ترکیبی در {OUTPUT_DIR} ذخیره شد.")