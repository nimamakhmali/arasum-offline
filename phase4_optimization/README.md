# فاز ۴: بهینه‌سازی و کوانتیزاسیون آفلاین مدل AraBART

مدل: AraBART تنظیم‌شده روی XL-Sum عربی. وزن‌ها بدون تغییر و بدون آموزش مجدد؛ تنها تبدیل‌ها پس از آموزش (post-training) انجام شده‌اند.
Baseline: همان مدل FP32 با PyTorch روی CPU همین لپ‌تاپ (Intel i5-1235U، ۱۶GB RAM، بدون GPU).

## خروجی تحویلی
- بستهٔ آفلاین آمادهٔ استفاده: `package/arabic_summarizer_ct2_int8/` (۱۵۲MB). در git نیست و با `python scripts/s09_package.py ct2_int8 --force` دوباره ساخته می‌شود.
- گزارش نهایی: `reports/PHASE4_FINAL_REPORT.md`
- جدول و نمودارها: `reports/phase4_comparison.md`، `reports/*.csv`، `reports/phase4_plots.png`
- نتایج خام: `results/`، اجرای معکوس برای سنجش اثر ترتیب: `results_reverse_order/`، لاگ‌ها: `logs/`

## استفادهٔ سریع از بسته
    cd package/arabic_summarizer_ct2_int8
    python run_offline.py --selftest
    python run_offline.py --file article.txt              # MBR (پیش‌فرض)
    python run_offline.py --file article.txt --no-mbr     # فقط beam-8، سریع‌تر
    python run_offline.py --text "..." --threads 2 --cpus 0,2

استفاده از کد پایتون:

    import sys; sys.path.insert(0, "package/arabic_summarizer_ct2_int8")
    from run_offline import CT2Summarizer
    S = CT2Summarizer(threads=2, cpus="0,2")
    print(S.summarize("نص عربي ...", mbr=False))

نیازمندی: Python 3.12 و بسته‌های `requirements.txt` داخل پوشهٔ بسته. torch (CPU) هم لازم است، چون `summarizer.py` اصلی (MBR و پاک‌سازی ورودی) آن را import می‌کند. اینترنت لازم نیست.

## خلاصهٔ نتایج (اجرای اصلی: ۲۰۰ نمونه beam، ۴۰ نمونه MBR، batch=1، ۲ نخ pin‌شده)
| variant | دیسک MB | peak RSS MB | beam s | MBR s |
|---|---|---|---|---|
| torch_fp32 (baseline) | 557 | 1900 | 3.50 | 8.33 |
| ct2_int8 (پیشنهادی) | 147 | 1266 | 0.81 | 4.41 |
| torch_dynint8 | 298 | 2111 | 1.93 | 5.81 |
| ort_fp32 | 865 | 3298 | 5.50 | 14.18 |
| ort_int8 | 698 | 2903 | 3.75 | 12.91 |

- ضرایب سرعت ct2_int8 نسبت به baseline به ترتیب اجرا حساس‌اند: beam حدود ۲.۵ تا ۴.۳ برابر، MBR حدود ۱.۸ تا ۱.۹ برابر (جزئیات: بخش ۳ گزارش نهایی).
- کیفیت beam: افت قابل‌تشخیص نبود (ΔROUGE-1 برابر −0.0024، بازهٔ ۹۵٪ از −0.0091 تا +0.0042). کیفیت MBR با ۴۰ نمونه قابل‌قضاوت نیست.
- baseline روی این لپ‌تاپ هم زیر ۱۵ ثانیه است. هدف «۶۰ به ۱۵ ثانیه» در این اندازه‌گیری تکرار نشد.
- ONNX Runtime در این نصب با ۲ نخ از PyTorch کندتر است و حافظهٔ بیشتری می‌گیرد.
- GGUF: مبدل رسمی llama.cpp (commit `08c00f2b`) معماری MBart را پشتیبانی نمی‌کند (`logs/gguf_probe.log`).
- ROUGE مطلق (R1 ≈ 0.32، R2 ≈ 0.16، RL ≈ 0.28) زیر اهداف پروژه است و این مربوط به خود مدل است، نه کوانتیزاسیون. BERTScore (xlm-roberta-large) برای FP32 و CT2 INT8 اندازه‌گیری شد: raw F1 حدود 0.906 برای هر دو، بدون تفاوت قابل‌تشخیص در beam (جزئیات: بخش ۴-ب گزارش).

## بازتولید
    bash setup_env.sh                 # ساخت .venv
    source .venv/bin/activate
    bash run_all.sh                   # حدود ۳ ساعت؛ برق وصل و governor روی performance
تذکر: `run_all.sh` و حالت `quick` آن فقط از نظر سینتکس (`bash -n`) بررسی شده‌اند و اجرای کامل آن‌ها پس از بازنویسی انجام نشده است. مراحل اصلی هر کدام جداگانه در این فاز اجرا و تأیید شده‌اند.

## BERTScore (اختیاری، نیاز به اینترنت)

`scripts/s10_bertscore.py` خلاصه‌های ذخیره‌شدهٔ `results/result_torch_fp32.json` و `results/result_ct2_int8.json` را با `xlm-roberta-large` (روش سلول 12I فاز ۳، baseline نامرتبط) امتیاز می‌دهد و چیزی دوباره تولید نمی‌کند. چون حدود ۲.۲ گیگابایت مدل دانلود می‌کند، عمداً در `run_all.sh` نیست.

~~~bash
pip freeze | grep -iE '^(torch|transformers|numpy|tokenizers)==' > /tmp/constraints.txt
pip install bert_score -c /tmp/constraints.txt
python scripts/s10_bertscore.py
~~~

خروجی: `results/bertscore.json` و `reports/bertscore_phase4.md`. اجرای اول روی این لپ‌تاپ حدود ۲۴ دقیقه طول کشید (بیشتر دانلود و بارگذاری مدل). این زمان اندازه‌گیری تأخیر نیست.
