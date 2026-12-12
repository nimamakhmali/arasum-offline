# فاز ۴ روی لپ‌تاپ Ubuntu: پیاده‌سازی کامل

**این کدها هنوز اجرا نشده‌اند.** سه نقطه پرریسک دارند: export مدل mBART با Optimum، کوانتیزاسیون decoder ادغام‌شده (merged)، و اتصال ORT به مسیر نمونه‌گیری MBR. برای هر کدام fallback یا لاگ گذاشته‌ام. اگر خطا دیدید، نام اسکریپت و متن کامل خطا را بفرستید.

## ۱. چیزهایی که از فایل‌های شما فهمیدم و در طراحی اثر دارد

| یافته | اثر در طراحی |
|---|---|
| مدل از نوع `mbart` است (نه `bart`)، با ۶+۶ لایه و `d_model=768` | export با `MBartOnnxConfig` انجام می‌شود |
| حالت پیش‌فرض خروجی **MBR با نمونه‌گیری** است (۱۶ نمونه، T=0.8، top_p=0.9، سپس `mbr_select`) | هر دو حالت `beam` (همان `mbr=False`) و `mbr` جدا اندازه‌گیری می‌شوند. MBR روی CPU احتمالاً چند برابر کندتر از beam-8 تنهاست. |
| الگوریتم کامل در `summarizer.py` است، و `_gen_chunk` از `next(model.parameters()).device` استفاده می‌کند | مدل ORT پارامتر ندارد. با یک Adapter کوچک **همان توابع `generate_candidates` و `mbr_select` اصلی** روی ONNX هم اجرا می‌شوند و الگوریتم بازنویسی نمی‌شود. |
| ROUGE پروژه در `summarizer.py` تعریف شده (`tok_words` و `rouge_prf`) | گزارش مستقیم از همین توابع استفاده می‌کند. دیگر لازم نیست tokenizer حدسی بنویسیم. |
| CPU نسل ۱۲ اینتل معمولاً **هیبریدی** است (هسته P و E) | thread و pinning باید درست انتخاب شود. اسکریپت هسته‌های P را خودکار تشخیص می‌دهد و یک probe برای انتخاب بهترین سیاست دارد. |
| سخت‌افزار هدف همین لپ‌تاپ است | baseline واقعی «قبل از بهینه‌سازی» همان `torch_fp32` روی CPU شماست. عدد GPU فاز ۳ فقط مرجع است و با آن مقایسه نمی‌شود. |

## ۲. ساختار پوشه‌ها

```
arabart_project/
├── arabart_xlsum_final/              # مدل شما؛ دست‌نخورده و فقط‌خواندنی
└── phase4_optimization/
    ├── phase4_config.json
    ├── requirements.txt
    ├── setup_env.sh
    ├── run_all.sh
    ├── scripts/
    │   ├── common.py                 # تنظیمات، توپولوژی CPU، ابزارهای مشترک
    │   ├── worker.py                 # بنچمارک یک variant در فرایند جدا
    │   ├── s01_verify.py             # SHA-256، محیط، تست سلامت
    │   ├── s02_data.py               # داده XL-Sum و متن ~۱۰۰۰ کلمه‌ای
    │   ├── s03_export_onnx.py        # ONNX FP32
    │   ├── s04_quantize_onnx.py      # ONNX INT8 (سه پیکربندی)
    │   ├── s05_ct2.py                # CTranslate2 INT8 (اختیاری)
    │   ├── s06_bench.py              # بنچمارک همه variantها
    │   ├── s07_gguf_probe.sh         # آزمایش واقعی GGUF/llama.cpp با لاگ
    │   ├── s08_report.py             # جدول مقایسه، Gate، نمودار، گزارش md
    │   ├── s09_package.py            # بسته نهایی تحویلی
    │   └── summarizer_onnx.py        # کلاس inference برای مدل ONNX
    ├── data/  artifacts/  results/  reports/  logs/  third_party/   # خودکار ساخته می‌شوند
    └── .venv/
```

ابتدا مدل را قفل کنید:

```bash
mkdir -p ~/arabart_project/phase4_optimization/scripts
chmod -R a-w ~/arabart_project/arabart_xlsum_final
```

## ۳. فایل‌های ریشه

**`setup_env.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# یک‌بار (اگر نصب نیست):  sudo apt install -y python3-venv python3-dev build-essential cmake git
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python - <<'EOF'
import importlib.metadata as m
for p in ["torch","transformers","optimum","onnx","onnxruntime","ctranslate2","numpy","sentencepiece","tokenizers"]:
    try: print(f"{p:14s}", m.version(p))
    except Exception as e: print(f"{p:14s} MISSING", e)
EOF
```

**`requirements.txt`**

```
numpy<2
transformers==4.44.2
sentencepiece==0.2.0
onnx==1.16.2
onnxruntime==1.19.2
optimum[onnxruntime]==1.22.0
ctranslate2>=4.3,<5
psutil
pandas
matplotlib
tabulate
huggingface_hub
```

**`phase4_config.json`**

```json
{
  "model_dir": "../arabart_xlsum_final",
  "expected_sha256": "956018131b289cb471395e641327f8847a2f1b40130de129e1132e43a8044fec",
  "seed": 42,
  "split": "test",
  "xlsum_local_jsonl": null,
  "n_beam": 200,
  "n_mbr": 40,
  "warmup": 2,
  "long_words": 1000,
  "long_runs": 3,
  "thread_policy": "p_physical",
  "threads_fixed": null,
  "default_variants": ["torch_fp32", "torch_dynint8", "ort_fp32", "ort_int8", "ort_int8_pc", "ort_int8_pc_nolm", "ct2_int8"],
  "onnx_quant_variants": {
    "onnx_int8":          {"per_channel": false, "exclude_lm_head": false},
    "onnx_int8_pc":       {"per_channel": true,  "exclude_lm_head": false},
    "onnx_int8_pc_nolm":  {"per_channel": true,  "exclude_lm_head": true}
  },
  "gate_max_drop": 0.01,
  "bootstrap_n": 1000,
  "target_latency_s": 15.0,
  "baseline_requirement_s": 60.0,
  "drift_check": true
}
```

**`run_all.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
python scripts/s01_verify.py
python scripts/s02_data.py
python scripts/s03_export_onnx.py
python scripts/s04_quantize_onnx.py
python scripts/s05_ct2.py || echo "CT2 failed (optional stage)"
python scripts/s06_bench.py
python scripts/s08_report.py
bash scripts/s07_gguf_probe.sh || true
```

## ۴. `scripts/common.py`

```python
import hashlib, importlib.util, json, os, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.load(open(ROOT / "phase4_config.json", encoding="utf-8"))
MODEL_DIR = Path(os.environ.get("ARABART_MODEL_DIR", ROOT / CFG["model_dir"])).resolve()
QUICK = os.environ.get("PHASE4_QUICK") == "1"
ART = ROOT / "artifacts"
DATA_DIR = ROOT / "data"
LOGS = ROOT / "logs"
RES = ROOT / ("results_quick" if QUICK else "results")
REP = ROOT / ("reports_quick" if QUICK else "reports")
for _d in (ART, DATA_DIR, LOGS, RES, REP):
    _d.mkdir(parents=True, exist_ok=True)
DATA_FILE = DATA_DIR / "phase4_data.json"

BASE_FILES = ["tokenizer.json", "tokenizer_config.json", "sentencepiece.bpe.model",
              "special_tokens_map.json", "generation_config.json", "mbr_config.json"]


def sha256_file(p, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_summarizer(model_dir=None):
    """Import the model's own summarizer.py (authoritative algorithm + project ROUGE)."""
    d = Path(model_dir or MODEL_DIR)
    spec = importlib.util.spec_from_file_location("summarizer", d / "summarizer.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["summarizer"] = mod
    spec.loader.exec_module(mod)
    return mod


def _lscpu(args):
    r = subprocess.run(["lscpu"] + args, capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"})
    return r.stdout


def cpu_topology():
    """Detect P/E cores (hybrid Intel 12th gen). Returns CPU-id lists for several thread policies."""
    allowed = sorted(os.sched_getaffinity(0))
    rows = []
    try:
        for line in _lscpu(["-e=CPU,CORE,MAXMHZ"]).strip().splitlines()[1:]:
            p = line.split()
            if len(p) >= 2 and int(p[0]) in allowed:
                mhz = float(p[2]) if len(p) > 2 and re.match(r"^[\d.]+$", p[2]) else 0.0
                rows.append((int(p[0]), int(p[1]), mhz))
    except Exception:
        rows = []
    if not rows:
        rows = [(c, c, 0.0) for c in allowed]
    top = max(r[2] for r in rows)
    hybrid = top > 0 and any(r[2] < 0.9 * top for r in rows)
    p_rows = [r for r in rows if (not hybrid) or r[2] >= 0.9 * top]
    cores = {}
    for cpu, core, _ in p_rows:
        cores.setdefault(core, []).append(cpu)
    return {"allowed": allowed, "hybrid": hybrid,
            "p_physical": sorted(v[0] for v in cores.values()),
            "p_logical": sorted(c for v in cores.values() for c in v),
            "all_logical": allowed,
            "n_e_logical": len(rows) - len(p_rows)}


def pick_cpus(policy=None):
    policy = policy or CFG["thread_policy"]
    t = cpu_topology()
    if policy == "fixed":
        return t["all_logical"][: int(CFG["threads_fixed"])]
    return t[policy]


def cpu_info():
    txt = _lscpu([])
    info = {"model": None, "isa": {}}
    for l in txt.splitlines():
        if l.startswith("Model name"):
            info["model"] = l.split(":", 1)[1].strip()
        if l.startswith("Flags"):
            fl = l.split(":", 1)[1].split()
            info["isa"] = {k: (k in fl) for k in ["avx2", "fma", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8"]}
    try:
        info["governor"] = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except Exception:
        info["governor"] = None
    ac = None
    for p in Path("/sys/class/power_supply").glob("A*/online"):
        ac = p.read_text().strip() == "1"
    info["ac_power"] = ac
    info["topology"] = cpu_topology()
    return info


def run_logged(cmd, log, env=None, echo=None):
    tail = []
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            tail = (tail + [line])[-60:]
            if echo is None or echo(line):
                print(line.rstrip(), flush=True)
        p.wait()
    return p.returncode, "".join(tail)


def onnx_used_files(d):
    d = Path(d)
    enc, merged = d / "encoder_model.onnx", d / "decoder_model_merged.onnx"
    files = [enc, merged] if merged.exists() else [enc, d / "decoder_model.onnx", d / "decoder_with_past_model.onnx"]
    return [f for f in files if f.exists()]


def onnx_size_mb(d):
    return round(sum(f.stat().st_size for f in onnx_used_files(d)) / 1e6, 1)


def dir_size_mb(d):
    return round(sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file()) / 1e6, 1)


def run_worker(variant, tag=None, art_dir=None, n_beam=None, n_mbr=None, long_runs=None,
               cpus=None, parity=0, disk_mb=0.0):
    tag = tag or variant
    out = RES / f"result_{tag}.json"
    if out.exists():
        out.unlink()
    cpus = cpus or pick_cpus()
    cmd = [sys.executable, str(ROOT / "scripts" / "worker.py"),
           "--variant", variant, "--tag", tag, "--model_dir", str(MODEL_DIR), "--data", str(DATA_FILE),
           "--out", str(out), "--cpus", ",".join(map(str, cpus)),
           "--n_beam", str(CFG["n_beam"] if n_beam is None else n_beam),
           "--n_mbr", str(CFG["n_mbr"] if n_mbr is None else n_mbr),
           "--warmup", str(CFG["warmup"]),
           "--long_runs", str(CFG["long_runs"] if long_runs is None else long_runs),
           "--parity", str(parity), "--disk_mb", str(disk_mb)]
    if art_dir:
        cmd += ["--art_dir", str(art_dir)]
    rc, tail = run_logged(cmd, LOGS / f"worker_{tag}.log", echo=lambda l: l.startswith("["))
    if rc != 0 or not out.exists():
        print(tail)
        raise RuntimeError(f"worker '{tag}' failed; see logs/worker_{tag}.log")
    return json.load(open(out, encoding="utf-8"))
```

## ۵. `scripts/worker.py`

هر variant در یک فرایند جدا اجرا می‌شود تا Peak RSS آلوده نشود.

```python
import argparse, json, os, sys, time, resource, importlib.util, tempfile, platform
from pathlib import Path

ap = argparse.ArgumentParser()
for k in ("variant", "tag", "model_dir", "data", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--art_dir", default=None)
ap.add_argument("--cpus", default="")
ap.add_argument("--n_beam", type=int, default=0)
ap.add_argument("--n_mbr", type=int, default=0)
ap.add_argument("--warmup", type=int, default=2)
ap.add_argument("--long_runs", type=int, default=0)
ap.add_argument("--parity", type=int, default=0)
ap.add_argument("--disk_mb", type=float, default=0.0)
a = ap.parse_args()

cpus = [int(x) for x in a.cpus.split(",") if x]
if cpus:
    os.sched_setaffinity(0, set(cpus))
threads = len(cpus) if cpus else (os.cpu_count() or 1)
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = str(threads)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np, psutil, torch
torch.set_num_threads(threads)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass
from transformers import AutoTokenizer


def rss_mb(): return psutil.Process().memory_info().rss / 1e6
def peak_mb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0   # Linux: KB


spec = importlib.util.spec_from_file_location("summarizer", os.path.join(a.model_dir, "summarizer.py"))
S = importlib.util.module_from_spec(spec); sys.modules["summarizer"] = S; spec.loader.exec_module(S)
cfg = json.load(open(os.path.join(a.model_dir, "mbr_config.json"), encoding="utf-8"))
decode, MBR_MODE, max_src = cfg["decode"], cfg["mbr_mode"], int(cfg["max_source_length"])
m = cfg.get("mbr", {})
if (m.get("n_beam"), m.get("n_sample"), m.get("temperature"), m.get("top_p")) != (8, 16, 0.8, 0.9):
    print("[warn] mbr_config differs from the defaults hard-wired in summarizer.generate_candidates", flush=True)

data = json.load(open(a.data, encoding="utf-8"))
samples = data["samples"]


class Adapter:
    """summarizer._gen_chunk calls next(model.parameters()).device; ORT models have no parameters()."""
    def __init__(self, m): self.m = m
    def parameters(self): return iter([torch.zeros(1)])
    def generate(self, *args, **kw): return self.m.generate(*args, **kw)


v = a.variant
t_load0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained(a.model_dir)
model_obj, ct2, disk_mb = None, None, a.disk_mb
if v in ("torch_fp32", "torch_dynint8"):
    from transformers import AutoModelForSeq2SeqLM
    mdl = AutoModelForSeq2SeqLM.from_pretrained(a.model_dir, torch_dtype=torch.float32).eval()
    if v == "torch_dynint8":
        mdl = torch.ao.quantization.quantize_dynamic(mdl, {torch.nn.Linear}, dtype=torch.qint8)
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            tmp = f.name
        torch.save(mdl.state_dict(), tmp); disk_mb = os.path.getsize(tmp) / 1e6; os.unlink(tmp)
    else:
        disk_mb = os.path.getsize(os.path.join(a.model_dir, "model.safetensors")) / 1e6
    model_obj = mdl
elif v.startswith("ort_"):
    import onnxruntime as ort
    from optimum.onnxruntime import ORTModelForSeq2SeqLM
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    model_obj = Adapter(ORTModelForSeq2SeqLM.from_pretrained(a.art_dir, provider="CPUExecutionProvider",
                                                             session_options=so))
elif v.startswith("ct2_"):
    import ctranslate2
    ct2 = ctranslate2.Translator(a.art_dir, device="cpu", compute_type="default",
                                 inter_threads=1, intra_threads=threads)
else:
    raise SystemExit("unknown variant " + v)
load_s = time.perf_counter() - t_load0
rss_load = rss_mb()
print(f"[{a.tag}] loaded in {load_s:.2f}s | RSS {rss_load:.0f} MB | threads={threads} cpus={cpus}", flush=True)


def ct2_candidates(text, mode):
    ids = tok(S._clean_in(text), max_length=max_src, truncation=True)["input_ids"]
    src = tok.convert_ids_to_tokens(ids)
    ctranslate2.set_random_seed(0)
    base = dict(max_decoding_length=decode.get("max_length", 128), min_decoding_length=decode.get("min_length", 0),
                no_repeat_ngram_size=decode.get("no_repeat_ngram_size", 0))
    if mode == "single":
        r = ct2.translate_batch([src], beam_size=int(decode.get("num_beams", 4)), num_hypotheses=1,
                                length_penalty=decode.get("length_penalty", 1.0), **base)
    else:   # sample: 16 samples, T=0.8, top_p=0.9 (as in summarizer._mode_plan)
        r = ct2.translate_batch([src], beam_size=1, num_hypotheses=16, sampling_topk=0,
                                sampling_topp=0.9, sampling_temperature=0.8, **base)
    return [tok.decode(tok.convert_tokens_to_ids(h), skip_special_tokens=True,
                       clean_up_tokenization_spaces=True).strip() for h in r[0].hypotheses]


def gen(text, mode):
    """returns (prediction, total_seconds, mbr_select_seconds). Mirrors summarizer.summarize_batch exactly."""
    t0 = time.perf_counter()
    if ct2 is not None:
        c = ct2_candidates(text, mode)
    elif mode == "single":
        c = S.generate_candidates(model_obj, tok, [text], decode, "single", batch_size=8, max_src=max_src,
                                  seed=0, use_amp=False)[0]
    else:
        c = S.generate_candidates(model_obj, tok, [text], decode, mode, batch_size=max(1, 8 // 4),
                                  max_src=max_src, seed=0, use_amp=False)[0]
    t1 = time.perf_counter()
    if mode == "single":
        return c[0], t1 - t0, 0.0
    k = S.mbr_select(c)
    t2 = time.perf_counter()
    return c[k], t2 - t0, t2 - t1


def n_tok(text):
    return len(tok(text, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])


def measure(key, n):
    if n <= 0:
        return []
    mode = "single" if key == "beam" else MBR_MODE
    for s in samples[: a.warmup]:
        gen(s["text"], mode)
    recs = []
    for i, s in enumerate(samples[:n]):
        pred, tot, tsel = gen(s["text"], mode)
        recs.append({"id": s["id"], "in_words": len(s["text"].split()), "in_tokens": n_tok(s["text"]),
                     "out_words": len(pred.split()), "lat": tot, "sel": tsel, "pred": pred})
        if (i + 1) % 10 == 0 or i + 1 == n:
            print(f"[{a.tag}:{key}] {i+1}/{n} mean latency {np.mean([r['lat'] for r in recs]):.2f}s", flush=True)
    return recs


def stat(recs):
    if not recs:
        return None
    x = np.array([r["lat"] for r in recs])
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
            "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "min": float(x.min()), "max": float(x.max()),
            "p95": float(np.percentile(x, 95)), "sel_ms_mean": float(np.mean([r["sel"] for r in recs]) * 1000)}


modes = {"beam": measure("beam", a.n_beam), "mbr": measure("mbr", a.n_mbr)}

long_info = None
if a.long_runs > 0:
    lt = data["long_text"]
    ntok = n_tok(lt)
    long_info = {"words": len(lt.split()), "tokens": ntok, "max_src": max_src, "truncated": ntok > max_src}
    for key, mode in (("beam", "single"), ("mbr", MBR_MODE)):
        if key == "mbr" and a.n_mbr <= 0:
            continue
        gen(lt, mode)    # untimed warm-up for this shape
        runs = []
        for _ in range(a.long_runs):
            pred, tot, tsel = gen(lt, mode)
            runs.append({"lat": tot, "sel": tsel, "out_words": len(pred.split())})
        long_info[key] = {"lat_mean": float(np.mean([r["lat"] for r in runs])), "runs": runs}
        print(f"[{a.tag}:long-{key}] {long_info[key]['lat_mean']:.2f}s ({ntok} tokens, truncated={ntok > max_src})", flush=True)

peak = peak_mb()   # measured BEFORE the parity check, which loads a second model copy

parity = None
if a.parity and v == "torch_fp32":
    try:
        SM = S.ArabicSummarizer(a.model_dir, device="cpu")
        by_id = {s["id"]: s["text"] for s in samples}
        parity = {}
        for key, flag in (("beam", False), ("mbr", True)):
            recs = modes[key][: a.parity]
            same = sum(int(SM.summarize(by_id[r["id"]], mbr=flag).strip() == r["pred"]) for r in recs)
            parity[key] = {"n": len(recs), "exact_match_vs_ArabicSummarizer": same / max(len(recs), 1)}
        print(f"[{a.tag}] parity vs ArabicSummarizer: {parity}", flush=True)
    except Exception as e:
        parity = {"error": repr(e)[:400]}

import importlib.metadata as md
def ver(p):
    try: return md.version(p)
    except Exception: return None

res = {"variant": v, "tag": a.tag, "threads": threads, "cpus": cpus, "load_s": load_s,
       "rss_after_load_mb": rss_load, "peak_rss_mb": peak, "disk_mb": disk_mb,
       "stats": {k: stat(r) for k, r in modes.items()}, "modes": modes, "long": long_info, "parity": parity,
       "versions": {p: ver(p) for p in ["torch", "transformers", "onnxruntime", "optimum", "ctranslate2"]},
       "python": platform.python_version()}
json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
print(f"[{a.tag}] DONE | peak RSS {peak:.0f} MB | disk {disk_mb:.0f} MB", flush=True)
```

## ۶. `scripts/s01_verify.py`

```python
import time, json, platform
from common import *
import torch, transformers

req = ["config.json", "model.safetensors", "generation_config.json", "mbr_config.json", "summarizer.py",
       "tokenizer.json", "tokenizer_config.json", "sentencepiece.bpe.model", "special_tokens_map.json"]
print("MODEL_DIR:", MODEL_DIR)
ok = True
for f in req + ["final_report.json", "README.md"]:
    p = MODEL_DIR / f
    print(f"  {f:28s} {'OK ' if p.exists() else 'MISSING'} {p.stat().st_size/1e6 if p.exists() else 0:10.2f} MB")
    ok &= p.exists() or f in ("final_report.json", "README.md")
if not ok:
    sys.exit("required model files are missing")

sha = sha256_file(MODEL_DIR / "model.safetensors")
print("\nSHA-256 :", sha, "\nexpected:", CFG["expected_sha256"])
print("STATUS  :", "MATCH" if sha == CFG["expected_sha256"] else "MISMATCH  <-- not the recorded final model!")

info = cpu_info()
print("\nCPU:", info["model"]); print("ISA:", info["isa"])
print("governor:", info["governor"], "| on AC power:", info["ac_power"])
print("topology:", info["topology"])
print("chosen CPUs for policy '%s':" % CFG["thread_policy"], pick_cpus())
if info["governor"] not in (None, "performance"):
    print("TIP: sudo cpupower frequency-set -g performance   (more stable timings)")
if info["ac_power"] is False:
    print("WARNING: laptop on battery; plug in before benchmarking.")

S = load_summarizer()
SM = S.ArabicSummarizer(str(MODEL_DIR), device="cpu")
text = ("أعلنت وزارة الموارد المائية اليوم عن إطلاق مشروع وطني جديد يهدف إلى ترشيد استهلاك المياه وتحسين كفاءة شبكات التوزيع "
        "في عدد من المدن الكبرى. وقال الوزير خلال مؤتمر صحفي إن المشروع يمتد على خمس سنوات وتبلغ كلفته نحو ثلاثمئة مليون دولار، "
        "وسيموَّل بمساهمة من الحكومة وبقروض ميسّرة من مؤسسات دولية. وأوضح أن المرحلة الأولى تشمل استبدال الأنابيب القديمة "
        "التي تتسبب في فقدان ما يقارب ثلاثين في المئة من المياه المنقولة، وتركيب عدادات ذكية في المنازل والمنشآت الصناعية.")
for flag in (False, True):
    t = time.perf_counter(); out = SM.summarize(text, mbr=flag); dt = time.perf_counter() - t
    print(f"\n[mbr={flag}] {dt:.2f}s ->", out)

json.dump({"cpu": info, "sha256": sha, "sha_match": sha == CFG["expected_sha256"],
           "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
           "platform": platform.platform()}, open(RES / "env_info.json", "w"), indent=2)
print("\nOK -> results/env_info.json")
```

## ۷. `scripts/s02_data.py`

```python
import tarfile, urllib.request, random
import numpy as np
from common import *

def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def get_rows(split):
    names = {"test": ["test"], "validation": ["validation", "val"]}[split]
    cands = []
    if CFG.get("xlsum_local_jsonl"):
        cands.append(Path(CFG["xlsum_local_jsonl"]).expanduser())
    for n in names:
        cands += [DATA_DIR / f"{n}.jsonl", DATA_DIR / f"arabic_{n}.jsonl"]
    for p in cands:
        if p.exists():
            return read_jsonl(p), str(p)
    url = "https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/main/data/arabic_XLSum_v2.0.tar.bz2"
    tarp = DATA_DIR / "arabic_XLSum_v2.0.tar.bz2"
    try:
        if not tarp.exists():
            print("downloading", url); urllib.request.urlretrieve(url, tarp)
        with tarfile.open(tarp, "r:bz2") as tf:
            for m in tf.getmembers():
                if any(m.name.endswith(f"_{n}.jsonl") for n in names):
                    txt = tf.extractfile(m).read().decode("utf-8")
                    (DATA_DIR / f"{split}.jsonl").write_text(txt, encoding="utf-8")
                    return [json.loads(l) for l in txt.splitlines() if l.strip()], f"{url} :: {m.name}"
    except Exception as e:
        print("tar download failed:", repr(e)[:200])
    from datasets import load_dataset
    ds = load_dataset("csebuetnlp/xlsum", "arabic", split=split, trust_remote_code=True)
    return [dict(r) for r in ds], "HF datasets"

rows, src = get_rows(CFG["split"])
rows = [r for r in rows if str(r.get("text", "")).strip() and str(r.get("summary", "")).strip()]
print("source:", src, "| rows:", len(rows), "(full XL-Sum Arabic test has 4689)")

rng = np.random.RandomState(CFG["seed"])
n = min(max(CFG["n_beam"], CFG["n_mbr"]), len(rows))
idx = rng.choice(len(rows), n, replace=False)        # random order: any prefix is also a random subset
samples = [{"id": int(i), "text": str(rows[i]["text"]), "ref": str(rows[i]["summary"])} for i in idx]

def build_long(texts, target, seed=0):
    wc = [len(t.split()) for t in texts]
    near = [i for i, w in enumerate(wc) if abs(w - target) <= 0.10 * target]
    if near:
        i = min(near, key=lambda j: abs(wc[j] - target))
        return texts[i], f"single real article ({wc[i]} words)"
    order = list(range(len(texts))); random.Random(seed).shuffle(order)
    parts, tot = [], 0
    for i in order:
        parts.append(texts[i]); tot += wc[i]
        if tot >= target: break
    t = "\n\n".join(parts)
    ms = list(re.finditer(r"\S+", t))
    return (t[: ms[target - 1].end()] if len(ms) > target else t), f"{len(parts)} real articles concatenated, cut to {target} words"

long_text, comp = build_long([str(r["text"]) for r in rows], CFG["long_words"], CFG["seed"])
print("long text:", len(long_text.split()), "words |", comp)
json.dump({"samples": samples, "long_text": long_text, "long_comp": comp, "source": src},
          open(DATA_FILE, "w", encoding="utf-8"), ensure_ascii=False)
print("saved", DATA_FILE, "| samples:", len(samples))
```

## ۸. `scripts/s03_export_onnx.py`

```python
import shutil
from common import *

OUT = ART / "onnx_fp32"
if OUT.exists() and onnx_used_files(OUT) and "--force" not in sys.argv:
    print("onnx_fp32 already exists (use --force to redo)"); sys.exit(0)

cli = str(Path(sys.executable).parent / "optimum-cli")
attempts = [("default", []), ("atol 1e-3", ["--atol", "1e-3"]), ("atol 1e-2", ["--atol", "1e-2"]),
            ("no-post-process (no merged decoder)", ["--no-post-process"])]
done = False
for name, extra in attempts:
    shutil.rmtree(OUT, ignore_errors=True)
    cmd = [cli, "export", "onnx", "--model", str(MODEL_DIR), "--task", "text2text-generation-with-past"] + extra + [str(OUT)]
    print(f"\n=== export attempt: {name} ===")
    rc, tail = run_logged(cmd, LOGS / "export_onnx.log")
    if rc == 0 and onnx_used_files(OUT):
        done = True; print("export OK with:", name); break
    print("failed:\n", tail[-1500:])
if not done:
    sys.exit("ONNX export failed in all attempts; send logs/export_onnx.log")

for f in BASE_FILES:
    if (MODEL_DIR / f).exists():
        shutil.copy2(MODEL_DIR / f, OUT / f)        # tokenizer + original generation/mbr configs
for f in sorted(OUT.iterdir()):
    print(f"  {f.name:40s} {f.stat().st_size/1e6:10.2f} MB")
print("ONNX FP32 used files (MB):", onnx_size_mb(OUT), [f.name for f in onnx_used_files(OUT)])
```

## ۹. `scripts/s04_quantize_onnx.py`

```python
import shutil
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
from common import *

SRC = ART / "onnx_fp32"
VOCAB = json.load(open(MODEL_DIR / "config.json"))["vocab_size"]

def walk(g):
    yield g
    for n in g.node:
        for at in n.attribute:
            if at.type == onnx.AttributeProto.GRAPH:
                yield from walk(at.g)
            elif at.type == onnx.AttributeProto.GRAPHS:
                for sg in at.graphs:
                    yield from walk(sg)

def op_counts(path):
    m = onnx.load(str(path), load_external_data=False)
    c = {}
    for g in walk(m.graph):
        for n in g.node:
            c[n.op_type] = c.get(n.op_type, 0) + 1
    return c

def lm_head_nodes(path):
    """MatMul nodes whose weight has a vocab-sized dimension (tied lm_head)."""
    m = onnx.load(str(path), load_external_data=False)
    gs = list(walk(m.graph))
    shape = {i.name: list(i.dims) for g in gs for i in g.initializer}
    trans = {n.output[0]: n.input[0] for g in gs for n in g.node if n.op_type == "Transpose"}
    names = []
    for g in gs:
        for n in g.node:
            if n.op_type == "MatMul" and any(VOCAB in shape.get(x, []) or VOCAB in shape.get(trans.get(x, ""), [])
                                             for x in n.input):
                names.append(n.name)
    return names

if not onnx_used_files(SRC):
    sys.exit("run s03_export_onnx.py first")

for name, spec in CFG["onnx_quant_variants"].items():
    dst = ART / name
    shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True)
    print(f"\n=== {name}: per_channel={spec['per_channel']} exclude_lm_head={spec['exclude_lm_head']} ===")
    for f in onnx_used_files(SRC):
        excl = lm_head_nodes(f) if spec["exclude_lm_head"] else []
        if spec["exclude_lm_head"]:
            print(f"  {f.name}: lm_head MatMul nodes excluded = {len(excl)}" +
                  ("   (WARNING: none found; variant equals plain per-channel)" if not excl and "decoder" in f.name else ""))
        quantize_dynamic(str(f), str(dst / f.name), op_types_to_quantize=["MatMul"], per_channel=spec["per_channel"],
                         weight_type=QuantType.QInt8, nodes_to_exclude=excl,
                         extra_options={"MatMulConstBOnly": True})
        b, q = op_counts(f), op_counts(dst / f.name)
        print(f"  {f.name}: {f.stat().st_size/1e6:.1f} MB -> {(dst/f.name).stat().st_size/1e6:.1f} MB | "
              f"MatMul {b.get('MatMul',0)} -> {q.get('MatMul',0)} | MatMulInteger {q.get('MatMulInteger',0)}")
        if q.get("MatMulInteger", 0) == 0:
            print("  WARNING: no MatMulInteger produced; quantization had no effect")
    for o in SRC.iterdir():
        if o.is_file() and o.suffix != ".onnx" and not o.name.endswith(".onnx_data"):
            shutil.copy2(o, dst / o.name)
    print(f"  total used .onnx MB: {onnx_size_mb(dst)}")
```

## ۱۰. `scripts/s05_ct2.py` (اختیاری)

```python
from common import *
cli = str(Path(sys.executable).parent / "ct2-transformers-converter")
out = ART / "ct2_int8"
rc, tail = run_logged([cli, "--model", str(MODEL_DIR), "--output_dir", str(out), "--quantization", "int8", "--force"],
                      LOGS / "ct2_convert.log", echo=lambda l: True)
if rc != 0:
    print(tail); sys.exit("CTranslate2 conversion failed (see logs/ct2_convert.log)")
for f in sorted(out.iterdir()):
    print(f"  {f.name:30s} {f.stat().st_size/1e6:10.2f} MB")
```

## ۱۱. `scripts/s06_bench.py`

```python
import sys, os, argparse
if "--quick" in sys.argv:
    os.environ["PHASE4_QUICK"] = "1"
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--variants", default=None)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--force", action="store_true")
ap.add_argument("--probe-threads", action="store_true")
args = ap.parse_args()

ART_OF = {"ort_fp32": "onnx_fp32", "ort_int8": "onnx_int8", "ort_int8_pc": "onnx_int8_pc",
          "ort_int8_pc_nolm": "onnx_int8_pc_nolm", "ct2_int8": "ct2_int8"}
q = dict(n_beam=10, n_mbr=3, long_runs=1) if args.quick else {}

if args.probe_threads:
    t = cpu_topology(); print("topology:", t)
    seen, rows = set(), []
    for pol in ("p_physical", "p_logical", "all_logical"):
        cpus = t[pol]
        if tuple(cpus) in seen: continue
        seen.add(tuple(cpus))
        r = run_worker("torch_fp32", tag=f"probe_{pol}", cpus=cpus, n_beam=6, n_mbr=0, long_runs=0)
        rows.append((pol, len(cpus), r["stats"]["beam"]["mean"]))
        (RES / f"result_probe_{pol}.json").unlink(missing_ok=True)
    print("\npolicy        threads  mean latency (beam-8, bs=1)")
    for pol, n, m in rows:
        print(f"{pol:12s}  {n:5d}    {m:.3f}s")
    best = min(rows, key=lambda x: x[2])
    print(f"\nBest: {best[0]}  -> set \"thread_policy\": \"{best[0]}\" in phase4_config.json")
    sys.exit(0)

variants = args.variants.split(",") if args.variants else CFG["default_variants"]
cpus = pick_cpus()
print("threads/CPUs:", len(cpus), cpus, "| quick:", QUICK)
for v in variants:
    art = ART / ART_OF[v] if v in ART_OF else None
    if art is not None and not art.exists():
        print(f"skip {v}: {art} not found"); continue
    if (RES / f"result_{v}.json").exists() and not args.force:
        print(f"skip {v}: result exists (use --force)"); continue
    disk = 0.0
    if v.startswith("ort_"): disk = onnx_size_mb(art)
    elif v.startswith("ct2_"): disk = dir_size_mb(art)
    print(f"\n######## {v} ########")
    run_worker(v, art_dir=art, cpus=cpus, parity=(3 if QUICK else 5) if v == "torch_fp32" else 0, disk_mb=disk, **q)

if CFG["drift_check"] and "torch_fp32" in variants:
    print("\n######## drift check: torch_fp32 again (thermal/background-load detector) ########")
    run_worker("torch_fp32", tag="torch_fp32_recheck", cpus=cpus, n_beam=10 if QUICK else 20, n_mbr=0, long_runs=0)
print("\nbenchmark finished -> python scripts/s08_report.py" + (" --quick" if QUICK else ""))
```

## ۱۲. `scripts/s07_gguf_probe.sh`

```bash
#!/usr/bin/env bash
# Honest probe: does llama.cpp support BART/mBART (encoder-decoder)? Everything is logged.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${ARABART_MODEL_DIR:-$ROOT/../arabart_xlsum_final}"
OUT="$ROOT/artifacts/gguf"; LOG="$ROOT/logs/gguf_probe.log"; REPORT="$ROOT/results/gguf_probe.txt"
mkdir -p "$OUT" "$ROOT/third_party" "$ROOT/results"; : > "$LOG"; : > "$REPORT"
cd "$ROOT/third_party"
[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp.git >>"$LOG" 2>&1
cd llama.cpp
{
  echo "date: $(date -Is)"
  echo "llama.cpp commit: $(git rev-parse HEAD)"
  echo "--- convert_hf_to_gguf.py: lines mentioning bart/t5 ---"
  grep -n -i -E "bart|T5ForConditional|T5Model" convert_hf_to_gguf.py | head -n 40
  echo "--- src/llama-arch.cpp: lines mentioning bart/t5 ---"
  grep -n -i -E "bart|\"t5" src/llama-arch.cpp 2>/dev/null | head -n 20
} | tee -a "$REPORT"

python3 -m venv "$ROOT/.venv-gguf"
# shellcheck disable=SC1091
source "$ROOT/.venv-gguf/bin/activate"
pip install -q -U pip >>"$LOG" 2>&1
pip install -q -r requirements/requirements-convert_hf_to_gguf.txt --extra-index-url https://download.pytorch.org/whl/cpu >>"$LOG" 2>&1

python convert_hf_to_gguf.py "$MODEL" --outfile "$OUT/arabart-f16.gguf" --outtype f16 >>"$LOG" 2>&1
RC=$?
{
  echo "--- conversion attempt (MBartForConditionalGeneration -> GGUF f16) ---"
  echo "exit code: $RC"
  tail -n 15 "$LOG"
  if [ $RC -eq 0 ]; then
    echo "RESULT: conversion SUCCEEDED -> $OUT/arabart-f16.gguf. Next: build llama.cpp and test inference (send me this log)."
  else
    echo "RESULT: conversion FAILED/NOT SUPPORTED. Document this log in the report; use ONNX Runtime / CTranslate2 as offline engines."
  fi
} | tee -a "$REPORT"
deactivate
```

## ۱۳. `scripts/s08_report.py`

```python
import sys, os
if "--quick" in sys.argv:
    os.environ["PHASE4_QUICK"] = "1"
from common import *
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "torch_fp32"
S = load_summarizer()
REFS = {x["id"]: x["ref"] for x in json.load(open(DATA_FILE, encoding="utf-8"))["samples"]}

R = {}
for f in sorted(RES.glob("result_*.json")):
    tag = f.stem[len("result_"):]
    if tag.startswith("probe_") or tag.endswith("_recheck"):
        continue
    R[tag] = json.load(open(f, encoding="utf-8"))
if BASE not in R:
    sys.exit("baseline result_torch_fp32.json missing")
order = [BASE] + [t for t in R if t != BASE]

def f3(pred, ref):   # project ROUGE (summarizer.py): normalized word tokens, F1
    s = S.rouge_prf(S.tok_words(pred), S.tok_words(ref))
    return [s["r1"][2], s["r2"][2], s["rl"][2]]

def preds(tag, mode):
    return {r["id"]: r["pred"] for r in R[tag]["modes"].get(mode, [])}

def boot(x, n, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(x), (n, len(x)))
    mu = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(mu, 2.5)), float(np.percentile(mu, 97.5))

def g(d, *ks):
    for k in ks:
        if d is None: return None
        d = d.get(k) if isinstance(d, dict) else None
    return d

def r3(x): return None if x is None else round(x, 3)

NB = CFG["bootstrap_n"]; GATE = CFG["gate_max_drop"]; TARGET = CFG["target_latency_s"]
b_lat = lambda t, m: g(R[t], "stats", m, "mean")

res_rows, lat_rows, q_rows, tgt_rows = [], [], [], []
gate_beam, long_mbr = {}, {}
for t in order:
    d = R[t]
    res_rows.append({"variant": t, "disk_MB": round(d["disk_mb"]), "load_s": r3(d["load_s"]),
                     "RSS_after_load_MB": round(d["rss_after_load_mb"]), "peak_RSS_MB": round(d["peak_rss_mb"]),
                     "peak_vs_base": r3(d["peak_rss_mb"] / R[BASE]["peak_rss_mb"])})
    lb, lm = g(d, "long", "beam", "lat_mean"), g(d, "long", "mbr", "lat_mean")
    long_mbr[t] = lm
    lat_rows.append({"variant": t, "beam_mean_s": r3(b_lat(t, "beam")), "beam_p95_s": r3(g(d, "stats", "beam", "p95")),
                     "beam_max_s": r3(g(d, "stats", "beam", "max")),
                     "mbr_mean_s": r3(b_lat(t, "mbr")), "mbr_p95_s": r3(g(d, "stats", "mbr", "p95")),
                     "mbr_select_ms": r3(g(d, "stats", "mbr", "sel_ms_mean")),
                     "long_beam_s": r3(lb), "long_mbr_s": r3(lm),
                     "speedup_beam": r3(b_lat(BASE, "beam") / b_lat(t, "beam")) if b_lat(t, "beam") else None,
                     "speedup_mbr": r3(b_lat(BASE, "mbr") / b_lat(t, "mbr")) if b_lat(t, "mbr") else None})
    tgt_rows.append({"variant": t, f"long_beam<{TARGET:.0f}s": None if lb is None else lb < TARGET,
                     f"long_mbr<{TARGET:.0f}s": None if lm is None else lm < TARGET,
                     f"mbr_p95<{TARGET:.0f}s": None if g(d, "stats", "mbr", "p95") is None else g(d, "stats", "mbr", "p95") < TARGET,
                     f"baseline<{CFG['baseline_requirement_s']:.0f}s": None if lm is None else lm < CFG["baseline_requirement_s"]})

    row = {"variant": t}
    for mode in ("beam", "mbr"):
        pb, pt = preds(BASE, mode), preds(t, mode)
        ids = [i for i in pb if i in pt]
        if not ids:
            continue
        A = np.array([f3(pt[i], REFS[i]) for i in ids])
        row.update({f"{mode}_n": len(ids), f"{mode}_R1": round(A[:, 0].mean(), 4), f"{mode}_R2": round(A[:, 1].mean(), 4),
                    f"{mode}_RL": round(A[:, 2].mean(), 4)})
        if t != BASE:
            B = np.array([f3(pb[i], REFS[i]) for i in ids]); D = A - B
            c1, cl = boot(D[:, 0], NB), boot(D[:, 2], NB)
            row[f"{mode}_dR1[CI95]"] = f"{c1[0]:+.4f} [{c1[1]:+.4f},{c1[2]:+.4f}]"
            row[f"{mode}_dRL[CI95]"] = f"{cl[0]:+.4f} [{cl[1]:+.4f},{cl[2]:+.4f}]"
            passed = c1[1] >= -GATE and cl[1] >= -GATE
            row[f"{mode}_gate"] = ("PASS" if passed else "FAIL") + ("" if mode == "beam" else " (small n: informational)")
            row[f"{mode}_exact_same"] = round(float(np.mean([pt[i] == pb[i] for i in ids])), 3)
            if mode == "beam":
                gate_beam[t] = "PASS" if passed else "FAIL"
    q_rows.append(row)

df_res, df_lat, df_q, df_tgt = map(pd.DataFrame, (res_rows, lat_rows, q_rows, tgt_rows))
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
env = json.load(open(RES / "env_info.json")) if (RES / "env_info.json").exists() else (
    json.load(open(ROOT / "results" / "env_info.json")) if (ROOT / "results" / "env_info.json").exists() else {})
b = R[BASE]
print("\n== Resources =="); print(df_res.to_string(index=False))
print("\n== Latency (batch=1, seconds) =="); print(df_lat.to_string(index=False))
print("\n== Quality (project ROUGE, F1; paired deltas vs", BASE, ") =="); print(df_q.to_string(index=False))
print(f"\n== Target check (<{TARGET:.0f}s) =="); print(df_tgt.to_string(index=False))

drift = RES / "result_torch_fp32_recheck.json"
drift_txt = ""
if drift.exists():
    dr = json.load(open(drift))["stats"]["beam"]["mean"] / b["stats"]["beam"]["mean"]
    drift_txt = f"Drift check: torch_fp32 re-run / first run beam latency = {dr:.2f}x " + \
                ("(OK)" if 0.9 <= dr <= 1.1 else "(WARNING: >10% drift; timings may be unreliable (thermal throttling or background load))")
    print("\n" + drift_txt)

cands = [t for t in order if t != BASE and gate_beam.get(t) == "PASS" and long_mbr.get(t) is not None]
rec = min(cands, key=lambda t: long_mbr[t]) if cands else None
rec_txt = (f"Recommended: {rec} (fastest ~{CFG['long_words']}-word MBR latency among variants that pass the beam quality gate)."
           if rec else "No quantized variant passed the quality gate; see the table and the fallback options.")
print("\n" + rec_txt)

for name, df in (("resources", df_res), ("latency", df_lat), ("quality", df_q), ("targets", df_tgt)):
    df.to_csv(REP / f"phase4_{name}.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
x = np.arange(len(order))
ax[0].bar(x - 0.2, [b_lat(t, "beam") or 0 for t in order], 0.4, label="beam-8")
ax[0].bar(x + 0.2, [b_lat(t, "mbr") or 0 for t in order], 0.4, label="MBR")
ax[0].set_title("Mean latency per sample (s, bs=1)"); ax[0].legend()
ax[1].bar(x, [R[t]["peak_rss_mb"] for t in order]); ax[1].set_title("Peak RSS (MB)")
ax[2].bar(x, [R[t]["disk_mb"] for t in order]); ax[2].set_title("Model size on disk (MB)")
for a_ in ax:
    a_.set_xticks(x); a_.set_xticklabels(order, rotation=35, ha="right")
fig.tight_layout(); fig.savefig(REP / "phase4_plots.png", dpi=150)

lg = b.get("long") or {}
md = ["# BitForge: Phase 4 optimization report (auto-generated)\n",
      f"CPU: {g(env, 'cpu', 'model')} | threads used: {b['threads']} (CPUs {b['cpus']}) | governor: {g(env, 'cpu', 'governor')} | AC: {g(env, 'cpu', 'ac_power')}",
      f"Versions: {b['versions']} | python {b['python']}",
      f"Model SHA-256 match: {env.get('sha_match')}",
      f"Samples: beam N={g(b, 'stats', 'beam', 'n')}, MBR N={g(b, 'stats', 'mbr', 'n')} (random XL-Sum Arabic test samples, seed {CFG['seed']}); "
      f"long text {lg.get('words')} words = {lg.get('tokens')} tokens, max source {lg.get('max_src')}, truncated={lg.get('truncated')}",
      "\n**Baseline = the original FP32 model on this CPU (not the GPU numbers of phase 3).** ROUGE = the project's own implementation (`summarizer.py`, normalized word tokens, F1). "
      "Quality gate: lower 95% bootstrap bound of the paired delta (R1 and RL) >= -%.3f. The MBR quality comparison uses few samples and is informational.\n" % GATE,
      "## Resources\n", df_res.to_markdown(index=False), "\n## Latency\n", df_lat.to_markdown(index=False),
      "\n## Quality\n", df_q.to_markdown(index=False), f"\n## Target check (<{TARGET:.0f}s)\n", df_tgt.to_markdown(index=False),
      "\n" + drift_txt, "\n" + rec_txt,
      "\n## Caveats\n- Measured on the author's laptop CPU (the stated target hardware), not on a different machine.\n"
      "- Results are one run on a laptop; the drift check above indicates timing stability.\n"
      "- Quantization noise changes sampling paths, so MBR outputs differ at the text level even when quality is equal.\n"
      "- Hallucination/faithfulness and out-of-domain quality were not evaluated.\n",
      f"\nGGUF/llama.cpp probe: see results/gguf_probe.txt\n"]
(REP / "phase4_comparison.md").write_text("\n".join(md), encoding="utf-8")
print("\nsaved:", REP / "phase4_comparison.md")
```

## ۱۴. `scripts/summarizer_onnx.py` و `scripts/s09_package.py`

**`summarizer_onnx.py`** در بسته تحویلی هم کپی می‌شود:

```python
import importlib.util, json, sys
from pathlib import Path
import torch


class _Adapter:
    def __init__(self, m): self.m = m
    def parameters(self): return iter([torch.zeros(1)])
    def generate(self, *a, **k): return self.m.generate(*a, **k)


class OnnxArabicSummarizer:
    """Same API as ArabicSummarizer, running on ONNX Runtime (CPU). Uses the original summarizer.py algorithms."""
    def __init__(self, model_dir=None, threads=None):
        import onnxruntime as ort
        from optimum.onnxruntime import ORTModelForSeq2SeqLM
        from transformers import AutoTokenizer
        d = Path(model_dir or Path(__file__).resolve().parent)
        spec = importlib.util.spec_from_file_location("summarizer_core", d / "summarizer.py")
        self.core = importlib.util.module_from_spec(spec); sys.modules["summarizer_core"] = self.core
        spec.loader.exec_module(self.core)
        self.cfg = json.load(open(d / "mbr_config.json", encoding="utf-8"))
        so = ort.SessionOptions()
        if threads: so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.tokenizer = AutoTokenizer.from_pretrained(d)
        self.model = _Adapter(ORTModelForSeq2SeqLM.from_pretrained(d, provider="CPUExecutionProvider", session_options=so))
        self.decode, self.mode = self.cfg["decode"], self.cfg["mbr_mode"]
        self.max_src = int(self.cfg["max_source_length"])

    def summarize(self, text, mbr=True, seed=0, batch_size=8):
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        out = self.core.summarize_batch(self.model, self.tokenizer, texts, self.decode,
                                        self.mode if mbr else "none", batch_size=batch_size,
                                        max_src=self.max_src, seed=seed, use_amp=False)
        return out[0] if single else out
```

**`s09_package.py`** (مثال: `python scripts/s09_package.py onnx_int8_pc_nolm`؛ نام variant را از توصیه `s08` بگیرید):

```python
import shutil, time, zipfile
from common import *

name = sys.argv[1] if len(sys.argv) > 1 else "onnx_int8"
src = ART / name
if not onnx_used_files(src):
    sys.exit(f"{src} not found or empty")
pkg = REP / f"arabart_{name}_package"
shutil.rmtree(pkg, ignore_errors=True); pkg.mkdir(parents=True)
for f in onnx_used_files(src):
    shutil.copy2(f, pkg / f.name)
for o in src.iterdir():
    if o.is_file() and o.suffix != ".onnx" and not o.name.endswith(".onnx_data"):
        shutil.copy2(o, pkg / o.name)
shutil.copy2(MODEL_DIR / "summarizer.py", pkg / "summarizer.py")
shutil.copy2(Path(__file__).parent / "summarizer_onnx.py", pkg / "summarizer_onnx.py")
(pkg / "README.md").write_text(
    "# AraBART ONNX INT8 package\nRequires: pip install torch transformers==4.44.2 optimum[onnxruntime]==1.22.0 onnxruntime==1.19.2 sentencepiece\n"
    "```python\nfrom summarizer_onnx import OnnxArabicSummarizer\nS = OnnxArabicSummarizer('.', threads=6)\nprint(S.summarize('نص عربي ...'))\n```\n", encoding="utf-8")

zp = REP / f"arabart_{name}_package.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for f in pkg.rglob("*"):
        if f.is_file():
            z.write(f, f.relative_to(pkg.parent))
print("package:", zp, f"{zp.stat().st_size/1e6:.1f} MB")

sys.path.insert(0, str(pkg))
from summarizer_onnx import OnnxArabicSummarizer
SM = OnnxArabicSummarizer(str(pkg), threads=len(pick_cpus()))
t = "أعلنت وزارة الموارد المائية اليوم عن إطلاق مشروع وطني جديد يهدف إلى ترشيد استهلاك المياه وتحسين كفاءة شبكات التوزيع في عدد من المدن الكبرى. وقال الوزير إن المشروع يمتد على خمس سنوات وتبلغ كلفته نحو ثلاثمئة مليون دولار."
for flag in (False, True):
    t0 = time.perf_counter(); o = SM.summarize(t, mbr=flag)
    print(f"[mbr={flag}] {time.perf_counter()-t0:.2f}s -> {o}")
```

## ۱۵. ترتیب اجرا

```bash
cd ~/arabart_project/phase4_optimization
bash setup_env.sh && source .venv/bin/activate
# 0) لپ‌تاپ به برق، برنامه‌های سنگین بسته؛ اختیاری: sudo cpupower frequency-set -g performance

python scripts/s01_verify.py            # SHA، CPU، تست سلامت
python scripts/s02_data.py              # داده + متن ~۱۰۰۰ کلمه‌ای
python scripts/s03_export_onnx.py       # ONNX FP32
python scripts/s04_quantize_onnx.py     # سه پیکربندی INT8
python scripts/s05_ct2.py               # اختیاری
python scripts/s06_bench.py --probe-threads   # انتخاب سیاست thread (چند دقیقه)
# اگر نتیجه با phase4_config.json فرق داشت، thread_policy را عوض کنید

python scripts/s06_bench.py --quick     # تست سریع خطاها (~۱۵ تا ۳۰ دقیقه)
python scripts/s08_report.py --quick

python scripts/s06_bench.py             # اجرای واقعی (چند ساعت؛ ادامه‌پذیر)
python scripts/s08_report.py            # reports/phase4_comparison.md + CSV + نمودار
bash   scripts/s07_gguf_probe.sh        # آزمایش GGUF با لاگ
python scripts/s09_package.py onnx_int8_pc_nolm   # بسته تحویلی (نام را از توصیه s08 بگیرید)
```

اجرای واقعی چند ساعت طول می‌کشد، چون MBR با ۱۶ نمونه روی CPU کند است. اگر کوتاه‌تر می‌خواهید، `n_mbr` را در config کم کنید، ولی آن‌وقت CI کیفیت MBR پهن‌تر می‌شود.

## ۱۶. چیزهایی که تضمین نمی‌کنم

- **رسیدن به زیر ۱۵ ثانیه تضمین‌شده نیست.** MBR با ۱۶ نمونه ممکن است حتی بعد از INT8 برای متن ~۱۰۰۰ کلمه‌ای (که احتمالاً به ۱۰۲۴ توکن بریده می‌شود) نزدیک یا بالای ۱۵ ثانیه بماند. اگر چنین شد، گزارش همین را می‌گوید. گزینه‌های بعدی کاهش `n_sample`، بررسی CT2، یا استفاده از beam تنها خواهد بود. اینها تغییر در الگوریتم محسوب می‌شوند و باید جدا اندازه‌گیری و گزارش شوند.
- **GGUF** تا آنجا که می‌دانم برای BART/mBART در llama.cpp پشتیبانی نمی‌شود. این را تأییدشده نمی‌گویم و `s07` آزمایش واقعی با لاگ است. اگر ناموفق بود، گزارش باید «بررسی شد، پشتیبانی نمی‌شود، با شواهد لاگ» بنویسد. این را با استاد راهنما هماهنگ کنید.
- **CT2** تجربی است و دو نقطه‌اش تأییدنشده است: شروع decoder برای mBART و `sampling_topk=0`. ستون `exact_same` در گزارش میزان تطابق با مدل اصلی را نشان می‌دهد.
- **نقاط پرریسک اجرا:** `optimum-cli export` (اگر validation شکست بخورد، چهار تلاش خودکار با atol و بدون post-process انجام می‌شود)، بارگذاری ORT با decoder ادغام‌شده، و کوانتیزاسیون per-channel. هر کدام اگر خطا بدهند، متن خطا برای رفع کافی است.
- **CPU هیبریدی:** اگر مدل شما مثل i5-1235U فقط ۲ هسته P دارد، `p_physical` احتمالاً بهترین نیست. `--probe-threads` این را اندازه می‌گیرد.

## ۱۷. چه چیزی برایم بفرستید

۱. خروجی `s01_verify.py`: وضعیت SHA، مدل دقیق CPU، ISA، governor، و تعداد هسته‌های P و E.
۲. خروجی `--probe-threads`.
۳. هر خطا، با نام اسکریپت و متن کامل.
۴. بعد از اجرای `--quick`: جدول‌های `s08_report.py`.
۵. بعد از اجرای واقعی: `reports/phase4_comparison.md` و `results/gguf_probe.txt`.

با اینها، متن گزارش مقایسه‌ای نهایی (قبل و بعد: زمان، RAM، حجم، کیفیت) را از اعداد واقعی می‌نویسم. اگر Gate رد شد یا زمان هدف برآورده نشد، راهکارها را با اندازه‌گیری جدا پیش می‌بریم.