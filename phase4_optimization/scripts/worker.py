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
if v in ("torch_fp32", "torch_dynint8", "torch_dynint8_nolm"):
    from transformers import AutoModelForSeq2SeqLM
    mdl = AutoModelForSeq2SeqLM.from_pretrained(a.model_dir, torch_dtype=torch.float32).eval()
    if v in ("torch_dynint8", "torch_dynint8_nolm"):
        if v == "torch_dynint8_nolm":
            # quantize every nn.Linear except the (tied) output projection lm_head
            lin = {n for n, mod in mdl.named_modules() if isinstance(mod, torch.nn.Linear) and n != "lm_head"}
            print(f"[{a.tag}] dynamic INT8 on {len(lin)} Linear layers (lm_head kept FP32)", flush=True)
            mdl = torch.ao.quantization.quantize_dynamic(mdl, lin, dtype=torch.qint8)
        else:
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