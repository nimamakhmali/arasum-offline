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

base_long = long_mbr.get(BASE)
cands = [t for t in order if t != BASE and gate_beam.get(t) == "PASS" and long_mbr.get(t) is not None
         and (base_long is None or long_mbr[t] < base_long)]
rec = min(cands, key=lambda t: long_mbr[t]) if cands else None
rec_txt = (f"Recommended: {rec} (fastest ~{CFG['long_words']}-word MBR latency among variants that pass the beam quality gate and are faster than the baseline)."
           if rec else "No quantized variant is both faster than the baseline and passing the beam quality gate; see the table and the fallback options.")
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
      "Quality gate: lower 95%% bootstrap bound of the paired delta (R1 and RL) >= -%.3f. The MBR quality comparison uses few samples and is informational.\n" % GATE,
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