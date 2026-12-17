#!/usr/bin/env python3
"""Phase 4 - BERTScore (XLM-R large, own unrelated-pair baseline, same method as phase 3 cell 12I)
Compares torch_fp32 (reference) vs ct2_int8 on the SAME saved predictions (no regeneration).
Needs internet once (model download ~2.2 GB)."""
import os, sys, json, gc, time
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if ".venv" not in sys.prefix:
    sys.exit(f"ERROR: wrong environment ({sys.prefix}). Activate phase4_optimization/.venv")

MODEL_TYPE = "xlm-roberta-large"
N_BASE, SEED, BOOT_B = 1000, 0, 10000
REF_MODEL, NEW_MODEL = "torch_fp32", "ct2_int8"
RES = {m: json.load(open(ROOT / "results" / f"result_{m}.json")) for m in (REF_MODEL, NEW_MODEL)}

TEXT_KEYS = ("text", "article", "source", "document", "input", "src")
REF_KEYS = ("summary", "reference", "ref", "target", "highlights")


def find_records(obj):
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        return obj
    if isinstance(obj, dict):
        if obj and all(isinstance(v, dict) for v in obj.values()):
            first = next(iter(obj.values()))
            if any(k in first for k in REF_KEYS):
                return [dict(v, _key=k) for k, v in obj.items()]
        best = None
        for v in obj.values():
            if isinstance(v, (list, dict)):
                r = find_records(v)
                if r and (best is None or len(r) > len(best)):
                    best = r
        return best
    return None


def load_sources():
    out = []
    p = ROOT / "data" / "phase4_data.json"
    if p.exists():
        recs = find_records(json.load(open(p)))
        if recs:
            out.append(("phase4_data.json", recs))
    p = ROOT / "data" / "test.jsonl"
    if p.exists():
        recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        out.append(("test.jsonl", recs))
    return out


def pick(rec, keys):
    for k in keys:
        if k in rec and isinstance(rec[k], str):
            return k
    return None


def build_refs(items):
    """items: list of dicts with id, in_words (from result json). Returns (refs, description)."""
    best = None
    for sname, recs in load_sources():
        if not recs:
            continue
        tk, rk = pick(recs[0], TEXT_KEYS), pick(recs[0], REF_KEYS)
        if tk is None or rk is None:
            print(f"[{sname}] could not find text/ref keys; record keys = {list(recs[0].keys())}")
            continue
        idk = "id" if "id" in recs[0] else ("_key" if "_key" in recs[0] else None)
        by_id = {str(r[idk]): r for r in recs} if idk else {}
        maps = {}
        if by_id:
            maps["by_id"] = lambda i, by_id=by_id: by_id.get(str(i))
        maps["by_index"] = lambda i, recs=recs: recs[int(i)] if 0 <= int(i) < len(recs) else None
        for mname, fn in maps.items():
            ok, refs = 0, []
            for it in items:
                r = fn(it["id"])
                refs.append(r[rk] if r else None)
                if r and len(r[tk].split()) == it["in_words"]:
                    ok += 1
            rate = ok / len(items)
            print(f"[{sname}] mapping={mname} text_key={tk} ref_key={rk}: in_words match {rate*100:.1f}%")
            if best is None or rate > best[0]:
                best = (rate, refs, f"{sname}/{mname}/{rk}")
    if best is None or best[0] < 0.9 or any(r is None for r in best[1]):
        print("\nERROR: could not map predictions to references reliably.")
        for sname, recs in load_sources():
            print(sname, "n=", len(recs), "first record:", {k: str(v)[:60] for k, v in recs[0].items()})
        sys.exit(2)
    return best[1], best[2], best[0]


def get_preds(mode):
    a = RES[REF_MODEL]["modes"][mode]
    b = RES[NEW_MODEL]["modes"][mode]
    ia, ib = [r["id"] for r in a], [r["id"] for r in b]
    if ia != ib:
        sys.exit(f"ERROR: ids differ between models in mode {mode}")
    return a, [r["pred"] for r in a], [r["pred"] for r in b]


def score_set(sc, preds, refs):
    preds = [p if p and p.strip() else "-" for p in preds]
    P, R, F = sc.score(preds, refs)
    n = len(refs)
    rng = np.random.default_rng(SEED)
    i = rng.choice(n, min(N_BASE, n), replace=False)
    j = (i + rng.integers(1, n, len(i))) % n
    bP, bR, bF = sc.score([preds[k] for k in i], [refs[k] for k in j])
    P, R, F = P.numpy(), R.numpy(), F.numpy()
    base = dict(P=float(bP.mean()), R=float(bR.mean()), F1=float(bF.mean()))
    resc = lambda x, b: (x - b) / (1 - b)
    rF = resc(F, base["F1"])
    return dict(
        n=n,
        raw=dict(P=float(P.mean()), R=float(R.mean()), F1=float(F.mean())),
        baseline=base,
        rescaled=dict(P=float(resc(P, base["P"]).mean()), R=float(resc(R, base["R"]).mean()),
                      F1=float(rF.mean())),
        per_sample_raw_F1=F.tolist(), per_sample_rescaled_F1=rF.tolist())


def boot(d, B=BOOT_B, seed=0):
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    import torch
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    import bert_score
    print("bert_score", bert_score.__version__, "| torch", torch.__version__)

    items_beam = RES[REF_MODEL]["modes"]["beam"]
    refs_beam, desc, rate = build_refs(items_beam)
    print(f"references: {desc} (validated {rate*100:.1f}%)")
    items_mbr = RES[REF_MODEL]["modes"]["mbr"]
    refs_mbr, _, _ = build_refs(items_mbr)
    print("example ref:", refs_beam[0][:120])

    from bert_score import BERTScorer
    t0 = time.time()
    sc = BERTScorer(model_type=MODEL_TYPE, batch_size=32, device="cpu")
    print(f"scorer loaded in {time.time()-t0:.0f}s")

    out = dict(model_type=MODEL_TYPE, n_base=N_BASE, seed=SEED, boot_B=BOOT_B,
               ref_source=desc, bert_score_version=bert_score.__version__, modes={})
    for mode, refs in (("beam", refs_beam), ("mbr", refs_mbr)):
        _, pa, pb = get_preds(mode)
        same = float(np.mean([x == y for x, y in zip(pa, pb)]))
        res = {}
        for name, preds in ((REF_MODEL, pa), (NEW_MODEL, pb)):
            t0 = time.time()
            res[name] = score_set(sc, preds, refs)
            print(f"[{mode}] {name}: raw F1={res[name]['raw']['F1']:.4f} "
                  f"baseline={res[name]['baseline']['F1']:.4f} rescaled F1={res[name]['rescaled']['F1']:.4f} "
                  f"({time.time()-t0:.0f}s)")
            gc.collect()
        d_raw = np.array(res[NEW_MODEL]["per_sample_raw_F1"]) - np.array(res[REF_MODEL]["per_sample_raw_F1"])
        d_res = np.array(res[NEW_MODEL]["per_sample_rescaled_F1"]) - np.array(res[REF_MODEL]["per_sample_rescaled_F1"])
        res["delta_raw_F1"] = dict(zip(("mean", "lo", "hi"), boot(d_raw)))
        res["delta_rescaled_F1"] = dict(zip(("mean", "lo", "hi"), boot(d_res)))
        res["exact_same_output"] = same
        out["modes"][mode] = res

    (ROOT / "results" / "bertscore.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    L = ["# BERTScore (Phase 4)", "",
         f"- model: `{MODEL_TYPE}`, bert_score {bert_score.__version__}, CPU, no idf, default layer",
         f"- baseline: unrelated in-domain pairs (n_base={N_BASE}, seed={SEED}), same method as phase-3 cell 12I",
         f"- reference source: {desc}",
         f"- delta = {NEW_MODEL} - {REF_MODEL}; paired bootstrap 95% CI ({BOOT_B} resamples)", "",
         "| mode | n | metric | torch_fp32 | ct2_int8 | delta [95% CI] | same output |",
         "|---|---|---|---|---|---|---|"]
    for mode, r in out["modes"].items():
        a, b = r[REF_MODEL], r[NEW_MODEL]
        for key, lab, dk in (("raw", "raw F1", "delta_raw_F1"), ("rescaled", "rescaled F1", "delta_rescaled_F1")):
            d = r[dk]
            L.append(f"| {mode} | {a['n']} | {lab} | {a[key]['F1']:.4f} | {b[key]['F1']:.4f} | "
                     f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] | {r['exact_same_output']*100:.0f}% |")
    L += ["", "Notes:",
          "- MBR uses random sampling and torch/CT2 samplers are not identical, so MBR deltas on n=40 are noisy.",
          "- Phase-3 value (0.9038, GPU, different settings) is context only, not a row of this table."]
    (ROOT / "reports" / "bertscore_phase4.md").write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))
    print("\nBERTSCORE_DONE")


if __name__ == "__main__":
    main()
