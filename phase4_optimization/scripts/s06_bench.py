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
          "ort_int8_pc_nolm": "onnx_int8_pc_nolm", "ct2_int8": "ct2_int8", "ort_fp32_split": "onnx_fp32_split"}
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