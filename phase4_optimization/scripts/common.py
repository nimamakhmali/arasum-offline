# --- env guard (phase4) ---
import sys as _sys
from pathlib import Path as _Path
_expected = (_Path(__file__).resolve().parent.parent / ".venv").resolve()
if _Path(_sys.prefix).resolve() != _expected:
    raise SystemExit("WRONG PYTHON ENVIRONMENT: " + _sys.prefix + " | expected: " + str(_expected) + " | fix: deactivate; cd phase4_optimization; source .venv/bin/activate")
# --- end env guard ---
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