import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

if ".venv" not in sys.prefix:
    sys.exit("ABORT: run inside phase4_optimization/.venv (sys.prefix=%s)" % sys.prefix)

ROOT = Path(__file__).resolve().parents[1]
CFG = json.load(open(ROOT / "phase4_config.json", encoding="utf-8"))
MODEL_DIR = (ROOT / CFG["model_dir"]).resolve()
EXPECTED_SHA = "956018131b289cb471395e641327f8847a2f1b40130de129e1132e43a8044fec"

CT2_FILES = ["config.json", "model.bin", "shared_vocabulary.json"]
TOK_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "sentencepiece.bpe.model", "config.json", "generation_config.json"]
CORE_FILES = ["summarizer.py", "mbr_config.json"]


def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ver(pkg):
    try:
        return metadata.version(pkg)
    except Exception:
        return None


RUN_OFFLINE = r'''#!/usr/bin/env python
"""Offline Arabic summarizer (CTranslate2 INT8, CPU). No network access is used.

Examples:
  python run_offline.py --text "..."            # MBR (default, 16 samples + selection)
  python run_offline.py --file article.txt --no-mbr   # beam-8 only (faster)
  python run_offline.py --selftest
Benchmark configuration used in the Phase 4 report: --threads 2 --cpus 0,2
"""
import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
HERE = Path(__file__).resolve().parent

SAMPLE = ("أعلنت وزارة الصحة اليوم عن إطلاق حملة وطنية للتطعيم ضد الإنفلونزا الموسمية تستهدف كبار السن والأطفال "
          "والعاملين في القطاع الصحي. وقال المتحدث باسم الوزارة إن الحملة ستستمر شهراً كاملاً وستشمل أكثر من ألف "
          "مركز صحي في مختلف المحافظات. وأضاف أن اللقاح متوفر مجاناً وأن الوزارة وفرت ملايين الجرعات لضمان تغطية "
          "واسعة. ودعا المواطنين إلى مراجعة أقرب مركز صحي والالتزام بالإرشادات الوقائية خلال فصل الشتاء. وأكد خبراء "
          "أن التطعيم السنوي يقلل بشكل كبير من احتمال دخول المستشفى بسبب المضاعفات.")


def pin_cpus(cpus):
    want = {int(x) for x in cpus.split(",") if x.strip()}
    have = os.sched_getaffinity(0)
    if not want <= have:
        print("WARNING: requested CPUs %s not all available (%s); not pinning" % (sorted(want), sorted(have)),
              file=sys.stderr)
        return
    os.sched_setaffinity(0, want)


class CT2Summarizer:
    def __init__(self, threads=2, cpus=None):
        if cpus:
            pin_cpus(cpus)
        import ctranslate2
        from transformers import AutoTokenizer
        self.ct2lib = ctranslate2
        spec = importlib.util.spec_from_file_location("summarizer_core", HERE / "summarizer.py")
        self.S = importlib.util.module_from_spec(spec)
        sys.modules["summarizer_core"] = self.S
        spec.loader.exec_module(self.S)
        cfg = json.load(open(HERE / "mbr_config.json", encoding="utf-8"))
        self.decode = cfg["decode"]
        self.mbr_mode = cfg["mbr_mode"]
        self.max_src = int(cfg["max_source_length"])
        self.tok = AutoTokenizer.from_pretrained(str(HERE / "tokenizer"))
        self.tr = ctranslate2.Translator(str(HERE / "ct2_model"), device="cpu", compute_type="default",
                                         inter_threads=1, intra_threads=int(threads))

    def _candidates(self, text, mode):
        d = self.decode
        ids = self.tok(self.S._clean_in(text), max_length=self.max_src, truncation=True)["input_ids"]
        src = self.tok.convert_ids_to_tokens(ids)
        self.ct2lib.set_random_seed(0)
        base = dict(max_decoding_length=d.get("max_length", 128), min_decoding_length=d.get("min_length", 0),
                    no_repeat_ngram_size=d.get("no_repeat_ngram_size", 0))
        if mode == "single":
            r = self.tr.translate_batch([src], beam_size=int(d.get("num_beams", 4)), num_hypotheses=1,
                                        length_penalty=d.get("length_penalty", 1.0), **base)
        else:
            r = self.tr.translate_batch([src], beam_size=1, num_hypotheses=16, sampling_topk=0,
                                        sampling_topp=0.9, sampling_temperature=0.8, **base)
        return [self.tok.decode(self.tok.convert_tokens_to_ids(h), skip_special_tokens=True,
                                clean_up_tokenization_spaces=True).strip() for h in r[0].hypotheses]

    def summarize(self, text, mbr=True):
        if not text or not text.strip():
            return ""
        if not mbr:
            return self._candidates(text, "single")[0]
        c = self._candidates(text, self.mbr_mode)
        return c[self.S.mbr_select(c)]


def selftest(s):
    fails, warns = [], []

    def check(name, ok, info=""):
        print("[%s] %s %s" % ("PASS" if ok else "FAIL", name, info))
        if not ok:
            fails.append(name)

    ar = re.compile(r"[\u0600-\u06FF]")
    t0 = time.perf_counter(); b1 = s.summarize(SAMPLE, mbr=False); tb = time.perf_counter() - t0
    b2 = s.summarize(SAMPLE, mbr=False)
    check("beam non-empty Arabic", bool(b1) and bool(ar.search(b1)), "(%.2fs)" % tb)
    check("beam deterministic", b1 == b2)
    t0 = time.perf_counter(); m1 = s.summarize(SAMPLE, mbr=True); tm = time.perf_counter() - t0
    m2 = s.summarize(SAMPLE, mbr=True)
    check("mbr non-empty Arabic", bool(m1) and bool(ar.search(m1)), "(%.2fs)" % tm)
    if m1 != m2:
        warns.append("mbr output differs between two calls with the same seed")
    long_text = " ".join([SAMPLE] * 40)
    t0 = time.perf_counter(); lb = s.summarize(long_text, mbr=False); tl = time.perf_counter() - t0
    check("long input (truncated) beam", bool(lb), "(%.2fs)" % tl)
    check("empty input returns empty", s.summarize("   ") == "")
    print("\nbeam :", b1)
    print("mbr  :", m1)
    for w in warns:
        print("WARNING:", w)
    if fails:
        print("SELFTEST_FAILED:", fails)
        return 1
    print("SELFTEST_OK")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text")
    ap.add_argument("--file")
    ap.add_argument("--no-mbr", action="store_true", help="beam-8 only (faster)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cpus", default=None, help="e.g. 0,2 (Linux CPU pinning; benchmark used 0,2)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    s = CT2Summarizer(threads=a.threads, cpus=a.cpus)
    if a.selftest:
        sys.exit(selftest(s))
    if a.file:
        text = Path(a.file).read_text(encoding="utf-8")
    elif a.text:
        text = a.text
    else:
        text = sys.stdin.read()
    print(s.summarize(text, mbr=not a.no_mbr))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
'''

README = """# Arabic offline summarizer (CTranslate2 INT8, CPU)

Fine-tuned AraBART (XL-Sum Arabic) converted to CTranslate2 INT8. The original model weights were not changed
and no retraining was done; this is a post-training INT8 conversion.

Requirements: Python 3.12, see requirements.txt (torch is needed only because summarizer.py, the original
MBR/cleaning code, imports it). No internet is needed at run time.

    python run_offline.py --selftest
    python run_offline.py --file article.txt              # MBR (default)
    python run_offline.py --file article.txt --no-mbr     # beam-8, faster
    python run_offline.py --text "..." --threads 2 --cpus 0,2

Notes
- Benchmark configuration of the Phase 4 report: 2 threads pinned to CPUs 0,2 (--threads 2 --cpus 0,2).
  Unpinned speed was not measured.
- Inputs longer than 1024 tokens are truncated (max_source_length in mbr_config.json).
- MBR uses random sampling with a fixed seed; outputs can differ from the PyTorch model's samples.
  Beam output matched the PyTorch FP32 model exactly in only part of the benchmark samples (see report).
- Speed/memory/quality numbers are in the Phase 4 report (reports/phase4_comparison.md), not here.
- MANIFEST.json lists SHA-256 of every file and the library versions used when packaging.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", nargs="?", default="ct2_int8")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true", help="replace an existing package dir (inside package/ only)")
    ap.add_argument("--no-selftest", action="store_true")
    a = ap.parse_args()
    if a.variant != "ct2_int8":
        sys.exit("only ct2_int8 packaging is implemented (got %r)" % a.variant)

    art = ROOT / "artifacts" / "ct2_int8"
    pkg_root = (ROOT / "package").resolve()
    out = Path(a.out).resolve() if a.out else pkg_root / "arabic_summarizer_ct2_int8"

    missing = [str(art / f) for f in CT2_FILES if not (art / f).exists()]
    missing += [str(MODEL_DIR / f) for f in TOK_FILES + CORE_FILES if not (MODEL_DIR / f).exists()]
    if missing:
        sys.exit("missing files:\n  " + "\n  ".join(missing))

    sha = sha256(MODEL_DIR / "model.safetensors")
    if sha != EXPECTED_SHA:
        sys.exit("ABORT: source model SHA mismatch: %s" % sha)
    print("source model SHA-256 MATCH")

    if out.exists():
        if not a.force:
            sys.exit("%s exists; use --force to replace" % out)
        if pkg_root not in out.parents:
            sys.exit("refusing to delete a directory outside %s" % pkg_root)
        shutil.rmtree(out)
    (out / "ct2_model").mkdir(parents=True)
    (out / "tokenizer").mkdir()

    for f in CT2_FILES:
        shutil.copy2(art / f, out / "ct2_model" / f)
    for f in TOK_FILES:
        shutil.copy2(MODEL_DIR / f, out / "tokenizer" / f)
    for f in CORE_FILES:
        shutil.copy2(MODEL_DIR / f, out / f)
    (out / "run_offline.py").write_text(RUN_OFFLINE, encoding="utf-8")
    (out / "README.md").write_text(README, encoding="utf-8")

    versions = {p: ver(p) for p in ("ctranslate2", "transformers", "sentencepiece", "torch", "numpy")}
    req = ["# torch: CPU build, e.g. pip install torch==%s --index-url https://download.pytorch.org/whl/cpu"
           % (versions["torch"] or "?").split("+")[0]]
    for p in ("ctranslate2", "transformers", "sentencepiece", "numpy"):
        req.append("%s==%s" % (p, versions[p]))
    req.append("torch==%s" % (versions["torch"] or "?").split("+")[0])
    (out / "requirements.txt").write_text("\n".join(req) + "\n", encoding="utf-8")

    files = {}
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            files[str(p.relative_to(out))] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    manifest = {"variant": "ct2_int8", "source_model_sha256": sha, "python": platform.python_version(),
                "versions": versions, "files": files,
                "note": "post-training INT8 conversion; weights of the source model unchanged; metrics are in reports/"}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    total = sum(v["bytes"] for v in files.values()) / 1e6
    print("package written: %s (%.0f MB, %d files)" % (out, total, len(files)))

    if a.no_selftest:
        return
    print("\nrunning selftest from a different cwd (offline) ...")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    r = subprocess.run([sys.executable, str(out / "run_offline.py"), "--selftest", "--threads", "2", "--cpus", "0,2"],
                       cwd="/tmp", env=env)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
