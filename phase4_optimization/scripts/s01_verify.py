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