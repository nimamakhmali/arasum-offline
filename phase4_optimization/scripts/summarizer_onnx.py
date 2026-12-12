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