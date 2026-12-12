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