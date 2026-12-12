from common import *
cli = str(Path(sys.executable).parent / "ct2-transformers-converter")
out = ART / "ct2_int8"
rc, tail = run_logged([cli, "--model", str(MODEL_DIR), "--output_dir", str(out), "--quantization", "int8", "--force"],
                      LOGS / "ct2_convert.log", echo=lambda l: True)
if rc != 0:
    print(tail); sys.exit("CTranslate2 conversion failed (see logs/ct2_convert.log)")
for f in sorted(out.iterdir()):
    print(f"  {f.name:30s} {f.stat().st_size/1e6:10.2f} MB")