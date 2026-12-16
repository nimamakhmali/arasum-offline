import os
import shutil

from common import *

src, dst = ART / "onnx_fp32", ART / "onnx_fp32_split"
if not (src / "decoder_model.onnx").exists():
    sys.exit("run s03_export_onnx.py first")
shutil.rmtree(dst, ignore_errors=True)
dst.mkdir(parents=True)
for f in src.iterdir():
    if f.name == "decoder_model_merged.onnx" or not f.is_file():
        continue
    try:
        os.link(f, dst / f.name)
    except OSError:
        shutil.copy2(f, dst / f.name)
print("onnx_fp32_split:", sorted(p.name for p in dst.iterdir()))
