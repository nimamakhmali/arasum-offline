import json
import shutil
import sys

import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

from common import *

SRC = ART / "onnx_fp32"
# The merged decoder contains an If node with sub-graphs; quantize_dynamic does not
# enter sub-graphs, so the merged file would stay FP32. We quantize the two separate
# decoder graphs instead (no merged file is put into the INT8 folders).
FILES = ["encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx"]
VOCAB = json.load(open(MODEL_DIR / "config.json"))["vocab_size"]


def walk(g):
    yield g
    for n in g.node:
        for at in n.attribute:
            if at.type == onnx.AttributeProto.GRAPH:
                yield from walk(at.g)
            elif at.type == onnx.AttributeProto.GRAPHS:
                for sg in at.graphs:
                    yield from walk(sg)


def op_counts(path):
    m = onnx.load(str(path), load_external_data=False)
    c = {}
    for g in walk(m.graph):
        for n in g.node:
            c[n.op_type] = c.get(n.op_type, 0) + 1
    return c


def lm_head_nodes(path):
    """MatMul nodes whose weight has a vocab-sized dimension (tied lm_head)."""
    m = onnx.load(str(path), load_external_data=False)
    gs = list(walk(m.graph))
    shape = {i.name: list(i.dims) for g in gs for i in g.initializer}
    trans = {n.output[0]: n.input[0] for g in gs for n in g.node if n.op_type == "Transpose"}
    names = []
    for g in gs:
        for n in g.node:
            if n.op_type == "MatMul" and any(
                    VOCAB in shape.get(x, []) or VOCAB in shape.get(trans.get(x, ""), []) for x in n.input):
                names.append(n.name)
    return names


def smoke(d):
    """Load the quantized folder with Optimum/ORT and generate one short summary."""
    try:
        from transformers import AutoTokenizer
        from optimum.onnxruntime import ORTModelForSeq2SeqLM
        tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        m = ORTModelForSeq2SeqLM.from_pretrained(str(d), provider="CPUExecutionProvider")
        x = tok("أعلنت وزارة الموارد المائية اليوم عن إطلاق مشروع وطني جديد يهدف إلى ترشيد استهلاك المياه "
                "وتحسين كفاءة شبكات التوزيع في عدد من المدن الكبرى.", return_tensors="pt")
        x.pop("token_type_ids", None)
        out = m.generate(**x, num_beams=2, max_new_tokens=40)
        print("  smoke OK | use_merged =", getattr(m, "use_merged", None), "|", tok.decode(out[0], skip_special_tokens=True))
        return True
    except Exception as e:
        print("  SMOKE FAIL:", repr(e))
        return False


missing = [f for f in FILES if not (SRC / f).exists()]
if missing:
    sys.exit(f"missing in {SRC}: {missing}  -> run s03_export_onnx.py first")

problems = []
for name, spec in CFG["onnx_quant_variants"].items():
    dst = ART / name
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    print(f"\n=== {name}: per_channel={spec['per_channel']} exclude_lm_head={spec['exclude_lm_head']} ===")
    for fname in FILES:
        f = SRC / fname
        excl = lm_head_nodes(f) if spec["exclude_lm_head"] else []
        if spec["exclude_lm_head"]:
            print(f"  {fname}: lm_head MatMul nodes excluded = {len(excl)}" +
                  ("   (WARNING: none found for a decoder file)" if not excl and "decoder" in fname else ""))
            if not excl and "decoder" in fname:
                problems.append(f"{name}/{fname}: lm_head not found")
        quantize_dynamic(str(f), str(dst / fname), op_types_to_quantize=["MatMul"],
                         per_channel=spec["per_channel"], weight_type=QuantType.QInt8,
                         nodes_to_exclude=excl, extra_options={"MatMulConstBOnly": True})
        b, q = op_counts(f), op_counts(dst / fname)
        print(f"  {fname}: {f.stat().st_size/1e6:.1f} MB -> {(dst/fname).stat().st_size/1e6:.1f} MB | "
              f"MatMul {b.get('MatMul',0)} -> {q.get('MatMul',0)} | MatMulInteger {q.get('MatMulInteger',0)}")
        if q.get("MatMulInteger", 0) == 0:
            print("  WARNING: no MatMulInteger produced; quantization had no effect")
            problems.append(f"{name}/{fname}: no MatMulInteger")
    for o in SRC.iterdir():
        if o.is_file() and o.suffix != ".onnx" and not o.name.endswith(".onnx_data"):
            shutil.copy2(o, dst / o.name)
    print(f"  total used .onnx MB: {onnx_size_mb(dst)}")
    if not smoke(dst):
        problems.append(f"{name}: smoke test failed")

if problems:
    print("\nPROBLEMS:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("\nall quantized variants OK")
