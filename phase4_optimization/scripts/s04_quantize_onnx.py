import shutil
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
from common import *

SRC = ART / "onnx_fp32"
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
            if n.op_type == "MatMul" and any(VOCAB in shape.get(x, []) or VOCAB in shape.get(trans.get(x, ""), [])
                                             for x in n.input):
                names.append(n.name)
    return names

if not onnx_used_files(SRC):
    sys.exit("run s03_export_onnx.py first")

for name, spec in CFG["onnx_quant_variants"].items():
    dst = ART / name
    shutil.rmtree(dst, ignore_errors=True); dst.mkdir(parents=True)
    print(f"\n=== {name}: per_channel={spec['per_channel']} exclude_lm_head={spec['exclude_lm_head']} ===")
    for f in onnx_used_files(SRC):
        excl = lm_head_nodes(f) if spec["exclude_lm_head"] else []
        if spec["exclude_lm_head"]:
            print(f"  {f.name}: lm_head MatMul nodes excluded = {len(excl)}" +
                  ("   (WARNING: none found; variant equals plain per-channel)" if not excl and "decoder" in f.name else ""))
        quantize_dynamic(str(f), str(dst / f.name), op_types_to_quantize=["MatMul"], per_channel=spec["per_channel"],
                         weight_type=QuantType.QInt8, nodes_to_exclude=excl,
                         extra_options={"MatMulConstBOnly": True})
        b, q = op_counts(f), op_counts(dst / f.name)
        print(f"  {f.name}: {f.stat().st_size/1e6:.1f} MB -> {(dst/f.name).stat().st_size/1e6:.1f} MB | "
              f"MatMul {b.get('MatMul',0)} -> {q.get('MatMul',0)} | MatMulInteger {q.get('MatMulInteger',0)}")
        if q.get("MatMulInteger", 0) == 0:
            print("  WARNING: no MatMulInteger produced; quantization had no effect")
    for o in SRC.iterdir():
        if o.is_file() and o.suffix != ".onnx" and not o.name.endswith(".onnx_data"):
            shutil.copy2(o, dst / o.name)
    print(f"  total used .onnx MB: {onnx_size_mb(dst)}")