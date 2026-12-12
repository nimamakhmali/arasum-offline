import importlib.util, json, sys
from pathlib import Path
import torch


class _Adapter:
    def __init__(self, m): self.m = m
    def parameters(self): return iter([torch.zeros(1)])
    def generate(self, *a, **k): return self.m.generate(*a, **k)


class OnnxArabicSummarizer:
    """Same API as ArabicSummarizer, running on ONNX Runtime (CPU). Uses the original summarizer.py algorithms."""
    def __init__(self, model_dir=None, threads=None):
        import onnxruntime as ort
        from optimum.onnxruntime import ORTModelForSeq2SeqLM
        from transformers import AutoTokenizer
        d = Path(model_dir or Path(__file__).resolve().parent)
        spec = importlib.util.spec_from_file_location("summarizer_core", d / "summarizer.py")
        self.core = importlib.util.module_from_spec(spec); sys.modules["summarizer_core"] = self.core
        spec.loader.exec_module(self.core)
        self.cfg = json.load(open(d / "mbr_config.json", encoding="utf-8"))
        so = ort.SessionOptions()
        if threads: so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.tokenizer = AutoTokenizer.from_pretrained(d)
        self.model = _Adapter(ORTModelForSeq2SeqLM.from_pretrained(d, provider="CPUExecutionProvider", session_options=so))
        self.decode, self.mode = self.cfg["decode"], self.cfg["mbr_mode"]
        self.max_src = int(self.cfg["max_source_length"])

    def summarize(self, text, mbr=True, seed=0, batch_size=8):
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        out = self.core.summarize_batch(self.model, self.tokenizer, texts, self.decode,
                                        self.mode if mbr else "none", batch_size=batch_size,
                                        max_src=self.max_src, seed=seed, use_amp=False)
        return out[0] if single else out