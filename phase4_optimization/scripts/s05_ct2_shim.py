"""CTranslate2 conversion with a tiny compatibility shim.

ctranslate2 4.9.x calls MBartForConditionalGeneration.from_pretrained(..., dtype=...),
but transformers 4.44.2 only knows torch_dtype. We rename the argument; nothing else is changed.
"""
import sys

import torch
import transformers
import ctranslate2
from ctranslate2.converters import transformers as ct2_tf

from common import *

OUT = ART / "ct2_int8"


def _wrap(cls):
    orig = cls.from_pretrained

    def patched(path, *a, **kw):
        if "dtype" in kw:
            d = kw.pop("dtype")
            if isinstance(d, str) and d != "auto":
                d = getattr(torch, d)
            kw.setdefault("torch_dtype", d)
        return orig(path, *a, **kw)

    cls.from_pretrained = staticmethod(patched)


_wrap(transformers.MBartForConditionalGeneration)
sys.argv = ["ct2-transformers-converter", "--model", str(MODEL_DIR), "--output_dir", str(OUT),
            "--quantization", "int8", "--force"]
ct2_tf.main()

print("\nconverted ->", OUT)
for f in sorted(OUT.iterdir()):
    print(f"  {f.name:32s} {f.stat().st_size/1e6:8.1f} MB")

# smoke test: beam-8 summary of a short text (compare by eye with the s01 'mbr=False' line)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
text = ("أعلنت وزارة الموارد المائية اليوم عن إطلاق مشروع وطني جديد يهدف إلى ترشيد استهلاك المياه "
        "وتحسين كفاءة شبكات التوزيع في عدد من المدن الكبرى.")
ids = tok(text, max_length=1024, truncation=True)["input_ids"]
tr = ctranslate2.Translator(str(OUT), device="cpu", inter_threads=1, intra_threads=2)
r = tr.translate_batch([tok.convert_ids_to_tokens(ids)], beam_size=8, num_hypotheses=1,
                       max_decoding_length=128, min_decoding_length=5, no_repeat_ngram_size=3)
print("CT2 smoke:", tok.decode(tok.convert_tokens_to_ids(r[0].hypotheses[0]), skip_special_tokens=True))
