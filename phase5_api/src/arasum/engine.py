"""CTranslate2 INT8 engine. Decoding parameters are read from the validated Phase 4 config
(mbr_config.json) so quality matches the Phase 4 measurements. Thread-safe via one lock."""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from .errors import GenerationFailed, ModelUnavailable, ServerBusy  # noqa: E402
from .mbr import mbr_select  # noqa: E402
from .text import collapse_ws  # noqa: E402

log = logging.getLogger("arasum")


class CT2Engine:
    name = "arabart-xlsum-ct2-int8"

    def __init__(self, settings):
        self.settings = settings
        d = Path(settings.model_dir)
        ct2_dir, tok_dir, cfg_path = d / "ct2_model", d / "tokenizer", d / "mbr_config.json"
        missing = [str(p) for p in (ct2_dir / "model.bin", tok_dir / "tokenizer.json", cfg_path) if not p.exists()]
        if missing:
            raise ModelUnavailable(
                "Model files not found. Set ARASUM_MODEL_DIR to a directory containing "
                "ct2_model/, tokenizer/ and mbr_config.json.", model_dir=str(d), missing=missing)
        try:
            import ctranslate2
            from transformers import AutoTokenizer
        except ImportError as e:
            raise ModelUnavailable("Missing dependency: %s" % e)
        self._ct2 = ctranslate2
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.decode = cfg["decode"]
        self.mbr_cfg = cfg["mbr"]
        self.max_src = int(cfg["max_source_length"])
        self.tok = AutoTokenizer.from_pretrained(str(tok_dir))
        self.translator = ctranslate2.Translator(
            str(ct2_dir), device="cpu", compute_type="default",
            inter_threads=1, intra_threads=int(settings.threads))
        self._lock = threading.Lock()
        log.info("model loaded from %s (threads=%d)", d, settings.threads)

    def info(self):
        return {"name": self.name, "backend": "ctranslate2 %s" % self._ct2.__version__,
                "compute_type": "int8", "threads": self.settings.threads,
                "num_beams": int(self.decode.get("num_beams", 4)),
                "mbr_samples": int(self.mbr_cfg.get("n_sample", 16)),
                "max_source_tokens": self.max_src}

    def _decode(self, tokens):
        ids = self.tok.convert_tokens_to_ids(tokens)
        return self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip()

    def generate(self, texts, mbr=False):
        if not texts:
            return []
        if not self._lock.acquire(timeout=self.settings.queue_timeout_s):
            raise ServerBusy("The model is busy; retry later.")
        try:
            return self._generate_locked(texts, mbr)
        except (ModelUnavailable, ServerBusy):
            raise
        except Exception as e:  # noqa: BLE001
            log.exception("generation failed")
            raise GenerationFailed("Generation failed: %s" % type(e).__name__)
        finally:
            self._lock.release()

    def _generate_locked(self, texts, mbr):
        srcs = []
        for t in texts:
            ids = self.tok(collapse_ws(t), max_length=self.max_src, truncation=True)["input_ids"]
            srcs.append(self.tok.convert_ids_to_tokens(ids))
        d = self.decode
        base = dict(max_decoding_length=d.get("max_length", 128),
                    min_decoding_length=d.get("min_length", 0),
                    no_repeat_ngram_size=d.get("no_repeat_ngram_size", 0),
                    max_batch_size=self.settings.batch_size)
        self._ct2.set_random_seed(self.settings.seed)
        if mbr:
            res = self.translator.translate_batch(
                srcs, beam_size=1, num_hypotheses=int(self.mbr_cfg.get("n_sample", 16)),
                sampling_topk=0, sampling_topp=float(self.mbr_cfg.get("top_p", 0.9)),
                sampling_temperature=float(self.mbr_cfg.get("temperature", 0.8)), **base)
        else:
            res = self.translator.translate_batch(
                srcs, beam_size=int(d.get("num_beams", 4)), num_hypotheses=1,
                length_penalty=d.get("length_penalty", 1.0), **base)
        out = []
        for r in res:
            cands = [self._decode(h) for h in r.hypotheses]
            out.append(cands[mbr_select(cands)] if mbr else cands[0])
        return out
