"""Runtime settings. Defaults follow the project proposal; env vars ARASUM_* override them."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def default_model_dir() -> Path:
    env = os.environ.get("ARASUM_MODEL_DIR")
    cands = []
    if env:
        cands.append(Path(env).expanduser())
    cands.append(Path(__file__).resolve().parents[2] / "model")
    cands.append(Path.home() / ".arasum" / "model")
    for c in cands:
        if (c / "ct2_model" / "model.bin").exists():
            return c
    return cands[0]


def _get(name, cast, default):
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    try:
        return cast(v)
    except ValueError:
        raise ValueError("%s=%r is not a valid %s" % (name, v, cast.__name__))


@dataclass(frozen=True)
class Settings:
    model_dir: Path = field(default_factory=default_model_dir)
    threads: int = min(8, os.cpu_count() or 2)   # i5-1235U, 3000 words, ratio 0.3: 8 ~ 6 < 12 < 4 (reports/bench_long3000.txt); re-tune per machine
    batch_size: int = 16
    min_words: int = 300
    max_words: int = 3000
    min_ratio: float = 0.10
    max_ratio: float = 0.30
    default_ratio: float = 0.20
    min_arabic_fraction: float = 0.5
    words_per_summary: float = 18.0               # placeholder until calibrated
    max_chunk_words: int = 450
    max_sentence_words: int = 80
    queue_timeout_s: float = 120.0
    max_body_bytes: int = 5_000_000
    api_key: Optional[str] = None
    seed: int = 0

    def __post_init__(self):
        if self.threads < 1 or self.batch_size < 1:
            raise ValueError("threads and batch_size must be >= 1")
        if not 1 <= self.min_words <= self.max_words:
            raise ValueError("need 1 <= min_words <= max_words")
        if not 0 < self.min_ratio <= self.default_ratio <= self.max_ratio <= 1:
            raise ValueError("need 0 < min_ratio <= default_ratio <= max_ratio <= 1")
        if self.words_per_summary <= 0 or self.max_chunk_words < 20:
            raise ValueError("words_per_summary must be > 0 and max_chunk_words >= 20")

    @classmethod
    def from_env(cls, **overrides):
        b = cls()
        vals = dict(
            threads=_get("ARASUM_THREADS", int, b.threads),
            batch_size=_get("ARASUM_BATCH_SIZE", int, b.batch_size),
            min_words=_get("ARASUM_MIN_WORDS", int, b.min_words),
            max_words=_get("ARASUM_MAX_WORDS", int, b.max_words),
            min_ratio=_get("ARASUM_MIN_RATIO", float, b.min_ratio),
            max_ratio=_get("ARASUM_MAX_RATIO", float, b.max_ratio),
            default_ratio=_get("ARASUM_DEFAULT_RATIO", float, b.default_ratio),
            words_per_summary=_get("ARASUM_WORDS_PER_SUMMARY", float, b.words_per_summary),
            max_chunk_words=_get("ARASUM_MAX_CHUNK_WORDS", int, b.max_chunk_words),
            queue_timeout_s=_get("ARASUM_QUEUE_TIMEOUT", float, b.queue_timeout_s),
            max_body_bytes=_get("ARASUM_MAX_BODY_BYTES", int, b.max_body_bytes),
            api_key=os.environ.get("ARASUM_API_KEY") or None,
        )
        vals.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**vals)
