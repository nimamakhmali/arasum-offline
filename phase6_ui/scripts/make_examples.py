"""Pick three held-out XL-Sum (BBC Arabic) test articles as UI examples. Deterministic."""
import json
from pathlib import Path

import arasum_ui  # noqa: F401
from arasum.text import arabic_fraction, clean_text, count_words

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "phase4_optimization" / "data" / "test.jsonl"
OUT = ROOT / "src" / "arasum_ui" / "assets" / "examples.json"
TARGETS = [("نمونهٔ کوتاه", 350), ("نمونهٔ متوسط", 700), ("نمونهٔ بلند", 1400)]

rows = []
with SRC.open(encoding="utf-8") as f:
    for i, line in enumerate(f):
        r = json.loads(line)
        t = (r.get("text") or "").strip()
        c = clean_text(t)
        n = count_words(c)
        if 300 <= n <= 3000 and arabic_fraction(c) >= 0.8:
            rows.append((i, t, n))
print("candidates:", len(rows), "max words:", max(n for _, _, n in rows))
used, out = set(), []
for title, target in TARGETS:
    best = min((r for r in rows if r[0] not in used), key=lambda r: (abs(r[2] - target), r[0]))
    used.add(best[0])
    out.append({"title": title, "words": best[2], "text": best[1], "row": best[0],
                "source": "XL-Sum Arabic test split (BBC Arabic), CC BY-NC-SA 4.0"})
    print("%s: target %d -> row %d, %d words" % (title, target, best[0], best[2]))
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, OUT.stat().st_size, "bytes")
