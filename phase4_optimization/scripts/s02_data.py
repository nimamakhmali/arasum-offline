import tarfile, urllib.request, random
import numpy as np
from common import *

def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def get_rows(split):
    names = {"test": ["test"], "validation": ["validation", "val"]}[split]
    cands = []
    if CFG.get("xlsum_local_jsonl"):
        cands.append(Path(CFG["xlsum_local_jsonl"]).expanduser())
    for n in names:
        cands += [DATA_DIR / f"{n}.jsonl", DATA_DIR / f"arabic_{n}.jsonl"]
    for p in cands:
        if p.exists():
            return read_jsonl(p), str(p)
    url = "https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/main/data/arabic_XLSum_v2.0.tar.bz2"
    tarp = DATA_DIR / "arabic_XLSum_v2.0.tar.bz2"
    try:
        if not tarp.exists():
            print("downloading", url); urllib.request.urlretrieve(url, tarp)
        with tarfile.open(tarp, "r:bz2") as tf:
            for m in tf.getmembers():
                if any(m.name.endswith(f"_{n}.jsonl") for n in names):
                    txt = tf.extractfile(m).read().decode("utf-8")
                    (DATA_DIR / f"{split}.jsonl").write_text(txt, encoding="utf-8")
                    return [json.loads(l) for l in txt.splitlines() if l.strip()], f"{url} :: {m.name}"
    except Exception as e:
        print("tar download failed:", repr(e)[:200])
    from datasets import load_dataset
    ds = load_dataset("csebuetnlp/xlsum", "arabic", split=split, trust_remote_code=True)
    return [dict(r) for r in ds], "HF datasets"

rows, src = get_rows(CFG["split"])
rows = [r for r in rows if str(r.get("text", "")).strip() and str(r.get("summary", "")).strip()]
print("source:", src, "| rows:", len(rows), "(full XL-Sum Arabic test has 4689)")

rng = np.random.RandomState(CFG["seed"])
n = min(max(CFG["n_beam"], CFG["n_mbr"]), len(rows))
idx = rng.choice(len(rows), n, replace=False)        # random order: any prefix is also a random subset
samples = [{"id": int(i), "text": str(rows[i]["text"]), "ref": str(rows[i]["summary"])} for i in idx]

def build_long(texts, target, seed=0):
    wc = [len(t.split()) for t in texts]
    near = [i for i, w in enumerate(wc) if abs(w - target) <= 0.10 * target]
    if near:
        i = min(near, key=lambda j: abs(wc[j] - target))
        return texts[i], f"single real article ({wc[i]} words)"
    order = list(range(len(texts))); random.Random(seed).shuffle(order)
    parts, tot = [], 0
    for i in order:
        parts.append(texts[i]); tot += wc[i]
        if tot >= target: break
    t = "\n\n".join(parts)
    ms = list(re.finditer(r"\S+", t))
    return (t[: ms[target - 1].end()] if len(ms) > target else t), f"{len(parts)} real articles concatenated, cut to {target} words"

long_text, comp = build_long([str(r["text"]) for r in rows], CFG["long_words"], CFG["seed"])
print("long text:", len(long_text.split()), "words |", comp)
json.dump({"samples": samples, "long_text": long_text, "long_comp": comp, "source": src},
          open(DATA_FILE, "w", encoding="utf-8"), ensure_ascii=False)
print("saved", DATA_FILE, "| samples:", len(samples))