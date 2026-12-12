#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# یک‌بار (اگر نصب نیست):  sudo apt install -y python3-venv python3-dev build-essential cmake git
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip wheel
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python - <<'EOF'
import importlib.metadata as m
for p in ["torch","transformers","optimum","onnx","onnxruntime","ctranslate2","numpy","sentencepiece","tokenizers"]:
    try: print(f"{p:14s}", m.version(p))
    except Exception as e: print(f"{p:14s} MISSING", e)
EOF