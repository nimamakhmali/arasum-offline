#!/usr/bin/env bash
# Honest probe: does llama.cpp support BART/mBART (encoder-decoder)? Everything is logged.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${ARABART_MODEL_DIR:-$ROOT/../arabart_xlsum_final}"
OUT="$ROOT/artifacts/gguf"; LOG="$ROOT/logs/gguf_probe.log"; REPORT="$ROOT/results/gguf_probe.txt"
mkdir -p "$OUT" "$ROOT/third_party" "$ROOT/results"; : > "$LOG"; : > "$REPORT"
cd "$ROOT/third_party"
[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp.git >>"$LOG" 2>&1
cd llama.cpp
{
  echo "date: $(date -Is)"
  echo "llama.cpp commit: $(git rev-parse HEAD)"
  echo "--- convert_hf_to_gguf.py: lines mentioning bart/t5 ---"
  grep -n -i -E "bart|T5ForConditional|T5Model" convert_hf_to_gguf.py | head -n 40
  echo "--- src/llama-arch.cpp: lines mentioning bart/t5 ---"
  grep -n -i -E "bart|\"t5" src/llama-arch.cpp 2>/dev/null | head -n 20
} | tee -a "$REPORT"

python3 -m venv "$ROOT/.venv-gguf"
# shellcheck disable=SC1091
source "$ROOT/.venv-gguf/bin/activate"
pip install -q -U pip >>"$LOG" 2>&1
pip install -q -r requirements/requirements-convert_hf_to_gguf.txt --extra-index-url https://download.pytorch.org/whl/cpu >>"$LOG" 2>&1

python convert_hf_to_gguf.py "$MODEL" --outfile "$OUT/arabart-f16.gguf" --outtype f16 >>"$LOG" 2>&1
RC=$?
{
  echo "--- conversion attempt (MBartForConditionalGeneration -> GGUF f16) ---"
  echo "exit code: $RC"
  tail -n 15 "$LOG"
  if [ $RC -eq 0 ]; then
    echo "RESULT: conversion SUCCEEDED -> $OUT/arabart-f16.gguf. Next: build llama.cpp and test inference (send me this log)."
  else
    echo "RESULT: conversion FAILED/NOT SUPPORTED. Document this log in the report; use ONNX Runtime / CTranslate2 as offline engines."
  fi
} | tee -a "$REPORT"
deactivate