#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CTX="$(pwd)/build/ctx"
test -f "$CTX/constraints.txt"
mkdir -p "$CTX/wheels"
python -m pip download --dest "$CTX/wheels" --only-binary=:all: \
    --timeout 60 --retries 10 \
    -c "$CTX/constraints.txt" \
    "$CTX/arasum-1.0.0-py3-none-any.whl[api]" "gradio==6.17.3"
echo "wheels: $(ls "$CTX/wheels" | wc -l) files"
du -sh "$CTX/wheels"
