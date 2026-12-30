#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CTX=build/ctx
WHEEL=../phase5_api/dist/arasum-1.0.0-py3-none-any.whl
test -f "$WHEEL"
test -d src/arasum_ui
mkdir -p "$CTX"
rm -rf "$CTX/arasum_ui" "$CTX/model" "$CTX/constraints.txt" "$CTX/Dockerfile" "$CTX"/arasum-*.whl
cp "$WHEEL" "$CTX/"
cp -r src/arasum_ui "$CTX/arasum_ui"
find "$CTX/arasum_ui" -name __pycache__ -type d -prune -exec rm -rf {} +
python -m pip freeze --exclude-editable | grep -v -E '^arasum' > "$CTX/constraints.txt"
cp Dockerfile "$CTX/Dockerfile"
if [ "${1:-}" = "--with-model" ]; then
    cp -r ../phase5_api/model "$CTX/model"
fi
echo "context ready: $CTX"
(cd "$CTX" && sha256sum arasum-1.0.0-py3-none-any.whl)
