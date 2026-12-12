#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
python scripts/s01_verify.py
python scripts/s02_data.py
python scripts/s03_export_onnx.py
python scripts/s04_quantize_onnx.py
python scripts/s05_ct2.py || echo "CT2 failed (optional stage)"
python scripts/s06_bench.py
python scripts/s08_report.py
bash scripts/s07_gguf_probe.sh || true