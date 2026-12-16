#!/usr/bin/env bash
# Phase 4 pipeline. Usage: bash run_all.sh [quick]
# Full run takes about 3 hours (benchmark). Use laptop on AC power, governor "performance", no other heavy apps.
# Note: the first variant measured in a session was slower in our runs (see reports/PHASE4_FINAL_REPORT.md, section 3).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f .venv/bin/activate ]; then
    echo "ABORT: .venv not found; run setup_env.sh first" >&2
    exit 1
fi
source .venv/bin/activate
case "$(which python)" in
    "$PWD"/.venv/bin/python) ;;
    *) echo "ABORT: python is not from phase4_optimization/.venv: $(which python)" >&2; exit 1 ;;
esac

MODE="${1:-full}"
mkdir -p logs

python scripts/s01_verify.py 2>&1 | tee logs/s01_verify.log
python scripts/s02_data.py 2>&1 | tee logs/s02_data.log
python scripts/s03_export_onnx.py 2>&1 | tee logs/s03_export_onnx.log
python scripts/s04_quantize_onnx.py 2>&1 | tee logs/s04_quantize_onnx.log
python scripts/s04b_fp32_split.py 2>&1 | tee logs/s04b_fp32_split.log
python scripts/s05_ct2_shim.py 2>&1 | tee logs/s05_ct2.log

if [ "$MODE" = "quick" ]; then
    python scripts/s06_bench.py --quick 2>&1 | tee logs/quick_run.log
    python scripts/s08_report.py --quick 2>&1 | tee logs/report_quick.log
    echo "quick mode finished (package step skipped)"
    exit 0
fi

python scripts/s06_bench.py 2>&1 | tee logs/full_run.log
python scripts/s08_report.py 2>&1 | tee logs/report_full.log

# optional: needs internet, git, cmake, g++ (result so far: MBart not supported by the official converter)
bash scripts/s07_gguf_probe.sh 2>&1 | tee logs/gguf_probe.log || echo "GGUF probe failed (optional stage)"

python scripts/s09_package.py ct2_int8 --force 2>&1 | tee logs/package.log
echo "Phase 4 pipeline finished"
