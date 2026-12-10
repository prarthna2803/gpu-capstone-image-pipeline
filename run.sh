#!/usr/bin/env bash
# Build and run the capstone pipeline.
# Apple Silicon (no nvcc): PyTorch MPS GPU path.
# NVIDIA workstation / Coursera lab: CUDA C++ path when nvcc + OpenCV exist.
#
# Examples:
#   ./run.sh
#   ./run.sh --input data/sipi_4.2.03_mandrill.png --iterations 30
#   ./run.sh --help
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data output bin

if [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi

if command -v nvcc >/dev/null 2>&1 && (pkg-config --exists opencv4 || pkg-config --exists opencv); then
  echo "[run.sh] NVIDIA toolchain detected. Building CUDA binary..."
  make cuda
  ./bin/capstone_pipeline.exe "$@" | tee output/execution.log
else
  echo "[run.sh] Using Apple Silicon / PyTorch GPU path with ${PYTHON}"
  "${PYTHON}" src/run_apple_gpu.py "$@"
fi

echo
echo "Execution complete. Artifacts in output/:"
ls -lh output/
