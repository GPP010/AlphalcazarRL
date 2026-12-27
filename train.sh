#!/usr/bin/env bash
set -euo pipefail

# Optimize Apple Accelerate / OpenMP for multi-process workers on Apple Silicon
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || echo /usr/bin/python3)}"

# Build native C++17 engines if not compiled yet
if [[ ! -f "$SCRIPT_DIR/cpp_az/libalphalcazar_az.dylib" ]]; then
    "$SCRIPT_DIR/cpp_az/build.sh"
fi
if [[ ! -f "$SCRIPT_DIR/cpp_minmax/libalphalcazar_minmax.dylib" ]]; then
    "$SCRIPT_DIR/cpp_minmax/build.sh"
fi

cd "$SCRIPT_DIR/python_deprecated"

if [[ "${1:-}" == "--headless" ]]; then
    shift
    exec "$PYTHON_BIN" -m rl.az_trainer "$@"
fi

exec "$PYTHON_BIN" rl_arena.py "$@"
