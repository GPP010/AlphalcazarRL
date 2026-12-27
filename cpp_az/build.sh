#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

clang++ -O3 -std=c++17 -ffast-math -mcpu=native \
    -DACCELERATE_NEW_LAPACK \
    -shared -fPIC \
    az_engine.cpp \
    -framework Accelerate \
    -o libalphalcazar_az.dylib

echo "Built $SCRIPT_DIR/libalphalcazar_az.dylib successfully."
