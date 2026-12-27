#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || echo /usr/bin/python3)}"

# Build native C++17 engines if not compiled yet
if [[ ! -f "$SCRIPT_DIR/cpp_minmax/libalphalcazar_minmax.dylib" ]]; then
    "$SCRIPT_DIR/cpp_minmax/build.sh"
fi
if [[ ! -f "$SCRIPT_DIR/cpp_az/libalphalcazar_az.dylib" ]]; then
    "$SCRIPT_DIR/cpp_az/build.sh"
fi

cd "$SCRIPT_DIR/python_deprecated"

exec "$PYTHON_BIN" display_game.py "$@"
