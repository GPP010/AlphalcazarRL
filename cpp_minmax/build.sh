#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

clang++ -O3 -std=c++17 -pthread -shared -fPIC \
    -Igame/include \
    -Iminmax/include \
    -Iutil/include \
    -Istubs \
    minmax_bridge.cpp \
    game/src/game/Board.cpp \
    game/src/game/Coordinates.cpp \
    game/src/game/Game.cpp \
    game/src/game/PlacementMove.cpp \
    game/src/game/Tile.cpp \
    minmax/src/minmax/BoardEvaluation.cpp \
    minmax/src/minmax/LegalMovements.cpp \
    minmax/src/minmax/MinMaxStrategy.cpp \
    util/src/util/ThreadPool.cpp \
    -o libalphalcazar_minmax.dylib

echo "Built $SCRIPT_DIR/libalphalcazar_minmax.dylib successfully."
