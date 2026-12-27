# AlphalcazarRL

> **Based on [glecko/alphalcazar](https://github.com/glecko/alphalcazar)** by **Alejandro Muelas (`@glecko`)** (with contributions from `@IrisBC` and `@LordFiddlebottom`), implementing the **Advanced Tic Tac Toe** board game invented by **Adrià Balcazar**.

An AlphaZero-style reinforcement learning engine, interactive Pygame arena, and C++17 Minimax benchmark built on top of the original Alphalcazar game engine.

![Pygame board](docs/images/pygame_ui.png)

> See [docs/RULES.md](docs/RULES.md) for the complete game rules (numbered pieces 1–5, edge placement, chain pushing with piece #1 and bulldozer #4, and end-of-round win evaluation).

## What This Project Adds

Building on top of [`glecko/alphalcazar`](https://github.com/glecko/alphalcazar), **AlphalcazarRL** adds:

- **Pure Self-Play AlphaZero Engine (`cpp_az/`)**: C++17 PUCT MCTS paired with a batched residual policy/value network accelerated via **Apple Accelerate (AMX)** (`cpp_az/az_engine.cpp`). Zero Minimax guidance and zero hand-crafted board evaluation heuristics are used during training.
- **D4 Symmetry & Playout Cap Randomization (`python_deprecated/rl/az_trainer.py`)**: PyTorch training loop with a `665`-feature state encoding (current board + official 1-step movement projection), exact 8-fold dihedral (D4) state/policy augmentation, and KataGo-style playout cap randomization.
- **Standalone C++17 Minimax Bridge (`cpp_minmax/`)**: Preserves the upstream C++17 Minimax implementation wrapped via a thread-safe C bridge (`minmax_bridge.cpp`) with stubbed `fmt`/`spdlog` headers and `build.sh` for standalone compilation — used both as a playable opponent and as an external read-only benchmark (D1–D4).
- **Playable UI & Live Training Lab (`python_deprecated/`)**:
  - `./play.sh` launches the updated Pygame menu to play **Human vs Human**, **Human vs AlphaZero RL**, **Human vs Minimax (D1–D5)**, or **AI vs AI**.
  - `./train.sh` launches the 6-arena live self-play visualizer (`rl_arena.py`), or run headless training with `./train.sh --headless`.

## Requirements

- **macOS (Apple Silicon recommended)** with Clang (`clang++`, C++17) and the **Accelerate** framework (required by `cpp_az/build.sh`).
- **Python 3.9+** with packages listed in [`requirements.txt`](requirements.txt): `numpy`, `pygame`, `torch`.

```bash
pip install -r requirements.txt
```

## Quick Start

Both launcher scripts automatically compile any missing native `.dylib` libraries (`cpp_az/build.sh` and `cpp_minmax/build.sh`) before starting. You can override the interpreter with `PYTHON_BIN=/path/to/python3`.

### Play

```bash
./play.sh
```

Select player types (Human, RL AI loaded from `python_deprecated/rl_checkpoints/best_model.npz`, or C++ Minimax depth 1–5) from the Pygame menu.

### Train (Live Visual Lab)

```bash
./train.sh
```

### Train (Headless)

```bash
./train.sh --headless --iters 400 --games-per-iter 256 --resume
```

Common flags in `python_deprecated/rl/az_trainer.py`:
- `--iters`, `--games-per-iter`, `--sims-full`, `--sims-fast`, `--full-prob`
- `--hidden` (default `256`), `--blocks` (default `4`), `--batch` (default `1024`), `--lr` (default `1.2e-3`)
- `--eval-every`, `--eval-d4-every`, `--eval-sims` (default `4800`)
- `--threads`, `--resume`, `--eval-only`, `--seed`

### Build Native Engines Manually

```bash
./cpp_az/build.sh
./cpp_minmax/build.sh
```

## Measured Results

All numbers below come directly from the recorded logs in `python_deprecated/rl_checkpoints/` (no extrapolations).

### AlphaZero Self-Play (`az_training_log.jsonl`)

Model exported to `best_model.npz` (`alphazero_res`, `hidden=256`, `blocks=4`, `665`-dim input, `60`-dim policy head):

| Iteration | Self-Play Games | vs Minimax D1 (std / rnd) | vs Minimax D2 (std / rnd) | vs Minimax D3 (std / rnd) | Composite Score |
| ---: | ---: | :---: | :---: | :---: | ---: |
| 60 | 15,360 | 2–0–0 / 22–2–0 (91.7%) | 2–0–0 / 25–7–0 (78.1%) | 2–0–0 / 16–8–0 (66.7%) | 77.76 |
| 120 | 30,720 | 2–0–0 / 21–3–0 (87.5%) | 2–0–0 / 24–8–0 (75.0%) | 2–0–0 / 18–6–0 (75.0%) | 79.38 |

*Records are W–L–D. Composite score = `0.15 * MM1_rnd + 0.35 * MM2_rnd + 0.40 * MM3_rnd + 0.10 * MM3_std`. **Minimax D4 has not yet been benchmarked or beaten** in the recorded training logs.*

### Earlier Value-Network Experiment (`afterstate_run1.log`)

Archived in `afterstate_model.npz` / `afterstate_trainer.pt` (~808,920 games). Peak evaluation at iteration 2,980: standard vs MM2 `2–0–0`, random-opening vs MM2 `30.5%` (`122–278–0`), stochastic MM2 `99.5%`, random-opening vs MM1 `38.5%`, score `58.1`.

## Project Structure

```text
AlphalcazarRL/
├── play.sh                        # Builds native libs if needed and launches Pygame play menu
├── train.sh                       # Builds native libs if needed and launches RL Arena or headless trainer
├── requirements.txt               # Python dependencies (numpy, pygame, torch)
├── docs/
│   ├── RULES.md                   # Complete game rules (from glecko/alphalcazar)
│   └── images/pygame_ui.png       # Board screenshot (from glecko/alphalcazar)
├── cpp_az/
│   ├── az_engine.cpp              # C++17 PUCT MCTS + Apple Accelerate (AMX) residual network
│   └── build.sh                   # Builds libalphalcazar_az.dylib
├── cpp_minmax/
│   ├── game/                      # C++17 game rules engine (from glecko/alphalcazar)
│   ├── minmax/                    # C++17 Minimax search & evaluation (from glecko/alphalcazar)
│   ├── util/                      # ThreadPool, StaticVector, logging helpers (from glecko/alphalcazar)
│   ├── stubs/                     # Minimal fmt / spdlog header stubs
│   ├── minmax_bridge.cpp          # extern "C" bridge with thread-local state cache
│   └── build.sh                   # Builds libalphalcazar_minmax.dylib
└── python_deprecated/
    ├── display_game.py            # Updated Pygame UI with player/AI/depth selector menu
    ├── rl_arena.py                # 6-arena live AlphaZero training visualizer
    ├── game/                      # Python game state & rules (from glecko/alphalcazar)
    ├── ui/                        # Pygame rendering helpers (from glecko/alphalcazar)
    ├── strategies/                # Human input and ctypes C++ Minimax wrapper
    ├── rl/                        # AlphaZero trainer, C++ bridge, fast board, legacy value-net trainers
    └── rl_checkpoints/            # Trained models, resumable trainer states, and JSONL/text logs
```

### Checkpoints Included (`python_deprecated/rl_checkpoints/`)

| File | Description |
| :--- | :--- |
| `best_model.npz` | Latest exported AlphaZero policy/value model loaded by `./play.sh` (~2.8 MB) |
| `az_trainer.pt` | Resumable PyTorch AlphaZero training state + optimizer (~8.3 MB) |
| `az_training_log.jsonl` | Benchmark log for the AlphaZero run |
| `afterstate_model.npz` / `afterstate_trainer.pt` / `afterstate_log.jsonl` / `afterstate_run1.log` | Archived afterstate value-net experiment |
| `res_trainer.pt` / `res_training_log.jsonl` / `res_run1.log` / `res_run2.log` | Archived residual value-net experiment |
| `mm_trainer.pt` / `mm_training_log.jsonl` / `train_run1.log` | Archived baseline training experiment |

## Known Limitations

- `cpp_az/az_engine.cpp` links against macOS **Accelerate** (`-framework Accelerate`) and builds with `-mcpu=native`; porting to Linux/Windows requires replacing the BLAS calls (e.g., OpenBLAS).
- In-app Pygame labels in `display_game.py` and `rl_arena.py` are currently in Spanish.
- Older experiment checkpoints and legacy trainers are kept under `python_deprecated/` for reproducibility and comparison.

## Credits & Attribution

- **Original Repository**: This project is based on **[glecko/alphalcazar](https://github.com/glecko/alphalcazar)** by **Alejandro Muelas (`@glecko`)**, with upstream contributions by `@IrisBC` and `@LordFiddlebottom`.
  - Upstream components retained from `glecko/alphalcazar`: game rules & documentation (`docs/RULES.md`, `docs/images/pygame_ui.png`), base Python game/UI (`python_deprecated/game/`, `python_deprecated/ui/`), and core C++17 Minimax engine (`cpp_minmax/game/`, `cpp_minmax/minmax/`, `cpp_minmax/util/`).
  - As of the reference commit, `glecko/alphalcazar` did not include a license file, so no separate license is applied to this repository.
- **Game Design**: Advanced Tic Tac Toe (*Alphalcazar*) was invented by **Adrià Balcazar**.
- **RL / AlphaZero Extensions**: The C++17 PUCT MCTS + Accelerate engine (`cpp_az/`), pure self-play training pipeline (`python_deprecated/rl/`), standalone C++ Minimax bridge (`cpp_minmax/minmax_bridge.cpp`, `stubs/`, `build.sh`), interactive Pygame RL Arena (`rl_arena.py`), and updated launchers (`play.sh`, `train.sh`) were built by **Gerard Portillo Pujol** (`@GPP010`).
