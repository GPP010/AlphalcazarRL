"""Python bridge + PyTorch ResAZNet + D4 state/action symmetries for the C++17 AlphaZero engine."""
from __future__ import annotations

import ctypes
import os
from typing import Dict, List, Optional, Tuple
import numpy as np

from rl.fast_board import (
    DIR_DX,
    DIR_DY,
    FEAT_DIM as BASE_FEAT_DIM,
    N_CELLS,
    N_CH,
    N_LINE_CH,
    N_LINES,
    PERIM_CELLS,
    SYMMETRIES as BASE_STATE_SYMMETRIES,
    VALID_CELLS,
    FastBoard,
)

PROJ_DIM = N_CELLS * N_CH + N_LINES * N_LINE_CH  # 326
FEAT_DIM = BASE_FEAT_DIM + PROJ_DIM              # 665 (current board + official 1-step movement projection)
STATE_SYMMETRIES: List[np.ndarray] = [
    np.concatenate([s, BASE_FEAT_DIM + s[:PROJ_DIM]]) for s in BASE_STATE_SYMMETRIES
]

ACTION_DIM = 60
LEAKY_ALPHA = 0.05
Params = Dict[str, np.ndarray]

_LIB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "cpp_az", "libalphalcazar_az.dylib")
)
_AZ_LIB = None


def _build_action_symmetries() -> List[np.ndarray]:
    """Build 8 exact dihedral (D4) permutations for the 60-dim action/policy vector.
    Matches the exact rotation/flip order of STATE_SYMMETRIES in rl/fast_board.py.
    """
    mats = []
    for rot in range(4):
        for flip in (False, True):
            m = np.eye(2, dtype=int)
            r = np.array([[0, -1], [1, 0]], dtype=int)
            for _ in range(rot):
                m = r @ m
            if flip:
                m = np.array([[-1, 0], [0, 1]], dtype=int) @ m
            mats.append(m)

    perim_to_idx = {c: i for i, c in enumerate(PERIM_CELLS)}
    perms: List[np.ndarray] = []
    for m in mats:
        perm = np.arange(ACTION_DIM, dtype=np.int64)
        for pi, cell in enumerate(PERIM_CELLS):
            x, y = divmod(cell, 5)
            nx, ny = (m @ np.array([x - 2, y - 2])) + 2
            nc = int(nx) * 5 + int(ny)
            pj = perim_to_idx[nc]
            # Destination action pj*5 + k gets value from source pi*5 + k
            for k in range(5):
                perm[pj * 5 + k] = pi * 5 + k
        perms.append(perm)
    return perms


ACTION_SYMMETRIES: List[np.ndarray] = _build_action_symmetries()


def get_az_lib():
    global _AZ_LIB
    if _AZ_LIB is None:
        if not os.path.exists(_LIB_PATH):
            raise FileNotFoundError(
                f"AlphaZero native library not found at {_LIB_PATH}. Run cpp_az/build.sh first."
            )
        lib = ctypes.CDLL(_LIB_PATH)

        lib.az_load_weights.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_int,
        ]
        lib.az_load_weights.restype = ctypes.c_int

        lib.az_eval_batch.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]
        lib.az_eval_batch.restype = ctypes.c_int

        lib.az_step_and_encode.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.az_step_and_encode.restype = ctypes.c_int

        lib.az_search_move.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]
        lib.az_search_move.restype = ctypes.c_int

        lib.az_selfplay_batch.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_float, ctypes.c_float,
            ctypes.c_uint32, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.az_selfplay_batch.restype = ctypes.c_int

        _AZ_LIB = lib
    return _AZ_LIB


def infer_arch_from_params(params: Params) -> Tuple[int, int]:
    hidden = int(params["stem_W"].shape[1])
    num_blocks = 0
    while f"b{num_blocks}_W1" in params:
        num_blocks += 1
    return hidden, num_blocks


def flatten_params_for_cpp(params: Params) -> Tuple[np.ndarray, int, int]:
    hidden, num_blocks = infer_arch_from_params(params)
    chunks: List[np.ndarray] = [
        params["stem_W"].ravel(),
        params["stem_b"].ravel(),
        params["stem_ln_w"].ravel(),
        params["stem_ln_b"].ravel(),
    ]
    for bi in range(num_blocks):
        chunks.extend([
            params[f"b{bi}_W1"].ravel(),
            params[f"b{bi}_b1"].ravel(),
            params[f"b{bi}_ln1_w"].ravel(),
            params[f"b{bi}_ln1_b"].ravel(),
            params[f"b{bi}_W2"].ravel(),
            params[f"b{bi}_b2"].ravel(),
            params[f"b{bi}_ln2_w"].ravel(),
            params[f"b{bi}_ln2_b"].ravel(),
        ])
    chunks.extend([
        params["pol_W"].ravel(),
        params["pol_b"].ravel(),
        params["val_W"].ravel(),
        params["val_b"].ravel(),
    ])
    flat = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
    return flat, hidden, num_blocks


def load_weights_to_cpp(params: Params) -> None:
    lib = get_az_lib()
    flat, hidden, num_blocks = flatten_params_for_cpp(params)
    ok = lib.az_load_weights(
        hidden,
        num_blocks,
        flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        flat.size,
    )
    if not ok:
        raise RuntimeError(f"az_load_weights failed (hidden={hidden}, blocks={num_blocks}, size={flat.size})")


def eval_batch_cpp(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lib = get_az_lib()
    Xc = np.ascontiguousarray(X, dtype=np.float32)
    B = Xc.shape[0]
    logits = np.empty((B, ACTION_DIM), dtype=np.float32)
    values = np.empty(B, dtype=np.float32)
    ok = lib.az_eval_batch(
        Xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        B,
        logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if not ok:
        raise RuntimeError("az_eval_batch failed (weights not loaded?)")
    return logits, values


def search_move_cpp(
    fb: FastBoard,
    num_sims: int = 800,
    c_puct: float = 1.5,
    temperature: float = 0.0,
    vl_batch: int = 16,
    seed: int = 0,
) -> Tuple[int, float, np.ndarray]:
    """Run native C++ PUCT MCTS from FastBoard `fb`. Returns (action_idx_or_-1, root_val, policy60)."""
    lib = get_az_lib()
    cells = np.ascontiguousarray(fb.cells, dtype=np.uint8)
    root_val = ctypes.c_float(0.0)
    pol = np.zeros(ACTION_DIM, dtype=np.float32)
    act = lib.az_search_move(
        cells.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(fb.starting_pid),
        1 if fb.first_move_executed else 0,
        int(fb.turns),
        int(num_sims),
        float(c_puct),
        float(temperature),
        int(vl_batch),
        int(seed & 0xFFFFFFFF),
        ctypes.byref(root_val),
        pol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return int(act), float(root_val.value), pol


def action_to_cell_ptype(action: int) -> Tuple[int, int]:
    return PERIM_CELLS[action // 5], (action % 5) + 1


def selfplay_batch_cpp(
    num_games: int,
    num_threads: int = 8,
    batch_games_per_thread: int = 32,
    sims_full: int = 240,
    sims_fast: int = 64,
    full_prob: float = 0.35,
    c_puct: float = 1.5,
    dir_alpha: float = 0.30,
    dir_eps: float = 0.25,
    temp_plies: int = 4,
    temp_late: float = 0.12,
    draw_value: float = 0.0,
    seed: int = 42,
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    lib = get_az_lib()
    cap = max_samples if max_samples is not None else max(4096, num_games * 115)
    states = np.empty((cap, FEAT_DIM), dtype=np.float32)
    policies = np.empty((cap, ACTION_DIM), dtype=np.float32)
    pol_weights = np.empty(cap, dtype=np.float32)
    values = np.empty(cap, dtype=np.float32)
    stats4 = np.zeros(4, dtype=np.int32)

    n = lib.az_selfplay_batch(
        int(num_games),
        int(num_threads),
        int(batch_games_per_thread),
        int(sims_full),
        int(sims_fast),
        float(full_prob),
        float(c_puct),
        float(dir_alpha),
        float(dir_eps),
        int(temp_plies),
        float(temp_late),
        float(draw_value),
        int(seed & 0xFFFFFFFF),
        int(cap),
        states.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        policies.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pol_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        stats4.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    stats = {
        "p1_wins": int(stats4[0]),
        "p2_wins": int(stats4[1]),
        "draws": int(stats4[2]),
        "total_turns": int(stats4[3]),
    }
    return states[:n], policies[:n], pol_weights[:n], values[:n], stats


# ----------------------------------------------------------------------------------------
# PyTorch Residual Policy+Value Network (imported lazily)
# ----------------------------------------------------------------------------------------
def build_torch_az_net(hidden: int = 256, num_blocks: int = 3):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.fc1 = nn.Linear(dim, dim)
            self.ln1 = nn.LayerNorm(dim)
            self.fc2 = nn.Linear(dim, dim)
            self.ln2 = nn.LayerNorm(dim)

        def forward(self, x):
            r = F.leaky_relu(self.ln1(self.fc1(x)), LEAKY_ALPHA)
            r = self.ln2(self.fc2(r))
            return F.leaky_relu(x + r, LEAKY_ALPHA)

    class ResAZNet(nn.Module):
        def __init__(self, in_dim: int = FEAT_DIM, dim: int = hidden, blocks: int = num_blocks):
            super().__init__()
            self.dim = dim
            self.num_blocks = blocks
            self.stem = nn.Linear(in_dim, dim)
            self.stem_ln = nn.LayerNorm(dim)
            self.blocks = nn.ModuleList([ResBlock(dim) for _ in range(blocks)])
            self.pol = nn.Linear(dim, ACTION_DIM)
            self.val = nn.Linear(dim, 1)
            nn.init.orthogonal_(self.pol.weight, 0.05)
            nn.init.zeros_(self.pol.bias)
            nn.init.orthogonal_(self.val.weight, 0.1)
            nn.init.zeros_(self.val.bias)

        def forward(self, x):
            h = F.leaky_relu(self.stem_ln(self.stem(x)), LEAKY_ALPHA)
            for blk in self.blocks:
                h = blk(h)
            return self.pol(h), torch.tanh(self.val(h)).squeeze(-1)

        def export_numpy_params(self) -> Params:
            g = lambda t: t.detach().cpu().numpy().astype(np.float32).copy()
            p: Params = {
                "stem_W": g(self.stem.weight.T),
                "stem_b": g(self.stem.bias),
                "stem_ln_w": g(self.stem_ln.weight),
                "stem_ln_b": g(self.stem_ln.bias),
                "pol_W": g(self.pol.weight.T),
                "pol_b": g(self.pol.bias),
                "val_W": g(self.val.weight.T),
                "val_b": g(self.val.bias),
            }
            for i, blk in enumerate(self.blocks):
                p[f"b{i}_W1"] = g(blk.fc1.weight.T)
                p[f"b{i}_b1"] = g(blk.fc1.bias)
                p[f"b{i}_ln1_w"] = g(blk.ln1.weight)
                p[f"b{i}_ln1_b"] = g(blk.ln1.bias)
                p[f"b{i}_W2"] = g(blk.fc2.weight.T)
                p[f"b{i}_b2"] = g(blk.fc2.bias)
                p[f"b{i}_ln2_w"] = g(blk.ln2.weight)
                p[f"b{i}_ln2_b"] = g(blk.ln2.bias)
            return p

        def load_numpy_params(self, p: Params):
            with torch.no_grad():
                self.stem.weight.copy_(torch.from_numpy(p["stem_W"].T))
                self.stem.bias.copy_(torch.from_numpy(p["stem_b"]))
                self.stem_ln.weight.copy_(torch.from_numpy(p["stem_ln_w"]))
                self.stem_ln.bias.copy_(torch.from_numpy(p["stem_ln_b"]))
                self.pol.weight.copy_(torch.from_numpy(p["pol_W"].T))
                self.pol.bias.copy_(torch.from_numpy(p["pol_b"]))
                self.val.weight.copy_(torch.from_numpy(p["val_W"].T))
                self.val.bias.copy_(torch.from_numpy(p["val_b"]))
                for i, blk in enumerate(self.blocks):
                    blk.fc1.weight.copy_(torch.from_numpy(p[f"b{i}_W1"].T))
                    blk.fc1.bias.copy_(torch.from_numpy(p[f"b{i}_b1"]))
                    blk.ln1.weight.copy_(torch.from_numpy(p[f"b{i}_ln1_w"]))
                    blk.ln1.bias.copy_(torch.from_numpy(p[f"b{i}_ln1_b"]))
                    blk.fc2.weight.copy_(torch.from_numpy(p[f"b{i}_W2"].T))
                    blk.fc2.bias.copy_(torch.from_numpy(p[f"b{i}_b2"]))
                    blk.ln2.weight.copy_(torch.from_numpy(p[f"b{i}_ln2_w"]))
                    blk.ln2.bias.copy_(torch.from_numpy(p[f"b{i}_ln2_b"]))

    return ResAZNet(FEAT_DIM, hidden, num_blocks)
