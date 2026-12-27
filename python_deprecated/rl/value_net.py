"""Residual Afterstate Value Network (PyTorch training + fast NumPy inference) and neural search.

Zero hand-crafted heuristics: the agent learns V(afterstate) purely from game outcomes (+1/-1)
with 8-fold dihedral (D4) board symmetry augmentation.
"""
from __future__ import annotations

import ctypes
import os
from typing import Dict, List, Optional, Tuple
import numpy as np

from game.constants import PLAYER_1_ID, PLAYER_2_ID
from rl.fast_board import FEAT_DIM, VALID_CELLS, FastBoard

LEAKY_ALPHA = 0.05
Params = Dict[str, np.ndarray]

# Direct C++ minimax bridge for FastBoard (avoids Python Game/Tile overhead)
_LIB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "cpp_minmax", "libalphalcazar_minmax.dylib")
)
_MINMAX_LIB = None
_ARR25 = ctypes.c_int * 25
_BUF_PX = _ARR25()
_BUF_PY = _ARR25()
_BUF_PT = _ARR25()
_BUF_PO = _ARR25()
_BUF_PD = _ARR25()
_OUT_X = ctypes.c_int(0)
_OUT_Y = ctypes.c_int(0)
_OUT_PT = ctypes.c_int(0)
_OUT_SC = ctypes.c_int(0)


def _get_minmax_lib():
    global _MINMAX_LIB
    if _MINMAX_LIB is None and os.path.exists(_LIB_PATH):
        lib = ctypes.CDLL(_LIB_PATH)
        lib.compute_minmax_move.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        lib.compute_minmax_move.restype = ctypes.c_int
        _MINMAX_LIB = lib
    return _MINMAX_LIB


def minmax_move_fastboard(fb: FastBoard, pid: int, depth: int) -> Optional[Tuple[int, int]]:
    """Call C++ minimax directly from a FastBoard. Returns (cell_idx, piece_type) or None."""
    lib = _get_minmax_lib()
    if lib is None:
        return None
    cells = fb.cells
    n = 0
    for c in VALID_CELLS:
        v = cells[c]
        if v:
            _BUF_PX[n] = c // 5
            _BUF_PY[n] = c % 5
            _BUF_PT[n] = (v >> 2) & 7
            _BUF_PO[n] = PLAYER_1_ID if (v >> 5) == 0 else PLAYER_2_ID
            _BUF_PD[n] = (v & 3) + 1  # Direction enum is 1..4 (north..west)
            n += 1
    ok = lib.compute_minmax_move(
        depth, 0, pid, fb.starting_pid,
        1 if fb.first_move_executed else 0, fb.turns,
        n, _BUF_PX, _BUF_PY, _BUF_PT, _BUF_PO, _BUF_PD,
        ctypes.byref(_OUT_X), ctypes.byref(_OUT_Y), ctypes.byref(_OUT_PT), ctypes.byref(_OUT_SC),
    )
    if not ok:
        return None
    return (_OUT_X.value * 5 + _OUT_Y.value, _OUT_PT.value)


# ----------------------------------------------------------------------------------------
# Pure NumPy inference (exact match to ResValueNet in PyTorch)
# ----------------------------------------------------------------------------------------
def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _lrelu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, LEAKY_ALPHA * x)


def numpy_value_forward(params: Params, x: np.ndarray) -> np.ndarray:
    """Evaluate value network on batch x of shape (N, FEAT_DIM) -> (N,) in [-1, 1]."""
    h = _lrelu(_ln(x @ params["stem_W"] + params["stem_b"], params["stem_ln_w"], params["stem_ln_b"]))
    b = 0
    while f"b{b}_W1" in params:
        r = _lrelu(_ln(h @ params[f"b{b}_W1"] + params[f"b{b}_b1"], params[f"b{b}_ln1_w"], params[f"b{b}_ln1_b"]))
        r = _ln(r @ params[f"b{b}_W2"] + params[f"b{b}_b2"], params[f"b{b}_ln2_w"], params[f"b{b}_ln2_b"])
        h = _lrelu(h + r)
        b += 1
    out = h @ params["head_W"] + params["head_b"]
    return np.tanh(out[..., 0])


# ----------------------------------------------------------------------------------------
# Neural Move Selection (1-ply afterstate & 2-ply full-turn neural lookahead)
# ----------------------------------------------------------------------------------------
def choose_move_1ply(
    params: Params,
    fb: FastBoard,
    me: int,
    rng: Optional[np.random.Generator] = None,
    temperature: float = 0.0,
    epsilon: float = 0.0,
) -> Tuple[Optional[Tuple[int, int]], Optional[np.ndarray], float, bool]:
    """Select move by evaluating all legal 1-ply afterstates with V(s).
    Returns (move, chosen_feat, chosen_val, is_terminal).
    """
    moves, feats, term = fb.afterstates(me)
    if not moves:
        return None, None, 0.0, False
    vals = numpy_value_forward(params, feats)
    vals = np.where(np.isnan(term), vals, term)

    if rng is not None and epsilon > 0.0 and rng.random() < epsilon:
        i = int(rng.integers(len(moves)))
    elif rng is not None and temperature > 0.0:
        z = (vals - vals.max()) / temperature
        p = np.exp(z)
        p /= p.sum()
        i = int(rng.choice(len(moves), p=p))
    else:
        i = int(np.argmax(vals))
    return moves[i], feats[i], float(vals[i]), not np.isnan(term[i])


def choose_move_2ply(
    params: Params,
    fb: FastBoard,
    me: int,
    top_k: int = 12,
    rng: Optional[np.random.Generator] = None,
    temperature: float = 0.0,
) -> Tuple[Optional[Tuple[int, int]], float, List[Tuple[Tuple[int, int], float]]]:
    """Select move with 1-turn (2-ply) pure neural search using ONLY learned V(s).
    - As 2nd mover: exact 1-ply afterstate evaluation over all legal moves.
    - As 1st mover: ranks legal moves by 1-ply V(s), then for top_k candidates evaluates
      opponent's best reply (maximizing opponent's 1-ply V / immediate win) and picks
      the move maximizing our worst-case post-turn value.
    Returns (best_move, best_value, top3_list).
    """
    moves, feats, term = fb.afterstates(me)
    if not moves:
        return None, 0.0, []
    vals = numpy_value_forward(params, feats)
    vals = np.where(np.isnan(term), vals, term)

    if fb.first_move_executed:
        order = np.argsort(vals)[::-1]
        best_i = int(order[0])
        if rng is not None and temperature > 0.0:
            z = (vals - vals.max()) / temperature
            p = np.exp(z)
            p /= p.sum()
            best_i = int(rng.choice(len(moves), p=p))
        top3 = [(moves[int(i)], float(vals[int(i)])) for i in order[:3]]
        return moves[best_i], float(vals[best_i]), top3

    # 1st mover: 2-ply neural lookahead over top_k candidates
    opp = PLAYER_2_ID if me == PLAYER_1_ID else PLAYER_1_ID
    k = min(top_k, len(moves))
    cand_indices = np.argsort(vals)[::-1][:k]
    cand_scores = np.empty(k, dtype=np.float32)

    for ci, idx in enumerate(cand_indices):
        cell, pt = moves[int(idx)]
        fb1 = fb.copy()
        fb1.step_move(cell, me, pt)
        opp_moves, opp_feats, opp_term = fb1.afterstates(opp)
        if not opp_moves:
            # Opponent has all 5 pieces on board and must pass -> resolve turn
            fb2 = fb1.copy()
            res = fb2.step_pass()
            if res is not None:
                cand_scores[ci] = 0.0 if res == 0 else (1.0 if res == me else -1.0)
            else:
                cand_scores[ci] = float(numpy_value_forward(params, fb2.encode(me, False)[None, :])[0])
        else:
            ov = numpy_value_forward(params, opp_feats)
            ov = np.where(np.isnan(opp_term), ov, opp_term)
            # Zero-sum: opponent picks max(ov), so our value is -max(ov)
            cand_scores[ci] = -float(np.max(ov))

    order = np.argsort(cand_scores)[::-1]
    if rng is not None and temperature > 0.0:
        z = (cand_scores - cand_scores.max()) / temperature
        p = np.exp(z)
        p /= p.sum()
        pick = int(rng.choice(k, p=p))
    else:
        pick = int(order[0])
    best_move = moves[int(cand_indices[pick])]
    best_val = float(cand_scores[pick])
    top3 = [(moves[int(cand_indices[int(j)])], float(cand_scores[int(j)])) for j in order[:3]]
    return best_move, best_val, top3


# ----------------------------------------------------------------------------------------
# PyTorch Residual Value Network (imported lazily so workers don't need torch)
# ----------------------------------------------------------------------------------------
def build_torch_value_net(hidden: int = 256, num_blocks: int = 2):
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

    class ResValueNet(nn.Module):
        def __init__(self, in_dim: int = FEAT_DIM, dim: int = hidden, blocks: int = num_blocks):
            super().__init__()
            self.dim = dim
            self.num_blocks = blocks
            self.stem = nn.Linear(in_dim, dim)
            self.stem_ln = nn.LayerNorm(dim)
            self.blocks = nn.ModuleList([ResBlock(dim) for _ in range(blocks)])
            self.head = nn.Linear(dim, 1)
            nn.init.orthogonal_(self.head.weight, 0.1)
            nn.init.zeros_(self.head.bias)

        def forward(self, x):
            h = F.leaky_relu(self.stem_ln(self.stem(x)), LEAKY_ALPHA)
            for blk in self.blocks:
                h = blk(h)
            return torch.tanh(self.head(h)).squeeze(-1)

        def export_numpy_params(self) -> Params:
            g = lambda t: t.detach().cpu().numpy().astype(np.float32).copy()
            p: Params = {
                "stem_W": g(self.stem.weight.T),
                "stem_b": g(self.stem.bias),
                "stem_ln_w": g(self.stem_ln.weight),
                "stem_ln_b": g(self.stem_ln.bias),
                "head_W": g(self.head.weight.T),
                "head_b": g(self.head.bias),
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
                self.head.weight.copy_(torch.from_numpy(p["head_W"].T))
                self.head.bias.copy_(torch.from_numpy(p["head_b"]))
                for i, blk in enumerate(self.blocks):
                    blk.fc1.weight.copy_(torch.from_numpy(p[f"b{i}_W1"].T))
                    blk.fc1.bias.copy_(torch.from_numpy(p[f"b{i}_b1"]))
                    blk.ln1.weight.copy_(torch.from_numpy(p[f"b{i}_ln1_w"]))
                    blk.ln1.bias.copy_(torch.from_numpy(p[f"b{i}_ln1_b"]))
                    blk.fc2.weight.copy_(torch.from_numpy(p[f"b{i}_W2"].T))
                    blk.fc2.bias.copy_(torch.from_numpy(p[f"b{i}_b2"]))
                    blk.ln2.weight.copy_(torch.from_numpy(p[f"b{i}_ln2_w"]))
                    blk.ln2.bias.copy_(torch.from_numpy(p[f"b{i}_ln2_b"]))

    return ResValueNet(FEAT_DIM, hidden, num_blocks)
