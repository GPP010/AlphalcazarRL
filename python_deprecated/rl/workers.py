import ctypes
import os
import random
from typing import Dict, List, Optional, Tuple, Union
import multiprocessing as mp
import numpy as np

from game.constants import PLAYER_1_ID, PLAYER_2_ID
from game.enums import GameResult
from game.game import Game
from game.placement_move import PlacementMove
from rl.agent import LEAKY_ALPHA
from rl.encoding import (
    ACTION_DIM,
    action_to_placement_move,
    compute_board_potential,
    encode_state,
    get_legal_action_mask,
)

MAX_TURNS = 55
GAMMA = 0.95
GAE_LAMBDA = 0.92

# Opponent tags: int -> RL agent ID, "RAND" -> RandBot, "MM2" -> Minimax D2, "MM3" -> Minimax D3
OpponentId = Union[int, str]

_LIB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "cpp_minmax", "libalphalcazar_minmax.dylib")
)
_MINMAX_LIB = None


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


def _minmax_move_fast(game: Game, player_id: int, depth: int):
    lib = _get_minmax_lib()
    player = game.player_1 if player_id == PLAYER_1_ID else game.player_2
    if lib is None:
        legal = player.get_legal_placement_moves()
        return random.choice(legal) if legal else None

    n = 0
    for tile in game.board.tiles:
        piece = tile.piece
        if piece is not None:
            _BUF_PX[n] = tile.x
            _BUF_PY[n] = tile.y
            _BUF_PT[n] = int(piece.type)
            _BUF_PO[n] = piece.owner_id
            _BUF_PD[n] = int(piece.direction) if piece.direction is not None else 0
            n += 1

    ok = lib.compute_minmax_move(
        depth, 0, player_id, game.starting_player.id,
        1 if game.first_move_executed else 0, game.turns,
        n, _BUF_PX, _BUF_PY, _BUF_PT, _BUF_PO, _BUF_PD,
        ctypes.byref(_OUT_X), ctypes.byref(_OUT_Y), ctypes.byref(_OUT_PT), ctypes.byref(_OUT_SC),
    )
    if not ok:
        return None
    tile = game.board.tiles_by_coordinates_dict[_OUT_X.value][_OUT_Y.value]
    piece = player.pieces[_OUT_PT.value - 1]
    if tile.piece is not None or piece.tile is not None:
        return None
    return PlacementMove(piece, tile, player.board)


def _fast_forward(params: Dict[str, np.ndarray], state: np.ndarray, mask: np.ndarray) -> Tuple[int, float, float]:
    z1 = state @ params["W1"] + params["b1"]
    a1 = np.where(z1 > 0.0, z1, LEAKY_ALPHA * z1)
    z2 = a1 @ params["W2"] + params["b2"]
    a2 = np.where(z2 > 0.0, z2, LEAKY_ALPHA * z2)
    logits = a2 @ params["Wp"] + params["bp"]
    value = float((a2 @ params["Wv"] + params["bv"])[0])

    masked_logits = np.where(mask, logits, -1e9)
    max_l = float(np.max(masked_logits))
    exp_l = np.exp(masked_logits - max_l) * mask
    s = float(np.sum(exp_l))
    if s <= 0.0 or not np.isfinite(s):
        legal = np.flatnonzero(mask)
        act = int(np.random.choice(legal))
        return act, -3.5, value

    probs = exp_l / s
    p64 = probs.astype(np.float64)
    p64 /= p64.sum()
    act = int(np.random.choice(ACTION_DIM, p=p64))
    logp = float(np.log(max(float(probs[act]), 1e-12)))
    return act, logp, value


def _compute_gae(traj: List[Tuple[np.ndarray, np.ndarray, int, float, float, float]], final_outcome: float):
    n = len(traj)
    states = np.empty((n, traj[0][0].shape[0]), dtype=np.float32)
    masks = np.empty((n, ACTION_DIM), dtype=np.bool_)
    actions = np.empty(n, dtype=np.int64)
    logps = np.empty(n, dtype=np.float32)
    values = np.empty(n, dtype=np.float32)
    rewards = np.empty(n, dtype=np.float32)

    for t, (st, mk, act, lp, val, pot) in enumerate(traj):
        states[t] = st
        masks[t] = mk
        actions[t] = act
        logps[t] = lp
        values[t] = val
        if t < n - 1:
            rewards[t] = GAMMA * traj[t + 1][5] - pot
        else:
            rewards[t] = final_outcome - pot

    advs = np.empty(n, dtype=np.float32)
    gae = 0.0
    for t in range(n - 1, -1, -1):
        next_v = 0.0 if t == n - 1 else float(values[t + 1])
        delta = float(rewards[t]) + GAMMA * next_v - float(values[t])
        gae = delta + GAMMA * GAE_LAMBDA * gae
        advs[t] = gae

    returns = advs + values
    return states, masks, actions, logps, returns, advs


def _sample_worker_matchup(py_rng: random.Random, ranked_ids: List[int], stage: int = 1) -> Tuple[OpponentId, OpponentId]:
    """Generational progressive curriculum:
    Stage 1 (Gen 1-4):   30% Rand, 70% Self-Play
    Stage 2 (Gen 5-14):  20% Rand, 40% Self-Play, 40% Minimax D1
    Stage 3 (Gen 15-29): 10% Rand, 30% Self-Play, 30% Minimax D1, 30% Minimax D2
    Stage 4 (Gen 30+):   10% Rand, 30% Self-Play, 50% Minimax D2, 10% Minimax D3
    """
    def _self_pair():
        if py_rng.random() < 0.7 and len(ranked_ids) >= 4:
            i1 = py_rng.randrange(len(ranked_ids))
            lo, hi = max(0, i1 - 3), min(len(ranked_ids) - 1, i1 + 3)
            cands = [i for i in range(lo, hi + 1) if i != i1]
            i2 = py_rng.choice(cands)
            return ranked_ids[i1], ranked_ids[i2]
        a1, a2 = py_rng.sample(ranked_ids, 2)
        return a1, a2

    def _vs(opp: str):
        aid = py_rng.choice(ranked_ids)
        return (aid, opp) if py_rng.random() < 0.5 else (opp, aid)

    r = py_rng.random()
    if stage <= 1:
        return _vs("RAND") if r < 0.30 else _self_pair()
    elif stage == 2:
        if r < 0.20:
            return _vs("RAND")
        if r < 0.60:
            return _self_pair()
        return _vs("MM1")
    elif stage == 3:
        if r < 0.10:
            return _vs("RAND")
        if r < 0.40:
            return _self_pair()
        if r < 0.70:
            return _vs("MM1")
        return _vs("MM2")
    else:
        if r < 0.10:
            return _vs("RAND")
        if r < 0.40:
            return _self_pair()
        if r < 0.90:
            return _vs("MM2")
        return _vs("MM3")


def worker_process_loop(
    worker_id: int,
    weight_queue: mp.Queue,
    result_queue: mp.Queue,
    stop_event: mp.Event,
    pause_event: mp.Event,
    sparring_rate: float,
    games_per_batch: int = 8,
    initial_weights: Optional[Tuple[Dict[int, Dict[str, np.ndarray]], List[int], int]] = None,
):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    py_rng = random.Random(5000 + worker_id)
    np.random.seed(5000 + worker_id)

    if initial_weights is not None:
        weights, ranked_ids, stage = initial_weights
    else:
        weights, ranked_ids, stage = {}, [], 1

    while not stop_event.is_set() and not weights:
        try:
            weights, ranked_ids, stage = weight_queue.get(timeout=0.1)
        except Exception:
            continue

    while not stop_event.is_set():
        if pause_event.is_set():
            stop_event.wait(0.05)
            continue

        while True:
            try:
                weights, ranked_ids, stage = weight_queue.get_nowait()
            except Exception:
                break

        outcomes: List[Tuple[OpponentId, OpponentId, Optional[int], int]] = []
        trajs_by_agent: Dict[int, List[Tuple[np.ndarray, ...]]] = {}

        for _ in range(games_per_batch):
            if stop_event.is_set():
                break

            p1_id, p2_id = _sample_worker_matchup(py_rng, ranked_ids, stage)

            game = Game()
            p1_traj = []
            p2_traj = []
            res = None

            while res is None and game.turns < MAX_TURNS:
                game.first_move_executed = False
                for pid in (game.starting_player.id, game.get_secondary_player().id):
                    player = game.player_1 if pid == PLAYER_1_ID else game.player_2
                    agent_id = p1_id if pid == PLAYER_1_ID else p2_id
                    mask = get_legal_action_mask(game, pid)
                    if mask.any():
                        if agent_id == "RAND":
                            legal = np.flatnonzero(mask)
                            act = int(py_rng.choice(legal))
                            mv = action_to_placement_move(act, player)
                            if mv is not None:
                                mv.execute()
                        elif agent_id == "MM1":
                            mv = _minmax_move_fast(game, pid, depth=1)
                            if mv is not None:
                                mv.execute()
                        elif agent_id == "MM2":
                            mv = _minmax_move_fast(game, pid, depth=2)
                            if mv is not None:
                                mv.execute()
                        elif agent_id == "MM3":
                            mv = _minmax_move_fast(game, pid, depth=3)
                            if mv is not None:
                                mv.execute()
                        else:
                            obs = encode_state(game, pid)
                            pot = compute_board_potential(game, pid)
                            act, lp, val = _fast_forward(weights[int(agent_id)], obs, mask)
                            mv = action_to_placement_move(act, player)
                            if mv is not None:
                                mv.execute()
                            rec = (obs, mask, act, lp, val, pot)
                            if pid == PLAYER_1_ID:
                                p1_traj.append(rec)
                            else:
                                p2_traj.append(rec)
                    game.first_move_executed = True

                game.board.execute_board_movements(game.starting_player.id)
                game.turns += 1
                game.switch_starting_player()
                res = game.get_current_result()

            if res == GameResult.win:
                winner_pid, out1, out2 = PLAYER_1_ID, 1.0, -1.0
            elif res == GameResult.loss:
                winner_pid, out1, out2 = PLAYER_2_ID, -1.0, 1.0
            else:
                winner_pid, out1, out2 = None, -0.25, -0.25

            outcomes.append((p1_id, p2_id, winner_pid, game.turns))
            if isinstance(p1_id, int) and p1_traj:
                trajs_by_agent.setdefault(p1_id, []).append(_compute_gae(p1_traj, out1))
            if isinstance(p2_id, int) and p2_traj:
                trajs_by_agent.setdefault(p2_id, []).append(_compute_gae(p2_traj, out2))

        if outcomes and not stop_event.is_set():
            try:
                result_queue.put((outcomes, trajs_by_agent), timeout=0.2)
            except Exception:
                pass

    try:
        result_queue.cancel_join_thread()
        result_queue.close()
    except Exception:
        pass
