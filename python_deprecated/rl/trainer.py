"""TD(lambda) Residual Afterstate RL Trainer for Alphalcazar.

Learns a pure neural value function V(afterstate) from game outcomes (+1 / -1) only,
with 8-fold dihedral (D4) board symmetry augmentation, diverse randomized openings,
experience replay, and an adaptive curriculum (Random -> MM1 -> MM2 -> MM3 + Self-Play).

Exports directly to `rl_checkpoints/best_model.npz` (compatible with `play.sh` / `RLAgent`).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from collections import deque
import json
import math
import multiprocessing as mp
import random
import time
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from game.constants import PLAYER_1_ID, PLAYER_2_ID
from rl.fast_board import FEAT_DIM, MAX_TURNS, SYMMETRIES, FastBoard
from rl.value_net import (
    Params,
    choose_move_1ply,
    choose_move_2ply,
    minmax_move_fastboard,
    numpy_value_forward,
)

CKPT_DIR = "rl_checkpoints"
TRAIN_CKPT = os.path.join(CKPT_DIR, "res_trainer.pt")
BEST_EXPORT = os.path.join(CKPT_DIR, "best_model.npz")
LOG_PATH = os.path.join(CKPT_DIR, "res_training_log.jsonl")


# ----------------------------------------------------------------------------------------
# Worker functions (NumPy-only, no torch imports in worker processes)
# ----------------------------------------------------------------------------------------
def _worker_init():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _random_fb_move(fb: FastBoard, pid: int, rng: np.random.Generator) -> Optional[Tuple[int, int]]:
    moves = fb.legal_moves(pid)
    return moves[int(rng.integers(len(moves)))] if moves else None


def _opponent_fb_move(
    kind: str,
    fb: FastBoard,
    pid: int,
    rng: np.random.Generator,
    pool: Optional[List[Params]] = None,
    pool_idx: int = 0,
) -> Optional[Tuple[int, int]]:
    if kind == "RAND":
        return _random_fb_move(fb, pid, rng)
    if kind.startswith("MM"):
        mv = minmax_move_fastboard(fb, pid, int(kind[2:]))
        return mv if mv is not None else _random_fb_move(fb, pid, rng)
    if kind == "POOL" and pool:
        p = pool[pool_idx % len(pool)]
        mv, _, _, _ = choose_move_1ply(p, fb, pid, rng=rng, temperature=0.04)
        return mv
    raise ValueError(f"Unknown opponent kind: {kind}")


def play_fast_game(
    params: Params,
    opponent: str,
    agent_pid: int,
    rng: np.random.Generator,
    k_open: int = 0,
    temperature: float = 0.08,
    epsilon: float = 0.04,
    use_2ply: bool = False,
    top_k: int = 10,
    pool: Optional[List[Params]] = None,
    record: bool = True,
) -> Tuple[Dict[int, List[Tuple[np.ndarray, float, bool]]], Optional[int], int]:
    """Play one complete game on FastBoard.
    Returns (records_by_pid, winner_pid_or_None_for_draw, turns).
    """
    fb = FastBoard()
    recs: Dict[int, List[Tuple[np.ndarray, float, bool]]] = {PLAYER_1_ID: [], PLAYER_2_ID: []}
    pool_idx = int(rng.integers(0, 1 << 30)) if pool else 0
    winner: Optional[int] = None

    while fb.turns < MAX_TURNS:
        for pid in (fb.starting_pid, PLAYER_2_ID if fb.starting_pid == PLAYER_1_ID else PLAYER_1_ID):
            if fb.turns < k_open:
                mv = _random_fb_move(fb, pid, rng)
            elif opponent == "SELF" or pid == agent_pid:
                if use_2ply:
                    mv, val, _ = choose_move_2ply(params, fb, pid, top_k=top_k, rng=rng, temperature=temperature)
                    if record and mv is not None:
                        fb_after = fb.copy()
                        res_a = fb_after.step_move(mv[0], pid, mv[1])
                        is_t = res_a is not None
                        feat = fb_after.encode(pid, opponent_to_place=(not fb.first_move_executed))
                        recs[pid].append((feat, val, is_t))
                else:
                    mv, feat, val, is_t = choose_move_1ply(params, fb, pid, rng=rng, temperature=temperature, epsilon=epsilon)
                    if record and mv is not None and feat is not None:
                        recs[pid].append((feat, val, is_t))
            else:
                mv = _opponent_fb_move(opponent, fb, pid, rng, pool, pool_idx)

            res = fb.step_move(mv[0], pid, mv[1]) if mv is not None else fb.step_pass()
            if res is not None:
                winner = None if res == 0 else res
                return recs, winner, fb.turns
    return recs, None, fb.turns


def _lambda_targets(
    recs: List[Tuple[np.ndarray, float, bool]],
    outcome: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute TD(lambda) targets for non-terminal afterstates."""
    feats: List[np.ndarray] = []
    targets: List[float] = []
    g = outcome
    n = len(recs)
    for t in range(n - 1, -1, -1):
        feat, val, is_term = recs[t]
        if t < n - 1:
            next_val = recs[t + 1][1]
            g = (1.0 - lam) * next_val + lam * g
        if not is_term:
            feats.append(feat)
            targets.append(g)
    if not feats:
        return np.zeros((0, FEAT_DIM), np.float32), np.zeros(0, np.float32)
    return np.stack(feats), np.array(targets, dtype=np.float32)


def rollout_worker_batch(args):
    params, pool, n_games, opp_probs, open_prob, temp, eps, lam, draw_r, use_2ply, seed = args
    rng = np.random.default_rng(seed)
    random.seed(seed)
    kinds = list(opp_probs.keys())
    probs = np.array([opp_probs[k] for k in kinds], dtype=np.float64)
    probs /= probs.sum()

    X_list: List[np.ndarray] = []
    Y_list: List[np.ndarray] = []
    stats: Dict[str, List[int]] = {}
    turns_sum = 0

    for _ in range(n_games):
        kind = kinds[int(rng.choice(len(kinds), p=probs))]
        if kind == "POOL" and not pool:
            kind = "SELF"
        agent_pid = PLAYER_1_ID if rng.random() < 0.5 else PLAYER_2_ID
        k_open = int(rng.integers(1, 3)) if rng.random() < open_prob else 0
        recs, winner, turns = play_fast_game(
            params, kind, agent_pid, rng,
            k_open=k_open, temperature=temp, epsilon=eps,
            use_2ply=use_2ply, top_k=8, pool=pool, record=True,
        )
        turns_sum += turns
        sides = (PLAYER_1_ID, PLAYER_2_ID) if kind == "SELF" else (agent_pid,)
        for pid in sides:
            if recs[pid]:
                outcome = draw_r if winner is None else (1.0 if winner == pid else -1.0)
                x, y = _lambda_targets(recs[pid], outcome, lam)
                if len(y) > 0:
                    X_list.append(x)
                    Y_list.append(y)
        if kind != "SELF":
            s = stats.setdefault(kind, [0, 0, 0])
            s[2 if winner is None else (0 if winner == agent_pid else 1)] += 1

    X = np.concatenate(X_list) if X_list else np.zeros((0, FEAT_DIM), np.float32)
    Y = np.concatenate(Y_list) if Y_list else np.zeros(0, np.float32)
    return X, Y, stats, turns_sum


def eval_worker_batch(args) -> List[int]:
    params, opponent, seeds, k_open_fixed, use_2ply, top_k, temp = args
    wld = [0, 0, 0]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        random.seed(seed)
        agent_pid = PLAYER_1_ID if seed % 2 == 0 else PLAYER_2_ID
        k_open = k_open_fixed if k_open_fixed >= 0 else (1 + (seed % 2))
        _, winner, _ = play_fast_game(
            params, opponent, agent_pid, rng,
            k_open=k_open, temperature=temp, epsilon=0.0,
            use_2ply=use_2ply, top_k=top_k, record=False,
        )
        wld[2 if winner is None else (0 if winner == agent_pid else 1)] += 1
    return wld


# ----------------------------------------------------------------------------------------
# Curriculum & Export Helpers
# ----------------------------------------------------------------------------------------
CURRICULUM_MIXES = {
    1: {"RAND": 0.25, "SELF": 0.40, "MM1": 0.35},
    2: {"SELF": 0.30, "POOL": 0.15, "MM1": 0.20, "MM2": 0.35},
    3: {"SELF": 0.25, "POOL": 0.15, "MM2": 0.50, "MM3": 0.10},
    4: {"SELF": 0.25, "POOL": 0.15, "MM2": 0.40, "MM3": 0.20},
}

CURRICULUM_LABELS = {
    1: "F1 Warmup (1-ply): 25% Rand | 40% Self | 35% MM-D1",
    2: "F2 TD-Leaf (2-ply): 45% Self/Pool | 20% D1 | 35% D2",
    3: "F3 TD-Leaf (2-ply): 40% Self/Pool | 50% D2 | 10% D3",
    4: "F4 TD-Leaf (2-ply): 40% Self/Pool | 40% D2 | 20% D3",
}


def pct(wld: List[int]) -> float:
    return (wld[0] + 0.5 * wld[2]) / max(1, sum(wld)) * 100.0


def export_best_npz(params: Params, path: str, elo: float, generation: int, name: str = "ResVal-RL"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload: Dict[str, np.ndarray] = {f"param_{k}": v for k, v in params.items()}
    payload["model_type"] = np.array(["afterstate_res"])
    payload["agent_name"] = np.array([name])
    payload["meta"] = np.array([elo, generation, 0, 0, 0, generation], dtype=np.float64)
    np.savez(path, **payload)


# ----------------------------------------------------------------------------------------
# Trainer Class (used both headless and by rl_arena.py)
# ----------------------------------------------------------------------------------------
class ResValueTrainer:
    def __init__(
        self,
        hidden: int = 256,
        num_blocks: int = 2,
        buffer_size: int = 150_000,
        lr: float = 7e-4,
        lr_min: float = 8e-5,
        weight_decay: float = 1e-4,
        lam: float = 0.70,
        open_prob: float = 0.70,
        draw_reward: float = -0.1,
        num_workers: Optional[int] = None,
        seed: int = 42,
    ):
        import torch
        from rl.value_net import build_torch_value_net

        self._torch = torch
        torch.manual_seed(seed)
        torch.set_num_threads(2)

        self.hidden = hidden
        self.num_blocks = num_blocks
        self.buffer_size = buffer_size
        self.lr = lr
        self.lr_min = lr_min
        self.lam = lam
        self.open_prob = open_prob
        self.draw_reward = draw_reward
        self.seed = seed

        cpu_cnt = os.cpu_count() or 4
        self.num_workers = num_workers if num_workers is not None else max(2, min(9, cpu_cnt - 1))

        self.net = build_torch_value_net(hidden=hidden, num_blocks=num_blocks)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        self.perms = torch.from_numpy(np.stack(SYMMETRIES))

        self.bufX = np.zeros((buffer_size, FEAT_DIM), dtype=np.float32)
        self.bufY = np.zeros(buffer_size, dtype=np.float32)
        self.buf_n = 0
        self.buf_ptr = 0

        self.iteration = 0
        self.total_games = 0
        self.curriculum_stage = 1
        self.best_score = -1.0
        self.last_loss = 0.0
        self.snapshots: Deque[Params] = deque(maxlen=12)
        self.recent_wr: Dict[str, Deque[float]] = {k: deque(maxlen=1500) for k in ("RAND", "MM1", "MM2", "MM3", "POOL")}

        self._pool: Optional[mp.pool.Pool] = None

    def start_pool(self):
        if self._pool is None:
            ctx = mp.get_context("spawn")
            self._pool = ctx.Pool(self.num_workers, initializer=_worker_init)

    def close_pool(self):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def get_params(self) -> Params:
        return self.net.export_numpy_params()

    def _current_lr(self, max_iters: int = 1500) -> float:
        frac = min(1.0, self.iteration / float(max(1, max_iters)))
        return self.lr_min + 0.5 * (self.lr - self.lr_min) * (1.0 + math.cos(math.pi * frac))

    def step_iteration(
        self,
        games_per_iter: int = 180,
        train_steps: int = 40,
        batch_size: int = 1024,
        max_iters: int = 1000,
    ) -> dict:
        self.start_pool()
        t0 = time.time()
        frac = min(1.0, self.iteration / float(max(1, max_iters)))
        use_2ply = self.curriculum_stage >= 2
        if use_2ply:
            temp = 0.08 + (0.015 - 0.08) * frac
            eps = 0.0
            eff_games = games_per_iter
        else:
            temp = 0.12
            eps = 0.05
            eff_games = games_per_iter * 2
        params = self.get_params()
        opp_probs = CURRICULUM_MIXES[self.curriculum_stage]
        per_worker = max(1, eff_games // self.num_workers)
        pool_list = list(self.snapshots)

        jobs = [
            (
                params, pool_list, per_worker, opp_probs, self.open_prob,
                temp, eps, self.lam, self.draw_reward, use_2ply,
                self.seed * 100_003 + self.iteration * 97 + w,
            )
            for w in range(self.num_workers)
        ]
        results = self._pool.map(rollout_worker_batch, jobs)
        t_roll = time.time() - t0

        new_samples = 0
        for X, Y, st, _ in results:
            n = len(Y)
            if n > 0:
                idx = (self.buf_ptr + np.arange(n)) % self.buffer_size
                self.bufX[idx] = X
                self.bufY[idx] = Y
                self.buf_ptr = (self.buf_ptr + n) % self.buffer_size
                self.buf_n = min(self.buffer_size, self.buf_n + n)
                new_samples += n
            for k, (w, l, d) in st.items():
                if k in self.recent_wr:
                    self.recent_wr[k].extend([1.0] * w + [0.0] * l + [0.5] * d)

        games_this_iter = per_worker * self.num_workers
        self.total_games += games_this_iter

        # Update LR (cosine schedule)
        cur_lr = self._current_lr(max_iters)
        for pg in self.opt.param_groups:
            pg["lr"] = cur_lr

        # Train with 8-fold D4 symmetry augmentation
        torch = self._torch
        losses = []
        if self.buf_n >= batch_size:
            for _ in range(train_steps):
                idx = np.random.randint(0, self.buf_n, batch_size)
                x = torch.from_numpy(self.bufX[idx])
                y = torch.from_numpy(self.bufY[idx])
                sym = torch.randint(0, 8, (batch_size,))
                x = torch.gather(x, 1, self.perms[sym])
                loss = torch.nn.functional.mse_loss(self.net(x), y)
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()
                losses.append(float(loss.detach()))
        self.last_loss = float(np.mean(losses)) if losses else 0.0

        if self.iteration % 20 == 0:
            self.snapshots.append(self.get_params())

        self.iteration += 1
        return {
            "iter": self.iteration,
            "games": self.total_games,
            "games_per_sec": games_this_iter / max(time.time() - t0, 1e-4),
            "roll_sec": t_roll,
            "loss": self.last_loss,
            "temp": temp,
            "lr": cur_lr,
            "buf_n": self.buf_n,
        }

    def evaluate(
        self,
        opponent: str,
        n_games: int = 200,
        k_open: int = -1,
        use_2ply: bool = True,
        top_k: int = 12,
        temp: float = 0.0,
        seed_offset: int = 80_000,
    ) -> List[int]:
        self.start_pool()
        params = self.get_params()
        seeds = list(range(seed_offset, seed_offset + n_games))
        chunks = [seeds[i::self.num_workers] for i in range(self.num_workers)]
        res = self._pool.map(
            eval_worker_batch,
            [(params, opponent, c, k_open, use_2ply, top_k, temp) for c in chunks if c],
        )
        return [sum(r[i] for r in res) for i in range(3)]

    def full_eval(self, n_rnd: int = 200) -> dict:
        ev = {
            "rand_2ply": self.evaluate("RAND", 60, -1, use_2ply=True, top_k=10),
            "mm1_2ply": self.evaluate("MM1", 100, -1, use_2ply=True, top_k=10),
            "mm2_std": self.evaluate("MM2", 2, 0, use_2ply=True, top_k=12),
            "mm2_rnd_1ply": self.evaluate("MM2", n_rnd, -1, use_2ply=False),
            "mm2_rnd_2ply": self.evaluate("MM2", n_rnd, -1, use_2ply=True, top_k=12),
        }
        # Composite score prioritizes true generalisation vs MM2 (random openings + std)
        ev["score"] = (
            0.55 * pct(ev["mm2_rnd_2ply"])
            + 0.30 * pct(ev["mm2_rnd_1ply"])
            + 0.15 * pct(ev["mm2_std"])
        )
        # Adaptive curriculum advancement
        if self.curriculum_stage == 1 and (self.iteration >= 20 or pct(ev["mm1_2ply"]) >= 35.0):
            self.curriculum_stage = 2
        elif self.curriculum_stage == 2 and pct(ev["mm2_rnd_2ply"]) >= 48.0:
            self.curriculum_stage = 3
        elif self.curriculum_stage == 3 and pct(ev["mm2_rnd_2ply"]) >= 68.0:
            self.curriculum_stage = 4
        return ev

    def save_checkpoint(self, path: str = TRAIN_CKPT):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._torch.save(
            {
                "net": self.net.state_dict(),
                "opt": self.opt.state_dict(),
                "iter": self.iteration,
                "games": self.total_games,
                "stage": self.curriculum_stage,
                "best": self.best_score,
                "hidden": self.hidden,
                "blocks": self.num_blocks,
                "snapshots": list(self.snapshots),
            },
            path,
        )

    def load_checkpoint(self, path: str = TRAIN_CKPT) -> bool:
        if not os.path.exists(path):
            return False
        ck = self._torch.load(path, weights_only=False)
        self.net.load_state_dict(ck["net"])
        self.opt.load_state_dict(ck["opt"])
        self.iteration = int(ck["iter"])
        self.total_games = int(ck["games"])
        self.curriculum_stage = int(ck.get("stage", 1))
        self.best_score = float(ck.get("best", -1.0))
        self.snapshots.clear()
        self.snapshots.extend(ck.get("snapshots", []))
        return True

    def export_best(self, path: str = BEST_EXPORT, elo: float = 1500.0):
        export_best_npz(self.get_params(), path, elo=elo, generation=self.iteration, name="ResVal-RL")


def main():
    ap = argparse.ArgumentParser(description="Train Alphalcazar Residual Afterstate RL Agent")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--games-per-iter", type=int, default=180)
    ap.add_argument("--train-steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--target", type=float, default=75.0, help="Target random-opening 2-ply winrate vs MM2")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    trainer = ResValueTrainer(
        hidden=args.hidden,
        num_blocks=args.blocks,
        lr=args.lr,
        num_workers=args.workers,
        seed=args.seed,
    )

    if args.eval_only:
        d = np.load(BEST_EXPORT)
        p = {k[len("param_"):]: d[k] for k in d.files if k.startswith("param_")}
        trainer.net.load_numpy_params(p)
        ev = trainer.full_eval(n_rnd=400)
        mm3 = trainer.evaluate("MM3", 100, -1, use_2ply=True, top_k=12)
        ev["mm3_rnd_2ply"] = mm3
        print(json.dumps(ev, indent=2))
        trainer.close_pool()
        return

    if args.resume and trainer.load_checkpoint():
        print(f"Resumed at iter {trainer.iteration} ({trainer.total_games} games, stage F{trainer.curriculum_stage}, best {trainer.best_score:.1f})")

    try:
        while trainer.iteration < args.iters:
            info = trainer.step_iteration(
                games_per_iter=args.games_per_iter,
                train_steps=args.train_steps,
                batch_size=args.batch,
                max_iters=args.iters,
            )
            it = info["iter"]
            if it % 5 == 0 or it == 1:
                def _rwr(k):
                    dq = trainer.recent_wr[k]
                    return f"{100.0 * sum(dq) / len(dq):5.1f}" if dq else "  nan"
                print(
                    f"[it {it:4d} F{trainer.curriculum_stage}] games {info['games']:7d} "
                    f"({info['games_per_sec']:5.0f} g/s) | train MM1 {_rwr('MM1')} MM2 {_rwr('MM2')} "
                    f"RAND {_rwr('RAND')} | loss {info['loss']:.3f} lr {info['lr']:.1e}",
                    flush=True,
                )

            if it % args.eval_every == 0 or it == args.iters:
                ev = trainer.full_eval(n_rnd=200)
                ev.update({"iter": it, "games": trainer.total_games, "stage": trainer.curriculum_stage, "time": time.time()})
                with open(LOG_PATH, "a") as f:
                    f.write(json.dumps(ev) + "\n")
                tag = ""
                if ev["score"] > trainer.best_score:
                    trainer.best_score = ev["score"]
                    elo_est = 1200.0 + 4.0 * pct(ev["mm2_rnd_2ply"])
                    trainer.export_best(BEST_EXPORT, elo=elo_est)
                    tag = "*BEST*"
                print(
                    f"  EVAL it {it:4d} (F{trainer.curriculum_stage}): "
                    f"MM2-std {ev['mm2_std']} | MM2-rnd 2ply {pct(ev['mm2_rnd_2ply']):5.1f}% {ev['mm2_rnd_2ply']} "
                    f"| 1ply {pct(ev['mm2_rnd_1ply']):5.1f}% | MM1 {pct(ev['mm1_2ply']):5.1f}% "
                    f"| RAND {pct(ev['rand_2ply']):5.1f}% | score {ev['score']:.1f} {tag}",
                    flush=True,
                )
                trainer.save_checkpoint()
                if pct(ev["mm2_rnd_2ply"]) >= args.target and ev["mm2_std"][0] == 2:
                    print(f"TARGET REACHED: {pct(ev['mm2_rnd_2ply']):.1f}% vs MM2 (random openings) & 2-0 standard!")
                    break
    finally:
        trainer.close_pool()


if __name__ == "__main__":
    main()
