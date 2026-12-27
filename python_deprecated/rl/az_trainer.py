"""Pure AlphaZero Self-Play Trainer for Alphalcazar (C++17 MCTS + PyTorch ResAZNet).

100% self-play from random weights:
  - ZERO Minimax in training (Minimax D1/D2/D3/D4 is ONLY used as an external benchmark).
  - ZERO hand-crafted board evaluation heuristics.
  - Exact 8-fold dihedral (D4) symmetry augmentation for both board states and policies.
  - KataGo Playout Cap Randomization (deep full searches for crisp policy targets + fast searches for volume).
  - Exports directly to `rl_checkpoints/best_model.npz` (compatible with `./play.sh`).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import math
import multiprocessing as mp
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from game.constants import PLAYER_1_ID, PLAYER_2_ID
from rl.az_bridge import (
    ACTION_DIM,
    ACTION_SYMMETRIES,
    FEAT_DIM,
    STATE_SYMMETRIES,
    Params,
    action_to_cell_ptype,
    build_torch_az_net,
    load_weights_to_cpp,
    search_move_cpp,
    selfplay_batch_cpp,
)
from rl.fast_board import MAX_TURNS, FastBoard
from rl.value_net import minmax_move_fastboard

CKPT_DIR = "rl_checkpoints"
AZ_TRAIN_CKPT = os.path.join(CKPT_DIR, "az_trainer.pt")
BEST_EXPORT = os.path.join(CKPT_DIR, "best_model.npz")
AZ_LOG_PATH = os.path.join(CKPT_DIR, "az_training_log.jsonl")


# ----------------------------------------------------------------------------------------
# External Read-Only Benchmark Workers (AlphaZero MCTS vs Minimax D1/D2/D3/D4 or Random)
# ----------------------------------------------------------------------------------------
def _eval_worker_init():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def _mm_move_with_threads(fb: FastBoard, pid: int, depth: int, multi: int = 0) -> Optional[Tuple[int, int]]:
    if multi == 0:
        return minmax_move_fastboard(fb, pid, depth)
    import ctypes
    from rl.fast_board import VALID_CELLS
    from rl.value_net import _get_minmax_lib

    lib = _get_minmax_lib()
    if lib is None:
        return None
    arr = ctypes.c_int * 25
    px, py, pt, po, pd = arr(), arr(), arr(), arr(), arr()
    ox, oy, opt, osc = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    n = 0
    for c in VALID_CELLS:
        v = fb.cells[c]
        if v:
            px[n], py[n], pt[n], po[n], pd[n] = c // 5, c % 5, (v >> 2) & 7, 1 if (v >> 5) == 0 else 2, (v & 3) + 1
            n += 1
    ok = lib.compute_minmax_move(
        depth, multi, pid, fb.starting_pid, 1 if fb.first_move_executed else 0, fb.turns,
        n, px, py, pt, po, pd, ctypes.byref(ox), ctypes.byref(oy), ctypes.byref(opt), ctypes.byref(osc),
    )
    return (ox.value * 5 + oy.value, opt.value) if ok else None


def _eval_single_chunk(args) -> List[int]:
    """Play a list of evaluation games against opponent ('RAND', 'MM1', 'MM2', 'MM3', 'MM4').
    Returns [wins, losses, draws] for the AlphaZero agent.
    """
    params, opponent, seeds, k_open_mode, num_sims, c_puct, mm_multi = args
    load_weights_to_cpp(params)
    wld = [0, 0, 0]

    for seed in seeds:
        rng = random.Random(seed)
        fb = FastBoard()
        agent_pid = PLAYER_1_ID if (seed % 2 == 0) else PLAYER_2_ID
        k_open = k_open_mode if k_open_mode >= 0 else (1 + (seed % 2))
        winner: Optional[int] = None

        while fb.turns < MAX_TURNS:
            for pid in (fb.starting_pid, PLAYER_2_ID if fb.starting_pid == PLAYER_1_ID else PLAYER_1_ID):
                legal = fb.legal_moves(pid)
                if not legal:
                    res = fb.step_pass()
                elif fb.turns < k_open:
                    mv = rng.choice(legal)
                    res = fb.step_move(mv[0], pid, mv[1])
                elif pid == agent_pid:
                    act, _, _ = search_move_cpp(
                        fb, num_sims=num_sims, c_puct=c_puct, temperature=0.0, vl_batch=8, seed=seed * 31 + fb.turns
                    )
                    if act >= 0:
                        cell, pt = action_to_cell_ptype(act)
                        res = fb.step_move(cell, pid, pt)
                    else:
                        res = fb.step_pass()
                else:
                    if opponent == "RAND":
                        mv = rng.choice(legal)
                    else:
                        depth = int(opponent[2:])
                        mv = _mm_move_with_threads(fb, pid, depth, multi=mm_multi)
                        if mv is None:
                            mv = rng.choice(legal)
                    res = fb.step_move(mv[0], pid, mv[1])

                if res is not None:
                    winner = None if res == 0 else res
                    break
            if winner is not None or fb.turns >= MAX_TURNS:
                break

        if winner is None:
            wld[2] += 1
        elif winner == agent_pid:
            wld[0] += 1
        else:
            wld[1] += 1
    return wld


def pct(wld: List[int]) -> float:
    return (wld[0] + 0.5 * wld[2]) / max(1, sum(wld)) * 100.0


def export_az_best_npz(params: Params, path: str, elo: float, generation: int, name: str = "AlphaZero-RL"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload: Dict[str, np.ndarray] = {f"param_{k}": v for k, v in params.items()}
    payload["model_type"] = np.array(["alphazero_res"])
    payload["agent_name"] = np.array([name])
    payload["meta"] = np.array([elo, generation, 0, 0, 0, generation], dtype=np.float64)
    np.savez(path, **payload)


# ----------------------------------------------------------------------------------------
# Pure AlphaZero Trainer
# ----------------------------------------------------------------------------------------
class AlphaZeroTrainer:
    def __init__(
        self,
        hidden: int = 256,
        num_blocks: int = 4,
        buffer_size: int = 220_000,
        lr: float = 1.2e-3,
        lr_min: float = 1e-4,
        weight_decay: float = 1e-4,
        num_threads: Optional[int] = None,
        seed: int = 42,
    ):
        import torch

        self._torch = torch
        torch.manual_seed(seed)
        torch.set_num_threads(4)
        self.device = torch.device("cpu")

        self.hidden = hidden
        self.num_blocks = num_blocks
        self.buffer_size = buffer_size
        self.lr = lr
        self.lr_min = lr_min
        self.seed = seed

        cpu_cnt = os.cpu_count() or 4
        self.num_threads = num_threads if num_threads is not None else max(2, min(8, cpu_cnt - 2))

        self.net = build_torch_az_net(hidden=hidden, num_blocks=num_blocks).to(self.device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)

        self.state_perms = torch.from_numpy(np.stack(STATE_SYMMETRIES)).to(self.device)
        self.action_perms = torch.from_numpy(np.stack(ACTION_SYMMETRIES)).to(self.device)

        # Circular experience replay buffer (pure self-play trajectories)
        self.buf_S = np.zeros((buffer_size, FEAT_DIM), dtype=np.float32)
        self.buf_P = np.zeros((buffer_size, ACTION_DIM), dtype=np.float32)
        self.buf_W = np.zeros(buffer_size, dtype=np.float32)
        self.buf_V = np.zeros(buffer_size, dtype=np.float32)
        self.buf_n = 0
        self.buf_ptr = 0

        self.iteration = 0
        self.total_games = 0
        self.total_samples = 0
        self.best_score = -1.0
        self.last_pol_loss = 0.0
        self.last_val_loss = 0.0
        self.last_total_loss = 0.0
        self.last_avg_turns = 0.0

        self._eval_pool: Optional[mp.pool.Pool] = None
        load_weights_to_cpp(self.get_params())

    def start_eval_pool(self):
        if self._eval_pool is None:
            ctx = mp.get_context("spawn")
            self._eval_pool = ctx.Pool(self.num_threads, initializer=_eval_worker_init)

    def close(self):
        if self._eval_pool is not None:
            self._eval_pool.close()
            self._eval_pool.join()
            self._eval_pool = None

    def get_params(self) -> Params:
        return self.net.export_numpy_params()

    def _current_lr(self, max_iters: int) -> float:
        frac = min(1.0, self.iteration / float(max(1, max_iters)))
        return self.lr_min + 0.5 * (self.lr - self.lr_min) * (1.0 + math.cos(math.pi * frac))

    def step_iteration(
        self,
        games_per_iter: int = 256,
        sims_full: int = 400,
        sims_fast: int = 200,
        full_prob: float = 0.50,
        c_puct: float = 1.5,
        train_steps: int = 40,
        batch_size: int = 1024,
        max_iters: int = 400,
    ) -> dict:
        t0 = time.time()
        params = self.get_params()
        load_weights_to_cpp(params)

        # 1. Pure Self-Play in C++17 MCTS (zero minimax, zero heuristics!)
        states, policies, pol_w, values, stats = selfplay_batch_cpp(
            num_games=games_per_iter,
            num_threads=self.num_threads,
            batch_games_per_thread=32,
            sims_full=sims_full,
            sims_fast=sims_fast,
            full_prob=full_prob,
            c_puct=c_puct,
            dir_alpha=0.30,
            dir_eps=0.15,
            temp_plies=2,
            temp_late=0.04,
            draw_value=0.0,
            seed=self.seed * 1_000_003 + self.iteration * 131,
        )
        t_sp = time.time() - t0

        n = len(values)
        if n > 0:
            idx = (self.buf_ptr + np.arange(n)) % self.buffer_size
            self.buf_S[idx] = states
            self.buf_P[idx] = policies
            self.buf_W[idx] = pol_w
            self.buf_V[idx] = values
            self.buf_ptr = (self.buf_ptr + n) % self.buffer_size
            self.buf_n = min(self.buffer_size, self.buf_n + n)
            self.total_samples += n

        self.total_games += games_per_iter
        self.last_avg_turns = stats["total_turns"] / float(max(1, games_per_iter))

        # 2. Train Policy + Value network on Apple M4 MPS GPU with 8-fold D4 symmetries
        t1 = time.time()
        cur_lr = self._current_lr(max_iters)
        for pg in self.opt.param_groups:
            pg["lr"] = cur_lr

        torch = self._torch
        F = torch.nn.functional
        pol_losses, val_losses = [], []

        window = min(self.buf_n, max(25_000, min(self.buffer_size, int(0.35 * self.total_samples))))
        if window >= batch_size:
            self.net.train()
            for _ in range(train_steps):
                offsets = np.random.randint(0, window, batch_size)
                bidx = (self.buf_ptr - 1 - offsets) % self.buffer_size
                s = torch.from_numpy(self.buf_S[bidx]).to(self.device)
                p = torch.from_numpy(self.buf_P[bidx]).to(self.device)
                pw = torch.from_numpy(self.buf_W[bidx]).to(self.device)
                v_tgt = torch.from_numpy(self.buf_V[bidx]).to(self.device)

                # Apply random dihedral D4 symmetry simultaneously to 665-dim state and 60-dim policy!
                sym = torch.randint(0, 8, (batch_size,), device=self.device)
                s = torch.gather(s, 1, self.state_perms[sym])
                p = torch.gather(p, 1, self.action_perms[sym])

                logits, v_pred = self.net(s)
                log_probs = F.log_softmax(logits, dim=-1)
                ce_per = -(p * log_probs).sum(dim=-1)
                pw_sum = pw.sum().clamp_min(1.0)
                pol_loss = (ce_per * pw).sum() / pw_sum
                val_loss = F.mse_loss(v_pred, v_tgt)
                loss = pol_loss + 1.5 * val_loss

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()

                pol_losses.append(float(pol_loss.detach()))
                val_losses.append(float(val_loss.detach()))

        t_tr = time.time() - t1
        self.last_pol_loss = float(np.mean(pol_losses)) if pol_losses else 0.0
        self.last_val_loss = float(np.mean(val_losses)) if val_losses else 0.0
        self.last_total_loss = self.last_pol_loss + 1.5 * self.last_val_loss
        self.iteration += 1

        # Push updated weights to C++ engine immediately
        load_weights_to_cpp(self.get_params())

        return {
            "iter": self.iteration,
            "games": self.total_games,
            "samples": n,
            "buf_n": self.buf_n,
            "games_per_sec": games_per_iter / max(time.time() - t0, 1e-4),
            "sp_sec": t_sp,
            "tr_sec": t_tr,
            "pol_loss": self.last_pol_loss,
            "val_loss": self.last_val_loss,
            "lr": cur_lr,
            "avg_turns": self.last_avg_turns,
            "p1_wins": stats["p1_wins"],
            "p2_wins": stats["p2_wins"],
            "draws": stats["draws"],
        }

    def evaluate_vs(
        self,
        opponent: str,
        n_games: int = 20,
        k_open: int = -1,
        num_sims: int = 800,
        c_puct: float = 1.5,
        seed_offset: int = 90_000,
    ) -> List[int]:
        """External benchmark vs RAND / MM1 / MM2 / MM3 / MM4."""
        params = self.get_params()
        seeds = list(range(seed_offset, seed_offset + n_games))
        # For tiny game counts against slow MM4, run sequentially with C++ multithreaded MM4
        if opponent == "MM4" and n_games <= 4:
            return _eval_single_chunk((params, opponent, seeds, k_open, num_sims, c_puct, 1))
        self.start_eval_pool()
        chunks = [seeds[i::self.num_threads] for i in range(self.num_threads)]
        jobs = [(params, opponent, c, k_open, num_sims, c_puct, 0) for c in chunks if c]
        res = self._eval_pool.map(_eval_single_chunk, jobs)
        return [sum(r[i] for r in res) for i in range(3)]

    def benchmark_suite(self, include_d4: bool = False, num_sims: int = 1200) -> dict:
        ev = {
            "mm1_std": self.evaluate_vs("MM1", 2, 0, num_sims=num_sims),
            "mm1_rnd": self.evaluate_vs("MM1", 24, -1, num_sims=num_sims),
            "mm2_std": self.evaluate_vs("MM2", 2, 0, num_sims=num_sims),
            "mm2_rnd": self.evaluate_vs("MM2", 32, -1, num_sims=num_sims),
            "mm3_std": self.evaluate_vs("MM3", 2, 0, num_sims=num_sims),
            "mm3_rnd": self.evaluate_vs("MM3", 24, -1, num_sims=num_sims),
        }
        ev["score"] = (
            0.15 * pct(ev["mm1_rnd"])
            + 0.35 * pct(ev["mm2_rnd"])
            + 0.40 * pct(ev["mm3_rnd"])
            + 0.10 * pct(ev["mm3_std"])
        )
        if include_d4:
            d4_sims = max(num_sims, 1600)
            ev["mm4_std"] = self.evaluate_vs("MM4", 2, 0, num_sims=d4_sims)
            ev["mm4_rnd"] = self.evaluate_vs("MM4", 8, -1, num_sims=d4_sims)
        return ev

    def save_checkpoint(self, path: str = AZ_TRAIN_CKPT):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._torch.save(
            {
                "net": self.net.state_dict(),
                "opt": self.opt.state_dict(),
                "iter": self.iteration,
                "games": self.total_games,
                "samples": self.total_samples,
                "best": self.best_score,
                "in_dim": FEAT_DIM,
                "hidden": self.hidden,
                "blocks": self.num_blocks,
            },
            path,
        )

    def load_checkpoint(self, path: str = AZ_TRAIN_CKPT) -> bool:
        if not os.path.exists(path):
            return False
        ck = self._torch.load(path, map_location=self.device, weights_only=False)
        if ck.get("hidden") != self.hidden or ck.get("blocks") != self.num_blocks or ck.get("in_dim", 339) != FEAT_DIM:
            return False
        self.net.load_state_dict(ck["net"])
        self.opt.load_state_dict(ck["opt"])
        self.iteration = int(ck["iter"])
        self.total_games = int(ck["games"])
        self.total_samples = int(ck.get("samples", 0))
        self.best_score = float(ck.get("best", -1.0))
        load_weights_to_cpp(self.get_params())
        return True

    def export_best(self, path: str = BEST_EXPORT, elo: float = 1600.0):
        export_az_best_npz(self.get_params(), path, elo=elo, generation=self.iteration, name="AlphaZero-RL")


def main():
    ap = argparse.ArgumentParser(description="Pure AlphaZero Self-Play Trainer for Alphalcazar")
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--games-per-iter", type=int, default=256)
    ap.add_argument("--sims-full", type=int, default=400)
    ap.add_argument("--sims-fast", type=int, default=200)
    ap.add_argument("--full-prob", type=float, default=0.50)
    ap.add_argument("--train-steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-d4-every", type=int, default=100)
    ap.add_argument("--eval-sims", type=int, default=4800)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    trainer = AlphaZeroTrainer(
        hidden=args.hidden,
        num_blocks=args.blocks,
        lr=args.lr,
        num_threads=args.threads,
        seed=args.seed,
    )

    if args.eval_only:
        d = np.load(BEST_EXPORT)
        p = {k[len("param_"):]: d[k] for k in d.files if k.startswith("param_")}
        trainer.net.load_numpy_params(p)
        load_weights_to_cpp(p)
        print(f"Evaluating {BEST_EXPORT} with {args.eval_sims} MCTS sims (D4 with {max(args.eval_sims, 1200)} sims)...", flush=True)
        ev = trainer.benchmark_suite(include_d4=True, num_sims=args.eval_sims)
        print(json.dumps(ev, indent=2), flush=True)
        trainer.close()
        return

    if args.resume and trainer.load_checkpoint():
        print(f"Resumed AlphaZero at iter {trainer.iteration} ({trainer.total_games:,} self-play games)", flush=True)

    try:
        while trainer.iteration < args.iters:
            info = trainer.step_iteration(
                games_per_iter=args.games_per_iter,
                sims_full=args.sims_full,
                sims_fast=args.sims_fast,
                full_prob=args.full_prob,
                train_steps=args.train_steps,
                batch_size=args.batch,
                max_iters=args.iters,
            )
            it = info["iter"]
            if it == 1 or it % 5 == 0:
                print(
                    f"[AZ it {it:4d}] selfplay {info['games']:7d}g ({info['games_per_sec']:5.0f} g/s, "
                    f"sp {info['sp_sec']:.2f}s tr {info['tr_sec']:.2f}s) | "
                    f"pol {info['pol_loss']:.3f} val {info['val_loss']:.3f} | "
                    f"avgT {info['avg_turns']:.1f} P1/P2 {info['p1_wins']}/{info['p2_wins']} lr {info['lr']:.1e}",
                    flush=True,
                )

            if it % args.eval_every == 0 or it == args.iters:
                do_d4 = (it % args.eval_d4_every == 0) or (it == args.iters)
                t_ev = time.time()
                ev = trainer.benchmark_suite(include_d4=do_d4, num_sims=args.eval_sims)
                ev_sec = time.time() - t_ev
                ev.update({"iter": it, "games": trainer.total_games, "time": time.time()})
                with open(AZ_LOG_PATH, "a") as f:
                    f.write(json.dumps(ev) + "\n")

                # Save checkpoint and export whenever composite score improves
                tag = ""
                if ev["score"] > trainer.best_score:
                    trainer.best_score = ev["score"]
                    elo_est = 1200.0 + 3.0 * pct(ev["mm2_rnd"]) + 4.0 * pct(ev["mm3_rnd"])
                    if "mm4_rnd" in ev:
                        elo_est += 3.0 * pct(ev["mm4_rnd"])
                    trainer.export_best(BEST_EXPORT, elo=elo_est)
                    tag = "*BEST*"
                trainer.save_checkpoint()

                d4_str = ""
                if do_d4:
                    d4_str = f" | D4-std {ev['mm4_std']} D4-rnd {pct(ev['mm4_rnd']):5.1f}% {ev['mm4_rnd']}"
                print(
                    f"  EVAL it {it:4d} ({ev_sec:.1f}s): "
                    f"D1 {pct(ev['mm1_rnd']):5.1f}% (std {ev['mm1_std']}) | "
                    f"D2 {pct(ev['mm2_rnd']):5.1f}% (std {ev['mm2_std']}) | "
                    f"D3 {pct(ev['mm3_rnd']):5.1f}% (std {ev['mm3_std']})"
                    f"{d4_str} {tag}",
                    flush=True,
                )
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
