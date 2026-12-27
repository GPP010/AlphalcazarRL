from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import os
import random
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np

from game.constants import PLAYER_1_ID, PLAYER_2_ID
from game.enums import GameResult
from game.game import Game
from game.placement_move import PlacementMove
from rl.agent import RLAgent
from rl.az_bridge import action_to_cell_ptype, load_weights_to_cpp, search_move_cpp
from rl.az_trainer import AZ_TRAIN_CKPT, BEST_EXPORT, AlphaZeroTrainer, pct
from rl.fast_board import FastBoard
from rl.value_net import minmax_move_fastboard

MAX_TURNS_PER_GAME = 55


def _action_to_label(act: int) -> str:
    cell, ptype = action_to_cell_ptype(act)
    x, y = divmod(cell, 5)
    return f"#{ptype}@({x},{y})"


def _move_tuple_to_placement(game: Game, pid: int, mv: Optional[Tuple[int, int]]) -> Optional[PlacementMove]:
    if mv is None:
        return None
    cell, ptype = mv
    x, y = divmod(cell, 5)
    player = game.get_player_by_id(pid)
    tile = player.board.get_tile(x, y)
    piece = player.get_piece_by_type(ptype)
    if tile is None or piece is None or not tile.is_placement_legal() or piece.is_on_board():
        return None
    return PlacementMove(piece, tile, player.board)


@dataclass
class ArenaState:
    arena_id: int
    game: Game
    p1_kind: str  # "AZ", "MM1", "MM2", "MM3"
    p2_kind: str
    subphase: int = 0
    flash_frames: int = 0
    last_winner_id: Optional[int] = None
    last_result_text: str = ""
    last_value_est: float = 0.0
    last_acting_pid: int = PLAYER_1_ID
    last_top_moves: List[Tuple[str, float]] = field(default_factory=list)


class RLSimulation:
    """Visual + background-threaded Pure AlphaZero Self-Play Training Lab (C++17 MCTS + AMX)."""

    def __init__(
        self,
        num_arenas: int = 6,
        checkpoint_dir: str = "rl_checkpoints",
        use_workers: bool = True,
        num_workers: Optional[int] = None,
        auto_resume: bool = True,
    ):
        self.num_arenas = num_arenas
        self.checkpoint_dir = checkpoint_dir
        self.use_workers = use_workers
        self.py_rng = random.Random(42)

        self.trainer = AlphaZeroTrainer(num_threads=num_workers)
        self.num_workers = self.trainer.num_threads
        self._lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._pause_flag = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.total_games: int = 0
        self.iteration: int = 0
        self.games_per_sec: float = 0.0
        self.last_pol_loss: float = 0.0
        self.last_val_loss: float = 0.0
        self.buf_n: int = 0
        self.best_score: float = -1.0

        self.winrate_vs_mm1_history: Deque[Tuple[int, float]] = deque(maxlen=120)
        self.winrate_vs_mm2_history: Deque[Tuple[int, float]] = deque(maxlen=120)
        self.winrate_vs_mm3_history: Deque[Tuple[int, float]] = deque(maxlen=120)
        self.winrate_vs_mm4_history: Deque[Tuple[int, float]] = deque(maxlen=120)
        self.last_eval: Dict[str, object] = {
            "mm1_std": [0, 0, 0], "mm1_rnd": [0, 0, 0],
            "mm2_std": [0, 0, 0], "mm2_rnd": [0, 0, 0],
            "mm3_std": [0, 0, 0], "mm3_rnd": [0, 0, 0],
            "mm4_std": [0, 0, 0], "mm4_rnd": [0, 0, 0],
        }
        self.events: Deque[str] = deque(maxlen=8)

        ckpt_path = os.path.join(checkpoint_dir, "az_trainer.pt")
        if auto_resume and self.trainer.load_checkpoint(ckpt_path):
            self.total_games = self.trainer.total_games
            self.iteration = self.trainer.iteration
            self.best_score = self.trainer.best_score
            self.events.append(f"AlphaZero cargado: {self.total_games:,} partidas (it {self.iteration})")
        else:
            self.events.append(f"AlphaZero 100% Self-Play | {self.num_workers} threads C++ AMX")

        self.arenas: List[ArenaState] = []
        for idx in range(num_arenas):
            p1k, p2k = self._sample_visual_matchup(idx)
            self.arenas.append(ArenaState(arena_id=idx, game=Game(), p1_kind=p1k, p2_kind=p2k))

        if self.use_workers:
            self.start_workers()

    @property
    def curriculum_label(self) -> str:
        return "AlphaZero 100% Self-Play | C++ MCTS + D4 (8x)"

    @property
    def max_generation(self) -> int:
        return self.iteration

    def start_workers(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._train_loop, daemon=True)
        self._thread.start()

    def stop_workers(self):
        self._stop_flag.set()
        self._pause_flag.clear()
        if self._thread is not None:
            self._thread.join(timeout=4.0)
            self._thread = None
        self.trainer.close()

    def set_workers_paused(self, paused: bool):
        if paused:
            self._pause_flag.set()
        else:
            self._pause_flag.clear()

    def _train_loop(self):
        try:
            while not self._stop_flag.is_set():
                if self._pause_flag.is_set():
                    self._stop_flag.wait(0.08)
                    continue

                info = self.trainer.step_iteration(
                    games_per_iter=256,
                    sims_full=400,
                    sims_fast=200,
                    full_prob=0.50,
                    train_steps=40,
                    batch_size=1024,
                    max_iters=600,
                )

                with self._lock:
                    self.total_games = info["games"]
                    self.iteration = info["iter"]
                    self.games_per_sec = info["games_per_sec"]
                    self.last_pol_loss = info["pol_loss"]
                    self.last_val_loss = info["val_loss"]
                    self.buf_n = info["buf_n"]

                if info["iter"] % 20 == 0 and not self._stop_flag.is_set():
                    do_d4 = (info["iter"] % 80 == 0)
                    ev = self.trainer.benchmark_suite(include_d4=do_d4, num_sims=1000)
                    w1 = pct(ev["mm1_rnd"])
                    w2 = pct(ev["mm2_rnd"])
                    w3 = pct(ev["mm3_rnd"])

                    improved = ev["score"] > self.trainer.best_score
                    if improved:
                        self.trainer.best_score = ev["score"]
                        elo_est = 1200.0 + 3.0 * w2 + 4.0 * w3 + (3.0 * pct(ev["mm4_rnd"]) if "mm4_rnd" in ev else 0.0)
                        self.trainer.export_best(os.path.join(self.checkpoint_dir, "best_model.npz"), elo=elo_est)
                    self.trainer.save_checkpoint(os.path.join(self.checkpoint_dir, "az_trainer.pt"))

                    with self._lock:
                        prev_d4_std = self.last_eval.get("mm4_std", [0, 0, 0])
                        prev_d4_rnd = self.last_eval.get("mm4_rnd", [0, 0, 0])
                        if "mm4_std" not in ev:
                            ev["mm4_std"] = prev_d4_std
                            ev["mm4_rnd"] = prev_d4_rnd
                        self.last_eval = ev
                        self.best_score = self.trainer.best_score
                        self.winrate_vs_mm1_history.append((self.total_games, w1))
                        self.winrate_vs_mm2_history.append((self.total_games, w2))
                        self.winrate_vs_mm3_history.append((self.total_games, w3))
                        if do_d4:
                            self.winrate_vs_mm4_history.append((self.total_games, pct(ev["mm4_rnd"])))
                        tag = " *BEST*" if improved else ""
                        d4_s = f" D4:{pct(ev['mm4_rnd']):.0f}%" if do_d4 else ""
                        self.events.append(f"Eval it {self.iteration}: D2:{w2:.0f}% D3:{w3:.0f}%{d4_s}{tag}")
        except Exception as exc:
            with self._lock:
                self.events.append(f"Err: {str(exc)[:38]}")

    def poll_workers(self, max_batches: int = 16):
        return

    def _sample_visual_matchup(self, arena_id: int) -> Tuple[str, str]:
        slot = arena_id % 6
        if slot == 0:
            return ("AZ", "MM3") if self.py_rng.random() < 0.5 else ("MM3", "AZ")
        if slot in (1, 2):
            return ("AZ", "MM2") if self.py_rng.random() < 0.5 else ("MM2", "AZ")
        if slot == 3:
            return ("AZ", "MM1") if self.py_rng.random() < 0.5 else ("MM1", "AZ")
        return ("AZ", "AZ")

    def _execute_placement_step(self, arena: ArenaState, player_id: int, record_visual: bool = False):
        game = arena.game
        kind = arena.p1_kind if player_id == PLAYER_1_ID else arena.p2_kind
        fb = FastBoard.from_game(game)
        legal = fb.legal_moves(player_id)
        if not legal:
            return

        if kind.startswith("MM"):
            mv = minmax_move_fastboard(fb, player_id, int(kind[2:]))
            pm = _move_tuple_to_placement(game, player_id, mv)
            if pm is not None:
                pm.execute()
            return

        # AlphaZero MCTS move using live C++ engine weights
        sims = 400 if record_visual else 160
        temp = 0.0 if record_visual else 0.15
        act, rv, pol = search_move_cpp(fb, num_sims=sims, c_puct=1.5, temperature=temp, vl_batch=8, seed=self.py_rng.randint(0, 1 << 30))
        if act < 0:
            return
        if record_visual:
            top_idx = np.argsort(pol)[::-1][:3]
            arena.last_top_moves = [(_action_to_label(int(i)), float(pol[i])) for i in top_idx if pol[i] > 1e-4]
            arena.last_value_est = rv
            arena.last_acting_pid = player_id

        mv = action_to_cell_ptype(act)
        pm = _move_tuple_to_placement(game, player_id, mv)
        if pm is not None:
            pm.execute()

    def _finalize_visual_game(self, arena: ArenaState, winner_id: Optional[int]):
        if winner_id == PLAYER_1_ID:
            arena.last_winner_id = PLAYER_1_ID
            arena.last_result_text = f"{arena.p1_kind} WINS"
        elif winner_id == PLAYER_2_ID:
            arena.last_winner_id = PLAYER_2_ID
            arena.last_result_text = f"{arena.p2_kind} WINS"
        else:
            arena.last_winner_id = 0
            arena.last_result_text = "DRAW"

        arena.flash_frames = 18
        p1k, p2k = self._sample_visual_matchup(arena.arena_id)
        arena.game = Game()
        arena.p1_kind = p1k
        arena.p2_kind = p2k
        arena.subphase = 0

    def step_arena_subphase(self, arena: ArenaState, record_visual: bool = False):
        game = arena.game
        if arena.subphase == 0:
            game.first_move_executed = False
            self._execute_placement_step(arena, game.starting_player.id, record_visual=record_visual)
            game.first_move_executed = True
            arena.subphase = 1
        elif arena.subphase == 1:
            self._execute_placement_step(arena, game.get_secondary_player().id, record_visual=record_visual)
            arena.subphase = 2
        else:
            game.board.execute_board_movements(game.starting_player.id)
            game.turns += 1
            game.switch_starting_player()
            res = game.get_current_result()
            arena.subphase = 0
            if res == GameResult.win:
                self._finalize_visual_game(arena, PLAYER_1_ID)
            elif res == GameResult.loss:
                self._finalize_visual_game(arena, PLAYER_2_ID)
            elif game.turns >= MAX_TURNS_PER_GAME:
                self._finalize_visual_game(arena, None)

    def step_arena_full_turn(self, arena: ArenaState, record_visual: bool = False):
        while True:
            self.step_arena_subphase(arena, record_visual=record_visual)
            if arena.subphase == 0:
                break

    def step_simulation(self, turns_per_arena: int = 1, subphase_only: bool = False, focus_arena_id: Optional[int] = None):
        for arena in self.arenas:
            if arena.flash_frames > 0:
                arena.flash_frames -= 1
            rec_vis = (focus_arena_id == arena.arena_id)
            if subphase_only:
                self.step_arena_subphase(arena, record_visual=True)
            else:
                for t_idx in range(turns_per_arena):
                    self.step_arena_full_turn(arena, record_visual=(rec_vis and t_idx == turns_per_arena - 1))

    def save_checkpoint(self) -> str:
        path = os.path.join(self.checkpoint_dir, "az_trainer.pt")
        self.trainer.save_checkpoint(path)
        with self._lock:
            self.events.append(f"Guardado ({self.total_games:,} partidas)")
        return path

    def load_checkpoint(self) -> bool:
        path = os.path.join(self.checkpoint_dir, "az_trainer.pt")
        ok = self.trainer.load_checkpoint(path)
        if ok:
            with self._lock:
                self.total_games = self.trainer.total_games
                self.iteration = self.trainer.iteration
                self.best_score = self.trainer.best_score
                self.events.append(f"Cargado ({self.total_games:,} partidas)")
        else:
            with self._lock:
                self.events.append("No se encontro checkpoint AZ")
        return ok

    def export_best_model(self) -> str:
        path = os.path.join(self.checkpoint_dir, "best_model.npz")
        w2 = self.winrate_vs_mm2_history[-1][1] if self.winrate_vs_mm2_history else 50.0
        w3 = self.winrate_vs_mm3_history[-1][1] if self.winrate_vs_mm3_history else 50.0
        elo_est = 1200.0 + 3.0 * w2 + 4.0 * w3
        self.trainer.export_best(path, elo=elo_est)
        with self._lock:
            self.events.append(f"Exportado best_model.npz (it {self.iteration})")
        return path


def load_exported_model(path: str = "rl_checkpoints/best_model.npz") -> Optional[RLAgent]:
    if not os.path.exists(path):
        return None
    data = np.load(path)
    name = str(data["agent_name"][0]) if "agent_name" in data else "RL-AI"
    agent = RLAgent(agent_id=0, name=name, color=(34, 197, 94))
    agent.import_state({k: data[k] for k in data.files})
    return agent
