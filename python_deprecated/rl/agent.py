from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import numpy as np

from rl.encoding import STATE_DIM, ACTION_DIM


LEAKY_ALPHA = 0.05


def _leaky_relu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, LEAKY_ALPHA * x)


def _leaky_relu_grad(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, 1.0, LEAKY_ALPHA)


@dataclass
class StepRecord:
    state: np.ndarray
    mask: np.ndarray
    action: int
    log_prob: float
    value: float
    potential: float
    reward: float = 0.0
    done: bool = False


class RLAgent:
    """Actor-Critic (PPO-Clip) neural network agent implemented in pure NumPy."""

    def __init__(
        self,
        agent_id: int,
        name: str,
        color: Tuple[int, int, int],
        h1: int = 160,
        h2: int = 96,
        lr: float = 3e-3,
        lr_min: float = 3e-4,
        gamma: float = 0.95,
        gae_lambda: float = 0.92,
        clip_eps: float = 0.2,
        ent_coef: float = 0.0018,
        ent_min: float = 0.0003,
        v_coef: float = 0.5,
        batch_size: int = 256,
        minibatch_size: int = 64,
        seed: Optional[int] = None,
    ):
        self.id = agent_id
        self.name = name
        self.color = color
        self.h1 = h1
        self.h2 = h2
        self.lr = lr
        self.lr_min = lr_min
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.ent_min = ent_min
        self.v_coef = v_coef
        self.batch_size = batch_size
        self.minibatch_size = minibatch_size

        self.rng = np.random.default_rng(seed)

        # Population stats
        self.elo: float = 1200.0
        self.generation: int = 1
        self.wins: int = 0
        self.losses: int = 0
        self.draws: int = 0
        self.updates: int = 0
        self.last_loss: float = 0.0
        self.last_entropy: float = 0.0

        # Network parameters
        self.model_type: str = "ppo_mlp"
        self.params: Dict[str, np.ndarray] = self._init_weights()
        self.adam_m: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_t: int = 0

        # Rollout buffer (completed episodes flattened)
        self._buf_states: List[np.ndarray] = []
        self._buf_masks: List[np.ndarray] = []
        self._buf_actions: List[int] = []
        self._buf_logps: List[float] = []
        self._buf_returns: List[float] = []
        self._buf_advs: List[float] = []

    def _init_weights(self) -> Dict[str, np.ndarray]:
        s1 = np.sqrt(2.0 / STATE_DIM)
        s2 = np.sqrt(2.0 / self.h1)
        sp = np.sqrt(0.01 / self.h2)
        sv = np.sqrt(1.0 / self.h2)
        return {
            "W1": (self.rng.standard_normal((STATE_DIM, self.h1)) * s1).astype(np.float32),
            "b1": np.zeros(self.h1, dtype=np.float32),
            "W2": (self.rng.standard_normal((self.h1, self.h2)) * s2).astype(np.float32),
            "b2": np.zeros(self.h2, dtype=np.float32),
            "Wp": (self.rng.standard_normal((self.h2, ACTION_DIM)) * sp).astype(np.float32),
            "bp": np.zeros(ACTION_DIM, dtype=np.float32),
            "Wv": (self.rng.standard_normal((self.h2, 1)) * sv).astype(np.float32),
            "bv": np.zeros(1, dtype=np.float32),
        }

    def forward(self, states: np.ndarray, masks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        z1 = states @ self.params["W1"] + self.params["b1"]
        a1 = _leaky_relu(z1)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = _leaky_relu(z2)

        logits = a2 @ self.params["Wp"] + self.params["bp"]
        values = (a2 @ self.params["Wv"] + self.params["bv"]).squeeze(-1)

        masked_logits = np.where(masks, logits, -1e9)
        max_l = np.max(masked_logits, axis=-1, keepdims=True)
        exp_l = np.exp(masked_logits - max_l) * masks
        probs = exp_l / np.maximum(np.sum(exp_l, axis=-1, keepdims=True), 1e-12)

        cache = {"states": states, "z1": z1, "a1": a1, "z2": z2, "a2": a2}
        return probs, values, logits, cache

    def act(
        self,
        state: np.ndarray,
        mask: np.ndarray,
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> Tuple[int, float, float, np.ndarray]:
        """Choose a legal action, returning (action, log_prob, value, probs)."""
        probs, values, logits, _ = self.forward(state[None, :], mask[None, :])
        p = probs[0]
        v = float(values[0])

        if deterministic:
            action = int(np.argmax(np.where(mask, p, -1.0)))
        else:
            if temperature != 1.0 and temperature > 0.0:
                scaled = np.where(mask, logits[0] / temperature, -1e9)
                scaled -= np.max(scaled)
                exp_s = np.exp(scaled) * mask
                s = float(np.sum(exp_s))
                p64 = (exp_s / s).astype(np.float64) if s > 0.0 else np.where(mask, p.astype(np.float64), 0.0)
            else:
                p64 = np.where(mask, p.astype(np.float64), 0.0)
            s = p64.sum()
            if s <= 0.0 or not np.isfinite(s):
                legal = np.flatnonzero(mask)
                action = int(self.rng.choice(legal))
            else:
                p64 /= s
                action = int(self.rng.choice(ACTION_DIM, p=p64))

        log_prob = float(np.log(max(float(p[action]), 1e-12)))
        return action, log_prob, v, p

    def act_tactical(self, game, player_id: int, top_k: int = 12, temperature: float = 0.0, num_sims: int = 6400):
        """Smart inference: C++ AlphaZero MCTS for alphazero_res, 2-ply for afterstate_res, or legacy PPO."""
        if self.model_type == "alphazero_res":
            from game.placement_move import PlacementMove
            from rl.az_bridge import action_to_cell_ptype, load_weights_to_cpp, search_move_cpp
            from rl.fast_board import FastBoard

            if not getattr(self, "_az_loaded", False):
                load_weights_to_cpp(self.params)
                self._az_loaded = True

            fb = FastBoard.from_game(game)
            act, _, _ = search_move_cpp(
                fb, num_sims=num_sims, c_puct=1.5, temperature=0.0, vl_batch=8, seed=game.turns * 97 + player_id
            )
            if act < 0:
                return None
            cell, ptype = action_to_cell_ptype(act)
            x, y = divmod(cell, 5)
            player = game.get_player_by_id(player_id)
            tile = player.board.get_tile(x, y)
            piece = player.get_piece_by_type(ptype)
            if tile is None or piece is None or not tile.is_placement_legal() or piece.is_on_board():
                return None
            return PlacementMove(piece, tile, player.board)

        if self.model_type == "afterstate_res":
            from game.placement_move import PlacementMove
            from rl.fast_board import FastBoard
            from rl.value_net import choose_move_2ply

            fb = FastBoard.from_game(game)
            mv, _, _ = choose_move_2ply(self.params, fb, player_id, top_k=max(10, top_k))
            if mv is None:
                return None
            cell, ptype = mv
            x, y = divmod(cell, 5)
            player = game.get_player_by_id(player_id)
            tile = player.board.get_tile(x, y)
            piece = player.get_piece_by_type(ptype)
            if tile is None or piece is None or not tile.is_placement_legal() or piece.is_on_board():
                return None
            return PlacementMove(piece, tile, player.board)

        from game.constants import PLAYER_1_ID
        from game.enums import GameResult
        from rl.encoding import action_to_placement_move, encode_state, get_legal_action_mask

        player = game.get_player_by_id(player_id)
        mask = get_legal_action_mask(game, player_id)
        if not mask.any():
            return None

        obs = encode_state(game, player_id)
        probs, _, _, _ = self.forward(obs[None, :], mask[None, :])
        p = probs[0]

        # If 2nd mover in the turn, board movement outcome is 100% deterministic: run 1-ply lookahead on top-K
        if game.first_move_executed:
            legal_idx = np.flatnonzero(mask)
            ranked = legal_idx[np.argsort(p[legal_idx])[::-1][:top_k]]
            best_act = int(ranked[0])
            best_score = -1e9
            for act in ranked:
                act_i = int(act)
                sim_g = game.clone()
                sim_p = sim_g.get_player_by_id(player_id)
                mv = action_to_placement_move(act_i, sim_p)
                if mv is None:
                    continue
                mv.execute()
                sim_g.board.execute_board_movements(sim_g.starting_player.id)
                sim_g.turns += 1
                sim_g.switch_starting_player()
                res = sim_g.get_current_result()
                if res == GameResult.win:
                    val = 10.0 if player_id == PLAYER_1_ID else -10.0
                elif res == GameResult.loss:
                    val = -10.0 if player_id == PLAYER_1_ID else 10.0
                else:
                    next_obs = encode_state(sim_g, player_id)
                    next_mask = np.ones(ACTION_DIM, dtype=np.bool_)
                    _, next_v, _, _ = self.forward(next_obs[None, :], next_mask[None, :])
                    val = float(next_v[0])
                score = 0.55 * float(np.log(max(float(p[act_i]), 1e-8))) + 0.45 * val
                if score > best_score:
                    best_score = score
                    best_act = act_i
            return action_to_placement_move(best_act, player)

        # 1st mover: sharpened low-temperature policy sample
        act, _, _, _ = self.act(obs, mask, deterministic=False, temperature=temperature)
        return action_to_placement_move(act, player)

    def finish_episode(self, trajectory: List[StepRecord], final_outcome: float):
        """Process one completed game trajectory with GAE and potential-based shaping."""
        if not trajectory:
            return

        n = len(trajectory)
        rewards = np.zeros(n, dtype=np.float32)
        for t in range(n - 1):
            # Potential-based shaping F(s_t, s_{t+1}) = gamma * Phi(s_{t+1}) - Phi(s_t)
            rewards[t] = self.gamma * trajectory[t + 1].potential - trajectory[t].potential
        rewards[n - 1] = final_outcome - trajectory[n - 1].potential

        values = np.array([rec.value for rec in trajectory], dtype=np.float32)
        advantages = np.zeros(n, dtype=np.float32)

        gae = 0.0
        for t in reversed(range(n)):
            next_val = 0.0 if t == n - 1 else values[t + 1]
            delta = rewards[t] + self.gamma * next_val - values[t]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages[t] = gae

        returns = advantages + values

        for t, rec in enumerate(trajectory):
            self._buf_states.append(rec.state)
            self._buf_masks.append(rec.mask)
            self._buf_actions.append(rec.action)
            self._buf_logps.append(rec.log_prob)
            self._buf_returns.append(float(returns[t]))
            self._buf_advs.append(float(advantages[t]))

        if len(self._buf_states) >= self.batch_size:
            self.train_on_buffer()

    def ingest_arrays(
        self,
        states: np.ndarray,
        masks: np.ndarray,
        actions: np.ndarray,
        logps: np.ndarray,
        returns: np.ndarray,
        advs: np.ndarray,
    ):
        """Ingest pre-computed trajectory arrays from worker processes."""
        self._buf_states.extend(states)
        self._buf_masks.extend(masks)
        self._buf_actions.extend(actions.tolist())
        self._buf_logps.extend(logps.tolist())
        self._buf_returns.extend(returns.tolist())
        self._buf_advs.extend(advs.tolist())
        if len(self._buf_states) >= self.batch_size:
            self.train_on_buffer()

    def train_on_buffer(self, epochs: int = 3):
        n = len(self._buf_states)
        if n == 0:
            return

        states_all = np.stack(self._buf_states).astype(np.float32)
        masks_all = np.stack(self._buf_masks)
        actions_all = np.array(self._buf_actions, dtype=np.int64)
        old_logps_all = np.array(self._buf_logps, dtype=np.float32)
        returns_all = np.array(self._buf_returns, dtype=np.float32)
        advs_all = np.array(self._buf_advs, dtype=np.float32)

        # Clear buffer immediately
        self._buf_states.clear()
        self._buf_masks.clear()
        self._buf_actions.clear()
        self._buf_logps.clear()
        self._buf_returns.clear()
        self._buf_advs.clear()

        advs_norm_all = (advs_all - advs_all.mean()) / (advs_all.std() + 1e-8)
        cur_ent = max(self.ent_min, self.ent_coef * (0.992 ** self.updates))

        total_loss = 0.0
        total_ent = 0.0
        mb_size = min(self.minibatch_size, n)

        for _ in range(epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, mb_size):
                idx = perm[start : start + mb_size]
                b = len(idx)
                states = states_all[idx]
                masks = masks_all[idx]
                actions = actions_all[idx]
                old_logps = old_logps_all[idx]
                returns = returns_all[idx]
                advs_norm = advs_norm_all[idx]

                probs, values, _, cache = self.forward(states, masks)
                log_probs_all = np.where(masks, np.log(np.clip(probs, 1e-12, 1.0)), 0.0)
                new_logps = log_probs_all[np.arange(b), actions]

                ratio = np.exp(np.clip(new_logps - old_logps, -10.0, 10.0))
                surr1 = ratio * advs_norm
                clipped = np.clip(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
                surr2 = clipped * advs_norm
                policy_loss = -np.mean(np.minimum(surr1, surr2))

                entropy_per_sample = -np.sum(probs * log_probs_all, axis=1)
                mean_entropy = float(np.mean(entropy_per_sample))
                value_loss = 0.5 * self.v_coef * float(np.mean((values - returns) ** 2))
                total_loss = float(policy_loss) + value_loss - cur_ent * mean_entropy
                total_ent = mean_entropy

                # Gradients
                is_unclipped = ((advs_norm >= 0.0) & (ratio <= 1.0 + self.clip_eps)) | (
                    (advs_norm < 0.0) & (ratio >= 1.0 - self.clip_eps)
                )
                policy_weight = (advs_norm * ratio * is_unclipped) / b

                one_hot_act = np.zeros_like(probs)
                one_hot_act[np.arange(b), actions] = 1.0

                d_logits = policy_weight[:, None] * (probs - one_hot_act)
                d_logits += (cur_ent / b) * probs * (log_probs_all + entropy_per_sample[:, None])
                d_logits = np.where(masks, d_logits, 0.0)

                d_values = (self.v_coef / b) * (values - returns)[:, None]

                a2 = cache["a2"]
                a1 = cache["a1"]
                z2 = cache["z2"]
                z1 = cache["z1"]

                grads: Dict[str, np.ndarray] = {}
                grads["Wp"] = a2.T @ d_logits
                grads["bp"] = np.sum(d_logits, axis=0)
                grads["Wv"] = a2.T @ d_values
                grads["bv"] = np.sum(d_values, axis=0)

                d_a2 = d_logits @ self.params["Wp"].T + d_values @ self.params["Wv"].T
                d_z2 = d_a2 * _leaky_relu_grad(z2)
                grads["W2"] = a1.T @ d_z2
                grads["b2"] = np.sum(d_z2, axis=0)

                d_a1 = d_z2 @ self.params["W2"].T
                d_z1 = d_a1 * _leaky_relu_grad(z1)
                grads["W1"] = states.T @ d_z1
                grads["b1"] = np.sum(d_z1, axis=0)

                sq_norm = sum(float(np.sum(g * g)) for g in grads.values())
                norm = np.sqrt(sq_norm)
                if norm > 1.0:
                    scale = 1.0 / norm
                    for k in grads:
                        grads[k] *= scale

                self._adam_step(grads)

        self.updates += 1
        self.last_loss = total_loss
        self.last_entropy = total_ent

    def _adam_step(self, grads: Dict[str, np.ndarray], beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.adam_t += 1
        cur_lr = max(self.lr_min, self.lr * (0.9992 ** self.updates))
        bc1 = 1.0 - (beta1 ** self.adam_t)
        bc2 = 1.0 - (beta2 ** self.adam_t)
        for k, g in grads.items():
            self.adam_m[k] = beta1 * self.adam_m[k] + (1.0 - beta1) * g
            self.adam_v[k] = beta2 * self.adam_v[k] + (1.0 - beta2) * (g * g)
            m_hat = self.adam_m[k] / bc1
            v_hat = self.adam_v[k] / bc2
            self.params[k] -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

    def clone_weights_from(self, other: RLAgent, noise_std: float = 0.015):
        """Population-Based Training: inherit weights from a stronger agent with mild exploration noise."""
        for k in self.params:
            noise = self.rng.standard_normal(self.params[k].shape).astype(np.float32) * noise_std
            self.params[k] = other.params[k].copy() + noise
            self.adam_m[k].fill(0.0)
            self.adam_v[k].fill(0.0)
        self.adam_t = 0
        self.generation = other.generation + 1
        self.elo = 0.5 * self.elo + 0.5 * other.elo
        self._buf_states.clear()
        self._buf_masks.clear()
        self._buf_actions.clear()
        self._buf_logps.clear()
        self._buf_returns.clear()
        self._buf_advs.clear()

    @property
    def games_played(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def win_rate(self) -> float:
        g = self.games_played
        return (self.wins / g * 100.0) if g > 0 else 0.0

    def export_state(self) -> Dict[str, np.ndarray]:
        data: Dict[str, np.ndarray] = {f"param_{k}": v for k, v in self.params.items()}
        data["model_type"] = np.array([self.model_type])
        data["meta"] = np.array([self.elo, self.generation, self.wins, self.losses, self.draws, self.updates], dtype=np.float64)
        return data

    def import_state(self, data: Dict[str, np.ndarray]):
        mtype = str(data["model_type"][0]) if "model_type" in data else ""
        is_az = (mtype == "alphazero_res") or ("param_pol_W" in data)
        is_res = (not is_az) and ((mtype == "afterstate_res") or ("param_stem_W" in data))
        self._az_loaded = False
        if is_az:
            self.model_type = "alphazero_res"
            self.params = {
                k[len("param_"):]: data[k].astype(np.float32)
                for k in data
                if k.startswith("param_")
            }
            self.adam_m = {}
            self.adam_v = {}
        elif is_res:
            self.model_type = "afterstate_res"
            self.params = {
                k[len("param_"):]: data[k].astype(np.float32)
                for k in data
                if k.startswith("param_")
            }
            self.adam_m = {}
            self.adam_v = {}
        else:
            self.model_type = "ppo_mlp"
            for k in list(self.params.keys()):
                key = f"param_{k}"
                if key in data:
                    arr = data[key].astype(np.float32)
                    self.params[k] = arr
                    self.adam_m[k] = np.zeros_like(arr)
                    self.adam_v[k] = np.zeros_like(arr)
            if "W1" in self.params:
                self.h1 = int(self.params["W1"].shape[1])
            if "W2" in self.params:
                self.h2 = int(self.params["W2"].shape[1])
        if "meta" in data:
            meta = data["meta"]
            self.elo = float(meta[0])
            self.generation = int(meta[1])
            self.wins = int(meta[2])
            self.losses = int(meta[3])
            self.draws = int(meta[4])
            self.updates = int(meta[5])
