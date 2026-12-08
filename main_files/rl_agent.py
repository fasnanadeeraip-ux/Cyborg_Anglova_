"""rl_agent.py — Dueling DQN with PER for Blue RL Agents."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# =============================================================================
# Constants
# =============================================================================

DEFAULT_BUFFER_CAPACITY = 100_000
DEFAULT_ALPHA = 0.6          # PER prioritization exponent
DEFAULT_BETA = 0.4           # PER importance-sampling exponent
DEFAULT_BETA_FRAMES = 10_000 # Annealing steps for beta
DEFAULT_EPSILON = 1e-6       # Small constant for numerical stability
DEFAULT_LR = 3e-4
DEFAULT_GAMMA = 0.99
DEFAULT_EPSILON_START = 1.0
DEFAULT_EPSILON_END = 0.05
# Decayed once per learn() call. At ~150 learn steps/episode over a
# 400-episode run, 0.99995 reaches the 0.05 floor near the end of training
# (~60k learn steps) instead of after ~4 episodes (the old 0.995).
DEFAULT_EPSILON_DECAY = 0.99995
DEFAULT_TARGET_UPDATE_FREQ = 1000
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR_WARMUP_STEPS = 100
DEFAULT_GRAD_CLIP_NORM = 10.0
DEFAULT_HIDDEN_DIMS = (256, 128, 64)


# =============================================================================
# Sum Tree (PER)
# =============================================================================

class SumTree:
    """Binary sum tree for prioritized experience replay (O(log n) updates)."""

    def __init__(self, capacity: int, rng: random.Random | None = None) -> None:
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0
        self._rng = rng or random.Random()

    def total(self) -> float:
        return float(self.tree[0])

    def add(self, priority: float, data: Any) -> None:
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, priority)
        self.write = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, idx: int, priority: float) -> None:
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s: float) -> tuple[int, float, Any]:
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _propagate(self, idx: int, change: float) -> None:
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx: int, s: float) -> int:
        left = 2 * idx + 1
        right = left + 1
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        return self._retrieve(right, s - self.tree[left])


# =============================================================================
# Prioritized Replay Buffer
# =============================================================================

class PrioritizedReplayBuffer:
    """Prioritized Experience Replay buffer."""

    def __init__(
        self,
        capacity: int = DEFAULT_BUFFER_CAPACITY,
        alpha: float = DEFAULT_ALPHA,
        rng: random.Random | None = None,
    ) -> None:
        self._rng = rng or random.Random()
        self.tree = SumTree(capacity, rng=self._rng)
        self.alpha = alpha
        self.epsilon = DEFAULT_EPSILON

    def add(self, transition: tuple[Any, ...]) -> None:
        max_priority = np.max(self.tree.tree[-self.tree.capacity :])
        if max_priority == 0:
            max_priority = 1.0
        self.tree.add(max_priority, transition)

    def sample(
        self, batch_size: int, beta: float = DEFAULT_BETA
    ) -> tuple[list[Any] | None, list[int] | None, np.ndarray | None]:
        batch: list[Any] = []
        indices: list[int] = []
        priorities: list[float] = []
        segment = self.tree.total() / batch_size

        for i in range(batch_size):
            low = segment * i
            high = segment * (i + 1)
            s = self._rng.uniform(low, high)
            idx, priority, data = self.tree.get(s)
            if data is None or data == 0:
                continue
            priorities.append(priority)
            batch.append(data)
            indices.append(idx)

        if not batch:
            return None, None, None

        sampling_probs = np.array(priorities) / self.tree.total()
        is_weights = np.power(self.tree.n_entries * sampling_probs, -beta)
        is_weights /= is_weights.max()
        return batch, indices, is_weights

    def sample_uniform(
        self, batch_size: int
    ) -> tuple[list[Any] | None, list[int] | None, np.ndarray | None]:
        """Uniform sampling (used by the vanilla DQN baseline)."""
        n = self.tree.n_entries
        if n == 0:
            return None, None, None
        k = min(batch_size, n)
        idxs = self._rng.sample(range(n), k)
        batch = [self.tree.data[i] for i in idxs]
        is_weights = np.ones(len(batch), dtype=np.float32)
        return batch, idxs, is_weights

    def update_priorities(self, indices: list[int], priorities: np.ndarray) -> None:
        for idx, priority in zip(indices, priorities):
            self.tree.update(idx, priority + self.epsilon)

    def __len__(self) -> int:
        return self.tree.n_entries


# =============================================================================
# Dueling DQN Network
# =============================================================================

class DuelingDQN(nn.Module):
    """Dueling DQN: separates value and advantage streams."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] = DEFAULT_HIDDEN_DIMS,
    ) -> None:
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.ReLU(),
            nn.Linear(hidden_dims[2], 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.ReLU(),
            nn.Linear(hidden_dims[2], action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        # Combine: Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
        return value + (advantage - advantage.mean(dim=1, keepdim=True))


class QNetwork(nn.Module):
    """Standard (non-dueling) Q-network: a single stream to Q-values.

    Used as the DQN ablation against :class:`DuelingDQN`. Double-DQN targets
    and PER are unchanged, so the only difference is the dueling split.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] = DEFAULT_HIDDEN_DIMS,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.ReLU(),
            nn.Linear(hidden_dims[2], action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# Blue RL Agent
# =============================================================================

class BlueRLAgent:
    """Blue defender agent using Dueling DQN + Double DQN + PER."""

    ACTION_NAMES = ["Sleep", "Monitor", "Analyse", "Remove", "Restore"]

    def __init__(
        self,
        agent_id: str,
        state_dim: int = 80,
        action_dim: int = 5,
        lr: float = DEFAULT_LR,
        gamma: float = DEFAULT_GAMMA,
        epsilon_start: float = DEFAULT_EPSILON_START,
        epsilon_end: float = DEFAULT_EPSILON_END,
        epsilon_decay: float = DEFAULT_EPSILON_DECAY,
        target_update_freq: int = DEFAULT_TARGET_UPDATE_FREQ,
        device: str = "cpu",
        buffer_capacity: int = DEFAULT_BUFFER_CAPACITY,
        dueling: bool = True,
        hidden_dims: tuple[int, ...] | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.device = torch.device(device)
        self.learn_steps = 0
        self.dueling = dueling
        # D3QN = Dueling + Double DQN (dueling=True -> double target).
        # Plain DQN baseline uses the vanilla (single-estimator) target, so the
        # comparison is the standard DQN vs D3QN, not a dueling-only ablation.
        self.double_dqn = dueling
        # D3QN uses Prioritized Experience Replay (an integral part of the
        # proposed method); the vanilla DQN baseline uses uniform replay.
        self.use_per = dueling

        # Optional per-architecture tuning via env vars (D3QN only by default).
        if dueling and os.environ.get("CYBORG_TUNE_D3QN") == "1":
            lr = float(os.environ.get("CYBORG_D3QN_LR", lr))
            target_update_freq = int(os.environ.get("CYBORG_D3QN_TUF", target_update_freq))
            self.target_update_freq = target_update_freq
            hd = os.environ.get("CYBORG_D3QN_HIDDEN")
            if hd:
                hidden_dims = tuple(int(x) for x in hd.split(","))
            print(f"[RL] {agent_id}: D3QN TUNED lr={lr} tuf={target_update_freq} hidden={hidden_dims}")

        hidden_dims = hidden_dims or DEFAULT_HIDDEN_DIMS

        # Networks (dueling split toggled by `dueling`; Double DQN + PER are
        # identical either way, so this isolates the architecture only).
        net_cls = DuelingDQN if dueling else QNetwork
        self.policy_net = net_cls(state_dim, action_dim, hidden_dims=hidden_dims).to(self.device)
        self.target_net = net_cls(state_dim, action_dim, hidden_dims=hidden_dims).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer & LR warmup
        self.initial_lr = lr
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.scheduler = None

        # Replay buffer
        self._rng = random.Random()
        self.replay_buffer = PrioritizedReplayBuffer(
            capacity=buffer_capacity, rng=self._rng
        )
        self.batch_size = DEFAULT_BATCH_SIZE
        self.beta_start = DEFAULT_BETA
        self.beta_frames = DEFAULT_BETA_FRAMES

        # Target tracking
        self.target_red_agent: str | None = None
        self.target_host: str | None = None
        self.target_compromised = False
        self.has_session = False
        self.global_threat = False
        self.foothold_only = False
        self._last_loss: float | None = None

    # ------------------------------------------------------------------
    # Target state
    # ------------------------------------------------------------------

    def set_target(self, target_red_agent: str | None) -> None:
        self.target_red_agent = target_red_agent

    def update_target_state(
        self,
        *,
        target_compromised: bool = False,
        has_session: bool = False,
        global_threat: bool = False,
        target_red_agent: str | None = None,
        target_host: str | None = None,
        foothold_only: bool = False,
    ) -> None:
        self.target_compromised = target_compromised
        self.has_session = has_session
        self.global_threat = global_threat
        if target_red_agent is not None:
            self.target_red_agent = target_red_agent
        self.target_host = target_host
        self.foothold_only = foothold_only

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def get_valid_actions(self) -> list[int]:
        """Return valid action indices based on current target state."""
        # Sleep is always valid
        valid = [0]

        if self.target_red_agent is None:
            return valid

        if self.target_compromised:
            valid.extend([1, 2])  # Monitor, Analyse
            if self.has_session:
                valid.extend([3, 4])  # Remove, Restore

        return list(set(valid))

    def select_action(
        self,
        state: np.ndarray,
        training: bool = True,
        valid_actions: list[int] | None = None,
    ) -> int:
        """Epsilon-greedy action selection with action masking."""
        if valid_actions is None:
            valid_actions = self.get_valid_actions()

        if not valid_actions:
            valid_actions = [0]

        if training and random.random() < self.epsilon:
            return random.choice(valid_actions)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_t)

            # Mask invalid actions with -inf
            mask = torch.full((1, self.action_dim), float("-inf")).to(self.device)
            for a in valid_actions:
                if 0 <= a < self.action_dim:
                    mask[0, a] = 0.0

            masked_q = q_values + mask
            return int(masked_q.argmax(dim=1).item())

    def get_action_name(self, action_idx: int) -> str:
        """Map action index to human-readable name."""
        if 0 <= action_idx < len(self.ACTION_NAMES):
            return self.ACTION_NAMES[action_idx]
        return "Sleep"

    def get_q_values(
        self, state: np.ndarray, valid_actions: list[int] | None = None
    ) -> dict[str, Any]:
        """Return Q-values for diagnostics."""
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_t).squeeze().cpu().numpy()

            if valid_actions is None:
                valid_actions = list(range(self.action_dim))

            mask = np.full(self.action_dim, -np.inf)
            for a in valid_actions:
                if 0 <= a < self.action_dim:
                    mask[a] = 0.0

            masked_q = q_values + mask
            best_action = int(masked_q.argmax())

            return {
                "raw_q": {self.ACTION_NAMES[i]: float(q_values[i]) for i in range(min(self.action_dim, len(self.ACTION_NAMES)))},
                "masked_q": {self.ACTION_NAMES[i]: float(masked_q[i]) for i in valid_actions if i < len(self.ACTION_NAMES)},
                "best_action": self.ACTION_NAMES[best_action],
                "is_random": self.epsilon > 0.5,
                "buffer_size": len(self.replay_buffer),
                "learn_steps": self.learn_steps,
                "epsilon": self.epsilon,
            }

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store a transition in the prioritized replay buffer."""
        self.replay_buffer.add((state, action, reward, next_state, done))

    def learn(self, batch_size: int | None = None) -> float | None:
        """Sample from PER and perform one gradient update (Double DQN)."""
        batch_size = batch_size or self.batch_size

        if len(self.replay_buffer) < batch_size:
            return None

        # Anneal beta
        beta = min(
            1.0,
            self.beta_start
            + self.learn_steps * (1.0 - self.beta_start) / self.beta_frames,
        )
        if self.use_per:
            batch, indices, is_weights = self.replay_buffer.sample(batch_size, beta)
        else:
            batch, indices, is_weights = self.replay_buffer.sample_uniform(batch_size)
        if batch is None:
            return None

        # Unpack batch
        states = torch.FloatTensor(np.array([t[0] for t in batch])).to(self.device)
        actions = torch.LongTensor([t[1] for t in batch]).to(self.device)
        rewards = torch.FloatTensor([t[2] for t in batch]).to(self.device)
        next_states = torch.FloatTensor(np.array([t[3] for t in batch])).to(self.device)
        dones = torch.FloatTensor([t[4] for t in batch]).to(self.device)
        is_weights_t = torch.FloatTensor(is_weights).to(self.device)

        # Current Q
        current_q = (
            self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        )

        # Target: D3QN uses Double DQN; plain DQN uses the vanilla target.
        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.policy_net(next_states).argmax(dim=1)
                next_q = (
                    self.target_net(next_states)
                    .gather(1, next_actions.unsqueeze(1))
                    .squeeze(1)
                )
            else:
                next_q = self.target_net(next_states).max(dim=1)[0]
            target_q = rewards + self.gamma * next_q * (1.0 - dones)

        # Huber loss with importance sampling
        loss = nn.functional.smooth_l1_loss(current_q, target_q, reduction="none")
        loss = (loss * is_weights_t).mean()

        # Backprop
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.policy_net.parameters(), max_norm=DEFAULT_GRAD_CLIP_NORM
        )
        self.optimizer.step()

        # Update PER priorities (D3QN only; uniform replay for the DQN baseline)
        if self.use_per:
            priorities = torch.abs(current_q - target_q).detach().cpu().numpy()
            self.replay_buffer.update_priorities(indices, priorities)

        # Target network sync
        self.learn_steps += 1
        if self.learn_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # Epsilon decay
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        # LR warmup
        if self.learn_steps < DEFAULT_LR_WARMUP_STEPS:
            warmup_lr = self.initial_lr * (self.learn_steps / DEFAULT_LR_WARMUP_STEPS)
            for pg in self.optimizer.param_groups:
                pg["lr"] = warmup_lr

        self._last_loss = loss.item()
        return self._last_loss

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "learn_steps": self.learn_steps,
                "target_red_agent": self.target_red_agent,
            },
            path,
        )

    def load(self, path: str, strict: bool = True) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.policy_net.load_state_dict(checkpoint["policy_net"], strict=strict)
        self.target_net.load_state_dict(checkpoint["target_net"], strict=strict)
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon)
        self.learn_steps = checkpoint.get("learn_steps", 0)
        self.target_red_agent = checkpoint.get("target_red_agent", None)

    def get_stats(self) -> dict[str, Any]:
        return {
            "epsilon": self.epsilon,
            "buffer_size": len(self.replay_buffer),
            "learn_steps": self.learn_steps,
            "target": self.target_red_agent,
        }

    def end_episode(self) -> None:
        """Hook called at the end of each episode (no-op by design)."""
        pass


# =============================================================================
# Red RL Agent (adversarial attacker)
# =============================================================================

class RedRLAgent(BlueRLAgent):
    """Red attacker agent using the same Dueling DQN + Double DQN + PER.

    The action space is the five kill-chain phases. Target/host/session
    selection is delegated to the cyber layer (see ``_build_red_action``),
    mirroring how Blue maps action names to concrete CybORG actions. Valid
    actions are supplied externally by the cyber layer based on Red's
    current kill-chain state, so ``get_valid_actions`` is not used.
    """

    ACTION_NAMES = [
        "DiscoverRemoteSystems",
        "DiscoverNetworkServices",
        "ExploitRemoteService",
        "PrivilegeEscalate",
        "Impact",
    ]