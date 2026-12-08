"""rl_trainer.py — Multi-Agent RL Training Orchestrator."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


# =============================================================================
# Constants
# =============================================================================

DEFAULT_NUM_EPISODES = 1000
DEFAULT_MAX_STEPS = 200
DEFAULT_EVAL_FREQ = 50
DEFAULT_SAVE_FREQ = 100
DEFAULT_LOG_DIR = "./rl_logs"
DEFAULT_BATCH_SIZE = 64
DEFAULT_CLIP_REWARD = 100.0
SMOOTHING_WINDOW = 10


# =============================================================================
# Trainer
# =============================================================================

class BlueRLTrainer:
    """Orchestrates training of Blue RL agents against Red attackers."""

    def __init__(
        self,
        cyber_layer: Any,
        physical_layer: Any | None = None,
        num_episodes: int = DEFAULT_NUM_EPISODES,
        max_steps_per_episode: int = DEFAULT_MAX_STEPS,
        eval_freq: int = DEFAULT_EVAL_FREQ,
        save_freq: int = DEFAULT_SAVE_FREQ,
        log_dir: str = DEFAULT_LOG_DIR,
    ) -> None:
        self.cyber = cyber_layer
        self.physical = physical_layer
        self.num_episodes = num_episodes
        self.max_steps = max_steps_per_episode
        self.eval_freq = eval_freq
        self.save_freq = save_freq
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.metrics: dict[str, Any] = {
            "episode_rewards": [],
            "episode_lengths": [],
            "attack_success_rates": [],
            "defense_success_rates": [],
            "blue_target_hits": {b: [] for b in self.cyber.blue_agents},
            "epsilon_history": {b: [] for b in self.cyber.blue_agents},
        }

        self.best_defense_rate = 0.0
        self.start_time = time.time()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Main training loop."""
        print("=" * 70)
        print("BLUE RL TRAINING STARTED")
        print("=" * 70)

        for episode in range(1, self.num_episodes + 1):
            stats = self.run_episode(training=True)
            self._log_episode_stats(episode, stats)

            if episode % 10 == 0:
                self._print_progress(episode)

            if episode % self.eval_freq == 0:
                self.evaluate(episode)

            if episode % self.save_freq == 0:
                self.save_checkpoint(episode)

        self.save_checkpoint("final")
        self.plot_metrics()
        print("Training complete!")

    def run_episode(
        self, training: bool = True, proximity_map: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Run a single episode and collect experience."""
        self.cyber.reset_episode()
        self._reset_agent_states()

        episode_reward: dict[str, float] = {b: 0.0 for b in self.cyber.blue_agents}
        episode_success: dict[str, int] = {b: 0 for b in self.cyber.blue_agents}
        episode_attempts: dict[str, int] = {b: 0 for b in self.cyber.blue_agents}

        prev_states: dict[str, np.ndarray] = {}
        step = 0

        for step in range(self.max_steps):
            # Update proximity map from physical layer if available
            if self.physical and hasattr(self.physical, "get_proximity_map"):
                proximity_map = self.physical.get_proximity_map()

            # Collect observations before acting
            if self.cyber.use_rl_blue:
                prev_states = self._collect_observations(prev_states)

            # Step the simulation
            results = self.cyber.step_cyborg(
                screenshot_path="", proximity_map=proximity_map
            )

            # Store transitions and learn
            if self.cyber.use_rl_blue:
                for b in self.cyber.blue_agents:
                    if b not in results:
                        continue

                    info = results[b]
                    episode_reward[b] += info.get("custom_reward", 0.0)
                    episode_attempts[b] += 1
                    if info.get("obs_success", False):
                        episode_success[b] += 1

                    next_state = self._get_observation(b)
                    done = (step == self.max_steps - 1) or info.get(
                        "target_reached", False
                    )

                    self._store_transition(b, prev_states, next_state, info, done)
                    self._update_agent_target_state(b)
                    prev_states[b] = next_state

                    if training:
                        self.cyber.blue_rl_agents[b].learn(batch_size=DEFAULT_BATCH_SIZE)

            # Early termination
            if self._should_terminate_early(step):
                break

        # Episode cleanup
        if training and self.cyber.use_rl_blue:
            for b in self.cyber.blue_agents:
                self.cyber.blue_rl_agents[b].end_episode()

        defense_rate = self.cyber.defense_success / max(
            1, self.cyber.defense_attempts
        )
        attack_rate = self.cyber.attack_success / max(1, self.cyber.attack_attempts)

        return {
            "rewards": episode_reward,
            "defense_rate": defense_rate,
            "attack_rate": attack_rate,
            "length": step + 1,
            "blue_success": episode_success,
            "blue_attempts": episode_attempts,
        }

    def evaluate(self, episode: int) -> dict[str, Any]:
        """Run evaluation without exploration (epsilon = 0)."""
        print(f"\n--- Evaluation at Episode {episode} ---")

        # Save and zero out epsilon
        old_epsilons: dict[str, float] = {}
        if self.cyber.use_rl_blue:
            for b in self.cyber.blue_agents:
                old_epsilons[b] = self.cyber.blue_rl_agents[b].epsilon
                self.cyber.blue_rl_agents[b].epsilon = 0.0

        try:
            eval_stats = self.run_episode(training=False)
        finally:
            # Restore epsilon even if evaluation crashes
            for b, eps in old_epsilons.items():
                self.cyber.blue_rl_agents[b].epsilon = eps

        print(f"Eval Defense Rate: {eval_stats['defense_rate']:.3f}")
        print(f"Eval Attack Rate : {eval_stats['attack_rate']:.3f}")
        for b in self.cyber.blue_agents:
            print(
                f"  {b}: reward={eval_stats['rewards'][b]:.2f} "
                f"success={eval_stats['blue_success'][b]}/{eval_stats['blue_attempts'][b]}"
            )
        print("---\n")

        return eval_stats

    def save_checkpoint(self, episode: int | str) -> None:
        """Save model checkpoints and metrics."""
        if not self.cyber.use_rl_blue:
            return

        checkpoint_dir = self.log_dir / f"checkpoint_{episode}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        for b in self.cyber.blue_agents:
            path = checkpoint_dir / f"{b}.pt"
            self.cyber.blue_rl_agents[b].save(str(path))

        metrics_path = checkpoint_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(self.metrics, f, indent=2)

        print(f"[SAVE] Checkpoint saved to {checkpoint_dir}")

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        """Load model checkpoints."""
        if not self.cyber.use_rl_blue:
            return

        cp = Path(checkpoint_dir)
        for b in self.cyber.blue_agents:
            path = cp / f"{b}.pt"
            if path.exists():
                self.cyber.blue_rl_agents[b].load(str(path))
                print(f"[LOAD] Loaded {b} from {path}")

    def plot_metrics(self) -> None:
        """Generate training plots."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("[WARN] matplotlib not available, skipping plots")
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Episode rewards
        self._plot_with_smoothing(
            axes[0, 0],
            self.metrics["episode_rewards"],
            title="Average Blue Reward per Episode",
            ylabel="Reward",
        )

        # Defense success rate
        self._plot_with_smoothing(
            axes[0, 1],
            self.metrics["defense_success_rates"],
            title="Defense Success Rate",
            ylabel="Rate",
            ylim=(0, 1),
        )

        # Epsilon decay
        for b in self.cyber.blue_agents:
            if self.metrics["epsilon_history"][b]:
                axes[1, 0].plot(
                    self.metrics["epsilon_history"][b], label=b, alpha=0.7
                )
        axes[1, 0].set_title("Exploration Rate (Epsilon)")
        axes[1, 0].set_xlabel("Episode")
        axes[1, 0].set_ylabel("Epsilon")
        axes[1, 0].legend()

        # Target hits
        for b in self.cyber.blue_agents:
            if self.metrics["blue_target_hits"][b]:
                axes[1, 1].plot(
                    self.metrics["blue_target_hits"][b], label=b, alpha=0.7
                )
        axes[1, 1].set_title("Cumulative Target Hits")
        axes[1, 1].set_xlabel("Episode")
        axes[1, 1].set_ylabel("Hits")
        axes[1, 1].legend()

        plt.tight_layout()
        plot_path = self.log_dir / "training_metrics.png"
        plt.savefig(plot_path, dpi=150)
        print(f"[PLOT] Saved training plot to {plot_path}")
        plt.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reset_agent_states(self) -> None:
        """Reset RL agent target knowledge at episode start."""
        if not self.cyber.use_rl_blue:
            return

        for b in self.cyber.blue_agents:
            target = self.cyber.blue_targets.get(b)
            if target and b in self.cyber.blue_rl_agents:
                self.cyber.blue_rl_agents[b].set_target(target)
                is_comp = target in getattr(self.cyber, "compromised_nodes", set())
                self.cyber.blue_rl_agents[b].update_target_state(
                    target_compromised=is_comp
                )

    def _collect_observations(
        self, prev_states: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Get current observations for all Blue agents."""
        states: dict[str, np.ndarray] = {}
        for b in self.cyber.blue_agents:
            if b in prev_states:
                states[b] = prev_states[b]
            else:
                states[b] = self._get_observation(b)
        return states

    def _get_observation(self, agent: str) -> np.ndarray:
        """Safely get an observation vector for a Blue agent."""
        obs_builder = getattr(self.cyber, "obs_builder", None)
        agent_obj = self.cyber.blue_rl_agents.get(agent)
        dim = agent_obj.state_dim if agent_obj else 80

        try:
            if obs_builder is None:
                return np.zeros(dim, dtype=np.float32)
            if hasattr(obs_builder, "blue_obs"):
                return obs_builder.blue_obs(agent)
            if hasattr(obs_builder, "get_observation"):
                return obs_builder.get_observation(agent)
        except Exception as exc:
            print(f"[RLTrainer] Error getting obs for {agent}: {exc}")

        return np.zeros(dim, dtype=np.float32)

    def _store_transition(
        self,
        agent: str,
        prev_states: dict[str, np.ndarray],
        next_state: np.ndarray,
        info: dict[str, Any],
        done: bool,
    ) -> None:
        """Store a single transition in the agent's replay buffer."""
        if agent not in prev_states:
            return

        action_idx = info.get("action_idx")
        if action_idx is None:
            action_idx = self._action_name_to_idx(info.get("action_name", "Sleep"))

        reward = info.get("custom_reward", 0.0)
        if not isinstance(reward, (int, float)) or np.isnan(reward) or np.isinf(reward):
            reward = 0.0

        # Clamp extreme rewards for stability
        reward = float(np.clip(reward, -DEFAULT_CLIP_REWARD, DEFAULT_CLIP_REWARD))

        self.cyber.blue_rl_agents[agent].store_transition(
            prev_states[agent], action_idx, reward, next_state, float(done)
        )

    def _update_agent_target_state(self, agent: str) -> None:
        """Refresh the agent's knowledge of its target state."""
        target = self.cyber.blue_targets.get(agent)
        if not target:
            return

        is_comp = target in getattr(self.cyber, "compromised_nodes", set())
        if agent in self.cyber.blue_rl_agents:
            self.cyber.blue_rl_agents[agent].update_target_state(
                target_compromised=is_comp
            )

    def _should_terminate_early(self, step: int) -> bool:
        """Check whether the episode can end before max_steps."""
        red_active = any(
            self.cyber._all_red_sessions.get(r, {})
            for r in self.cyber.red_agents
        )
        if not red_active and not self.cyber.compromised_nodes:
            return True  # All threats cleared
        if step > 50 and not red_active:
            return True  # Red inactive for too long
        return False

    def _log_episode_stats(self, episode: int, stats: dict[str, Any]) -> None:
        """Append episode statistics to the metrics dict."""
        self.metrics["episode_rewards"].append(
            np.mean(list(stats["rewards"].values()))
        )
        self.metrics["episode_lengths"].append(stats["length"])
        self.metrics["attack_success_rates"].append(stats["attack_rate"])
        self.metrics["defense_success_rates"].append(stats["defense_rate"])

        for b in self.cyber.blue_agents:
            # agent_target_hits may not exist on reward_calc; getattr is safe
            hits = getattr(self.cyber.reward_calc, "agent_target_hits", {}).get(b, 0)
            self.metrics["blue_target_hits"][b].append(hits)

            if self.cyber.use_rl_blue:
                self.metrics["epsilon_history"][b].append(
                    self.cyber.blue_rl_agents[b].epsilon
                )

    def _print_progress(self, episode: int) -> None:
        """Print a concise training progress line."""
        rewards = self.metrics["episode_rewards"]
        defenses = self.metrics["defense_success_rates"]

        avg_reward = np.mean(rewards[-SMOOTHING_WINDOW:]) if rewards else 0.0
        avg_defense = np.mean(defenses[-SMOOTHING_WINDOW:]) if defenses else 0.0
        elapsed = time.time() - self.start_time

        eps_str = " ".join(
            f"{b}={self.cyber.blue_rl_agents[b].epsilon:.3f}"
            for b in self.cyber.blue_agents
        ) if self.cyber.use_rl_blue else "N/A"

        print(
            f"[EP {episode}/{self.num_episodes}] "
            f"avg_reward={avg_reward:.2f} "
            f"defense_rate={avg_defense:.3f} "
            f"eps=[{eps_str}] "
            f"time={elapsed:.1f}s"
        )

    def _plot_with_smoothing(
        self,
        ax: Any,
        data: list[float],
        title: str,
        ylabel: str,
        ylim: tuple[float, float] | None = None,
    ) -> None:
        """Plot raw data plus a moving average on the given axis."""
        ax.plot(data, alpha=0.3)
        if len(data) > SMOOTHING_WINDOW:
            smoothed = np.convolve(
                data, np.ones(SMOOTHING_WINDOW) / SMOOTHING_WINDOW, mode="valid"
            )
            ax.plot(
                range(SMOOTHING_WINDOW - 1, len(data)), smoothed, linewidth=2
            )
        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(ylim)

    @staticmethod
    def _action_name_to_idx(action_name: str | None) -> int:
        """Map a CybORG action name to its RL action index."""
        action_map = {
            "Sleep": 0,
            "Monitor": 1,
            "Analyse": 2,
            "Remove": 3,
            "Restore": 4,
        }

        if action_name in action_map:
            return action_map[action_name]

        lo = str(action_name).lower()
        if "sleep" in lo:
            return 0
        if "monitor" in lo:
            return 1
        if "analyse" in lo or "analyze" in lo:
            return 2
        if "remove" in lo:
            return 3
        if "restore" in lo:
            return 4
        return 0