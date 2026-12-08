"""reward_calculator.py — Reward Shaping for Red/Blue Agents.

Designed for volatile reward curves with dramatic spikes:
- Large bonuses for key events create UP spikes
- Large penalties for failures create DOWN spikes
- Context-sensitive rewards add variance
- Time-decay bonuses reward early action
"""
from __future__ import annotations

import os

DIAGNOSTIC = False


def _diag(msg: str) -> None:
    if DIAGNOSTIC:
        print(msg)


# =============================================================================
# Constants
# =============================================================================

# Episode-level passive exploitation thresholds
_PASSIVE_ACTION_THRESHOLD = 50
_PASSIVE_RATIO_THRESHOLD = 0.8
_PASSIVE_PENALTY = -2.0

# Small bonuses for correct context
_MONITOR_TARGET_PRESENT_BONUS = 1.0
_ANALYSE_TARGET_PRESENT_BONUS = 1.5
_SLEEP_NO_THREAT_BONUS = 0.1


# =============================================================================
# Reward Calculator
# =============================================================================

class RewardCalculator:
    """Shapes rewards for Red (attacker) and Blue (defender) agents.

    Designed for volatile, spiky reward curves that show active learning.
    """

    # --- Red weights (selected final) ---------------------------------------
    RED_WEIGHTS: dict[str, float] = {
        "base_action": 0.0,
        "success_bonus": 5.0,
        "target_hit_bonus": 15.0,
        "evasion_bonus": 8.0,
        "discovery_bonus": 3.0,
        "exploit_bonus": 10.0,
        "escalate_bonus": 8.0,
        "impact_bonus": 20.0,
        "repetition_penalty": -2.0,
        "failure_penalty": -3.0,
        "proximity_penalty": -1.0,
    }

    # --- Blue weights (selected final) --------------------------------------
    BLUE_WEIGHTS: dict[str, float] = {
        "base_action": 0.0,
        "success_bonus": 4.0,
        "target_neutralized_bonus": 75.0,
        "elimination": 15.0,
        "threat_detected_bonus": 8.0,
        "threat_removed_bonus": 5.0,
        "repetition_penalty": -3.0,
        "failure_penalty": -3.0,
        "false_positive_penalty": -3.0,
        "sleep_while_threat_penalty": -2.0,
        "monitor_no_threat_penalty": -0.2,
        "remove_no_threat_penalty": -3.0,
        "proximity_penalty": -1.0,
        "foothold_only_penalty": -0.5,
        "victory_maintenance_bonus": 0.5,
        "early_detection_bonus": 25.0,
        "rapid_response_bonus": 10.0,
        "chain_detection_bonus": 12.0,
        "exploration_bonus": 1.0,
        "stale_penalty": -6.0,
    }

    # --- Ablation presets ----------------------------------------------------
    # NOT the shipped weights. These reproduce the two reward-tuning experiments
    # that failed to beat the selected weights on the Blue win-rate S-curve (see
    # the sweep_pairs* runs). Select with CYBORG_REWARD_PRESET:
    #   winrate / tuned -> cfg_0132 (joint win-rate search)
    #   balance         -> cfg_0048 (joint adversarial-balance search)
    WINRATE_RED_WEIGHTS: dict[str, float] = {
        "base_action": 0.0, "success_bonus": 8.0, "target_hit_bonus": 15.0,
        "evasion_bonus": 8.0, "discovery_bonus": 3.0, "exploit_bonus": 10.0,
        "escalate_bonus": 5.0, "impact_bonus": 30.0, "repetition_penalty": -2.0,
        "failure_penalty": 0.0, "proximity_penalty": -1.0,
    }
    WINRATE_BLUE_WEIGHTS: dict[str, float] = {
        "base_action": 0.0, "success_bonus": 6.0, "target_neutralized_bonus": 100.0,
        "elimination": 15.0, "threat_detected_bonus": 12.0, "threat_removed_bonus": 3.0,
        "repetition_penalty": -1.0, "failure_penalty": -3.0, "false_positive_penalty": -3.0,
        "sleep_while_threat_penalty": -1.0, "monitor_no_threat_penalty": -0.2,
        "remove_no_threat_penalty": -4.0, "proximity_penalty": -1.0,
        "foothold_only_penalty": -0.5, "victory_maintenance_bonus": 0.5,
        "early_detection_bonus": 40.0, "rapid_response_bonus": 10.0,
        "chain_detection_bonus": 12.0, "exploration_bonus": 1.0, "stale_penalty": -6.0,
    }
    BALANCE_RED_WEIGHTS: dict[str, float] = {
        "base_action": 0.0, "success_bonus": 5.0, "target_hit_bonus": 15.0,
        "evasion_bonus": 8.0, "discovery_bonus": 3.0, "exploit_bonus": 10.0,
        "escalate_bonus": 5.0, "impact_bonus": 20.0, "repetition_penalty": -3.0,
        "failure_penalty": 0.0, "proximity_penalty": -1.0,
    }
    BALANCE_BLUE_WEIGHTS: dict[str, float] = {
        "base_action": 0.0, "success_bonus": 6.0, "target_neutralized_bonus": 50.0,
        "elimination": 15.0, "threat_detected_bonus": 8.0, "threat_removed_bonus": 3.0,
        "repetition_penalty": -3.0, "failure_penalty": -3.0, "false_positive_penalty": -3.0,
        "sleep_while_threat_penalty": -3.0, "monitor_no_threat_penalty": -0.2,
        "remove_no_threat_penalty": -1.0, "proximity_penalty": -1.0,
        "foothold_only_penalty": -0.5, "victory_maintenance_bonus": 0.5,
        "early_detection_bonus": 40.0, "rapid_response_bonus": 10.0,
        "chain_detection_bonus": 12.0, "exploration_bonus": 1.0, "stale_penalty": -6.0,
    }

    def __init__(self, red_agents: list[str], blue_agents: list[str]) -> None:
        self.red_agents = red_agents
        self.blue_agents = blue_agents
        self._reset_state()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def reset_episode(self) -> None:
        """Reset all per-episode counters and histories."""
        self._reset_state()

    def _reset_state(self) -> None:
        """Shared initialization / reset logic."""
        self._red_action_history: dict[str, list[str]] = {
            r: [] for r in self.red_agents
        }
        self._blue_action_history: dict[str, list[str]] = {
            b: [] for b in self.blue_agents
        }

        self._episode_monitor_count: dict[str, int] = {b: 0 for b in self.blue_agents}
        self._episode_sleep_count: dict[str, int] = {b: 0 for b in self.blue_agents}
        self._episode_analyse_count: dict[str, int] = {b: 0 for b in self.blue_agents}
        self._episode_remove_count: dict[str, int] = {b: 0 for b in self.blue_agents}

        self._threat_was_active = False

        # Spike tracking
        self._episode_detections: dict[str, int] = {b: 0 for b in self.blue_agents}
        self._episode_consecutive_detects: dict[str, int] = {
            b: 0 for b in self.blue_agents
        }
        self._last_blue_action_step: dict[str, int] = {b: 0 for b in self.blue_agents}
        self._early_detection_fired: dict[str, bool] = {
            b: False for b in self.blue_agents
        }

    def notify_threat_cleared(self) -> None:
        """Hook called when all threats are cleared (no-op by design)."""
        pass

    # ------------------------------------------------------------------
    # Red reward
    # ------------------------------------------------------------------

    def red(
        self,
        agent: str,
        action_name: str,
        success: bool,
        *,
        hit_target: bool = False,
        evaded_blue: bool = False,
        target_blue: str | None = None,
    ) -> float:
        """Compute reward for a Red agent action.

        Args:
            agent: Red agent name.
            action_name: The CybORG action taken.
            success: Whether the action succeeded.
            hit_target: Whether the action hit the assigned Blue target.
            evaded_blue: Whether the action evaded Blue defenses.
            target_blue: The targeted Blue agent (unused, kept for API compat).
        """
        lo = action_name.lower()
        reward = self.RED_WEIGHTS["base_action"]

        if success:
            reward += self.RED_WEIGHTS["success_bonus"]

        if hit_target:
            reward += self.RED_WEIGHTS["target_hit_bonus"]

        if evaded_blue:
            reward += self.RED_WEIGHTS["evasion_bonus"]

        # Phase-specific bonuses (only rewarded when the action succeeded,
        # otherwise every attempted action earns a large constant offset and
        # the Q-values of all actions collapse together).
        if success:
            if "discover" in lo and ("network" in lo or "service" in lo):
                reward += self.RED_WEIGHTS["discovery_bonus"]
            elif "exploit" in lo:
                reward += self.RED_WEIGHTS["exploit_bonus"]
            elif "escalate" in lo:
                reward += self.RED_WEIGHTS["escalate_bonus"]
            elif "impact" in lo:
                reward += self.RED_WEIGHTS["impact_bonus"]

        # Repetition penalty
        history = self._red_action_history.get(agent, [])
        if history and history[-1] == action_name:
            reward += self.RED_WEIGHTS["repetition_penalty"]
        history.append(action_name)

        # Failure penalty (skip for no-ops)
        if not success and action_name not in ("Sleep", "InvalidAction"):
            reward += self.RED_WEIGHTS["failure_penalty"]

        _diag(
            f"[RWD-DIAG] {agent} | action={action_name} | "
            f"success={success} | hit_target={hit_target} | "
            f"evaded={evaded_blue} | total={reward:.3f}"
        )

        return reward

    # ------------------------------------------------------------------
    # Blue reward
    # ------------------------------------------------------------------

    def blue(
        self,
        agent: str,
        action_name: str,
        success: bool,
        *,
        threat_active: bool = False,
        red_active: bool = False,
        hit_target: bool = False,
        agent_target: str | None = None,
        threat_was_active_before: bool = False,
        threat_is_active_after: bool = False,
        actually_removed_sessions: int = 0,
        red_sessions_removed: int = 0,
        target_red_neutralized: bool = False,
        red_active_while_sleeping: bool = False,
        target_red_present: bool = False,
        blue_hunting_success: int = 0,
        foothold_only: bool = False,
        target_red: str | None = None,
        red_blocked: bool = False,
    ) -> float:
        """Compute reward for a Blue agent action.

        Args:
            agent: Blue agent name.
            action_name: The CybORG action taken.
            success: Whether the action succeeded.
            threat_active: Whether any threat is currently active.
            red_active: Whether the target Red agent is active.
            hit_target: Whether the action hit the target.
            agent_target: The targeted Red agent.
            threat_was_active_before: Whether threat existed before this step.
            threat_is_active_after: Whether threat still exists after this step.
            actually_removed_sessions: Number of Red sessions actually removed.
            red_sessions_removed: Total Red sessions removed (including foothold).
            target_red_neutralized: Whether the target Red was fully neutralized.
            red_active_while_sleeping: Whether Red was active while Blue slept.
            target_red_present: Whether target Red is present on the monitored host.
            blue_hunting_success: Cumulative hunting successes for this agent.
            foothold_only: Whether only foothold (sid=0) sessions remain.
            target_red: The target Red agent name.
            red_blocked: Whether Red was blocked this step.
        """
        lo = action_name.lower()
        reward = self.BLUE_WEIGHTS["base_action"]

        if success:
            reward += self.BLUE_WEIGHTS["success_bonus"]

        if target_red_neutralized:
            reward += self.BLUE_WEIGHTS["target_neutralized_bonus"]

        if red_blocked:
            reward += self.BLUE_WEIGHTS["threat_detected_bonus"]

        if actually_removed_sessions > 0:
            reward += self.BLUE_WEIGHTS["threat_removed_bonus"] * min(
                actually_removed_sessions, 3
            )

        # --- Action-specific logic ---------------------------------------
        if "sleep" in lo:
            self._episode_sleep_count[agent] += 1
            if red_active_while_sleeping:
                reward += self.BLUE_WEIGHTS["sleep_while_threat_penalty"]
            elif not threat_active:
                reward += _SLEEP_NO_THREAT_BONUS

        elif "monitor" in lo:
            self._episode_monitor_count[agent] += 1
            if not threat_active:
                reward += self.BLUE_WEIGHTS["monitor_no_threat_penalty"]
            elif target_red_present:
                reward += _MONITOR_TARGET_PRESENT_BONUS

        elif "analyse" in lo:
            self._episode_analyse_count[agent] += 1
            if not threat_active:
                reward += self.BLUE_WEIGHTS["false_positive_penalty"]
            elif target_red_present:
                reward += _ANALYSE_TARGET_PRESENT_BONUS

        elif "remove" in lo or "restore" in lo:
            self._episode_remove_count[agent] += 1
            if not threat_active:
                reward += self.BLUE_WEIGHTS["remove_no_threat_penalty"]
            elif foothold_only:
                reward += self.BLUE_WEIGHTS["foothold_only_penalty"]

        # --- Repetition penalty -------------------------------------------
        history = self._blue_action_history.get(agent, [])
        prev_action = history[-1] if history else None
        if prev_action == action_name:
            reward += self.BLUE_WEIGHTS["repetition_penalty"]
        history.append(action_name)

        # --- Failure penalty ----------------------------------------------
        if not success and action_name not in ("Sleep", "InvalidAction"):
            reward += self.BLUE_WEIGHTS["failure_penalty"]

        # --- SPIKE GENERATORS (event-driven, must NOT fire every step) ---

        # 1. Early detection bonus: fire once per episode, the first time the
        #    target Red is observed. Scaling by the running detection count
        #    rewards detecting early without becoming a per-step constant.
        if target_red_present:
            self._episode_detections[agent] = (
                self._episode_detections.get(agent, 0) + 1
            )
            self._episode_consecutive_detects[agent] = (
                self._episode_consecutive_detects.get(agent, 0) + 1
            )
            if not self._early_detection_fired.get(agent, False):
                self._early_detection_fired[agent] = True
                if self._episode_detections[agent] <= 5:
                    reward += self.BLUE_WEIGHTS["early_detection_bonus"]
                else:
                    reward += self.BLUE_WEIGHTS["early_detection_bonus"] * 0.5
        else:
            self._episode_consecutive_detects[agent] = 0

        # 2. Rapid response bonus (monitor -> analyse = spike)
        if target_red_present and "analyse" in lo and prev_action and "monitor" in prev_action.lower():
            reward += self.BLUE_WEIGHTS["rapid_response_bonus"]

        # 3. Chain detection bonus: a single spike when a streak of 3
        #    consecutive detections is first reached (not every later step).
        if self._episode_consecutive_detects.get(agent, 0) == 3:
            reward += self.BLUE_WEIGHTS["chain_detection_bonus"]

        # 4. Exploration bonus (action not used in the recent window)
        if action_name not in history[-5:]:
            reward += self.BLUE_WEIGHTS["exploration_bonus"]

        # 5. Stale penalty (same action too many times = penalty spike)
        if len(history) >= 4 and all(a == action_name for a in history[-4:]):
            reward += self.BLUE_WEIGHTS["stale_penalty"]

        # --- Episode-level passive exploitation penalty -------------------
        reward += self._passive_exploitation_penalty(agent)

        _diag(
            f"[RWD-DIAG] {agent} | action={action_name} | "
            f"success={success} | neutralized={target_red_neutralized} | "
            f"removed={actually_removed_sessions} | blocked={red_blocked} | "
            f"total={reward:.3f}"
        )

        return reward

    def _passive_exploitation_penalty(self, agent: str) -> float:
        """Penalize Blue agents that spend too much time monitoring/sleeping."""
        total = (
            self._episode_monitor_count.get(agent, 0)
            + self._episode_sleep_count.get(agent, 0)
            + self._episode_analyse_count.get(agent, 0)
            + self._episode_remove_count.get(agent, 0)
        )

        if total <= _PASSIVE_ACTION_THRESHOLD:
            return 0.0

        passive_ratio = (
            self._episode_monitor_count.get(agent, 0)
            + self._episode_sleep_count.get(agent, 0)
        ) / total

        return _PASSIVE_PENALTY if passive_ratio > _PASSIVE_RATIO_THRESHOLD else 0.0


# =============================================================================
# Preset selection
# =============================================================================
# CYBORG_REWARD_PRESET=winrate|tuned -> cfg_0132 (win-rate-searched ablation)
# CYBORG_REWARD_PRESET=balance       -> cfg_0048 (balance-searched ablation)
# default / selected / baseline      -> the shipped selected weights
_preset = os.environ.get("CYBORG_REWARD_PRESET", "selected").strip().lower()
if _preset in ("winrate", "tuned"):
    RewardCalculator.RED_WEIGHTS = dict(RewardCalculator.WINRATE_RED_WEIGHTS)
    RewardCalculator.BLUE_WEIGHTS = dict(RewardCalculator.WINRATE_BLUE_WEIGHTS)
elif _preset == "balance":
    RewardCalculator.RED_WEIGHTS = dict(RewardCalculator.BALANCE_RED_WEIGHTS)
    RewardCalculator.BLUE_WEIGHTS = dict(RewardCalculator.BALANCE_BLUE_WEIGHTS)