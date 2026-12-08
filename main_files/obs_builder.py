"""obs_builder.py — Observation Builder for Blue RL Agents."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from attack_fsm import ATTACK_PHASES

DIAGNOSTIC = False


def _diag(msg: str) -> None:
    if DIAGNOSTIC:
        print(msg)


OBS_DIM_BLUE = 80
OBS_DIM_RED = 64

# =============================================================================
# Observation layout (must stay stable — RL weights depend on it)
# =============================================================================

# 0–10  : Core proximity & metadata
_IDX_DISTANCE = 0
_IDX_HAS_NEARBY = 1
_IDX_ACTION_HISTORY_LEN = 2
_IDX_HAS_TARGET = 3
_IDX_EP_PROGRESS = 4
_IDX_BLUE_SUCCESS_RATE = 5
_IDX_BLUE_ATTEMPTS_NORM = 6
_IDX_TARGET_REACHED = 7
_IDX_TARGET_NEUTRALIZED = 8
_IDX_ESCALATION_ATTEMPTED = 9
_IDX_ESCALATION_AGE = 10

# 11–15 : Global state
_IDX_GLOBAL_RED_COUNT = 11
_IDX_GLOBAL_BLUE_COUNT = 12
_IDX_ANY_RED_ACTIVE = 13
_IDX_DETECTED_RATIO = 14
_IDX_RESILIENCE = 15

# 16–19 : Node counts
_IDX_COMPROMISED_COUNT = 16
_IDX_DOS_COUNT = 17
_IDX_RECOVERED_COUNT = 18
_IDX_BLACKHOLE_COUNT = 19

# 20–23 : Rates & rewards
_IDX_ATK_RATE = 20
_IDX_DEF_RATE = 21
_IDX_RECENT_REWARD = 22
_IDX_TOTAL_OP_SESSIONS = 23

# 24–63 : Per-host features (4 hosts × 10 slots)
_HOST_FEATURES_START = 24
_HOST_FEATURES_PER_HOST = 10
_MAX_HOSTS_IN_OBS = 4

# 64–75 : Target-red specific
_IDX_TARGET_RED_EXISTS = 64
_IDX_TARGET_RED_HOST_EXISTS = 65
_IDX_TARGET_RED_HOST_COMPROMISED = 66
_IDX_TARGET_RED_SESSION_COUNT = 67
_IDX_TARGET_RED_FOOTHOLD = 68
_IDX_TARGET_RED_REACHED = 69
_IDX_TARGET_RED_PHASE_START = 70

# 76–79 : Padding / meta
_IDX_RL_MODE = 76
_IDX_ATK_WINDOW_SIZE = 77
_IDX_RESERVED_1 = 78
_IDX_RESERVED_2 = 79


# =============================================================================
# Helpers
# =============================================================================

def _count_operational_sessions(sessions: dict[str, Any]) -> int:
    """Count sessions with sid > 0 across a dict of session values."""
    total = 0
    for sid in sessions.values():
        if isinstance(sid, int):
            if sid > 0:
                total += 1
        elif isinstance(sid, list):
            total += sum(1 for s in sid if s and s > 0)
        elif isinstance(sid, dict):
            total += sum(1 for v in sid.values() if isinstance(v, (int, float)) and v > 0)
    return total


def _has_foothold(sessions: dict[str, Any]) -> bool:
    """True if any session has sid == 0 (foothold)."""
    for sid in sessions.values():
        if isinstance(sid, int):
            if sid == 0:
                return True
        elif isinstance(sid, list):
            if any(s == 0 for s in sid):
                return True
        elif isinstance(sid, dict):
            if any(v == 0 for v in sid.values() if isinstance(v, (int, float))):
                return True
    return False


def _privilege_level(priv: str | None) -> float:
    """Map privilege string to a scalar [0, 0.5, 1.0]."""
    if priv in ("root", "admin", "system", "privileged"):
        return 1.0
    if priv == "user":
        return 0.5
    return 0.0


def _host_encoding(host: str) -> float:
    """Deterministic float in [0, 1) derived from host name characters."""
    return (sum(ord(c) for c in host) % 1000) / 1000.0


# =============================================================================
# Builder
# =============================================================================

class ObsBuilder:
    """Constructs 80-dimensional observation vectors for Blue RL agents."""

    NUM_BLUE_ACTIONS = 5  # Sleep, Monitor, Analyse, Remove, Restore

    def __init__(
        self,
        cyber_layer: Any,
        state_dim: int = OBS_DIM_BLUE,
        max_hosts: int = 10,
        max_steps: int = 500,
    ) -> None:
        self.cyber = cyber_layer
        self.state_dim = state_dim
        self.max_hosts = max_hosts
        self.max_steps = max_steps

        self.action_history: dict[str, deque[str]] = {
            b: deque(maxlen=10)
            for b in getattr(cyber_layer, "blue_agents", [])
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        for hist in self.action_history.values():
            hist.clear()

    def blue_obs(
        self, agent_id: str, proximity_map: dict[str, Any] | None = None
    ) -> np.ndarray:
        """Build an 80-dim observation vector for a Blue RL agent."""
        proximity_map = proximity_map or {}
        obs = np.zeros(self.state_dim, dtype=np.float32)

        # --- shortcuts to cyber layer state --------------------------------
        cyber = self.cyber
        step_count = getattr(cyber, "step_count", 0)
        blue_targets = getattr(cyber, "blue_targets", {})
        target_red = blue_targets.get(agent_id)

        red_agents = getattr(cyber, "red_agents", [])
        blue_agents = getattr(cyber, "blue_agents", [])
        compromised_nodes = getattr(cyber, "compromised_nodes", set())
        dos_nodes = getattr(cyber, "dos_nodes", set())
        recovered_nodes = getattr(cyber, "recovered_nodes", set())
        blackhole_nodes = getattr(cyber, "blackhole_nodes", set())

        prox = proximity_map.get(agent_id, {})
        distance = prox.get("distance_to_target", 1.0)
        nearby_hosts = prox.get("nearby_hosts", [])

        # === Section 0–10: Core proximity & metadata =======================
        obs[_IDX_DISTANCE] = float(distance)
        obs[_IDX_HAS_NEARBY] = 1.0 if nearby_hosts else 0.0
        obs[_IDX_ACTION_HISTORY_LEN] = len(self.action_history.get(agent_id, [])) / 10.0
        obs[_IDX_HAS_TARGET] = 1.0 if target_red else 0.0
        obs[_IDX_EP_PROGRESS] = step_count / max(1, self.max_steps)

        blue_attempts = getattr(cyber, "blue_attempts", {}).get(agent_id, 0)
        blue_success = getattr(cyber, "blue_success", {}).get(agent_id, 0)
        obs[_IDX_BLUE_SUCCESS_RATE] = blue_success / max(1, blue_attempts)
        obs[_IDX_BLUE_ATTEMPTS_NORM] = min(blue_attempts / 100.0, 1.0)

        reached = agent_id in getattr(cyber, "target_reached_at", {})
        obs[_IDX_TARGET_REACHED] = 1.0 if reached else 0.0

        neutralized = (
            target_red
            and hasattr(cyber, "neutralized_red_agents")
            and target_red in cyber.neutralized_red_agents
        )
        obs[_IDX_TARGET_NEUTRALIZED] = 1.0 if neutralized else 0.0

        escalation_attempted = 0.0
        escalation_age = 0.0
        if hasattr(cyber, "_blue_escalation_attempts"):
            escalation = cyber._blue_escalation_attempts.get(agent_id, {})
            red_host = None
            if target_red and hasattr(cyber, "_get_red_agent_host"):
                try:
                    red_host = cyber._get_red_agent_host(target_red)
                except Exception:
                    pass
            if red_host and red_host in escalation:
                escalation_attempted = 1.0 if escalation[red_host].get("attempted") else 0.0
                steps_since = step_count - escalation[red_host].get("step", 0)
                escalation_age = min(steps_since / 20.0, 1.0)
        obs[_IDX_ESCALATION_ATTEMPTED] = escalation_attempted
        obs[_IDX_ESCALATION_AGE] = escalation_age

        # === Section 11–15: Global state ===================================
        obs[_IDX_GLOBAL_RED_COUNT] = len(red_agents) / 10.0
        obs[_IDX_GLOBAL_BLUE_COUNT] = len(blue_agents) / 10.0

        any_red_active = any(
            getattr(cyber, "_all_red_sessions", {}).get(r)
            for r in red_agents
        )
        obs[_IDX_ANY_RED_ACTIVE] = 1.0 if any_red_active else 0.0

        detected = getattr(cyber, "detected_attackers", set())
        obs[_IDX_DETECTED_RATIO] = len(detected) / max(1, len(red_agents))
        obs[_IDX_RESILIENCE] = getattr(cyber, "resilience_score", 100) / 100.0

        # === Section 16–19: Node counts ====================================
        obs[_IDX_COMPROMISED_COUNT] = len(compromised_nodes) / max(1, self.max_hosts)
        obs[_IDX_DOS_COUNT] = len(dos_nodes) / max(1, self.max_hosts)
        obs[_IDX_RECOVERED_COUNT] = len(recovered_nodes) / max(1, self.max_hosts)
        obs[_IDX_BLACKHOLE_COUNT] = len(blackhole_nodes) / max(1, self.max_hosts)

        # === Section 20–23: Rates & rewards ================================
        attack_success = getattr(cyber, "attack_success", 0)
        attack_attempts = getattr(cyber, "attack_attempts", 1)
        defense_success = getattr(cyber, "defense_success", 0)
        defense_attempts = getattr(cyber, "defense_attempts", 1)

        obs[_IDX_ATK_RATE] = attack_success / max(1, attack_attempts)
        obs[_IDX_DEF_RATE] = defense_success / max(1, defense_attempts)

        recent_rewards = getattr(cyber, "recent_rewards", {}).get(agent_id, [])
        if recent_rewards:
            obs[_IDX_RECENT_REWARD] = np.mean(recent_rewards[-5:]) / 10.0

        total_op_sessions = 0
        if hasattr(cyber, "sessions"):
            for red in red_agents:
                try:
                    sessions = cyber.sessions.get_agent_sessions(red)
                    total_op_sessions += _count_operational_sessions(sessions)
                except Exception:
                    pass
        obs[_IDX_TOTAL_OP_SESSIONS] = min(total_op_sessions / 10.0, 1.0)

        # === Section 24–63: Per-host features =============================
        host_list = []
        if hasattr(cyber, "scenario") and hasattr(cyber.scenario, "hostnames"):
            host_list = list(cyber.scenario.hostnames)[:_MAX_HOSTS_IN_OBS]
        if not host_list:
            host_list = ["Enterprise0", "Enterprise1", "Op_Host0", "User0"]

        red_host = None
        if target_red and hasattr(cyber, "_get_red_agent_host"):
            try:
                red_host = cyber._get_red_agent_host(target_red)
            except Exception:
                pass

        for i, host in enumerate(host_list):
            base = _HOST_FEATURES_START + i * _HOST_FEATURES_PER_HOST
            if base + 9 >= self.state_dim:
                break

            is_comp = 1.0 if host in compromised_nodes else 0.0
            is_dos = 1.0 if host in dos_nodes else 0.0
            is_rec = 1.0 if host in recovered_nodes else 0.0

            red_presence = 0
            op_sessions = 0
            for red in red_agents:
                try:
                    if cyber._is_red_on_host(red, host):
                        red_presence += 1
                except Exception:
                    pass
                try:
                    sessions = cyber.sessions.get_agent_sessions(red)
                    op_sessions += _count_operational_sessions(sessions)
                except Exception:
                    pass

            priv = 0.0
            try:
                privs = cyber.sessions.get_session_privileges(agent_id)
                priv = _privilege_level(privs.get(host))
            except Exception:
                pass

            obs[base + 0] = is_comp
            obs[base + 1] = is_dos
            obs[base + 2] = is_rec
            obs[base + 3] = red_presence / max(1, len(red_agents))
            obs[base + 4] = min(op_sessions / 5.0, 1.0)
            obs[base + 5] = _host_encoding(host)
            obs[base + 6] = 1.0 if host == red_host else 0.0
            obs[base + 7] = priv
            # base + 8, 9 reserved for future host features
            obs[base + 8] = 0.0
            obs[base + 9] = 0.0

        # === Section 64–75: Target-red specific ============================
        if target_red:
            obs[_IDX_TARGET_RED_EXISTS] = 1.0
            if red_host:
                obs[_IDX_TARGET_RED_HOST_EXISTS] = 1.0
                obs[_IDX_TARGET_RED_HOST_COMPROMISED] = (
                    1.0 if red_host in compromised_nodes else 0.0
                )

                session_count = 0
                foothold = False
                try:
                    sessions = cyber.sessions.get_agent_sessions(target_red)
                    session_count = _count_operational_sessions(sessions)
                    foothold = _has_foothold(sessions)
                except Exception:
                    pass

                obs[_IDX_TARGET_RED_SESSION_COUNT] = min(session_count / 5.0, 1.0)
                obs[_IDX_TARGET_RED_FOOTHOLD] = 1.0 if foothold else 0.0
                obs[_IDX_TARGET_RED_REACHED] = 1.0 if reached else 0.0

            if hasattr(cyber, "red_fsms"):
                fsm = cyber.red_fsms.get(target_red)
                if fsm and hasattr(fsm, "phase") and fsm.phase in ATTACK_PHASES:
                    phase_idx = ATTACK_PHASES.index(fsm.phase)
                    slot = _IDX_TARGET_RED_PHASE_START + phase_idx
                    if slot < self.state_dim:
                        obs[slot] = 1.0

        # === Section 76–79: Padding =======================================
        obs[_IDX_RL_MODE] = 1.0 if getattr(cyber, "_rl_mode", False) else 0.0
        obs[_IDX_ATK_WINDOW_SIZE] = getattr(cyber, "_atk_window_size", 50) / 100.0
        obs[_IDX_RESERVED_1] = 0.0
        obs[_IDX_RESERVED_2] = 0.0

        _diag(
            f"[OBS-DIAG] {agent_id} | "
            f"dist={distance:.3f} | has_target={obs[_IDX_HAS_TARGET]:.0f} | "
            f"threat={obs[_IDX_ANY_RED_ACTIVE]:.0f} | "
            f"compromised={len(compromised_nodes)} | "
            f"resilience={obs[_IDX_RESILIENCE]:.2f} | "
            f"target_reached={obs[_IDX_TARGET_REACHED]:.0f} | "
            f"phase={obs[_IDX_TARGET_RED_PHASE_START:_IDX_TARGET_RED_PHASE_START+5]}"
        )

        return obs

    # ------------------------------------------------------------------
    # Action mask
    # ------------------------------------------------------------------

    def get_valid_action_mask(
        self, agent_id: str, proximity_map: dict[str, Any] | None = None
    ) -> np.ndarray:
        """Return a binary mask over the 5 Blue actions."""
        proximity_map = proximity_map or {}
        mask = np.ones(self.NUM_BLUE_ACTIONS, dtype=np.float32)

        prox = proximity_map.get(agent_id, {})
        distance = prox.get("distance_to_target", 1.0)
        target_red = getattr(self.cyber, "blue_targets", {}).get(agent_id)

        # Too far to interact
        if distance > 0.5:
            mask[1] = 0.0  # Monitor
            mask[2] = 0.0  # Analyse
            mask[3] = 0.0  # Remove

        if not target_red:
            mask[2] = 0.0  # Analyse
            mask[3] = 0.0  # Remove
            return mask

        try:
            red_host = self.cyber._get_red_agent_host(target_red)
            if red_host:
                red_present = self.cyber._is_red_on_host(target_red, red_host)
                if not red_present:
                    mask[2] = 0.0
                    mask[3] = 0.0

                compromised = red_host in getattr(self.cyber, "compromised_nodes", set())
                if not compromised:
                    mask[3] = 0.0
        except Exception:
            pass

        return mask

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    def record_blue_action(self, agent_id: str, action_name: str) -> None:
        if agent_id not in self.action_history:
            self.action_history[agent_id] = deque(maxlen=10)
        self.action_history[agent_id].append(action_name)

    # ------------------------------------------------------------------
    # Red observation
    # ------------------------------------------------------------------

    def red_obs(self, agent_id: str) -> np.ndarray:
        """Build an observation vector for a Red RL attacker.

        Layout (state_dim = OBS_DIM_RED = 64):
          0  episode progress
          1  own attempts (normalised)
          2  own success rate
          3  own operational sessions (normalised)
          4  own foothold present (sid == 0)
          5  own has any session
          6  own max privilege level [0, 0.5, 1]
          7  own known IPs (normalised)
          8-12  last action one-hot
          13 target (blue host) reached
          14 global attack rate
          15 global defence rate
          16 recent own reward (normalised)
          17-20 compromised / dos / recovered / blackhole counts
          21 target blue host known
          22 red present on target host
          23 own sessions on target host (normalised)
          30-53 per-host block (4 hosts x 6 slots)
          55 blue agent count, 56 red agent count
        """
        obs = np.zeros(OBS_DIM_RED, dtype=np.float32)
        cyber = self.cyber
        step_count = getattr(cyber, "step_count", 0)
        red_agents = getattr(cyber, "red_agents", [])
        blue_agents = getattr(cyber, "blue_agents", [])
        red_targets = getattr(cyber, "red_targets", {})
        compromised_nodes = getattr(cyber, "compromised_nodes", set())
        dos_nodes = getattr(cyber, "dos_nodes", set())
        recovered_nodes = getattr(cyber, "recovered_nodes", set())
        blackhole_nodes = getattr(cyber, "blackhole_nodes", set())

        obs[0] = step_count / max(1, self.max_steps)

        attempts = getattr(cyber, "red_attempts", {}).get(agent_id, 0)
        success = getattr(cyber, "red_success", {}).get(agent_id, 0)
        obs[1] = min(attempts / 100.0, 1.0)
        obs[2] = success / max(1, attempts)

        sessions = {}
        try:
            sessions = cyber.sessions.get_agent_sessions(agent_id)
        except Exception:
            sessions = getattr(cyber, "_all_red_sessions", {}).get(agent_id, {})

        op_sessions = _count_operational_sessions(sessions)
        obs[3] = min(op_sessions / 5.0, 1.0)
        obs[4] = 1.0 if _has_foothold(sessions) else 0.0
        obs[5] = 1.0 if sessions else 0.0

        max_priv = 0.0
        try:
            privs = cyber.sessions.get_session_privileges(agent_id)
            for _, p in privs.items():
                max_priv = max(max_priv, _privilege_level(p))
        except Exception:
            pass
        obs[6] = max_priv

        known_ips = getattr(cyber, "_all_red_known_ips", {}).get(agent_id, []) or []
        obs[7] = min(len(known_ips) / 10.0, 1.0)

        last_action = getattr(cyber, "_red_last_action", {}).get(agent_id)
        if last_action:
            try:
                from rl_agent import RedRLAgent
                names = RedRLAgent.ACTION_NAMES
                if last_action in names:
                    obs[8 + names.index(last_action)] = 1.0
            except Exception:
                pass

        reached = agent_id in getattr(cyber, "target_reached_at", {})
        obs[13] = 1.0 if reached else 0.0

        obs[14] = getattr(cyber, "attack_success", 0) / max(
            1, getattr(cyber, "attack_attempts", 1)
        )
        obs[15] = getattr(cyber, "defense_success", 0) / max(
            1, getattr(cyber, "defense_attempts", 1)
        )

        cum_reward = getattr(cyber, "cumulative_red_reward", {}).get(agent_id, 0.0)
        obs[16] = max(-1.0, min(1.0, cum_reward / 100.0))

        obs[17] = len(compromised_nodes) / max(1, self.max_hosts)
        obs[18] = len(dos_nodes) / max(1, self.max_hosts)
        obs[19] = len(recovered_nodes) / max(1, self.max_hosts)
        obs[20] = len(blackhole_nodes) / max(1, self.max_hosts)

        target_blue = red_targets.get(agent_id)
        target_blue_host = None
        if target_blue and hasattr(cyber, "_get_blue_agent_host"):
            try:
                target_blue_host = cyber._get_blue_agent_host(target_blue)
            except Exception:
                target_blue_host = None
        obs[21] = 1.0 if target_blue_host else 0.0
        if target_blue_host:
            obs[22] = 1.0 if sessions.get(target_blue_host) else 0.0
            sid_val = sessions.get(target_blue_host)
            obs[23] = min(
                (_count_operational_sessions({target_blue_host: sid_val})) / 3.0, 1.0
            ) if sid_val is not None else 0.0

        host_list = []
        if hasattr(cyber, "scenario") and hasattr(cyber.scenario, "hostnames"):
            host_list = list(cyber.scenario.hostnames)[:4]
        for i, host in enumerate(host_list):
            base = 30 + i * 6
            if base + 5 >= OBS_DIM_RED:
                break
            sid_val = sessions.get(host)
            obs[base + 0] = 1.0 if sid_val else 0.0
            obs[base + 1] = min(
                (_count_operational_sessions({host: sid_val})) / 3.0, 1.0
            ) if sid_val is not None else 0.0
            priv = 0.0
            try:
                priv = _privilege_level(cyber.sessions.get_session_privileges(agent_id).get(host))
            except Exception:
                pass
            obs[base + 2] = priv
            obs[base + 3] = 1.0 if host in compromised_nodes else 0.0
            obs[base + 4] = 1.0 if host == target_blue_host else 0.0
            obs[base + 5] = _host_encoding(host)

        obs[55] = len(blue_agents) / 10.0
        obs[56] = len(red_agents) / 10.0

        return obs