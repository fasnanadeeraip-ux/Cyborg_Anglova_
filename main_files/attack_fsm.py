"""attack_fsm.py — Attack Finite State Machine for CybORG agents.

Extracted from cyber_layer.py to prevent circular imports.
"""

from __future__ import annotations

from typing import Any

DIAGNOSTIC = False


def _diag(msg: str) -> None:
    if DIAGNOSTIC:
        print(msg)


# =============================================================================
# CybORG compatibility
# =============================================================================

_TRUE_VALUES: set[Any] = {True, "TRUE", "True", 1, "1", "SUCCESS"}

try:
    from CybORG.Shared.Enums import TrinaryEnum

    _TRUE_VALUES.add(TrinaryEnum.TRUE)
except Exception:
    pass


def obs_is_success(obs: Any) -> bool:
    """Return True if a CybORG observation indicates success.

    Handles both CybORG observation objects and plain dictionaries.
    """
    if obs is None:
        return False

    success = getattr(obs, "success", None)
    if success is None and isinstance(obs, dict):
        success = obs.get("success")
    if success is None:
        return False

    try:
        if success in _TRUE_VALUES:
            return True
    except TypeError:
        # TrinaryEnum and similar enums are unhashable.
        pass

    text = str(success).upper()
    return text in {"TRUE", "1", "SUCCESS"} or text.endswith(".TRUE")


# =============================================================================
# Attack FSM
# =============================================================================

ATTACK_PHASES = [
    "discover_hosts",
    "discover_services",
    "exploit",
    "escalate",
    "impact",
]


class AttackFSM:
    """Finite-state machine modelling a red-team kill chain.

    Progresses through five phases: host discovery → service discovery →
    exploitation → privilege escalation → impact.  After a full cycle the
    FSM skips host discovery and restarts at service discovery.

    Attributes:
        MAX_ATTEMPTS: Max consecutive attempts before forcing a phase transition.
            Set to 12 to allow reasonable exploration before giving up.
        STREAK_LIMIT: Max consecutive failures in exploit/escalate before
            forcing a transition. Set to 3 to detect "stuck" agents quickly.
    """

    PHASES = ATTACK_PHASES
    PHASE_ACTIONS = {
        "discover_hosts": "DiscoverRemoteSystems",
        "discover_services": "DiscoverNetworkServices",
        "exploit": "ExploitRemoteService",
        "escalate": "PrivilegeEscalate",
        "impact": "Impact",
    }
    SUCCESSES_TO_ADVANCE = {
        "discover_hosts": 1,
        "discover_services": 1,
        "exploit": 1,
        "escalate": 1,
        "impact": 2,
    }
    MAX_ATTEMPTS = 12
    STREAK_LIMIT = 3

    def __init__(self) -> None:
        self.phase_idx = 0
        self.success_count = 0
        self.attempt_count = 0
        self._fail_streak = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def phase(self) -> str:
        """Current kill-chain phase name."""
        return self.PHASES[self.phase_idx]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def desired_action(self) -> str:
        """Return the CybORG action name for the current phase."""
        return self.PHASE_ACTIONS[self.phase]

    def advance(self, ok: bool) -> None:
        """Feed the result of the last action and update state.

        Args:
            ok: Whether the last action succeeded.
        """
        self.attempt_count += 1

        if ok:
            self.success_count += 1
            self._fail_streak = 0
        else:
            self._fail_streak += 1

        needed = self.SUCCESSES_TO_ADVANCE.get(self.phase, 1)
        timed_out = self.attempt_count >= self.MAX_ATTEMPTS
        stuck = (
            self.phase in ("exploit", "escalate", "impact")
            and self._fail_streak >= self.STREAK_LIMIT
        )

        _diag(
            f"[FSM-DIAG] {self.phase} | ok={ok} | "
            f"attempts={self.attempt_count}/{self.MAX_ATTEMPTS} | "
            f"successes={self.success_count}/{needed} | "
            f"streak={self._fail_streak} | "
            f"timed_out={timed_out} | stuck={stuck}"
        )

        if self.success_count >= needed or timed_out or stuck:
            old_phase = self.phase
            self._transition()
            _diag(f"[FSM-DIAG] Transition: {old_phase} -> {self.phase}")

    def reset(self) -> None:
        """Return to the initial discovery phase."""
        self.phase_idx = 0
        self.success_count = 0
        self.attempt_count = 0
        self._fail_streak = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _transition(self) -> None:
        """Move to the next phase and reset counters."""
        needed = self.SUCCESSES_TO_ADVANCE.get(self.phase, 1)

        if self.success_count >= needed:
            # Natural progression — advance one phase.  When wrapping
            # around after impact, skip host discovery (index 0).
            self.phase_idx = (self.phase_idx + 1) % len(self.PHASES)
            if self.phase_idx == 0:
                self.phase_idx = 1
        else:
            # Timeout or stuck — restart at service discovery.
            self.phase_idx = 1

        self.success_count = 0
        self.attempt_count = 0
        self._fail_streak = 0