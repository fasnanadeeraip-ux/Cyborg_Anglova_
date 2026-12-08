"""cyber_layer.py — CybORG Integration Layer (Refactored)"""

from __future__ import annotations

import atexit
import csv
import importlib
import inspect
import os
import random
import re
import traceback
from collections import defaultdict, deque
from dataclasses import dataclass, field
from ipaddress import AddressValueError, IPv4Address, IPv4Network
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from CybORG import CybORG
from CybORG.Shared import Observation
from CybORG.Simulator.Actions.Action import Action, Sleep
from CybORG.Simulator.Scenarios import FileReaderScenarioGenerator

from attack_fsm import AttackFSM, obs_is_success
from obs_builder import OBS_DIM_BLUE, OBS_DIM_RED, ObsBuilder
from reward_calculator import RewardCalculator
from rl_agent import BlueRLAgent, RedRLAgent

# NOTE: NumPy Generator deepcopy patch is applied in main.py before this
# module is imported. Do NOT add a second patch here.

DIAGNOSTIC = False


def _diag(msg: str) -> None:
    if DIAGNOSTIC:
        print(msg)


# =============================================================================
# PATHS
# =============================================================================

_BASE_DIR = Path(__file__).resolve().parent

SCENARIO_PATH = Path(
    os.environ.get(
        "CYBORG_SCENARIO_PATH",
        _BASE_DIR / "scenarios" / "Scenario2_MultiAgent.yaml",
    )
)
LOG_DIR = Path(
    os.environ.get(
        "CYBER_LOG_DIR",
        _BASE_DIR / "logs",
    )
)


# =============================================================================
# SCENARIO READER
# =============================================================================

class ScenarioReader:
    """Lightweight wrapper around the CybORG scenario YAML."""

    DEFAULT_HOSTS = [
        "User0", "User1", "User2", "User3", "User4",
        "Enterprise0", "Enterprise1", "Enterprise2",
        "Op_Server0", "Defender",
    ]
    DEFAULT_SUBNETS = ["User", "Enterprise", "Operational"]

    def __init__(self, yaml_path: str | Path) -> None:
        with open(yaml_path) as fh:
            data = yaml.safe_load(fh)

        self.hostnames = list(data.get("Hosts", {}).keys()) or self.DEFAULT_HOSTS
        self.subnets = list(data.get("Subnets", {}).keys()) or self.DEFAULT_SUBNETS
        print(f"  Hosts {self.hostnames[:4]}…({len(self.hostnames)})  Subnets {self.subnets}")


# =============================================================================
# ACTION FACTORY
# =============================================================================

def _coerce_ip(value: Any) -> Any:
    """Convert an IPv4 string to an IPv4Address for CybORG actions.

    CybORG indexes ``state.ip_addresses`` by ``IPv4Address`` keys and calls
    address methods such as ``._version`` on the value. Passing a plain string
    raises ``AttributeError`` inside Portscan/ExploitRemoteService, which the
    harness interpreted as a failed action. Coercing here restores the whole
    Red discovery/exploitation kill chain.
    """
    if isinstance(value, IPv4Address):
        return value
    try:
        return IPv4Address(str(value))
    except (ValueError, TypeError, AddressValueError):
        return value


class Remove(Action):
    """Target-scoped removal of a Red agent's sessions on a host.

    CybORG's built-in ``Remove`` only stops suspicious processes, and
    ``RemoveOtherSessions`` removes *every* other agent's sessions on the host
    (which includes the other Blue defenders in this multi-agent scenario,
    corrupting their state). Instead this action removes only the designated
    target Red agent's non-immune sessions (sid != 0) on the given host, with a
    probability of success. The initial foothold session (sid == 0) is treated
    as immune and never removed, so Red can always attempt to re-establish.
    """

    success_rate = 0.9

    def __init__(self, session: int, agent: str, hostname: str | None = None):
        super().__init__()
        self.agent = agent
        self.session = session
        self.hostname = hostname
        self.target_red: str | None = None

    def execute(self, state: Any) -> Observation:
        obs = Observation(False)

        agent_sessions = state.sessions.get(self.agent, {})
        if self.session not in agent_sessions:
            return obs

        hostname = self.hostname or agent_sessions[self.session].hostname
        red = self.target_red

        if red is None or red not in state.sessions:
            return obs

        host = state.hosts.get(hostname)
        if host is None:
            return obs

        host_red_sessions = host.sessions.get(red, [])
        removed = False

        for sid in list(state.sessions[red].keys()):
            if sid == 0:
                continue

            sess = state.sessions[red].get(sid)
            if sess is None or getattr(sess, "hostname", None) != hostname:
                continue

            if getattr(sess, "username", "user") == "hardware":
                continue

            if (1 - self.success_rate) >= state.np_random.random():
                continue

            ident = getattr(sess, "ident", sid)

            # Find the exact matching host-side session reference.
            host_key = next(
                (
                    key for key in (sid, ident, sess)
                    if key in host_red_sessions
                ),
                None,
            )

            # Never delete the simulator session if the host reference
            # cannot also be removed.
            if host_key is None:
                print(
                    f"[REMOVE WARNING] Session {sid} for {red} "
                    f"on {hostname} has no matching host reference."
                )
                continue

            host_red_sessions.remove(host_key)
            state.sessions[red].pop(sid, None)

            pid = getattr(sess, "pid", None)
            if pid is not None:
                host.processes = [
                    p for p in host.processes
                    if getattr(p, "pid", None) != pid
                ]

            removed = True

        obs.set_success(removed)
        return obs


class ActionFactory:
    """Dynamically imports and instantiates CybORG actions."""

    ACTION_MODULES: dict[str, list[str]] = {
        "DiscoverRemoteSystems": [
            "CybORG.Simulator.Actions.AbstractActions.DiscoverRemoteSystems",
            "CybORG.Simulator.Actions",
        ],
        "DiscoverNetworkServices": [
            "CybORG.Simulator.Actions.AbstractActions.DiscoverNetworkServices",
            "CybORG.Simulator.Actions",
        ],
        "ExploitRemoteService": [
            "CybORG.Simulator.Actions.AbstractActions.ExploitRemoteService",
            "CybORG.Simulator.Actions",
        ],
        "PrivilegeEscalate": [
            "CybORG.Simulator.Actions.AbstractActions.PrivilegeEscalate",
            "CybORG.Simulator.Actions",
        ],
        "Impact": [
            "CybORG.Simulator.Actions.AbstractActions.Impact",
            "CybORG.Simulator.Actions",
        ],
        "Monitor": [
            "CybORG.Simulator.Actions.AbstractActions.Monitor",
            "CybORG.Simulator.Actions",
        ],
        "Analyse": [
            "CybORG.Simulator.Actions.AbstractActions.Analyse",
            "CybORG.Simulator.Actions",
        ],
        "Remove": [
            "CybORG.Simulator.Actions.AbstractActions.Remove",
            "CybORG.Simulator.Actions",
        ],
        "Restore": [
            "CybORG.Simulator.Actions.AbstractActions.Restore",
            "CybORG.Simulator.Actions",
        ],
    }

    def __init__(self, env: CybORG, scenario: ScenarioReader) -> None:
        self.env = env
        self.scenario = scenario
        self._cache: dict[str, Any] = {}

        for name, paths in self.ACTION_MODULES.items():
            for mp in paths:
                try:
                    if isinstance(mp, tuple):
                        module_path, cls_name = mp
                    else:
                        module_path, cls_name = mp, name
                    mod = importlib.import_module(module_path)
                    self._cache[name] = getattr(mod, cls_name)
                    break
                except Exception:
                    continue
            if name not in self._cache:
                print(f"    WARNING: could not load action {name}")

        # Use the local target-scoped removal instead of CybORG's built-ins
        # (AbstractActions.Remove only stops processes; RemoveOtherSessions
        # removes every other agent's sessions, breaking multi-Blue scenarios).
        self._cache["Remove"] = Remove

        state = env.environment_controller.state
        self._subnet_cidrs = list(getattr(state, "subnet_name_to_cidr", {}).values())
        self._all_hostnames = [h for h in scenario.hostnames if h != "Defender"]

        print(f"  Actions {list(self._cache.keys())}")
        print(f"  CIDRs   {self._subnet_cidrs}")

    def refresh_state(self) -> None:
        """Re-read scenario-derived values that change when the env resets."""
        state = self.env.environment_controller.state
        self._subnet_cidrs = list(getattr(state, "subnet_name_to_cidr", {}).values())

    def available(self) -> list[str]:
        return list(self._cache.keys())

    def all_live_ips(self) -> list[str]:
        state = self.env.environment_controller.state
        try:
            ips = [str(ip) for ip in getattr(state, "ip_addresses", {}).keys()]
            if ips:
                return list(set(ips))
        except Exception:
            pass

        ips: list[str] = []
        try:
            for h, host in getattr(state, "hosts", {}).items():
                if h == "Defender":
                    continue
                for iface in getattr(host, "interfaces", []):
                    ip = getattr(iface, "ip_address", None)
                    if ip:
                        ips.append(str(ip))
                for ip in getattr(host, "ip_addresses", []):
                    ips.append(str(ip))
        except Exception as exc:
            print(f"[all_live_ips] {exc}")
        return list(set(ips))

    def build(
        self,
        action_name: str,
        agent: str,
        session: int = 0,
        target_ip: str | None = None,
        target_host: str | None = None,
        target_subnet: Any | None = None,
    ) -> tuple[Any, bool]:
        cls = self._cache.get(action_name)
        if cls is None:
            return Sleep(), False

        try:
            params = [p for p in inspect.signature(cls.__init__).parameters if p != "self"]
        except Exception:
            return Sleep(), False

        live_ips = self.all_live_ips()
        kwargs: dict[str, Any] = {}
        for p in params:
            if p == "session":
                kwargs[p] = session
            elif p in ("agent", "agent_name"):
                kwargs[p] = agent
            elif p == "subnet":
                kwargs[p] = (
                    target_subnet
                    if target_subnet is not None
                    else random.choice(self._subnet_cidrs)
                    if self._subnet_cidrs
                    else IPv4Network("10.0.0.0/28")
                )
            elif p == "hostname":
                kwargs[p] = (
                    target_host
                    if target_host is not None
                    else random.choice(self._all_hostnames)
                    if self._all_hostnames
                    else "User0"
                )
            elif p == "ip_address":
                if target_ip is not None:
                    kwargs[p] = _coerce_ip(target_ip)
                elif live_ips:
                    kwargs[p] = _coerce_ip(random.choice(live_ips))
                else:
                    return Sleep(), False

        try:
            return cls(**kwargs), True
        except Exception as exc:
            print(f"    BUILD FAIL {action_name}: {exc}")
            return Sleep(), False


# =============================================================================
# SESSION INSPECTOR
# =============================================================================

class SessionInspector:
    """Introspects CybORG session state without breaking on internal changes."""

    def __init__(self, env: CybORG) -> None:
        self.env = env

    @staticmethod
    def _agent_to_suffix(agent_name: str) -> str:
        if "Blue_" in agent_name:
            num = agent_name.split("_")[1]
            return f"B{num}"
        return agent_name

    def get_agent_sessions(self, agent_name: str) -> dict[str, Any]:
        result: dict[str, Any] = {}
        try:
            for hostname, host in getattr(
                self.env.environment_controller.state, "hosts", {}
            ).items():
                sid = self._find_session(getattr(host, "sessions", {}), agent_name)
                if sid is not None:
                    result[hostname] = sid
        except Exception as exc:
            print(f"  SessionInspector: {exc}")
        return result

    def get_session_privileges(self, agent_name: str) -> dict[str, str]:
        result: dict[str, str] = {}
        try:
            for hostname, host in getattr(
                self.env.environment_controller.state, "hosts", {}
            ).items():
                p = self._find_priv(getattr(host, "sessions", {}), agent_name)
                if p is not None:
                    result[hostname] = p
        except Exception as exc:
            print(f"  get_session_privileges: {exc}")
        return result

    def _get_raw_sessions(self, hostname: str) -> list[tuple[Any, int, str, str]]:
        """Return tuples of (dict_key, session_id, agent_name, privilege)."""
        result: list[tuple[Any, int, str, str]] = []
        try:
            host = self.env.environment_controller.state.hosts.get(hostname)
            if not host:
                return result
            sessions = getattr(host, "sessions", {})
            if not sessions:
                return result

            if isinstance(sessions, dict):
                for k, v in sessions.items():
                    sess_name = str(getattr(k, "name", k))
                    if isinstance(v, list) and v:
                        first = v[0]
                        sid = (
                            first
                            if isinstance(first, int)
                            else getattr(first, "ident", getattr(first, "session_id", 0))
                        )
                        priv = str(getattr(first, "privilege", "user")).lower()
                        agent = str(
                            getattr(first, "agent", getattr(first, "username", sess_name))
                        )
                        result.append((k, sid, agent, priv))
                    elif isinstance(v, dict) and v:
                        first_key = next(iter(v.keys()))
                        first_val = v[first_key]
                        sid = (
                            first_key
                            if isinstance(first_key, int)
                            else getattr(first_key, "ident", getattr(first_key, "session_id", 0))
                        )
                        priv = str(getattr(first_val, "privilege", "user")).lower()
                        agent = str(
                            getattr(first_val, "agent", getattr(first_val, "username", sess_name))
                        )
                        result.append((k, sid, agent, priv))
                    elif isinstance(v, int):
                        result.append((k, v, sess_name, "user"))
            elif isinstance(sessions, list):
                for s in sessions:
                    if isinstance(s, int):
                        result.append((s, s, "unknown", "user"))
                    else:
                        sid = getattr(s, "ident", getattr(s, "session_id", 0))
                        agent = str(getattr(s, "agent", getattr(s, "username", "unknown")))
                        priv = str(getattr(s, "privilege", "user")).lower()
                        result.append((s, sid, agent, priv))
        except Exception as exc:
            print(f"  [_get_raw_sessions ERROR] {hostname}: {exc}")
        return result

    def get_agent_sessions_on_host(self, agent_name: str, hostname: str) -> list[int]:
        raw = self._get_raw_sessions(hostname)
        suffix = self._agent_to_suffix(agent_name).lower()
        al = agent_name.lower()
        return [
            sid
            for _, sid, sess_agent, _ in raw
            if al in sess_agent.lower() or suffix in sess_agent.lower()
        ]

    def verify_session_owner(self, hostname: str, session_id: int, agent_name: str) -> bool:
        raw = self._get_raw_sessions(hostname)
        suffix = self._agent_to_suffix(agent_name).lower()
        al = agent_name.lower()

        for _, sid, sess_agent, _ in raw:
            if sid != session_id:
                continue
            sess_lower = sess_agent.lower()
            if al in sess_lower or suffix in sess_lower:
                return True
            if "blue_" in sess_lower or (
                sess_lower.startswith("b") and any(c.isdigit() for c in sess_lower)
            ):
                return True
        return False

    def _find_session(self, sessions: Any, agent_name: str) -> int | None:
        suffix = self._agent_to_suffix(agent_name).lower()
        al = agent_name.lower()

        if isinstance(sessions, dict):
            for k, v in sessions.items():
                sess_name = str(getattr(k, "name", k)).lower()
                if al not in sess_name and suffix not in sess_name:
                    continue
                if isinstance(v, list):
                    if not v:
                        continue
                    first = v[0]
                    return (
                        first
                        if isinstance(first, int)
                        else getattr(first, "ident", getattr(first, "session_id", 0))
                    )
                elif isinstance(v, dict) and v:
                    return next(iter(v.keys()))
                elif isinstance(v, int):
                    return v
                return None
        elif isinstance(sessions, list):
            for s in sessions:
                if isinstance(s, int):
                    return s
                sess_agent = str(getattr(s, "agent", "")).lower()
                if al in sess_agent or suffix in sess_agent:
                    return getattr(s, "ident", getattr(s, "session_id", 0))
        return None

    def _find_priv(self, sessions: Any, agent_name: str) -> str | None:
        suffix = self._agent_to_suffix(agent_name).lower()
        al = agent_name.lower()

        if isinstance(sessions, dict):
            for k, v in sessions.items():
                sess_name = str(getattr(k, "name", k)).lower()
                if al not in sess_name and suffix not in sess_name:
                    continue
                if isinstance(v, list) and v:
                    return str(getattr(v[0], "privilege", "user")).lower()
                elif isinstance(v, dict) and v:
                    return str(getattr(next(iter(v.values())), "privilege", "user")).lower()
        elif isinstance(sessions, list):
            for s in sessions:
                sess_agent = str(getattr(s, "agent", "")).lower()
                if al in sess_agent or suffix in sess_agent:
                    return str(getattr(s, "privilege", "user")).lower()
        return None

    def print_all_sessions(self) -> None:
        print("=== SESSIONS ===")
        try:
            for h, host in getattr(
                self.env.environment_controller.state, "hosts", {}
            ).items():
                raw = self._get_raw_sessions(h)
                if raw:
                    info = [f"sid={sid},agent={agent},priv={priv}" for _, sid, agent, priv in raw]
                    print(f"  {h}: {info}")
        except Exception as exc:
            print(f"  {exc}")
        print("================")


# =============================================================================
# PERFORMANCE COMPARATOR
# =============================================================================

class PerformanceComparator:
    def __init__(self, cyber_layer: CyberLayer) -> None:
        self.cyber = cyber_layer
        self.physical_reach: dict[str, int] = {}
        self.first_cyber_success: dict[str, int] = {}
        self.attempts: dict[str, list[dict]] = defaultdict(list)

    def record_physical(self, agent: str, step: int) -> None:
        if agent not in self.physical_reach:
            self.physical_reach[agent] = step
            print(f"[PHYSICAL FIRST] {agent} reached target at step {step}")

    def record_cyber(
        self, agent: str, step: int, action: str, success: bool, target_hit: bool
    ) -> None:
        self.attempts[agent].append(
            {"step": step, "action": action, "success": success, "target_hit": target_hit}
        )
        if success and target_hit and agent not in self.first_cyber_success:
            self.first_cyber_success[agent] = step
            print(f"[CYBER FIRST] {agent} achieved cyber target at step {step}")

    def get_gap(self, agent: str) -> float | None:
        p = self.physical_reach.get(agent, float("inf"))
        c = self.first_cyber_success.get(agent, float("inf"))
        return None if c == float("inf") else c - p

    def get_cyber_success_rate(self, agent: str, action_type: str | None = None) -> float:
        attempts = self.attempts.get(agent, [])
        if not attempts:
            return 0.0
        if action_type:
            filtered = [a for a in attempts if action_type.lower() in a["action"].lower()]
            return sum(1 for a in filtered if a["success"]) / max(1, len(filtered))
        return sum(1 for a in attempts if a["success"]) / len(attempts)

    def print_comparison(self) -> None:
        print("\n" + "=" * 75)
        print("       PHYSICAL vs CYBER ACHIEVEMENT COMPARISON")
        print("=" * 75)
        for r in self.cyber.red_agents:
            for b in self.cyber.blue_agents:
                if (
                    self.cyber.red_targets.get(r) == b
                    or self.cyber.blue_targets.get(b) == r
                ):
                    r_gap = self.get_gap(r)
                    b_gap = self.get_gap(b)
                    r_rate = self.get_cyber_success_rate(r)
                    b_rate = self.get_cyber_success_rate(b)
                    print(f"\nPAIR: {r} vs {b}")
                    print(f"  {'Agent':<12} {'Phys':<8} {'Cyber':<8} {'Gap':<8} {'Rate':<8}")
                    print(
                        f"  {r:<12} {str(self.physical_reach.get(r, 'NEVER')):<8} "
                        f"{str(self.first_cyber_success.get(r, 'NEVER')):<8} "
                        f"{str(r_gap):<8} {r_rate:.3f}"
                    )
                    print(
                        f"  {b:<12} {str(self.physical_reach.get(b, 'NEVER')):<8} "
                        f"{str(self.first_cyber_success.get(b, 'NEVER')):<8} "
                        f"{str(b_gap):<8} {b_rate:.3f}"
                    )
        print("=" * 75 + "\n")


# =============================================================================
# CYBER LAYER
# =============================================================================

class CyberLayer:
    MAX_BLUE = 16
    MAX_RED = 16
    DEFAULT_ATK_RATE_WINDOW = 50

    def __init__(
        self,
        num_defenders: int = 2,
        num_attackers: int = 1,
        use_rl_blue: bool = True,
        use_rl_red: bool = False,
        atk_rate_window: int = DEFAULT_ATK_RATE_WINDOW,
    ) -> None:
        # --- Guard: initialize early so __del__ is safe on failure ---------
        self._log_fh: Any | None = None

        # --- Configuration -------------------------------------------------
        self.num_defenders = min(num_defenders, self.MAX_BLUE)
        self.num_attackers = min(num_attackers, self.MAX_RED)
        self.use_rl_blue = use_rl_blue
        self.use_rl_red = use_rl_red
        self._atk_window_size = max(1, atk_rate_window)

        # --- CybORG environment --------------------------------------------
        self.env = CybORG(
            scenario_generator=FileReaderScenarioGenerator(str(SCENARIO_PATH)),
            seed=0,
        )
        self.env.reset()
        print("CybORG initialized")

        self.scenario = ScenarioReader(SCENARIO_PATH)
        self.factory = ActionFactory(self.env, self.scenario)
        self.sessions = SessionInspector(self.env)
        self.sessions.print_all_sessions()

        # --- Agents --------------------------------------------------------
        self.blue_agents = [f"Blue_{i}" for i in range(1, self.num_defenders + 1)]
        self.red_agents = [f"Red_{i}" for i in range(1, self.num_attackers + 1)]
        self.agents = self.blue_agents + self.red_agents
        print(f"[AGENTS] Blue: {self.blue_agents}")
        print(f"[AGENTS] Red:  {self.red_agents}")

        # --- Targets -------------------------------------------------------
        self.red_targets: dict[str, str | None] = {}
        self.blue_targets: dict[str, str | None] = {}
        self._initial_blue_targets: dict[str, str | None] | None = None
        self._initial_red_targets: dict[str, str | None] | None = None
        self._assign_agent_based_targets()

        self.target_reached_at: dict[str, int] = {}

        # --- Mappings ------------------------------------------------------
        self.agent_vehicle_map: dict[str, int] = {f"Green_{i}": i for i in range(1, 22)}
        self.vehicle_agent_map: dict[int, str] = {
            v: k for k, v in self.agent_vehicle_map.items()
        }
        self.physical_to_cyber_map: dict[Any, Any] = {}
        self.cyber_to_physical_map: dict[Any, Any] = {}
        self.attackers: list[str] = []
        self.defenders: list[str] = []
        self.green_nodes: list[str] = []

        # --- State sets ----------------------------------------------------
        self.compromised_nodes: set[str] = set()
        self.dos_nodes: set[str] = set()
        self.blackhole_nodes: set[str] = set()
        self.recovered_nodes: set[str] = set()
        self.affected_nodes: set[str] = set()
        self.detected_attackers: set[str] = set()
        self._newly_recovered_this_step: set[str] = set()

        # --- Blue tracking -------------------------------------------------
        self.red_neutralized_by: dict[str, dict[str, int]] = {}
        self.blue_hunting_success: dict[str, int] = {b: 0 for b in self.blue_agents}
        self._blue_escalation_attempts: dict[str, dict[str, Any]] = {
            b: {} for b in self.blue_agents
        }
        self._blue_last_analyze_step: dict[str, int] = {b: 0 for b in self.blue_agents}
        self._blue_remove_failures: dict[str, int] = {b: 0 for b in self.blue_agents}
        self._blue_analysed: dict[str, bool] = {b: False for b in self.blue_agents}

        # --- Global metrics ------------------------------------------------
        self.attack_attempts = 0
        self.attack_success = 0
        self.defense_attempts = 0
        self.defense_success = 0
        self.blue_success: dict[str, int] = {b: 0 for b in self.blue_agents}
        self.blue_attempts: dict[str, int] = {b: 0 for b in self.blue_agents}
        self.red_success: dict[str, int] = {r: 0 for r in self.red_agents}
        self.red_attempts: dict[str, int] = {r: 0 for r in self.red_agents}
        self._red_step_attempts: dict[str, int] = {r: 0 for r in self.red_agents}
        self._red_step_success: dict[str, int] = {r: 0 for r in self.red_agents}

        self._atk_window_history: deque[tuple[int, int]] = deque()
        self._atk_window_attempts = 0
        self._atk_window_success = 0

        self.action_success_counts: dict[str, int] = {}
        self.action_attempt_counts: dict[str, int] = {}
        self.total_rewards: dict[str, float] = {}

        # --- Rewards -------------------------------------------------------
        self.reward_calc = RewardCalculator(self.red_agents, self.blue_agents)
        self._step_red_reward: dict[str, float] = {r: 0.0 for r in self.red_agents}
        self._step_blue_reward: dict[str, float] = {b: 0.0 for b in self.blue_agents}
        self.cumulative_red_reward: dict[str, float] = {r: 0.0 for r in self.red_agents}
        self.cumulative_blue_reward: dict[str, float] = {b: 0.0 for b in self.blue_agents}

        # --- Step / mode ---------------------------------------------------
        self.step_count = 0
        self._rl_mode = False
        self.last_screenshot_path = ""
        self._last_state: Any = None
        self._chosen_this_step: dict[str, tuple[Any, str]] = {}

        # --- Containment / elimination -------------------------------------
        self._containment_steps: dict[tuple[str, str], int] = {}
        self._containment_cap = 5
        self._eliminated_reds: set[str] = set()
        self.red_elimination_reasons: dict[str, str] = {}
        self._foothold_only_steps: dict[str, int] = {r: 0 for r in self.red_agents}
        # Softened from 8: while Red is stripped to its (immune) foothold it
        # gets this many consecutive steps to re-exploit before Blue is
        # credited with eliminating it. A too-small value ended episodes in
        # ~40 steps, leaving both agents idling for the rest of the episode.
        self._foothold_decay_threshold = 25

        # --- Resilience ----------------------------------------------------
        self.resilience_score = 100
        self.recent_rewards: dict[str, list[float]] = {
            b: [] for b in self.blue_agents
        }
        self._foothold_analyse_success_count: dict[Any, Any] = {}

        # --- Comparator & obs builder --------------------------------------
        self.comparator = PerformanceComparator(self)
        self.obs_builder = ObsBuilder(self, max_hosts=10, max_steps=500)

        # --- RL agents -----------------------------------------------------
        self.blue_rl_agents: dict[str, BlueRLAgent] = {}
        self.blue_prev_states: dict[str, Any] = {}
        self.blue_prev_actions: dict[str, int] = {}
        if self.use_rl_blue:
            for b in self.blue_agents:
                self.blue_rl_agents[b] = BlueRLAgent(
                    agent_id=b,
                    state_dim=OBS_DIM_BLUE,
                    lr=3e-4,
                    gamma=0.99,
                    epsilon_start=1.0,
                    epsilon_end=0.05,
                    epsilon_decay=0.995,
                    target_update_freq=1000,
                    device="cpu",
                )
                target = self.blue_targets.get(b)
                if target:
                    self.blue_rl_agents[b].set_target(target)
            print(f"[RL] DQN enabled for {len(self.blue_agents)} Blue agents")

        # --- Red RL agents (adversarial self-play) -------------------------
        self.red_rl_agents: dict[str, RedRLAgent] = {}
        self.red_prev_states: dict[str, Any] = {}
        self.red_prev_actions: dict[str, int] = {}
        self._red_last_action: dict[str, str] = {}
        if self.use_rl_red:
            for r in self.red_agents:
                self.red_rl_agents[r] = RedRLAgent(
                    agent_id=r,
                    state_dim=OBS_DIM_RED,
                    lr=3e-4,
                    gamma=0.99,
                    epsilon_start=1.0,
                    epsilon_end=0.05,
                    epsilon_decay=0.995,
                    target_update_freq=1000,
                    device="cpu",
                )
            print(f"[RL] DQN enabled for {len(self.red_agents)} Red agents")

        # --- Action mapping ------------------------------------------------
        self.action_attack_map = {
            "DiscoverRemoteSystems": "Network Scan",
            "DiscoverNetworkServices": "Port Scan",
            "ExploitRemoteService": "Remote Exploit",
            "PrivilegeEscalate": "Privilege Escalation",
            "Impact": "DoS / Impact",
            "Monitor": "Defensive Monitor",
            "Analyse": "Forensic Analysis",
            "Remove": "Malware Removal",
            "Restore": "System Restore",
            "Sleep": "Idle",
        }

        # --- Logging -------------------------------------------------------
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.log_file = LOG_DIR / "attack_log.csv"
        self._init_log()
        atexit.register(self._close_log)

        # --- Red knowledge (populated by _init_red_knowledge) --------------
        self._red_known_ips: list[str] = []
        self._red_known_hosts: list[str] = []
        self._scanned_subnets: list[str] = []
        self._all_red_sessions: dict[str, dict[str, Any]] = {}
        self._all_red_known_ips: dict[str, list[str]] = {
            r: [] for r in self.red_agents
        }
        self._all_red_known_hosts: dict[str, list[str]] = {
            r: [] for r in self.red_agents
        }
        self.red_fsms: dict[str, AttackFSM] = {}
        self._red_discovered_services: dict[str, set[str]] = {
            r: set() for r in self.red_agents
        }
        self._red_last_discover_ip: dict[str, str | None] = {
            r: None for r in self.red_agents
        }
        self._red_discover_fails: dict[str, int] = {r: 0 for r in self.red_agents}
        self._red_just_unstuck: dict[str, bool] = {r: False for r in self.red_agents}
        self._prev_discovered_services: dict[str, set[str]] = {
            r: set() for r in self.red_agents
        }

        self._init_red_knowledge()
        self._init_blue_knowledge()

        # --- Misc ----------------------------------------------------------
        self._last_map_print_step = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _close_log(self) -> None:
        fh = getattr(self, "_log_fh", None)
        if fh is not None and not fh.closed:
            try:
                fh.flush()
                fh.close()
            except Exception:
                pass

    def close(self) -> None:
        self._close_log()

    def __del__(self) -> None:
        try:
            self._close_log()
        except Exception:
            pass


    # ------------------------------------------------------------------
    # Session helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_sids(sid_val: Any) -> list[int]:
        """Flatten int/list/dict session values into a list of sids."""
        if isinstance(sid_val, int):
            return [sid_val]
        if isinstance(sid_val, list):
            return [s for s in sid_val if s is not None]
        if isinstance(sid_val, dict):
            return [s for s in sid_val.keys() if s is not None]
        return []

    def _has_operational_sessions(self, red_agent: str) -> bool:
        """True if the red agent owns any session with sid > 0."""
        for sid_val in self._all_red_sessions.get(red_agent, {}).values():
            if any(sid is not None and sid != 0 for sid in self._normalize_sids(sid_val)):
                return True
        return False

    def _is_foothold_only(self, red_agent: str) -> bool:
        """True if the red agent has sessions but every sid == 0."""
        red_sess = self._all_red_sessions.get(red_agent, {})
        if not red_sess:
            return False
        all_sids: list[int] = []
        for sid_val in red_sess.values():
            all_sids.extend(self._normalize_sids(sid_val))
        if not all_sids:
            return False
        return all(sid == 0 for sid in all_sids if sid is not None)

    def _is_foothold_only_dict(self, red_sessions: dict[str, Any]) -> bool:
        """Variant that works on a plain dict (e.g. fresh results)."""
        if not red_sessions:
            return False
        all_sids: list[int] = []
        for sid_val in red_sessions.values():
            all_sids.extend(self._normalize_sids(sid_val))
        if not all_sids:
            return False
        return all(sid == 0 for sid in all_sids if sid is not None)

    # ------------------------------------------------------------------
    # Host / target resolution
    # ------------------------------------------------------------------

    def get_physical_for_host(self, hostname: str | None) -> int | None:
        if not hostname:
            return None
        if hostname in self.cyber_to_physical_map:
            return self.cyber_to_physical_map[hostname]
        if hostname in self.agent_vehicle_map:
            return self.agent_vehicle_map[hostname]
        for agent, phys_id in self.agent_vehicle_map.items():
            if hostname.lower() in agent.lower() or agent.lower() in hostname.lower():
                return phys_id
        return None

    def _assign_agent_based_targets(self) -> None:
        if self._initial_blue_targets is not None:
            self.blue_targets = dict(self._initial_blue_targets)
            self.red_targets = dict(self._initial_red_targets)
            return

        for i, b in enumerate(self.blue_agents):
            self.blue_targets[b] = (
                self.red_agents[i % len(self.red_agents)] if self.red_agents else None
            )

        hosts = [h for h in self.scenario.hostnames if h != "Defender"]
        valuable = [h for h in hosts if "Op" in h or "Server" in h]
        others = [h for h in hosts if h not in valuable]

        for i, r in enumerate(self.red_agents):
            if self.blue_agents:
                self.red_targets[r] = self.blue_agents[i % len(self.blue_agents)]
            else:
                self.red_targets[r] = (
                    valuable[i % len(valuable)]
                    if valuable
                    else others[i % len(others)]
                    if others
                    else hosts[0]
                )

        self._initial_blue_targets = dict(self.blue_targets)
        self._initial_red_targets = dict(self.red_targets)

        print(f"[AGENT TARGETS] Blue -> Red: {self.blue_targets}")
        print(f"[AGENT TARGETS] Red -> Blue: {self.red_targets}")

    def _get_all_hosts_for_red(self, red_agent: str) -> list[str]:
        red_sess = self._all_red_sessions.get(red_agent, {})
        return list(red_sess.keys()) if isinstance(red_sess, dict) else []

    def _get_red_agent_host(self, red_agent: str) -> str | None:
        hosts = self._get_all_hosts_for_red(red_agent)
        if not hosts:
            return None

        red_sess = self._all_red_sessions.get(red_agent, {})
        operational = [
            h
            for h in hosts
            if any(
                sid is not None and sid != 0
                for sid in self._normalize_sids(red_sess.get(h))
            )
        ]

        if operational:
            pref = [h for h in operational if "Op" in h or "Server" in h]
            return pref[0] if pref else operational[0]

        pref = [h for h in hosts if "Op" in h or "Server" in h]
        return pref[0] if pref else hosts[0]

    def _get_blue_agent_host(self, blue_agent: str) -> str | None:
        blue_sess = self.sessions.get_agent_sessions(blue_agent)
        if not blue_sess:
            return None
        hosts = list(blue_sess.keys())
        pref = [h for h in hosts if "Op" in h or "Server" in h]
        return pref[0] if pref else hosts[0]

    def _get_target_host_for_blue(self, blue_agent: str) -> str | None:
        target_red = self.blue_targets.get(blue_agent)
        return self._get_red_agent_host(target_red) if target_red else None

    def _get_target_host_for_red(self, red_agent: str) -> str | None:
        target_blue = self.red_targets.get(red_agent)
        if not target_blue:
            return None
        if target_blue in self.blue_agents:
            return self._get_blue_agent_host(target_blue)
        return target_blue if target_blue in self.scenario.hostnames else None

    def _update_dynamic_targets(self) -> None:
        for r in self.red_agents:
            hosts = self._get_all_hosts_for_red(r)
            if hosts:
                print(f"[DYNAMIC TARGET] {r} has sessions on: {hosts}")

    def _is_red_on_host(self, red_agent: str, host: str) -> bool:
        return host in self._all_red_sessions.get(red_agent, {})

    def _count_red_sessions_for_agent(self, host: str, red_agent: str) -> int:
        raw = self.sessions._get_raw_sessions(host)
        suffix = SessionInspector._agent_to_suffix(red_agent).lower()
        al = red_agent.lower()
        return sum(
            1
            for _, sid, sess_agent, _ in raw
            if (al in sess_agent.lower() or suffix in sess_agent.lower())
            and sid is not None
            and sid != 0
        )

    def _count_red_sessions_on_host(self, host: str) -> int:
        return sum(
            self._count_red_sessions_for_agent(host, r) for r in self.red_agents
        )

    def assign_targets_by_proximity(
        self, physical_layer: Any, nodes: list[dict]
    ) -> None:
        """Assign targets based on physical proximity between agents."""
        if self._initial_blue_targets is not None:
            return

        for b in self.blue_agents:
            b_phys = self.agent_vehicle_map.get(b)
            if b_phys is None:
                continue
            best_red = None
            best_dist = float("inf")
            for r in self.red_agents:
                r_phys = self.agent_vehicle_map.get(r)
                if r_phys is None:
                    continue
                r_pos = physical_layer.get_agent_position(nodes, r_phys)
                b_pos = physical_layer.get_agent_position(nodes, b_phys)
                if r_pos is None or b_pos is None:
                    continue
                dist = ((r_pos[0] - b_pos[0]) ** 2 + (r_pos[1] - b_pos[1]) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_red = r
            if best_red:
                self.blue_targets[b] = best_red

        for r in self.red_agents:
            r_phys = self.agent_vehicle_map.get(r)
            if r_phys is None:
                continue
            best_blue = None
            best_dist = float("inf")
            for b in self.blue_agents:
                b_phys = self.agent_vehicle_map.get(b)
                if b_phys is None:
                    continue
                r_pos = physical_layer.get_agent_position(nodes, r_phys)
                b_pos = physical_layer.get_agent_position(nodes, b_phys)
                if r_pos is None or b_pos is None:
                    continue
                dist = ((r_pos[0] - b_pos[0]) ** 2 + (r_pos[1] - b_pos[1]) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_blue = b
            if best_blue:
                self.red_targets[r] = best_blue

    def _estimate_distance_to_red(
        self, phys_id: int, red_agent: str, physical_layer: Any, nodes: list[dict]
    ) -> float:
        r_phys = self.agent_vehicle_map.get(red_agent)
        if r_phys is None:
            return float("inf")
        r_pos = physical_layer.get_agent_position(nodes, r_phys)
        b_pos = physical_layer.get_agent_position(nodes, phys_id)
        if r_pos is None or b_pos is None:
            return float("inf")
        return ((r_pos[0] - b_pos[0]) ** 2 + (r_pos[1] - b_pos[1]) ** 2) ** 0.5

    def _estimate_distance_to_blue(
        self, phys_id: int, blue_agent: str, physical_layer: Any, nodes: list[dict]
    ) -> float:
        b_phys = self.agent_vehicle_map.get(blue_agent)
        if b_phys is None:
            return float("inf")
        r_pos = physical_layer.get_agent_position(nodes, phys_id)
        b_pos = physical_layer.get_agent_position(nodes, b_phys)
        if r_pos is None or b_pos is None:
            return float("inf")
        return ((r_pos[0] - b_pos[0]) ** 2 + (r_pos[1] - b_pos[1]) ** 2) ** 0.5


    # ------------------------------------------------------------------
    # Session verification
    # ------------------------------------------------------------------

    def get_valid_session(
        self, hostname: str, agent: str | None = None
    ) -> int | None:
        try:
            state = self.env.environment_controller.state
            host = state.hosts.get(hostname)
            if not host:
                return None
            sessions = getattr(host, "sessions", {})
            if not sessions:
                return None

            suffix = None
            al = None
            if agent:
                suffix = SessionInspector._agent_to_suffix(agent).lower()
                al = agent.lower()

            def _matches_agent(sess_obj_or_key: Any) -> bool:
                if not agent:
                    return True
                sess_name = str(getattr(sess_obj_or_key, "name", sess_obj_or_key)).lower()
                if al in sess_name or suffix in sess_name:
                    return True
                sess_agent = str(getattr(sess_obj_or_key, "agent", "")).lower()
                return al in sess_agent or suffix in sess_agent

            if isinstance(sessions, dict):
                for k, v in sessions.items():
                    if agent and not _matches_agent(k):
                        continue
                    if isinstance(v, list) and v:
                        first = v[0]
                        sid = (
                            first
                            if isinstance(first, int)
                            else getattr(
                                first, "ident", getattr(first, "session_id", 0)
                            )
                        )
                        if sid is not None:
                            return sid
                    elif isinstance(v, dict) and v:
                        sid = next(iter(v.keys()))
                        if sid is not None:
                            return sid
                    elif isinstance(v, int):
                        return v
            elif isinstance(sessions, list):
                for s in sessions:
                    if isinstance(s, int):
                        if not agent:
                            return s
                        continue
                    if agent and not _matches_agent(s):
                        continue
                    sid = getattr(s, "ident", getattr(s, "session_id", 0))
                    if sid is not None and sid != 0:
                        return sid
        except Exception as exc:
            print(f"  [get_valid_session ERROR] {agent} on {hostname}: {exc}")
        return None

    def _verify_session_ownership(
        self, hostname: str, agent: str, expected_sid: int
    ) -> int | None:
        if self.sessions.verify_session_owner(hostname, expected_sid, agent):
            return expected_sid
        correct_sids = self.sessions.get_agent_sessions_on_host(agent, hostname)
        if correct_sids:
            actual_sid = correct_sids[0]
            print(
                f"[SESSION CORRECTED] {agent}: expected {expected_sid}, "
                f"using verified {actual_sid} on {hostname}"
            )
            return actual_sid
        print(
            f"[SESSION VERIFY FAIL] {agent}: No verified session found on {hostname}"
        )
        return None

    def _get_blue_valid_session_host(
        self, agent: str
    ) -> tuple[str | None, int | None, str | None]:
        target_red = self.blue_targets.get(agent)
        if not target_red:
            return None, None, None

        red_hosts = self._get_all_hosts_for_red(target_red)
        if not red_hosts:
            print(
                f"[BLUE SESSION FAIL] {agent}: Target {target_red} has no sessions anywhere"
            )
            return None, None, None

        print(
            f"[BLUE SEARCH] {agent}: Target {target_red} has sessions on: {red_hosts}"
        )

        red_sess = self._all_red_sessions.get(target_red, {})
        operational_red_hosts = [
            h
            for h in red_hosts
            if any(
                sid is not None and sid != 0
                for sid in self._normalize_sids(red_sess.get(h))
            )
        ]

        if not operational_red_hosts:
            print(
                f"[BLUE SESSION FOOTHOLD ONLY] {agent}: Target {target_red} "
                "only has immune foothold (sid=0)"
            )
            return None, None, None

        for host in operational_red_hosts:
            blue_sids = self.sessions.get_agent_sessions_on_host(agent, host)
            if not blue_sids:
                all_sessions = self.sessions._get_raw_sessions(host)
                blue_sids = [
                    sid
                    for _, sid, sess_agent, _ in all_sessions
                    if "blue_" in sess_agent.lower()
                ]
            if blue_sids:
                verified_sid = self._verify_session_ownership(
                    host, agent, blue_sids[0]
                )
                if verified_sid is not None:
                    privs = self.sessions.get_session_privileges(agent)
                    host_priv = privs.get(host, "user")
                    print(
                        f"[BLUE SESSION] {agent} found verified session {verified_sid} "
                        f"on {host} targeting {target_red} (priv={host_priv})"
                    )
                    return host, verified_sid, host_priv

        for host in self.compromised_nodes:
            if host not in operational_red_hosts:
                continue
            blue_sids = self.sessions.get_agent_sessions_on_host(agent, host)
            if blue_sids:
                verified_sid = self._verify_session_ownership(
                    host, agent, blue_sids[0]
                )
                if verified_sid is not None:
                    privs = self.sessions.get_session_privileges(agent)
                    host_priv = privs.get(host, "user")
                    print(
                        f"[BLUE SESSION FALLBACK] {agent} found session {verified_sid} "
                        f"on compromised {host} (priv={host_priv})"
                    )
                    return host, verified_sid, host_priv

        print(
            f"[BLUE SESSION FAIL] {agent}: No valid verified session for targeting {target_red}"
        )
        return None, None, None

    # ------------------------------------------------------------------
    # Blue action selection
    # ------------------------------------------------------------------

    def _choose_blue(self, agent: str) -> tuple[Any, str]:
        self.blue_attempts[agent] = self.blue_attempts.get(agent, 0) + 1

        target_red = self.blue_targets.get(agent)
        red_active = target_red and bool(self._all_red_sessions.get(target_red))
        remove_host, remove_session, remove_priv = self._get_blue_valid_session_host(
            agent
        )
        can_remove = (
            remove_host is not None and remove_session is not None and red_active
        )
        agent_sessions = self.sessions.get_agent_sessions(agent)
        has_any_session = bool(agent_sessions)

        # RL branch
        if self.use_rl_blue and agent in self.blue_rl_agents:
            return self._choose_blue_rl(
                agent,
                target_red,
                remove_host,
                remove_session,
            )

        # Heuristic branch
        if can_remove:
            fails = self._blue_remove_failures.get(agent, 0)
            action_name = "Analyse" if (fails > 0 and fails % 3 == 0) else "Restore"
        elif red_active and has_any_session:
            action_name = "Analyse"
            self._blue_last_analyze_step[agent] = self.step_count
        elif red_active:
            action_name = "Monitor"
        else:
            action_name = "Sleep"

        return self._build_blue_action(agent, action_name, remove_host, remove_session)

    def _choose_blue_rl(
        self,
        agent: str,
        target_red: str | None,
        remove_host: str | None,
        remove_session: int | None = None,
    ) -> tuple[Any, str]:
        state = self.obs_builder.blue_obs(agent)
        target_red_host = self._get_red_agent_host(target_red) if target_red else None
        can_reach_target = remove_host is not None
        global_threat = any(
            self._all_red_sessions.get(r, {}) for r in self.red_agents
        )

        red_sess = self._all_red_sessions.get(target_red, {})
        operational_hosts = [
            h
            for h, sid_val in red_sess.items()
            if any(
                sid is not None and sid != 0
                for sid in self._normalize_sids(sid_val)
            )
        ]
        is_foothold_only = bool(red_sess) and not operational_hosts

        self.blue_rl_agents[agent].update_target_state(
            target_compromised=bool(red_sess),
            has_session=can_reach_target,
            global_threat=global_threat,
            target_red_agent=target_red,
            target_host=target_red_host,
            foothold_only=is_foothold_only,
        )
        valid_actions = self.blue_rl_agents[agent].get_valid_actions()
        action_idx = self.blue_rl_agents[agent].select_action(
            state, training=True, valid_actions=valid_actions
        )
        action_name = self.blue_rl_agents[agent].get_action_name(action_idx)
        self.blue_prev_states[agent] = state
        self.blue_prev_actions[agent] = action_idx

        # Get Q-values for diagnostics
        q_info = self.blue_rl_agents[agent].get_q_values(state, valid_actions)
        is_random = q_info["is_random"]

        _diag(
            f"[BLUE-DIAG] Step {self.step_count} | {agent} | "
            f"Target: {target_red} | Valid: {valid_actions} | "
            f"Chosen: {action_name} (idx={action_idx}) | "
            f"FootholdOnly: {is_foothold_only} | "
            f"RemoveHost: {remove_host} | Epsilon: {self.blue_rl_agents[agent].epsilon:.3f}"
        )
        _diag(
            f"[Q-VALUES] {agent} | Raw: {q_info['raw_q']} | "
            f"Masked: {q_info['masked_q']} | "
            f"Best: {q_info['best_action']} | "
            f"Random: {is_random} | "
            f"Buffer: {q_info['buffer_size']} | Steps: {q_info['learn_steps']}"
        )

        return self._build_blue_action(
            agent, action_name, remove_host, remove_session
        )

    def _build_blue_action(
        self,
        agent: str,
        action_name: str,
        remove_host: str | None,
        remove_session: int | None,
    ) -> tuple[Any, str]:
        if action_name == "Sleep":
            return Sleep(), "Sleep"

        if action_name == "Monitor":
            agent_sessions = self.sessions.get_agent_sessions(agent)
            t_host = remove_host or (
                list(agent_sessions.keys())[0] if agent_sessions else None
            )
            t_sess = self.get_valid_session(t_host, agent=agent) if t_host else None
            if t_sess is None:
                return Sleep(), "Sleep"
            action, ok = self.factory.build(
                "Monitor", agent, session=t_sess, target_host=t_host
            )
            return (action, action_name) if ok else (Sleep(), "Sleep")

        if action_name == "Analyse":
            agent_sessions = self.sessions.get_agent_sessions(agent)
            t_host = remove_host or (
                list(agent_sessions.keys())[0] if agent_sessions else None
            )
            t_sess = self.get_valid_session(t_host, agent=agent) if t_host else None
            if t_host is None or t_sess is None:
                return Sleep(), "Sleep"
            action, ok = self.factory.build(
                "Analyse", agent, session=t_sess, target_host=t_host
            )
            return (action, action_name) if ok else (Sleep(), "Sleep")

        if action_name in ("Remove", "Restore"):
            if remove_host is None or remove_session is None:
                print(
                    f"[BLUE {action_name.upper()} SKIP] {agent}: "
                    f"host={remove_host}, session={remove_session}"
                )
                return Sleep(), "Sleep"

            verified_sid = self._verify_session_ownership(
                remove_host, agent, remove_session
            )
            if verified_sid is None:
                print(
                    f"[BLUE {action_name.upper()} SKIP] {agent}: "
                    f"Session verification failed on {remove_host}"
                )
                return Sleep(), "Sleep"

            print(
                f"[BLUE {action_name.upper()} BUILD] {agent}: session={verified_sid} on {remove_host}"
            )
            action, ok = self.factory.build(
                action_name, agent, session=verified_sid, target_host=remove_host
            )
            if ok:
                if action_name == "Remove":
                    action.target_red = self.blue_targets.get(agent)
                print(
                    f"[BLUE {action_name.upper()} ACTION] {agent}: {action_name} targeting "
                    f"{self.blue_targets.get(agent)} on {remove_host}"
                )
                return action, action_name
            print(f"[BLUE {action_name.upper()} BUILD FAIL] {agent}: factory.build returned False")
            return Sleep(), "Sleep"

        return Sleep(), "Sleep"

    def _learn_blue(self, agent: str, reward: float) -> None:
        if not self.use_rl_blue or agent not in self.blue_rl_agents:
            return
        if agent not in self.blue_prev_states:
            return

        prev_state = self.blue_prev_states[agent]
        prev_action = self.blue_prev_actions[agent]
        current_state = self.obs_builder.blue_obs(agent)
        self.blue_rl_agents[agent].store_transition(
            prev_state, prev_action, reward, current_state, False
        )
        buffer_size = len(self.blue_rl_agents[agent].replay_buffer)
        batch_size = min(64, max(1, buffer_size))
        if buffer_size >= 4:
            loss = self.blue_rl_agents[agent].learn(batch_size=batch_size)
            if loss is not None:
                _diag(
                    f"[RL-LEARN] {agent} | loss={loss:.4f} | "
                    f"buffer={buffer_size} | epsilon={self.blue_rl_agents[agent].epsilon:.4f} | "
                    f"steps={self.blue_rl_agents[agent].learn_steps}"
                )
        elif self.step_count % 20 == 0:
            _diag(
                f"[RL BUFFER] {agent}: buffer={buffer_size}, "
                "waiting for more samples..."
            )


    # ------------------------------------------------------------------
    # Red action selection
    # ------------------------------------------------------------------

    def _get_red_valid_actions(
        self,
        agent: str,
        red_sess: dict[str, Any],
        red_known_ips: list[str],
        available: set[str] | list[str] | None = None,
    ) -> list[int]:
        """Return only the Red kill-chain actions that will actually *build*.

        Previously ``ExploitRemoteService`` was offered whenever Red knew any
        IP, even with no usable session/scanned service. ``_build_red_action``
        then failed and the step silently fell back to ``Sleep``, so Red spent
        roughly half of its steps idle. Each candidate here is checked against
        the same preconditions the builder uses.
        """
        names = RedRLAgent.ACTION_NAMES
        vip = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")

        target_blue = self.red_targets.get(agent)
        target_blue_host = (
            self._get_blue_agent_host(target_blue)
            if target_blue and target_blue in self.blue_agents
            else None
        )

        # 0: DiscoverRemoteSystems — always buildable (scans a subnet CIDR).
        valid: list[int] = [0]

        # 1: DiscoverNetworkServices — buildable if any candidate IP exists.
        if self._red_scan_targets(red_known_ips, vip):
            valid.append(1)

        # 2: ExploitRemoteService — needs a session WITH a scanned service.
        if self._red_can_exploit(agent, red_sess, target_blue_host, vip):
            valid.append(2)

        # 3/4: PrivilegeEscalate / Impact — need one of Red's own sessions.
        if red_sess and self._red_has_session(agent, red_sess):
            valid.extend([3, 4])

        if available is not None:
            valid = [i for i in valid if names[i] in available]
        if not valid:
            valid = [0]
        return sorted(set(valid))

    def _red_scan_targets(self, red_known_ips: list[str], vip: re.Pattern) -> bool:
        """Whether DiscoverNetworkServices has any IP it could scan."""
        if any(vip.match(ip) for ip in red_known_ips):
            return True
        if any(vip.match(ip) for ip in self.factory.all_live_ips()):
            return True
        return any(
            self._host_ips(h) for h in self.scenario.hostnames if h != "Defender"
        )

    def _red_has_session(self, agent: str, red_sess: dict[str, Any]) -> bool:
        """Whether Red owns at least one usable (valid) session."""
        for h in red_sess:
            if self.get_valid_session(h, agent) is not None:
                return True
        return False

    def _red_can_exploit(
        self,
        agent: str,
        red_sess: dict[str, Any],
        target_blue_host: str | None,
        vip: re.Pattern,
    ) -> bool:
        """Mirror the ExploitRemoteService preconditions from _build_red_action."""
        sess_id, source_host = self._find_exploit_session(
            agent, red_sess, target_blue_host
        )
        if sess_id is None:
            return False
        if (
            target_blue_host
            and source_host
            and not self._can_reach_subnet(source_host, target_blue_host)
        ):
            return False

        try:
            state = self.env.environment_controller.state
            sess_obj = state.sessions[agent][sess_id]
            scanned_ips = [str(ip) for ip in getattr(sess_obj, "ports", {})]
        except Exception:
            scanned_ips = []
        if not scanned_ips:
            return False

        preferred = self._host_ips(target_blue_host) if target_blue_host else []
        candidates = [ip for ip in preferred if ip in scanned_ips]
        if not candidates:
            candidates = [ip for ip in scanned_ips if vip.match(ip)]
        return bool(candidates)

    def _choose_red_rl(
        self, agent: str, fsm: AttackFSM
    ) -> tuple[Any, str]:
        state = self.obs_builder.red_obs(agent)
        available = self.factory.available()
        live_ips = self.factory.all_live_ips()

        try:
            self._all_red_sessions[agent] = self.sessions.get_agent_sessions(agent)
        except Exception:
            pass

        red_sess = self._all_red_sessions.get(agent, {})
        red_known_ips = self._all_red_known_ips.get(agent, self._red_known_ips)
        target_blue = self.red_targets.get(agent)
        target_blue_host = (
            self._get_blue_agent_host(target_blue)
            if target_blue and target_blue in self.blue_agents
            else None
        )

        valid = self._get_red_valid_actions(agent, red_sess, red_known_ips, available)
        action_idx = self.red_rl_agents[agent].select_action(
            state, training=True, valid_actions=valid
        )
        action_name = self.red_rl_agents[agent].get_action_name(action_idx)
        self.red_prev_states[agent] = state
        self.red_prev_actions[agent] = action_idx
        self._red_last_action[agent] = action_name

        vip = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")
        if action_name in available:
            action, ok = self._build_red_action(
                agent, action_name, fsm, red_sess, red_known_ips, live_ips,
                target_blue, target_blue_host, vip,
            )
            if ok and action.__class__.__name__ != "Sleep":
                return action, action_name
        return Sleep(), "Sleep"

    def _learn_red(self, agent: str, reward: float) -> None:
        if not self.use_rl_red or agent not in self.red_rl_agents:
            return
        if agent not in self.red_prev_states:
            return
        prev_state = self.red_prev_states[agent]
        prev_action = self.red_prev_actions[agent]
        current_state = self.obs_builder.red_obs(agent)
        self.red_rl_agents[agent].store_transition(
            prev_state, prev_action, reward, current_state, False
        )
        buffer_size = len(self.red_rl_agents[agent].replay_buffer)
        batch_size = min(64, max(1, buffer_size))
        if buffer_size >= 4:
            self.red_rl_agents[agent].learn(batch_size=batch_size)

    def _can_reach_subnet(self, source_host: str, target_host: str) -> bool:
        subnet_map = {
            "User0": "User",
            "User1": "User",
            "User2": "User",
            "User3": "User",
            "User4": "User",
            "Enterprise0": "Enterprise",
            "Enterprise1": "Enterprise",
            "Enterprise2": "Enterprise",
            "Defender": "Enterprise",
            "Op_Host0": "Operational",
            "Op_Host1": "Operational",
            "Op_Host2": "Operational",
            "Op_Server0": "Operational",
        }
        ss = subnet_map.get(source_host)
        ts = subnet_map.get(target_host)
        if ss == ts:
            return True
        if ss == "Enterprise" and ts in ("Operational", "User"):
            return True
        if ss == "User" and ts == "Enterprise":
            return True
        return False

    def _choose_red(self, agent: str) -> tuple[Any, str]:
        if agent in self._eliminated_reds:
            return Sleep(), "Sleep"
        if not self._all_red_sessions.get(agent):
            return Sleep(), "Sleep"

        fsm = self.red_fsms.get(agent)
        if fsm is None:
            return Sleep(), "Sleep"

        if self.use_rl_red and agent in self.red_rl_agents:
            return self._choose_red_rl(agent, fsm)

        desired = fsm.desired_action()
        available = self.factory.available()
        live_ips = self.factory.all_live_ips()

        try:
            self._all_red_sessions[agent] = self.sessions.get_agent_sessions(agent)
        except Exception:
            pass

        red_sess = self._all_red_sessions.get(agent, {})
        red_known_ips = self._all_red_known_ips.get(agent, self._red_known_ips)
        target_blue = self.red_targets.get(agent)
        target_blue_host = (
            self._get_blue_agent_host(target_blue)
            if target_blue and target_blue in self.blue_agents
            else None
        )

        # FSM guards
        desired = self._apply_red_fsm_guards(
            agent, fsm, desired, red_known_ips, live_ips
        )

        kill_chain = [
            "DiscoverRemoteSystems",
            "DiscoverNetworkServices",
            "ExploitRemoteService",
            "PrivilegeEscalate",
            "Impact",
        ]
        priority = [desired] + [a for a in kill_chain if a != desired]
        vip = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")

        for name in priority:
            if name not in available:
                continue
            action, ok = self._build_red_action(
                agent, name, fsm, red_sess, red_known_ips, live_ips,
                target_blue, target_blue_host, vip,
            )
            if ok and action.__class__.__name__ != "Sleep":
                return action, name

        return Sleep(), "Sleep"

    def _apply_red_fsm_guards(
        self,
        agent: str,
        fsm: AttackFSM,
        desired: str,
        red_known_ips: list[str],
        live_ips: list[str],
    ) -> str:
        if desired == "DiscoverNetworkServices":
            fails = self._red_discover_fails.get(agent, 0)
            if fails >= 3:
                if len(red_known_ips) >= 1:
                    print(
                        f"[RED FSM UNSTICK] {agent}: {fails} discover fails -> "
                        "forcing exploit phase"
                    )
                    fsm.phase_idx = 2
                    fsm.success_count = fsm.attempt_count = 0
                    self._red_discover_fails[agent] = 0
                    self._red_just_unstuck[agent] = True
                    return "ExploitRemoteService"
                else:
                    print(
                        f"[RED FSM UNSTICK] {agent}: {fails} discover fails, "
                        "no IPs -> restart host scan"
                    )
                    fsm.phase_idx = 0
                    fsm.success_count = fsm.attempt_count = 0
                    self._red_discover_fails[agent] = 0
                    return "DiscoverRemoteSystems"

        if desired == "ExploitRemoteService":
            if len(red_known_ips) == 0:
                print(f"[RED FSM GUARD] {agent}: No IPs known, forcing discover")
                fsm.phase_idx = 1
                return "DiscoverNetworkServices"
            self._red_just_unstuck[agent] = False

        return desired

    def _build_red_action(
        self,
        agent: str,
        name: str,
        fsm: AttackFSM,
        red_sess: dict[str, Any],
        red_known_ips: list[str],
        live_ips: list[str],
        target_blue: str | None,
        target_blue_host: str | None,
        vip: re.Pattern,
    ) -> tuple[Any, bool]:
        t_ip = t_host = t_subnet = None
        sess_id = 0

        if name == "DiscoverRemoteSystems":
            cidrs = self.factory._subnet_cidrs
            if cidrs:
                uns = [c for c in cidrs if str(c) not in self._scanned_subnets]
                t_subnet = random.choice(uns if uns else cidrs)
                self._scanned_subnets.append(str(t_subnet))

        elif name == "DiscoverNetworkServices":
            cands = [ip for ip in red_known_ips if vip.match(ip)] or [
                ip for ip in live_ips if vip.match(ip)
            ]
            if not cands:
                state = self.env.environment_controller.state
                for h in self.scenario.hostnames:
                    if h == "Defender":
                        continue
                    ho = state.hosts.get(h)
                    if ho:
                        for ip in getattr(ho, "ip_addresses", []):
                            s = str(ip)
                            if vip.match(s):
                                cands.append(s)
            if not cands:
                return Sleep(), False
            target_ips = self._host_ips(target_blue_host) if target_blue_host else []
            if target_ips:
                t_ip = target_ips[0]
            else:
                t_ip = random.choice(cands)
            self._red_last_discover_ip[agent] = t_ip
            self._red_discovered_services[agent].add(t_ip)

        elif name == "ExploitRemoteService":
            sess_id, source_host = self._find_exploit_session(
                agent, red_sess, target_blue_host
            )
            if sess_id is None:
                print(f"[RED EXPLOIT BLOCK] {agent}: No usable session available.")
                fsm.phase_idx = 1
                return Sleep(), False

            if target_blue_host and source_host:
                if not self._can_reach_subnet(source_host, target_blue_host):
                    print(
                        f"[RED EXPLOIT BLOCK] {agent}: {source_host} cannot reach "
                        f"{target_blue_host} subnet"
                    )
                    return Sleep(), False

            # ExploitRemoteService only succeeds on an ip the chosen session has
            # actually scanned (its ports map). Targeting an unscanned ip makes
            # CybORG return success=False.
            try:
                state = self.env.environment_controller.state
                sess_obj = state.sessions[agent][sess_id]
                scanned_ips = [str(ip) for ip in getattr(sess_obj, "ports", {})]
            except Exception:
                scanned_ips = []

            preferred = self._host_ips(target_blue_host) if target_blue_host else []
            candidates = [ip for ip in preferred if ip in scanned_ips]
            if not candidates:
                candidates = [ip for ip in scanned_ips if vip.match(ip)]
            if not candidates:
                print(f"[RED EXPLOIT SKIP] {agent}: session has no scanned services")
                fsm.phase_idx = 1
                return Sleep(), False
            t_ip = random.choice(candidates)

            print(
                f"[RED EXPLOIT] {agent} from {source_host} (sess={sess_id}) -> {t_ip} "
                f"(targeting {target_blue}, host={target_blue_host})"
            )

        elif name == "PrivilegeEscalate":
            if not red_sess:
                return Sleep(), False
            valid = [
                (h, sid)
                for h in red_sess
                for sid in [self.get_valid_session(h, agent)]
                if sid is not None
            ]
            if not valid:
                return Sleep(), False
            t_host, sess_id = random.choice(valid)

        elif name == "Impact":
            if not red_sess:
                return Sleep(), False
            valid: list[tuple[str, int]] = []
            if target_blue_host and target_blue_host in red_sess:
                sid = self.get_valid_session(target_blue_host, agent)
                if sid is not None:
                    valid.append((target_blue_host, sid))
            if not valid:
                for h in red_sess:
                    if "Op" in h or "Server" in h:
                        sid = self.get_valid_session(h, agent)
                        if sid is not None:
                            valid.append((h, sid))
            if not valid:
                for h in red_sess:
                    sid = self.get_valid_session(h, agent)
                    if sid is not None:
                        valid.append((h, sid))
            if not valid:
                return Sleep(), False
            t_host, sess_id = random.choice(valid)

        try:
            action, ok = self.factory.build(
                name,
                agent,
                session=sess_id if sess_id is not None else 0,
                target_ip=t_ip,
                target_host=t_host,
                target_subnet=t_subnet,
            )
            if not ok or action.__class__.__name__ == "Sleep":
                return Sleep(), False
            return action, True
        except Exception as exc:
            print(f"[RED BUILD ERROR] {agent} {name}: {exc}")
            return Sleep(), False

    def _host_ips(self, hostname: str) -> list[str]:
        """Return the IPv4 addresses of a host by name.

        CybORG keeps the authoritative ip -> hostname map on the State and
        exposes addresses on Host objects only through ``interfaces``;
        ``host.ip_addresses`` is not set. The harness previously read the
        latter (always empty), so every target-IP lookup silently failed.
        """
        state = self.env.environment_controller.state
        return [
            str(ip)
            for ip, h in getattr(state, "ip_addresses", {}).items()
            if h == hostname and re.match(r"^(\d{1,3}\.){3}\d{1,3}$", str(ip))
        ]

    def _pick_exploit_ip(
        self,
        agent: str,
        discovered: list[str],
        target_blue_host: str | None,
    ) -> str:
        if target_blue_host:
            target_ips = self._host_ips(target_blue_host)
            if target_ips:
                return target_ips[0]
        last_ip = self._red_last_discover_ip.get(agent)
        if last_ip and last_ip in discovered:
            return last_ip
        return random.choice(discovered)

    def _find_exploit_session(
        self,
        agent: str,
        red_sess: dict[str, Any],
        target_blue_host: str | None,
    ) -> tuple[int | None, str | None]:
        if red_sess:
            candidate_hosts = []
            for h, sid in red_sess.items():
                sids = [
                    s
                    for s in self._normalize_sids(sid)
                    if s is not None
                ]
                for s in sids:
                    can_reach = self._can_reach_subnet(h, target_blue_host or h)
                    candidate_hosts.append((h, s, can_reach))
            candidate_hosts.sort(key=lambda x: not x[2])
            for h, sid, _ in candidate_hosts:
                return sid, h

        # Recovery: search for any session
        for init_host in [
            h for h in self.scenario.hostnames
            if h.startswith("Enterprise") or h.startswith("User")
        ]:
            if init_host == "Defender":
                continue
            init_sid = self.get_valid_session(init_host, agent=agent)
            if init_sid is not None:
                print(
                    f"[RED RECOVERY] {agent}: Found session "
                    f"{init_sid} on {init_host}"
                )
                return init_sid, init_host

        return None, None


    # ------------------------------------------------------------------
    # Step execution
    # ------------------------------------------------------------------

    def _step_all(self, chosen: dict[str, tuple[Any, str]]) -> dict[str, Any]:
        results = {}

        for agent in [a for a in self.agents if "Blue" in a]:
            if agent not in chosen:
                continue
            action, action_name = chosen[agent]
            obs, reward, done, confirmed = self._step_agent(agent, action)

            fresh_data = {}
            target_red = self.blue_targets.get(agent)
            fresh_data["target_red"] = target_red
            if target_red:
                fresh_sessions = self.sessions.get_agent_sessions(target_red)
                fresh_data["fresh_red_sessions"] = fresh_sessions
                fresh_data["fresh_red_hosts"] = (
                    list(fresh_sessions.keys()) if fresh_sessions else []
                )
                fresh_data["foothold_only"] = self._is_foothold_only_dict(fresh_sessions)

            results[agent] = (
                float(reward),
                confirmed,
                obs_is_success(obs),
                obs,
                fresh_data,
            )

            _diag(
                f"[BLUE-DIAG] Step {self.step_count} | {agent} | "
                f"Target: {target_red} | Action: {confirmed} | "
                f"ObsSuccess: {obs_is_success(obs)} | Reward: {float(reward):.3f}"
            )
        # Diagnostic: inspect Blue results before Red agents get their turn.
        
        # Verify Blue removals before Red agents get their turn.
        for blue_agent in self.blue_agents:
            result = results.get(blue_agent)

            if not result or len(result) < 5:
                continue

            confirmed = str(result[1] or "").lower()
            fresh_data = result[4] or {}
            target = fresh_data.get("target_red")

            if not target or target in self._eliminated_reds:
                continue

            is_removal = (
                "remove" in confirmed or "restore" in confirmed
            )
            if not is_removal:
                continue

            sessions_before = self._pre_action_sessions.get(target, {})
            sessions_after = fresh_data.get("fresh_red_sessions", {})

            had_operational_before = any(
                sid is not None and sid != 0
                for sid_val in sessions_before.values()
                for sid in self._normalize_sids(sid_val)
            )

            no_operational_sessions_after = (
                not sessions_after
                or self._is_foothold_only_dict(sessions_after)
            )

            if (
                had_operational_before
                and no_operational_sessions_after
            ):
                print(
                    f"[BLUE VERIFIED ELIMINATION] {blue_agent}: "
                    f"{target} has no operational sessions remaining"
                )
                self._eliminate_red(target, reason="blue_removed")


        # Execute Red agents only after checking Blue removals.
        for agent in [a for a in self.agents if "Red" in a]:
            if agent not in chosen:
                continue

            if agent in self._eliminated_reds:
                continue

            action, action_name = chosen[agent]
            obs, reward, done, confirmed = self._step_agent(agent, action)

            results[agent] = (
                float(reward),
                confirmed,
                obs_is_success(obs),
                obs,
                {},
            )

            # Red agent diagnostic
            fsm = self.red_fsms.get(agent)
            sessions = self._all_red_sessions.get(agent, {})

            _diag(
                f"[RED-DIAG] Step {self.step_count} | {agent} | "
                f"FSM Phase: {fsm.phase if fsm else 'N/A'} | "
                f"Action: {confirmed} | Success: {obs_is_success(obs)} | "
                f"Sessions: {list(sessions.keys()) if sessions else 'none'} | "
                f"Attempts: {fsm.attempt_count if fsm else 0}/"
                f"{fsm.MAX_ATTEMPTS if fsm else '?'} | "
                f"Successes: {fsm.success_count if fsm else 0}"
            )

        # Refresh Red session state after all actions.
        for r in self.red_agents:
            try:
                self._all_red_sessions[r] = (
                    self.sessions.get_agent_sessions(r)
                )
            except Exception:
                pass

        return results

    def _step_agent(self, agent: str, action: Any) -> tuple[Any, float, bool, str]:
        obs = None
        reward = 0.0
        done = False
        name = action.__class__.__name__
        try:
            result = self.env.step(
                agent=agent, action=action, skip_valid_action_check=True
            )
            if hasattr(result, "observation"):
                obs = result.observation
                reward = getattr(result, "reward", 0.0)
                done = bool(getattr(result, "done", False))
            elif isinstance(result, tuple):
                if len(result) >= 3:
                    obs, reward, done = result[0], result[1], result[2]
                elif len(result) == 2:
                    obs, reward = result[0], result[1]
                else:
                    obs = result[0]
            else:
                obs = result
            reward = float(reward) if reward is not None else 0.0
            self._last_state = self.env.environment_controller.state
        except Exception as exc:
            print(f"[step error] {agent}: {exc}")
            traceback.print_exc()
        return obs, reward, done, name

    def step_cyborg(
        self, screenshot_path: str = "", proximity_map: dict | None = None
    ) -> dict[str, Any]:
        self.step_count += 1
        if screenshot_path:
            self.last_screenshot_path = screenshot_path

        self._step_red_reward = {r: 0.0 for r in self.red_agents}
        self._step_blue_reward = {b: 0.0 for b in self.blue_agents}
        self._newly_recovered_this_step = set()

        self._update_dynamic_targets()
        self._capture_pre_action_state()

        chosen = self._select_actions(proximity_map)
        raw = self._step_all(chosen)
        self._chosen_this_step = {
            agent: (act, nm) for agent, (act, nm) in chosen.items()
        }

        self._handle_eliminated_reds(raw)
        self.sync_cyborg_state()

        results = self._compute_step_results(raw)
        self._passive_recovery()
        self._apply_foothold_decay()
        self._update_attack_rate()

        for agent, info in results.items():
            self._log_step_result(agent, info)

        if self.use_rl_blue and self.step_count % 50 == 0:
            self._print_rl_status()

        return results

    def _capture_pre_action_state(self) -> None:
        try:
            self._pre_action_sessions = {
                r: dict(self.sessions.get_agent_sessions(r))
                for r in self.red_agents
            }
            self._pre_action_privs = {
                r: self.sessions.get_session_privileges(r)
                for r in self.red_agents
            }
            self._pre_step_compromised = set(self.compromised_nodes)
            self._pre_step_dos = set(self.dos_nodes)
            self._pre_step_blackhole = set(self.blackhole_nodes)
            self._pre_red_session_counts = {}
            for b in self.blue_agents:
                target_red = self.blue_targets.get(b)
                if target_red:
                    self._pre_red_session_counts[b] = {}
                    for h in self.scenario.hostnames:
                        if h == "Defender":
                            continue
                        count = self._count_red_sessions_for_agent(h, target_red)
                        if count > 0:
                            self._pre_red_session_counts[b][h] = count
        except Exception:
            self._pre_action_sessions = {r: {} for r in self.red_agents}
            self._pre_action_privs = {r: {} for r in self.red_agents}
            self._pre_step_compromised = set()
            self._pre_step_dos = set()
            self._pre_step_blackhole = set()
            self._pre_red_session_counts = {}

    def _select_actions(
        self, proximity_map: dict | None
    ) -> dict[str, tuple[Any, str]]:
        chosen = {}
        for r in self.red_agents:
            if r in self._eliminated_reds:
                continue

            action, name = self._choose_red(r)
            if not self._is_action_allowed_by_proximity(r, name, proximity_map):
                action, name = Sleep(), "Sleep"
            chosen[r] = (action, name)

        for b in self.blue_agents:
            action, name = self._choose_blue(b)
            if not self._is_action_allowed_by_proximity(b, name, proximity_map):
                action, name = Sleep(), "Sleep"
            chosen[b] = (action, name)
        return chosen


    def _handle_eliminated_reds(self, raw: dict[str, Any]) -> None:
        for b in self.blue_agents:
            target = self.blue_targets.get(b)

            if not target or target in self._eliminated_reds:
                continue

            target_sessions = self._all_red_sessions.get(target, {})

            # A remaining immune foothold is NOT an elimination.
            # Red must remain alive until it recovers or loses all sessions.
            if target_sessions and self._is_foothold_only_dict(target_sessions):
                continue

            # Operational sessions remain: Red is still active.
            if target_sessions:
                continue

            blue_verified_removal = False

            # Credit Blue only for a confirmed Remove/Restore action
            # that removed previously existing operational sessions.
            for blue_agent in self.blue_agents:
                if self.blue_targets.get(blue_agent) != target:
                    continue

                result = raw.get(blue_agent)
                if not result or len(result) < 5:
                    continue

                confirmed = str(result[1] or "").lower()
                fresh_data = result[4] or {}

                if "remove" not in confirmed and "restore" not in confirmed:
                    continue

                sessions_before = self._pre_action_sessions.get(target, {})
                had_operational_before = any(
                    sid is not None and sid != 0
                    for sid_val in sessions_before.values()
                    for sid in self._normalize_sids(sid_val)
                )

                sessions_after = fresh_data.get("fresh_red_sessions", {})
                no_operational_after = (
                    not sessions_after
                    or self._is_foothold_only_dict(sessions_after)
                )

                if had_operational_before and no_operational_after:
                    blue_verified_removal = True
                    break

            if blue_verified_removal:
                self._eliminate_red(target, reason="blue_removed")
            else:
                self._eliminate_red(target, reason="unattributed")

            active_reds = [
                r for r in self.red_agents
                if self._all_red_sessions.get(r)
                and not self._is_foothold_only_dict(
                    self._all_red_sessions.get(r, {})
                )
                and r not in self._eliminated_reds
            ]

            if active_reds:
                assigned = set(self.blue_targets.values())
                unassigned = [r for r in active_reds if r not in assigned]
                new_target = unassigned[0] if unassigned else active_reds[0]

                self.blue_targets[b] = new_target
                if b in self.blue_rl_agents:
                    self.blue_rl_agents[b].set_target(new_target)

                print(f"[TARGET REASSIGN] {b}: {target} -> {new_target}")
            else:
                print(
                    f"[TARGET CLEARED] {b}: {target} eliminated, "
                    "no active Reds remain"
                )



    def _eliminate_red(self, target: str, reason: str = "unattributed") -> None:
        self._eliminated_reds.add(target)
        self.red_elimination_reasons[target] = reason

        # Keep cumulative red_attempts/red_success so the per-agent attack
        # success rate reflects pre-elimination performance.
        self._red_step_attempts[target] = 0
        self._red_step_success[target] = 0

        if target in self.red_fsms:
            self.red_fsms[target].reset()

        if reason == "blue_removed":
            print(f"[ELIMINATED BY BLUE] {target}: all sessions removed")
        else:
            print(
                f"[ELIMINATED - UNATTRIBUTED] {target}: "
                "no active sessions remain"
            )
    def _compute_step_results(self, raw: dict[str, Any]) -> dict[str, Any]:
        results = {}
        for agent, result in raw.items():
            reward, confirmed, obs_success, obs, fresh_data = (
                result if len(result) == 5 else (*result, {})
            )
            self.total_rewards[agent] = (
                self.total_rewards.get(agent, 0.0) + reward
            )

            if "Red" in agent:
                step_r, cum_r = self._process_red_result(
                    agent, confirmed, reward, obs_success, obs
                )
            elif "Blue" in agent:
                step_r, cum_r = self._process_blue_result(
                    agent, confirmed, reward, obs_success, fresh_data
                )
            else:
                step_r = cum_r = 0.0

            target_red = self.blue_targets.get(agent) if "Blue" in agent else None
            target_blue = self.red_targets.get(agent) if "Red" in agent else None

            results[agent] = {
                "agent_number": self.agent_vehicle_map.get(agent, "?"),
                "action_name": confirmed,
                "mapped_attack": self.map_action_to_attack(confirmed),
                "physical_attack_type": self.get_physical_attack_type(agent),
                "reward": reward,
                "custom_reward": step_r,
                "cumulative_reward": cum_r,
                "obs_success": obs_success,
                "role": self.get_agent_role(agent),
                "proximity_blocked": False,
                "target_red": target_red,
                "target_blue": target_blue,
                "actually_removed": 0,
                "red_sessions_removed": 0,
                "target_neutralized": False,
                "foothold_only": False,
            }

            if "Blue" in agent:
                # These get overwritten by _process_blue_result
                pass

        return results

    def _process_red_result(
        self,
        agent: str,
        confirmed: str,
        reward: float,
        obs_success: bool,
        obs: Any,
    ) -> tuple[float, float]:
        self._update_attack(agent, confirmed, reward, obs_success, obs)
        step_r = self._step_red_reward.get(agent, 0.0)
        cum_r = self.cumulative_red_reward.get(agent, 0.0)
        target_blue = self.red_targets.get(agent)
        if target_blue and target_blue in self.blue_agents:
            blue_host = self._get_blue_agent_host(target_blue)
            new_hosts = set(self._all_red_sessions.get(agent, {}).keys())
            hit_target = bool(blue_host and blue_host in new_hosts)
        else:
            hit_target = False
        self.comparator.record_cyber(
            agent, self.step_count, confirmed, obs_success, hit_target
        )
        return step_r, cum_r

    def _process_blue_result(
        self,
        agent: str,
        confirmed: str,
        reward: float,
        obs_success: bool,
        fresh_data: dict[str, Any],
    ) -> tuple[float, float]:
        target_red = fresh_data.get("target_red", self.blue_targets.get(agent))
        fresh_sessions = fresh_data.get("fresh_red_sessions", {})
        fresh_hosts = fresh_data.get("fresh_red_hosts", [])
        foothold_only = fresh_data.get("foothold_only", False)

        if not foothold_only and target_red:
            red_sess = self._all_red_sessions.get(target_red, {})
            if red_sess:
                has_operational = any(
                    sid is not None and sid != 0
                    for sid_val in red_sess.values()
                    for sid in self._normalize_sids(sid_val)
                )
                foothold_only = bool(red_sess) and not has_operational

        actually_removed = 0
        red_sessions_removed = 0
        target_red_neutralized = False

        if "remove" in confirmed.lower() or "restore" in confirmed.lower():
            pre_counts = self._pre_red_session_counts.get(agent, {})
            pre_total = sum(pre_counts.values())

            if foothold_only:
                post_total = 0
                red_sessions_removed = max(0, pre_total - post_total)
                actually_removed = red_sessions_removed
            else:
                post_total = len(fresh_hosts) if fresh_sessions else 0
                red_sessions_removed = max(0, pre_total - post_total)
                actually_removed = red_sessions_removed

            action_type = "RESTORE" if "restore" in confirmed.lower() else "REMOVE"
            print(
                f"[BLUE {action_type} DEBUG] {agent}: pre={pre_total}, "
                f"post={post_total} (foothold_only={foothold_only}), "
                f"removed={red_sessions_removed}, reward_count={actually_removed}"
            )

            if actually_removed == 0 and not foothold_only:
                self._blue_remove_failures[agent] = (
                    self._blue_remove_failures.get(agent, 0) + 1
                )
            else:
                if not foothold_only:
                    self._blue_remove_failures[agent] = 0

        

        if target_red:
            sessions_before = self._pre_action_sessions.get(
                target_red, {}
            )

            had_operational_before = any(
                sid is not None and sid != 0
                for sid_val in sessions_before.values()
                for sid in self._normalize_sids(sid_val)
            )

            is_removal_action = (
                "remove" in confirmed.lower()
                or "restore" in confirmed.lower()
            )

            if is_removal_action:
                truly_neutralized = (
                    not fresh_sessions
                    or self._is_foothold_only_dict(fresh_sessions)
                )

                target_red_neutralized = (
                    had_operational_before
                    and truly_neutralized
                    and self.red_elimination_reasons.get(target_red)
                    == "blue_removed"
                )
            else:
                target_red_neutralized = False



        hit_target = False
        if target_red and target_red_neutralized:
            hit_target = True
            self._record_target_reached(agent, self.step_count)
            if target_red not in self.red_neutralized_by:
                self.red_neutralized_by[target_red] = {}
            self.red_neutralized_by[target_red][agent] = self.step_count
            self.blue_hunting_success[agent] += 1

        red_active_while_sleeping = False
        if "sleep" in confirmed.lower():
            red_active_while_sleeping = any(
                self._pre_action_sessions.get(r, {}) for r in self.red_agents
            )
            obs_success = True

        target_red_present = (
            bool(self._pre_action_sessions.get(target_red, {}))
            if target_red
            else False
        )

        success = self._determine_blue_success(
            agent, confirmed, obs_success, actually_removed, fresh_data
        )
        self.comparator.record_cyber(
            agent, self.step_count, confirmed, success, hit_target
        )

        if success and target_red and ("analyse" in (confirmed or "").lower() or "monitor" in (confirmed or "").lower()):
            self.detected_attackers.add(target_red)

        red_blocked = False
        if target_red and target_red in self._chosen_this_step:
            red_result = self._chosen_this_step[target_red]
            red_confirmed = red_result[1] if len(red_result) > 1 else ""
            if "exploit" in red_confirmed.lower():
                # Blue blocked if it was monitoring or analysing this step
                blue_action_lower = confirmed.lower() if confirmed else ""
                if "monitor" in blue_action_lower or "analyse" in blue_action_lower:
                    red_blocked = True

        target_is_eliminated = target_red and target_red in self._eliminated_reds

        custom_r = self.reward_calc.blue(
            agent,
            confirmed,
            success,
            threat_active=any(
                self._all_red_sessions.get(r, {}) for r in self.red_agents
            ),
            red_active=any(
                self._all_red_sessions.get(r, {}) for r in self.red_agents
            ),
            hit_target=hit_target,
            agent_target=target_red,
            threat_was_active_before=bool(self._pre_step_compromised),
            threat_is_active_after=bool(self.compromised_nodes),
            actually_removed_sessions=actually_removed,
            red_sessions_removed=red_sessions_removed,
            target_red_neutralized=target_red_neutralized,
            red_active_while_sleeping=red_active_while_sleeping,
            target_red_present=target_red_present,
            blue_hunting_success=self.blue_hunting_success.get(agent, 0),
            foothold_only=foothold_only,
            target_red=target_red,
            red_blocked=red_blocked,
        )

        if target_is_eliminated:
            if "sleep" in confirmed.lower():
                custom_r = 0.1
            elif "monitor" in confirmed.lower():
                custom_r = 0.2
            elif "analyse" in confirmed.lower():
                custom_r = 0.15
            elif "remove" in confirmed.lower() or "restore" in confirmed.lower():
                custom_r = 0.05
            else:
                custom_r = 0.0
            print(
                f"[REWARD VICTORY MAINTENANCE] {agent}: Target {target_red} eliminated"
            )

        self._step_blue_reward[agent] = custom_r
        self.cumulative_blue_reward[agent] += custom_r

        if agent in self.recent_rewards:
            self.recent_rewards[agent].append(custom_r)
            if len(self.recent_rewards[agent]) > 20:
                self.recent_rewards[agent] = self.recent_rewards[agent][-20:]

        if self.use_rl_blue and agent in self.blue_rl_agents:
            self._learn_blue(agent, custom_r)

        self.defense_attempts += 1
        if success:
            self.defense_success += 1
            self.blue_success[agent] = self.blue_success.get(agent, 0) + 1

        return custom_r, self.cumulative_blue_reward.get(agent, 0.0)

    def _log_step_result(self, agent: str, info: dict[str, Any]) -> None:
        atk_rate = (
            0.0
            if self._atk_window_attempts == 0
            else self._atk_window_success / self._atk_window_attempts
        )
        def_rate = self.defense_success / max(1, self.defense_attempts)
        blue_def_rates = {
            b: self.blue_success.get(b, 0) / max(1, self.blue_attempts.get(b, 0))
            for b in self.blue_agents
        }
        self._log_row(
            self.step_count,
            agent,
            info["agent_number"],
            info["action_name"],
            info["mapped_attack"],
            info["physical_attack_type"],
            info["reward"],
            info["obs_success"],
            info["custom_reward"],
            info["cumulative_reward"],
            atk_rate,
            def_rate,
            blue_def_rates,
        )

    def _print_rl_status(self) -> None:
        print(f"[RL STATUS] Step {self.step_count}")
        for b in self.blue_agents:
            if b in self.blue_rl_agents:
                stats = self.blue_rl_agents[b].get_stats()
                print(
                    f"  {b}: epsilon={stats['epsilon']:.3f}, "
                    f"buffer={stats['buffer_size']}, "
                    f"learn_steps={stats['learn_steps']}"
                )


    # ------------------------------------------------------------------
    # Success determination
    # ------------------------------------------------------------------

    def _determine_blue_success(
        self,
        agent: str,
        action_name: str,
        obs_success: bool,
        actually_removed: int = 0,
        fresh_data: dict[str, Any] | None = None,
    ) -> bool:
        lo = action_name.lower()
        fresh_data = fresh_data or {}
        target_red = self.blue_targets.get(agent)

        if target_red and target_red in self._eliminated_reds:
            if "sleep" in lo or "monitor" in lo or "analyse" in lo:
                print(f"[BLUE VICTORY MAINTENANCE] {agent}: Target {target_red} eliminated")
                return True
            if "remove" in lo or "restore" in lo:
                print(f"[BLUE VICTORY MAINTENANCE] {agent}: Target {target_red} already eliminated")
                return True
            print(f"[BLUE SUCCESS BLOCK] {agent}: Target {target_red} eliminated")
            return False

        if "sleep" in lo:
            return False

        if "monitor" in lo:
            if not target_red:
                return False
            red_sess = self._all_red_sessions.get(target_red, {})
            if not red_sess:
                return False
            has_operational = any(
                sid is not None and sid != 0
                for sid_val in red_sess.values()
                for sid in self._normalize_sids(sid_val)
            )
            if has_operational:
                return True
            key = (agent, target_red)
            current_count = self._containment_steps.get(key, 0)
            if current_count < self._containment_cap:
                self._containment_steps[key] = current_count + 1
                return True
            return False

        if "analyse" in lo:
            if not target_red:
                return False
            red_sess = self._all_red_sessions.get(target_red, {})
            if not red_sess:
                return False
            has_operational = any(
                sid is not None and sid != 0
                for sid_val in red_sess.values()
                for sid in self._normalize_sids(sid_val)
            )
            if has_operational:
                return True
            key = (agent, target_red)
            if self._foothold_analyse_success_count.get(key, 0) < 1:
                self._foothold_analyse_success_count[key] = 1
                return True
            return False

        if "remove" in lo or "restore" in lo:
            foothold_only = fresh_data.get("foothold_only", False)
            if actually_removed > 0:
                print(f"[BLUE {action_name.upper()} SUCCESS] {agent}: Removed {actually_removed} sessions")
                return True
            if foothold_only:
                print(f"[BLUE {action_name.upper()} FAIL] {agent}: {target_red} immune foothold")
                return False
            pre_sessions = self._pre_action_sessions.get(target_red, {})
            fresh_sessions = fresh_data.get("fresh_red_sessions", {})
            pre_total = len(pre_sessions)
            post_total = len(fresh_sessions) if fresh_sessions else 0
            if pre_total > 0 and post_total == 0:
                print(f"[BLUE {action_name.upper()} SUCCESS] {agent}: {target_red} completely neutralized")
                return True
            elif pre_total > post_total:
                print(f"[BLUE {action_name.upper()} SUCCESS] {agent}: {target_red} sessions reduced")
                return True
            elif pre_total > 0:
                print(f"[BLUE {action_name.upper()} FAIL] {agent}: {target_red} still has {post_total} sessions")
                return False
            return False

        if "privilegeescalate" in lo or "escalate" in lo:
            if obs_success:
                return True
            privs = self.sessions.get_session_privileges(agent)
            target_red = self.blue_targets.get(agent)
            if target_red:
                red_host = self._get_red_agent_host(target_red)
                if red_host and privs.get(red_host, "user") in ("root", "admin", "system", "privileged"):
                    return True
            return False

        return obs_success

    # ------------------------------------------------------------------
    # State sync
    # ------------------------------------------------------------------

    def sync_cyborg_state(self) -> None:
        try:
            state = self.env.environment_controller.state
            new_comp = set()
            new_dos = set()
            for r in self.red_agents:
                self._all_red_sessions[r] = self.sessions.get_agent_sessions(r)
                for h in self._all_red_sessions[r]:
                    new_comp.add(h)
                    if h not in self._all_red_known_hosts.get(r, []):
                        self._all_red_known_hosts.setdefault(r, []).append(h)
            for h, host_obj in state.hosts.items():
                if h == "Defender":
                    continue
                av = getattr(host_obj, "availability", None)
                if av is not None and getattr(av, "value", av) in (False, 0):
                    new_dos.add(h)
            old_comp = set(self.compromised_nodes)
            for h in old_comp - new_comp:
                self.recovered_nodes.add(h)
                self._newly_recovered_this_step.add(h)
                print(f"[RECOVERY] {h} no longer compromised!")
            prev = set(self.compromised_nodes)
            self.compromised_nodes = new_comp
            self.dos_nodes = new_dos
            if not any(self._all_red_sessions[r] for r in self.red_agents):
                if prev:
                    self.reward_calc.notify_threat_cleared()
                self.detected_attackers.clear()
                if hasattr(self, "_blue_analysed"):
                    self._blue_analysed = {b: False for b in self.blue_agents}
            if prev != self.compromised_nodes:
                print(f"[SYNC] compromised changed: {prev} -> {self.compromised_nodes}")
            self.resilience_score = max(
                0, 100 - (len(self.compromised_nodes) + len(self.dos_nodes) + len(self.blackhole_nodes)) * 5
            )
        except Exception as exc:
            print(f"[sync] {exc}")

    # ------------------------------------------------------------------
    # Attack update
    # ------------------------------------------------------------------

    def _update_attack(self, agent: str, action_name: str, reward: float, obs_success: bool, obs: Any) -> None:
        if action_name in ("Sleep", "InvalidAction"):
            self._step_red_reward[agent] = 0.0
            # A scripted Red forced to Sleep (e.g. it cannot build its kill
            # chain action) must still register a failure, otherwise the FSM
            # never advances and the agent stalls permanently in one phase.
            fsm = self.red_fsms.get(agent)
            if (
                fsm is not None
                and agent not in self._eliminated_reds
                and self._all_red_sessions.get(agent)
            ):
                fsm.advance(False)
            return

        if agent in self._eliminated_reds:
            self._step_red_reward[agent] = 0.0
            return

        self.attack_attempts += 1
        self.red_attempts[agent] = self.red_attempts.get(agent, 0) + 1
        self._red_step_attempts[agent] = self._red_step_attempts.get(agent, 0) + 1
        self.action_attempt_counts[action_name] = self.action_attempt_counts.get(action_name, 0) + 1

        lo = action_name.lower()
        old_hosts = set(getattr(self, "_pre_action_sessions", {}).get(agent, {}).keys())
        old_privs = dict(getattr(self, "_pre_action_privs", {}).get(agent, {}))

        try:
            self._all_red_sessions[agent] = self.sessions.get_agent_sessions(agent)
        except Exception:
            self._all_red_sessions[agent] = {}

        new_hosts = set(self._all_red_sessions.get(agent, {}).keys())
        new_privs = self.sessions.get_session_privileges(agent)
        new_ips = self._parse_red_obs(obs, action_name, agent)

        success = False
        if "discover" in lo:
            if "networkservices" in lo or "network" in lo:
                prev_count = len(self._prev_discovered_services.get(agent, set()))
                curr_count = len(self._red_discovered_services.get(agent, set()))
                newly_discovered = curr_count > prev_count
                success = obs_success or newly_discovered
                if success:
                    self._red_discover_fails[agent] = 0
                else:
                    self._red_discover_fails[agent] = self._red_discover_fails.get(agent, 0) + 1
                self._prev_discovered_services[agent] = set(
                    self._red_discovered_services.get(agent, set())
                )
            else:
                success = obs_success or bool(new_ips) or len(new_hosts) > len(old_hosts)
                if success:
                    self._red_discover_fails[agent] = 0

        elif "exploit" in lo:
            newly = new_hosts - old_hosts
            success = obs_success or len(newly) > 0
            if len(newly) > 0:
                print(f"[EXPLOIT SUCCESS] {agent} -> {list(newly)}")

        elif "escalate" in lo:
            root = {"root", "admin", "system", "privileged"}
            up = any(
                new_privs.get(h, "user") in root
                and old_privs.get(h, "user") not in root
                for h in new_privs
            )
            success = up or obs_success

        elif "impact" in lo:
            success = obs_success

        target_blue = self.red_targets.get(agent)
        hit_target = False
        if target_blue and target_blue in self.blue_agents:
            blue_host = self._get_blue_agent_host(target_blue)
            if blue_host and blue_host in new_hosts:
                hit_target = True
                self._record_target_reached(agent, self.step_count)
                print(f"[RED TARGET HIT] {agent} compromised {target_blue}'s host {blue_host}!")

        blue_attempted_removal_this_step = any(
            ("remove" in chosen_action.lower() or "restore" in chosen_action.lower())
            for b, (_, chosen_action) in self._chosen_this_step.items()
            if self.blue_targets.get(b) == agent
        )
        evaded_blue = (
            blue_attempted_removal_this_step
            and bool(self._all_red_sessions.get(agent, {}))
        )

        custom_r = self.reward_calc.red(
            agent,
            action_name,
            success,
            hit_target=hit_target,
            evaded_blue=evaded_blue,
            target_blue=target_blue,
        )
        self._step_red_reward[agent] = custom_r
        self.cumulative_red_reward[agent] += custom_r

        if success:
            self.attack_success += 1
            self.red_success[agent] = self.red_success.get(agent, 0) + 1
            self._red_step_success[agent] = self._red_step_success.get(agent, 0) + 1
            self.action_success_counts[action_name] = self.action_success_counts.get(action_name, 0) + 1
            tag = next((t for t in ("discover", "exploit", "escalate", "impact") if t in lo), "")
            if tag:
                self.affected_nodes.add(f"{tag.upper()}_SUCCESS")
        else:
            print(f"[RED FAIL] {agent} {action_name} obs={obs_success} r={custom_r:.2f}")

        if agent in self.red_fsms:
            self.red_fsms[agent].advance(success)
        if self.use_rl_red:
            self._learn_red(agent, custom_r)
        if self.step_count % 50 == 0:
            self._print_rates()

    def _parse_red_obs(self, obs: Any, action_name: str, agent: str) -> bool:
        if obs is None:
            return False
        new_ips = False
        try:
            obs_dict = vars(obs) if hasattr(obs, "__dict__") else obs
            if not isinstance(obs_dict, dict):
                try:
                    obs_dict = dict(obs_dict) if hasattr(obs_dict, "items") else {"data": str(obs_dict)}
                except Exception:
                    obs_dict = {"data": str(obs_dict)}
            for ip in re.findall(r"(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})", str(obs_dict)):
                if ip not in self._all_red_known_ips.get(agent, []):
                    self._all_red_known_ips.setdefault(agent, []).append(ip)
                    new_ips = True
        except Exception as exc:
            print(f"[parse_red_obs] {exc}")
        return new_ips

    # ------------------------------------------------------------------
    # Passive recovery & rates
    # ------------------------------------------------------------------

    def _passive_recovery(self) -> None:
        for nodes, prob in [
            (self.compromised_nodes, 0.05),
            (self.dos_nodes, 0.08),
            (self.blackhole_nodes, 0.04),
        ]:
            for node in list(nodes):
                if random.random() < prob:
                    nodes.discard(node)
                    self.recovered_nodes.add(node)

    def _print_rates(self) -> None:
        atk = self.attack_success / max(1, self.attack_attempts)
        df = self.defense_success / max(1, self.defense_attempts)
        blue_rates = [
            f"{b}={self.blue_success.get(b, 0) / max(1, self.blue_attempts.get(b, 0)):.3f}"
            for b in self.blue_agents
        ]
        red_rates = [
            f"{r}={self.red_success.get(r, 0) / max(1, self.red_attempts.get(r, 0)):.3f}"
            for r in self.red_agents
        ]
        print(
            f"  RATES ATK={atk:.3f}({self.attack_success}/{self.attack_attempts}) "
            f"DEF={df:.3f}({self.defense_success}/{self.defense_attempts}) "
            f"BLUES:[{', '.join(blue_rates)}] REDS:[{', '.join(red_rates)}]"
        )

    def _update_attack_rate(self) -> None:
        active_reds = [r for r in self.red_agents if r not in self._eliminated_reds]
        any_active = len(active_reds) > 0 and any(
            self._red_step_attempts.get(r, 0) > 0 or self._red_step_success.get(r, 0) > 0
            for r in active_reds
        )

        if any_active:
            step_attempts = sum(self._red_step_attempts.get(r, 0) for r in active_reds)
            step_success = sum(self._red_step_success.get(r, 0) for r in active_reds)
        else:
            step_attempts = 0
            step_success = 0
            if self.step_count % 10 == 0:
                print(f"[ATK RATE DECAY] Step {self.step_count}: No active attackers")

        self._atk_window_history.append((step_attempts, step_success))
        self._atk_window_attempts += step_attempts
        self._atk_window_success += step_success

        if len(self._atk_window_history) > self._atk_window_size:
            old_att, old_suc = self._atk_window_history.popleft()
            self._atk_window_attempts -= old_att
            self._atk_window_success -= old_suc

    def _apply_foothold_decay(self) -> None:
        for red_agent in self.red_agents:
            if red_agent in self._eliminated_reds:
                continue

            is_foothold_only = self._is_foothold_only(red_agent)

            if is_foothold_only:
                self._foothold_only_steps[red_agent] = (
                    self._foothold_only_steps.get(red_agent, 0) + 1
                )
                steps = self._foothold_only_steps[red_agent]

                if steps >= self._foothold_decay_threshold:
                    print(f"[FOOTHOLD DECAY] {red_agent}: foothold decayed after {steps} steps")
                    self._decay_red_agent(red_agent)
            else:
                if red_agent in self._foothold_only_steps:
                    self._foothold_only_steps[red_agent] = 0

    def _decay_red_agent(self, red_agent: str) -> None:
        self._eliminated_reds.add(red_agent)
        self.red_elimination_reasons[red_agent] = "foothold_decay"
        # keep cumulative red_attempts/red_success (see _eliminate_red)
        self._red_step_attempts[red_agent] = 0
        self._red_step_success[red_agent] = 0

        if red_agent in self.red_fsms:
            self.red_fsms[red_agent].reset()

        self._all_red_known_ips[red_agent] = []
        self._red_discovered_services[red_agent] = set()
        self._red_last_discover_ip[red_agent] = None

        red_sess = self._all_red_sessions.get(red_agent, {})
        for host in list(red_sess.keys()):
            try:
                state = self.env.environment_controller.state
                host_obj = state.hosts.get(host)
                if host_obj and hasattr(host_obj, "sessions"):
                    sessions = host_obj.sessions
                    if isinstance(sessions, dict):
                        suffix = SessionInspector._agent_to_suffix(red_agent).lower()
                        al = red_agent.lower()
                        keys_to_remove = []

                        for k, v in list(sessions.items()):
                            matched = False
                            key_str = str(k).lower()
                            key_name = str(getattr(k, "name", "")).lower()
                            key_agent = str(getattr(k, "agent", "")).lower()
                            key_user = str(getattr(k, "username", "")).lower()

                            if al in key_name or suffix in key_name:
                                matched = True
                            elif al in key_agent or suffix in key_agent:
                                matched = True
                            elif al in key_user or suffix in key_user:
                                matched = True
                            elif al in key_str or suffix in key_str:
                                matched = True

                            if not matched:
                                if isinstance(v, list) and v:
                                    first = v[0]
                                    val_agent = str(
                                        getattr(first, "agent", getattr(first, "username", ""))
                                    ).lower()
                                    if al in val_agent or suffix in val_agent:
                                        matched = True
                                elif isinstance(v, dict) and v:
                                    first_val = next(iter(v.values()))
                                    val_agent = str(
                                        getattr(first_val, "agent", getattr(first_val, "username", ""))
                                    ).lower()
                                    if al in val_agent or suffix in val_agent:
                                        matched = True

                            if matched:
                                keys_to_remove.append(k)

                        for k in keys_to_remove:
                            if k in sessions:
                                del sessions[k]

                        remaining = self.sessions._get_raw_sessions(host)
                        still_there = []
                        for dict_key, sid, sess_agent, priv in remaining:
                            sess_agent_lower = sess_agent.lower()
                            if al in sess_agent_lower or suffix in sess_agent_lower:
                                still_there.append((dict_key, sid, sess_agent))

                        if still_there:
                            for dict_key, sid, sess_agent in still_there:
                                if dict_key in sessions:
                                    del sessions[dict_key]
                                else:
                                    for k in list(sessions.keys()):
                                        k_sid = getattr(k, "ident", getattr(k, "session_id", None))
                                        if k_sid == sid:
                                            del sessions[k]
                                            break
            except Exception as exc:
                print(f"  [DECAY ERROR] {red_agent} on {host}: {exc}")
                traceback.print_exc()

        self._all_red_sessions[red_agent] = {}
        self._foothold_only_steps[red_agent] = 0

        # for blue_agent, target in self.blue_targets.items():
        #     if target == red_agent and blue_agent in self.blue_agents:
        #         bonus = self.reward_calc.BLUE_WEIGHTS.get("elimination", 10.0)
        #         self._step_blue_reward[blue_agent] = (
        #             self._step_blue_reward.get(blue_agent, 0.0) + bonus
        #         )
        #         print(f"[REWARD ELIMINATION] {blue_agent}: +{bonus:.1f} for eliminating {red_agent}")
        #         self.blue_hunting_success[blue_agent] += 1
        #         if red_agent not in self.red_neutralized_by:
        #             self.red_neutralized_by[red_agent] = {}
        #         self.red_neutralized_by[red_agent][blue_agent] = self.step_count
        #         self._record_target_reached(blue_agent, self.step_count)
        #         print(
        #             f"[HUNTING SUCCESS] {blue_agent}: Credited for passive elimination of {red_agent}"
        #         )

    def _record_target_reached(self, agent: str, step: int) -> None:
        if agent not in self.target_reached_at:
            self.target_reached_at[agent] = step
            print(f"[TARGET REACHED] {agent} reached target at step {step}!")

    def _is_action_allowed_by_proximity(
        self, agent: str, action_name: str, proximity_map: dict | None
    ) -> bool:
        if proximity_map is None or agent not in proximity_map:
            return True
        if action_name in ("Sleep", "InvalidAction"):
            return True
        if "Blue" in agent:
            target_red = self.blue_targets.get(agent)
            fresh_data = {}
#            fresh_data["target_red"] = target_red
            if target_red:
                nearby_hosts = proximity_map[agent].get("nearby_hosts", [])
                red_host = self._get_red_agent_host(target_red)
                if red_host and red_host not in nearby_hosts:
                    print(f"[PROXIMITY BLOCK] {agent} cannot reach {target_red} on {red_host}")
                    return False
        elif "Red" in agent:
            target_blue = self.red_targets.get(agent)
            if target_blue and target_blue in self.blue_agents:
                nearby_hosts = proximity_map[agent].get("nearby_hosts", [])
                blue_host = self._get_blue_agent_host(target_blue)
                if blue_host and blue_host not in nearby_hosts:
                    print(f"[PROXIMITY BLOCK] {agent} cannot reach {target_blue} on {blue_host}")
                    return False
        return True

    def print_target_summary(self) -> None:
        print("\n" + "=" * 70)
        print("           AGENT-BASED TARGET SUMMARY")
        print("=" * 70)
        print("RED AGENTS (Attackers):")
        print("  " + "-" * 66)
        print(f"  {'Agent':<12} {'Target Blue':<15} {'Target Host':<20} {'Reached':<12}")
        print("  " + "-" * 66)
        for r in self.red_agents:
            target = self.red_targets.get(r, "N/A")
            target_host = (
                self._get_blue_agent_host(target)
                if target in self.blue_agents
                else target
            )
            status = (
                f"Step {self.target_reached_at[r]}"
                if r in self.target_reached_at
                else "NOT REACHED"
            )
            print(f"  {r:<12} {target:<15} {str(target_host):<20} {status:<12}")
        print("BLUE AGENTS (Defenders):")
        print("  " + "-" * 66)
        print(f"  {'Agent':<12} {'Target Red':<15} {'Red Host':<20} {'Reached':<12}")
        print("  " + "-" * 66)
        for b in self.blue_agents:
            target = self.blue_targets.get(b, "N/A")
            red_host = self._get_red_agent_host(target) if target else None
            status = (
                f"Step {self.target_reached_at[b]}"
                if b in self.target_reached_at
                else "NOT REACHED"
            )
            neutralized = len(self.red_neutralized_by.get(target, {})) if target else 0
            print(
                f"  {b:<12} {target:<15} {str(red_host):<20} {status:<12} "
                f"(neutralized {neutralized}x)"
            )
        total_red = len(self.red_agents)
        reached_red = sum(1 for r in self.red_agents if r in self.target_reached_at)
        total_blue = len(self.blue_agents)
        reached_blue = sum(1 for b in self.blue_agents if b in self.target_reached_at)
        print("-" * 70)
        print(
            f"  SUMMARY: Red {reached_red}/{total_red} hit targets | "
            f"Blue {reached_blue}/{total_blue} neutralized targets"
        )
        print(f"  HUNTING SUCCESS: {self.blue_hunting_success}")
        print("=" * 70 + "\n")


    # ------------------------------------------------------------------
    # Episode reset
    # ------------------------------------------------------------------

    def reset_episode(self, seed: int | None = None) -> dict[str, Any]:
        self.env.reset(seed=seed)
        # The scenario generator randomises subnet CIDRs on every reset, so
        # any CIDR cached at construction time is stale and would cause
        # KeyError inside Pingsweep/Portscan. Refresh from the new state.
        try:
            state = self.env.environment_controller.state
            self.factory._subnet_cidrs = list(
                getattr(state, "subnet_name_to_cidr", {}).values()
            )
            self.factory.refresh_state()
        except Exception as exc:
            print(f"[reset] cidr refresh failed: {exc}")
        for attr in (
            "attack_attempts",
            "attack_success",
            "defense_attempts",
            "defense_success",
            "step_count",
        ):
            setattr(self, attr, 0)
        self.blue_success = {b: 0 for b in self.blue_agents}
        self.blue_attempts = {b: 0 for b in self.blue_agents}
        self.red_success = {r: 0 for r in self.red_agents}
        self.red_attempts = {r: 0 for r in self.red_agents}

        self._red_step_attempts = {r: 0 for r in self.red_agents}
        self._red_step_success = {r: 0 for r in self.red_agents}

        self._atk_window_history = deque()
        self._atk_window_attempts = 0
        self._atk_window_success = 0

        self.action_success_counts = {}
        self.action_attempt_counts = {}

        for s in (
            "compromised_nodes",
            "dos_nodes",
            "blackhole_nodes",
            "recovered_nodes",
            "affected_nodes",
            "detected_attackers",
            "_newly_recovered_this_step",
        ):
            setattr(self, s, set())

        self.target_reached_at = {}
        self._eliminated_reds = set()
        self.red_elimination_reasons = {}
        self.red_neutralized_by = {}
        self.blue_hunting_success = {b: 0 for b in self.blue_agents}
        self._blue_escalation_attempts = {b: {} for b in self.blue_agents}
        self._blue_last_analyze_step = {b: 0 for b in self.blue_agents}
        self._blue_remove_failures = {b: 0 for b in self.blue_agents}
        self._red_discover_fails = {r: 0 for r in self.red_agents}
        self._red_just_unstuck = {r: False for r in self.red_agents}
        self._prev_discovered_services = {r: set() for r in self.red_agents}

        self._chosen_this_step = {}
        self._containment_steps = {}

        self.reward_calc = RewardCalculator(self.red_agents, self.blue_agents)
        self.reward_calc.reset_episode()
        self._foothold_only_steps = {r: 0 for r in self.red_agents}
        self._step_red_reward = {r: 0.0 for r in self.red_agents}
        self._step_blue_reward = {b: 0.0 for b in self.blue_agents}
        self.cumulative_red_reward = {r: 0.0 for r in self.red_agents}
        self.cumulative_blue_reward = {b: 0.0 for b in self.blue_agents}
        self.total_rewards = {}
        self._blue_analysed = {b: False for b in self.blue_agents}
        self.last_screenshot_path = ""
        self._last_state = None
        self.resilience_score = 100
        self.recent_rewards = {b: [] for b in self.blue_agents}
        self._foothold_analyse_success_count = {}
        self._assign_agent_based_targets()

        if self.use_rl_blue:
            self.blue_prev_states = {}
            self.blue_prev_actions = {}
            for b in self.blue_agents:
                if b in self.blue_rl_agents:
                    self.blue_rl_agents[b].end_episode()
                    target = self.blue_targets.get(b)
                    if target:
                        self.blue_rl_agents[b].set_target(target)

        if self.use_rl_red:
            self.red_prev_states = {}
            self.red_prev_actions = {}
            self._red_last_action = {}
            for r in self.red_agents:
                if r in self.red_rl_agents:
                    self.red_rl_agents[r].end_episode()

        self._init_red_knowledge()
        self._init_blue_knowledge()

        self._red_discovered_services = {r: set() for r in self.red_agents}
        self._red_last_discover_ip = {r: None for r in self.red_agents}

        for r in self.red_agents:
            if r in self.red_fsms:
                self.red_fsms[r].reset()
                if self._all_red_sessions.get(r) and len(self._red_known_ips) >= 2:
                    self.red_fsms[r].phase_idx = 2
                elif self._all_red_sessions.get(r):
                    self.red_fsms[r].phase_idx = 1

        print(
            f"[reset] Red agents: {len(self.red_agents)}, "
            f"Blue agents: {len(self.blue_agents)}"
        )
        return self._get_obs_all()

    def _get_obs_all(self) -> dict[str, Any]:
        return {
            "compromised_nodes": list(self.compromised_nodes),
            "dos_nodes": list(self.dos_nodes),
            "red_sessions": {
                r: dict(self._all_red_sessions.get(r, {})) for r in self.red_agents
            },
            "blue_targets": self.blue_targets,
            "red_targets": self.red_targets,
            "step": self.step_count,
        }

    def _init_red_knowledge(self) -> None:
        self._red_known_ips = []
        self._red_known_hosts = []
        self._scanned_subnets = []
        self._all_red_sessions = {}
        self._all_red_known_ips = {r: [] for r in self.red_agents}
        self._all_red_known_hosts = {r: [] for r in self.red_agents}
        state = self.env.environment_controller.state
        for h in self.scenario.hostnames:
            if h == "Defender":
                continue
            host = getattr(state, "hosts", {}).get(h)
            if host:
                for ip in getattr(host, "ip_addresses", []):
                    s = str(ip)
                    if s not in self._red_known_ips:
                        self._red_known_ips.append(s)
        self.red_fsms = {}
        for r in self.red_agents:
            self._all_red_sessions[r] = self.sessions.get_agent_sessions(r)
            fsm = AttackFSM()
            if self._all_red_sessions[r] and len(self._red_known_ips) >= 2:
                fsm.phase_idx = 2
            elif self._all_red_sessions[r]:
                fsm.phase_idx = 1
            self.red_fsms[r] = fsm
            print(
                f"  {r} sess={list(self._all_red_sessions[r].keys())} phase={fsm.phase}"
            )

    def _init_blue_knowledge(self) -> None:
        self._blue_analysed = {b: False for b in self.blue_agents}

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def load_rl_checkpoints(self, checkpoint_dir: str) -> None:
        if not self.use_rl_blue:
            return
        for b in self.blue_agents:
            if b not in self.blue_rl_agents:
                continue
            path = os.path.join(checkpoint_dir, f"{b}.pt")
            if not os.path.exists(path):
                path = os.path.join(checkpoint_dir, f"{b}_checkpoint.pt")
            if os.path.exists(path):
                try:
                    self.blue_rl_agents[b].load(path)
                    eps = self.blue_rl_agents[b].epsilon
                    tgt = self.blue_rl_agents[b].target_red_agent
                    print(f"[RL] {b}: checkpoint loaded, epsilon={eps:.3f}, target={tgt}")
                except Exception as exc:
                    print(f"[RL] {b}: checkpoint load failed: {exc}")
            else:
                print(f"[RL] {b}: no checkpoint at {path}, starting fresh")

    def save_rl_checkpoints(self, checkpoint_dir: str) -> None:
        if not self.use_rl_blue:
            return
        os.makedirs(checkpoint_dir, exist_ok=True)
        for b in self.blue_agents:
            if b in self.blue_rl_agents:
                path = os.path.join(checkpoint_dir, f"{b}.pt")
                self.blue_rl_agents[b].save(path)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _init_log(self) -> None:
        if not os.path.exists(self.log_file):
            with open(self.log_file, "w", newline="") as f:
                writer = csv.writer(f)
                header = [
                    "step",
                    "agent",
                    "role",
                    "agent_number",
                    "cyborg_action",
                    "mapped_attack",
                    "physical_attack_type",
                    "obs_reward",
                    "obs_success",
                    "custom_reward",
                    "cumulative_custom_reward",
                    "attack_success",
                    "attack_attempts",
                    "attack_rate",
                    "defense_success",
                    "defense_attempts",
                    "defense_rate",
                ]
                for b in self.blue_agents:
                    header += [
                        f"{b.lower()}_success",
                        f"{b.lower()}_attempts",
                        f"{b.lower()}_rate",
                    ]
                header += [
                    "affected_nodes",
                    "compromised_nodes",
                    "dos_nodes",
                    "blackhole_nodes",
                    "recovered_nodes",
                    "detected_attackers",
                    "cumulative_rewards",
                    "screenshot_path",
                    "foothold_only",
                ]
                writer.writerow(header)

    def _log_row(
        self,
        step: int,
        agent: str,
        agent_number: Any,
        cyborg_action: str,
        mapped_attack: str,
        physical_attack: str,
        reward: float,
        obs_success: bool,
        custom_reward: float,
        cumulative_custom_reward: float,
        atk_rate: float,
        def_rate: float,
        blue_def_rates: dict[str, float],
    ) -> None:
        if self._log_fh is None or self._log_fh.closed:
            try:
                self._log_fh = open(self.log_file, "a", newline="")
            except OSError as exc:
                print(f"[LOG] Cannot open log file: {exc}")
                return
        try:
            row = [
                step,
                agent,
                self.get_agent_role(agent),
                agent_number,
                cyborg_action,
                mapped_attack,
                physical_attack,
                reward,
                obs_success,
                round(custom_reward, 4),
                round(cumulative_custom_reward, 4),
                self.attack_success,
                self.attack_attempts,
                round(atk_rate, 6),
                self.defense_success,
                self.defense_attempts,
                def_rate,
            ]
            for b in self.blue_agents:
                row += [
                    self.blue_success.get(b, 0),
                    self.blue_attempts.get(b, 0),
                    blue_def_rates.get(b, 0.0),
                ]
            row += [
                list(self.affected_nodes),
                list(self.compromised_nodes),
                list(self.dos_nodes),
                list(self.blackhole_nodes),
                list(self.recovered_nodes),
                list(self.detected_attackers),
                dict(self.total_rewards),
                self.last_screenshot_path,
                "",
            ]
            csv.writer(self._log_fh).writerow(row)
            if self.step_count % 10 == 0:
                self._log_fh.flush()
        except Exception as exc:
            print(f"  log: {exc}")

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_agent_role(self, a: str) -> str:
        if "Red" in str(a):
            return "ATTACKER"
        if "Blue" in str(a):
            return "DEFENDER"
        return "GREEN"

    def map_action_to_attack(self, n: str) -> str:
        return next(
            (v for k, v in self.action_attack_map.items() if k.lower() in str(n).lower()),
            "Unknown",
        )

    def get_physical_attack_type(self, a: str) -> str:
        if "Red" in str(a):
            if a in self._eliminated_reds:
                return "Inactive Attacker"
            if not self._all_red_sessions.get(a):
                return "Inactive Attacker"
            return "Active Attacker"
        elif "Blue" in str(a):
            return "Defender"
        return "Green Node"

    def map_physical_to_cyber(self, nodes: list[int]) -> dict[int, str]:
        green_agents = [f"Green_{i}" for i in range(1, len(nodes) + 1)]
        green_mapping = {}
        for i, nid in enumerate(nodes):
            if i < len(green_agents) and nid not in self.vehicle_agent_map:
                green_mapping[nid] = green_agents[i]
        self.physical_to_cyber_map = {**green_mapping, **self.vehicle_agent_map}
        self.cyber_to_physical_map = {
            v: k for k, v in self.physical_to_cyber_map.items()
        }
        if self.step_count - self._last_map_print_step >= 50:
            print("=== PHYSICAL <-> CYBER ===")
            for k, v in sorted(self.physical_to_cyber_map.items()):
                print(f"  {k} -> {v}")
            self._last_map_print_step = self.step_count
        return self.physical_to_cyber_map

    def set_agent_mapping(
        self,
        mapping: dict[str, int] | None = None,
        attackers: list[Any] | None = None,
        defenders: list[Any] | None = None,
        green_nodes: list[Any] | None = None,
    ) -> None:
        if mapping is not None and isinstance(mapping, dict):
            self.agent_vehicle_map = mapping
            self.vehicle_agent_map = {v: k for k, v in mapping.items()}
            # Mapping summary printed by caller
        elif attackers is not None and defenders is not None and green_nodes is not None:
            self.attackers = [str(a) for a in attackers]
            self.defenders = [str(d) for d in defenders]
            self.green_nodes = [str(n) for n in green_nodes]
            print(
                f"  Roles: att={len(self.attackers)} "
                f"def={len(self.defenders)} green={len(self.green_nodes)}"
            )
        else:
            raise TypeError(
                "Call either set_agent_mapping(mapping_dict) or "
                "set_agent_mapping(attackers=..., defenders=..., green_nodes=...)"
            )

    # ------------------------------------------------------------------
    # Network attacks
    # ------------------------------------------------------------------

    def apply_sybil_attack(self, nodes: list[dict], attacker_ids: list[Any]) -> list[dict]:
        """Mark sybil nodes as beacons when near non-sybil nodes.

        Modifies node dicts in-place and returns the same list for chaining.
        """
        for node in nodes:
            if node.get("type") != "sybil":
                continue
            parent = node.get("parent")
            if parent in attacker_ids:
                for n2 in nodes:
                    if n2["id"] != node["id"] and n2.get("type") != "sybil":
                        dist = (
                            (node["x"] - n2["x"]) ** 2
                            + (node["y"] - n2["y"]) ** 2
                        ) ** 0.5
                        if dist < 0.03:
                            node["beacon"] = True
        return nodes

    def inject_fake_beacons(self, nodes: list[dict]) -> list[dict]:
        """Randomly mark some sybil nodes as beacons.

        Modifies node dicts in-place and returns the same list for chaining.
        """
        for node in nodes:
            if node.get("type") == "sybil" and random.random() < 0.15:
                node["beacon"] = True
        return nodes

    def apply_censorship(
        self, neighbors: dict[Any, list[Any]], nodes: list[dict]
    ) -> dict[Any, list[Any]]:
        attacker_ids = {str(n["id"]) for n in nodes if n.get("type") == "sybil"}
        return {
            node_id: (
                []
                if str(node_id) in attacker_ids
                else [n for n in nbrs if str(n) not in attacker_ids]
            )
            for node_id, nbrs in neighbors.items()
        }