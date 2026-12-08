# edited
#!/usr/bin/env python3
"""
main.py — VANET + CybORG Integrated Simulation (v15.0 — Refactored)

Usage:
    python main.py --mode sim                    # Animated simulation
    python main.py --mode train --episodes 100   # Train Blue RL agents
    python main.py --mode eval --checkpoint checkpoints/Blue_1_best.pt
"""

from __future__ import annotations

# =============================================================================
# CRITICAL: NumPy Generator deepcopy fix — MUST run before any CybORG import
# =============================================================================
# CybORG deep-copies scenario objects containing np.random.Generator instances.
# NumPy 1.26+ Generator pickling breaks copy.deepcopy. We patch BOTH
# copy.deepcopy (top-level) and copy._reconstruct (fallback) to intercept
# Generators before they reach the broken _generator_ctor.
import copy as _copy_module
import numpy as np

# --- Patch 1: Intercept at copy.deepcopy entry point -------------------------
_original_deepcopy = _copy_module.deepcopy


_SENTINEL = object()


def _patched_deepcopy(x, memo=None, _nil=_SENTINEL):
    """Top-level deepcopy interceptor for np.random.Generator."""
    if isinstance(x, np.random.Generator):
        new_obj = np.random.default_rng()
        new_obj.bit_generator.state = x.bit_generator.state
        if memo is not None:
            memo[id(x)] = new_obj
        return new_obj
    if _nil is _SENTINEL:
        return _original_deepcopy(x, memo)
    return _original_deepcopy(x, memo, _nil)


_copy_module.deepcopy = _patched_deepcopy

# --- Patch 2: Intercept inside _reconstruct as safety net --------------------
_original_reconstruct = _copy_module._reconstruct


def _patched_reconstruct(x, memo, func, args, state=None, listiter=None, dictiter=None):
    """Intercept np.random.Generator reconstruction during deepcopy."""
    # Check the OBJECT being copied (x), not the constructor function (func),
    # because func may be an internal C wrapper, not np.random.Generator itself.
    if isinstance(x, np.random.Generator):
        new_obj = np.random.default_rng()
        new_obj.bit_generator.state = x.bit_generator.state
        memo[id(x)] = new_obj
        return new_obj
    return _original_reconstruct(x, memo, func, args, state, listiter, dictiter)


_copy_module._reconstruct = _patched_reconstruct

import argparse
import atexit
import contextlib
import csv
import io
import json
import os
import random
import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation

from cyber_layer import CyberLayer
from physical_layer import PhysicalLayer


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass(frozen=True)
class Config:
    """Immutable simulation constants."""
    num_defenders: int = 2
    num_attackers: int = 2
    proximity_threshold: float = 0.08
    max_steps: int = 750
    screenshot_interval: int = 10
    target_reassign_interval: int = 20
    cyber_step_interval: int = 10
    animation_interval_ms: int = 400
    animation_max_frames: int = 750
    seed: int = 42
    epsilon: float = 0.15
    save_every: int = 10


# =============================================================================
# PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent

OUT_DIR = Path(os.environ.get("OUT_DIR", BASE_DIR))
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOGS_DIR = OUT_DIR / "Logs"
SCREENSHOT_DIR = LOGS_DIR / "screenshots"
CHECKPOINT_DIR = OUT_DIR / "checkpoints"
RL_LOG_DIR = OUT_DIR / "rl_logs"
STEP_RECORD_LOG = OUT_DIR / "training_step_records.jsonl"
EPISODE_SUMMARY_FILE = OUT_DIR / "training_episodes.json"

for _p in (LOGS_DIR, SCREENSHOT_DIR, CHECKPOINT_DIR, RL_LOG_DIR):
    _p.mkdir(parents=True, exist_ok=True)

DATA_DIR = Path(os.environ.get("DATA_DIR", BASE_DIR / "data"))
CSV_PATH = Path(os.environ.get("CSV_PATH", DATA_DIR / "convoy_scenario.csv"))
YAML_PATH = Path(os.environ.get("YAML_PATH", DATA_DIR / "subnetworks_over_time.yaml"))

EVENT_LOG_PATH = LOGS_DIR / f"event_log_{Config.num_defenders}D_{Config.num_attackers}A.csv"

print("\n" + "=" * 50)
print("PATHS")
print("=" * 50)
for name, path in (
    ("BASE_DIR", BASE_DIR),
    ("LOGS_DIR", LOGS_DIR),
    ("SCREENSHOT_DIR", SCREENSHOT_DIR),
    ("EVENT_LOG_PATH", EVENT_LOG_PATH),
    ("CHECKPOINT_DIR", CHECKPOINT_DIR),
    ("RL_LOG_DIR", RL_LOG_DIR),
    ("CSV_PATH", CSV_PATH),
    ("YAML_PATH", YAML_PATH),
):
    print(f"  {name:<18}: {path}")
print("=" * 50 + "\n")


# =============================================================================
# UTILITIES
# =============================================================================

def set_seed(seed: int = Config.seed) -> None:
    """Seed random number generators and enable deterministic PyTorch operations."""
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    torch.use_deterministic_algorithms(True)


def safe_get(info: Any, key: str, default: Any = "") -> Any:
    """Safely extract a key from a dict-like object."""
    return info.get(key, default) if isinstance(info, dict) else default


def resilience_color(score: float) -> str:
    """Return a color name based on resilience score."""
    if score >= 80:
        return "green"
    if score >= 50:
        return "darkorange"
    return "red"


# =============================================================================
# EPISODE STATE
# =============================================================================

@dataclass
class EpisodeState:
    """Tracks mutable state that previously leaked via globals."""
    physical_targets_reached: set[str] = field(default_factory=set)
    event_id: int = 0
    cyber_results_cache: dict[str, Any] = field(default_factory=dict)

    def reset(self) -> None:
        self.physical_targets_reached.clear()
        self.event_id = 0
        self.cyber_results_cache.clear()


# =============================================================================
# AGENT MAPPING
# =============================================================================

def setup_agent_mapping(physical: PhysicalLayer, cyber: CyberLayer) -> dict[str, int]:
    """Map cyber agents to physical vehicles and vice-versa."""
    mapping = physical.get_cyber_mapping(
        blue_agents=cyber.blue_agents,
        red_agents=cyber.red_agents,
    )

    attackers, green_nodes, defenders = physical.get_roles()
    cyber.attackers = [str(a) for a in attackers]
    cyber.defenders = [str(d) for d in defenders]
    cyber.green_nodes = [str(n) for n in green_nodes]

    cyber.set_agent_mapping(mapping=mapping)
    physical.set_agent_mapping({v: k for k, v in mapping.items()})

    cyber.physical_to_cyber_map = {v: k for k, v in mapping.items()}
    cyber.cyber_to_physical_map = mapping

    # Print clean summary
    print("\n" + "=" * 60)
    print("PHYSICAL-CYBER MAPPING")
    print("=" * 60)
    print(f"  Total agents mapped : {len(mapping)}")
    print(f"  Attackers (Red)     : {len(cyber.red_agents)} -> {cyber.red_agents}")
    print(f"  Defenders (Blue)    : {len(cyber.blue_agents)} -> {cyber.blue_agents}")
    print(f"  Green nodes         : {len(cyber.green_nodes)}")
    print("-" * 60)
    for agent, phys_id in sorted(mapping.items()):
        role = (
            "ATT" if agent in cyber.red_agents
            else "DEF" if agent in cyber.blue_agents
            else "GRN"
        )
        print(f"  {agent:<12} -> physical ID {phys_id:<3} ({role})")
    print("=" * 60)

    return mapping


# =============================================================================
# PROXIMITY & TARGETS
# =============================================================================

def build_proximity_map(
    physical: PhysicalLayer,
    cyber: CyberLayer,
    nodes: list[dict],
    frame: int = 0,
) -> dict[str, dict]:
    """Build a proximity map for all cyber agents."""
    proximity_map: dict[str, dict] = {}

    for agent in cyber.red_agents + cyber.blue_agents:
        phys_id = cyber.agent_vehicle_map.get(agent)
        if phys_id is None:
            continue

        try:
            agent_pos = physical.get_agent_position(nodes, phys_id)
        except Exception:
            agent_pos = None
        if agent_pos is None:
            continue

        try:
            reachable = physical.get_reachable_hosts(nodes, phys_id, Config.proximity_threshold)
        except Exception:
            reachable = []

        entry = {
            "position": agent_pos,
            "nearby_hosts": reachable,
            "distance_to_target": None,
            "target_host": None,
        }

        try:
            if "Red" in agent and agent in cyber.red_targets:
                target_blue = cyber.red_targets[agent]
                if target_blue in cyber.blue_agents:
                    target_host = cyber._get_blue_agent_host(target_blue)
                    entry["target_host"] = target_host
                    if target_host:
                        entry["distance_to_target"] = physical.get_distance_to_host(
                            nodes, phys_id, target_host
                        )

            elif "Blue" in agent and agent in cyber.blue_targets:
                target_red = cyber.blue_targets[agent]
                if target_red in cyber.red_agents:
                    target_host = cyber._get_red_agent_host(target_red)
                    entry["target_host"] = target_host
                    if target_host:
                        entry["distance_to_target"] = physical.get_distance_to_host(
                            nodes, phys_id, target_host
                        )
        except Exception as exc:
            if frame <= 5:
                print(f"[PROXIMITY DEBUG] {agent}: {exc}")

        proximity_map[agent] = entry

    return proximity_map


def check_physical_targets(
    physical: PhysicalLayer,
    cyber: CyberLayer,
    nodes: list[dict],
    proximity_map: dict,
    state: EpisodeState,
    frame: int = 0,
) -> None:
    """Check whether agents have physically reached their targets."""
    if frame < 10:
        return

    for agent in cyber.red_agents + cyber.blue_agents:
        if agent in state.physical_targets_reached:
            continue

        phys_id = cyber.agent_vehicle_map.get(agent)
        if phys_id is None:
            continue

        target_host = proximity_map.get(agent, {}).get("target_host")
        if not target_host:
            continue

        try:
            reached = physical.check_and_record_target_reach(
                nodes, phys_id, target_host, step=frame
            )
            if reached:
                print(
                    f"[PHYSICAL TARGET] {agent} (phys={phys_id}) "
                    f"REACHED {target_host} at frame={frame}!"
                )
                if hasattr(cyber, "comparator") and cyber.comparator:
                    cyber.comparator.record_physical(agent, frame)
                state.physical_targets_reached.add(agent)
        except Exception as exc:
            if frame <= 15 or frame % 500 == 0:
                print(f"[PHYSICAL TARGET ERROR] {agent}: {exc}")


# =============================================================================
# CYBER STEP
# =============================================================================

def run_cyber_step(
    cyber: CyberLayer,
    proximity_map: dict,
    screenshot_path: str = "",
) -> dict[str, Any]:
    """Execute one cyber step with error handling."""
    try:
        result = cyber.step_cyborg(
            screenshot_path=screenshot_path,
            proximity_map=proximity_map,
        )
        return result if isinstance(result, dict) else {}
    except Exception:
        print(f"[CYBER STEP ERROR] {traceback.format_exc()}")
        return {}


# =============================================================================
# RL AGENTS
# =============================================================================

def _agent_checkpoint_path(checkpoint_path: str | None, agent: str) -> Path | None:
    """Resolve the per-agent checkpoint file from a --checkpoint argument.

    Accepts either a checkpoint directory (each agent picks up its own
    ``{agent}_*.pt`` file) or a single file, in which case the agent name in
    the filename is swapped for this agent's. Without this, two Blue agents
    passed the same --checkpoint path would load identical weights.
    """
    if not checkpoint_path:
        return None

    cp = Path(checkpoint_path)
    if cp.is_dir():
        for name in (f"{agent}_final.pt", f"{agent}_best.pt"):
            candidate = cp / name
            if candidate.exists():
                return candidate
        matches = sorted(cp.glob(f"{agent}_*.pt"))
        return matches[0] if matches else None

    if not cp.exists():
        return None

    stem = cp.stem
    marker = stem.find("Blue_")
    if marker == -1:
        return cp
    end = marker + len("Blue_")
    while end < len(stem) and stem[end].isdigit():
        end += 1
    if stem[:end] == agent:
        return cp
    return cp.with_name(agent + stem[end:] + cp.suffix)


def setup_rl_agents(
    cyber: CyberLayer,
    checkpoint_path: str | None = None,
    epsilon: float = Config.epsilon,
    training: bool = True,
    self_play: bool = False,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.99995,
    blue_dueling: bool = True,
    red_dueling: bool = True,
    seed: int = 42,
) -> tuple[dict[str, Any], Any, bool]:
    """Instantiate Blue RL agents and optionally load checkpoints.

    When ``self_play`` is True, matching Red RL attacker agents are also
    created so both sides learn against each other. ``blue_dueling`` /
    ``red_dueling`` select Dueling DQN (True) vs plain DQN (False).
    """
    try:
        from obs_builder import OBS_DIM_BLUE, OBS_DIM_RED, ObsBuilder
        from rl_agent import BlueRLAgent, RedRLAgent
    except ImportError as exc:
        print(f"[RL] Cannot import RL modules: {exc}")
        return {}, None, False

    rl_agents: dict[str, Any] = {}
    for b in cyber.blue_agents:
        agent_seed = seed + sum(ord(c) for c in b)
        agent = BlueRLAgent(
            b,
            state_dim=OBS_DIM_BLUE,
            epsilon_start=epsilon,
            epsilon_end=epsilon_end,
            epsilon_decay=epsilon_decay,
            dueling=blue_dueling,
            seed=seed + sum(ord(c) for c in b),
        )
        resolved = _agent_checkpoint_path(checkpoint_path, b)
        if resolved is not None:
            try:
                agent.load(str(resolved), strict=False)
                print(f"[RL] {b}: checkpoint -> {resolved}")
            except Exception as exc:
                print(f"[RL] {b}: checkpoint load failed: {exc}")
        agent.epsilon = epsilon if training else 0.0
        target = cyber.blue_targets.get(b)
        if target:
            agent.set_target(target)
        rl_agents[b] = agent
        print(f"[RL] {b}: epsilon={agent.epsilon:.3f}, target={target}")

    obs_builder = ObsBuilder(cyber, max_hosts=10, max_steps=500)
    obs_builder.reset()

    cyber.blue_rl_agents = rl_agents
    cyber.use_rl_blue = True
    print(f"[RL] Connected {len(rl_agents)} RL agents to cyber_layer")

    if self_play:
        red_agents: dict[str, Any] = {}
        for r in cyber.red_agents:
            agent_seed = seed + sum(ord(c) for c in r)
            agent = RedRLAgent(
                r,
                state_dim=OBS_DIM_RED,
                epsilon_start=epsilon,
                epsilon_end=epsilon_end,
                epsilon_decay=epsilon_decay,
                dueling=red_dueling,
                seed=agent_seed,
            )
            resolved = _agent_checkpoint_path(checkpoint_path, r)
            if resolved is not None:
                try:
                    agent.load(str(resolved), strict=False)
                    print(f"[RL] {r}: checkpoint -> {resolved}")
                except Exception as exc:
                    print(f"[RL] {r}: checkpoint load failed: {exc}")
            agent.epsilon = epsilon if training else 0.0
            red_agents[r] = agent
            print(f"[RL] {r}: epsilon={agent.epsilon:.3f} (self-play attacker)")
        cyber.red_rl_agents = red_agents
        cyber.use_rl_red = True
        print(f"[RL] Self-play: {len(red_agents)} Red RL agents enabled")

    return rl_agents, obs_builder, True


# =============================================================================
# EPISODE RUNNER
# =============================================================================

def run_episode(
    physical: PhysicalLayer,
    cyber: CyberLayer,
    max_steps: int = Config.max_steps,
    frame_start: int = 0,
    rl_agents: dict[str, Any] | None = None,
    obs_builder: Any | None = None,
    training: bool = True,
    verbose: bool = False,
    save_screenshots: bool = False,
    screenshot_dir: Path = SCREENSHOT_DIR,
    record_steps: bool = False,
) -> dict[str, Any]:
    """Run a single episode (train/eval/sim)."""
    state = EpisodeState()
    state.reset()

    cyber.reset_episode()
    if obs_builder is not None:
        obs_builder.reset()

    physical._step_counter = 0
    physical.reset()
    physical.set_targets(cyber.red_targets, cyber.blue_targets)
    physical.set_cyber_layer(cyber)

    cyber._rl_mode = training and (rl_agents is not None)
    if rl_agents is not None:
        cyber.blue_rl_agents = rl_agents
        cyber.use_rl_blue = True

    stats = {
        "steps": 0,
        "blue_rewards": {b: 0.0 for b in cyber.blue_agents},
        "red_rewards": {r: 0.0 for r in cyber.red_agents},
        "blue_successes": {b: 0 for b in cyber.blue_agents},
        "red_successes": {r: 0 for r in cyber.red_agents},
        "compromised_hosts": [],
        "target_reaches": {},
        "cyber_results_cache": {},
    }

    for step in range(max_steps):
        frame = min(frame_start + step, len(physical.timestamps) - 1)

        try:
            nodes, _ = physical.get_state(frame)
        except Exception as exc:
            print(f"[PHYSICAL ERROR] {exc}")
            break
        if not nodes:
            break

        screenshot_path = ""
        if save_screenshots and step % Config.screenshot_interval == 0:
            screenshot_path = str(screenshot_dir / f"ep_frame_{frame:04d}.png")

        proximity_map = build_proximity_map(physical, cyber, nodes, frame=frame)

        # Suppress stdout during initial mapping
        if step == 0:
            with contextlib.redirect_stdout(io.StringIO()):
                cyber.map_physical_to_cyber([n["id"] for n in nodes])

        check_physical_targets(physical, cyber, nodes, proximity_map, state, frame=step)

        if step % Config.target_reassign_interval == 0:
            try:
                cyber.assign_targets_by_proximity(physical, nodes)
                physical.set_targets(cyber.red_targets, cyber.blue_targets)
            except Exception:
                pass

        if step % Config.cyber_step_interval == 0 or not state.cyber_results_cache:
            new_result = run_cyber_step(cyber, proximity_map, screenshot_path)
            if new_result:
                state.cyber_results_cache = new_result

        for agent, info in state.cyber_results_cache.items():
            reward = info.get("custom_reward", 0)
            success = info.get("obs_success", False)
            if "Blue" in agent:
                stats["blue_rewards"][agent] += reward
                if success:
                    stats["blue_successes"][agent] += 1
            elif "Red" in agent:
                stats["red_rewards"][agent] += reward
                if success:
                    stats["red_successes"][agent] += 1

        stats["compromised_hosts"].append(list(cyber.compromised_nodes))
        stats["steps"] = step + 1
        stats["cyber_results_cache"] = state.cyber_results_cache

        if record_steps:
            for agent, info in state.cyber_results_cache.items():
                if "Blue" in agent:
                    rl = cyber.blue_rl_agents.get(agent)
                    obs_fn = obs_builder.blue_obs if obs_builder else None
                    is_blue = True
                elif "Red" in agent:
                    rl = (
                        cyber.red_rl_agents.get(agent)
                        if getattr(cyber, "use_rl_red", False)
                        else None
                    )
                    obs_fn = obs_builder.red_obs if obs_builder else None
                    is_blue = False
                else:
                    continue
                step_record = {
                    "episode": 0,
                    "step": step + 1,
                    "agent": agent,
                    "action": info.get("action_name", "Sleep"),
                    "reward": info.get("custom_reward", 0.0),
                    "cumulative_reward": info.get("cumulative_reward", 0.0),
                }
                if rl is not None and obs_fn is not None:
                    state_vec = obs_fn(agent)
                    qv = rl.get_q_values(state_vec) if state_vec is not None else None
                    step_record["loss"] = rl._last_loss
                    step_record["epsilon"] = rl.epsilon
                    if qv:
                        step_record["raw_q"] = qv["raw_q"]
                        # Keep the legacy per-key fields populated for Blue so
                        # the existing plots keep working unchanged.
                        if is_blue:
                            step_record["q_sleep"] = qv["raw_q"].get("Sleep")
                            step_record["q_monitor"] = qv["raw_q"].get("Monitor")
                            step_record["q_analyse"] = qv["raw_q"].get("Analyse")
                    step_record["buffer_size"] = len(rl.replay_buffer)
                    step_record["learn_steps"] = rl.learn_steps
                stats.setdefault("step_records", []).append(step_record)

        # Self-play: once every attacker is eliminated the defenders have
        # nothing to do, so end the episode instead of idling ~90% of the
        # step budget (which biased the policy toward Sleep).
        if getattr(cyber, "use_rl_red", False):
            active_reds = [
                r for r in cyber.red_agents if r not in cyber._eliminated_reds
            ]
            if not active_reds:
                stats["early_stop"] = True
                stats["steps"] = step + 1
                state.cyber_results_cache = {}
                break

        if verbose and step % Config.cyber_step_interval == 0:
            total_blue = sum(stats["blue_rewards"].values())
            total_red = sum(stats["red_rewards"].values())
            print(
                f"[Step {step}] Blue={total_blue:.2f} Red={total_red:.2f} "
                f"Comp={len(cyber.compromised_nodes)}"
            )

    if verbose:
        print("\n" + "=" * 70)
        print("EPISODE COMPLETE")
        print("=" * 70)
        cyber.print_target_summary()
        physical.print_target_summary()
        if hasattr(cyber, "comparator") and cyber.comparator:
            cyber.comparator.print_comparison()

    return stats


# =============================================================================
# TRAINING MODE
# =============================================================================

def train_mode(args: argparse.Namespace) -> list[dict]:
    """Headless training mode."""
    print("\n" + "=" * 70)
    print("TRAINING MODE")
    print("=" * 70)

    set_seed(args.seed)

    if args.record:
        Path(STEP_RECORD_LOG).parent.mkdir(exist_ok=True)
        with open(STEP_RECORD_LOG, "w") as _fh:
            pass

    physical = PhysicalLayer(
        str(CSV_PATH), str(YAML_PATH),
        num_attackers=args.attackers,
        num_defenders=args.defenders,
        seed=args.seed,
    )
    cyber = CyberLayer(
        num_defenders=args.defenders,
        num_attackers=args.attackers,
        use_rl_blue=True,
        seed=args.seed,
    )

    setup_agent_mapping(physical, cyber)

    checkpoint_path = args.checkpoint if args.checkpoint else None
    rl_agents, obs_builder, _ = setup_rl_agents(
        cyber,
        checkpoint_path=checkpoint_path,
        epsilon=args.epsilon,
        training=True,
        self_play=getattr(args, "rl_red", False),
        epsilon_end=getattr(args, "epsilon_end", 0.05),
        epsilon_decay=getattr(args, "epsilon_decay", 0.99995),
        blue_dueling=getattr(args, "blue_arch", "d3qn") == "d3qn",
        red_dueling=getattr(args, "red_arch", "d3qn") == "d3qn",
        seed=args.seed,
    )

    all_stats: list[dict] = []
    episode_incremental: list[dict] = []
    _ep_agg: dict[int, dict] = {}
    best_blue_reward = -float("inf")

    for episode in range(args.episodes):
        print(f"\n{'=' * 70}")
        print(f"EPISODE {episode + 1}/{args.episodes}")
        print(f"{'=' * 70}")

        frame_start = random.randint(
            0, max(0, len(physical.timestamps) - args.steps)
        )

        stats = run_episode(
            physical,
            cyber,
            max_steps=args.steps,
            frame_start=frame_start,
            rl_agents=rl_agents,
            obs_builder=obs_builder,
            training=True,
            verbose=args.verbose,
            save_screenshots=False,
            record_steps=args.record,
        )
        if args.record and "step_records" in stats:
            recs = stats["step_records"]
            if not getattr(args, "no_step_data", False):
                with open(STEP_RECORD_LOG, "a") as fh:
                    for rec in recs:
                        rec["episode"] = episode + 1
                        fh.write(json.dumps(rec, default=str) + "\n")
            # Aggregate the per-step records into a small per-episode summary so
            # the heavy records need never be persisted (lite recording).
            import collections
            actions = [r["action"] for r in recs]
            losses = [r.get("loss") for r in recs if r.get("loss") is not None]
            _ep_agg[episode + 1] = {
                "action_dist": dict(collections.Counter(actions)),
                "avg_loss": float(np.mean(losses)) if losses else 0.0,
                "epsilon": recs[-1].get("epsilon", args.epsilon),
                "buffer_size": recs[-1].get("buffer_size", 0),
                "learn_steps": recs[-1].get("learn_steps", 0),
            }
            stats.pop("step_records")

        stats["attack_rate"] = cyber.attack_success / max(1, cyber.attack_attempts)
        stats["defense_rate"] = cyber.defense_success / max(1, cyber.defense_attempts)
        for r in cyber.red_agents:
            stats[f"red_{r}_rate"] = cyber.red_success[r] / max(1, cyber.red_attempts[r])
        for b in cyber.blue_agents:
            stats[f"blue_{b}_rate"] = cyber.blue_success[b] / max(1, cyber.blue_attempts[b])
        all_stats.append(stats)

        if args.record:
            ep_summary = {
                "episode": episode + 1,
                "total_blue": sum(stats["blue_rewards"].values()),
                "total_red": sum(stats["red_rewards"].values()),
                "steps": stats["steps"],
                "attack_rate": round(stats.get("attack_rate", 0.0), 4),
                "defense_rate": round(stats.get("defense_rate", 0.0), 4),
            }
            for r in cyber.red_agents:
                ep_summary[f"red_{r}_rate"] = round(stats.get(f"red_{r}_rate", 0.0), 4)
                ep_summary[f"{r}_reward"] = stats["red_rewards"][r]
                ep_summary[f"{r}_successes"] = stats.get("red_successes", {}).get(r, 0)
            for b in cyber.blue_agents:
                ep_summary[f"blue_{b}_rate"] = round(stats.get(f"blue_{b}_rate", 0.0), 4)
                ep_summary[f"{b}_reward"] = stats["blue_rewards"][b]
                ep_summary[f"{b}_successes"] = stats.get("blue_successes", {}).get(b, 0)
            episode_incremental.append(ep_summary)
            with open(EPISODE_SUMMARY_FILE, "w") as fh:
                json.dump(
                    {
                        "config": {
                            "episodes": len(episode_incremental),
                            "max_steps": args.steps,
                            "seed": args.seed,
                            "mode": "train",
                            "incremental": True,
                            "epsilon_start": args.epsilon,
                        },
                        "episodes": episode_incremental,
                    },
                    fh,
                    default=str,
                )

        if (episode + 1) % args.save_every == 0 and rl_agents:
            for b in cyber.blue_agents:
                if b in rl_agents:
                    path = CHECKPOINT_DIR / f"{b}_ep{episode + 1}.pt"
                    rl_agents[b].save(str(path))
                    print(f"[CHECKPOINT] Saved {b} -> {path}")
            for r in cyber.red_agents:
                if r in getattr(cyber, "red_rl_agents", {}):
                    path = CHECKPOINT_DIR / f"{r}_ep{episode + 1}.pt"
                    cyber.red_rl_agents[r].save(str(path))
                    print(f"[CHECKPOINT] Saved {r} -> {path}")

        total_blue = sum(stats["blue_rewards"].values())
        if total_blue > best_blue_reward:
            best_blue_reward = total_blue
            for b in cyber.blue_agents:
                if b in rl_agents:
                    path = CHECKPOINT_DIR / f"{b}_best.pt"
                    rl_agents[b].save(str(path))
            print(f"[BEST] New best Blue reward: {best_blue_reward:.2f}")

        total_red = sum(stats["red_rewards"].values())
        print(f"\nEpisode {episode + 1} Summary:")
        print(f"  Steps: {stats['steps']}")
        print(f"  Total Blue Reward: {total_blue:.2f}")
        print(f"  Total Red Reward : {total_red:.2f}")
        for b in cyber.blue_agents:
            print(
                f"  {b}: reward={stats['blue_rewards'][b]:.2f}, "
                f"successes={stats['blue_successes'][b]}"
            )
        for r in cyber.red_agents:
            print(
                f"  {r}: reward={stats['red_rewards'][r]:.2f}, "
                f"successes={stats['red_successes'][r]}"
            )

    if rl_agents:
        for b in cyber.blue_agents:
            if b in rl_agents:
                path = CHECKPOINT_DIR / f"{b}_final.pt"
                rl_agents[b].save(str(path))
        for r in cyber.red_agents:
            if r in getattr(cyber, "red_rl_agents", {}):
                path = CHECKPOINT_DIR / f"{r}_final.pt"
                cyber.red_rl_agents[r].save(str(path))
        print(f"\n[RL] Final checkpoints saved to {CHECKPOINT_DIR}")

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    avg_blue = np.mean([sum(s["blue_rewards"].values()) for s in all_stats])
    avg_red = np.mean([sum(s["red_rewards"].values()) for s in all_stats])
    print(f"Average Blue Reward: {avg_blue:.2f}")
    print(f"Average Red Reward : {avg_red:.2f}")
    print(f"Best Blue Reward   : {best_blue_reward:.2f}")

    if args.record:
        lite = getattr(args, "no_step_data", False)
        all_step_records = []
        if not lite and Path(STEP_RECORD_LOG).exists():
            with open(STEP_RECORD_LOG) as fh:
                all_step_records = [json.loads(line) for line in fh if line.strip()]

        episode_summaries = []
        for ep_idx, stats in enumerate(all_stats):
            blue_agents = list(stats["blue_rewards"].keys())
            summary = {
                "episode": ep_idx + 1,
                "total_blue": sum(stats["blue_rewards"].values()),
                "total_red": sum(stats["red_rewards"].values()),
                "steps": stats["steps"],
                "attack_rate": round(stats.get("attack_rate", 0.0), 4),
                "defense_rate": round(stats.get("defense_rate", 0.0), 4),
            }
            for r in cyber.red_agents:
                summary[f"red_{r}_rate"] = round(stats.get(f"red_{r}_rate", 0.0), 4)
                summary[f"{r}_reward"] = stats["red_rewards"][r]
            for b in cyber.blue_agents:
                summary[f"blue_{b}_rate"] = round(stats.get(f"blue_{b}_rate", 0.0), 4)
            for b in blue_agents:
                summary[f"{b}_reward"] = stats["blue_rewards"][b]
            if blue_agents and all_step_records:
                ep_records = [r for r in all_step_records if r["episode"] == ep_idx + 1]
                if ep_records:
                    actions = [r["action"] for r in ep_records]
                    import collections
                    summary["action_dist"] = dict(collections.Counter(actions))
                    losses = [r["loss"] for r in ep_records if r.get("loss") is not None]
                    summary["avg_loss"] = float(np.mean(losses)) if losses else 0.0
                    summary["epsilon"] = ep_records[-1].get("epsilon", args.epsilon)
                    summary["buffer_size"] = ep_records[-1].get("buffer_size", 0)
                    summary["learn_steps"] = ep_records[-1].get("learn_steps", 0)
            elif blue_agents and (ep_idx + 1) in _ep_agg:
                summary.update(_ep_agg[ep_idx + 1])
            episode_summaries.append(summary)

        recording = {
            "config": {
                "episodes": args.episodes,
                "steps_per_episode": args.steps,
                "seed": args.seed,
                "lite": lite,
                "blue_arch": getattr(args, "blue_arch", "d3qn"),
                "red_arch": getattr(args, "red_arch", "d3qn"),
            },
            "episodes": episode_summaries,
            "step_data": all_step_records,
        }

        record_path = Path(OUT_DIR) / "training_data.json"
        with open(record_path, "w") as f:
            json.dump(recording, f, indent=2, default=str)
        if lite:
            print(f"\n[RECORD] Lite per-episode data saved to {record_path}")
            print(f"  {len(episode_summaries)} episodes (no per-step records)")
        else:
            print(f"\n[RECORD] Per-step data saved to {record_path}")
            print(f"  {len(all_step_records)} step records across {len(all_stats)} episodes")
            print(f"  Run: python plot_training.py --plot training_data.json")

    return all_stats


# =============================================================================
# EVALUATION MODE
# =============================================================================

def eval_mode(args: argparse.Namespace) -> list[dict]:
    """Evaluation mode."""
    print("\n" + "=" * 70)
    print("EVALUATION MODE")
    print("=" * 70)

    seed=args.seed + 1000,

    physical = PhysicalLayer(
        str(CSV_PATH), str(YAML_PATH),
        num_attackers=args.attackers,
        num_defenders=args.defenders,
        seed=args.seed + 1000,
    )
    cyber = CyberLayer(
        num_defenders=args.defenders,
        num_attackers=args.attackers,
        use_rl_blue=True,
        seed=args.seed + 1000,
    )

    setup_agent_mapping(physical, cyber)

    rl_agents, obs_builder, _ = setup_rl_agents(
        cyber,
        checkpoint_path=args.checkpoint,
        epsilon=0.0,
        training=False,
        blue_dueling=getattr(args, "blue_arch", "d3qn") == "d3qn",
        red_dueling=getattr(args, "red_arch", "d3qn") == "d3qn",
        seed=args.seed + 1000,
    )

    all_stats: list[dict] = []
    for episode in range(args.episodes):
        print(f"\n{'=' * 70}")
        print(f"EVAL EPISODE {episode + 1}/{args.episodes}")
        print(f"{'=' * 70}")

        frame_start = random.randint(
            0, max(0, len(physical.timestamps) - args.steps)
        )

        stats = run_episode(
            physical,
            cyber,
            max_steps=args.steps,
            frame_start=frame_start,
            rl_agents=rl_agents,
            obs_builder=obs_builder,
            training=False,
            verbose=True,
            save_screenshots=args.save_screenshots,
        )
        all_stats.append(stats)

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    avg_blue = np.mean([sum(s["blue_rewards"].values()) for s in all_stats])
    avg_red = np.mean([sum(s["red_rewards"].values()) for s in all_stats])
    avg_steps = np.mean([s["steps"] for s in all_stats])
    print(f"Average Steps      : {avg_steps:.1f}")
    print(f"Average Blue Reward: {avg_blue:.2f}")
    print(f"Average Red Reward : {avg_red:.2f}")

    return all_stats


# =============================================================================
# SIMULATION MODE — VISUALIZATION
# =============================================================================

LEGEND_HANDLES = [
    mpatches.Patch(color="red", label="Attacker"),
    mpatches.Patch(color="blue", label="Defender"),
    mpatches.Patch(color="green", label="Green Node"),
    mpatches.Patch(color="orange", label="Affected"),
    mpatches.Patch(color="darkred", label="Compromised"),
    # mpatches.Patch(color="black", label="DoS"),
    # mpatches.Patch(color="brown", label="Blackhole"),
    mpatches.Patch(color="purple", label="Sybil"),
]


def _init_axes(ax: matplotlib.axes.Axes, x_min: float, x_max: float, y_min: float, y_max: float) -> None:
    """Configure axis limits and grid."""
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, linestyle="--", alpha=0.4)


def _compute_affected_nodes(neighbors: dict, attackers: list) -> set[str]:
    """BFS to find nodes within 3 hops of any attacker."""
    attacker_set = {str(a) for a in attackers}
    norm_neighbors = {
        str(k): [str(v) for v in vals] for k, vals in neighbors.items()
    }

    visited = set(attacker_set)
    frontier = set(attacker_set)

    for _ in range(3):
        new_frontier = set()
        for node_id in frontier:
            for nb in norm_neighbors.get(node_id, []):
                if nb not in visited:
                    visited.add(nb)
                    new_frontier.add(nb)
        frontier = new_frontier
        if not frontier:
            break

    return visited - attacker_set


def _draw_nodes(
    ax: matplotlib.axes.Axes,
    nodes: list[dict],
    physical: PhysicalLayer,
    cyber: CyberLayer,
    proximity_map: dict,
    affected: set[str],
    compromised: set[str],
    dos_nodes: set[str],
    blackhole_nodes: set[str],
    attackers: list,
    defenders: list,
    green_nodes: list,
) -> None:
    """Render all nodes on the axes."""
    for node in nodes:
        vid = node["id"]
        x, y = node["x"], node["y"]
        ntype = node.get("type", "real")

        if vid in attackers:
            color, size, zorder = "red", 80, 5
        elif ntype == "sybil":
            color, size, zorder = "purple", 50, 4
        elif vid in defenders:
            color, size, zorder = "blue", 80, 5
        elif str(vid) in compromised:
            color, size, zorder = "darkred", 80, 4
        elif str(vid) in dos_nodes:
            color, size, zorder = "black", 80, 4
        elif str(vid) in blackhole_nodes:
            color, size, zorder = "brown", 80, 4
        elif vid in affected:
            color, size, zorder = "orange", 80, 3
        elif vid in green_nodes:
            color, size, zorder = "green", 70, 2
        else:
            color, size, zorder = "gray", 50, 1

        ax.scatter(
            x, y, c=color, s=size,
            edgecolors="black", linewidths=0.7, zorder=zorder,
        )
        ax.text(
            x, y - 0.0018, str(vid),
            fontsize=6.5, ha="center", va="top", zorder=6,
        )

        # Agent labels & target lines
        for agent in cyber.red_agents + cyber.blue_agents:
            phys_id = cyber.agent_vehicle_map.get(agent)
            if phys_id != vid:
                continue

            if "Red" in agent:
                target_agent = cyber.red_targets.get(agent)
            else:
                target_agent = cyber.blue_targets.get(agent)

            target_host = proximity_map.get(agent, {}).get("target_host")

            if target_agent:
                display_text = f"{agent}\n->{target_agent}"
                if target_host:
                    try:
                        target_phys = cyber.get_physical_for_host(target_host)
                        if target_phys is not None:
                            target_pos = physical.get_agent_position(nodes, target_phys)
                            if target_pos:
                                ax.plot(
                                    [x, target_pos[0]], [y, target_pos[1]],
                                    "y--", alpha=0.3, lw=0.5, zorder=1,
                                )
                    except Exception:
                        pass

                dist = proximity_map.get(agent, {}).get("distance_to_target")
                if dist is not None:
                    display_text += f"\n({dist:.3f})"

                ax.text(
                    x, y + 0.003, display_text,
                    fontsize=5, ha="center", color="yellow", fontweight="bold",
                )

        if node.get("beacon"):
            ax.text(
                x, y + 0.002, "!",
                fontsize=9, ha="center", color="red", fontweight="bold", zorder=7,
            )


def _draw_attack_edges(
    ax: matplotlib.axes.Axes,
    nodes: list[dict],
    attackers: list,
    neighbors: dict,
) -> None:
    """Draw dashed red lines from attackers to their neighbors."""
    for atk_id in attackers:
        a_node = next((n for n in nodes if n["id"] == atk_id), None)
        if not a_node:
            continue
        for nb_id in neighbors.get(atk_id, []):
            nb = next((n for n in nodes if n["id"] == nb_id), None)
            if nb:
                ax.plot(
                    [a_node["x"], nb["x"]], [a_node["y"], nb["y"]],
                    "r--", alpha=0.25, lw=0.8, zorder=1,
                )


def _build_dashboard(
    cyber: CyberLayer,
    physical: PhysicalLayer,
    nodes: list[dict],
    frame: int,
    red_infos: dict[str, Any],
    blue_infos: dict[str, Any],
    proximity_map: dict,
    affected: set[str],
    resilience: float,
    def_rate: float,
    mode_tag: str,
    current_time: Any = None,
) -> str:
    """Assemble the right-hand dashboard text."""
    lines = [
        "============================",
        " SIMULATION STATUS",
        "============================",
        f" Mode        : {mode_tag}",
        f" Time        : {current_time if current_time is not None else 'N/A'}",
        f" Frame       : {frame} Step: {cyber.step_count}",
        "----------------------------",
        " NETWORK",
        f" Attackers   : {len(physical.get_roles()[0])}",
        f" Defenders   : {len(physical.get_roles()[2])}",
        f" Green Nodes : {len(physical.get_roles()[1])}",
        f" Sybil Nodes : {sum(1 for n in nodes if n.get('type') == 'sybil')}",
        f" Affected    : {len(affected)}",
        "----------------------------",
    ]

    # for r, info in red_infos.items():
    #     lines.extend([
    #         f" RED {r}",
    #         f" Action      : {safe_get(info, 'action_name', '—')}",
    #         f" Type        : {safe_get(info, 'mapped_attack', '—')}",
    #         f" Target      : {cyber.red_targets.get(r, 'N/A')}",
    #         f" Reward (step): {safe_get(info, 'custom_reward', 0.0):+.2f}",
    #         f" Reward (cum) : {safe_get(info, 'cumulative_reward', 0.0):+.2f}",
    #         "----------------------------",
    #     ])

    # for b, info in blue_infos.items():
    #     lines.extend([
    #         f" {b} Act  : {safe_get(info, 'action_name', '—')}",
    #         f" {b} Tgt  : {cyber.blue_targets.get(b, 'N/A')}",
    #         f" {b} Rwd  : {safe_get(info, 'custom_reward', 0.0):+.2f} "
    #         f"(cum {safe_get(info, 'cumulative_reward', 0.0):+.2f})",
    #     ])

    lines.extend([
        f" Def Rate    : {def_rate:.3f}",
        "----------------------------",
        " CYBER STATE",
        f" Compromised : {len(cyber.compromised_nodes)}",
        f" Recovered   : {len(cyber.recovered_nodes)}",
        f" Detected    : {len(cyber.detected_attackers)}",
        "============================",
        f" Resilience  : {resilience:.0f}/100",
    ])

    return "\n".join(lines)


def _write_event_row(
    writer: csv.writer,
    file_handle,
    state: EpisodeState,
    cyber: CyberLayer,
    frame: int,
    red_infos: dict,
    blue_infos: dict,
    proximity_map: dict,
    resilience: float,
    atk_rate: float,
    def_rate: float,
    blue_def_rates: dict[str, float],
    screenshot_path: str,
) -> None:
    """Append a single row to the event log CSV."""
    state.event_id += 1
    row = [
        state.event_id,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        frame,
        cyber.step_count,
        len(cyber.red_agents),
        len(cyber.blue_agents),
    ]

    for r in cyber.red_agents:
        info = red_infos.get(r, {})
        row.extend([
            r,
            safe_get(info, "action_name", "—"),
            safe_get(info, "mapped_attack", "—"),
            safe_get(info, "physical_attack_type", "—"),
            round(safe_get(info, "reward", 0.0), 4),
            round(safe_get(info, "custom_reward", 0.0), 4),
            round(safe_get(info, "cumulative_reward", 0.0), 4),
            safe_get(info, "proximity_blocked", False),
            cyber.red_targets.get(r, "N/A"),
        ])

    for b in cyber.blue_agents:
        info = blue_infos.get(b, {})
        target_host = safe_get(proximity_map.get(b, {}), "target_host", "N/A")
        row.extend([
            b,
            safe_get(info, "action_name", "—"),
            round(safe_get(info, "reward", 0.0), 4),
            round(safe_get(info, "custom_reward", 0.0), 4),
            round(safe_get(info, "cumulative_reward", 0.0), 4),
            safe_get(info, "proximity_blocked", False),
            cyber.blue_targets.get(b, "N/A"),
            target_host,
        ])

    row.extend([
        str(list(getattr(cyber, "affected_nodes", set()))),
        str(list(cyber.compromised_nodes)),
        str(list(cyber.dos_nodes)),
        str(list(cyber.recovered_nodes)),
        str(list(cyber.detected_attackers)),
        resilience,
        atk_rate,
        def_rate,
    ])

    for b in cyber.blue_agents:
        row.append(blue_def_rates.get(b, 0.0))

    row.append(screenshot_path)
    writer.writerow(row)

    if not file_handle.closed:
        file_handle.flush()


def _print_reward_summary(
    frame: int,
    cyber: CyberLayer,
    red_infos: dict[str, Any],
    blue_infos: dict[str, Any],
    proximity_map: dict,
) -> None:
    """Print a formatted reward summary to stdout."""
    print("\n" + "=" * 50)
    print("CYBORG REWARDS")
    print("=" * 50)
    print(f"Frame           : {frame}")
    print(f"Simulation Step : {cyber.step_count}")
    print("-" * 50)

    for r, info in red_infos.items():
        print(f"RED {r}")
        print(f"  Action      : {safe_get(info, 'action_name', '—')}")
        print(f"  Target Blue : {cyber.red_targets.get(r, 'N/A')}")
        print(f"  Target Host : {proximity_map.get(r, {}).get('target_host', 'N/A')}")
        print(f"  Custom Rwd  : {safe_get(info, 'custom_reward', 0.0):.3f}")
        print("-" * 50)

    for b, info in blue_infos.items():
        print(f"BLUE {b}")
        print(f"  Action      : {safe_get(info, 'action_name', '—')}")
        print(f"  Target Red  : {cyber.blue_targets.get(b, 'N/A')}")
        print(f"  Target Host : {proximity_map.get(b, {}).get('target_host', 'N/A')}")
        print(f"  Custom Rwd  : {safe_get(info, 'custom_reward', 0.0):.3f}")
        print("-" * 50)

    print(f"Attack Success  : {cyber.attack_success}")
    print(f"Defense Success : {cyber.defense_success}")
    print("=" * 50 + "\n")


def sim_mode(args: argparse.Namespace) -> None:
    """Animated simulation mode with Matplotlib."""
    for backend in ("Qt5Agg", "TkAgg", "macosx"):
        try:
            matplotlib.use(backend)
            print(f"[main] Using {backend} backend")
            break
        except ImportError:
            continue

    print("\n" + "=" * 70)
    print("SIMULATION MODE (Visualization)")
    print("=" * 70)

    set_seed(args.seed)

    physical = PhysicalLayer(
        str(CSV_PATH), str(YAML_PATH),
        num_attackers=args.attackers,
        num_defenders=args.defenders,
    )
    cyber = CyberLayer(
        num_defenders=args.defenders,
        num_attackers=args.attackers,
        use_rl_blue=not args.no_rl,
    )

    setup_agent_mapping(physical, cyber)

    print("\n" + "=" * 60)
    print("ASSIGNING TARGETS BASED ON PHYSICAL PROXIMITY")
    print("=" * 60)
    initial_nodes, _ = physical.get_state(0)
    try:
        cyber.assign_targets_by_proximity(physical, initial_nodes)
        physical.set_targets(cyber.red_targets, cyber.blue_targets)
        print("[main] Targets assigned by proximity")
    except AttributeError:
        print("[main] assign_targets_by_proximity not available")
        physical.set_targets(cyber.red_targets, cyber.blue_targets)

    print("\n=== AGENT-BASED TARGET VERIFICATION ===")
    for b in cyber.blue_agents:
        target = cyber.blue_targets.get(b)
        ok = target and target in cyber.red_agents
        print(f"[AGENT TARGET] {b} -> hunts {target}" if ok else f"[AGENT TARGET WARNING] {b} -> {target}")
    for r in cyber.red_agents:
        target = cyber.red_targets.get(r)
        ok = target and target in cyber.blue_agents
        print(f"[AGENT TARGET] {r} -> targets {target}" if ok else f"[AGENT TARGET WARNING] {r} -> {target}")
    print("=" * 60 + "\n")

    rl_agents, obs_builder, rl_loaded = None, None, False
    if not args.no_rl:
        cp = args.checkpoint
        if cp and Path(cp).exists():
            rl_agents, obs_builder, rl_loaded = setup_rl_agents(
                cyber, checkpoint_path=cp, epsilon=0.15, training=False,
                blue_dueling=getattr(args, "blue_arch", "d3qn") == "d3qn",
                red_dueling=getattr(args, "red_arch", "d3qn") == "d3qn",
            )
        else:
            default_cp = RL_LOG_DIR / "blue_final.pt"
            if default_cp.exists():
                rl_agents, obs_builder, rl_loaded = setup_rl_agents(
                    cyber, checkpoint_path=str(default_cp), epsilon=0.15, training=False,
                    blue_dueling=getattr(args, "blue_arch", "d3qn") == "d3qn",
                    red_dueling=getattr(args, "red_arch", "d3qn") == "d3qn",
                )

        if not rl_loaded:
            print("[RL] No checkpoint found, creating fresh RL agents...")
            rl_agents, obs_builder, rl_loaded = setup_rl_agents(
                cyber, checkpoint_path=None, epsilon=1.0, training=True,
                blue_dueling=getattr(args, "blue_arch", "d3qn") == "d3qn",
                red_dueling=getattr(args, "red_arch", "d3qn") == "d3qn",
            )

    print("\n" + "=" * 60)
    print("Resetting cyber state")
    print("=" * 60)
    cyber.reset_episode()
    if obs_builder is not None:
        obs_builder.reset()
    print(f"[main] Cyber state reset. step_count={cyber.step_count}")
    print("=" * 60 + "\n")

    print("\n" + "=" * 60)
    print("Testing manual cyber step")
    print("=" * 60)
    try:
        test_result = cyber.step_cyborg()
        print(f"[TEST] Result keys: {list(test_result.keys())}")
        for agent in cyber.agents:
            info = test_result.get(agent, {})
            print(f"[TEST] {agent} action: {safe_get(info, 'action_name', 'N/A')}")
        print(f"[TEST] Attack : {cyber.attack_success}/{cyber.attack_attempts}")
        print(f"[TEST] Defense: {cyber.defense_success}/{cyber.defense_attempts}")
    except Exception as exc:
        print(f"[TEST ERROR] {type(exc).__name__}: {exc}")
        traceback.print_exc()
    print("=" * 60 + "\n")

    event_log_f = open(EVENT_LOG_PATH, "w", newline="")
    event_writer = csv.writer(event_log_f)

    header = ["event_id", "wall_time", "frame", "step", "num_attackers", "num_defenders"]
    for r in cyber.red_agents:
        header.extend([
            f"{r.lower()}_id", f"{r.lower()}_cyber_action",
            f"{r.lower()}_mapped_attack", f"{r.lower()}_physical_action",
            f"{r.lower()}_cyborg_reward", f"{r.lower()}_custom_reward",
            f"{r.lower()}_cumulative_custom_reward",
            f"{r.lower()}_proximity_blocked",
            f"{r.lower()}_target_blue",
        ])
    for b in cyber.blue_agents:
        header.extend([
            f"{b.lower()}_id", f"{b.lower()}_cyber_action",
            f"{b.lower()}_cyborg_reward", f"{b.lower()}_custom_reward",
            f"{b.lower()}_cumulative_custom_reward",
            f"{b.lower()}_proximity_blocked",
            f"{b.lower()}_target_red",
            f"{b.lower()}_target_red_host",
        ])
    header.extend([
        "affected_nodes", "compromised_nodes", "dos_nodes", "recovered_nodes",
        "detected_attackers", "resilience_score", "attack_rate", "defense_rate",
    ])
    for b in cyber.blue_agents:
        header.append(f"defense_rate_{b.lower()}")
    header.append("screenshot_path")
    event_writer.writerow(header)

    def _close_log() -> None:
        try:
            if not event_log_f.closed:
                event_log_f.flush()
            event_log_f.close()
            print(f"\n[OK] Event log : {EVENT_LOG_PATH}")
            print(f"[OK] Screenshots: {SCREENSHOT_DIR}")
        except Exception:
            pass

    atexit.register(_close_log)

    ENABLE_CYBORG = True
    ENABLE_SYBIL = True
    ENABLE_FAKE_DATA = True
    ENABLE_CENSORSHIP = True
    ENABLE_EFFECT = True
    SAVE_SCREENSHOTS = args.save_screenshots

    fig, ax = plt.subplots(figsize=(18, 10))
    fig.subplots_adjust(left=0.04, right=0.67, top=0.93, bottom=0.05)

    x_min = physical.df["x"].min() - 0.01
    x_max = physical.df["x"].max() + 0.01
    y_min = physical.df["y"].min() - 0.01
    y_max = physical.df["y"].max() + 0.01

    state = EpisodeState()
    attackers, green_nodes, defenders = physical.get_roles()

    def init() -> list:
        _init_axes(ax, x_min, x_max, y_min, y_max)
        return []

    def update(frame: int) -> list:
        try:
            ax.cla()
        except Exception as exc:
            print(f"[UPDATE ERROR] Cannot clear axes: {exc}")
            return []

        _init_axes(ax, x_min, x_max, y_min, y_max)

        if frame >= len(physical.timestamps):
            print(f"[INFO] Frame {frame} exceeds available timestamps. Ending animation.")
            plt.close(fig)
            return []

        try:
            nodes, current_time = physical.get_state(frame)
        except Exception as exc:
            print(f"physical.get_state error: {exc}")
            return []
        if not nodes:
            print(f"[WARNING] Frame {frame}: No nodes returned")
            return []

        screenshot_path = ""
        if SAVE_SCREENSHOTS and frame % Config.screenshot_interval == 0:
            screenshot_path = str(SCREENSHOT_DIR / f"frame_{frame:04d}.png")

        proximity_map = build_proximity_map(physical, cyber, nodes, frame=frame)

        if ENABLE_CYBORG:
            if frame % Config.cyber_step_interval == 0 or not state.cyber_results_cache:
                new_result = run_cyber_step(cyber, proximity_map, screenshot_path)
                if new_result:
                    state.cyber_results_cache = new_result

        check_physical_targets(physical, cyber, nodes, proximity_map, state, frame=frame)

        if frame % Config.target_reassign_interval == 0:
            try:
                cyber.assign_targets_by_proximity(physical, nodes)
                physical.set_targets(cyber.red_targets, cyber.blue_targets)
            except Exception:
                pass

        if ENABLE_SYBIL and attackers:
            for atk in attackers:
                nodes = cyber.apply_sybil_attack(list(nodes), [atk])

        if ENABLE_FAKE_DATA:
            nodes = cyber.inject_fake_beacons(nodes)

        try:
            neighbors = physical.compute_neighbors(nodes)
        except Exception:
            neighbors = {}
        if ENABLE_CENSORSHIP:
            neighbors = cyber.apply_censorship(neighbors, nodes)

        affected: set[str] = set()
        if ENABLE_EFFECT and attackers:
            affected = _compute_affected_nodes(neighbors, attackers)
            sybil_ids = {str(n["id"]) for n in nodes if n.get("type") == "sybil"}
            affected -= sybil_ids

        comp_str = {str(n) for n in cyber.compromised_nodes}
        dos_str = {str(n) for n in cyber.dos_nodes}
        black_str = {str(n) for n in cyber.blackhole_nodes}

        _draw_nodes(
            ax, nodes, physical, cyber, proximity_map,
            affected, comp_str, dos_str, black_str,
            attackers, defenders, green_nodes,
        )
        _draw_attack_edges(ax, nodes, attackers, neighbors)

        ax.legend(handles=LEGEND_HANDLES, loc="lower left", fontsize=8, framealpha=0.9, ncol=2)

        cr = state.cyber_results_cache
        red_infos = {r: cr.get(r, {}) for r in cyber.red_agents}
        blue_infos = {b: cr.get(b, {}) for b in cyber.blue_agents}

        if frame % Config.cyber_step_interval == 0:
            _print_reward_summary(frame, cyber, red_infos, blue_infos, proximity_map)

        sybil_count = sum(1 for n in nodes if n.get("type") == "sybil")
        resilience = max(
            0, 100 - (len(cyber.compromised_nodes) + len(cyber.dos_nodes) + len(cyber.blackhole_nodes)) * 5
        )
        res_col = resilience_color(resilience)
        atk_rate = cyber.attack_success / max(1, cyber.attack_attempts)
        def_rate = cyber.defense_success / max(1, cyber.defense_attempts)

        blue_def_rates = {}
        for b in cyber.blue_agents:
            attempts = cyber.blue_attempts.get(b, 0)
            blue_def_rates[b] = cyber.blue_success.get(b, 0) / attempts if attempts else 0.0

        mode_tag = "RL Policy" if rl_loaded else "Heuristic FSM"

        dashboard = _build_dashboard(
            cyber, physical, nodes, frame, red_infos, blue_infos,
            proximity_map, affected, resilience, def_rate, mode_tag,
            current_time=current_time,
        )
        ax.text(
            0.765, 0.99,
            dashboard,
            transform=ax.transAxes,
            fontsize=8,
            verticalalignment="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.93, edgecolor="gray"),
        )

        ax.set_title(
            f"Battlefield + CybORG | Frame {frame} | Resilience: {resilience:.0f}/100",
            fontsize=13, fontweight="bold", color=res_col,
        )

        if SAVE_SCREENSHOTS and frame % Config.screenshot_interval == 0 and screenshot_path:
            try:
                fig.savefig(screenshot_path, dpi=80, bbox_inches=None)
            except Exception as exc:
                print(f"screenshot error: {exc}")

        try:
            _write_event_row(
                event_writer, event_log_f, state, cyber, frame,
                red_infos, blue_infos, proximity_map,
                resilience, atk_rate, def_rate, blue_def_rates,
                screenshot_path,
            )
        except Exception as exc:
            print(f"event log write error: {exc}")

        return []

    _animation = FuncAnimation(
        fig,
        update,
        frames=min(len(physical.timestamps), Config.animation_max_frames),
        init_func=init,
        interval=Config.animation_interval_ms,
        repeat=False,
    )

    if args.verbose:
        print(f"[DEBUG] Matplotlib backend: {matplotlib.get_backend()}")
        print(f"[DEBUG] Starting animation with {len(physical.timestamps)} frames...")
        print(f"[DEBUG] Agents: {len(cyber.red_agents)} attackers, {len(cyber.blue_agents)} defenders")
        print("[DEBUG] Close the figure window to exit.")

    plt.show()

    print("\n" + "=" * 70)
    print("SIMULATION COMPLETE")
    print("=" * 70)
    print("\n--- CYBER LAYER TARGETS ---")
    try:
        cyber.print_target_summary()
    except Exception as exc:
        print(f"Error: {exc}")
    print("\n--- PHYSICAL LAYER TARGETS ---")
    try:
        physical.print_target_summary()
    except Exception as exc:
        print(f"Error: {exc}")
    print("\n--- ASSIGNED TARGETS ---")
    print(f"Red targets  : {cyber.red_targets}")
    print(f"Blue targets : {cyber.blue_targets}")
    print("=" * 70 + "\n")


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="VANET + CybORG Integrated Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --mode sim                                    # Animated simulation
  %(prog)s --mode train --episodes 100 --defenders 2     # Train Blue RL agents
  %(prog)s --mode eval --checkpoint checkpoints/Blue_1_best.pt  # Evaluate
        """,
    )

    parser.add_argument("--mode", choices=["sim", "train", "eval", "tune"], default="sim", help="Execution mode")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes (train/eval)")
    parser.add_argument("--steps", type=int, default=Config.max_steps, help="Max steps per episode")
    parser.add_argument("--defenders", type=int, default=Config.num_defenders, help="Blue defenders")
    parser.add_argument("--attackers", type=int, default=Config.num_attackers, help="Red attackers")
    parser.add_argument("--seed", type=int, default=Config.seed, help="Random seed")
    parser.add_argument("--checkpoint", type=str, default=None, help="RL checkpoint path")
    parser.add_argument("--save-every", type=int, default=Config.save_every, help="Checkpoint frequency")
    parser.add_argument("--epsilon", type=float, default=Config.epsilon, help="RL exploration epsilon (start)")
    parser.add_argument("--epsilon-end", type=float, default=0.05, help="RL exploration epsilon floor")
    parser.add_argument("--epsilon-decay", type=float, default=0.99995, help="RL epsilon decay per learn step")
    parser.add_argument("--outdir", type=str, default=None, help="Output directory for records/checkpoints (default: env OUT_DIR or repo base)")
    parser.add_argument("--no-rl", action="store_true", help="Disable RL, use heuristic FSM")
    parser.add_argument("--rl-red", action="store_true", help="Adversarial self-play: make Red an RL learner too")
    parser.add_argument("--blue-arch", choices=["d3qn", "dqn"], default="d3qn", help="Blue network: d3qn (dueling) or dqn (single-stream)")
    parser.add_argument("--red-arch", choices=["d3qn", "dqn"], default="d3qn", help="Red network: d3qn (dueling) or dqn (single-stream)")
    parser.add_argument("--save-screenshots", action="store_true", help="Save frame screenshots")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--diagnostic", action="store_true", help="Enable detailed agent decision tracing")
    parser.add_argument("--record", action="store_true", help="Record per-step metrics for plotting")
    parser.add_argument("--no-step-data", action="store_true",
                        help="Lite recording: keep per-episode summaries but omit per-step records (small files)")

    args = parser.parse_args()

    if args.outdir:
        global OUT_DIR, LOGS_DIR, SCREENSHOT_DIR, CHECKPOINT_DIR, RL_LOG_DIR
        global STEP_RECORD_LOG, EPISODE_SUMMARY_FILE, EVENT_LOG_PATH
        od = Path(args.outdir)
        od.mkdir(parents=True, exist_ok=True)
        OUT_DIR = od
        LOGS_DIR = od / "Logs"
        SCREENSHOT_DIR = LOGS_DIR / "screenshots"
        CHECKPOINT_DIR = od / "checkpoints"
        RL_LOG_DIR = od / "rl_logs"
        STEP_RECORD_LOG = od / "training_step_records.jsonl"
        EPISODE_SUMMARY_FILE = od / "training_episodes.json"
        EVENT_LOG_PATH = LOGS_DIR / f"event_log_{args.defenders}D_{args.attackers}A.csv"
        for _p in (LOGS_DIR, SCREENSHOT_DIR, CHECKPOINT_DIR, RL_LOG_DIR):
            _p.mkdir(parents=True, exist_ok=True)
        print(f"[OUT] Redirected all outputs to {OUT_DIR}")

    # Propagate diagnostic flag to all modules
    if args.diagnostic:
        import attack_fsm
        import cyber_layer as _cyber_mod
        import reward_calculator as _reward_mod
        import obs_builder as _obs_mod
        attack_fsm.DIAGNOSTIC = True
        _cyber_mod.DIAGNOSTIC = True
        _reward_mod.DIAGNOSTIC = True
        _obs_mod.DIAGNOSTIC = True

    if args.mode == "train":
        train_mode(args)
    elif args.mode == "eval":
        eval_mode(args)
    elif args.mode == "tune":
        from reward_tuner import RewardTuner
        tuner = RewardTuner(
            episodes=args.episodes,
            steps_per_episode=args.steps,
            output_dir="tuning_results",
        )
        tuner.run_all()
    else:
        sim_mode(args)


if __name__ == "__main__":
    main()
