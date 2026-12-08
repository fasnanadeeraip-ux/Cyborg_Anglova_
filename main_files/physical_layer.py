"""physical_layer.py — Physical VANET simulation layer."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

# =============================================================================
# Constants
# =============================================================================

HOST_TO_PHYSICAL_DEFAULT: dict[str, int] = {
    "User0": 1,
    "User1": 2,
    "User2": 3,
    "User3": 4,
    "User4": 5,
    "Enterprise0": 6,
    "Enterprise1": 7,
    "Enterprise2": 8,
    "Defender": 9,
    "Op_Server0": 10,
    "Op_Host0": 11,
    "Op_Host1": 12,
    "Op_Host2": 13,
}

PHYSICAL_TO_HOST_DEFAULT: dict[int, str] = {
    v: k for k, v in HOST_TO_PHYSICAL_DEFAULT.items()
}

SYBIL_VELOCITY_DECAY = 0.8
SYBIL_POSITION_GAIN = 0.05
SYBIL_SPAWN_JITTER = 0.02
NEIGHBOR_THRESHOLD_MIN = 0.03
NEIGHBOR_THRESHOLD_MAX = 1.0
NEIGHBOR_THRESHOLD_GROWTH = 1.5
NEIGHBOR_THRESHOLD_SHRINK = 0.98
PROXIMITY_DEFAULT = 0.08


# =============================================================================
# Helpers
# =============================================================================

def _euclidean_distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Return Euclidean distance between two 2-D points."""
    return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))


def _is_cyber_agent_name(target: str | None) -> bool:
    """Return True if target looks like a cyber agent name (Blue_1, Red_2, etc.)."""
    if target is None:
        return False
    return target.startswith("Blue_") or target.startswith("Red_")


# =============================================================================
# Physical Layer
# =============================================================================

class PhysicalLayer:
    """Manages VANET node positions, roles, proximity, and Sybil nodes."""

    def __init__(
        self,
        csv_path: str | Path,
        yaml_path: str | Path,
        threshold: float = NEIGHBOR_THRESHOLD_MIN,
        sybil_per_attacker: int = 2,
        num_attackers: int = 1,
        num_defenders: int = 1,
        verbose: bool = False,
    ) -> None:
        self._rng = random.Random(42)
        self._verbose = verbose

        self.df = pd.read_csv(csv_path)
        self.df["t"] = pd.to_datetime(self.df["t"])

        with open(yaml_path) as fh:
            self.subnetworks = yaml.safe_load(fh)

        self.timestamps = sorted(self.df["t"].unique())

        self.base_threshold = threshold
        self.threshold = threshold
        self.sybil_per_attacker = sybil_per_attacker
        self.max_total_sybil = 4

        self.num_attackers = num_attackers
        self.num_defenders = num_defenders

        self.all_nodes = sorted(self.df["vehicle_id"].unique())
        self.attackers, self.green, self.defenders = self._assign_roles()
        self._attackers_set: set[int] = set(self.attackers)

        self.sybil_nodes: dict[int, list[dict[str, Any]]] = {}

        # --- Target tracking ---
        self.red_target_tracking: dict[str, dict[str, Any]] = {}
        self.blue_target_tracking: dict[str, dict[str, Any]] = {}
        self._step_counter = 0
        self._reached_this_episode: set[str] = set()

        # --- Mappings ---
        self.host_to_physical = HOST_TO_PHYSICAL_DEFAULT.copy()
        self.physical_to_host = PHYSICAL_TO_HOST_DEFAULT.copy()
        self.physical_to_cyber_agent: dict[int, str] = {}

        # --- Cyber layer reference (for dynamic target resolution) ---
        self._cyber_layer: Any | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def set_cyber_layer(self, cyber_layer: Any) -> None:
        """Set reference to cyber layer for dynamic target resolution."""
        self._cyber_layer = cyber_layer

    def reset(self) -> None:
        """Reset for a new episode."""
        self._step_counter = 0
        self._reached_this_episode.clear()
        self.red_target_tracking.clear()
        self.blue_target_tracking.clear()
        self.sybil_nodes.clear()

    # ------------------------------------------------------------------
    # Role assignment
    # ------------------------------------------------------------------

    def _assign_roles(self) -> tuple[list[int], list[int], list[int]]:
        nodes = self.all_nodes.copy()
        if self.num_attackers + self.num_defenders > len(nodes):
            raise ValueError(
                f"Requested {self.num_attackers} attackers + {self.num_defenders} "
                f"defenders = {self.num_attackers + self.num_defenders} agents but "
                f"only {len(nodes)} Anglova vehicle nodes exist. Reduce the agent "
                f"counts (D + A <= {len(nodes)})."
            )
        self._rng.shuffle(nodes)

        attackers = nodes[: self.num_attackers]
        defenders = nodes[self.num_attackers : self.num_attackers + self.num_defenders]
        green = nodes[self.num_attackers + self.num_defenders :]
        return attackers, green, defenders

    def get_roles(self) -> tuple[list[int], list[int], list[int]]:
        return self.attackers, self.green, self.defenders

    # ------------------------------------------------------------------
    # Agent mapping
    # ------------------------------------------------------------------

    def set_agent_mapping(self, mapping: dict[int, str]) -> None:
        """Map physical vehicle IDs to cyber agent names."""
        self.physical_to_cyber_agent = mapping
        if self._verbose:
            print(f"[PhysicalLayer] Agent mapping set: {mapping}")

    def get_cyber_mapping(
        self, blue_agents: list[str], red_agents: list[str]
    ) -> dict[str, int]:
        """Generate mapping from cyber agent names to physical vehicle IDs."""
        attackers, green_nodes, defenders = self.get_roles()
        mapping: dict[str, int] = {}

        for i, g in enumerate(green_nodes):
            mapping[f"Green_{i + 1}"] = int(g)

        for i, b in enumerate(defenders):
            if i < len(blue_agents):
                mapping[blue_agents[i]] = int(b)

        for i, r in enumerate(attackers):
            if i < len(red_agents):
                mapping[red_agents[i]] = int(r)

        return mapping

    def get_cyber_agent_for_physical(self, physical_id: int) -> str | None:
        return self.physical_to_cyber_agent.get(physical_id)

    # ------------------------------------------------------------------
    # Host mapping
    # ------------------------------------------------------------------

    def get_host_for_physical(self, physical_id: int) -> str | None:
        return self.physical_to_host.get(physical_id)

    def get_physical_for_host(self, host_name: str) -> int | None:
        return self.host_to_physical.get(host_name)

    def get_all_hosts(self) -> list[str]:
        return list(self.host_to_physical.keys())

    def set_host_mapping(self, mapping: dict[str, int]) -> None:
        self.host_to_physical = mapping
        self.physical_to_host = {v: k for k, v in mapping.items()}

    # ------------------------------------------------------------------
    # Position / proximity
    # ------------------------------------------------------------------

    def get_agent_position(
        self, nodes: list[dict[str, Any]], agent_id: int
    ) -> tuple[float, float] | None:
        for node in nodes:
            if node["id"] == agent_id:
                return (float(node["x"]), float(node["y"]))
        return None

    def get_host_position(
        self, nodes: list[dict[str, Any]], host_name: str
    ) -> tuple[float, float] | None:
        phys_id = self.get_physical_for_host(host_name)
        if phys_id is None:
            return None
        return self.get_agent_position(nodes, phys_id)

    def check_proximity(
        self,
        nodes: list[dict[str, Any]],
        agent_id: int,
        target_host: str,
        proximity_threshold: float = PROXIMITY_DEFAULT,
    ) -> bool:
        agent_pos = self.get_agent_position(nodes, agent_id)
        target_pos = self.get_host_position(nodes, target_host)
        if agent_pos is None or target_pos is None:
            return False
        return _euclidean_distance(agent_pos, target_pos) <= proximity_threshold

    def get_distance_to_host(
        self, nodes: list[dict[str, Any]], agent_id: int, target_host: str
    ) -> float:
        agent_pos = self.get_agent_position(nodes, agent_id)
        target_pos = self.get_host_position(nodes, target_host)
        if agent_pos is None or target_pos is None:
            return float("inf")
        return _euclidean_distance(agent_pos, target_pos)

    def get_reachable_hosts(
        self,
        nodes: list[dict[str, Any]],
        agent_id: int,
        proximity_threshold: float = PROXIMITY_DEFAULT,
    ) -> list[str]:
        return [
            host
            for host in self.get_all_hosts()
            if self.check_proximity(nodes, agent_id, host, proximity_threshold)
        ]

    def get_nearest_host(
        self,
        nodes: list[dict[str, Any]],
        agent_id: int,
        host_filter: list[str] | None = None,
    ) -> tuple[str | None, float]:
        agent_pos = self.get_agent_position(nodes, agent_id)
        if agent_pos is None:
            return None, float("inf")

        candidates = host_filter if host_filter else self.get_all_hosts()
        nearest: str | None = None
        min_dist = float("inf")

        for host in candidates:
            target_pos = self.get_host_position(nodes, host)
            if target_pos is None:
                continue
            dist = _euclidean_distance(agent_pos, target_pos)
            if dist < min_dist:
                min_dist = dist
                nearest = host

        return nearest, min_dist

    # ------------------------------------------------------------------
    # Target resolution
    # ------------------------------------------------------------------

    def _resolve_target_to_host(
        self, target: str | None, target_type: str = "red"
    ) -> str | None:
        """Resolve a target (agent name or host name) to a host name.

        If target is an agent name (e.g. 'Red_1'), ask the cyber layer for its
        current host.  If it's already a host name, return as-is.
        """
        if target is None:
            return None

        # Already a known host name
        if target in self.host_to_physical:
            return target

        # Try cyber layer dynamic resolution
        if self._cyber_layer is not None:
            try:
                if target_type == "red" and target.startswith("Red_"):
                    host = self._cyber_layer._get_red_agent_host(target)
                    if host:
                        return host
                elif target_type == "blue" and target.startswith("Blue_"):
                    host = self._cyber_layer._get_blue_agent_host(target)
                    if host:
                        return host
            except Exception as exc:
                if self._step_counter <= 10:
                    print(f"[PhysicalLayer] Error resolving {target}: {exc}")

        # Fallback: if it looks like a host name but isn't in our map, return None
        if isinstance(target, str) and (
            "_" in target or "Host" in target or "Server" in target
        ):
            return target if target in self.host_to_physical else None

        return None

    # ------------------------------------------------------------------
    # Target tracking
    # ------------------------------------------------------------------

    def set_targets(
        self,
        red_targets: dict[str, str | None] | None = None,
        blue_targets: dict[str, str | None] | None = None,
    ) -> None:
        """Store targets for agents. Targets may be agent names or host names."""
        if red_targets:
            for agent, target in red_targets.items():
                self.red_target_tracking[agent] = {
                    "target": target,
                    "target_type": "agent" if _is_cyber_agent_name(target) else "host",
                    "reached_at_step": None,
                }
        if blue_targets:
            for agent, target in blue_targets.items():
                self.blue_target_tracking[agent] = {
                    "target": target,
                    "target_type": "agent" if _is_cyber_agent_name(target) else "host",
                    "reached_at_step": None,
                }

    def record_target_reached(self, agent_id: str, step: int | None = None) -> None:
        """Record that an agent reached its target (once per episode)."""
        if step is None:
            step = self._step_counter

        # Already reached this episode — debounce
        if agent_id in self._reached_this_episode:
            return

        for tracking in (self.red_target_tracking, self.blue_target_tracking):
            if agent_id in tracking and tracking[agent_id]["reached_at_step"] is None:
                tracking[agent_id]["reached_at_step"] = step
                self._reached_this_episode.add(agent_id)
                if self._verbose:
                    print(f"[PHYSICAL TARGET] {agent_id} reached target at step {step}!")
                return

    def _lookup_target_data(
        self, cyber_agent: str | int, physical_id: int
    ) -> tuple[dict[str, Any] | None, str | int]:
        """Find target tracking entry for an agent, trying cyber name then physical ID."""
        for agent_key in (cyber_agent, physical_id):
            for tracking in (self.red_target_tracking, self.blue_target_tracking):
                if agent_key in tracking:
                    return tracking[agent_key], agent_key
        return None, cyber_agent

    def check_and_record_target_reach(
        self,
        nodes: list[dict[str, Any]],
        physical_id: int,
        target_host: str | None = None,
        step: int | None = None,
    ) -> bool:
        """Check whether a physical vehicle has reached its target."""
        if step is None:
            step = self._step_counter

        cyber_agent = self.get_cyber_agent_for_physical(physical_id) or physical_id

        # Explicit host target provided by caller
        if target_host:
            if self.check_proximity(nodes, physical_id, target_host):
                self.record_target_reached(str(cyber_agent), step)
                return True
            return False

        # Look up assigned target
        target_data, _ = self._lookup_target_data(cyber_agent, physical_id)
        if target_data is None:
            return False

        target = target_data["target"]
        if target_data.get("target_type") == "agent":
            is_red = target.startswith("Red_") if target else False
            resolved = self._resolve_target_to_host(
                target, target_type="red" if is_red else "blue"
            )
            if resolved is None:
                return False
            target = resolved

        if target_data["reached_at_step"] is None:
            if self.check_proximity(nodes, physical_id, target):
                self.record_target_reached(str(cyber_agent), step)
                return True

        return target_data["reached_at_step"] is not None

    def print_target_summary(self) -> None:
        """Print a formatted table of target reach status."""
        print("\n" + "=" * 70)
        print("      PHYSICAL LAYER — TARGET REACH SUMMARY")
        print("=" * 70)

        self._print_target_table("RED AGENTS (Attackers)", self.red_target_tracking)
        self._print_target_table("BLUE AGENTS (Defenders)", self.blue_target_tracking)

        total_red = len(self.red_target_tracking)
        reached_red = sum(
            1 for d in self.red_target_tracking.values() if d["reached_at_step"] is not None
        )
        total_blue = len(self.blue_target_tracking)
        reached_blue = sum(
            1 for d in self.blue_target_tracking.values() if d["reached_at_step"] is not None
        )

        print("\n" + "-" * 70)
        print(
            f"  SUMMARY: Red {reached_red}/{total_red} reached | "
            f"Blue {reached_blue}/{total_blue} reached"
        )
        print("=" * 70 + "\n")

    def _print_target_table(
        self, title: str, tracking: dict[str, dict[str, Any]]
    ) -> None:
        print(f"\n  {title}:")
        print("  " + "-" * 66)
        print(
            f"  {'Agent':<12} {'Target':<20} {'Type':<12} {'Reached At':<20} {'Status':<12}"
        )
        print("  " + "-" * 66)
        for agent, data in tracking.items():
            target = data["target"]
            target_type = data.get("target_type", "host")
            reached = data["reached_at_step"]
            if reached is not None:
                status = "OK REACHED"
                time_str = f"Step {reached}"
            else:
                status = "X NOT REACHED"
                time_str = "N/A"
            print(
                f"  {agent:<12} {target:<20} {target_type:<12} "
                f"{time_str:<20} {status:<12}"
            )

    # ------------------------------------------------------------------
    # State generation
    # ------------------------------------------------------------------

    def get_state(
        self, frame: int
    ) -> tuple[list[dict[str, Any]], pd.Timestamp | None]:
        """Return all nodes (real + sybil) at a given frame."""
        if frame < 0 or frame >= len(self.timestamps):
            print(
                f"[PhysicalLayer] Frame {frame} out of bounds "
                f"(0-{len(self.timestamps) - 1})"
            )
            return [], None

        current_time = self.timestamps[frame]
        df_t = self.df[self.df["t"] == current_time]

        nodes = self._build_real_nodes(df_t)
        nodes = self._inject_sybil_nodes(nodes)
        self._step_counter += 1

        return nodes, current_time

    def _build_real_nodes(self, df_t: pd.DataFrame) -> list[dict[str, Any]]:
        """Create node dicts from the CSV data frame."""
        return [
            {
                "id": int(row["vehicle_id"]),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "type": "real",
            }
            for _, row in df_t.iterrows()
        ]

    def _inject_sybil_nodes(
        self, nodes: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Add Sybil nodes near each attacker, updating their physics."""
        sybil_nodes: list[dict[str, Any]] = []
        for node in nodes:
            if node["id"] not in self._attackers_set:
                continue

            attacker_id = node["id"]
            if attacker_id not in self.sybil_nodes:
                self._spawn_sybil_nodes(attacker_id)

            for fake in self.sybil_nodes[attacker_id]:
                self._update_sybil_physics(fake, node)
                sybil_nodes.append(
                    {
                        "id": fake["id"],
                        "x": float(fake["x"]),
                        "y": float(fake["y"]),
                        "type": "sybil",
                        "parent": attacker_id,
                    }
                )

        return nodes + sybil_nodes

    def _spawn_sybil_nodes(self, attacker_id: int) -> None:
        """Create initial Sybil nodes for an attacker."""
        self.sybil_nodes[attacker_id] = []
        for i in range(self.sybil_per_attacker):
            if len(self.sybil_nodes[attacker_id]) >= self.max_total_sybil:
                break
            fake_id = f"{attacker_id}_sybil_{i}"
            self.sybil_nodes[attacker_id].append(
                {
                    "id": fake_id,
                    "x": 0.0,
                    "y": 0.0,
                    "vx": 0.0,
                    "vy": 0.0,
                }
            )

    def _update_sybil_physics(
        self, fake: dict[str, Any], parent_node: dict[str, Any]
    ) -> None:
        """Move a Sybil node toward its parent with spring-like damping."""
        dx = parent_node["x"] - fake["x"]
        dy = parent_node["y"] - fake["y"]

        fake["vx"] = SYBIL_VELOCITY_DECAY * fake["vx"] + SYBIL_POSITION_GAIN * dx
        fake["vy"] = SYBIL_VELOCITY_DECAY * fake["vy"] + SYBIL_POSITION_GAIN * dy

        fake["x"] += fake["vx"] + self._rng.uniform(-SYBIL_SPAWN_JITTER, SYBIL_SPAWN_JITTER)
        fake["y"] += fake["vy"] + self._rng.uniform(-SYBIL_SPAWN_JITTER, SYBIL_SPAWN_JITTER)

    # ------------------------------------------------------------------
    # Neighbor graph
    # ------------------------------------------------------------------

    def compute_neighbors(
        self, nodes: list[dict[str, Any]]
    ) -> dict[int | str, list[int | str]]:
        """Build an adjacency list based on Euclidean distance threshold."""
        neighbors: dict[int | str, list[int | str]] = {n["id"]: [] for n in nodes}

        if len(nodes) < 2:
            return neighbors

        coords = np.array([[n["x"], n["y"]] for n in nodes], dtype=float)
        n = len(nodes)

        for i in range(n):
            for j in range(i + 1, n):
                dist = _euclidean_distance(
                    (coords[i, 0], coords[i, 1]), (coords[j, 0], coords[j, 1])
                )
                if dist < self.threshold:
                    neighbors[nodes[i]["id"]].append(nodes[j]["id"])
                    neighbors[nodes[j]["id"]].append(nodes[i]["id"])

        total_links = sum(len(v) for v in neighbors.values())

        if total_links == 0:
            self.threshold = min(
                self.threshold * NEIGHBOR_THRESHOLD_GROWTH, NEIGHBOR_THRESHOLD_MAX
            )
            if self._verbose:
                print(f"No neighbors -> increasing threshold to {self.threshold:.3f}")
        else:
            self.threshold = max(
                self.base_threshold, self.threshold * NEIGHBOR_THRESHOLD_SHRINK
            )

        return neighbors