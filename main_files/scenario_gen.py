"""Build per-combo scenario YAMLs for the D:A sweep.

The base Scenario2_MultiAgent.yaml has a perfectly regular layout:
  * Blue blocks are 152 lines each (Blue_1 .. Blue_16)
  * Red blocks are 34 lines each (Red_1 .. Red_4)
  * after line 2569 (1-indexed) come Green + Hosts/Subnets (kept intact)

We trim blues to N and reds to M. When M > 4 we clone the Red_4 block
and give each extra attacker its own foothold host / session name so the
immune sid-0 foothold machinery works for every attacker.
"""
from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BASE_SCENARIO = BASE_DIR / "scenarios" / "Scenario2_MultiAgent.yaml"
OUT_DIR = BASE_DIR / "scenarios"

BLUE_BLOCK = 152
RED_BLOCK = 34
MAX_BLUE = 16
MAX_RED = 16
RED_1_0 = 16 * BLUE_BLOCK + 1          # 0-indexed start of "  Red_1:"
GREEN_0 = RED_1_0 + 4 * RED_BLOCK      # 0-indexed start of "  Green:"

RED_FOOTHOLD_HOSTS = [
    "Enterprise0", "Enterprise1", "Enterprise2", "Op_Host0",
    "Op_Host1", "Op_Host2", "User0", "User1", "User2",
    "User3", "User4", "Op_Server0",
]


def build_scenario(num_defenders: int, num_attackers: int) -> list[str]:
    """Return the scenario lines for the requested D:A composition."""
    n = int(num_defenders)
    m = int(num_attackers)
    if not 1 <= n <= MAX_BLUE:
        raise ValueError(f"num_defenders must be 1..{MAX_BLUE}")
    if not 1 <= m <= MAX_RED:
        raise ValueError(f"num_attackers must be 1..{MAX_RED}")

    lines = BASE_SCENARIO.read_text().splitlines()

    # Header + blue blocks (Blue_1 .. Blue_n) + trim rest of blues.
    out = lines[0: n * BLUE_BLOCK + 1]

    # All red blocks present in the base file (1..4).
    base_reds = lines[RED_1_0: GREEN_0]

    # Keep the first m red blocks; for m>4 we need to clone extra reds.
    if m <= 4:
        out += base_reds[: m * RED_BLOCK]
    else:
        out += base_reds
        for i in range(5, m + 1):
            host = RED_FOOTHOLD_HOSTS[(i - 1) % len(RED_FOOTHOLD_HOSTS)]
            blk = list(base_reds[:RED_BLOCK])          # clone of the Red_1 shape
            blk[0] = f"  Red_{i}:"
            blk[29] = f"    - hostname: {host}"
            blk[30] = f"      name: RedPhish_{i}"
            assert blk[33] == "    wrappers: []", blk[33]
            out += blk

    # Green + Hosts + Subnets tail untouched.
    out += lines[GREEN_0:]

    return out


def write_scenario(num_defenders: int, num_attackers: int, out_dir: Path | None = None):
    """Write the generated scenario to scenarios/Sweep_D{N}_A{M}.yaml."""
    out = build_scenario(num_defenders, num_attackers)
    dst = (out_dir or OUT_DIR) / f"Sweep_D{num_defenders}_A{num_attackers}.yaml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n")
    return dst


def main() -> None:
    if len(sys.argv) >= 3:
        d, a = int(sys.argv[1]), int(sys.argv[2])
    else:
        d, a = 1, 1
    dst = write_scenario(d, a)
    print(f"wrote {dst} ({d} defenders, {a} attackers)")
    # quick structural sanity: count agent keys
    from collections import Counter
    c = Counter()
    for ln in dst.read_text().splitlines():
        if ln.startswith("  ") and ln.endswith(":") and not ln.startswith("    "):
            c[ln.strip().rstrip(":")] += 1
    blues = [k for k in c if k.startswith("Blue_")]
    reds = [k for k in c if k.startswith("Red_")]
    print(f"  agent keys -> blue: {len(blues)}, red: {len(reds)}")


if __name__ == "__main__":
    main()