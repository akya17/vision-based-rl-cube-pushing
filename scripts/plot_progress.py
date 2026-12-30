#!/usr/bin/env python3
"""Plot learning curves from one or more run folders (needs matplotlib: ``pip install matplotlib``).

    python scripts/plot_progress.py runs/ppo_a runs/ppo_b --out ppo.png
    python scripts/plot_progress.py runs/sac_a --columns episode_return eval_success_rate critic_loss
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

DEFAULT_COLUMNS = ["episode_return", "episode_success", "eval_success_rate", "eval_return"]


def read(path: Path) -> list[dict]:
    with open(path / "progress.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--columns", nargs="+", default=DEFAULT_COLUMNS)
    p.add_argument("--out", type=Path, default=Path("progress.png"))
    args = p.parse_args()
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("this script needs matplotlib: pip install matplotlib")
        return 1
    fig, axes = plt.subplots(len(args.columns), 1, figsize=(8, 2.6 * len(args.columns)), sharex=True, squeeze=False)
    for run in args.runs:
        rows = read(run)
        for ax, col in zip(axes[:, 0], args.columns):
            pts = [(float(r["env_steps"]), float(r[col])) for r in rows if r.get(col) not in (None, "")]
            pts = [(x, y) for x, y in pts if math.isfinite(y)]
            if pts:
                ax.plot(*zip(*pts), label=run.name, marker="." if "eval" in col else None)
            ax.set_ylabel(col)
    axes[-1, 0].set_xlabel("environment steps")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
