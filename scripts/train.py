#!/usr/bin/env python3
"""Train PPO or SAC on the push task.

    python scripts/train.py --algo ppo                               # configs/ppo.yaml -> runs/ppo_<time>/
    python scripts/train.py --algo sac --name sac_seed1 --seed 1
    python scripts/train.py --algo ppo --config configs/my_ppo.yaml --set total_steps=200000 num_envs=4
    python scripts/train.py --algo sac --set total_steps=20000 learning_starts=1000   # a quick smoke run

``--set key=value`` overrides fields of the algorithm config (values are parsed as YAML).
The run folder contains config.json, progress.csv, summary.json and LeRobot checkpoint directories
checkpoints/{best,last,<step>}/ (pretrained_model/ + training_state/).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from panda_rl.config import load_algo_config  # noqa: E402
from panda_rl.paths import RUNS_DIR  # noqa: E402


def parse_overrides(items: list[str]) -> dict:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", required=True, choices=("ppo", "sac"))
    p.add_argument("--config", type=Path, default=None, help="YAML config (default: configs/<algo>.yaml)")
    p.add_argument("--name", default=None, help="run name (default: <algo>_<date>_<time>)")
    p.add_argument("--out", type=Path, default=RUNS_DIR, help="parent folder of the run folder")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config fields")
    p.add_argument("--threads", type=int, default=1,
                   help="PyTorch CPU threads (default 1: fastest for these small networks, and it avoids "
                        "contention with the environment processes)")
    args = p.parse_args()
    import torch

    torch.set_num_threads(max(1, args.threads))

    overrides = parse_overrides(args.set)
    if args.seed is not None:
        overrides["seed"] = args.seed
    cfg = load_algo_config(args.algo, args.config, overrides)
    run_dir = args.out / (args.name or f"{args.algo}_{time.strftime('%Y%m%d_%H%M%S')}")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"{run_dir} exists and is not empty; choose another --name")
    print(f"training {args.algo.upper()} -> {run_dir}")
    if args.algo == "ppo":
        from panda_rl.ppo.train import train_ppo as train
    else:
        from panda_rl.sac.train import train_sac as train
    summary = train(cfg, run_dir)
    print(f"done: {summary.get('env_steps')} environment steps, best evaluation success rate "
          f"{summary.get('best_eval_success_rate')}, checkpoints in {run_dir / 'checkpoints'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
