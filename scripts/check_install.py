#!/usr/bin/env python3
"""Check the installation: versions, LeRobot, robot model, environment speed, PyTorch and (optionally) rendering.

    python scripts/check_install.py
    python scripts/check_install.py --render     # also try the off-screen renderer (needs OpenGL)
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()
    ok = True
    print(f"Python      {platform.python_version()} ({platform.system()} {platform.machine()})")
    if sys.version_info < (3, 12):
        print("  ERROR: Python >= 3.12 is required (LeRobot 0.7)")
        return 1
    import panda_rl  # noqa: F401  (first: chooses the off-screen rendering backend on headless Linux)
    import gymnasium
    import mujoco
    import numpy as np
    import torch
    import yaml

    print(f"MuJoCo      {mujoco.__version__}")
    from panda_rl.device import DEFAULT_DEVICE

    print(f"PyTorch     {torch.__version__} (CUDA available: {torch.cuda.is_available()}, "
          f"CPU threads: {torch.get_num_threads()}; training and inference run on: {DEFAULT_DEVICE})")
    print(f"Gymnasium   {gymnasium.__version__}")
    print(f"NumPy       {np.__version__}   PyYAML {yaml.__version__}")
    try:
        import lerobot
        from lerobot.configs.policies import PreTrainedConfig

        import panda_rl.policies  # noqa: F401  (registers the policy types panda_ppo / panda_sac)

        registered = all(t in PreTrainedConfig.get_known_choices() for t in ("panda_ppo", "panda_sac"))
        print(f"LeRobot     {lerobot.__version__} (policy types panda_ppo / panda_sac registered: {registered})")
        if not lerobot.__version__.startswith("0.7.") or not registered:
            print("  ERROR: LeRobot 0.7.x with the panda_ppo / panda_sac policy types is required")
            ok = False
    except ImportError as err:
        print(f"  ERROR: LeRobot is not installed ({err}); run pip install -r requirements.txt")
        ok = False

    from panda_rl.paths import panda_xml

    try:
        print(f"robot model {panda_xml()}")
    except FileNotFoundError as err:
        print(f"  ERROR: {err}")
        return 1

    from panda_rl.envs import PandaPushEnv

    try:
        env = PandaPushEnv()
        obs, _ = env.reset(seed=0)          # renders the wrist camera (off-screen): training needs it
    except Exception as err:  # noqa: BLE001
        print(f"  ERROR: the environment cannot render the wrist camera off-screen ({type(err).__name__}: {err}).\n"
              f"  On a Linux machine without a display set MUJOCO_GL=egl (or osmesa) before starting Python.")
        return 1
    t0, n = time.perf_counter(), 300
    for _ in range(n):
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    dt = time.perf_counter() - t0
    print(f"environment {n / dt:.0f} steps/s in one process, including the wrist camera images "
          f"({obs['rgb'].shape[1]}x{obs['rgb'].shape[0]} RGB-D; without a GPU rendering takes most of the time) "
          f"and without your perception")

    torch.set_num_threads(1)
    x = torch.randn(256, 32)
    net = torch.nn.Sequential(torch.nn.Linear(32, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256),
                              torch.nn.ReLU(), torch.nn.Linear(256, 3))
    for _ in range(10):                      # warm-up
        net(x).sum().backward()
    t0, n = time.perf_counter(), 200
    for _ in range(n):
        net(x).sum().backward()
    ms = (time.perf_counter() - t0) / n * 1000.0
    print(f"PyTorch     {ms:.2f} ms per forward+backward (batch 256, 256x256 MLP, 1 thread); "
          f"one SAC update needs roughly 6-8 of these")

    if args.render:
        try:
            env_r = PandaPushEnv(render_mode="rgb_array")
            env_r.reset(seed=0)
            img = env_r.render()
            print(f"rendering   ok, image {img.shape}")
            env_r.close()
        except Exception as err:  # noqa: BLE001
            print(f"rendering   of the scene view not available ({type(err).__name__}: {err}); only for watching")
    env.close()
    print("installation OK" if ok else "installation has problems")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
