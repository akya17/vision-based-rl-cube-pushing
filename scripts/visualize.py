#!/usr/bin/env python3
"""Watch a policy push the cube (MuJoCo viewer) or save the frames of an episode as PNG images.

    python scripts/visualize.py checkpoints/ppo                        # live, 3 episodes from seed 0
    python scripts/visualize.py runs/sac_x/checkpoints/best --seed 42 --episodes 1
    python scripts/visualize.py --random                               # random actions (no checkpoint)
    python scripts/visualize.py checkpoints/ppo --frames frames/       # off-screen, one PNG per step
    python scripts/visualize.py checkpoints/ppo --view wrist           # the robot's hand-in-eye camera
    python scripts/visualize.py checkpoints/ppo --wrist-inset          # scene view + hand-in-eye inset
    python scripts/visualize.py checkpoints/ppo --frames frames/ --view wrist   # hand-in-eye frames

Views: ``--view scene`` (default, the standard scene view) or ``--view wrist`` (``wrist_camera``, the hand-in-eye
camera of the robot model); ``--wrist-inset`` adds the hand-in-eye image to the scene view. In the live viewer
F9 switches scene / hand-in-eye view and F10 toggles the inset at any time. On macOS run it with ``mjpython``
instead of ``python``. Every episode starts with the scan (the arm high above the table), then the arm moves down to
its start position. A checkpoint runs behind your perception (``make_env``), as in training and evaluation; the
script prints the scan estimate. The viewer shows the true simulation state; your perception only ever receives the
camera frames and your policy only the observation vector.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from panda_rl.envs import PandaPushEnv, make_env  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, nargs="?")
    p.add_argument("--random", action="store_true", help="uniformly random actions")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", type=Path, default=None, help="save PNG frames here instead of opening a window")
    p.add_argument("--view", choices=("scene", "wrist"), default="scene",
                   help="scene view or the robot's hand-in-eye camera (live viewer: F9 switches)")
    p.add_argument("--wrist-inset", action="store_true",
                   help="show the hand-in-eye camera as an inset in the scene view (live viewer: F10 toggles)")
    args = p.parse_args()
    if args.checkpoint is None and not args.random:
        p.error("give a checkpoint or --random")
    rng = np.random.default_rng(args.seed)
    if args.random:
        act, reset = (lambda obs: rng.uniform(-1, 1, 3).astype(np.float32)), (lambda: None)
    else:
        from panda_rl.policy import load_policy

        policy = load_policy(args.checkpoint)
        act, reset = policy.act, policy.reset
    view = dict(render_mode="rgb_array" if args.frames else "human", camera=args.view, wrist_inset=args.wrist_inset)
    env = PandaPushEnv(**view) if args.random else make_env(**view)
    try:
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            reset()
            est = getattr(env, "estimate", None)
            if est is not None:
                print(f"episode {ep} scan: cube ({est.cube_pos[0]:.3f}, {est.cube_pos[1]:.3f}) m, "
                      f"yaw {np.degrees(est.cube_yaw):.1f} deg, "
                      f"target ({est.target_xy[0]:.3f}, {est.target_xy[1]:.3f}) m, "
                      f"{len(est.obstacles)} obstacle(s)")
            frames, ret = [], 0.0
            while True:
                obs, r, term, trunc, info = env.step(act(obs))
                ret += r
                if args.frames:
                    frames.append(env.render())
                if term or trunc:
                    break
            print(f"episode {ep} (seed {args.seed + ep}): return {ret:.2f}, success {info['is_success']}")
            if args.frames:
                save_frames(frames, args.frames / f"episode_{ep:02d}")
    finally:
        env.close()
    return 0


def save_frames(frames: list, folder: Path) -> None:
    try:
        import matplotlib.image as mpimg
    except ImportError:
        print("saving frames needs matplotlib (pip install matplotlib)")
        return
    folder.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        mpimg.imsave(folder / f"{i:03d}.png", f)
    print(f"  {len(frames)} frames in {folder}")


if __name__ == "__main__":
    sys.exit(main())
