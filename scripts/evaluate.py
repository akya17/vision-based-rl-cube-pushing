#!/usr/bin/env python3
"""Evaluate a PPO or SAC checkpoint with the common policy interface (deterministic actions).

    python scripts/evaluate.py checkpoints/ppo                        # 50 episodes, seeds 20000..20049
    python scripts/evaluate.py runs/sac_x/checkpoints/best --episodes 100 --seed 0 --verbose
    python scripts/evaluate.py checkpoints/sac --episodes 5 --render   # watch in the MuJoCo viewer
    python scripts/evaluate.py checkpoints/sac --episodes 5 --render --view wrist        # robot's hand-in-eye camera
    python scripts/evaluate.py checkpoints/sac --episodes 5 --render --wrist-inset       # scene + hand-in-eye inset
    python scripts/evaluate.py checkpoints/ppo --json eval_ppo.json

A checkpoint is a LeRobot checkpoint directory (``.../checkpoints/best``) or its ``pretrained_model`` folder (e.g.
``hf_check/ppo/pretrained_model`` downloaded from your Hugging Face repository). This is the same loading and
deployment inference path (``panda_rl.policy.load_policy``: LeRobot's ``from_pretrained`` and processor
pipelines), behind **your perception** (``panda_rl.envs.make_env``): the policy sees only the observations your
perception produces from the wrist camera.
Episode k is reset with seed + k (default 20000), so results repeat exactly.

Besides success and return it prints episode statistics the simulator measures - contacts, smoothness and the
accuracy of your perception (scan and tracking errors) - which neither your perception nor your policy can see.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from panda_rl.common.evaluation import evaluate_policy  # noqa: E402
from panda_rl.policy import load_policy  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=20_000, help="episode k is reset with seed + k")
    p.add_argument("--render", action="store_true", help="show the episodes in the MuJoCo viewer (real time)")
    p.add_argument("--view", choices=("scene", "wrist"), default="scene",
                   help="with --render: start in the scene view or the robot's hand-in-eye camera (F9 switches)")
    p.add_argument("--wrist-inset", action="store_true",
                   help="with --render: show the hand-in-eye camera as an inset in the scene view (F10 toggles)")
    p.add_argument("--verbose", action="store_true", help="one line per episode")
    p.add_argument("--json", type=Path, default=None, help="write the results (incl. per episode) to this file")
    p.add_argument("--device", default="cuda", help="torch device for inference (the CPU if this machine has no GPU)")
    args = p.parse_args()

    policy = load_policy(args.checkpoint, device=args.device)
    print(f"{args.checkpoint}: algorithm {policy.algorithm} (LeRobot policy type {policy.config.type}), "
          f"observation normalisation {policy.config.normalization_mapping['STATE'].value}, "
          f"device {policy.config.device}")
    res = evaluate_policy(policy.act, args.episodes, args.seed, render_mode="human" if args.render else None,
                          reset_fn=policy.reset, verbose=args.verbose, camera=args.view, wrist_inset=args.wrist_inset)
    print(f"success rate     {res['success_rate']:.3f}  ({round(res['success_rate'] * res['episodes'])}"
          f"/{res['episodes']})")
    print(f"return           {res['return_mean']:.2f} +- {res['return_std']:.2f}  "
          f"[{res['return_min']:.2f}, {res['return_max']:.2f}]")
    print(f"final distance   {res['final_distance_mean'] * 100:.1f} cm (mean)")
    print(f"episode length   {res['length_mean']:.1f}   failures {res['failure_rate']:.3f}   "
          f"invalid actions {res['invalid_actions']}   wall time {res['wall_time_s']:.1f} s")
    print(f"contacts         cube top face {res['top_contact_steps']} steps   episodes touching an obstacle "
          f"{res['obstacle_contact_rate']:.2f}")
    m = res["motion"]
    print(f"gentle contact   peak force {m['contact_force_max']:.1f} N (worst {m['contact_force_max_worst']:.1f} N)   "
          f"impact speed {m['impact_speed']:.3f} m/s   harsh-contact episodes {m['harsh_contact_episode_rate']:.2f}   "
          f"re-contacts {m['recontacts']:.1f}   contact steps {m['contact_steps']:.1f}")
    print(f"smooth motion    joint acceleration {m['joint_acc_mean']:.3f} of the limits "
          f"(max {m['joint_acc_max']:.2f})   action change {m['action_rate_mean']:.3f}   "
          f"TCP speed max {m['tcp_speed_max']:.2f} m/s")
    print(f"cube             speed max {m['cube_speed_max']:.3f} m/s   unstable steps {m['cube_unstable_steps']:.2f} "
          f"per episode")
    pc = res["perception"]
    print(f"perception       scan: cube {pc['scan_cube_error'] * 1000:.1f} mm, yaw {pc['scan_yaw_error']:.1f} deg, "
          f"target {pc['scan_target_error'] * 1000:.1f} mm, obstacles {pc['scan_obstacle_error'] * 1000:.1f} mm "
          f"(wrong count in {pc['scan_obstacles_wrong']} episodes)")
    print(f"                 tracking: cube {pc['track_cube_error_mean'] * 1000:.1f} mm mean "
          f"(worst {pc['track_cube_error_max_worst'] * 1000:.0f} mm), cube measured in "
          f"{pc['cube_visible_rate']:.0%} of the steps")
    if args.json:
        args.json.write_text(json.dumps({"checkpoint": str(args.checkpoint), "algorithm": policy.algorithm, **res},
                                        indent=1), encoding="utf-8")
        print(f"written {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
