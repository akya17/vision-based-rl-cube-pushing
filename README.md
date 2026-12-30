# Vision-Based Reinforcement Learning: Cube Pushing with a Franka Panda

A simulated Franka Emika Panda learns to **push a cube to a target** on a cluttered table with reinforcement learning. The robot is never told where the cube, the target or the obstacles are. It finds them with its **wrist RGB-D camera** and keeps tracking the cube while it pushes. **PPO** and **SAC** are written from scratch in PyTorch, without any RL library.

![Two successful PPO episodes: scan from above, then a gentle push of the red cube onto the green target](docs/demo.gif)

*The trained PPO policy in two evaluation episodes it never saw during training, at 2x speed. The inset shows the wrist camera. Red: cube. Green: target. Blue: obstacles. Both episodes succeed; the overall success rate is in the table below.*

## Results

The policies were evaluated on 100 fixed-seed episodes (seeds 20000–20099). Each episode has a random cube pose, a target 10–25 cm away, 1–3 obstacles, random friction and mass, and sensor noise.

| | **PPO** | **SAC** |
|---|---|---|
| Success (cube within 5 cm of the target at the end) | **64 %** | 35 % |
| Mean final distance to the target | 5.7 cm | 11.9 cm |
| Environment steps | 2.0 M (8 parallel envs) | 1.5 M (1 env) |
| Training time (MacBook, CPU only) | 2.0 h | 4.8 h |

**Perception accuracy** (same episodes, compared with the simulator's ground truth, which the policy never sees):

| Scan from above | Error |
|---|---|
| Cube position | 1.5 mm |
| Cube yaw | 0.7° |
| Target | 0.8 mm |
| Obstacles | 2.2 mm, correct count in every episode |

While pushing, the cube is tracked from a camera beside the fingers. The mean tracking error is 2.7 cm.

Training curves: [PPO](docs/ppo_training.png), [SAC](docs/sac_training.png). The raw logs and configs are in [`results/`](results/), and the trained policies are in [`checkpoints/`](checkpoints/).

## How it works

```
 wrist RGB-D ──► perception ──► scene estimate ──► 32-D observation ──► policy (PPO / SAC) ──► TCP velocity
   (160x160)     scan + track    cube, target,       robot state +                              [vx, vy, vz]
                                 obstacles           relative vectors                                │
      ▲                                                                                              ▼
      └──────────────────────────── MuJoCo: Panda + Cartesian controller (20 Hz) ◄───────────────────┘
```

| Part | Method | Code |
|---|---|---|
| Camera geometry | Pinhole back-projection of depth pixels to 3D points, camera-to-base transform, projection | [`perception/geometry.py`](panda_rl/perception/geometry.py) |
| Detection | HSV colour segmentation and connected components; 3D points of the cube's top face, the target and the obstacles | [`perception/detection.py`](panda_rl/perception/detection.py) |
| Cube pose | Centre from the top-face points; yaw from the 4th-order angular moment of the face, which is unambiguous for a square | [`perception/detection.py`](panda_rl/perception/detection.py) |
| Tracking | A scan from above, then per-frame corrections from whatever part of the top face is visible. When the cube is out of view, the estimate moves with the fingers that push it | [`perception/tracker.py`](panda_rl/perception/tracker.py) |
| Normalisation | Running mean and variance of the observations (parallel Welford update) | [`common/normalization.py`](panda_rl/common/normalization.py) |
| **PPO** | Gaussian actor and value critic; GAE with correct bootstrapping when an episode is cut off by the time limit; clipped surrogate objective; value loss; entropy bonus; KL early stopping; learning-rate annealing; 8 parallel subprocess environments | [`ppo/`](panda_rl/ppo/) |
| **SAC** | Tanh-squashed Gaussian actor with the correct log-probability correction; reparameterised sampling; twin Q-networks with Polyak-averaged targets; automatic entropy tuning; a replay buffer that stores the true final observation of truncated episodes | [`sac/`](panda_rl/sac/) |

**Strict setup:**
- No RL frameworks; the algorithms are written directly in PyTorch.
- Nothing from the simulator's state (true cube pose, contacts) reaches the perception or the policy.
- Both policies are saved as **LeRobot** checkpoints, so LeRobot's own loaders can run them.

## What I learned from the failures

To see *why* an episode fails, I compared every failed episode's tracked cube position with the true one. I also re-ran the policies with perfect ("oracle") cube tracking.

**SAC fails mainly because of the policy, not the perception.**
- With oracle tracking, SAC did not improve: 49/100 with the tracker against 44/100 with the oracle, on the same scenes.
- Most failed episodes end with the cube far from the target, often never pushed at all.
- Training longer (600 k to 1.5 M steps) barely helped: 34 % to 35 %.
- A discount factor of γ = 0.95 worked much better than 0.99: 0 % success after 1 M steps with γ = 0.99.

**PPO's remaining failures are partly perception "ghosts".**
- During the push, the camera often sees the top face only as a thin strip at a grazing angle. A tracker that rejects such views lets the estimate drift.
- The policy then believes the cube has reached the target while the real cube is centimetres away.
- In one experiment, I retrained PPO with a stricter variant of the tracker. Success dropped from 64 % to 17 %, and 67 of 100 episodes were of this "perception fooled" type.
- The lesson: in vision-based RL, perception errors during training change what the policy learns, not just how it performs at test time.

## Getting started

You need Python 3.12 or newer. Python 3.12 is recommended: NumPy 2.2 on Python 3.14 silently corrupts some large array operations.

```bash
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # LeRobot 0.7, MuJoCo, PyTorch, Gymnasium
python scripts/check_install.py
```

Evaluate and watch the trained policies:

```bash
python scripts/evaluate.py checkpoints/ppo --episodes 100      # success rate, contact forces, perception errors
python scripts/evaluate.py checkpoints/sac --episodes 100
python scripts/visualize.py checkpoints/ppo --wrist-inset      # live viewer (use mjpython on macOS)
python scripts/visualize.py checkpoints/ppo --frames frames/ --wrist-inset   # save PNG frames instead
```

Train your own policies:

```bash
python scripts/train.py --algo ppo --name ppo_s0               # configs/ppo.yaml -> runs/ppo_s0/
python scripts/train.py --algo sac --name sac_s0               # configs/sac.yaml
python scripts/train.py --algo ppo --name quick --set total_steps=50000 num_envs=4
python scripts/plot_progress.py runs/ppo_s0 --out curves.png
python scripts/evaluate.py runs/ppo_s0/checkpoints/best --episodes 100
```

Training is seeded, so the same config gives the same run on the same machine.

## The task

| | |
|---|---|
| Robot | Franka Panda, 7 joints, closed fingers used as a pusher, RGB-D camera on the hand |
| Episode | A scan from about 0.6 m above the table, then 200 steps at 20 Hz (10 s) at pushing height |
| Action | TCP velocity `[vx, vy, vz]` in [-1, 1]³, scaled to at most 0.3 m/s and executed by a smooth, compliant Cartesian controller |
| Observation | 32 floats built from the robot state and the *perceived* scene: cube pose, target, relative vectors, previous action, up to 3 obstacles with a presence mask |
| Reward | Shaped: reach the pushing side, push towards the target, bonus at the target; penalties for fast approach, harsh contact forces, tapping, an uncontrolled cube, obstacle collisions and jerky commands |
| Success | Cube centre within 5 cm of the target at the last step |

## Project structure

```
panda_rl/perception/   camera geometry, detection, cube tracking
panda_rl/ppo/          PPO: networks, GAE and losses, rollout buffer, agent, training loop
panda_rl/sac/          SAC: networks, losses, replay buffer, agent, training loop
panda_rl/common/       MLP builder, observation normalisation, evaluation, logging
panda_rl/envs/         MuJoCo scene, push environment, Cartesian controller, perception wrapper
panda_rl/policies/     LeRobot policy wrappers (panda_ppo, panda_sac)
configs/               PPO and SAC hyperparameters
checkpoints/           the trained PPO and SAC policies (LeRobot format)
results/               training logs (progress.csv), summaries and run configs
scripts/               train, evaluate, visualise, plot
assets/                Franka Emika Panda model
```

## Limitations

- Simulation only; not tested on real hardware.
- SAC reaches about half of PPO's success rate.
- When the cube is pushed back towards the robot base, the wrist camera cannot turn far enough to see it, and the tracker has to dead-reckon with the fingers.

## Credits

This started as a project in the course Agentic Robotics at the University of Stuttgart.
- **Provided by the course:** the simulation framework, the environment and reward, the Cartesian controller, the LeRobot wrappers, the checkpoint format and the scripts.
- **My work:**
  - the perception (geometry, detection, tracking)
  - PPO and SAC with their networks, losses, buffers, agents and training loops
  - the network builder and the observation normalisation
  - all training runs and the failure analysis

  I wrote it with help from an AI coding assistant (Claude Code).

The robot model in `assets/franka_emika_panda` comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and is licensed under [Apache 2.0](assets/franka_emika_panda/LICENSE).
