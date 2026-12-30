"""File-system locations used by the package.

Everything is resolved relative to this project folder, so the scripts work from any working directory on
Linux, macOS and Windows.

The robot model is the Franka Emika Panda from MuJoCo Menagerie (Apache-2.0), shipped in ``assets/``. It is
looked up, in this order, at

1. the folder named by the environment variable ``EX3_PANDA_DIR``;
2. ``<project>/assets/franka_emika_panda`` (a standalone copy of the package);
3. ``<project>/../robots/franka_emika_panda`` (a shared robots/ folder next to the project).

The model files are only read, never modified.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = PACKAGE_ROOT.parent
CONFIG_DIR: Path = PROJECT_ROOT / "configs"           # configs/<algo>.yaml (config.load_algo_config)
# Conventional file locations, kept for your own scripts; the provided code does not use DEFAULT_*_CONFIG or
# CHECKPOINT_DIR, and there is no env.yaml (the environment defaults live in config.EnvConfig).
DEFAULT_ENV_CONFIG: Path = CONFIG_DIR / "env.yaml"
DEFAULT_PPO_CONFIG: Path = CONFIG_DIR / "ppo.yaml"
DEFAULT_SAC_CONFIG: Path = CONFIG_DIR / "sac.yaml"
RUNS_DIR: Path = PROJECT_ROOT / "runs"                # default parent of the training run folders (scripts/train.py)
CHECKPOINT_DIR: Path = PROJECT_ROOT / "checkpoints"   # default folder for trained policies (ppo/, sac/)

PANDA_ENV_VAR = "EX3_PANDA_DIR"
PANDA_XML_NAME = "panda.xml"


def panda_dir_candidates() -> list[Path]:
    """The folders that are searched for ``panda.xml``, in order."""
    out = []
    env = os.environ.get(PANDA_ENV_VAR)
    if env:
        out.append(Path(env).expanduser())
    out.append(PROJECT_ROOT / "assets" / "franka_emika_panda")
    out.append(PROJECT_ROOT.parent / "robots" / "franka_emika_panda")
    return out


def panda_xml() -> Path:
    """Absolute path of the Panda MJCF (``panda.xml``); raises ``FileNotFoundError`` with the searched folders."""
    for d in panda_dir_candidates():
        if (d / PANDA_XML_NAME).is_file():
            return (d / PANDA_XML_NAME).resolve()
    tried = "\n  ".join(str(d) for d in panda_dir_candidates())
    raise FileNotFoundError(
        f"Franka Panda model ({PANDA_XML_NAME}) not found. Searched:\n  {tried}\n"
        f"Put the model in assets/franka_emika_panda, or set {PANDA_ENV_VAR} to the folder that "
        f"contains {PANDA_XML_NAME} and assets/.")
