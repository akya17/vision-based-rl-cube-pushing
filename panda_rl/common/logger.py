"""Run directory, CSV progress log and seeding helpers (provided).

A training run writes into its own folder ``runs/<name>/``:

* ``config.json`` - the algorithm and environment configuration of the run;
* ``progress.csv`` - one row per log call (``RunLogger.log``), columns in first-seen order; the column ``env_steps``
  (environment steps so far, summed over parallel environments) is required in every row;
* ``checkpoints/`` - LeRobot checkpoint directories (``panda_rl.checkpoint``): ``last/`` (end of training),
  ``best/`` (best evaluation) and periodic ``<step>/`` named like LeRobot's (``005000``, zero-padded to at least
  six digits); each holds ``pretrained_model/`` and ``training_state/``.

``progress.csv`` and ``config.json`` of your final runs are part of the submission.
"""
from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lerobot.common.train_utils import get_step_identifier


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (the environments are seeded through ``reset(seed=...)``)."""
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


class RunLogger:
    """Writes one run folder (see the module docstring). ``config`` is saved as ``config.json``; with ``echo`` every
    logged row is also printed."""

    def __init__(self, out_dir: str | Path, config: dict | None = None, echo: bool = True) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "checkpoints").mkdir(exist_ok=True)
        self.csv_path = self.out_dir / "progress.csv"
        self.echo = echo
        self._columns: list[str] = []
        self._rows: list[dict[str, Any]] = []
        self._t0 = time.time()
        if config is not None:
            (self.out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    def checkpoint_path(self, name: str) -> Path:
        """``<run>/checkpoints/<name>`` (a checkpoint directory, e.g. ``best`` or ``last``)."""
        return self.out_dir / "checkpoints" / name

    def step_checkpoint_path(self, step: int, total_steps: int) -> Path:
        """``<run>/checkpoints/<step identifier>`` with LeRobot's naming (``get_step_identifier``)."""
        return self.checkpoint_path(get_step_identifier(int(step), int(total_steps)))

    def log(self, row: dict[str, Any]) -> None:
        """Append one row to ``progress.csv`` (adds ``wall_time_s``; new columns rewrite the file with the full
        header)."""
        if "env_steps" not in row:
            raise KeyError("every progress row needs 'env_steps'")
        row = {k: (float(v) if isinstance(v, (np.floating, torch.Tensor)) else v) for k, v in row.items()}
        row.setdefault("wall_time_s", round(time.time() - self._t0, 2))
        new = [k for k in row if k not in self._columns]
        self._rows.append(row)
        if new:
            self._columns += new
            self._rewrite()
        else:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, self._columns).writerow(row)
        if self.echo:
            parts = []
            for k, v in row.items():
                if isinstance(v, float):
                    parts.append(f"{k}={v:.4g}" if math.isfinite(v) else f"{k}={v}")
                else:
                    parts.append(f"{k}={v}")
            print(" | ".join(parts), flush=True)

    def _rewrite(self) -> None:
        """Rewrite ``progress.csv`` with the current header and all rows so far."""
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, self._columns)
            w.writeheader()
            w.writerows(self._rows)

    def write_json(self, name: str, data: dict) -> Path:
        """Write ``data`` as ``<run>/<name>`` (indented JSON) and return its path."""
        path = self.out_dir / name
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        return path
