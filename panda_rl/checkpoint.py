"""Checkpoints in LeRobot's format.

A checkpoint is a **LeRobot checkpoint directory**, exactly as written by LeRobot 0.7's own training
(``lerobot.common.train_utils``)::

    <checkpoint>/
    ├── pretrained_model/                        = the policy, loadable by LeRobot
    │   ├── config.json                          PreTrainedConfig: {"type": "panda_ppo" | "panda_sac", input/output
    │   │                                         features, normalization_mapping, network sizes, ...}
    │   ├── model.safetensors                    the policy's state_dict (actor and critic(s); SAC also log_alpha)
    │   ├── policy_preprocessor.json             LeRobot processor pipeline: batch -> device -> normalise
    │   ├── policy_preprocessor_step_3_normalizer_processor.safetensors   observation mean / std
    │   ├── policy_postprocessor.json            unnormalise (identity for actions) -> CPU
    │   └── policy_postprocessor_step_0_unnormalizer_processor.safetensors
    └── training_state/                          only needed to resume training (not part of the submission)
        ├── <name>/optimizer_state.safetensors, <name>/optimizer_param_groups.json   one folder per optimiser
        ├── normalizer_state.safetensors         running observation statistics (mean, var, count)
        ├── rng_state.safetensors                Python / NumPy / PyTorch random states
        └── training_step.json                   {"step": <environment steps>, ...counters and metadata}

Everything is JSON or safetensors: loading never executes code from the checkpoint. The observation statistics
are stored for LeRobot's ``MEAN_STD`` normaliser, ``(x - mean) / (std + 1e-8)``, with
``std = sqrt(var + 1e-8) - 1e-8``, which equals ``(x - mean) / sqrt(var + 1e-8)`` - the formula of
:meth:`panda_rl.common.normalization.RunningMeanStd.normalize`; the policy then clips to ``[-obs_clip, obs_clip]``.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, load_model, save_file

from lerobot.configs.policies import PreTrainedConfig
from lerobot.optim.optimizers import load_optimizer_state, save_optimizer_state
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.constants import OBS_STATE, PRETRAINED_MODEL_DIR, TRAINING_STATE_DIR
from lerobot.utils.random_utils import save_rng_state

from . import policies as _registered  # noqa: F401  (registers panda_ppo / panda_sac with LeRobot)
from .device import resolve_device
from .policies import ALGORITHM_OF_TYPE, POLICY_TYPES
from .policies.common import ACT_DIM, OBS_DIM

NORM_EPS = 1e-8
NORMALIZER_STATE = "normalizer_state.safetensors"
TRAINING_STEP = "training_step.json"
REQUIRED_FILES = ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json")
#: the processor pipelines LeRobot writes for these policies (``make_default_pre_post_processors``)
PREPROCESSOR_STEPS = ("rename_observations_processor", "to_batch_processor", "device_processor",
                      "normalizer_processor")
POSTPROCESSOR_STEPS = ("unnormalizer_processor", "device_processor")
STATE_FILES = ("policy_preprocessor_step_3_normalizer_processor.safetensors",
               "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
#: every file a ``pretrained_model`` of this assignment may contain (``train_config.json``: LeRobot training runs)
PRETRAINED_FILES = REQUIRED_FILES + STATE_FILES + ("train_config.json", "README.md")


class CheckpointError(ValueError):
    """The path is not a valid checkpoint of this assignment."""


def pretrained_dir(path: str | Path) -> Path:
    """The ``pretrained_model`` directory of ``path`` (a checkpoint directory or a ``pretrained_model`` directory)."""
    path = Path(path)
    if (path / "config.json").is_file():
        return path
    if (path / PRETRAINED_MODEL_DIR / "config.json").is_file():
        return path / PRETRAINED_MODEL_DIR
    raise CheckpointError(f"{path}: no LeRobot config.json (neither {path}/config.json nor "
                          f"{path}/{PRETRAINED_MODEL_DIR}/config.json)")


def dataset_stats_from_rms(obs_rms) -> dict[str, dict[str, torch.Tensor]] | None:
    """LeRobot normaliser statistics (``observation.state`` mean/std) of a ``RunningMeanStd`` (``None`` -> ``None``)."""
    if obs_rms is None:
        return None
    mean = np.asarray(obs_rms.mean, dtype=np.float64)
    std = np.sqrt(np.asarray(obs_rms.var, dtype=np.float64) + NORM_EPS) - NORM_EPS
    return {OBS_STATE: {"mean": torch.as_tensor(mean, dtype=torch.float32),
                        "std": torch.as_tensor(std, dtype=torch.float32)}}


def _plain(x: Any) -> Any:
    if isinstance(x, (np.generic,)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def save_checkpoint(checkpoint_dir: str | Path, *, policy, obs_rms=None, optimizers: dict | None = None,
                    training_state: dict | None = None) -> Path:
    """Write a LeRobot checkpoint directory (see the module docstring); returns ``checkpoint_dir``.

    Args:
        checkpoint_dir: target folder (replaced if it exists; written to a temporary folder first).
        policy: a ``PandaPPOPolicy`` or ``PandaSACPolicy`` (LeRobot ``PreTrainedPolicy``).
        obs_rms: the ``RunningMeanStd`` of the observations, or ``None`` without normalisation.
        optimizers: ``{name: torch.optim.Optimizer}`` to save for resuming (optional).
        training_state: plain values for ``training_state/training_step.json`` (``step`` = environment steps, other
            counters, metadata such as evaluation results).
    """
    expected = "MEAN_STD" if obs_rms is not None else "IDENTITY"
    mode = policy.config.normalization_mapping.get("STATE")
    if str(getattr(mode, "value", mode)) != expected:
        raise CheckpointError(f"policy normalization_mapping['STATE'] is {mode}, but obs_rms implies {expected}")
    target = Path(checkpoint_dir)
    tmp = target.with_name(target.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    pm = tmp / PRETRAINED_MODEL_DIR
    pm.mkdir(parents=True)
    policy.save_pretrained(pm)
    pre, post = make_pre_post_processors(policy.config, dataset_stats=dataset_stats_from_rms(obs_rms))
    pre.save_pretrained(pm)
    post.save_pretrained(pm)
    ts = tmp / TRAINING_STATE_DIR
    ts.mkdir()
    if optimizers:
        save_optimizer_state(dict(optimizers), ts)
    if obs_rms is not None:
        save_file({"mean": torch.as_tensor(np.asarray(obs_rms.mean, dtype=np.float64)),
                   "var": torch.as_tensor(np.asarray(obs_rms.var, dtype=np.float64)),
                   "count": torch.tensor([float(obs_rms.count)], dtype=torch.float64)}, ts / NORMALIZER_STATE)
    save_rng_state(ts)
    state = {"step": 0, "algorithm": ALGORITHM_OF_TYPE.get(policy.config.type, policy.config.type)}
    state.update(_plain(training_state or {}))
    (ts / TRAINING_STEP).write_text(json.dumps(state, indent=2), encoding="utf-8")
    if target.exists():
        shutil.rmtree(target)
    tmp.replace(target)
    return target


def _load_json(f: Path) -> Any:
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise CheckpointError(f"{f}: {err}") from err


def _check_pipeline(pm: Path, name: str, expected: tuple[str, ...], norm_map: dict) -> None:
    """The processor pipeline ``<name>.json`` must be the one ``save_checkpoint`` writes: the expected registered
    steps only (a ``"class"`` entry would make LeRobot import an arbitrary module), no renaming, the normalisation
    mode of ``config.json`` and only LeRobot's own state file names."""
    data = _load_json(pm / f"{name}.json")
    steps = data.get("steps") if isinstance(data, dict) else None
    if not isinstance(steps, list) or [s.get("registry_name") if isinstance(s, dict) else None for s in steps] \
            != list(expected):
        raise CheckpointError(f"{pm}/{name}.json: steps must be {list(expected)}")
    for i, step in enumerate(steps):
        if set(step) - {"registry_name", "config", "state_file"} or not isinstance(step.get("config", {}), dict):
            raise CheckpointError(f"{pm}/{name}.json: unexpected entries in step {i}")
        cfg = step.get("config", {})
        if step["registry_name"] == "rename_observations_processor" and cfg.get("rename_map", {}) != {}:
            raise CheckpointError(f"{pm}/{name}.json: observation renaming is not supported")
        if step["registry_name"] in ("normalizer_processor", "unnormalizer_processor") and \
                cfg.get("norm_map") != norm_map:
            raise CheckpointError(f"{pm}/{name}.json: norm_map {cfg.get('norm_map')} differs from config.json "
                                  f"{norm_map}")
        if step["registry_name"] in ("normalizer_processor", "unnormalizer_processor") and \
                norm_map.get("STATE") == "MEAN_STD" and "state_file" not in step:
            raise CheckpointError(f"{pm}/{name}.json: step {i} has no statistics (state_file) for MEAN_STD")
        if "state_file" in step:
            expected_file = f"{name}_step_{i}_{step['registry_name']}.safetensors"
            if step["state_file"] != expected_file or not (pm / expected_file).is_file():
                raise CheckpointError(f"{pm}/{name}.json: step {i} state file must be an existing {expected_file}")


def validate_checkpoint(path: str | Path, expected_algorithm: str | None = None) -> Path:
    """Check the ``pretrained_model`` directory of ``path`` without running any policy code; returns it.

    Checked: the file set, ``config.json`` (policy type ``panda_ppo``/``panda_sac``, 32-D ``observation.state`` in,
    3-D ``action`` out, normalisation ``MEAN_STD``/``IDENTITY`` for the state and ``IDENTITY`` for actions) and both
    processor pipelines; with ``MEAN_STD`` the statistics must be finite, of shape ``(32,)``, with ``std >= 0``."""
    pm = pretrained_dir(path)
    missing = [f for f in REQUIRED_FILES if not (pm / f).is_file()]
    if missing:
        raise CheckpointError(f"{pm}: missing {missing}")
    odd = sorted(p.name for p in pm.iterdir() if p.name not in PRETRAINED_FILES)
    if odd:
        raise CheckpointError(f"{pm}: unexpected entries {odd} (allowed: {list(PRETRAINED_FILES)})")
    cfg = _load_json(pm / "config.json")
    ptype = cfg.get("type") if isinstance(cfg, dict) else None
    if ptype not in ALGORITHM_OF_TYPE:
        raise CheckpointError(f"{pm}: policy type {ptype!r}, expected one of {sorted(ALGORITHM_OF_TYPE)}")
    if expected_algorithm is not None and ALGORITHM_OF_TYPE[ptype] != expected_algorithm:
        raise CheckpointError(f"{pm}: a {ALGORITHM_OF_TYPE[ptype]} checkpoint, expected {expected_algorithm}")
    want_in = {OBS_STATE: {"type": "STATE", "shape": [OBS_DIM]}}
    want_out = {"action": {"type": "ACTION", "shape": [ACT_DIM]}}
    if cfg.get("input_features") != want_in or cfg.get("output_features") != want_out:
        raise CheckpointError(f"{pm}/config.json: features must be {want_in} -> {want_out}")
    norm_map = cfg.get("normalization_mapping")
    if not isinstance(norm_map, dict) or norm_map.get("ACTION") != "IDENTITY" or \
            norm_map.get("STATE") not in ("MEAN_STD", "IDENTITY") or set(norm_map) - {"STATE", "ACTION"}:
        raise CheckpointError(f"{pm}/config.json: normalization_mapping must be STATE: MEAN_STD|IDENTITY, "
                              f"ACTION: IDENTITY, got {norm_map}")
    _check_pipeline(pm, "policy_preprocessor", PREPROCESSOR_STEPS, norm_map)
    _check_pipeline(pm, "policy_postprocessor", POSTPROCESSOR_STEPS, norm_map)
    if norm_map["STATE"] == "MEAN_STD":
        for f in STATE_FILES:
            if not (pm / f).is_file():
                raise CheckpointError(f"{pm}: MEAN_STD normalisation needs {f}")
            try:
                t = load_file(pm / f)
            except Exception as err:  # noqa: BLE001
                raise CheckpointError(f"{pm}/{f}: {err}") from err
            mean, std = t.get(f"{OBS_STATE}.mean"), t.get(f"{OBS_STATE}.std")
            if mean is None or std is None or tuple(mean.shape) != (OBS_DIM,) or tuple(std.shape) != (OBS_DIM,) \
                    or not bool(torch.isfinite(mean).all() and torch.isfinite(std).all() and (std >= 0).all()):
                raise CheckpointError(
                    f"{pm}/{f}: observation.state mean/std must be finite (OBS_DIM,) tensors, std >= 0")
    return pm


def read_policy_config(path: str | Path, device: str = "cuda") -> PreTrainedConfig:
    """The policy configuration of a checkpoint (``PreTrainedConfig.from_pretrained``; runs no policy code), set to
    run on ``device`` - or on the CPU if this machine does not have it (:func:`panda_rl.device.resolve_device`)."""
    pm = validate_checkpoint(path)
    cfg = PreTrainedConfig.from_pretrained(pm)
    cfg.device = resolve_device(device)
    return cfg


def build_policy(cfg: PreTrainedConfig, path: str | Path):
    """``(policy, preprocessor, postprocessor)`` of a checkpoint, with LeRobot's own loaders.

    ``get_policy_class(cfg.type).from_pretrained(..., strict=True)`` rebuilds the policy - and with it your network
    classes - and loads ``model.safetensors``; ``make_pre_post_processors(cfg, pretrained_path=...)`` loads the
    processor pipelines with the normalisation statistics."""
    pm = pretrained_dir(path)
    policy = get_policy_class(cfg.type).from_pretrained(pm, config=cfg, strict=True)
    policy.eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=pm,
                                         preprocessor_overrides={"device_processor": {"device": cfg.device}})
    return policy, pre, post


def load_training_state(checkpoint_dir: str | Path, optimizers: dict | None = None) -> dict:
    """Read ``training_state/``: restores ``optimizers`` in place and returns ``training_step.json`` plus
    ``"normalizer"`` (``{"mean", "var", "count"}`` NumPy values, or ``None``)."""
    ts = Path(checkpoint_dir) / TRAINING_STATE_DIR
    if not ts.is_dir():
        raise CheckpointError(f"{checkpoint_dir}: no {TRAINING_STATE_DIR}/ folder (a pretrained_model only?)")
    state = json.loads((ts / TRAINING_STEP).read_text(encoding="utf-8")) if (ts / TRAINING_STEP).is_file() else {}
    if optimizers:
        load_optimizer_state(dict(optimizers), ts)
    norm = None
    if (ts / NORMALIZER_STATE).is_file():
        t = load_file(ts / NORMALIZER_STATE)
        norm = {"mean": t["mean"].numpy(), "var": t["var"].numpy(), "count": float(t["count"][0])}
    state["normalizer"] = norm
    return state


def load_policy_weights(policy, path: str | Path) -> None:
    """Load ``model.safetensors`` of a checkpoint into an existing policy (strict: same structure required)."""
    missing, unexpected = load_model(policy, str(pretrained_dir(path) / "model.safetensors"), strict=True)
    if missing or unexpected:
        raise CheckpointError(f"{path}: state dict mismatch, missing {missing}, unexpected {unexpected}")


def normalizer_state(path: str | Path) -> dict | None:
    """Running observation statistics ``{"mean", "var", "count"}`` of a checkpoint, or ``None`` without
    normalisation: from ``training_state/normalizer_state.safetensors`` if present, else recovered from the
    pre-processor statistics of ``pretrained_model`` (``count`` is then unknown and set to 1)."""
    path = Path(path)
    for ts in (path / TRAINING_STATE_DIR, pretrained_dir(path).parent / TRAINING_STATE_DIR):
        if (ts / NORMALIZER_STATE).is_file():
            t = load_file(ts / NORMALIZER_STATE)
            return {"mean": t["mean"].numpy(), "var": t["var"].numpy(), "count": float(t["count"][0])}
    pm = pretrained_dir(path)
    cfg = json.loads((pm / "config.json").read_text(encoding="utf-8"))
    if cfg.get("normalization_mapping", {}).get("STATE") != "MEAN_STD":
        return None
    files = sorted(pm.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    if not files:
        raise CheckpointError(f"{pm}: MEAN_STD normalisation without statistics")
    t = load_file(files[0])
    mean = t[f"{OBS_STATE}.mean"].double().numpy()
    std = t[f"{OBS_STATE}.std"].double().numpy()
    return {"mean": mean, "var": np.maximum((std + NORM_EPS) ** 2 - NORM_EPS, 0.0), "count": 1.0}


def algorithm_of(path: str | Path) -> str:
    """``"ppo"`` or ``"sac"`` from the checkpoint's ``config.json``."""
    pm = validate_checkpoint(path)
    return ALGORITHM_OF_TYPE[json.loads((pm / "config.json").read_text(encoding="utf-8"))["type"]]


__all__ = ["CheckpointError", "POLICY_TYPES", "algorithm_of", "build_policy", "dataset_stats_from_rms",
           "load_policy_weights", "load_training_state", "normalizer_state", "pretrained_dir", "read_policy_config",
           "save_checkpoint", "validate_checkpoint"]
