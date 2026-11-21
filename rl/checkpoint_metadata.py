"""Checkpoint metadata and pairing enforcement.

Every post-update checkpoint is accompanied by a
    <checkpoint>.meta.json
file carrying everything the public evaluator needs to decide whether
loading is even legal:

    env_version                     v1 / v2
    obs_norm                        none / fixed_engineering / vec_normalize
    reward_cfg                      full dict (position_loss, terminal_mode, weights)
    ppo_cfg                         full dict (policy, log_std_init, ...)
    training_seed                   int
    completed_optimizer_updates     int (post-update!)
    collected_transitions           n_envs * n_steps_per_rollout * updates
    pipeline_revision               "milestone-2.2a.2"
    env_source_rev                  git SHA
    vec_normalize_path              str or None
    vec_normalize_sha1              hex digest of the pkl bytes
    model_sha1                      hex digest of the checkpoint zip bytes
    heldout_suite_fingerprint       str (empty until selection runs)

Load path (rl/evaluate.py) enforces:

  * Missing metadata raises FileNotFoundError
  * env_version mismatch with CLI/env raises ValueError
  * obs_norm == vec_normalize requires vec_normalize_path to exist AND
    its SHA-1 to match vec_normalize_sha1
  * Loading a vec_normalize checkpoint with --obs-norm none raises
  * Legacy v1 models remain accessible, but only via an explicit
    --legacy-v1 CLI flag carried through from the evaluator

Metadata is a plain dict for forward compatibility.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


PIPELINE_REVISION = "milestone-2.2a.2"
METADATA_EXT = ".meta.json"


def _sha1_of(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_metadata(checkpoint_path: Path, *,
                   env_version: str,
                   obs_norm: str,
                   reward_cfg: Dict[str, Any],
                   ppo_cfg: Dict[str, Any],
                   training_seed: int,
                   completed_optimizer_updates: int,
                   collected_transitions: int,
                   env_source_rev: Optional[str],
                   vec_normalize_path: Optional[Path] = None,
                   heldout_suite_fingerprint: str = "",
                   extra: Optional[Dict[str, Any]] = None) -> Path:
    """Write a .meta.json sidecar for a checkpoint.

    If vec_normalize_path is co-located with the checkpoint (same
    parent directory), it is RECORDED AS A POSIX-style relative path
    ('vec_normalize.pkl' etc.) so that moving the directory elsewhere
    does not break reload. The SHA-1 is computed from the current bytes
    of the file regardless.
    """
    vn_rel_or_abs: Optional[str] = None
    vn_sha: Optional[str] = None
    if vec_normalize_path is not None:
        vn_abs = Path(vec_normalize_path)
        if not vn_abs.is_absolute():
            vn_abs = (checkpoint_path.parent / vn_abs).resolve()
        else:
            vn_abs = vn_abs.resolve()
        vn_sha = _sha1_of(vn_abs)
        # Store as a relative POSIX path if the file lives beside the
        # checkpoint (the portable-best layout). Otherwise record the
        # absolute path (legacy pairing path through the source dir).
        try:
            vn_rel = vn_abs.relative_to(checkpoint_path.parent.resolve())
            vn_rel_or_abs = vn_rel.as_posix()
        except ValueError:
            vn_rel_or_abs = str(vn_abs)

    data = {
        "pipeline_revision": PIPELINE_REVISION,
        "env_version": env_version,
        "obs_norm": obs_norm,
        "reward_cfg": dict(reward_cfg),
        "ppo_cfg": dict(ppo_cfg),
        "training_seed": int(training_seed),
        "completed_optimizer_updates": int(completed_optimizer_updates),
        "collected_transitions": int(collected_transitions),
        "env_source_rev": env_source_rev,
        "vec_normalize_path": vn_rel_or_abs,
        "vec_normalize_sha1": vn_sha,
        "model_sha1": _sha1_of(checkpoint_path),
        "heldout_suite_fingerprint": heldout_suite_fingerprint,
        "extra": dict(extra or {}),
    }
    meta_path = checkpoint_path.with_suffix(checkpoint_path.suffix + METADATA_EXT)
    with open(meta_path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    return meta_path


def resolve_vec_normalize_path(checkpoint_path: Path, md: Dict[str, Any]) -> Optional[Path]:
    """Given a loaded metadata dict, return the ABSOLUTE path to its paired
    VecNormalize artifact, resolving a relative path against the checkpoint's
    parent directory. Returns None if metadata records no paired artifact."""
    raw = md.get("vec_normalize_path")
    if not raw:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = (checkpoint_path.parent / p).resolve()
    return p


def read_metadata(checkpoint_path: Path) -> Dict[str, Any]:
    meta_path = checkpoint_path.with_suffix(checkpoint_path.suffix + METADATA_EXT)
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata not found for {checkpoint_path}: {meta_path}")
    with open(meta_path) as f:
        return json.load(f)


class CheckpointPairingError(RuntimeError):
    pass


def enforce_pairing(checkpoint_path: Path,
                    *,
                    cli_obs_norm: Optional[str] = None,
                    cli_env_version: Optional[str] = None,
                    legacy_v1_ok: bool = False) -> Dict[str, Any]:
    """Read metadata and raise if the requested load conflicts with what
    was recorded at training time. Returns the metadata dict."""
    md = read_metadata(checkpoint_path)
    env_v = md["env_version"]
    obs_norm = md["obs_norm"]
    if env_v == "v1" and not legacy_v1_ok:
        raise CheckpointPairingError(
            f"checkpoint {checkpoint_path.name} is env_version=v1 (legacy); "
            f"evaluation requires explicit --legacy-v1 flag")
    if cli_env_version is not None and cli_env_version != env_v:
        raise CheckpointPairingError(
            f"env_version mismatch: checkpoint recorded {env_v!r}, CLI requested {cli_env_version!r}")
    if cli_obs_norm is not None and cli_obs_norm != obs_norm:
        raise CheckpointPairingError(
            f"obs_norm mismatch: checkpoint recorded {obs_norm!r}, CLI requested {cli_obs_norm!r}")
    if obs_norm == "vec_normalize":
        vn_sha = md.get("vec_normalize_sha1")
        vn_abs = resolve_vec_normalize_path(checkpoint_path, md)
        if vn_abs is None:
            raise CheckpointPairingError(
                f"checkpoint {checkpoint_path.name} marked obs_norm=vec_normalize "
                f"but no vec_normalize_path in metadata")
        if not vn_abs.exists():
            raise CheckpointPairingError(
                f"vec_normalize artifact missing (resolved from "
                f"{md.get('vec_normalize_path')!r}): {vn_abs}")
        actual_sha = _sha1_of(vn_abs)
        if actual_sha != vn_sha:
            raise CheckpointPairingError(
                f"vec_normalize artifact hash mismatch at {vn_abs}: recorded {vn_sha!r}, "
                f"actual {actual_sha!r} (evaluating this checkpoint with a stale or "
                f"tampered normaliser would be unsound)")
    # Also enforce that the model file hash matches (file cannot be swapped).
    actual_model_sha = _sha1_of(checkpoint_path)
    recorded = md.get("model_sha1")
    if recorded and actual_model_sha != recorded:
        raise CheckpointPairingError(
            f"checkpoint model_sha1 mismatch: recorded {recorded!r}, actual {actual_model_sha!r}")
    return md


def effective_config_hash(reward_cfg: Dict[str, Any],
                          ppo_cfg: Dict[str, Any],
                          env_version: str,
                          obs_norm: str,
                          log_std_init: float) -> str:
    """One hash that identifies the entire frozen experiment configuration.
    Used to catch accidental cross-arm comparisons."""
    payload = {
        "env_version": env_version,
        "obs_norm": obs_norm,
        "log_std_init": float(log_std_init),
        "reward_cfg": {k: reward_cfg[k] for k in sorted(reward_cfg)},
        "ppo_cfg": {k: ppo_cfg[k] for k in sorted(ppo_cfg) if not callable(ppo_cfg[k])},
    }
    s = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()
