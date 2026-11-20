"""Run manifest + status machine for Milestone 2.2A.1 experiments.

Replaces the Milestone 2.1/2.2A naming scheme (`runs/<mode>_<unix_ts>/`)
which used 1-second resolution and did NOT guard against directory reuse.

Guarantees provided here:
  * Unique run directory via uuid4(8) suffix; `mkdir(exist_ok=False)` so
    two concurrent runs never silently collide on the same path.
  * Per-run manifest.json created BEFORE training begins; status
    transitions are atomic file writes.
  * Status machine:  CREATED -> RUNNING -> {COMPLETED, FAILED, INTERRUPTED}
  * Normalization artifact path is paired with checkpoint path in the
    manifest; evaluators refuse to evaluate when the pairing is missing.

Each manifest records: arm, seed, env_version, reward (position_loss +
terminal_mode + weights), obs_norm, exploration (log_std_init), model
revision (git SHA), and the exact PPO configuration dictionary.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from dataclasses import dataclass, asdict, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class RunStatus(str, Enum):
    CREATED      = "CREATED"
    RUNNING      = "RUNNING"
    COMPLETED    = "COMPLETED"
    FAILED       = "FAILED"
    INTERRUPTED  = "INTERRUPTED"


@dataclass
class RunManifest:
    run_id: str                                 # unique
    run_dir: str
    arm: str                                    # control_original / bounded_terminal / normalized_obs / reduced_exploration / custom
    seed: int
    requested_timesteps: int
    actual_timesteps: Optional[int] = None
    env_version: str = "v2"
    reward_cfg: Dict[str, Any] = field(default_factory=dict)
    obs_norm: str = "none"                      # none / fixed_engineering / vec_normalize
    log_std_init: float = 0.0
    ppo_cfg: Dict[str, Any] = field(default_factory=dict)
    n_envs: int = 1
    status: RunStatus = RunStatus.CREATED
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    duration_s: Optional[float] = None
    rollouts_completed: int = 0
    updates_completed: int = 0
    git_sha: Optional[str] = None
    pipeline_revision: str = "milestone-2.2a.1"
    checkpoint_paths: List[str] = field(default_factory=list)
    vec_normalize_path: Optional[str] = None    # non-None iff obs_norm == "vec_normalize"
    best_checkpoint_path: Optional[str] = None
    best_checkpoint_rationale: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def path(self) -> Path:
        return Path(self.run_dir) / "manifest.json"

    def save(self):
        self.path().parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: temp then rename.
        tmp = self.path().with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            data = asdict(self)
            data["status"] = self.status.value  # enum -> str
            json.dump(data, f, indent=2, default=str)
        tmp.replace(self.path())

    def set_status(self, new_status: RunStatus, **updates):
        self.status = new_status
        if new_status == RunStatus.RUNNING and self.started_at is None:
            self.started_at = time.time()
        if new_status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.INTERRUPTED):
            self.completed_at = time.time()
            if self.started_at is not None:
                self.duration_s = self.completed_at - self.started_at
        for k, v in updates.items():
            setattr(self, k, v)
        self.save()


def _git_sha_or_none() -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent).decode().strip()
        return out
    except Exception:
        return None


def allocate_run_dir(base: Path, arm: str, seed: int) -> Path:
    """Allocate a UNIQUE run directory.  Will not reuse an existing path."""
    base.mkdir(parents=True, exist_ok=True)
    # 8-char uuid suffix; collision is ~0 but we still assert.
    run_id = f"{arm}_s{seed}_{uuid.uuid4().hex[:8]}"
    run_dir = base / run_id
    if run_dir.exists():
        # Pathological collision: back off with a second uuid.
        run_id = f"{arm}_s{seed}_{uuid.uuid4().hex[:8]}_{uuid.uuid4().hex[:4]}"
        run_dir = base / run_id
    run_dir.mkdir(parents=True, exist_ok=False)   # must not exist
    return run_dir


def build_manifest(run_dir: Path, *, arm: str, seed: int, requested_timesteps: int,
                   env_version: str, reward_cfg: Dict[str, Any], obs_norm: str,
                   log_std_init: float, ppo_cfg: Dict[str, Any], n_envs: int) -> RunManifest:
    mf = RunManifest(
        run_id=run_dir.name, run_dir=str(run_dir),
        arm=arm, seed=seed,
        requested_timesteps=requested_timesteps,
        env_version=env_version,
        reward_cfg=dict(reward_cfg),
        obs_norm=obs_norm,
        log_std_init=log_std_init,
        ppo_cfg=dict(ppo_cfg),
        n_envs=n_envs,
        status=RunStatus.CREATED,
        git_sha=_git_sha_or_none(),
    )
    mf.save()
    return mf


def load_manifest(run_dir: Path) -> RunManifest:
    p = run_dir / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"no manifest.json in {run_dir}")
    with open(p) as f:
        data = json.load(f)
    data["status"] = RunStatus(data["status"])
    mf = RunManifest(**{k: v for k, v in data.items() if k in RunManifest.__dataclass_fields__})
    return mf


def require_normalization_pairing(manifest: RunManifest) -> None:
    """Fail-closed check: if obs_norm=vec_normalize but no artifact is
    paired, raise. Call from the evaluator BEFORE prediction."""
    if manifest.obs_norm == "vec_normalize":
        if manifest.vec_normalize_path is None or not Path(manifest.vec_normalize_path).exists():
            raise FileNotFoundError(
                f"vec_normalize artifact missing for run {manifest.run_id}: "
                f"obs_norm=vec_normalize but vec_normalize_path="
                f"{manifest.vec_normalize_path!r}"
            )
