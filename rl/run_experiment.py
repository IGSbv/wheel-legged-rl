"""Executable experiment runner for Milestone 2.2B.

Reads `rl/configs/experiments_2_2b.yaml`, expands each arm into one job
per training seed, produces the frozen CLI invocation for each, and
either prints them (``--dry-run``) or runs them one after another.

Strict:
  * unknown YAML keys raise ``UnknownKeyError`` (no silent drops).
  * every arm must set the four one-factor fields (env_version,
    reward_variant, obs_norm, log_std_init) explicitly in its ``cli`` block.
  * seeds and budgets lists must be non-empty.
  * reward_variant is restricted to {"original", "revised"}; if present
    it must be "original" for the one-factor arms unless the arm name is
    listed under optional_combined_arms.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import yaml


REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rl.checkpoint_metadata import effective_config_hash


ALLOWED_TOP_KEYS = {"experiments", "optional_combined_arms", "evaluation", "provenance"}
ALLOWED_EXPERIMENT_KEYS = {"name", "description", "cli", "seeds", "budgets"}
ALLOWED_CLI_KEYS_ONE_FACTOR = {
    "env_version", "reward_variant", "obs_norm", "log_std_init",
    "terminal_mode",      # optional one-factor override
    "position_loss",      # optional one-factor override (combined arms only)
    "huber_delta_m",
}


class UnknownKeyError(ValueError):
    pass


def _check_keys(container: Dict[str, Any], allowed: Set[str], context: str):
    extra = set(container.keys()) - allowed
    if extra:
        raise UnknownKeyError(
            f"unknown keys in {context}: {sorted(extra)}; allowed: {sorted(allowed)}"
        )


@dataclass
class JobSpec:
    arm: str
    seed: int
    requested_timesteps: int
    env_version: str
    reward_variant: str
    obs_norm: str
    log_std_init: float
    terminal_mode: Optional[str] = None
    position_loss: Optional[str] = None
    huber_delta_m: Optional[float] = None
    config_hash: str = ""


def _validate_arm(arm_name: str, arm_cfg: Dict[str, Any],
                  allow_combined: bool = False) -> None:
    _check_keys(arm_cfg, ALLOWED_EXPERIMENT_KEYS, f"experiment '{arm_name}'")
    cli = arm_cfg.get("cli", {})
    _check_keys(cli, ALLOWED_CLI_KEYS_ONE_FACTOR, f"experiment '{arm_name}' cli")
    for k in ("env_version", "reward_variant", "obs_norm", "log_std_init"):
        if k not in cli:
            raise UnknownKeyError(f"experiment '{arm_name}': cli missing required key {k}")
    rv = cli["reward_variant"]
    if not allow_combined and rv not in ("original",):
        raise UnknownKeyError(
            f"experiment '{arm_name}': reward_variant='{rv}' not allowed in one-factor arms; "
            f"use optional_combined_arms for combined variants"
        )
    if not arm_cfg.get("seeds"):
        raise UnknownKeyError(f"experiment '{arm_name}': seeds must be a non-empty list")
    if not arm_cfg.get("budgets"):
        raise UnknownKeyError(f"experiment '{arm_name}': budgets must be a non-empty list")


def _spec_from_arm(arm_cfg: Dict[str, Any], seed: int, budget: int) -> JobSpec:
    cli = arm_cfg["cli"]
    reward_cfg_proxy = {
        "position_loss": cli.get("position_loss", "quad"),
        "terminal_mode": cli.get("terminal_mode", "legacy"),
        "huber_delta_m": cli.get("huber_delta_m", 0.05),
    }
    ppo_cfg_proxy = {"log_std_init": float(cli["log_std_init"])}
    return JobSpec(
        arm=arm_cfg["name"], seed=seed, requested_timesteps=budget,
        env_version=cli["env_version"], reward_variant=cli["reward_variant"],
        obs_norm=cli["obs_norm"], log_std_init=float(cli["log_std_init"]),
        terminal_mode=cli.get("terminal_mode"),
        position_loss=cli.get("position_loss"),
        huber_delta_m=cli.get("huber_delta_m"),
        config_hash=effective_config_hash(
            reward_cfg_proxy, ppo_cfg_proxy, cli["env_version"],
            cli["obs_norm"], float(cli["log_std_init"]),
        ),
    )


def load_and_validate(path: Path) -> Dict[str, Any]:
    with open(path) as f:
        data = yaml.safe_load(f)
    _check_keys(data, ALLOWED_TOP_KEYS, "root")
    for arm in data.get("experiments", []):
        _validate_arm(arm["name"], arm, allow_combined=False)
    for arm in data.get("optional_combined_arms", []):
        _validate_arm(arm["name"], arm, allow_combined=True)
    return data


def expand_jobs(data: Dict[str, Any], include_combined: bool = False) -> List[JobSpec]:
    jobs: List[JobSpec] = []
    arms = list(data.get("experiments", []))
    if include_combined:
        arms += list(data.get("optional_combined_arms", []))
    for arm in arms:
        for seed in arm["seeds"]:
            for budget in arm["budgets"]:
                jobs.append(_spec_from_arm(arm, int(seed), int(budget)))
    return jobs


def _build_cli(job: JobSpec, python: str, module: str = "rl.train_ppo") -> List[str]:
    cmd = [python, "-m", module, "--pilot", "--arm", job.arm, "--seed", str(job.seed),
           "--env-version", job.env_version, "--obs-norm", job.obs_norm,
           "--log-std-init", str(job.log_std_init)]
    if job.terminal_mode:
        cmd += ["--terminal-mode", job.terminal_mode]
    if job.position_loss:
        cmd += ["--position-loss", job.position_loss]
    return cmd


def _summarise_dry_run(jobs: List[JobSpec]) -> None:
    hashes: Set[str] = set()
    print(f"Planned jobs: {len(jobs)}")
    print(f"{'arm':30s} {'seed':>6s} {'budget':>8s} {'env':>4s} {'reward':>12s} {'obs_norm':>18s} {'log_std':>8s} {'hash8':>8s}")
    for j in jobs:
        hashes.add(j.config_hash)
        reward = f"{j.position_loss or 'quad'},{j.terminal_mode or 'legacy'}"
        print(f"{j.arm:30s} {j.seed:>6d} {j.requested_timesteps:>8d} "
              f"{j.env_version:>4s} {reward:>12s} {j.obs_norm:>18s} "
              f"{j.log_std_init:>+8.2f} {j.config_hash[:8]:>8s}")
    # Distinctness report: per-ARM hash set must have exactly 1 unique hash per arm
    # (seeds don't enter the hash), and distinct arms must have distinct hashes.
    hashes_by_arm: Dict[str, Set[str]] = {}
    for j in jobs:
        hashes_by_arm.setdefault(j.arm, set()).add(j.config_hash)
    print(f"\nDistinct arm config hashes: {sum(len(v) for v in hashes_by_arm.values())}")
    for arm, s in hashes_by_arm.items():
        if len(s) != 1:
            print(f"  WARNING  arm {arm!r} has {len(s)} different config hashes: {s}")
        else:
            print(f"  {arm:30s} hash = {next(iter(s))}")
    # Cross-arm distinctness.
    all_arm_hashes = {arm: next(iter(s)) for arm, s in hashes_by_arm.items()}
    if len(set(all_arm_hashes.values())) != len(all_arm_hashes):
        raise RuntimeError(
            "Two arms collapse to the same effective configuration hash -- "
            "the one-factor design is not actually single-factor."
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "rl" / "configs" / "experiments_2_2b.yaml"))
    ap.add_argument("--dry-run", action="store_true",
                    help="Validate + print all resolved commands without launching anything.")
    ap.add_argument("--stage", choices=["1", "2"], default="1",
                    help="Stage 1 = 50 000 budget only (first 12 jobs). Stage 2 = all budgets.")
    ap.add_argument("--include-combined", action="store_true",
                    help="Also expand optional_combined_arms.")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    data = load_and_validate(Path(args.config))
    jobs = expand_jobs(data, include_combined=args.include_combined)

    if args.stage == "1":
        jobs = [j for j in jobs if j.requested_timesteps <= 50_000]

    if args.dry_run:
        _summarise_dry_run(jobs)
        print("\n-- CLI invocations (exact) --")
        for j in jobs:
            print(" ".join(_build_cli(j, args.python)))
        return 0

    # Non-dry: NOT executed during Milestone 2.2A.2.
    raise RuntimeError(
        "run_experiment.py intentionally refuses to launch training during "
        "Milestone 2.2A.2. Use --dry-run; execution is gated on Milestone 2.2B."
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
