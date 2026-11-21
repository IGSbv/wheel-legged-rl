"""Executable experiment runner for Milestone 2.2B (release-ready in M2.2A.3).

Modes:
  --dry-run                         Validate + print the resolved commands.
  --list                            Alias for --dry-run.
  --run-arm X --run-seed S --run-budget B
                                    Run exactly ONE job defined by these keys.
  --run-stage 1                     Run the Stage-1 subset (budget <= 50 000)
                                    sequentially, failing early on child failure.

Strict:
  * Unknown YAML keys raise UnknownKeyError.
  * No implicit defaults: every arm must explicitly set env_version,
    reward_variant, obs_norm, log_std_init in its cli block.
  * Every launched child subprocess receives an EXPLICIT --total-timesteps
    N; the runner never relies on --pilot's YAML fallback.
  * Child status (COMPLETED / FAILED) is recorded in a top-level
    ``runs/experiment_<stage>_<ts>.json`` summary and in each run's manifest.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import yaml


REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rl.checkpoint_metadata import effective_config_hash


ALLOWED_TOP_KEYS = {"experiments", "optional_combined_arms", "evaluation", "provenance"}
ALLOWED_EXPERIMENT_KEYS = {"name", "description", "cli", "seeds", "budgets"}
ALLOWED_CLI_KEYS = {
    "env_version", "reward_variant", "obs_norm", "log_std_init",
    "terminal_mode", "position_loss", "huber_delta_m",
}


class UnknownKeyError(ValueError): pass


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


def _validate_arm(arm_name: str, arm_cfg: Dict[str, Any], *, allow_combined: bool):
    _check_keys(arm_cfg, ALLOWED_EXPERIMENT_KEYS, f"experiment '{arm_name}'")
    cli = arm_cfg.get("cli", {})
    _check_keys(cli, ALLOWED_CLI_KEYS, f"experiment '{arm_name}' cli")
    for k in ("env_version", "reward_variant", "obs_norm", "log_std_init"):
        if k not in cli:
            raise UnknownKeyError(f"experiment '{arm_name}': cli missing required key {k}")
    rv = cli["reward_variant"]
    if not allow_combined and rv not in ("original",):
        raise UnknownKeyError(
            f"experiment '{arm_name}': reward_variant='{rv}' not allowed in "
            f"one-factor arms; move to optional_combined_arms"
        )
    if not arm_cfg.get("seeds"):
        raise UnknownKeyError(f"experiment '{arm_name}': seeds empty")
    if not arm_cfg.get("budgets"):
        raise UnknownKeyError(f"experiment '{arm_name}': budgets empty")


def _spec_from_arm(arm_cfg: Dict[str, Any], seed: int, budget: int) -> JobSpec:
    cli = arm_cfg["cli"]
    reward_cfg_proxy = {
        "position_loss": cli.get("position_loss", "quad"),
        "terminal_mode": cli.get("terminal_mode", "legacy"),
        "huber_delta_m": cli.get("huber_delta_m", 0.05),
    }
    ppo_cfg_proxy = {"log_std_init": float(cli["log_std_init"])}
    return JobSpec(
        arm=arm_cfg["name"], seed=int(seed), requested_timesteps=int(budget),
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
    arms = list(data.get("experiments", []))
    if include_combined:
        arms += list(data.get("optional_combined_arms", []))
    jobs: List[JobSpec] = []
    for arm in arms:
        for seed in arm["seeds"]:
            for budget in arm["budgets"]:
                jobs.append(_spec_from_arm(arm, int(seed), int(budget)))
    return jobs


def build_child_cmd(job: JobSpec, python: str) -> List[str]:
    """Explicit command - never relies on --pilot/--smoke YAML defaults."""
    cmd = [
        python, "-m", "rl.train_ppo",
        "--total-timesteps", str(job.requested_timesteps),
        "--arm", job.arm, "--seed", str(job.seed),
        "--env-version", job.env_version,
        "--obs-norm", job.obs_norm,
        "--log-std-init", str(job.log_std_init),
    ]
    if job.requested_timesteps == _STAGE_2_BUDGET and job.arm in _STAGE_2_ARMS:
        cmd.append("--require-valid-evidence")
    if job.terminal_mode:
        cmd += ["--terminal-mode", job.terminal_mode]
    if job.position_loss:
        cmd += ["--position-loss", job.position_loss]
    return cmd


def _print_dry_run_table(jobs: List[JobSpec]):
    print(f"Planned jobs: {len(jobs)}")
    print(f"{'arm':30s} {'seed':>6s} {'budget':>8s} {'env':>4s} {'reward':>12s} "
          f"{'obs_norm':>18s} {'log_std':>8s} {'hash8':>8s}")
    for j in jobs:
        reward = f"{j.position_loss or 'quad'},{j.terminal_mode or 'legacy'}"
        print(f"{j.arm:30s} {j.seed:>6d} {j.requested_timesteps:>8d} "
              f"{j.env_version:>4s} {reward:>12s} {j.obs_norm:>18s} "
              f"{j.log_std_init:>+8.2f} {j.config_hash[:8]:>8s}")
    hashes_by_arm: Dict[str, Set[str]] = {}
    for j in jobs:
        hashes_by_arm.setdefault(j.arm, set()).add(j.config_hash)
    print(f"\nDistinct arm config hashes: {sum(len(v) for v in hashes_by_arm.values())}")
    for arm, s in hashes_by_arm.items():
        if len(s) != 1:
            print(f"  WARNING  arm {arm!r} has {len(s)} different hashes: {s}")
        else:
            print(f"  {arm:30s} hash = {next(iter(s))}")
    all_hashes = {arm: next(iter(s)) for arm, s in hashes_by_arm.items()}
    if len(set(all_hashes.values())) != len(all_hashes):
        raise RuntimeError("Two arms collapse to the same hash; matrix is not single-factor.")


def _execute_job(job: JobSpec, python: str, env: Dict[str, str],
                 log_dir: Path) -> Dict[str, Any]:
    """Launch one child, capture stdout/stderr, return outcome dict."""
    cmd = build_child_cmd(job, python)
    log_dir.mkdir(parents=True, exist_ok=True)   # idempotent; parent already exclusive
    log_path = log_dir / f"{job.arm}_s{job.seed}_b{job.requested_timesteps}.log"
    if log_path.exists():
        # Defensive: never overwrite a prior job's log. The runner directory
        # is already uuid-suffixed so this should not happen; if it does, we
        # suffix the log instead of clobbering.
        import uuid as _uuid
        log_path = log_dir / f"{job.arm}_s{job.seed}_b{job.requested_timesteps}_{_uuid.uuid4().hex[:6]}.log"
    print(f"\n[runner] launching: {' '.join(cmd)}")
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        proc = subprocess.run(cmd, env=env, cwd=str(REPO),
                              stdout=log, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    status = "COMPLETED" if proc.returncode == 0 else "FAILED"
    print(f"[runner] {status} exit={proc.returncode}  wall={wall:.1f}s  log={log_path}")
    return {"job": asdict(job), "status": status, "returncode": proc.returncode,
            "wall_seconds": wall, "log_path": str(log_path)}


_STAGE_1_BUDGET = 50_000
_STAGE_2_BUDGET = 150_000
_STAGE_2_ARMS = {"control_original", "normalized_obs_only"}


def _validate_dispatch_plan(args, data):
    """Fail-fast validation before any child is launched.

    Rules enforced here:
      * --run-stage and --run-arm cannot coexist (different execution modes)
      * --run-stage N forces --stage to the same N (default or matching);
        a mismatch like `--run-stage 1 --stage all` is REJECTED.
      * --run-seed / --run-budget are only meaningful with --run-arm
      * --run-stage 1 maps to budget exactly 50 000 (12 jobs for the
        current matrix); no 150 k / 500 k job may be dispatched under it.
      * Duplicate job identities are rejected.
    """
    # Normalise stage sentinels: None means "not supplied".
    stage_supplied = args.stage_supplied
    run_stage = args.run_stage

    if run_stage is not None and args.run_arm is not None:
        sys.exit("ERROR: --run-stage and --run-arm are mutually exclusive execution modes")

    if run_stage is not None and stage_supplied is not None and stage_supplied != run_stage:
        sys.exit(
            f"ERROR: --run-stage {run_stage} conflicts with --stage {stage_supplied}; "
            f"remove --stage or pass --stage {run_stage}"
        )

    if (args.run_seed is not None or args.run_budget is not None) and args.run_arm is None:
        sys.exit("ERROR: --run-seed/--run-budget require --run-arm")

    # Expand the full plan once and verify job identities are unique.
    jobs = expand_jobs(data, include_combined=args.include_combined)
    identities = [(j.arm, j.seed, j.requested_timesteps) for j in jobs]
    if len(set(identities)) != len(identities):
        from collections import Counter
        dups = [k for k, v in Counter(identities).items() if v > 1]
        sys.exit(f"ERROR: duplicate job identities detected: {dups}")

    # Compute the FILTERED plan (what will actually be shown / executed).
    # When --run-arm selects a single job, the job identity itself selects;
    # the stage filter is not applied so that budgets outside Stage 1 can be
    # requested explicitly via --run-budget.
    if args.run_arm is not None:
        effective_stage = "single_job"
    else:
        effective_stage = run_stage if run_stage is not None else (stage_supplied or "1")
        if effective_stage == "1":
            jobs = [j for j in jobs if j.requested_timesteps == _STAGE_1_BUDGET]
        elif effective_stage == "all":
            pass   # keep all
        elif effective_stage in {"2", "3"}:
            jobs = [j for j in jobs
                    if j.requested_timesteps == _STAGE_2_BUDGET and j.arm in _STAGE_2_ARMS]
        else:
            sys.exit(f"ERROR: unknown stage {effective_stage!r}")

    # Final sanity: Stage 1 must contain exactly 4 arms * 3 seeds = 12 jobs.
    if run_stage == "1":
        if len(jobs) != 12:
            sys.exit(
                f"ERROR: Stage 1 must contain exactly 12 jobs (4 arms * 3 seeds); "
                f"got {len(jobs)}. Check experiments_2_2b.yaml."
            )
    if effective_stage == "2":
        expected = {(arm, seed, _STAGE_2_BUDGET)
                    for arm in _STAGE_2_ARMS for seed in (42, 43, 44)}
        if {(j.arm, j.seed, j.requested_timesteps) for j in jobs} != expected:
            sys.exit("ERROR: Stage 2 requires the six matched 150k jobs")
    if effective_stage == "3":
        expected = {(arm, seed, _STAGE_2_BUDGET)
                    for arm in _STAGE_2_ARMS for seed in range(45, 50)}
        if {(j.arm, j.seed, j.requested_timesteps) for j in jobs} != expected:
            sys.exit("ERROR: Stage 3 requires exactly the ten paired 150k jobs")
    return jobs, effective_stage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true",
                    help="Alias for --dry-run (print resolved jobs).")
    # NB: default=None so we can detect "not supplied" and reject conflicts
    # with --run-stage. The effective default is still "1".
    ap.add_argument("--stage", choices=["1", "2", "3", "all"], default=None,
                    dest="stage_supplied")
    ap.add_argument("--include-combined", action="store_true")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--run-arm", type=str, default=None,
                    help="Run exactly one job specified by --run-arm/--run-seed/--run-budget.")
    ap.add_argument("--run-seed", type=int, default=None)
    ap.add_argument("--run-budget", type=int, default=None)
    ap.add_argument("--run-stage", type=str, default=None, choices=["1", "2", "3"],
                    help="Run the selected stage sequentially.")
    args = ap.parse_args()

    stage3 = (args.run_stage or args.stage_supplied) == "3"
    default_matrix = "experiments_stage3.yaml" if stage3 else "experiments_2_2b.yaml"
    data = load_and_validate(args.config or REPO / "rl" / "configs" / default_matrix)
    jobs, effective_stage = _validate_dispatch_plan(args, data)

    if args.dry_run or args.list:
        _print_dry_run_table(jobs)
        print("\n-- CLI invocations (exact) --")
        for j in jobs:
            print(" ".join(build_child_cmd(j, args.python)))
        return 0

    # Log the complete plan BEFORE launching any child.
    print(f"[runner] effective_stage = {effective_stage}  "
          f"(requested: stage={args.stage_supplied!r}, run_stage={args.run_stage!r})")
    print(f"[runner] dispatch plan: {len(jobs)} jobs:")
    for j in jobs:
        print(f"  {j.arm:30s} seed={j.seed:>3d} budget={j.requested_timesteps:>7d}")

    # Child environment: strip PYTHONPATH (ROS leak protection), keep rest.
    child_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    child_env["PYTHONNOUSERSITE"] = "1"
    child_env["MUJOCO_GL"] = "disable"

    # Unique runner log directory via UUID suffix (Defect 4: avoid collisions).
    import uuid
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_id = f"experiment_{ts}_{uuid.uuid4().hex[:8]}"
    log_dir = REPO / "runs" / run_id
    log_dir.mkdir(parents=True, exist_ok=False)        # atomic exclusive

    # --- Single job -------------------------------------------------------
    if args.run_arm is not None:
        if args.run_seed is None or args.run_budget is None:
            raise SystemExit("--run-arm requires --run-seed and --run-budget")
        matched = [j for j in jobs
                   if j.arm == args.run_arm and j.seed == args.run_seed
                   and j.requested_timesteps == args.run_budget]
        if not matched:
            raise SystemExit(
                f"no job matches arm={args.run_arm} seed={args.run_seed} "
                f"budget={args.run_budget}"
            )
        if len(matched) > 1:
            raise SystemExit(f"multiple jobs match ({len(matched)}); ambiguous")
        outcome = _execute_job(matched[0], args.python, child_env, log_dir)
        summary = {"stage": "single", "results": [outcome]}
        (log_dir / "summary.json").parent.mkdir(parents=True, exist_ok=True)
        summary_path = log_dir / "summary.json"
        if summary_path.exists():
            # Defence in depth: the runner directory is uuid-suffixed and
            # was created with mkdir(exist_ok=False), so this should be
            # unreachable; fail loudly rather than overwrite.
            sys.exit(f"ERROR: summary.json already exists at {summary_path}")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        return 0 if outcome["status"] == "COMPLETED" else 1

    # --- Stage sweep ------------------------------------------------------
    if args.run_stage is not None:
        outcomes = []
        for job in jobs:
            outcome = _execute_job(job, args.python, child_env, log_dir)
            outcomes.append(outcome)
            if outcome["status"] == "FAILED":
                print(f"[runner] stopping stage sweep on first FAILED child.")
                break
        summary = {"stage": args.run_stage, "results": outcomes}
        (log_dir / "summary.json").parent.mkdir(parents=True, exist_ok=True)
        summary_path = log_dir / "summary.json"
        if summary_path.exists():
            # Defence in depth: the runner directory is uuid-suffixed and
            # was created with mkdir(exist_ok=False), so this should be
            # unreachable; fail loudly rather than overwrite.
            sys.exit(f"ERROR: summary.json already exists at {summary_path}")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        failed = [o for o in outcomes if o["status"] == "FAILED"]
        return 1 if failed else 0

    raise SystemExit(
        "no action: pass --dry-run OR --run-arm/--run-seed/--run-budget OR "
        "--run-stage 1"
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
