"""Validate and dispatch the frozen Stage 5 experiment sequentially."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
from itertools import product
from pathlib import Path
import sys
import tempfile

import mujoco
import numpy as np

from rl.confirmation_suite import load_confirmation_suite, validate_confirmation_suite, validate_hard_joint_limits
from rl.envs import WheelLeggedBalanceEnv
from rl.reset_distribution import (
    AXLE_SPEEDS_M_S, FACTORIAL_RESETS, POSITION_OFFSETS_M, apply_rolling_state, validate_rolling_state,
)
from rl.stage5 import (
    ACTUAL, ARMS, CHECKPOINT_BASE, CONFIG, JOBS, PROTOCOL, REQUESTED, REQUIRED_CHECKPOINTS,
    ROLLOUT_SIZE, ROOT, SMOKE_BASE, SMOKE_JOB, SMOKE_PROTOCOL, UPDATES,
    config_hash, frozen_training_config, reset_category, verify_training_config,
)
from scripts import run_stage4

RUNS = ROOT / "runs"
STAGE4_SOURCE = "95ceac98b37474ede02ed7cbf30e50d68a791f7b"
STAGE4_SUITE_BYTES = "ed6b5a7b464a827e9020cfc8ce4bdc28327bc4190770df8dfb8ce66b2dd07b4c"


def child_command(arm, seed, protocol=PROTOCOL):
    budget = ROLLOUT_SIZE if protocol == SMOKE_PROTOCOL else REQUESTED
    return [sys.executable, "-u", "-m", "rl.train_ppo", "--config", str(CONFIG),
            "--arm", arm, "--seed", str(seed), "--total-timesteps", str(budget),
            "--reset-distribution", ARMS[arm], "--reset-protocol", protocol, "--require-valid-evidence"]


def verify_reset_logs(path, arm, seed, n_envs):
    files = sorted((path / "initial_states").glob("env_*.jsonl"))
    if len(files) != n_envs:
        raise ValueError(f"Missing initial-state logs in {path}")
    use_pos, use_vel = FACTORIAL_RESETS.get(ARMS[arm], (False, False))
    counts = {}
    for index, file in enumerate(files):
        with (path / "episodes" / f"{file.stem}.monitor.csv").open() as stream:
            next(stream)
            episode_count = sum(1 for _ in csv.DictReader(stream))
        starts = [json.loads(line) for line in file.read_text().splitlines()]
        if len(starts) != episode_count + 1 or starts[0]["seed"] != seed + index:
            raise ValueError(f"Reset and episode logs are misaligned: {file}")
        for i, row in enumerate(starts):
            offset, speed = row["position_offset_m"], row["axle_speed_m_s"]
            name = row["category"]
            if (row["reset_index"] != i or name != reset_category(offset, speed)
                    or offset not in (POSITION_OFFSETS_M if use_pos else (0.0,))
                    or speed not in (AXLE_SPEEDS_M_S if use_vel else (0.0,))
                    or not all(math.isfinite(v) for v in row["qpos"] + row["qvel"] + [row["pitch_rad"]])
                    or row["qvel"][4] != 0.0 or not math.isclose(row["qvel"][0], speed, abs_tol=1e-10)):
                raise ValueError(f"Invalid initial-state record: {file}, reset {i}")
            counts[name] = counts.get(name, 0) + 1
    return counts


def verify_completed(path, arm, seed, source, protocol=PROTOCOL):
    smoke = protocol == SMOKE_PROTOCOL
    cfg = frozen_training_config(arm)
    budget = ROLLOUT_SIZE if smoke else REQUESTED
    meta = verify_training_config(arm, seed, budget, cfg, protocol)
    manifest = run_stage4.verify_completed(
        path, arm, seed, source, cfg=cfg, required_extra=meta, requested=budget,
        updates_expected=1 if smoke else UPDATES, required_checkpoints=(1,) if smoke else REQUIRED_CHECKPOINTS,
    )
    verify_reset_logs(path, arm, seed, manifest["n_envs"])
    return manifest


def inventory(source):
    completed = {}
    for path in sorted(CHECKPOINT_BASE.glob("*")):
        manifest = run_stage4.read(path / "manifest.json")
        key = (manifest["arm"], manifest["seed"])
        if key not in JOBS or key in completed:
            raise ValueError(f"Unexpected or duplicate Stage 5 job: {path}")
        if manifest["status"] != "COMPLETED":
            raise RuntimeError(f"Preserved Stage 5 {manifest['status']} job: {path}")
        completed[key] = verify_completed(path, *key, source)
    return completed


def physical_training_check(env):
    loads, deepest, max_x = [], 0.0, 0.0
    for pitch, offset, speed in product(np.linspace(-3., 3., 13), POSITION_OFFSETS_M, AXLE_SPEEDS_M_S):
        env.reset(options={"init_pitch_rad": np.radians(pitch)})
        x_m = env.data.joint("root").qpos[0] + offset
        if offset or speed:
            apply_rolling_state(env.model, env.data, x_m, speed, 0.)
            mujoco.mj_forward(env.model, env.data)
        validate_hard_joint_limits(env)
        lo, hi, penetration = validate_rolling_state(env, x_m, speed, 0.)
        loads.extend((lo, hi))
        deepest, max_x = min(deepest, penetration), max(max_x, abs(x_m))
    if max_x >= .1:
        raise ValueError("Stage 5 training has an over-limit initial X")
    return {"states_checked": len(loads)//2, "min_load_N": min(loads), "max_load_N": max(loads),
            "min_contact_distance_m": deepest, "max_initial_abs_x_m": max_x}


def preflight():
    result = run_stage4.preflight()
    if hashlib.sha256(CONFIG.with_name("stage4_recovery_v1.json").read_bytes()).hexdigest() != STAGE4_SUITE_BYTES:
        raise ValueError("Stage 4 recovery suite file changed")
    config_hashes, base = {}, None
    for arm, seed in JOBS:
        cfg = frozen_training_config(arm)
        verify_training_config(arm, seed, REQUESTED, cfg, PROTOCOL)
        config_hashes[arm] = config_hash(cfg)
        del cfg["env"]["reset_distribution"]
        if base is not None and cfg != base:
            raise ValueError("A Stage 5 arm changed a non-reset setting")
        base = cfg
    if len(set(config_hashes.values())) != 4 or len(set(JOBS)) != 20 or len(JOBS) * ACTUAL != 3_031_040:
        raise ValueError("Stage 5 matrix or budget changed")
    env = WheelLeggedBalanceEnv()
    confirmation = load_confirmation_suite()
    return {**result, "stage4_archived_source_sha1": STAGE4_SOURCE, "frozen_configs": config_hashes,
            "training_support": physical_training_check(env), "confirmation_sha256": confirmation["sha256"],
            "confirmation_support": validate_confirmation_suite(env, confirmation),
            "planned_jobs": len(JOBS), "planned_transitions": len(JOBS) * ACTUAL}


def require_release(path, preflight_result):
    release = run_stage4.read(path)
    if (release["decision"] != "GO" or release["source_sha1"] != preflight_result["provenance"]["source_hash"]
            or release["confirmation_sha256"] != preflight_result["confirmation_sha256"]
            or set(release["checks"]) != {"physics", "rl", "smoke", "stage4_audit"}):
        raise ValueError("Stage 5 release evidence is missing or stale")
    for row in release["checks"].values():
        if row["status"] != "PASS" or hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Stage 5 release check failed or its evidence changed")
    return release


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", type=Path, metavar="RELEASE_JSON")
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with (RUNS / ".stage5.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = preflight()
        print(json.dumps(result, indent=2), flush=True)
        if args.smoke:
            if any(SMOKE_BASE.glob("*")):
                raise RuntimeError("Stage 5 smoke artifacts already exist")
            log_dir = Path(tempfile.mkdtemp(dir=RUNS, prefix="stage5_smoke."))
            print(f"Stage 5 smoke record: {log_dir}", flush=True)
            run_stage4.run(log_dir, result, {}, stage="5-smoke", jobs=(SMOKE_JOB,),
                           command=lambda *job: child_command(*job, protocol=SMOKE_PROTOCOL),
                           verify=lambda *job: verify_completed(*job, protocol=SMOKE_PROTOCOL))
            return
        completed = inventory(result["provenance"]["source_hash"])
        for arm, seed in JOBS:
            print("Verified, will reuse:" if (arm, seed) in completed else "Missing:",
                  " ".join(child_command(arm, seed)), flush=True)
        if args.execute:
            result["release_gate"] = require_release(args.execute, result)
            log_dir = Path(tempfile.mkdtemp(dir=RUNS, prefix="stage5_execution."))
            print(f"Stage 5 record: {log_dir}", flush=True)
            run_stage4.run(log_dir, result, completed, stage=5, jobs=JOBS,
                           command=child_command, verify=verify_completed)


if __name__ == "__main__":
    main()
