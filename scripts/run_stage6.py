"""Preflight and sequential execution of the six-job residual pilot."""

import argparse
import fcntl
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

from rl.envs import WheelLeggedBalanceEnv
from rl.stage6 import (
    ACTUAL, ARMS, CHECKPOINT_BASE, CONFIG, JOBS, PROTOCOL, REQUESTED, RESET_PROFILE,
    ROLLOUT_SIZE, ROOT, SMOKE_BASE, SMOKE_JOB, SMOKE_PROTOCOL, UPDATES,
    config_hash, frozen_training_config, verify_training_config,
)
from rl.stage6_suite import load_suite, validate_recovery_suite
from scripts import run_stage4, run_stage5

RUNS = ROOT / "runs"
RELEASE_CHECKS = ("physics", "rl", "parity", "smoke", "authority", "stage5_audit")


def command(arm, seed, protocol=PROTOCOL, evidence=None):
    budget = ROLLOUT_SIZE if protocol == SMOKE_PROTOCOL else REQUESTED
    cmd = [sys.executable, "-u", "-m", "rl.train_ppo", "--config", str(CONFIG),
            "--arm", arm, "--seed", str(seed), "--total-timesteps", str(budget),
            "--reset-distribution", RESET_PROFILE, "--reset-protocol", protocol,
            "--residual-limit-nm", str(ARMS[arm]), "--require-valid-evidence"]
    if evidence is not None:
        cmd += ["--stage6-evidence", str(evidence.resolve())]
    return cmd


def verify_telemetry(path, limit, transitions):
    count = 0
    with gzip.open(path / "residual_actions.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            count += 1
            raw, bounded = row["network_action"], row["bounded_action"]
            baseline, residual, command_nm = (row[key] for key in ("lqr_nm", "residual_nm", "command_nm"))
            total = baseline + residual
            left, right = row["left_nm"], row["right_nm"]
            if (row["transition"] != count or abs(baseline) > 8
                    or not all(math.isfinite(value) for value in (raw, baseline, left, right, row["x_m"], row["vx_m_s"]))
                    or bounded != max(-1., min(raw, 1.)) or residual != limit * bounded
                    or row["residual_x_sign"] != np.sign(residual * row["x_m"])
                    or row["residual_vx_sign"] != np.sign(residual * row["vx_m_s"])
                    or row["residual_was_clipped"] != (raw != bounded)
                    or total != row["unclipped_total_nm"] or command_nm != max(-8., min(total, 8.))
                    or row["total_was_clipped"] != (command_nm != total)
                    or not (math.isclose(left, command_nm, abs_tol=1e-10) and math.isclose(right, command_nm, abs_tol=1e-10))
                    or row["actuator_saturated"] != (max(abs(left), abs(right)) >= 7.999)):
                raise ValueError(f"Invalid residual telemetry at {path}, transition {count}")
    if count != transitions:
        raise ValueError(f"Wrong residual telemetry count in {path}: {count}")


def verify_completed(path, arm, seed, source, protocol=PROTOCOL):
    smoke = protocol == SMOKE_PROTOCOL
    cfg = frozen_training_config(arm)
    budget, updates = (ROLLOUT_SIZE, 1) if smoke else (REQUESTED, UPDATES)
    extra = verify_training_config(arm, seed, budget, cfg, protocol)
    manifest = run_stage4.verify_completed(
        path, arm, seed, source, cfg=cfg, required_extra=extra, requested=budget,
        updates_expected=updates, required_checkpoints=(updates,),
    )
    run_stage5.verify_reset_logs(path, "position_velocity_reset", seed, manifest["n_envs"])
    verify_telemetry(path, ARMS[arm], manifest["actual_timesteps"])
    return manifest


def inventory(source):
    completed = {}
    for path in sorted(CHECKPOINT_BASE.glob("*")):
        manifest = run_stage4.read(path / "manifest.json")
        key = (manifest["arm"], manifest["seed"])
        if key not in JOBS or key in completed:
            raise ValueError(f"Unexpected or duplicate Stage 6 job: {path}")
        if manifest["status"] != "COMPLETED":
            raise RuntimeError(f"Preserved Stage 6 {manifest['status']} job: {path}")
        completed[key] = verify_completed(path, *key, source)
    return completed


def preflight():
    result = run_stage5.preflight()
    fingerprints, common = {}, None
    for arm, seed in JOBS:
        cfg = frozen_training_config(arm)
        verify_training_config(arm, seed, REQUESTED, cfg, PROTOCOL)
        fingerprints[arm] = config_hash(cfg)
        del cfg["env"]["residual_limit_nm"]
        if common is not None and cfg != common:
            raise ValueError("Stage 6 non-amplitude settings differ")
        common = cfg
    if len(set(JOBS)) != 6 or ACTUAL * len(JOBS) != 319488:
        raise ValueError("Stage 6 matrix or budget changed")
    env = WheelLeggedBalanceEnv()
    for side in ("left", "right"):
        actuator = env.model.actuator(f"wheel_{side}_act")
        np.testing.assert_array_equal(actuator.ctrlrange, [-8, 8])
        np.testing.assert_array_equal(actuator.forcerange, [-8, 8])
        np.testing.assert_array_equal(actuator.gear, [1, 0, 0, 0, 0, 0])
    if env.env_cfg.control_hz != 100 or env.sim_dt != .002 or env.sim_steps_per_action != 5:
        raise ValueError("Stage 6 control timing changed")
    suite = load_suite()
    return {**result, "pilot_configs": fingerprints, "pilot_jobs": len(JOBS),
            "pilot_per_job": [REQUESTED, ACTUAL, UPDATES], "pilot_transitions": ACTUAL*len(JOBS),
            "pilot_suite_sha256": suite["sha256"], "pilot_support": validate_recovery_suite(env, suite)}


def require_release(path, preflight_result):
    release = run_stage4.read(path)
    if (release["decision"] != "GO" or release["source_sha1"] != preflight_result["provenance"]["source_hash"]
            or release["suite_sha256"] != preflight_result["pilot_suite_sha256"]
            or set(release["checks"]) != set(RELEASE_CHECKS)):
        raise ValueError("Stage 6 release evidence is missing or stale")
    for name, record in release["checks"].items():
        check = Path(record["path"])
        if record["status"] != "PASS" or hashlib.sha256(check.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Stage 6 release evidence changed: {name}")
    check_parity(Path(release["checks"]["parity"]["path"]), preflight_result)
    return release


def check_parity(path, preflight_result):
    parity = run_stage4.read(path)
    if (parity["status"] != "PASS" or parity["max_difference"] != 0
            or parity["source_sha1"] != preflight_result["provenance"]["source_hash"]
            or parity["suite_sha256"] != preflight_result["pilot_suite_sha256"] or parity["amplitudes_nm"] != list(ARMS.values())
            or {key: row["states"] for key, row in parity["groups"].items()}
               != {"selection15": 15, "stage5_confirmation64": 64, "stage4_recovery72": 72,
                   "stage3_nominal32": 32, "stage3_representative8": 8, "stage6_recovery80": 80}):
        raise ValueError("Stage 6 zero-residual parity gate failed")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", type=Path, metavar="RELEASE_JSON")
    mode.add_argument("--smoke", type=Path, metavar="PARITY_JSON")
    args = parser.parse_args()
    with (RUNS / ".stage6.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = preflight()
        print(json.dumps(result, indent=2), flush=True)
        if args.smoke:
            check_parity(args.smoke, result)
            source = result["provenance"]["source_hash"]
            if any((SMOKE_BASE / source).glob("*")):
                raise RuntimeError("Stage 6 smoke artifacts already exist")
            log_dir = Path(tempfile.mkdtemp(dir=RUNS, prefix="stage6_smoke."))
            print(f"Stage 6 smoke record: {log_dir}", flush=True)
            run_stage4.run(log_dir, result, {}, stage="6-smoke", jobs=(SMOKE_JOB,),
                           command=lambda *job: command(*job, protocol=SMOKE_PROTOCOL, evidence=args.smoke),
                           verify=lambda *job: verify_completed(*job, protocol=SMOKE_PROTOCOL))
            return
        completed = inventory(result["provenance"]["source_hash"])
        for arm, seed in JOBS:
            print("Verified, will reuse:" if (arm, seed) in completed else "Missing:", " ".join(command(arm, seed, evidence=args.execute)))
        if args.execute:
            result["release_gate"] = require_release(args.execute, result)
            log_dir = Path(tempfile.mkdtemp(dir=RUNS, prefix="stage6_execution."))
            print(f"Stage 6 record: {log_dir}", flush=True)
            run_stage4.run(log_dir, result, completed, stage=6, jobs=JOBS,
                           command=lambda *job: command(*job, evidence=args.execute), verify=verify_completed)


if __name__ == "__main__":
    main()
