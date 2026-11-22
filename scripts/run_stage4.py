"""Verify, inventory and run the frozen Stage 4 matrix sequentially."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from rl.checkpoint_metadata import enforce_pairing
from rl.envs import WheelLeggedBalanceEnv
from rl.independent_test import load_suite as load_stage2, validate_suite
from rl.provenance import full_provenance, source_hash
from rl.recovery_suite import load_recovery_suite, validate_recovery_suite
from rl.reset_distribution import validate_training_support
from rl.robustness_test import load_suite as load_stage3, validate_robustness
from rl.stage4 import (
    ACTUAL, ARMS, BASE_CONFIG_SHA256, CONFIG, JOBS, MODEL_SHA1, REQUESTED,
    REQUIRED_CHECKPOINTS, ROLLOUT_SIZE, ROOT, SELECTION_SHA1, UPDATES,
    frozen_training_config, stage4_config_hash, verify_training_config,
)

RUNS = ROOT / "runs"
STAGE2_SHA256 = "fb252a50a95b85666c6c484fb20c2bfe25af68c206382d959b122f2901d243c2"
STAGE3_SHA256 = "27a39f3610cabdaeb77a660a083e471b25d269ac85d09221bbc8c51801556ce9"
THREADS = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def read(path):
    return json.loads(path.read_text())


def child_command(arm, seed):
    return [sys.executable, "-u", "-m", "rl.train_ppo", "--config", str(CONFIG),
            "--arm", arm, "--seed", str(seed), "--total-timesteps", str(REQUESTED),
            "--reset-distribution", ARMS[arm], "--require-valid-evidence"]


def verify_completed(path, arm, seed, expected_source, *, cfg=None, required_extra=None,
                     requested=REQUESTED, updates_expected=UPDATES, required_checkpoints=REQUIRED_CHECKPOINTS):
    manifest = read(path / "manifest.json")
    if cfg is None:
        cfg = frozen_training_config(arm)
    extra = manifest["extra"]
    if required_extra is None:
        required_extra = {"reset_distribution": ARMS[arm], "stage4_config_sha256": stage4_config_hash(cfg)}
    actual = updates_expected * ROLLOUT_SIZE
    if ((manifest["arm"], manifest["seed"], manifest["status"]) != (arm, seed, "COMPLETED")
            or (manifest["requested_timesteps"], manifest["actual_timesteps"],
                manifest["updates_completed"], manifest["rollouts_completed"]) !=
               (requested, actual, updates_expected, updates_expected)
            or manifest["reward_cfg"] != cfg["reward"] or manifest["ppo_cfg"] != cfg["ppo"]
            or manifest["n_envs"] != cfg["training"]["n_envs"]
            or manifest["env_version"] != "v2" or manifest["obs_norm"] != "none"
            or manifest["vec_normalize_path"] is not None
            or extra["heldout_suite_fingerprint"] != SELECTION_SHA1
            or extra["provenance"]["source_hash"] != expected_source
            or extra["provenance"]["mjcf_hash"] != MODEL_SHA1
            or extra["nan_or_inf_params"] != 0
            or any(extra.get(k) != v for k, v in required_extra.items())):
        raise ValueError(f"Invalid manifest: {path}")
    report = read(path / "selection_report.json")
    scores = report["scores_ordered"]
    if (not report["selected"] or not scores
            or any(s["rejection_reason"] is not None for s in scores)
            or {s["checkpoint_path"] for s in scores} != set(manifest["checkpoint_paths"])):
        raise ValueError(f"Invalid selection report: {path}")
    checkpoints = {f"update{u}": path / f"checkpoints/post_update_{u:05d}.zip"
                   for u in required_checkpoints}
    checkpoints.update(final=path / "model_final.zip", best=path / "best/model.zip")
    for label, checkpoint in checkpoints.items():
        md = enforce_pairing(checkpoint, cli_env_version="v2", cli_obs_norm="none")
        updates = md["completed_optimizer_updates"]
        expected_updates = int(label.removeprefix("update")) if label.startswith("update") else updates_expected
        if (not md.get("model_sha1") or md["training_seed"] != seed or md["reward_cfg"] != cfg["reward"]
                or md["ppo_cfg"] != cfg["ppo"] or md["heldout_suite_fingerprint"] != SELECTION_SHA1
                or md["collected_transitions"] != updates * ROLLOUT_SIZE
                or (label != "best" and updates != expected_updates)
                or any(md["extra"].get(k) != v for k, v in required_extra.items())):
            raise ValueError(f"Invalid checkpoint metadata: {checkpoint}")
        if label != "best" and str(checkpoint) not in manifest["checkpoint_paths"]:
            raise ValueError(f"Checkpoint missing from manifest: {checkpoint}")
    best = enforce_pairing(checkpoints["best"])
    selected = enforce_pairing(Path(report["selected"]))
    if (str(checkpoints["best"]) != manifest["best_checkpoint_path"]
            or best["model_sha1"] != selected["model_sha1"]
            or best["completed_optimizer_updates"] != selected["completed_optimizer_updates"]):
        raise ValueError(f"Invalid best-checkpoint pairing: {path}")
    episode_logs = sorted((path / "episodes").glob("*.monitor.csv"))
    if len(episode_logs) != manifest["n_envs"] or any(file.stat().st_size == 0 for file in episode_logs):
        raise ValueError(f"Missing episode statistics: {path}")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    event_dir, = (path / "tensorboard").glob("PPO_*")
    event = EventAccumulator(str(event_dir)).Reload()
    update_steps = list(range(ROLLOUT_SIZE, actual + 1, ROLLOUT_SIZE))
    for name in ("train/approx_kl", "train/value_loss", "train/clip_fraction",
                 "train/explained_variance", "env/physical_sat_frac", "rollout/ep_rew_mean"):
        points = event.Scalars(name)
        if [p.step for p in points] != update_steps or any(not math.isfinite(p.value) for p in points):
            raise ValueError(f"Invalid optimizer or episode telemetry {name}: {path}")
    return manifest


def inventory(expected_source):
    completed = {}
    for arm in ARMS:
        for path in sorted(RUNS.glob(f"{arm}_s*")):
            manifest = read(path / "manifest.json")
            key = (arm, manifest["seed"])
            if key not in JOBS:
                raise ValueError(f"Unexpected Stage 4 run: {path}")
            if manifest["status"] != "COMPLETED":
                raise RuntimeError(f"Preserved {manifest['status']} run; review replacement before dispatch: {path}")
            if key in completed:
                raise ValueError(f"Duplicate completed Stage 4 job: {key}")
            completed[key] = verify_completed(path, *key, expected_source)
    return completed


def preflight():
    for file, expected in (("stage2_test_v1.json", STAGE2_SHA256),
                           ("stage3_robustness_v1.json", STAGE3_SHA256)):
        if hashlib.sha256(CONFIG.with_name(file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Historical suite changed: {file}")
    cfgs = {}
    for arm in ARMS:
        cfg = frozen_training_config(arm)
        verify_training_config(arm, JOBS[0][1], REQUESTED, cfg)
        cfgs[arm] = stage4_config_hash(cfg)
    bundle = load_recovery_suite()
    stage2, stage3 = load_stage2(), load_stage3()
    env = WheelLeggedBalanceEnv()
    available_memory = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                                if line.startswith("MemAvailable:"))) * 1024
    free_disk = shutil.disk_usage(RUNS).free
    if min(available_memory, free_disk) < 2**30:
        raise RuntimeError("Stage 4 requires at least 1 GiB available RAM and free disk")
    return {
        "provenance": full_provenance(), "base_config_sha256": BASE_CONFIG_SHA256,
        "frozen_configs": cfgs, "selection_sha1": SELECTION_SHA1,
        "stage2_sha256": stage2["sha256"], "stage3_sha256": stage3["sha256"],
        "recovery_sha256": bundle["sha256"], "training_support": validate_training_support(env),
        "stage2_support": validate_suite(env, stage2), "stage3_support": validate_robustness(env, stage3),
        "recovery_support": validate_recovery_suite(env, bundle),
        "memory_available_bytes": available_memory, "disk_free_bytes": free_disk,
        "cpu_threads": THREADS, "transition_plan": [REQUESTED, ACTUAL, UPDATES],
    }


def save_summary(path, summary):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run(log_dir, preflight_result, completed, *, stage=4, jobs=JOBS,
        command=None, verify=None):
    command = command or child_command
    verify = verify or verify_completed
    summary = {"stage": stage, "preflight": preflight_result, "results": []}
    summary_path = log_dir / "summary.json"
    expected_source = preflight_result["provenance"]["source_hash"]
    child_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    child_env.update(THREADS, PYTHONNOUSERSITE="1", MUJOCO_GL="disable")
    for arm, seed in jobs:
        if source_hash() != expected_source:
            raise RuntimeError(f"Stage {stage} source changed after preflight")
        key = (arm, seed)
        row = {"arm": arm, "seed": seed}
        summary["results"].append(row)
        if key in completed:
            row.update(status="COMPLETED", reused=True, run_dir=completed[key]["run_dir"])
            save_summary(summary_path, summary)
            continue
        logfile = log_dir / f"{arm}_s{seed}.log"
        row.update(status="RUNNING", reused=False, log_path=str(logfile))
        save_summary(summary_path, summary)
        cmd = command(arm, seed)
        print("Launching", " ".join(cmd), flush=True)
        start = time.monotonic()
        try:
            with logfile.open("x") as stream:
                proc = subprocess.run(cmd, cwd=ROOT, env=child_env, stdout=stream, stderr=subprocess.STDOUT)
            row["wall_seconds"] = time.monotonic() - start
            row["returncode"] = proc.returncode
            for line in logfile.read_text().splitlines():
                if line.startswith("[train_ppo] run_dir = "):
                    row["run_dir"] = line.split(" = ", 1)[1]
                    break
            if proc.returncode:
                raise RuntimeError(f"Training exited {proc.returncode}: {logfile}")
            if source_hash() != expected_source:
                raise RuntimeError(f"Stage {stage} source changed during training")
            verify(Path(row["run_dir"]), arm, seed, expected_source)
        except Exception as error:
            row.update(status="FAILED", error=str(error))
            save_summary(summary_path, summary)
            raise
        row["status"] = "COMPLETED"
        save_summary(summary_path, summary)
        print(f"Verified {arm}, seed {seed} in {row['wall_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    with (RUNS / ".stage4.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = preflight()
        completed = inventory(result["provenance"]["source_hash"])
        print(json.dumps(result, indent=2), flush=True)
        for arm, seed in JOBS:
            print("Verified, will reuse:" if (arm, seed) in completed else "Missing:",
                  " ".join(child_command(arm, seed)), flush=True)
        if args.execute:
            log_dir = Path(tempfile.mkdtemp(dir=RUNS, prefix="stage4_execution."))
            print(f"Stage 4 record: {log_dir}", flush=True)
            run(log_dir, result, completed)


if __name__ == "__main__":
    main()
