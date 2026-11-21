"""Replay frozen Stage 2 and Stage 3 artifacts after replication finishes."""

import argparse
import csv
import json
from pathlib import Path

import torch
import yaml
from stable_baselines3 import PPO
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from controllers.balance_controller import BalanceGains
from rl.checkpoint_metadata import read_metadata
from rl.evaluate import _build_env_from_resolved, ObservationPreprocessor
from rl.heldout_suite import HELDOUT_SUITE_V2_FINGERPRINT, HeldoutState
from rl.independent_test import load_suite as load_compatibility_suite
from rl.policies import LQRPolicy
from rl.robustness_test import load_suite
from scripts.evaluate_stage2 import CONFIG, ROOT, assess, replay_config, run_directory

STAGE2 = ROOT / "runs/experiment_20261121_150758_fd3574c0/summary.json"
ARMS = ("control_original", "normalized_obs_only")


def freeze_runs(summary, seeds):
    rows = json.loads(summary.read_text())["results"]
    expected = {(arm, seed) for arm in ARMS for seed in seeds}
    if (len(rows) != len(expected) or {(r["job"]["arm"], r["job"]["seed"]) for r in rows} != expected
            or any(r["status"] != "COMPLETED" for r in rows)):
        raise ValueError(f"Invalid completed matrix {summary}")
    snapshots = []
    for row in rows:
        path = run_directory(row)
        manifest = json.loads((path / "manifest.json").read_text())
        report = json.loads((path / "selection_report.json").read_text())
        if ((manifest["requested_timesteps"], manifest["actual_timesteps"],
             manifest["updates_completed"]) != (150000, 151552, 37)
                or manifest["extra"]["heldout_suite_fingerprint"] != HELDOUT_SUITE_V2_FINGERPRINT
                or any(s["rejection_reason"] is not None for s in report["scores_ordered"])):
            raise ValueError(f"Invalid training or checkpoint evidence in {path}")
        checkpoints = {}
        for label, checkpoint in (
            ("update13", path / "checkpoints/post_update_00013.zip"),
            ("final", path / "checkpoints/post_update_00037.zip"),
            ("best", path / "best/model.zip"),
        ):
            md = read_metadata(checkpoint)
            checkpoints[label] = {"path": str(checkpoint), "metadata": md}
        snapshots.append({"run": str(path), "manifest": manifest, "checkpoints": checkpoints,
                          "selected": report["selected"], "runner_seconds": row["wall_seconds"]})
    return snapshots


def scenarios(bundle, group=None):
    return [(HeldoutState(**row["condition"]), (row["qpos"], row["qvel"]))
            for row in bundle["states"] if group is None or row["group"] == group]


def compare(env, policy, conditions):
    result = assess(env, policy, conditions)
    rows = result["episodes"]
    result["summary"]["pitch_failures"] = sum(
        any(r.startswith("per_step_window_pitch") for r in episode["reasons"]) for episode in rows
    )
    return result


def evaluate_run(snapshot, cfg, suites):
    directory = Path(snapshot["run"])
    for checkpoint in snapshot["checkpoints"].values():
        path = Path(checkpoint["path"])
        resolved = replay_config(cfg, path)
        model = PPO.load(path, device="cpu")
        md = checkpoint["metadata"]
        if model.num_timesteps != md["collected_transitions"] or model._n_updates != 10 * md["completed_optimizer_updates"]:
            raise ValueError(f"Saved optimizer count mismatch for {path}")
        prep = ObservationPreprocessor(resolved["obs_norm"], resolved["vec_normalize_path"])
        env = _build_env_from_resolved(resolved)

        def policy(obs):
            return model.predict(prep(obs), deterministic=True)[0]

        checkpoint["suites"] = {key: compare(env, policy, states) for key, states in suites.items()}
    event = EventAccumulator(str(next((directory / "tensorboard").glob("PPO_*")))).Reload()
    snapshot["diagnostics"] = {tag: [[row.step, row.value] for row in event.Scalars(tag)]
                               for tag in event.Tags()["scalars"]}
    snapshot["episode_logs"] = sorted(str(path) for path in (directory / "episodes").glob("*.monitor.csv"))
    if snapshot["episode_logs"]:
        episode_count = 0
        for file in snapshot["episode_logs"]:
            with open(file) as stream:
                next(stream)
                episode_count += sum(1 for _ in csv.DictReader(stream))
        snapshot["logged_episode_count"] = episode_count
    return snapshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runner_summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = yaml.safe_load(CONFIG.read_text())
    snapshots = freeze_runs(STAGE2, range(42, 45)) + freeze_runs(args.runner_summary, range(45, 50))
    for arm in ARMS:
        manifests = [r["manifest"] for r in snapshots if r["manifest"]["arm"] == arm]
        if len({m["extra"]["effective_config_hash"] for m in manifests}) != 1:
            raise ValueError(f"Training settings changed for {arm}")
    compatibility, hard = load_compatibility_suite(), load_suite()
    suites = {"compatibility": scenarios(compatibility), "nominal": scenarios(hard, "nominal"),
              "stress": scenarios(hard, "stress")}
    result = {"robustness_fingerprint": hard["sha256"],
              "compatibility_fingerprint": compatibility["sha256"],
              "selection_fingerprint": HELDOUT_SUITE_V2_FINGERPRINT, "runs": []}
    for snapshot in snapshots:
        result["runs"].append(evaluate_run(snapshot, cfg, suites))
        print("Evaluated", snapshot["manifest"]["arm"], snapshot["manifest"]["seed"], flush=True)
    env = _build_env_from_resolved(replay_config(cfg))
    lqr = LQRPolicy(BalanceGains()).predict
    result["lqr"] = {key: compare(env, lqr, states) for key, states in suites.items()}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
