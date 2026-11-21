"""Evaluate frozen Stage 2 artifacts after all six jobs complete."""

import argparse
import json
import re
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from controllers.balance_controller import BalanceGains
from rl.checkpoint_metadata import read_metadata
from rl.evaluate import _build_env_from_resolved, _resolve_replay_config, ObservationPreprocessor
from rl.heldout_rollout import run_heldout_episode
from rl.heldout_suite import HELDOUT_SUITE_V2_FINGERPRINT, HeldoutState, heldout_v2_states
from rl.independent_test import load_suite
from rl.policies import LQRPolicy
from rl.success_criteria import VERDICT_INVALID, evaluate_episode

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "rl/configs/ppo_balance.yaml"
STAGE1 = ROOT / "runs/experiment_20261121_130159_a86bb18a/summary.json"


def run_directory(row):
    log = Path(row["log_path"]).read_text()
    return Path(re.search(r"\[train_ppo\] run_dir = (.+)", log)[1])


def episode(env, state, policy, initial_state):
    rollout = run_heldout_episode(env, state, policy, initial_state=initial_state)
    trace = rollout.trace
    grade = evaluate_episode(trace)
    if grade.verdict == VERDICT_INVALID:
        raise ValueError(f"Invalid evaluation for {state.name}: {grade.reasons}")
    left, right = trace.substep_min_fN_L_N, trace.substep_min_fN_R_N
    max_x = max(abs(rollout.initial_qpos[0]), rollout.peak_x_m)
    return {
        "state": state.name, "steps": rollout.n_steps, "verdict": grade.verdict,
        "reasons": grade.reasons, "pass": grade.passed,
        "survival": grade.survived_full_horizon, "peak_x_m": max_x,
        "position_failure": bool(max_x > 0.1),
        "pitch_rms_deg": rollout.rms_pitch_window_deg,
        "pitch_max_deg": float(max(abs(trace.pitches_deg[-250:]))),
        "substep_pitch_max_deg": float(max(rollout.peak_substep_pitch_deg[-250:])),
        "torque_rms_Nm": rollout.rms_actuator_force_Nm,
        "saturated_steps": int(np.count_nonzero(
            (abs(trace.actuator_force_wheel_L_Nm) >= 7.999)
            | (abs(trace.actuator_force_wheel_R_Nm) >= 7.999))),
        "unloaded": bool(np.any((left <= 1e-3) | (right <= 1e-3))),
        "low_load_window": bool(np.any((left[-250:] < 3.924) | (right[-250:] < 3.924))),
        "body_support": bool(np.any(trace.torso_touch) or np.any(trace.leg_touch)),
        "termination_reason": rollout.termination_reason,
    }


def summarize(rows):
    return {
        "passes": sum(r["pass"] for r in rows),
        "survived": sum(r["survival"] for r in rows),
        "position_failures": sum(r["position_failure"] for r in rows),
        "peak_x_m": float(max(r["peak_x_m"] for r in rows)),
        "pitch_rms_deg": float(np.sqrt(np.mean([r["pitch_rms_deg"]**2 for r in rows]))),
        "pitch_max_deg": float(max(r["pitch_max_deg"] for r in rows)),
        "substep_pitch_max_deg": float(max(r["substep_pitch_max_deg"] for r in rows)),
        "torque_rms_Nm": float(np.sqrt(np.mean([r["torque_rms_Nm"]**2 for r in rows]))),
        "saturation": sum(r["saturated_steps"] for r in rows) / sum(r["steps"] for r in rows),
        "unloading_episodes": sum(r["unloaded"] for r in rows),
        "low_load_window_episodes": sum(r["low_load_window"] for r in rows),
        "body_support_episodes": sum(r["body_support"] for r in rows),
        "invalid_evidence": 0,
    }


def assess(env, policy, conditions):
    rows = [episode(env, state, policy, initial) for state, initial in conditions]
    return {"summary": summarize(rows), "episodes": rows}


def optimizer_equal(a, b):
    if a["param_groups"] != b["param_groups"] or a["state"].keys() != b["state"].keys():
        return False
    return all(state.keys() == b["state"][i].keys()
               and all(torch.equal(tensor, b["state"][i][key]) for key, tensor in state.items())
               for i, state in a["state"].items())


def replay_config(cfg, path=None):
    args = Namespace(model=path, obs_norm=None, env_version=None, legacy_v1=False,
                     counterfactual=False)
    return _resolve_replay_config(args, cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runner_summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = yaml.safe_load(CONFIG.read_text())
    rows = json.loads(args.runner_summary.read_text())["results"]
    expected = {(arm, seed) for arm in ("control_original", "normalized_obs_only")
                for seed in (42, 43, 44)}
    if (len(rows) != len(expected)
            or {(r["job"]["arm"], r["job"]["seed"]) for r in rows} != expected
            or any(r["status"] != "COMPLETED" for r in rows)):
        raise ValueError("Expected exactly the six completed Stage 2 jobs")
    historical = {(r["job"]["arm"], r["job"]["seed"]): run_directory(r)
                  for r in json.loads(STAGE1.read_text())["results"]}
    suite = load_suite()
    independent = [(HeldoutState(**row["condition"]), (row["qpos"], row["qvel"]))
                   for row in suite["states"]]
    original = [(s, None) for s in heldout_v2_states()]
    result = {"suite": suite["version"], "suite_sha256": suite["sha256"],
              "selection_fingerprint": HELDOUT_SUITE_V2_FINGERPRINT, "runs": []}

    # Capture the checkpoint decisions before any independent state is evaluated.
    frozen = []
    for row in rows:
        directory = run_directory(row)
        manifest = json.loads((directory / "manifest.json").read_text())
        report = json.loads((directory / "selection_report.json").read_text())
        if ((manifest["requested_timesteps"], manifest["actual_timesteps"],
             manifest["updates_completed"]) != (150000, 151552, 37)
                or any(s["rejection_reason"] is not None for s in report["scores_ordered"])):
            raise ValueError(f"Unexpected run evidence in {directory}")
        frozen.append((directory, manifest, report["selected"]))

    for directory, manifest, selected in frozen:
        run = {"directory": str(directory), "manifest": manifest, "selected": selected,
               "policies": {}}
        for label, path in (
            ("update13", directory / "checkpoints/post_update_00013.zip"),
            ("update37", directory / "checkpoints/post_update_00037.zip"),
            ("best", directory / "best/model.zip"),
        ):
            resolved = replay_config(cfg, path)
            env = _build_env_from_resolved(resolved)
            model = PPO.load(path, device="cpu")
            md = read_metadata(path)
            update = md["completed_optimizer_updates"]
            if model.num_timesteps != update * 4096 or model._n_updates != update * 10:
                raise ValueError(f"Checkpoint counters disagree at {path}")
            pre = ObservationPreprocessor(resolved["obs_norm"], resolved["vec_normalize_path"])
            def policy(obs):
                return model.predict(pre(obs), deterministic=True)[0]
            entry = {"metadata": md, "selection_suite": assess(env, policy, original),
                     "independent_suite": assess(env, policy, independent)}
            if label == "update13":
                old_path = historical[(manifest["arm"], manifest["seed"])] / "model_final.zip"
                old = PPO.load(old_path, device="cpu")
                entry["stage1_prefix"] = {
                    "weights_equal": all(torch.equal(a, b) for a, b in zip(
                        old.policy.parameters(), model.policy.parameters(), strict=True)),
                    "adam_equal": optimizer_equal(old.policy.optimizer.state_dict(),
                                                  model.policy.optimizer.state_dict()),
                    "selection_behavior_equal": entry["selection_suite"] == assess(
                        env, lambda obs: old.predict(pre(obs), deterministic=True)[0], original),
                }
            run["policies"][label] = entry
        events = EventAccumulator(str(next((directory / "tensorboard").glob("PPO_*")))).Reload()
        run["diagnostics"] = {tag: [[e.step, e.value] for e in events.Scalars(tag)]
                              for tag in events.Tags()["scalars"]}
        result["runs"].append(run)
        print(manifest["arm"], manifest["seed"], "evaluated", flush=True)
    env = _build_env_from_resolved(replay_config(cfg))
    policy = LQRPolicy(BalanceGains()).predict
    result["lqr"] = {"selection_suite": assess(env, policy, original),
                     "independent_suite": assess(env, policy, independent)}
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
