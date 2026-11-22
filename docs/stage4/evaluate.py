"""Replay Stage 4 fixed-budget policies and LQR on the same frozen starts."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from controllers.balance_controller import BalanceGains
from rl.checkpoint_metadata import enforce_pairing
from rl.envs.wheel_legged_balance import WHEEL_TORQUE_MAX
from rl.evaluate import _build_env_from_resolved
from rl.heldout_rollout import RolloutDataCorruptError, run_heldout_episode
from rl.heldout_suite import HeldoutState, heldout_v2_states
from rl.policies import LQRPolicy
from rl.provenance import source_hash
from rl.recovery_suite import load_recovery_suite
from rl.stage4 import ARMS, JOBS, REQUIRED_CHECKPOINTS, ROLLOUT_SIZE, frozen_training_config
from rl.success_criteria import VERDICT_INVALID, evaluate_episode
from scripts.evaluate_stage2 import optimizer_equal, replay_config
from scripts.run_stage4 import inventory, preflight, read


class InvalidEvidence(ValueError):
    pass


def explicit_cases(bundle, group=None):
    return [(HeldoutState(**row["condition"]), (row["qpos"], row["qvel"]), row)
            for row in bundle["states"] if group is None or row["group"] == group]


def metrics(rollout, case):
    trace = rollout.trace
    grade = evaluate_episode(trace)
    if grade.verdict == VERDICT_INVALID:
        raise InvalidEvidence(f"{rollout.state.name}: {grade.reasons}")
    x_m = np.r_[rollout.initial_qpos[0], trace.xs_m]
    peak_m = float(np.max(np.abs(x_m)))
    left, right = trace.substep_min_fN_L_N, trace.substep_min_fN_R_N
    torques = np.column_stack((trace.actuator_force_wheel_L_Nm, trace.actuator_force_wheel_R_Nm))
    load = np.minimum(left, right)
    has_support = bool(np.any(trace.torso_touch) or np.any(trace.leg_touch))
    if not np.isfinite(rollout.peak_substep_pitch_deg).all():
        raise InvalidEvidence(f"{rollout.state.name}: nonfinite peak substep pitch")
    position, velocity = case.get("torso_x_m"), case.get("axle_speed_m_s")
    direction = ("outward" if position * velocity > 0 else "inward") if position and velocity else None
    return {
        "state": rollout.state.name, "direction": direction,
        "initial_x_m": float(x_m[0]), "initial_axle_speed_m_s": velocity,
        "initial_pitch_deg": rollout.state.init_pitch_deg,
        "initial_pitch_rate_rad_s": rollout.state.init_pitch_rate_rad_s,
        "steps": rollout.n_steps, "verdict": grade.verdict, "reasons": grade.reasons,
        "pass": grade.passed, "survival": grade.survived_full_horizon,
        "peak_x_m": peak_m, "final_x_m": float(x_m[-1]), "final_abs_x_m": float(abs(x_m[-1])),
        "rms_x_m": float(np.sqrt(np.mean(x_m**2))), "position_failure": peak_m > 0.1,
        "pitch_rms_deg": rollout.rms_pitch_window_deg,
        "window_peak_pitch_deg": float(np.max(np.abs(trace.pitches_deg[-250:]))),
        "window_peak_substep_pitch_deg": float(np.max(rollout.peak_substep_pitch_deg[-250:])),
        "torque_rms_Nm": rollout.rms_actuator_force_Nm,
        "saturation_steps": int(np.count_nonzero(np.any(abs(torques) >= WHEEL_TORQUE_MAX - .001, axis=1))),
        "unloaded": bool(np.any(load <= .001)), "low_load_window": bool(np.any(load[-250:] < 3.924)),
        "body_support": has_support, "termination_reason": rollout.termination_reason,
    }


def summarize(rows):
    def mean(key):
        return float(np.mean([row[key] for row in rows]))

    def rms(key):
        return float(np.sqrt(np.mean([row[key]**2 for row in rows])))

    return {
        "states": len(rows), "passes": sum(row["pass"] for row in rows),
        "survived": sum(row["survival"] for row in rows),
        "position_failures": sum(row["position_failure"] for row in rows),
        "mean_peak_x_m": mean("peak_x_m"), "max_peak_x_m": max(row["peak_x_m"] for row in rows),
        "mean_final_abs_x_m": mean("final_abs_x_m"), "rms_x_m": rms("rms_x_m"),
        "pitch_rms_deg": rms("pitch_rms_deg"), "torque_rms_Nm": rms("torque_rms_Nm"),
        "saturation_fraction": sum(row["saturation_steps"] for row in rows) / sum(row["steps"] for row in rows),
        "unloading_episodes": sum(row["unloaded"] for row in rows),
        "low_load_window_episodes": sum(row["low_load_window"] for row in rows),
        "body_support_episodes": sum(row["body_support"] for row in rows), "invalid_evidence": 0,
    }


def write_trace(stream, label, seed, rollout):
    trace = rollout.trace
    row = {
        "arm": label, "seed": seed, "state": rollout.state.name, "dt_s": trace.dt_control,
        "qpos_0": rollout.initial_qpos.tolist(), "qvel_0": rollout.initial_qvel.tolist(),
        "x_m": trace.xs_m.tolist(), "pitch_deg": trace.pitches_deg.tolist(),
        "torque_left_Nm": trace.actuator_force_wheel_L_Nm.tolist(),
        "torque_right_Nm": trace.actuator_force_wheel_R_Nm.tolist(),
        "min_load_left_N": trace.substep_min_fN_L_N.tolist(),
        "min_load_right_N": trace.substep_min_fN_R_N.tolist(),
        "torso_touch": trace.torso_touch.tolist(), "leg_touch": trace.leg_touch.tolist(),
    }
    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def evaluate_policy(label, seed, env, policy, suites, trace_stream):
    results = {}
    for suite, cases in suites.items():
        rows = []
        for state, initial, case in cases:
            try:
                rollout = run_heldout_episode(env, state, policy, initial_state=initial)
                row = metrics(rollout, case)
            except (RolloutDataCorruptError, InvalidEvidence) as error:
                raise InvalidEvidence(f"{label}, seed {seed}, {suite}/{state.name}: {error}") from error
            rows.append(row)
            if suite == "recovery":
                write_trace(trace_stream, label, seed, rollout)
        summaries = {"all": summarize(rows)}
        for direction in ("inward", "outward"):
            split = [row for row in rows if row["direction"] == direction]
            if split:
                summaries[direction] = summarize(split)
        results[suite] = {"summary": summaries, "episodes": rows}
    return results


def load_verified_model(path):
    checkpoints = {u: path / f"checkpoints/post_update_{u:05d}.zip" for u in REQUIRED_CHECKPOINTS}
    metadata = {}
    models = {}
    for update, file in (*checkpoints.items(), ("final", path / "model_final.zip")):
        md = enforce_pairing(file, cli_env_version="v2", cli_obs_norm="none")
        model = PPO.load(file, device="cpu")
        if (model.num_timesteps != ROLLOUT_SIZE * md["completed_optimizer_updates"]
                or model._n_updates != model.n_epochs * md["completed_optimizer_updates"]
                or not model.policy.optimizer.state):
            raise InvalidEvidence(f"Optimizer counters or state mismatch: {file}")
        metadata[str(update)] = md
        models[update] = model
    final = models[REQUIRED_CHECKPOINTS[-1]]
    duplicate = models["final"]
    if (not all(torch.equal(value, duplicate.policy.state_dict()[key])
                for key, value in final.policy.state_dict().items()) or not optimizer_equal(
            final.policy.optimizer.state_dict(), duplicate.policy.optimizer.state_dict())):
        raise InvalidEvidence(f"Final model alias differs from update 37: {path}")
    return final, checkpoints[REQUIRED_CHECKPOINTS[-1]], metadata


def diagnostics_for(path):
    event_dir, = (path / "tensorboard").glob("PPO_*")
    event = EventAccumulator(str(event_dir)).Reload()
    diagnostics = {tag: [[scalar.step, scalar.value] for scalar in event.Scalars(tag)]
                   for tag in event.Tags()["scalars"]}
    logs = sorted((path / "episodes").glob("*.monitor.csv"))
    episode_count = 0
    for log in logs:
        with log.open() as stream:
            next(stream)
            episode_count += sum(1 for _ in csv.DictReader(stream))
    return diagnostics, list(map(str, logs)), episode_count


def main():
    from rl.independent_test import load_suite as load_stage2
    from rl.robustness_test import load_suite as load_stage3

    parser = argparse.ArgumentParser()
    parser.add_argument("runner_summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dispatch = read(args.runner_summary)
    expected_source = dispatch["preflight"]["provenance"]["source_hash"]
    if dispatch["stage"] != 4 or source_hash() != expected_source:
        raise ValueError("Stage 4 runner source fingerprint does not match evaluation checkout")
    expected = [(r["arm"], r["seed"]) for r in dispatch["results"]]
    if expected != list(JOBS) or any(r["status"] != "COMPLETED" for r in dispatch["results"]):
        raise ValueError("Evaluation requires all ten verified Stage 4 jobs")
    manifests = inventory(expected_source)
    if set(manifests) != set(JOBS):
        raise ValueError("Missing Stage 4 run evidence")
    physical = preflight()
    for name in ("recovery_sha256", "selection_sha1", "stage2_sha256", "stage3_sha256", "frozen_configs"):
        if physical[name] != dispatch["preflight"][name]:
            raise ValueError(f"{name} changed after launch")

    hard = load_stage3()
    suites = {
        "selection_reference": [(state, None, {}) for state in heldout_v2_states()],
        "stage2_compatibility": explicit_cases(load_stage2()),
        "stage3_nominal": explicit_cases(hard, "nominal"),
        "stage3_stress": explicit_cases(hard, "stress"),
        "recovery": explicit_cases(load_recovery_suite()),
    }
    args.output.mkdir()
    result = {"runner_summary": str(args.runner_summary), "preflight": dispatch["preflight"], "runs": []}
    try:
        with gzip.open(args.output / "recovery_traces.jsonl.gz", "xt", compresslevel=4) as trace_stream:
            for row in dispatch["results"]:
                arm, seed = row["arm"], row["seed"]
                manifest = manifests[arm, seed]
                if row["run_dir"] != manifest["run_dir"]:
                    raise InvalidEvidence(f"Runner and manifest disagree: {arm}, seed {seed}")
                run_dir = Path(row["run_dir"])
                model, checkpoint, metadata = load_verified_model(run_dir)
                env = _build_env_from_resolved(replay_config(frozen_training_config(arm), checkpoint))

                def policy(obs):
                    return model.predict(obs, deterministic=True)[0]

                measured = evaluate_policy(arm, seed, env, policy, suites, trace_stream)
                diagnostics, logs, count = diagnostics_for(run_dir)
                result["runs"].append({"runner": row, "manifest": manifest, "checkpoint": str(checkpoint),
                                       "checkpoint_metadata": metadata, "suites": measured,
                                       "diagnostics": diagnostics, "episode_logs": logs, "logged_episodes": count})
                print(f"Evaluated {arm}, seed {seed}", flush=True)
            lqr_env = _build_env_from_resolved(replay_config(frozen_training_config(next(iter(ARMS)))))
            result["lqr"] = evaluate_policy("LQR", None, lqr_env, LQRPolicy(BalanceGains()).predict,
                                            suites, trace_stream)
    except InvalidEvidence as error:
        (args.output / "invalid_evidence.json").write_text(
            json.dumps({"invalid_evidence": 1, "reason": str(error)}, indent=2) + "\n")
        raise
    with (args.output / "evaluation.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"Evaluation complete. Artifacts: {args.output}", flush=True)


if __name__ == "__main__":
    main()
