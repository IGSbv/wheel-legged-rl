"""Replay fixed-budget, selected-best and LQR policies for Stage 5."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing as mp
from pathlib import Path

import torch
from stable_baselines3 import PPO

from controllers.balance_controller import BalanceGains
from docs.stage4.evaluate import diagnostics_for, explicit_cases, load_verified_model
from docs.stage5.diagnostics import evaluate_case, local_feedback
from rl.checkpoint_metadata import enforce_pairing
from rl.confirmation_suite import load_confirmation_suite
from rl.evaluate import _build_env_from_resolved
from rl.policies import LQRPolicy
from rl.provenance import source_hash
from rl.recovery_suite import load_recovery_suite
from rl.robustness_test import load_suite as load_stage3
from rl.stage5 import ARMS, JOBS, ROLLOUT_SIZE, UPDATES, frozen_training_config
from scripts.evaluate_stage2 import replay_config
from scripts.run_stage4 import read
from scripts.run_stage5 import inventory, preflight, verify_reset_logs

CONFIRMATION = ("confirmation_moderate", "confirmation_stress")


def cases():
    confirmation = load_confirmation_suite()
    return {
        "confirmation_moderate": explicit_cases(confirmation, "moderate"),
        "confirmation_stress": explicit_cases(confirmation, "stress"),
        "stage4_recovery": explicit_cases(load_recovery_suite()),
        "stage3_nominal": explicit_cases(load_stage3(), "nominal"),
    }


def replay(env, policy, suites, trace_stream=None):
    output = {}
    for suite, states in suites.items():
        rows = []
        for state, initial, case in states:
            try:
                row, rollout, vx = evaluate_case(env, state, initial, case, policy)
            except Exception as error:
                raise RuntimeError(f"{suite}/{state.name}: {error}") from error
            rows.append(row)
            if trace_stream is not None and suite in CONFIRMATION:
                trace = rollout.trace
                saved = {
                    "suite": suite, "state": state.name, "dt_s": trace.dt_control,
                    "qpos_0": rollout.initial_qpos.tolist(), "qvel_0": rollout.initial_qvel.tolist(),
                    "x_m": trace.xs_m.tolist(), "vx_m_s": vx.tolist(), "pitch_deg": trace.pitches_deg.tolist(),
                    "left_torque_Nm": trace.actuator_force_wheel_L_Nm.tolist(),
                    "right_torque_Nm": trace.actuator_force_wheel_R_Nm.tolist(),
                    "min_left_load_N": trace.substep_min_fN_L_N.tolist(),
                    "min_right_load_N": trace.substep_min_fN_R_N.tolist(),
                }
                trace_stream.write(json.dumps(saved, separators=(",", ":"), allow_nan=False) + "\n")
        output[suite] = rows
    return output


def policy_of(model):
    def predict(obs):
        return model.predict(obs, deterministic=True)[0]
    return predict


def write_json(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def evaluate_run(item):
    row, manifest, output = item
    arm, seed = row["arm"], row["seed"]
    label = f"{arm}_s{seed}"
    torch.set_num_threads(1)
    try:
        path = Path(row["run_dir"])
        model, final_path, metadata = load_verified_model(path)
        cfg = frozen_training_config(arm)
        env = _build_env_from_resolved(replay_config(cfg, final_path))
        policy = policy_of(model)
        suites = cases()
        with gzip.open(output / f"{label}_trajectories.jsonl.gz", "xt", compresslevel=4) as stream:
            final = replay(env, policy, suites, stream)
        feedback = local_feedback(env, policy)
        best_path = Path(manifest["best_checkpoint_path"])
        selected = enforce_pairing(best_path, cli_env_version="v2", cli_obs_norm="none")
        update = selected["completed_optimizer_updates"]
        if update == UPDATES:
            best = {key: final[key] for key in CONFIRMATION}
        else:
            best_model = PPO.load(best_path, device="cpu")
            if (best_model.num_timesteps != update * ROLLOUT_SIZE
                    or best_model._n_updates != update * best_model.n_epochs):
                raise ValueError("Selected model metadata disagrees with optimizer counters")
            best = replay(env, policy_of(best_model), {key: suites[key] for key in CONFIRMATION})
        telemetry, logs, count = diagnostics_for(path)
        payload = {
            "runner": row, "manifest": manifest, "checkpoint_metadata": metadata,
            "final_checkpoint": str(final_path), "best_checkpoint": str(best_path), "best_update": update,
            "final": final, "best": best, "local_feedback": feedback, "optimizer": telemetry,
            "episode_logs": logs, "episode_count": count,
            "reset_categories": verify_reset_logs(path, arm, seed, manifest["n_envs"]),
        }
        record = output / f"{label}.json"
        write_json(record, payload)
        return record
    except Exception as error:
        write_json(output / f"{label}_failure.json", {"arm": arm, "seed": seed, "error": repr(error)})
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runner_summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    dispatch = read(args.runner_summary)
    expected = dispatch["preflight"]["provenance"]["source_hash"]
    rows = dispatch["results"]
    if (dispatch["stage"] != 5 or source_hash() != expected or len(rows) != len(JOBS)
            or [(row["arm"], row["seed"]) for row in rows] != list(JOBS)
            or any(row["status"] != "COMPLETED" for row in rows)):
        raise ValueError("Stage 5 replay requires the completed frozen twenty-job matrix")
    result = preflight()
    for key in ("stage2_sha256", "stage3_sha256", "recovery_sha256", "selection_sha1",
                "confirmation_sha256", "frozen_configs"):
        if result[key] != dispatch["preflight"][key]:
            raise ValueError(f"Frozen Stage 5 replay input changed: {key}")
    manifests = inventory(expected)
    args.output.mkdir()
    jobs = []
    for row in rows:
        manifest = manifests[row["arm"], row["seed"]]
        if row["run_dir"] != manifest["run_dir"]:
            raise ValueError("Runner ledger and job manifest disagree")
        jobs.append((row, manifest, args.output))
    evidence = []
    # Batch submissions allow an invalid-evidence error to prevent the next batch.
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for start in range(0, len(jobs), args.workers):
            for record in pool.map(evaluate_run, jobs[start:start + args.workers]):
                evidence.append(read(record))
                print(f"Verified replay {record.stem}", flush=True)
    cfg = frozen_training_config(next(iter(ARMS)))
    env = _build_env_from_resolved(replay_config(cfg))
    lqr = LQRPolicy(BalanceGains()).predict
    with gzip.open(args.output / "LQR_trajectories.jsonl.gz", "xt", compresslevel=4) as stream:
        baseline = replay(env, lqr, cases(), stream)
    write_json(args.output / "evaluation.json", {
        "runner_summary": str(args.runner_summary), "preflight": dispatch["preflight"],
        "runs": evidence, "lqr": {"final": baseline, "local_feedback": local_feedback(env, lqr)},
    })
    print(f"Stage 5 evaluation complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
