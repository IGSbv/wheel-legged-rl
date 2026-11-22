"""Independently replay Stage 6 final and selected-best policies against LQR."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO

from controllers.balance_controller import BalanceGains
from docs.stage4.evaluate import diagnostics_for, explicit_cases
from docs.stage5.diagnostics import evaluate_case
from rl.checkpoint_metadata import enforce_pairing
from rl.confirmation_suite import load_confirmation_suite
from rl.envs import WheelLeggedBalanceEnv
from rl.evaluate import _build_env_from_resolved
from rl.heldout_suite import heldout_v2_states
from rl.policies import LQRPolicy
from rl.provenance import source_hash
from rl.stage6 import ARMS, CONFIG, JOBS, ROLLOUT_SIZE, UPDATES
from rl.stage6_suite import load_suite
from scripts.evaluate_stage2 import optimizer_equal, replay_config
from scripts.run_stage4 import read
from scripts.run_stage6 import inventory, preflight

PRIMARY = "stage6_recovery"


class ControlRecorder(WheelLeggedBalanceEnv):
    def __init__(self, env):
        super().__init__(env.env_cfg, env.reward_cfg, env.term_cfg)
        self.controls = []

    def reset(self, **kwargs):
        self.controls.clear()
        return super().reset(**kwargs)

    def step(self, action):
        result = super().step(action)
        info = result[-1]
        stored = info.get("residual_control")
        if stored is None:
            stored = {"lqr_nm": info["wheel_tau_Nm"], "residual_nm": 0.0, "command_nm": info["wheel_tau_Nm"],
                      "total_was_clipped": False, "residual_x_sign": 0, "residual_vx_sign": 0}
        self.controls.append({
            **stored, "raw_policy_action": info["action_raw_pre_clip"],
            "residual_was_clipped": info["action_was_clipped"] if self.env_cfg.residual_limit_nm else False,
            "left_nm": info["actuator_force_wheel_L"], "right_nm": info["actuator_force_wheel_R"],
        })
        return result


def cases():
    return {
        PRIMARY: explicit_cases(load_suite()),
        "stage5_confirmation": explicit_cases(load_confirmation_suite()),
        "selection_reference": [(s, None, {}) for s in heldout_v2_states()],
    }


def raw_policy(model):
    model.policy.set_training_mode(False)

    def predict(obs):
        with torch.no_grad():
            tensor, _ = model.policy.obs_to_tensor(obs)
            return model.policy.get_distribution(tensor).mode().cpu().numpy().reshape(-1)
    return predict


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def replay(env, policy, suites, trace_stream=None):
    result = {}
    for key, states in suites.items():
        episodes = []
        for state, initial, case in states:
            try:
                row, rollout, vx = evaluate_case(env, state, initial, case, policy)
                trace = rollout.trace
                controls = env.controls
                applied = np.array([[v["left_nm"], v["right_nm"]] for v in controls])
                baseline = np.array([v["lqr_nm"] for v in controls])
                residual = np.array([v["residual_nm"] for v in controls])
                xs = np.r_[rollout.initial_qpos[0], trace.xs_m]
                x0 = xs[0]
                outward = np.sign(x0)*(xs-x0) if x0 else np.abs(xs)
                if (len(controls) != rollout.n_steps or not all(np.isfinite(v).all()
                        for v in (applied, baseline, residual))):
                    raise ValueError("Nonfinite or misaligned actuator evidence")
                row.update(
                    group=case.get("group", "selection"),
                    outward_excursion_m=float(outward.max()),
                    max_pitch_deg=float(max(abs(state.init_pitch_deg), np.max(rollout.peak_substep_pitch_deg))),
                    baseline_rms_nm=rms(baseline), residual_rms_nm=rms(residual),
                    realized_residual_rms_nm=rms(applied - baseline[:, None]),
                    raw_action_rms=rms([v["raw_policy_action"] for v in controls]),
                    clipped_residual_steps=sum(v["residual_was_clipped"] for v in controls),
                    total_clip_steps=sum(v["total_was_clipped"] for v in controls),
                    residual_sign_x=[sum(v["residual_x_sign"] == sign for v in controls) for sign in (-1, 0, 1)],
                    residual_sign_vx=[sum(v["residual_vx_sign"] == sign for v in controls) for sign in (-1, 0, 1)],
                )
                if trace_stream is not None and key == PRIMARY:
                    saved = {
                        "state": state.name, "initial_qpos": rollout.initial_qpos.tolist(),
                        "initial_qvel": rollout.initial_qvel.tolist(), "dt_s": trace.dt_control,
                        "x_m": xs.tolist(), "vx_m_s": vx.tolist(),
                        "pitch_deg": trace.pitches_deg.tolist(), "controls": controls,
                        "low_left_n": trace.substep_min_fN_L_N.tolist(), "low_right_n": trace.substep_min_fN_R_N.tolist(),
                        "torso_touch": trace.torso_touch.tolist(), "leg_touch": trace.leg_touch.tolist(),
                    }
                    trace_stream.write(json.dumps(saved, separators=(",", ":"), allow_nan=False)+"\n")
            except Exception as error:
                raise RuntimeError(f"{key}/{state.name}: {error}") from error
            episodes.append(row)
        result[key] = episodes
    return result


def load_model(path, updates):
    md = enforce_pairing(path, cli_env_version="v2", cli_obs_norm="none")
    model = PPO.load(path, device="cpu")
    if (model.num_timesteps != updates * ROLLOUT_SIZE or model._n_updates != updates * model.n_epochs
            or md["completed_optimizer_updates"] != updates or not model.policy.optimizer.state):
        raise ValueError(f"Invalid saved optimizer or lower-budget alias: {path}")
    return model, md


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def evaluate_job(item):
    row, manifest, output = item
    arm, seed = row["arm"], row["seed"]
    name = f"{arm}_s{seed}"
    torch.set_num_threads(1)
    try:
        base = yaml.safe_load(CONFIG.read_text())
        path = Path(row["run_dir"])
        final_path = path / f"checkpoints/post_update_{UPDATES:05d}.zip"
        model, final_md = load_model(final_path, UPDATES)
        alias, _ = load_model(path / "model_final.zip", UPDATES)
        if (any(not torch.equal(v, alias.policy.state_dict()[k]) for k,v in model.policy.state_dict().items())
                or not optimizer_equal(model.policy.optimizer.state_dict(), alias.policy.optimizer.state_dict())):
            raise ValueError("Final alias disagrees with trained policy or optimizer")
        env = ControlRecorder(_build_env_from_resolved(replay_config(base, final_path)))
        policy = raw_policy(model)
        suites = cases()
        obs, _ = env.reset(seed=123)
        np.testing.assert_array_equal(np.clip(policy(obs), -1, 1), model.predict(obs, deterministic=True)[0])
        with gzip.open(output / f"{name}_traces.jsonl.gz", "xt", compresslevel=3) as stream:
            final = replay(env, policy, suites, stream)
        best_path = Path(manifest["best_checkpoint_path"])
        best_md = enforce_pairing(best_path)
        update = best_md["completed_optimizer_updates"]
        if update == UPDATES:
            best = final[PRIMARY]
        else:
            best_model, _ = load_model(best_path, update)
            best_env = ControlRecorder(_build_env_from_resolved(replay_config(base, best_path)))
            best = replay(best_env, raw_policy(best_model), {PRIMARY: suites[PRIMARY]})[PRIMARY]
        telemetry, logs, n = diagnostics_for(path)
        payload = {"runner": row, "manifest": manifest, "final": final, "final_metadata": final_md,
                   "best": best, "best_metadata": best_md, "optimizer": telemetry,
                   "episode_logs": logs, "episode_count": n}
        result = output / f"{name}.json"
        write_json(result, payload)
        return result
    except Exception as error:
        write_json(output / f"{name}_failure.json", {"arm": arm, "seed": seed, "error": repr(error)})
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runner_summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ledger = read(args.runner_summary)
    rows, pre = ledger["results"], ledger["preflight"]
    expected = pre["provenance"]["source_hash"]
    if (ledger["stage"] != 6 or source_hash() != expected
            or [(row["arm"], row["seed"]) for row in rows] != list(JOBS)
            or any(row["status"] != "COMPLETED" for row in rows)):
        raise ValueError("Replay requires all six verified frozen Stage 6 pilot jobs")
    physical = preflight()
    for key in ("selection_sha1", "confirmation_sha256", "pilot_suite_sha256", "pilot_configs"):
        if physical[key] != pre[key]:
            raise ValueError(f"Stage 6 replay inputs changed: {key}")
    artifacts = inventory(expected)
    args.output.mkdir()
    jobs = []
    for row in rows:
        manifest = artifacts[row["arm"], row["seed"]]
        if manifest["run_dir"] != row["run_dir"]:
            raise ValueError("Runner and model manifest disagree")
        jobs.append((row, manifest, args.output))
    results = []
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as pool:
        for start in range(0, len(jobs), 3):
            for result in pool.map(evaluate_job, jobs[start:start+3]):
                results.append(read(result))
                print(f"Verified replay {result.stem}", flush=True)
    base = yaml.safe_load(CONFIG.read_text())
    env = ControlRecorder(_build_env_from_resolved(replay_config(base)))
    with gzip.open(args.output / "LQR_traces.jsonl.gz", "xt", compresslevel=3) as stream:
        lqr = replay(env, LQRPolicy(BalanceGains()).predict, cases(), stream)
    proof = read(Path(pre["release_gate"]["checks"]["parity"]["path"]))
    for suite, group in ((PRIMARY, "stage6_recovery80"), ("stage5_confirmation", "stage5_confirmation64"),
                         ("selection_reference", "selection15")):
        result = [(row["state"], row["pass"], row["steps"]) for row in lqr[suite]]
        parity = [(row["state"], row["passed"], row["cycles"]) for row in proof["groups"][group]["outcomes"]]
        if result != parity:
            raise ValueError(f"Baseline replay changed after parity preflight: {suite}")
    write_json(args.output / "evaluation.json", {"preflight": pre, "ledger": str(args.runner_summary),
                                                "runs": results, "lqr": lqr})
    print("Stage 6 fixed-budget replay verified.", flush=True)


if __name__ == "__main__":
    main()
