"""Verify the untouched stationary path and compare the historical LQR records."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

from controllers.balance_controller import BalanceGains
from controllers.reference_tracking import ReferenceLQR
from docs.stage4.evaluate import explicit_cases
from docs.stage6.validation import ParityEnv
from rl.confirmation_suite import load_confirmation_suite
from rl.heldout_rollout import run_heldout_episode
from rl.heldout_suite import HELDOUT_SUITE_V2_FINGERPRINT, heldout_v2_states
from rl.policies import LQRPolicy
from rl.stage6_suite import load_suite as load_stage6
from rl.stage7_suite import load_suite as load_stage7
from rl.success_criteria import VERDICT_INVALID, evaluate_episode

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT/"runs"
ARCHIVES = {
    "stage5": RUNS/"stage5_execution.l981a6o6/evaluation/LQR_trajectories.jsonl.gz",
    "stage6": RUNS/"stage6_execution.qdbo463m/evaluation/LQR_traces.jsonl.gz",
    "stage7": RUNS/"stage7_execution.gkp5aerf/evaluation/LQR_traces.jsonl.gz",
}
EXPECTED = {"selection15": (15, 15), "stage5": (64, 48), "stage6": (80, 60), "stage7": (80, 58)}
STATIONARY_FILES = (
    "controllers/reference_tracking.py", "controllers/balance_controller.py", "rl/policies/lqr_policy.py",
    "rl/envs/wheel_legged_balance.py", "rl/heldout_rollout.py", "rl/heldout_suite.py",
    "rl/success_criteria.py", "rl/reset_distribution.py", "rl/rewards.py",
    "models/wheel_legged.xml", "docs/stage6/validation.py", "docs/stage8/parity.py",
)


def stationary_fingerprint():
    combined = "\n".join(f"{name}:{sha256((ROOT/name).read_bytes()).hexdigest()}" for name in STATIONARY_FILES)
    return sha256(combined.encode()).hexdigest()


def record(case, adapter):
    state, initial, _ = case
    env = ParityEnv()
    radius = float(env.model.geom("wheel_left_geom").size[0])
    policy = ReferenceLQR(radius).predict if adapter else LQRPolicy(BalanceGains()).predict
    rollout = run_heldout_episode(env, state, policy, initial_state=initial)
    grade = evaluate_episode(rollout.trace)
    if grade.verdict == VERDICT_INVALID:
        raise ValueError(f"Invalid stationary parity at {state.name}")
    return env, rollout, grade


def compare_archive(group, old, env, roll, grade):
    sample = roll.trace
    root_v = [roll.initial_qvel[0], *[cycle[env.model.nq] for cycle in env.cycles]]
    if group == "selection15":
        assert old["verdict"] == grade.verdict and old["n_steps"] == roll.n_steps
        assert old["peak_x_m"] == roll.peak_x_m
        assert old["rms_pitch_window_deg"] == roll.rms_pitch_window_deg
        assert old["rms_actuator_force_Nm"] == roll.rms_actuator_force_Nm
        return
    if group == "stage5":
        pairs = {
            "qpos_0": roll.initial_qpos, "qvel_0": roll.initial_qvel, "x_m": sample.xs_m,
            "min_left_load_N": sample.substep_min_fN_L_N, "min_right_load_N": sample.substep_min_fN_R_N,
            "left_torque_Nm": sample.actuator_force_wheel_L_Nm, "right_torque_Nm": sample.actuator_force_wheel_R_Nm,
        }
    else:
        pairs = {
            "initial_qpos": roll.initial_qpos, "initial_qvel": roll.initial_qvel,
            "x_m": np.r_[roll.initial_qpos[0], sample.xs_m],
            "low_left_n": sample.substep_min_fN_L_N, "low_right_n": sample.substep_min_fN_R_N,
            "torso_touch": sample.torso_touch, "leg_touch": sample.leg_touch,
        }
        np.testing.assert_array_equal([r["left_nm"] for r in old["controls"]], sample.actuator_force_wheel_L_Nm)
        np.testing.assert_array_equal([r["right_nm"] for r in old["controls"]], sample.actuator_force_wheel_R_Nm)
        np.testing.assert_array_equal([r["command_nm"] for r in old["controls"]], sample.actions * 8)
    for key, now in {**pairs, "dt_s": sample.dt_control, "pitch_deg": sample.pitches_deg,
                     "vx_m_s": root_v}.items():
        np.testing.assert_array_equal(old[key], now, err_msg=f"{group}/{roll.state.name}/{key}")


def check(input_record):
    group, case, archived, archived_verdict = input_record
    env, baseline, grade = record(case, False)
    other, rollout, revised = record(case, True)
    np.testing.assert_array_equal(rollout.initial_qpos, baseline.initial_qpos)
    np.testing.assert_array_equal(rollout.initial_qvel, baseline.initial_qvel)
    np.testing.assert_array_equal(env.cycles, other.cycles)
    if (env.evidence != other.evidence or grade.verdict != revised.verdict or grade.reasons != revised.reasons
            or rollout.termination_reason != baseline.termination_reason or grade.verdict != archived_verdict):
        raise ValueError(f"Stationary LQR mismatch at {group}/{case[0].name}")
    compare_archive(group, archived, other, rollout, revised)
    return {"state": case[0].name, "passed": revised.passed, "verdict": revised.verdict,
            "n_steps": rollout.n_steps, "terminates": rollout.terminated,
            "termination_reason": rollout.termination_reason}


def historical_groups():
    first = json.loads((RUNS/"stage1_lqr_reference.json").read_text())
    if first["fingerprint"] != HELDOUT_SUITE_V2_FINGERPRINT:
        raise ValueError("Historical selection fingerprint changed")
    archives = {"selection15": {row["name"]: row for row in first["per_state_summary"]}}
    verdicts = {"selection15": {key: row["verdict"] for key, row in archives["selection15"].items()}}
    for group, path in ARCHIVES.items():
        with gzip.open(path, "rt") as stream:
            archives[group] = {row["state"]: row for row in map(json.loads, stream)}
        lqr = json.loads((path.parent/"evaluation.json").read_text())["lqr"]
        if group == "stage5":
            rows = lqr["final"]["confirmation_moderate"]+lqr["final"]["confirmation_stress"]
        else:
            key = "stage6_recovery" if group == "stage6" else "stage7_confirmation"
            rows = lqr[key]
        verdicts[group] = {row["state"]: row["verdict"] for row in rows}
    cases = {
        "selection15": [(state, None, {}) for state in heldout_v2_states()],
        "stage5": explicit_cases(load_confirmation_suite()), "stage6": explicit_cases(load_stage6()),
        "stage7": explicit_cases(load_stage7()),
    }
    for group, group_cases in cases.items():
        names = {case[0].name for case in group_cases}
        if names != set(archives[group]) or names != set(verdicts[group]):
            raise ValueError(f"Stationary archive state inventory changed for {group}")
    return {group: [(group, case, archives[group][case[0].name], verdicts[group][case[0].name])
                    for case in group_cases] for group, group_cases in cases.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    digest = stationary_fingerprint()
    groups = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group, cases in historical_groups().items():
            records = list(pool.map(check, cases, chunksize=2))
            counts = (len(records), sum(r["passed"] for r in records))
            if counts != EXPECTED[group]:
                raise ValueError(f"Stationary LQR pass counts changed at {group}")
            groups[group] = {"states": counts[0], "passes": counts[1],
                             "cycles": sum(r["n_steps"] for r in records), "outcomes": records}
            print(group, counts, groups[group]["cycles"], flush=True)
    assert stationary_fingerprint() == digest
    with args.output.open("x") as stream:
        json.dump({"status": "PASS", "stationary_sha256": digest, "max_difference": 0.0,
                   "groups": groups}, stream, indent=2)


if __name__ == "__main__":
    main()
