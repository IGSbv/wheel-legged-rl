"""Exact historical LQR parity and archived torque authority evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import numpy as np

from controllers.balance_controller import BalanceGains
from docs.stage4.evaluate import explicit_cases
from rl.confirmation_suite import load_confirmation_suite
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv, WHEEL_TORQUE_MAX
from rl.heldout_rollout import run_heldout_episode
from rl.heldout_suite import heldout_v2_states
from rl.policies import LQRPolicy
from rl.provenance import source_hash
from rl.recovery_suite import load_recovery_suite
from rl.robustness_test import load_suite as load_stage3
from rl.stage6 import ARMS, ROOT, forced_zero
from rl.stage6_suite import FINGERPRINT, load_suite
from rl.success_criteria import VERDICT_INVALID, evaluate_episode

ARCHIVE = ROOT / "runs/stage5_execution.l981a6o6/evaluation/LQR_trajectories.jsonl.gz"
IGNORED_INFO = {"residual_control", "action_raw_pre_clip"}


class ParityEnv(WheelLeggedBalanceEnv):
    def __init__(self, limit=None):
        super().__init__(EnvConfig(residual_limit_nm=limit))
        self.cycles = []
        self.evidence = []

    def step(self, action):
        step = super().step(action)
        obs, reward, term, trunc, info = step
        self.cycles.append(np.concatenate((
            self.data.qpos, self.data.qvel, self.data.ctrl, self.data.actuator_force, obs, [reward, self.data.time]
        )))
        contacts = tuple((tuple(c.geom), float(c.dist)) for c in self.data.contact)
        self.evidence.append((term, trunc, contacts, {k: v for k, v in info.items() if k not in IGNORED_INFO}))
        return step


def record(case, limit):
    state, initial, _ = case
    env = ParityEnv(limit)
    policy = LQRPolicy(BalanceGains()).predict if limit is None else forced_zero
    rollout = run_heldout_episode(env, state, policy, initial_state=initial)
    grade = evaluate_episode(rollout.trace)
    if grade.verdict == VERDICT_INVALID:
        raise ValueError(f"Invalid parity rollout: {state.name}")
    return env, rollout, grade


def check_case(case, limits=tuple(ARMS.values())):
    direct, baseline, grade = record(case, None)
    for limit in limits:
        env, roll, alternate = record(case, limit)
        np.testing.assert_array_equal(roll.initial_qpos, baseline.initial_qpos)
        np.testing.assert_array_equal(roll.initial_qvel, baseline.initial_qvel)
        np.testing.assert_array_equal(env.cycles, direct.cycles)
        if (env.evidence != direct.evidence or alternate.verdict != grade.verdict
                or alternate.reasons != grade.reasons or baseline.termination_reason != roll.termination_reason):
            raise ValueError(f"LQR parity failed: {case[0].name} at {limit} N·m")
    return {"state": case[0].name, "passed": grade.passed, "cycles": baseline.n_steps,
            "termination_reason": baseline.termination_reason}


def parity():
    stress = explicit_cases(load_stage3(), "stress")
    groups = {
        "selection15": [(state, None, {}) for state in heldout_v2_states()],
        "stage5_confirmation64": explicit_cases(load_confirmation_suite()),
        "stage4_recovery72": explicit_cases(load_recovery_suite()),
        "stage3_nominal32": explicit_cases(load_stage3(), "nominal"),
        "stage3_representative8": stress[::4],
        "stage6_recovery80": explicit_cases(load_suite()),
    }
    results = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, cases in groups.items():
            rows = list(pool.map(check_case, cases, chunksize=2))
            results[name] = {"states": len(rows), "passes": sum(row["passed"] for row in rows),
                             "cycles": sum(row["cycles"] for row in rows), "outcomes": rows}
    expected = {"selection15": 15, "stage5_confirmation64": 48, "stage4_recovery72": 52, "stage3_nominal32": 32}
    if any(results[name]["passes"] != passes for name, passes in expected.items()):
        raise ValueError("Historical LQR pass counts changed")
    return {"status": "PASS", "source_sha1": source_hash(), "suite_sha256": FINGERPRINT,
            "amplitudes_nm": list(ARMS.values()), "groups": results, "max_difference": 0.0}


def archived_authority():
    states = {row["condition"]["name"]: row for row in load_confirmation_suite()["states"]}
    with gzip.open(ARCHIVE, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    result = {}
    for group in ("moderate", "stress"):
        traces = [row["left_torque_Nm"] for row in rows
                  if states[row["state"]]["group"] == group and states[row["state"]]["direction"] == "outward"]
        first_cycle = np.abs([row[0] for row in traces])
        first_second = np.abs([sample for row in traces for sample in row[:100]])
        if len(traces) != 16 or not np.isfinite(first_second).all() or np.max(first_second) > WHEEL_TORQUE_MAX:
            raise ValueError("Invalid archived LQR authority evidence")
        headroom = WHEEL_TORQUE_MAX - first_second
        result[group] = {
            "initial_abs_range_nm": [float(np.min(first_cycle)), float(np.max(first_cycle))],
            "initial_at_limit": int(np.count_nonzero(first_cycle == WHEEL_TORQUE_MAX)),
            "first_second_rms_nm": float(np.sqrt(np.mean(first_second**2))),
            "samples": len(first_second),
            "headroom_below_0_5": int(np.count_nonzero(headroom < .5)),
            "headroom_below_2": int(np.count_nonzero(headroom < 2.)),
        }
    return {"status": "PASS", "prior_suite": "stage5-confirmation-v1", "outward": result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=("parity", "authority"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = parity() if args.check == "parity" else archived_authority()
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    summary = {k: {p: v for p, v in x.items() if p != "outcomes"} for k, x in result.get("groups", {}).items()}
    print(json.dumps(summary or result, indent=2))


if __name__ == "__main__":
    main()
