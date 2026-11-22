"""Release regressions for Stage 5 reset isolation and experiment evidence."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from controllers.balance_controller import BalanceGains
from docs.stage5.diagnostics import evaluate_case, local_feedback, motion_metrics
from rl import confirmation_suite, stage5
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from rl.heldout_suite import HeldoutState
from rl.policies import LQRPolicy
from rl.reset_distribution import validate_rolling_state
from scripts import run_stage4, run_stage5


def test_matched_reset_streams_physics_and_nominal_parity():
    a, b, c, d = [WheelLeggedBalanceEnv(EnvConfig(reset_distribution=p)) for p in stage5.ARMS.values()]
    replay = WheelLeggedBalanceEnv(EnvConfig(reset_distribution=stage5.ARMS["position_velocity_reset"]))
    categories = set()
    for index in range(140):
        seed = 55 if index == 0 else None
        states = [env.reset(seed=seed) for env in (a, b, c, d, replay)]
        pitch_a = states[0][1]["init_pitch_rad"]
        assert all(info["init_pitch_rad"] == pitch_a for _, info in states)
        assert states[0][1] == {"init_pitch_rad": pitch_a, "env_version": "v2"}
        np.testing.assert_array_equal(states[3][0], states[4][0])
        np.testing.assert_array_equal(d.data.qpos, replay.data.qpos)
        np.testing.assert_array_equal(d.data.qvel, replay.data.qvel)
        offs_b, speed_c = states[1][1]["init_position_offset_m"], states[2][1]["init_axle_speed_m_s"]
        assert states[1][1]["init_axle_speed_m_s"] == states[2][1]["init_position_offset_m"] == 0.0
        assert states[3][1]["init_position_offset_m"] == offs_b and states[3][1]["init_axle_speed_m_s"] == speed_c
        x0 = a.data.joint("root").qpos[0]
        for env, x, speed in ((a, x0, 0.), (b, x0 + offs_b, 0.), (c, x0, speed_c), (d, x0 + offs_b, speed_c)):
            validate_rolling_state(env, x, speed, 0.)
        if offs_b == speed_c == 0:
            np.testing.assert_array_equal(a.data.qpos, d.data.qpos)
            np.testing.assert_array_equal(a.data.qvel, d.data.qvel)
            np.testing.assert_array_equal(states[0][0], states[3][0])
        categories.add(stage5.reset_category(offs_b, speed_c))
    assert len(categories) == 4
    explicit = [env.reset(seed=57, options={"init_pitch_rad": .03}) for env in (a, b, c, d)]
    for obs, info in explicit:
        np.testing.assert_array_equal(obs, explicit[0][0])
        assert info == explicit[0][1]


def test_matrix_frozen_and_production_budget_explicit():
    configs = [stage5.frozen_training_config(arm) for arm in stage5.ARMS]
    assert len(set(stage5.JOBS)) == 20
    assert stage5.ACTUAL * len(stage5.JOBS) == 3_031_040
    for cfg in configs:
        cfg["env"].pop("reset_distribution")
    assert all(cfg == configs[0] for cfg in configs)
    for arm, seed in stage5.JOBS:
        assert run_stage5.child_command(arm, seed)[-7:] == [
            "--total-timesteps", "150000", "--reset-distribution", stage5.ARMS[arm],
            "--reset-protocol", "stage5", "--require-valid-evidence"]
    arm, seed = stage5.JOBS[0]
    with pytest.raises(ValueError, match="Invalid stage5"):
        stage5.verify_training_config(arm, seed, 500_000, stage5.frozen_training_config(arm), "stage5")


def test_confirmation_fingerprint_physics_and_uniqueness(tmp_path, monkeypatch):
    env = WheelLeggedBalanceEnv()
    suite = confirmation_suite.load_confirmation_suite()
    validated = confirmation_suite.validate_confirmation_suite(env, suite)
    assert all(validated[f"{g}_{d}"] == 16 for g in ("moderate", "stress") for d in ("inward", "outward"))
    modified = copy.deepcopy(suite)
    modified["states"][0]["qvel"][0] += 0.01
    target = tmp_path / "modified.json"
    target.write_text(json.dumps(modified))
    monkeypatch.setattr(confirmation_suite, "PATH", target)
    with pytest.raises(ValueError, match="fingerprint"):
        confirmation_suite.load_confirmation_suite()


def test_replay_longitudinal_diagnostics_and_lqr_slopes():
    runtime = motion_metrics(np.array([.09, .101, .099]), np.array([.2, .12, -.03]), -.5, .01)
    assert runtime["first_cycle_braking_dv_m_s"] == pytest.approx(.08)
    assert runtime["outside_envelope_s"] == .01 and runtime["velocity_recovery_time_s"] == .02
    assert runtime["additional_peak_m"] == pytest.approx(.011)
    assert runtime["final_window_x_bias_m"] == pytest.approx(.100)
    env, lqr = WheelLeggedBalanceEnv(), LQRPolicy(BalanceGains()).predict
    # Replay a historical start to test the callback without measuring the confirmation suite.
    from rl.recovery_suite import load_recovery_suite
    row = load_recovery_suite()["states"][0]
    result, rollout, vx = evaluate_case(env, HeldoutState(**row["condition"]), (row["qpos"], row["qvel"]), row, lqr)
    assert result["survival"] and len(vx) == len(rollout.trace.xs_m) + 1
    assert result["initial_vx_m_s"] == row["qvel"][0]
    local = local_feedback(env, lqr)
    assert local["position"]["reported_slope"] == pytest.approx(2.24, rel=1e-5)
    assert local["rolling_velocity"]["reported_slope"] == pytest.approx(20.604444, rel=1e-5)


def test_release_guard_and_sequential_failure(tmp_path, monkeypatch):
    gate = tmp_path / "release.json"
    gate.write_text(json.dumps({"decision": "NO-GO"}))
    with pytest.raises(ValueError, match="missing or stale"):
        run_stage5.require_release(gate, {})
    jobs = stage5.JOBS[:3]
    calls = []
    monkeypatch.setattr(run_stage4, "source_hash", lambda: "frozen")

    def run_child(cmd, **kwargs):
        calls.append(cmd)
        return type("Child", (), {"returncode": 4})()

    monkeypatch.setattr(run_stage4.subprocess, "run", run_child)
    with pytest.raises(RuntimeError, match="Training exited 4"):
        run_stage4.run(tmp_path, {"provenance": {"source_hash": "frozen"}},
                      {jobs[0]: {"run_dir": "/existing"}}, stage=5, jobs=jobs, command=run_stage5.child_command)
    ledger = run_stage4.read(tmp_path / "summary.json")["results"]
    assert [row["status"] for row in ledger] == ["COMPLETED", "FAILED"]
    assert calls == [run_stage5.child_command(*jobs[1])]
