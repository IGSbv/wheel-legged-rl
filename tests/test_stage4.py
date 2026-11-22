"""Regression gates for the frozen Stage 4 reset experiment."""

import copy
import json
import re

import numpy as np
import pytest

from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from rl.recovery_suite import load_recovery_suite, validate_recovery_suite
from rl.reset_distribution import ORIGINAL_RESET, RECOVERY_RESET, validate_rolling_state
from rl.stage4 import ACTUAL, ARMS, JOBS, REQUESTED, UPDATES, frozen_training_config
from rl.train_ppo import _build_eval_env
from scripts import run_stage4


def test_original_reset_keeps_historical_state_and_rng():
    original = WheelLeggedBalanceEnv(EnvConfig(reset_distribution=ORIGINAL_RESET))
    rng = np.random.default_rng(50)
    limit = np.radians(3.0)
    for i in range(24):
        expected_pitch = rng.uniform(-limit, limit)
        obs, info = original.reset(seed=50 if i == 0 else None)
        assert info == {"init_pitch_rad": expected_pitch, "env_version": "v2"}
        assert original._pitch() == pytest.approx(expected_pitch, abs=1e-15)
        assert np.count_nonzero(original.data.qvel) == 0
        assert obs[9] == 0


def test_rolling_resets_repeat_and_preserve_contact():
    cfg = EnvConfig(reset_distribution=RECOVERY_RESET)
    first, second = WheelLeggedBalanceEnv(cfg), WheelLeggedBalanceEnv(cfg)
    directions = set()
    for i in range(180):
        kwargs = {"seed": 51} if i == 0 else {}
        obs, info = first.reset(**kwargs)
        repeat, repeat_info = second.reset(**kwargs)
        np.testing.assert_array_equal(obs, repeat)
        np.testing.assert_array_equal(first.data.qpos, second.data.qpos)
        np.testing.assert_array_equal(first.data.qvel, second.data.qvel)
        assert info == repeat_info
        x, velocity, rate = (info[k] for k in ("init_x_m", "init_axle_speed_m_s", "init_pitch_rate_rad_s"))
        directions.add(np.sign(x * velocity))
        validate_rolling_state(first, x, velocity, rate)
    assert directions == {-1, 0, 1}


def test_stage4_heldout_replay_is_identical_between_arms():
    configs = [frozen_training_config(arm) for arm in ARMS]
    environments = [_build_eval_env(cfg) for cfg in configs]
    for cfg, reset in zip(configs, ARMS.values()):
        assert cfg["env"].pop("reset_distribution") == reset
    assert configs[0] == configs[1]
    for pitch in (-5, -3, 0, 3, 5):
        options = {"init_pitch_rad": np.radians(pitch)}
        for env in environments:
            env.reset(seed=123, options=options)
        np.testing.assert_array_equal(environments[0].data.qpos, environments[1].data.qpos)
        np.testing.assert_array_equal(environments[0].data.qvel, environments[1].data.qvel)
    assert (REQUESTED, ACTUAL, UPDATES) == (150000, 151552, 37)
    assert len(JOBS) == len(set(JOBS)) == 10


def test_frozen_recovery_is_unique_physically_valid_and_tamper_evident(tmp_path, monkeypatch):
    from rl import recovery_suite

    bundle = load_recovery_suite()
    assert validate_recovery_suite(WheelLeggedBalanceEnv(), bundle)["outward"] == 36
    modified = copy.deepcopy(bundle)
    modified["states"][0]["qvel"][0] += 0.01
    path = tmp_path / "modified.json"
    path.write_text(json.dumps(modified))
    monkeypatch.setattr(recovery_suite, "PATH", path)
    with pytest.raises(ValueError, match="fingerprint"):
        load_recovery_suite()


def test_runner_reuses_verified_jobs_and_stops_on_child_failure(tmp_path, monkeypatch):
    arm, seed = JOBS[0]
    monkeypatch.setattr(run_stage4, "source_hash", lambda: "frozen")
    calls = []

    def fail(cmd, **kwargs):
        calls.append(cmd)
        return type("Child", (), {"returncode": 7})()

    monkeypatch.setattr(run_stage4.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="Training exited 7"):
        run_stage4.run(tmp_path, {"provenance": {"source_hash": "frozen"}},
                       {(arm, seed): {"run_dir": "/existing"}})
    results = run_stage4.read(tmp_path / "summary.json")["results"]
    assert [(row["status"], row["reused"]) for row in results] == [("COMPLETED", True), ("FAILED", False)]
    assert calls == [run_stage4.child_command(*JOBS[1])]
    assert re.search(r"_s50\.log$", results[1]["log_path"])
