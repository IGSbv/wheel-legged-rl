"""Stage 6 release regressions for residual actuation and faithful replay."""

import json
from argparse import Namespace

import mujoco
import numpy as np
import pytest
import yaml

from controllers.balance_controller import BalanceGains
from docs.stage4.evaluate import explicit_cases
from docs.stage6.validation import check_case
from rl import stage6, stage6_suite
from rl.checkpoint_metadata import write_metadata
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from rl.evaluate import FaithfulReplayViolation, _build_env_from_resolved, _resolve_replay_config
from rl.heldout_suite import heldout_v2_states
from rl.policies import LQRPolicy
from rl.reset_distribution import apply_rolling_state
from scripts import run_stage4, run_stage6


def test_zero_parity_on_selection_and_directed_recovery():
    check_case((heldout_v2_states()[1], None, {}))
    cases = explicit_cases(stage6_suite.load_suite())
    check_case(cases[18])
    check_case(cases[-1])


@pytest.mark.parametrize("amplitude", [.5, 2.])
def test_residual_command_sign_saturation_and_reward(amplitude):
    env = WheelLeggedBalanceEnv(EnvConfig(residual_limit_nm=amplitude))
    lqr = LQRPolicy(BalanceGains())
    for direction in (-1, 1):
        obs, _ = env.reset(seed=10, options={"init_pitch_rad": 0.})
        obs, _, _, _, info = env.step([direction*2])
        record = info["residual_control"]
        assert record["lqr_nm"] == 0.
        assert record["residual_nm"] == direction * amplitude
        assert info["action_was_clipped"]
        assert info["actuator_force_wheel_L"] == info["actuator_force_wheel_R"] == direction * amplitude
        assert obs[9] == direction * amplitude / 8.
        assert info["reward_components"]["action"] == pytest.approx(-.01*(amplitude/8)**2)
        assert direction*env.data.joint("root").qvel[0] < 0

    for raw in (1., -1.):
        env.reset(seed=10, options={"init_pitch_rad": np.radians(4)})
        apply_rolling_state(env.model, env.data, .06, .55, 0.)
        mujoco.mj_forward(env.model, env.data)
        assert lqr.predict(env._get_obs()).item() == 1.
        obs, _, _, _, info = env.step([raw])
        expected = 8. if raw > 0 else 8.-amplitude
        assert info["residual_control"]["command_nm"] == expected
        assert info["residual_control"]["total_was_clipped"] == (raw > 0)
        assert info["actuator_force_wheel_L"] == info["actuator_force_wheel_R"] == expected
        assert obs[9] == expected/8.


def test_wider_envelope_has_deterministic_common_reset():
    env_cfg = [EnvConfig(reset_distribution=stage6.RESET_PROFILE, residual_limit_nm=v) for v in stage6.ARMS.values()]
    a, b = map(WheelLeggedBalanceEnv, env_cfg)
    for i in range(20):
        seed = 61 if i in (0, 12) else None
        one, qa = a.reset(seed=seed)
        two, qb = b.reset(seed=seed)
        np.testing.assert_array_equal(one, two)
        np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
        np.testing.assert_array_equal(a.data.qvel, b.data.qvel)
        assert qa == qb and a.observation_space.contains(one) and one[9] == 0.


def test_metadata_loads_residual_mapping_and_refuses_malformed_limit(tmp_path):
    base = yaml.safe_load(stage6.CONFIG.read_text())
    path = tmp_path / "paired.zip"
    path.write_bytes(b"metadata pairing fixture")
    cfg = stage6.frozen_training_config("R1")
    extra = stage6.verify_training_config("R1", 60, 50000, cfg, "stage6")
    meta = write_metadata(path, env_version="v2", obs_norm="none", reward_cfg=cfg["reward"],
                          ppo_cfg=cfg["ppo"], training_seed=60, completed_optimizer_updates=13,
                          collected_transitions=53248, env_source_rev=None, extra=extra)
    args = Namespace(model=path, obs_norm=None, env_version=None, legacy_v1=False, counterfactual=False)
    resolved = _resolve_replay_config(args, base)
    assert _build_env_from_resolved(resolved).env_cfg.residual_limit_nm == .5
    bundle = json.loads(meta.read_text())
    bundle["extra"]["residual_limit_nm"] = 2.
    meta.write_text(json.dumps(bundle))
    with pytest.raises(FaithfulReplayViolation, match="matching frozen"):
        _resolve_replay_config(args, base)
    bundle["extra"] = {"reset_protocol": "stage6"}
    meta.write_text(json.dumps(bundle))
    with pytest.raises(FaithfulReplayViolation, match="Invalid Stage 6"):
        _resolve_replay_config(args, base)


def test_matrix_and_suite_integrity(tmp_path, monkeypatch):
    assert len(set(stage6.JOBS)) == 6 and stage6.ACTUAL * len(stage6.JOBS) == 319488
    cfgs = [stage6.frozen_training_config(arm) for arm in stage6.ARMS]
    for cfg in cfgs:
        cfg["env"].pop("residual_limit_nm")
    assert cfgs[0] == cfgs[1]
    for arm, seed in stage6.JOBS:
        cmd = run_stage6.command(arm, seed)
        assert cmd[cmd.index("--total-timesteps") + 1] == "50000"
    suite = stage6_suite.load_suite()
    assert stage6_suite.validate_recovery_suite(WheelLeggedBalanceEnv(), suite)["stress_outward"] == 16
    suite["states"][0]["qvel"][0] += .01
    changed = tmp_path / "modified.json"
    changed.write_text(json.dumps(suite))
    monkeypatch.setattr(stage6_suite, "PATH", changed)
    with pytest.raises(ValueError, match="fingerprint"):
        stage6_suite.load_suite()


def test_pilot_stops_after_failed_child_and_rejects_no_go(tmp_path, monkeypatch):
    gate = tmp_path / "release.json"
    gate.write_text(json.dumps({"decision": "NO-GO"}))
    with pytest.raises(ValueError, match="missing or stale"):
        run_stage6.require_release(gate, {})
    monkeypatch.setattr(run_stage4, "source_hash", lambda: "pinned")
    failed = type("Failure", (), {"returncode": 2})()
    monkeypatch.setattr(run_stage4.subprocess, "run", lambda *args, **kwargs: failed)
    with pytest.raises(RuntimeError, match="Training exited 2"):
        run_stage4.run(tmp_path, {"provenance": {"source_hash": "pinned"}}, {},
                       stage=6, jobs=stage6.JOBS, command=run_stage6.command)
    summary = run_stage4.read(tmp_path / "summary.json")
    first, = summary["results"]
    assert first["status"] == "FAILED" and first["arm"] == "R1"



def test_raw_trainer_requires_verified_release_before_allocating(monkeypatch):
    from rl import train_ppo

    def must_not_allocate(*args, **kwargs):
        pytest.fail("Trainer allocated a run before validating evidence")

    monkeypatch.setattr(train_ppo, "allocate_run_dir", must_not_allocate)
    args = Namespace(
        config=stage6.CONFIG, env_version=None, obs_norm=None, position_loss=None,
        terminal_mode=None, log_std_init=None, seed=60, arm="R1", reset_distribution=stage6.RESET_PROFILE,
        reset_protocol="stage6", residual_limit_nm=.5, total_timesteps=50000,
    )
    with pytest.raises(ValueError, match="requires --stage6-evidence"):
        train_ppo.train(args)
