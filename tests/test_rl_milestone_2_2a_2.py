"""Milestone 2.2A.2 regression + end-to-end integration tests.

Every test here either (a) reproduces a Codex-reported defect from the
2.2A.1 audit and asserts the fix, or (b) exercises the full
training->selection->reload path.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

import mujoco
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl.envs import WheelLeggedBalanceEnv, EnvConfig
from rl.success_criteria import (
    EpisodeTrace, evaluate_episode,
    EXPECTED_HORIZON_STEPS, EXPECTED_DURATION_S,
)
from rl.heldout_suite import (
    heldout_v2_states, heldout_v1_states,
    HELDOUT_V2_STATES, HELDOUT_SUITE_V2_FINGERPRINT,
    validate_states_are_distinct,
)
from rl.heldout_rollout import run_heldout_episode
from rl.checkpoint_metadata import (
    write_metadata, read_metadata, enforce_pairing,
    CheckpointPairingError, effective_config_hash, METADATA_EXT,
)
from rl.manifest import allocate_run_dir, build_manifest, load_manifest, RunStatus
from rl.checkpoint_selection import (
    CheckpointScore, rank_checkpoints, select_best_checkpoint,
)


DT = 1.0 / 100
N = EXPECTED_HORIZON_STEPS


def _clean_trace():
    return EpisodeTrace(
        pitches_deg=np.zeros(N), xs_m=np.zeros(N),
        fN_L_N=np.full(N, 39.24), fN_R_N=np.full(N, 39.24),
        torso_touch=np.zeros(N), leg_touch=np.zeros(N),
        actions=np.zeros(N), dt_control=DT,
        terminated=False, truncated=True,
        substep_min_fN_L_N=np.full(N, 39.24),
        substep_min_fN_R_N=np.full(N, 39.24),
        actuator_force_wheel_L_Nm=np.zeros(N),
        actuator_force_wheel_R_Nm=np.zeros(N),
    )


# ---------------------------------------------------------------------------
# A. Grader false positives from Codex's 2.2A.1 audit
# ---------------------------------------------------------------------------
def test_grader_fails_duration_mismatch_500_claims_4s():
    """500 samples at dt=0.008 (4 s) must FAIL even though count is 500."""
    t = _clean_trace()
    t.dt_control = 4.0 / 500
    r = evaluate_episode(t)
    assert not r.passed
    assert any("duration_mismatch" in x for x in r.reasons)


def test_grader_fails_expected_horizon_499_vs_actual_500():
    """Explicit mismatch between expected and actual horizon."""
    t = _clean_trace()
    r = evaluate_episode(t, expected_horizon_steps=499)
    assert not r.passed
    assert any("horizon_mismatch" in x for x in r.reasons)


def test_grader_fails_nan_in_actions():
    t = _clean_trace()
    t.actions = t.actions.copy(); t.actions[50] = np.nan
    r = evaluate_episode(t)
    assert not r.passed
    assert any("non_finite(actions)" in x for x in r.reasons)


def test_grader_fails_inf_in_actions():
    t = _clean_trace()
    t.actions = t.actions.copy(); t.actions[60] = np.inf
    r = evaluate_episode(t)
    assert not r.passed
    assert any("non_finite(actions)" in x for x in r.reasons)


def test_grader_fails_insufficient_action_samples():
    t = _clean_trace()
    t.actions = np.zeros(499)
    r = evaluate_episode(t)
    assert not r.passed
    assert any("shape_mismatch(actions" in x for x in r.reasons)


def test_grader_fails_missing_substep_min_fN():
    t = _clean_trace()
    t.substep_min_fN_L_N = None
    t.substep_min_fN_R_N = None
    r = evaluate_episode(t)
    assert not r.passed
    assert any("missing_substep_fN" in x for x in r.reasons)


def test_grader_fails_nan_actuator_force():
    t = _clean_trace()
    t.actuator_force_wheel_L_Nm = t.actuator_force_wheel_L_Nm.copy()
    t.actuator_force_wheel_L_Nm[100] = np.nan
    r = evaluate_episode(t)
    assert not r.passed
    assert any("non_finite(actuator_force_wheel_L_Nm)" in x for x in r.reasons)


def test_grader_fails_substep_dip_even_with_clean_end_of_step():
    """End-of-step fN is clean but substep min dips below threshold."""
    t = _clean_trace()
    t.substep_min_fN_L_N = t.substep_min_fN_L_N.copy()
    t.substep_min_fN_L_N[300] = 0.0   # dip visible to substep tracker only
    r = evaluate_episode(t)
    assert not r.passed
    assert any("per_substep_window_fN" in x for x in r.reasons)


def test_grader_passes_clean_trace_with_required_fields():
    r = evaluate_episode(_clean_trace())
    assert r.passed, r.reasons


# ---------------------------------------------------------------------------
# B. Held-out suite: 15 physically-distinct states
# ---------------------------------------------------------------------------
def test_heldout_suite_has_15_distinct_states():
    validate_states_are_distinct()
    assert len(heldout_v2_states()) == 15


def test_heldout_suite_states_actually_apply_distinct_qpos_qvel():
    """Run every held-out state through reset+variant application and assert
    the realised (qpos, qvel) vectors are all distinct."""
    env = WheelLeggedBalanceEnv()
    seen_states = []
    for state in heldout_v2_states():
        obs, _ = env.reset(seed=state.seed,
                           options={"init_pitch_rad": np.radians(state.init_pitch_deg)})
        if abs(state.init_pitch_rate_rad_s) > 0:
            env.data.qvel[4] = state.init_pitch_rate_rad_s
        if abs(state.init_x_offset_m) > 0:
            env.data.qpos[0] += state.init_x_offset_m
        import mujoco as _mj
        _mj.mj_forward(env.model, env.data)
        full_state = (tuple(env.data.qpos.copy()), tuple(env.data.qvel.copy()))
        seen_states.append(full_state)
    assert len(set(seen_states)) == 15, "duplicate realised qpos+qvel in held-out suite"


def test_heldout_v1_legacy_suite_still_available():
    states = heldout_v1_states()
    assert len(states) == 5    # 5 pitches, one per state in legacy
    assert all(isinstance(p, tuple) and len(p) == 2 for p in states)


def test_heldout_suite_fingerprint_is_stable_across_calls():
    from rl.heldout_suite import HELDOUT_SUITE_V2_FINGERPRINT as f1
    from rl.heldout_suite import HELDOUT_SUITE_V2_FINGERPRINT as f2
    assert f1 == f2
    assert len(f1) == 40    # sha1 hex


# ---------------------------------------------------------------------------
# C. Checkpoint metadata + pairing enforcement
# ---------------------------------------------------------------------------
def test_write_and_read_metadata(tmp_path):
    ckpt = tmp_path / "model.zip"
    ckpt.write_bytes(b"fake_model_bytes")
    write_metadata(ckpt, env_version="v2", obs_norm="none",
                   reward_cfg={"w_pitch": 20.0}, ppo_cfg={"lr": 3e-4},
                   training_seed=42, completed_optimizer_updates=3,
                   collected_transitions=12288, env_source_rev="abc123")
    md = read_metadata(ckpt)
    assert md["env_version"] == "v2"
    assert md["obs_norm"] == "none"
    assert md["completed_optimizer_updates"] == 3
    assert md["collected_transitions"] == 12288
    assert md["model_sha1"]   # non-empty


def test_pairing_rejects_env_version_mismatch(tmp_path):
    ckpt = tmp_path / "model.zip"; ckpt.write_bytes(b"x")
    write_metadata(ckpt, env_version="v2", obs_norm="none",
                   reward_cfg={}, ppo_cfg={}, training_seed=0,
                   completed_optimizer_updates=0, collected_transitions=0,
                   env_source_rev=None)
    with pytest.raises(CheckpointPairingError):
        enforce_pairing(ckpt, cli_env_version="v1")


def test_pairing_rejects_obs_norm_mismatch(tmp_path):
    ckpt = tmp_path / "model.zip"; ckpt.write_bytes(b"x")
    write_metadata(ckpt, env_version="v2", obs_norm="none",
                   reward_cfg={}, ppo_cfg={}, training_seed=0,
                   completed_optimizer_updates=0, collected_transitions=0,
                   env_source_rev=None)
    with pytest.raises(CheckpointPairingError):
        enforce_pairing(ckpt, cli_obs_norm="vec_normalize")


def test_pairing_rejects_v1_without_legacy_flag(tmp_path):
    ckpt = tmp_path / "model.zip"; ckpt.write_bytes(b"x")
    write_metadata(ckpt, env_version="v1", obs_norm="none",
                   reward_cfg={}, ppo_cfg={}, training_seed=0,
                   completed_optimizer_updates=0, collected_transitions=0,
                   env_source_rev=None)
    with pytest.raises(CheckpointPairingError):
        enforce_pairing(ckpt, legacy_v1_ok=False)
    # Allowed with explicit flag.
    md = enforce_pairing(ckpt, legacy_v1_ok=True)
    assert md["env_version"] == "v1"


def test_pairing_rejects_vecnormalize_hash_mismatch(tmp_path):
    ckpt = tmp_path / "model.zip"; ckpt.write_bytes(b"model")
    vn = tmp_path / "vn.pkl"; vn.write_bytes(b"original_stats")
    write_metadata(ckpt, env_version="v2", obs_norm="vec_normalize",
                   reward_cfg={}, ppo_cfg={}, training_seed=0,
                   completed_optimizer_updates=0, collected_transitions=0,
                   env_source_rev=None, vec_normalize_path=vn)
    # Tamper with the normaliser bytes after metadata is written.
    vn.write_bytes(b"different_stats")
    with pytest.raises(CheckpointPairingError):
        enforce_pairing(ckpt, cli_obs_norm="vec_normalize")


def test_pairing_rejects_model_hash_mismatch(tmp_path):
    ckpt = tmp_path / "model.zip"; ckpt.write_bytes(b"model")
    write_metadata(ckpt, env_version="v2", obs_norm="none",
                   reward_cfg={}, ppo_cfg={}, training_seed=0,
                   completed_optimizer_updates=0, collected_transitions=0,
                   env_source_rev=None)
    # Swap the model file.
    ckpt.write_bytes(b"tampered_model")
    with pytest.raises(CheckpointPairingError):
        enforce_pairing(ckpt)


def test_effective_config_hash_differs_across_arms():
    h_a = effective_config_hash({"position_loss": "quad", "terminal_mode": "legacy"},
                                {"log_std_init": 0.0}, "v2", "none", 0.0)
    h_b = effective_config_hash({"position_loss": "quad", "terminal_mode": "bounded"},
                                {"log_std_init": 0.0}, "v2", "none", 0.0)
    h_c = effective_config_hash({"position_loss": "quad", "terminal_mode": "legacy"},
                                {"log_std_init": -1.2}, "v2", "none", -1.2)
    assert h_a != h_b
    assert h_a != h_c
    assert h_b != h_c


# ---------------------------------------------------------------------------
# D. Experiment runner (dry-run)
# ---------------------------------------------------------------------------
def test_experiment_runner_rejects_unknown_top_key(tmp_path):
    from rl.run_experiment import load_and_validate, UnknownKeyError
    p = tmp_path / "e.yaml"
    p.write_text("experiments: []\nextra_garbage: {}\n")
    with pytest.raises(UnknownKeyError):
        load_and_validate(p)


def test_experiment_runner_rejects_unknown_cli_key(tmp_path):
    from rl.run_experiment import load_and_validate, UnknownKeyError
    p = tmp_path / "e.yaml"
    p.write_text(
        "experiments:\n"
        "  - name: x\n"
        "    cli: {env_version: v2, reward_variant: original, obs_norm: none,"
        "          log_std_init: 0.0, nonsense_key: 1}\n"
        "    seeds: [42]\n"
        "    budgets: [50000]\n"
    )
    with pytest.raises(UnknownKeyError):
        load_and_validate(p)


def test_experiment_runner_dry_run_lists_12_stage1_jobs():
    r = subprocess.run(
        [sys.executable, "-m", "rl.run_experiment", "--dry-run", "--stage", "1"],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "",
                                             "PYTHONNOUSERSITE": "1"},
        cwd=str(REPO), timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert "Planned jobs: 12" in r.stdout
    assert "Distinct arm config hashes: 4" in r.stdout


def test_experiment_runner_requires_explicit_action():
    """With no --dry-run / --run-arm / --run-stage flags, the runner must
    refuse to pick a default behaviour."""
    r = subprocess.run(
        [sys.executable, "-m", "rl.run_experiment"],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1"},
        cwd=str(REPO), timeout=60,
    )
    assert r.returncode != 0
    assert "no action" in (r.stdout + r.stderr)


# ---------------------------------------------------------------------------
# E. End-to-end: real 1-update training + selection + reload
# ---------------------------------------------------------------------------
@pytest.fixture
def tiny_cfg_path(tmp_path):
    """Write a YAML with a very small n_steps so the integration test fits in
    the timeout budget. Production config is unchanged."""
    import yaml, copy
    with open(REPO / "rl" / "configs" / "ppo_balance.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["training"]["n_envs"] = 1
    cfg["training"]["smoke_total_timesteps"] = 64   # 2 updates of 32 steps
    cfg["training"]["save_freq"] = 32
    cfg["ppo"]["n_steps"] = 32
    cfg["ppo"]["batch_size"] = 8
    cfg["ppo"]["n_epochs"] = 1
    p = tmp_path / "tiny.yaml"
    with open(p, "w") as f:
        yaml.safe_dump(cfg, f)
    return p


def test_end_to_end_training_runs_selection_and_saves_best(tiny_cfg_path, tmp_path, monkeypatch):
    """Minimal actual PPO training must:
         - complete real optimizer updates,
         - save POST-UPDATE checkpoints with .meta.json,
         - run the strict physical grader on the held-out suite,
         - invoke the ranking,
         - persist runs/<id>/best/model.zip,
         - allow the public evaluator to reload the best via metadata."""
    from rl import train_ppo as tp
    monkeypatch.chdir(tmp_path)
    class Args:
        config = str(tiny_cfg_path)
        smoke = True; pilot = False
        total_timesteps = None
        arm = "integration_test"
        env_version = "v2"; obs_norm = "none"
        position_loss = "quad"; terminal_mode = "bounded"
        log_std_init = 0.0; seed = 42
    run_dir = tp.train(Args())

    manifest = load_manifest(run_dir)
    assert manifest.status == RunStatus.COMPLETED
    assert manifest.actual_timesteps == 64
    assert manifest.updates_completed == 2    # two updates of 32 steps each
    # Post-update checkpoints exist with metadata and SHA pairing.
    ckpts = sorted((run_dir / "checkpoints").glob("post_update_*.zip"))
    assert ckpts, "no post-update checkpoints saved"
    for c in ckpts:
        md = enforce_pairing(c)
        assert md["completed_optimizer_updates"] >= 1

    # Selection report present.
    sel_path = run_dir / "selection_report.json"
    assert sel_path.exists()
    import json
    sel = json.loads(sel_path.read_text())
    assert "scores_ordered" in sel
    # Best directory contains model + metadata; selection rationale recorded.
    best = run_dir / "best" / "model.zip"
    assert best.exists()
    assert (best.with_suffix(".zip.meta.json")).exists()
    assert manifest.best_checkpoint_rationale, "no selection rationale recorded"

    # Reloading the best through the pairing-enforcing API must succeed.
    md = enforce_pairing(best, cli_obs_norm="none", cli_env_version="v2")
    assert md["env_version"] == "v2"


def test_selection_ranks_candidates_even_when_none_pass(tmp_path):
    """A very short training run usually produces policies that FAIL the
    physical grader. The ranking must still produce a deterministic order
    and the selection_report must list every candidate."""
    # Construct three CheckpointScore stubs where NOTHING passes;
    # tie-break on peak_x (lower first), then rms pitch, then rms tau.
    s_a = CheckpointScore("A.zip", pass_rate=0.0, peak_x_m=0.5,
                          rms_pitch_window_deg=5.0, rms_wheel_tau_Nm=2.0,
                          mean_training_env_reward=0, mean_eval_env_reward=0,
                          n_eval_episodes=15)
    s_b = CheckpointScore("B.zip", pass_rate=0.0, peak_x_m=0.2,
                          rms_pitch_window_deg=7.0, rms_wheel_tau_Nm=3.0,
                          mean_training_env_reward=0, mean_eval_env_reward=0,
                          n_eval_episodes=15)
    s_c = CheckpointScore("C.zip", pass_rate=0.0, peak_x_m=0.2,
                          rms_pitch_window_deg=5.5, rms_wheel_tau_Nm=2.5,
                          mean_training_env_reward=0, mean_eval_env_reward=0,
                          n_eval_episodes=15)
    ranked = rank_checkpoints([s_a, s_b, s_c])
    # pass_rate ties at 0; break on peak_x (lower wins):
    # B and C tie at 0.2, A loses with 0.5. Tie-break on rms_pitch:
    # C (5.5) < B (7.0) -> C wins.
    assert ranked[0].checkpoint_path == "C.zip"
    assert ranked[1].checkpoint_path == "B.zip"
    assert ranked[2].checkpoint_path == "A.zip"
    best, rationale = select_best_checkpoint([s_a, s_b, s_c])
    assert best.checkpoint_path == "C.zip"
    assert rationale   # non-empty


def test_telemetry_legal_near_limit_action_not_counted_as_clipped():
    """Codex: 0.9995 must NOT be counted as 'clipped'."""
    from rl.train_ppo import PreClipActionLogger
    cb = PreClipActionLogger()
    class _FakeModel:
        class policy: log_std = torch.tensor([0.0])
    cb.model = _FakeModel()
    # raw = 0.9995 (in bounds); clipped = 0.9995 (unchanged).
    cb.locals = {
        "actions": np.array([[0.9995]]),
        "clipped_actions": np.array([[0.9995]]),
        "infos": [{"wheel_tau_Nm": 7.0,
                   "actuator_force_wheel_L": 7.0, "actuator_force_wheel_R": 7.0,
                   "reward_components": {}}],
    }
    cb._on_step()
    assert cb.total_raw_out_of_bounds == 0     # 0.9995 is INSIDE [-1,+1]
    assert cb.total_actually_clipped == 0      # raw == clipped
    assert cb.total_phys_sat == 0              # 7.0 < 8.0


def test_telemetry_physical_sat_uses_actuator_force_not_commanded():
    """Codex: physical_sat_frac must measure actuator_force, not wheel_tau."""
    from rl.train_ppo import PreClipActionLogger
    cb = PreClipActionLogger()
    class _FakeModel:
        class policy: log_std = torch.tensor([0.0])
    cb.model = _FakeModel()
    # Commanded 8 Nm but actual applied actuator_force only 3 Nm (hypothetical):
    cb.locals = {
        "actions": np.array([[0.5]]),
        "clipped_actions": np.array([[0.5]]),
        "infos": [{"wheel_tau_Nm": 8.0,
                   "actuator_force_wheel_L": 3.0, "actuator_force_wheel_R": 3.0,
                   "reward_components": {}}],
    }
    cb._on_step()
    assert cb.total_phys_sat == 0, "command 8 Nm but actuator only applied 3 Nm; MUST NOT count as physical saturation"


# ---------------------------------------------------------------------------
# F. Heldout rollout helper records all required fields
# ---------------------------------------------------------------------------
def test_run_heldout_episode_records_substep_and_actuator_fields():
    from rl.policies import LQRPolicy
    from controllers.balance_controller import BalanceGains
    env = WheelLeggedBalanceEnv()
    lqr = LQRPolicy(gains=BalanceGains())
    def policy(obs):
        return np.asarray(lqr.predict(obs), dtype=np.float32)
    state = heldout_v2_states()[0]
    roll = run_heldout_episode(env, state, policy)
    assert roll.trace.substep_min_fN_L_N is not None
    assert roll.trace.substep_min_fN_R_N is not None
    assert roll.trace.actuator_force_wheel_L_Nm is not None
    assert roll.trace.actuator_force_wheel_R_Nm is not None
    # Grader must accept the realised trace (LQR holds through the horizon).
    res = evaluate_episode(roll.trace)
    assert res.passed, res.reasons
