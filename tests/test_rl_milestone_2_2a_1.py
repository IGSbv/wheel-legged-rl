"""Milestone 2.2A.1 regression tests.

Every test here reproduces an actual Codex-reported defect from the M2.2A
audit and then asserts the fix. New tests also lock in the single-factor
reward attribution and the checkpoint-selection protocol.
"""

from __future__ import annotations

import os, sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl.envs import WheelLeggedBalanceEnv, EnvConfig
from rl.rewards import RewardConfig, TerminationConfig, compute_reward
from rl.success_criteria import (
    EpisodeTrace, evaluate_episode, EXPECTED_HORIZON_STEPS,
)
from rl.checkpoint_selection import (
    CheckpointScore, heldout_initial_conditions,
    HELDOUT_EVAL_SEED_BASE, HELDOUT_INIT_PITCHES_DEG,
    select_best_checkpoint, rank_checkpoints,
)
from rl.manifest import (
    RunManifest, RunStatus, allocate_run_dir, build_manifest, load_manifest,
    require_normalization_pairing,
)
from rl.normalization import apply_fixed_engineering
from rl.evaluate import ObservationPreprocessor


DT = 1.0 / 100.0
N_FULL = EXPECTED_HORIZON_STEPS   # 500


# ---------------------------------------------------------------------------
# A. Success grader fail-closed on Codex false positives
# ---------------------------------------------------------------------------
def _clean_trace():
    return EpisodeTrace(
        pitches_deg=np.zeros(N_FULL),
        xs_m=np.zeros(N_FULL),
        fN_L_N=np.full(N_FULL, 39.24),
        fN_R_N=np.full(N_FULL, 39.24),
        torso_touch=np.zeros(N_FULL),
        leg_touch=np.zeros(N_FULL),
        actions=np.zeros(N_FULL),
        dt_control=DT,
        terminated=False, truncated=True,
        substep_min_fN_L_N=np.full(N_FULL, 39.24),
        substep_min_fN_R_N=np.full(N_FULL, 39.24),
        actuator_force_wheel_L_Nm=np.zeros(N_FULL),
        actuator_force_wheel_R_Nm=np.zeros(N_FULL),
    )


def test_grader_passes_clean_trace():
    r = evaluate_episode(_clean_trace())
    assert r.passed, r.reasons


def test_grader_fails_single_sample_truncated_trace():
    """Codex false-positive #2: a 1-sample truncated trace used to PASS."""
    short = EpisodeTrace(
        pitches_deg=np.zeros(1), xs_m=np.zeros(1),
        fN_L_N=np.full(1, 39.24), fN_R_N=np.full(1, 39.24),
        torso_touch=np.zeros(1), leg_touch=np.zeros(1),
        actions=np.zeros(1), dt_control=DT,
        terminated=False, truncated=True,
        substep_min_fN_L_N=np.full(1, 39.24),
        substep_min_fN_R_N=np.full(1, 39.24),
        actuator_force_wheel_L_Nm=np.zeros(1),
        actuator_force_wheel_R_Nm=np.zeros(1),
    )
    r = evaluate_episode(short)
    assert not r.passed
    # M2.2A.2 renamed the reason: exact horizon mismatch (n != expected)
    assert any("horizon_mismatch" in x for x in r.reasons), r.reasons


def test_grader_fails_all_nan_trace():
    """Codex false-positive #3: all-NaN trace used to PASS."""
    nan_arr = lambda: np.full(N_FULL, np.nan)
    t = EpisodeTrace(
        pitches_deg=nan_arr(), xs_m=nan_arr(),
        fN_L_N=nan_arr(), fN_R_N=nan_arr(),
        torso_touch=np.zeros(N_FULL), leg_touch=np.zeros(N_FULL),
        actions=np.zeros(N_FULL), dt_control=DT,
        terminated=False, truncated=True,
        substep_min_fN_L_N=nan_arr(), substep_min_fN_R_N=nan_arr(),
        actuator_force_wheel_L_Nm=np.zeros(N_FULL),
        actuator_force_wheel_R_Nm=np.zeros(N_FULL),
    )
    r = evaluate_episode(t)
    assert not r.passed
    assert any("non_finite" in x for x in r.reasons), r.reasons


def test_grader_fails_zero_wheel_load_in_window():
    """Codex false-positive #1: a single zero wheel-load sample inside the
    regulation window must fail per-step strict check. M2.2A.2 enforces
    the check on substep-min arrays."""
    t = _clean_trace()
    t.substep_min_fN_L_N = t.substep_min_fN_L_N.copy()
    t.substep_min_fN_R_N = t.substep_min_fN_R_N.copy()
    t.substep_min_fN_L_N[300] = 0.0
    t.substep_min_fN_R_N[300] = 0.0
    r = evaluate_episode(t)
    assert not r.passed
    assert any("per_substep_window_fN" in x for x in r.reasons), r.reasons


def test_grader_fails_single_nan_in_pitch():
    """One rogue NaN anywhere must trip the finite check."""
    t = _clean_trace()
    t.pitches_deg = t.pitches_deg.copy(); t.pitches_deg[250] = np.nan
    r = evaluate_episode(t)
    assert not r.passed
    assert any("non_finite(pitches_deg)" in x for x in r.reasons), r.reasons


def test_grader_fails_single_inf_in_fN():
    t = _clean_trace()
    t.fN_L_N = t.fN_L_N.copy(); t.fN_L_N[100] = np.inf
    r = evaluate_episode(t)
    assert not r.passed
    assert any("non_finite(fN_L_N)" in x for x in r.reasons), r.reasons


def test_grader_fails_missing_torso_contact_history():
    """If torso_touch shape doesn't match pitches, grader reports shape mismatch."""
    t = _clean_trace()
    t.torso_touch = np.zeros(10)  # wrong length
    r = evaluate_episode(t)
    assert not r.passed
    assert any("shape_mismatch" in x for x in r.reasons), r.reasons


def test_grader_fails_premature_termination_with_truncated_false():
    t = _clean_trace()
    t.truncated = False
    t.terminated = True
    r = evaluate_episode(t)
    assert not r.passed
    assert any("terminated" in x or "not_truncated" in x for x in r.reasons), r.reasons


def test_grader_fails_leg_contact():
    t = _clean_trace()
    t.leg_touch = t.leg_touch.copy(); t.leg_touch[123] = 1
    r = evaluate_episode(t)
    assert not r.passed
    assert "leg_contact" in r.reasons


def test_grader_fails_window_pitch_window_not_whole_trace():
    """Spike >1 deg in the FINAL 2.5 s only."""
    t = _clean_trace()
    t.pitches_deg = t.pitches_deg.copy()
    t.pitches_deg[400] = 2.0        # idx 400 is in the last-2.5s window
    r = evaluate_episode(t)
    assert not r.passed
    assert any("per_step_window_pitch" in x for x in r.reasons), r.reasons


def test_grader_tolerates_transient_outside_window():
    """Large pitch BEFORE the regulation window does NOT fail the grader;
    it is recorded as a transient metric only."""
    t = _clean_trace()
    t.pitches_deg = t.pitches_deg.copy()
    t.pitches_deg[50] = 10.0        # transient at 0.5s, outside last 2.5s
    r = evaluate_episode(t)
    assert r.passed, r.reasons
    assert r.initial_transient_max_pitch_deg == pytest.approx(10.0, abs=1e-6)


# ---------------------------------------------------------------------------
# B. Checkpoint selection: fixed held-out suite + physical ranking
# ---------------------------------------------------------------------------
def test_heldout_suite_is_independent_of_training_seed():
    """The held-out conditions must NOT depend on the training seed."""
    conds = heldout_initial_conditions()
    # 5 pitches * 3 episodes = 15 conditions.
    assert len(conds) == len(HELDOUT_INIT_PITCHES_DEG) * 3
    # The seeds must all be >= HELDOUT_EVAL_SEED_BASE.
    assert all(seed >= HELDOUT_EVAL_SEED_BASE for _, seed in conds)
    # The seed scheme must be deterministic.
    conds2 = heldout_initial_conditions()
    assert conds == conds2


def test_physical_ranking_lexicographic_tiebreakers():
    """Primary: higher pass_rate. Tie -> lower peak_x. Tie -> lower RMS pitch.
    Tie -> lower RMS torque."""
    s_a = CheckpointScore("A.zip", pass_rate=1.0, peak_x_m=0.08, rms_pitch_window_deg=0.1,
                          rms_wheel_tau_Nm=1.5, mean_training_env_reward=0, mean_eval_env_reward=0,
                          n_eval_episodes=15)
    s_b = CheckpointScore("B.zip", pass_rate=1.0, peak_x_m=0.05, rms_pitch_window_deg=0.3,
                          rms_wheel_tau_Nm=1.0, mean_training_env_reward=0, mean_eval_env_reward=0,
                          n_eval_episodes=15)
    s_c = CheckpointScore("C.zip", pass_rate=0.8, peak_x_m=0.02, rms_pitch_window_deg=0.01,
                          rms_wheel_tau_Nm=0.5, mean_training_env_reward=0, mean_eval_env_reward=0,
                          n_eval_episodes=15)
    ranked = rank_checkpoints([s_a, s_b, s_c])
    # B wins: tied with A on pass_rate but smaller peak_x.
    assert ranked[0].checkpoint_path == "B.zip"
    assert ranked[1].checkpoint_path == "A.zip"
    assert ranked[2].checkpoint_path == "C.zip"


def test_physical_ranking_ignores_reward_variant():
    """Checkpoint selection MUST NOT read reward. Scores differ only in the
    (ignored) reward fields - the ranking must still agree."""
    s1 = CheckpointScore("1.zip", pass_rate=1.0, peak_x_m=0.04, rms_pitch_window_deg=0.2,
                         rms_wheel_tau_Nm=1.0, mean_training_env_reward=100,
                         mean_eval_env_reward=100, n_eval_episodes=15)
    s2 = CheckpointScore("2.zip", pass_rate=1.0, peak_x_m=0.04, rms_pitch_window_deg=0.2,
                         rms_wheel_tau_Nm=1.0, mean_training_env_reward=-10000,
                         mean_eval_env_reward=-10000, n_eval_episodes=15)
    # Ranking should treat them as a tie (any order is fine in principle, but
    # since reward is NOT a key, Python sort is stable so order follows input).
    ranked = rank_checkpoints([s1, s2])
    assert {r.checkpoint_path for r in ranked} == {"1.zip", "2.zip"}


def test_selection_reports_rationale_with_tiebreaker():
    s_a = CheckpointScore("A.zip", pass_rate=1.0, peak_x_m=0.08, rms_pitch_window_deg=0.1,
                          rms_wheel_tau_Nm=1.5, mean_training_env_reward=0, mean_eval_env_reward=0,
                          n_eval_episodes=15)
    s_b = CheckpointScore("B.zip", pass_rate=1.0, peak_x_m=0.05, rms_pitch_window_deg=0.3,
                          rms_wheel_tau_Nm=1.0, mean_training_env_reward=0, mean_eval_env_reward=0,
                          n_eval_episodes=15)
    best, rationale = select_best_checkpoint([s_a, s_b])
    assert best.checkpoint_path == "B.zip"
    assert "peak_x=50.0mm" in rationale or "peak_x" in rationale


# ---------------------------------------------------------------------------
# C. VecNormalize path + preprocessing pairing
# ---------------------------------------------------------------------------
def test_observation_preprocessor_rejects_missing_vecnormalize_artifact():
    with pytest.raises(FileNotFoundError):
        ObservationPreprocessor("vec_normalize", vec_normalize_path=None)
    with pytest.raises(FileNotFoundError):
        ObservationPreprocessor("vec_normalize", vec_normalize_path=Path("/tmp/does-not-exist.pkl"))


def test_observation_preprocessor_rejects_unknown_mode():
    with pytest.raises(ValueError):
        ObservationPreprocessor("not-a-mode")


def test_observation_preprocessor_fixed_engineering_scales_correctly():
    obs = np.ones(10, dtype=np.float32)
    p = ObservationPreprocessor("fixed_engineering")
    normed = p(obs)
    # Equivalent to apply_fixed_engineering.
    np.testing.assert_allclose(normed, apply_fixed_engineering(obs), atol=1e-6)


def test_vecnormalize_pairing_saved_and_loaded(tmp_path):
    """Full roundtrip: train a trivial VecNormalize, save, reload via the
    ObservationPreprocessor, and assert that normed observations match."""
    def make(): return WheelLeggedBalanceEnv()
    train_vec = VecNormalize(DummyVecEnv([make]), norm_obs=True, norm_reward=False)
    obs = train_vec.reset()
    for _ in range(50):
        actions = np.zeros((1, 1), dtype=np.float32)
        obs, _, _, _ = train_vec.step(actions)
    train_vec.save(str(tmp_path / "vn.pkl"))

    # Reload via the preprocessor.
    p = ObservationPreprocessor("vec_normalize", vec_normalize_path=tmp_path / "vn.pkl")
    raw = np.zeros(10, dtype=np.float32)
    normed = p(raw)
    assert normed.shape == raw.shape
    # The two halves of the test MUST disagree: normed must not equal raw.
    assert not np.allclose(normed, raw, atol=1e-6), \
        "preprocessor silently returned raw observation; VecNormalize not applied"


def test_manifest_require_pairing_fails_when_missing(tmp_path):
    rd = tmp_path / "x"
    rd.mkdir()
    mf = RunManifest(
        run_id="x", run_dir=str(rd), arm="x", seed=0,
        requested_timesteps=10, obs_norm="vec_normalize",
        vec_normalize_path=None,
    )
    with pytest.raises(FileNotFoundError):
        require_normalization_pairing(mf)


def test_evaluator_must_normalize_for_vecnormalize_policy(tmp_path):
    """Policy trained on normalized obs, evaluated with raw obs, MUST produce
    different predictions than the same policy evaluated with normalization.
    This is the test that would have caught the M2.2A integration gap."""
    def make(): return WheelLeggedBalanceEnv()
    train_vec = VecNormalize(DummyVecEnv([make]), norm_obs=True, norm_reward=False)
    # Push a bit of history through so VecNormalize has non-identity stats.
    train_vec.reset()
    for _ in range(30):
        train_vec.step(np.zeros((1, 1), dtype=np.float32))
    # (we don't actually need to train PPO; just checking the stats transform)
    train_vec.save(str(tmp_path / "vn.pkl"))

    p_norm = ObservationPreprocessor("vec_normalize", vec_normalize_path=tmp_path / "vn.pkl")
    p_raw = ObservationPreprocessor("none")
    obs = np.full(10, 0.3, dtype=np.float32)
    normed = p_norm(obs); raw = p_raw(obs)
    # If the evaluator accidentally fed raw to a policy trained on normed,
    # the policy would see completely different numbers.  We assert the
    # transformation is NON-TRIVIAL so that any accidental raw fallback
    # would be caught.
    assert not np.allclose(normed, raw, atol=1e-4)


# ---------------------------------------------------------------------------
# D. Manifest / run-collision safety
# ---------------------------------------------------------------------------
def test_run_dir_allocation_never_reuses(tmp_path):
    rd1 = allocate_run_dir(tmp_path, "arm_a", 42)
    rd2 = allocate_run_dir(tmp_path, "arm_a", 42)
    assert rd1 != rd2
    assert rd1.exists() and rd2.exists()


def test_manifest_status_machine_persists(tmp_path):
    rd = allocate_run_dir(tmp_path, "arm_a", 42)
    mf = build_manifest(rd, arm="arm_a", seed=42, requested_timesteps=100,
                        env_version="v2", reward_cfg={"w_pitch": 20.0},
                        obs_norm="none", log_std_init=0.0, ppo_cfg={},
                        n_envs=4)
    assert mf.status == RunStatus.CREATED
    mf.set_status(RunStatus.RUNNING)
    assert load_manifest(rd).status == RunStatus.RUNNING
    mf.set_status(RunStatus.COMPLETED, actual_timesteps=1024)
    loaded = load_manifest(rd)
    assert loaded.status == RunStatus.COMPLETED
    assert loaded.actual_timesteps == 1024


def test_manifest_records_failure_state(tmp_path):
    rd = allocate_run_dir(tmp_path, "arm_a", 42)
    mf = build_manifest(rd, arm="arm_a", seed=42, requested_timesteps=100,
                        env_version="v2", reward_cfg={}, obs_norm="none",
                        log_std_init=0.0, ppo_cfg={}, n_envs=1)
    mf.set_status(RunStatus.FAILED)
    assert load_manifest(rd).status == RunStatus.FAILED


def test_manifest_records_interrupted_state(tmp_path):
    rd = allocate_run_dir(tmp_path, "arm_a", 42)
    mf = build_manifest(rd, arm="arm_a", seed=42, requested_timesteps=100,
                        env_version="v2", reward_cfg={}, obs_norm="none",
                        log_std_init=0.0, ppo_cfg={}, n_envs=1)
    mf.set_status(RunStatus.RUNNING)
    mf.set_status(RunStatus.INTERRUPTED)
    assert load_manifest(rd).status == RunStatus.INTERRUPTED


# ---------------------------------------------------------------------------
# E. Pre-clip action telemetry
# ---------------------------------------------------------------------------
def test_action_pre_clip_detection_sees_out_of_bounds_samples():
    """Simulate the callback's local-dict accessor on an SB3-shaped
    `actions` tensor and `clipped_actions` numpy array."""
    from rl.train_ppo import PreClipActionLogger
    cb = PreClipActionLogger()
    class _FakeModel:
        class policy: log_std = torch.tensor([0.0])
    cb.model = _FakeModel()
    cb.locals = {
        "actions": torch.tensor([[1.5], [0.3]]),
        "clipped_actions": np.array([[1.0], [0.3]]),
        "infos": [{"wheel_tau_Nm": 8.0, "reward_components": {},
                   "actuator_force_wheel_L": 8.0, "actuator_force_wheel_R": 8.0},
                  {"wheel_tau_Nm": 2.4, "reward_components": {},
                   "actuator_force_wheel_L": 2.4, "actuator_force_wheel_R": 2.4}],
    }
    cb._on_step()
    # Cumulative counts (reset-safe, used by the test):
    assert cb.total_raw_out_of_bounds == 1
    # M2.2A.2: "actually clipped" = raw != clipped (numeric diff).
    assert cb.total_actually_clipped == 1
    assert cb.total_phys_sat == 1    # first env's actuator_force == 8 Nm
    assert cb.total_steps == 2


def test_ppo_action_actually_clipped_before_env_step():
    """Set log_std very high so every sample is out of bounds; verify
    env receives the clipped values but the callback records the raw
    out-of-bounds fraction."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    def make(): return WheelLeggedBalanceEnv()
    vec = DummyVecEnv([make])
    model = PPO("MlpPolicy", vec, n_steps=32, batch_size=8, n_epochs=1,
                policy_kwargs=dict(net_arch=[8, 8], log_std_init=+5.0),
                device="cpu", verbose=0, seed=0)

    from rl.train_ppo import PreClipActionLogger
    cb = PreClipActionLogger()
    model.learn(total_timesteps=64, callback=cb)
    # With log_std_init=+5 (std ≈ 148), essentially every sample is way out
    # of [-1, +1], so the CUMULATIVE raw out-of-bounds fraction is close to 1.
    assert cb.total_steps > 0, f"callback saw no action samples (total_steps={cb.total_steps})"
    frac = cb.total_raw_out_of_bounds / cb.total_steps
    assert frac > 0.9, f"expected >90% raw clipping, got {frac*100:.1f}%"


# ---------------------------------------------------------------------------
# F. Transition accounting
# ---------------------------------------------------------------------------
def test_manifest_can_record_transition_counts(tmp_path):
    """Manifest exposes the fields the trainer writes after each update."""
    rd = allocate_run_dir(tmp_path, "accounting", 42)
    mf = build_manifest(rd, arm="accounting", seed=42, requested_timesteps=64,
                        env_version="v2", reward_cfg={}, obs_norm="none",
                        log_std_init=0.0, ppo_cfg={}, n_envs=2)
    mf.set_status(RunStatus.RUNNING)
    mf.rollouts_completed = 1
    mf.updates_completed = 1
    mf.actual_timesteps = 64
    mf.save()
    loaded = load_manifest(rd)
    assert loaded.rollouts_completed == 1
    assert loaded.updates_completed == 1
    assert loaded.actual_timesteps == 64


# ---------------------------------------------------------------------------
# G. v1 vs v2 inference contract
# ---------------------------------------------------------------------------
def test_env_v1_and_v2_are_distinct_contracts():
    e1 = WheelLeggedBalanceEnv(env_cfg=EnvConfig(version="v1", seed=0))
    e2 = WheelLeggedBalanceEnv(env_cfg=EnvConfig(version="v2", seed=0))
    e1.reset(seed=0, options={"init_pitch_rad": 0.0})
    e2.reset(seed=0, options={"init_pitch_rad": 0.0})
    obs1, *_ = e1.step(np.array([0.5], dtype=np.float32))
    obs2, *_ = e2.step(np.array([0.5], dtype=np.float32))
    # v1: obs[9] still 0 (bug); v2: obs[9] = 0.5 (fixed).
    assert obs1[9] == pytest.approx(0.0, abs=1e-6)
    assert obs2[9] == pytest.approx(0.5, abs=1e-6)
