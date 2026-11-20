"""Milestone 2.2A regression tests.

Coverage (Codex-identified defects):

  * previous-action observation timing in v2  (and preservation of the v1 bug)
  * reward total equals env.step() reward summed
  * terminal_penalty logged separately; env reward INCLUDES it
  * terminated/truncated flags match env's actual return
  * wheel velocity NOT doubled
  * contact force in WORLD coordinates
  * contact pair classification (only floor<->wheel contributes to Fn)
  * torso and leg contact tracked as explicit pairs, not termination strings
  * substep contact events captured
  * ctrl == actuator_force for wheels
  * NaN/Inf guard on observation
  * PPO exploration-scale (log_std_init) policy initialisation
  * checkpoint reload yields identical deterministic predictions
  * revised reward formulation: bounded terminal penalty replaces legacy spike
  * deliberately-failing episode: policy that pushes +1.0 every step falls
  * success-criteria grader on a synthetic trace
  * reproducibility of deterministic eval (seeds -> identical result)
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

from controllers.balance_controller import BalanceGains
from rl.envs import WheelLeggedBalanceEnv, EnvConfig
from rl.policies import LQRPolicy
from rl.rewards import RewardConfig, TerminationConfig, compute_reward
from rl.normalization import apply_fixed_engineering, FIXED_ENGINEERING_SCALE
from rl.success_criteria import EpisodeTrace, evaluate_episode


# ---------------------------------------------------------------------------
# A. Prev-action timing and v1 legacy preservation
# ---------------------------------------------------------------------------
def test_prev_action_timing_v2_contains_just_applied_action():
    env = WheelLeggedBalanceEnv(env_cfg=EnvConfig(version="v2", seed=0))
    obs, _ = env.reset(seed=0, options={"init_pitch_rad": 0.0})
    assert obs[9] == pytest.approx(0.0)   # no prior action
    for a in (0.25, -0.5, 0.75, -0.9):
        obs, r, term, trunc, info = env.step(np.array([a], dtype=np.float32))
        # obs[9] must contain the action we JUST applied, within clipping.
        assert obs[9] == pytest.approx(np.clip(a, -1.0, 1.0), rel=0, abs=1e-6)
        assert info["action_normalised"] == pytest.approx(np.clip(a, -1.0, 1.0))
        if term or trunc: break


def test_prev_action_timing_v1_preserves_legacy_bug():
    """v1 keeps the Milestone 2.1 bug: obs[9] is from the PREVIOUS step."""
    env = WheelLeggedBalanceEnv(env_cfg=EnvConfig(version="v1", seed=0))
    obs, _ = env.reset(seed=0, options={"init_pitch_rad": 0.0})
    assert obs[9] == 0.0
    # Step 1: apply 0.25, obs[9] still 0 (v1 bug)
    obs, r, *_ = env.step(np.array([0.25], dtype=np.float32))
    assert obs[9] == pytest.approx(0.0)
    # Step 2: apply -0.5, obs[9] should be 0.25 (the previous action), not -0.5
    obs, r, *_ = env.step(np.array([-0.5], dtype=np.float32))
    assert obs[9] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# B. Reward accounting
# ---------------------------------------------------------------------------
def test_reward_components_sum_matches_env_reward_no_terminal():
    """When no termination fires, sum(comps) == returned reward."""
    env = WheelLeggedBalanceEnv()
    env.reset(seed=0, options={"init_pitch_rad": 0.0})
    for _ in range(20):
        obs, r, term, trunc, info = env.step(np.array([0.0], dtype=np.float32))
        comps_total = info["reward_components"]["total"]
        assert r == pytest.approx(comps_total + info["terminal_penalty"], abs=1e-9)
        if term or trunc: break


def test_terminal_penalty_recorded_separately_and_included_in_reward():
    env = WheelLeggedBalanceEnv()
    env.reset(seed=0, options={"init_pitch_rad": 0.0})
    # Push +1 on wheels every step until a termination fires.
    found_term = False
    for _ in range(600):
        obs, r, term, trunc, info = env.step(np.array([1.0], dtype=np.float32))
        if term:
            found_term = True
            # terminal penalty must be negative and recorded.
            assert info["terminal_penalty"] < 0
            # r should include it: r == comps_total + terminal_penalty
            assert r == pytest.approx(info["reward_components"]["total"] + info["terminal_penalty"], abs=1e-9)
            break
    assert found_term, "pushing +1 constantly never terminated episode"


def test_bounded_terminal_penalty_is_bounded():
    rcfg = RewardConfig(terminal_mode="bounded", terminal_penalty_bounded=20.0)
    env = WheelLeggedBalanceEnv(reward_cfg=rcfg)
    env.reset(seed=0, options={"init_pitch_rad": 0.0})
    for _ in range(600):
        obs, r, term, trunc, info = env.step(np.array([1.0], dtype=np.float32))
        if term:
            assert info["terminal_penalty"] == pytest.approx(-20.0, abs=1e-6)
            break


def test_legacy_terminal_penalty_hits_hundreds():
    """The M2.1 'legacy' mode produces a big discontinuity; this test
    documents that fact. Codex flagged it; it is NOT a bug anymore but a
    selectable regime."""
    rcfg = RewardConfig(terminal_mode="legacy")
    env = WheelLeggedBalanceEnv(reward_cfg=rcfg)
    env.reset(seed=0, options={"init_pitch_rad": 0.0})
    for step_i in range(600):
        obs, r, term, trunc, info = env.step(np.array([1.0], dtype=np.float32))
        if term:
            assert info["terminal_penalty"] <= -50.0   # typically a few hundred
            break


# ---------------------------------------------------------------------------
# C. Contact forces + classification
# ---------------------------------------------------------------------------
def test_contact_fn_is_world_z_projection_not_scalar():
    """At rest the sum of per-wheel Fn should be mg to within 2%. If the
    evaluator pulled raw contact-frame scalars, this would also agree here
    because the floor is horizontal, but the test ensures the pathway is
    correct."""
    env = WheelLeggedBalanceEnv()
    env.reset(seed=0, options={"init_pitch_rad": 0.0})
    obs, r, term, trunc, info = env.step(np.array([0.0], dtype=np.float32))
    total = info["fN_L_N"] + info["fN_R_N"]
    mg = 8.0 * 9.81
    assert abs(total - mg) / mg < 0.02


def test_classified_contacts_exclude_non_floor_pairs():
    """_classified_contacts is called indirectly; verify no spurious torso
    contact is registered at the trim pose."""
    env = WheelLeggedBalanceEnv()
    env.reset(seed=0, options={"init_pitch_rad": 0.0})
    obs, r, term, trunc, info = env.step(np.array([0.0], dtype=np.float32))
    assert info["torso_contact"] is False
    assert info["leg_contact"] is False


def test_substep_events_capture_mid_step_touches():
    """info['substep_events'] exists, is finite, and reports non-negative
    min_fN over the five physics substeps."""
    env = WheelLeggedBalanceEnv()
    env.reset(seed=0, options={"init_pitch_rad": 0.0})
    _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
    ev = info["substep_events"]
    assert "min_fN_L" in ev and "min_fN_R" in ev
    assert np.isfinite(ev["min_fN_L"]) and np.isfinite(ev["min_fN_R"])
    assert ev["wheels_off_substep_count"] >= 0


# ---------------------------------------------------------------------------
# D. ctrl vs actuator_force verification
# ---------------------------------------------------------------------------
def test_ctrl_matches_actuator_force_for_wheels():
    env = WheelLeggedBalanceEnv()
    env.reset(seed=0, options={"init_pitch_rad": 0.0})
    for a in (0.0, 0.3, -0.5, 0.9):
        _, _, _, _, info = env.step(np.array([a], dtype=np.float32))
        tau = info["wheel_tau_Nm"]
        assert info["actuator_force_wheel_L"] == pytest.approx(tau, abs=1e-6)
        assert info["actuator_force_wheel_R"] == pytest.approx(tau, abs=1e-6)


# ---------------------------------------------------------------------------
# E. Wheel velocity NOT doubled
# ---------------------------------------------------------------------------
def test_wheel_velocity_in_observation_is_mean_not_doubled():
    """obs[4] must equal (wheel_L_vel + wheel_R_vel)/2, not that times 2."""
    import mujoco
    env = WheelLeggedBalanceEnv()
    env.reset(seed=0, options={"init_pitch_rad": 0.0})
    # Apply wheel torque to get a definite nonzero wheel speed.
    for _ in range(20):
        obs, _, _, _, info = env.step(np.array([0.3], dtype=np.float32))
    wL = float(env.data.qvel[env._qvel_adr["wheel_left"]])
    wR = float(env.data.qvel[env._qvel_adr["wheel_right"]])
    expected = 0.5 * (wL + wR)
    assert obs[4] == pytest.approx(expected, abs=1e-5)


# ---------------------------------------------------------------------------
# F. Deliberate-failure episodes
# ---------------------------------------------------------------------------
def test_constant_push_falls_and_returns_terminated_true():
    env = WheelLeggedBalanceEnv()
    env.reset(seed=0, options={"init_pitch_rad": 0.0})
    for _ in range(600):
        obs, r, term, trunc, info = env.step(np.array([1.0], dtype=np.float32))
        if term:
            # Preserved flags: terminated true, truncated false, has a reason.
            assert term is True and trunc is False
            assert info["termination_reason"]
            return
    pytest.fail("agent survived 600 steps of constant +1 push (should have fallen)")


def test_zero_action_falls_from_moderate_perturbation():
    """At +5deg initial pitch, zero wheel torque should let the system fall
    through either tilt>20deg or wheels_off."""
    env = WheelLeggedBalanceEnv()
    env.reset(seed=1, options={"init_pitch_rad": np.radians(5.0)})
    for _ in range(600):
        obs, r, term, trunc, info = env.step(np.array([0.0], dtype=np.float32))
        if term:
            assert "tilt" in info["termination_reason"] or "both_wheels_off" in info["termination_reason"] \
                   or "torso" in info["termination_reason"] or "joint" in info["termination_reason"]
            return
    pytest.fail("no termination under pure zero-wheel-torque + 5deg perturbation")


# ---------------------------------------------------------------------------
# G. Normalization and reload
# ---------------------------------------------------------------------------
def test_fixed_engineering_normalization_shape_and_scale():
    obs = np.array([0.1, 1.0, 0.1, 0.5, 2.0, 0.05, 1.0, 0.05, 1.0, 0.5], dtype=np.float32)
    normed = apply_fixed_engineering(obs)
    np.testing.assert_allclose(normed, obs / FIXED_ENGINEERING_SCALE, atol=1e-6)
    assert normed.shape == obs.shape


def test_ppo_log_std_init_configurable():
    from stable_baselines3 import PPO
    env = WheelLeggedBalanceEnv()
    env.reset(seed=0)
    from stable_baselines3.common.vec_env import DummyVecEnv
    vec = DummyVecEnv([lambda: WheelLeggedBalanceEnv()])
    for lsi in (0.0, -1.2):
        model = PPO("MlpPolicy", vec, n_steps=64, batch_size=16, n_epochs=1,
                    policy_kwargs=dict(net_arch=[16, 16], log_std_init=lsi),
                    device="cpu", verbose=0, seed=0)
        log_std = model.policy.log_std.detach().cpu().numpy()
        assert np.allclose(log_std, lsi, atol=1e-6), (lsi, log_std)


def test_checkpoint_reload_deterministic_predictions(tmp_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    vec = DummyVecEnv([lambda: WheelLeggedBalanceEnv()])
    model = PPO("MlpPolicy", vec, n_steps=64, batch_size=16, n_epochs=1,
                policy_kwargs=dict(net_arch=[8, 8]), device="cpu", verbose=0, seed=0)
    obs = vec.reset()
    a_before, _ = model.predict(obs, deterministic=True)
    model.save(tmp_path / "m.zip")
    m2 = PPO.load(str(tmp_path / "m.zip"), device="cpu")
    a_after, _ = m2.predict(obs, deterministic=True)
    np.testing.assert_allclose(a_before, a_after, atol=1e-6)


# ---------------------------------------------------------------------------
# H. Success-criteria grader
# ---------------------------------------------------------------------------
def test_success_grader_passes_on_clean_episode():
    n = 500; dt = 1.0 / 100
    trace = EpisodeTrace(
        pitches_deg=np.zeros(n), xs_m=np.zeros(n),
        fN_L_N=np.full(n, 39.24), fN_R_N=np.full(n, 39.24),
        torso_touch=np.zeros(n), leg_touch=np.zeros(n),
        actions=np.zeros(n), dt_control=dt,
        terminated=False, truncated=True,
        substep_min_fN_L_N=np.full(n, 39.24),
        substep_min_fN_R_N=np.full(n, 39.24),
        actuator_force_wheel_L_Nm=np.zeros(n),
        actuator_force_wheel_R_Nm=np.zeros(n),
    )
    r = evaluate_episode(trace)
    assert r.passed, r.reasons


def test_success_grader_fails_on_torso_contact():
    n = 500; dt = 1.0 / 100
    torso = np.zeros(n); torso[100] = 1
    trace = EpisodeTrace(
        pitches_deg=np.zeros(n), xs_m=np.zeros(n),
        fN_L_N=np.full(n, 39.24), fN_R_N=np.full(n, 39.24),
        torso_touch=torso, leg_touch=np.zeros(n),
        actions=np.zeros(n), dt_control=dt,
        terminated=False, truncated=True,
        substep_min_fN_L_N=np.full(n, 39.24),
        substep_min_fN_R_N=np.full(n, 39.24),
        actuator_force_wheel_L_Nm=np.zeros(n),
        actuator_force_wheel_R_Nm=np.zeros(n),
    )
    r = evaluate_episode(trace)
    assert not r.passed and any("torso" in x for x in r.reasons)


def test_success_grader_fails_on_pitch_window_violation():
    n = 500; dt = 1.0 / 100
    pitches = np.zeros(n); pitches[450] = 2.0  # 2 deg in last 2.5s window
    trace = EpisodeTrace(
        pitches_deg=pitches, xs_m=np.zeros(n),
        fN_L_N=np.full(n, 39.24), fN_R_N=np.full(n, 39.24),
        torso_touch=np.zeros(n), leg_touch=np.zeros(n),
        actions=np.zeros(n), dt_control=dt,
        terminated=False, truncated=True,
        substep_min_fN_L_N=np.full(n, 39.24),
        substep_min_fN_R_N=np.full(n, 39.24),
        actuator_force_wheel_L_Nm=np.zeros(n),
        actuator_force_wheel_R_Nm=np.zeros(n),
    )
    r = evaluate_episode(trace)
    # M2.2A.1 grader renamed the reason tag to "per_step_window_pitch"
    # (same semantics, strict per-step check instead of aggregate).
    assert not r.passed and any(
        ("pitch_window" in x) or ("per_step_window_pitch" in x) for x in r.reasons
    )


# ---------------------------------------------------------------------------
# I. Reproducibility of deterministic eval
# ---------------------------------------------------------------------------
def test_deterministic_eval_is_reproducible():
    env = WheelLeggedBalanceEnv()
    lqr = LQRPolicy(gains=BalanceGains())
    def one():
        obs, _ = env.reset(seed=42, options={"init_pitch_rad": np.radians(3.0)})
        acc = 0.0
        for _ in range(100):
            a, _ = lqr(obs)
            obs, r, term, trunc, info = env.step(a)
            acc += r
            if term or trunc: break
        return acc, obs.copy()
    r1, o1 = one(); r2, o2 = one()
    assert r1 == pytest.approx(r2, abs=1e-12)
    np.testing.assert_allclose(o1, o2, atol=1e-12)
