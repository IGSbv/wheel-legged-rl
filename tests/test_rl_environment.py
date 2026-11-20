"""Milestone 2.1 Gym environment unit tests.

Runs under the RL venv (requires gymnasium + mujoco + scipy). The main
tests venv also works if those packages are available; the scripts/test.sh
wrapper uses the main venv by default, so this test file is run separately
by scripts/test_rl.sh (see Milestone 2.1 docs).

Test objectives:
  * Gymnasium env_checker passes.
  * Observation/action bounds respected; dtype float32; shape invariant.
  * Policy frequency = 100 Hz, sim timestep = 2 ms, 5 sim steps per action.
  * Symmetric action maps to BOTH wheels equally.
  * Reset produces contact-consistent initial state.
  * Reward components and termination unit-tested.
  * LQR wheel torques, routed through the env, keep the robot upright for
    a full 500-step episode at 0, +/-3, +/-5 deg initial pitch - the same
    quantitative targets the Milestone 1.6 LQR already meets outside the env.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

gym_mujoco = pytest.importorskip("gymnasium")
_mj = pytest.importorskip("mujoco")

from gymnasium.utils.env_checker import check_env
from controllers.balance_controller import BalanceGains, TAU_HIP_FF, TAU_KNEE_FF
from rl.envs import WheelLeggedBalanceEnv, EnvConfig
from rl.policies import LQRPolicy
from rl.rewards import (
    RewardConfig, TerminationConfig,
    compute_reward, check_termination,
)


# --- Spaces and timing ---------------------------------------------------

def test_env_checker_passes():
    env = WheelLeggedBalanceEnv()
    check_env(env, skip_render_check=True)


def test_observation_space_shape_and_dtype():
    env = WheelLeggedBalanceEnv()
    assert env.observation_space.shape == (10,)
    assert env.observation_space.dtype == np.float32
    assert env.action_space.shape == (1,)
    assert env.action_space.dtype == np.float32


def test_sim_timestep_and_action_rate():
    env = WheelLeggedBalanceEnv()
    assert env.sim_dt == pytest.approx(0.002)
    assert env.env_cfg.control_hz == 100.0
    assert env.sim_steps_per_action == 5


def test_action_bounds_and_scaling():
    env = WheelLeggedBalanceEnv()
    assert env.action_space.low[0] == -1.0 and env.action_space.high[0] == 1.0
    # mapping: a=+1 -> +8 Nm applied to both wheel actuators.
    env.reset(seed=0)
    env.step(np.array([1.0], dtype=np.float32))
    aid_wL = env._aid["wheel_left_act"]; aid_wR = env._aid["wheel_right_act"]
    assert env.data.ctrl[aid_wL] == pytest.approx(8.0)
    assert env.data.ctrl[aid_wR] == pytest.approx(8.0)
    env.reset(seed=0)
    env.step(np.array([-0.5], dtype=np.float32))
    assert env.data.ctrl[aid_wL] == pytest.approx(-4.0)
    assert env.data.ctrl[aid_wR] == pytest.approx(-4.0)


# --- Reset consistency ---------------------------------------------------

def test_reset_grounds_both_wheels():
    env = WheelLeggedBalanceEnv()
    env.reset(seed=0, options={"init_pitch_rad": 0.0})
    _mj.mj_forward(env.model, env.data)
    fL, fR, torso_contact, _leg_contact = env._classified_contacts()
    assert fL > 1.0 and fR > 1.0, (fL, fR)
    assert not torso_contact


def test_reset_perturbation_is_contact_consistent():
    """For a pure pitch perturbation, both wheels remain in contact after reset."""
    env = WheelLeggedBalanceEnv()
    for p_deg in [-5.0, -3.0, 0.0, 3.0, 5.0]:
        env.reset(seed=0, options={"init_pitch_rad": np.radians(p_deg)})
        _mj.mj_forward(env.model, env.data)
        fL, fR, _, _ = env._classified_contacts()
        assert fL > 0.5 and fR > 0.5, (p_deg, fL, fR)


def test_reproducibility_same_seed():
    env = WheelLeggedBalanceEnv()
    env.reset(seed=11)
    o1 = env.step(np.array([0.5], dtype=np.float32))[0]
    env.reset(seed=11)
    o2 = env.step(np.array([0.5], dtype=np.float32))[0]
    np.testing.assert_allclose(o1, o2, atol=1e-12)


# --- Reward / termination unit tests --------------------------------------

def test_reward_alive_only_at_upright():
    rc = RewardConfig()
    comps = compute_reward(rc, pitch=0.0, pitch_rate=0.0, x=0.0, wheel_vel_mean=0.0,
                           action=0.0, prev_action=0.0)
    assert comps.total == pytest.approx(rc.w_alive)
    assert comps.pitch == 0.0 and comps.pitch_rate == 0.0 and comps.action == 0.0


def test_reward_pitch_costs_sign():
    rc = RewardConfig()
    c = compute_reward(rc, pitch=0.1, pitch_rate=0.0, x=0.0, wheel_vel_mean=0.0,
                       action=0.0, prev_action=0.0)
    assert c.pitch < 0.0


def test_reward_action_osc_cost():
    rc = RewardConfig()
    c0 = compute_reward(rc, pitch=0.0, pitch_rate=0.0, x=0.0, wheel_vel_mean=0.0,
                        action=0.5, prev_action=0.5)
    c1 = compute_reward(rc, pitch=0.0, pitch_rate=0.0, x=0.0, wheel_vel_mean=0.0,
                        action=0.5, prev_action=-0.5)
    assert c1.action_osc < c0.action_osc, "action-oscillation cost must be worse when action jumps"


def test_termination_tilt_triggers():
    tc = TerminationConfig(tilt_fall_rad=np.radians(10.0))
    r = check_termination(tc,
                          tilt_from_vertical_rad=np.radians(11.0),
                          torso_in_contact=False,
                          joint_violations=[],
                          both_wheels_off_counter=0)
    assert r.terminated and "tilt" in r.reason


def test_termination_body_support_triggers():
    tc = TerminationConfig(body_support_terminates=True)
    r = check_termination(tc,
                          tilt_from_vertical_rad=0.0,
                          torso_in_contact=True,
                          joint_violations=[],
                          both_wheels_off_counter=0)
    assert r.terminated and "torso" in r.reason


def test_termination_wheels_off_window():
    """Brief wheel unloading must NOT terminate; prolonged unloading must."""
    tc = TerminationConfig(both_wheels_off_cycles=10)
    assert not check_termination(tc,
                                  tilt_from_vertical_rad=0.0,
                                  torso_in_contact=False,
                                  joint_violations=[],
                                  both_wheels_off_counter=5).terminated
    r = check_termination(tc,
                          tilt_from_vertical_rad=0.0,
                          torso_in_contact=False,
                          joint_violations=[],
                          both_wheels_off_counter=20)
    assert r.terminated and "both_wheels_off" in r.reason


def test_termination_joint_limit():
    tc = TerminationConfig()
    r = check_termination(tc, tilt_from_vertical_rad=0.0, torso_in_contact=False,
                          joint_violations=["hip_pitch_left"],
                          both_wheels_off_counter=0)
    assert r.terminated and "joint_outside_limit" in r.reason


# --- LQR through the env matches outside-env behaviour --------------------

@pytest.mark.parametrize("init_deg", [0.0, +3.0, -3.0, +5.0, -5.0])
def test_lqr_policy_survives_full_episode(init_deg):
    """The validated LQR, routed through the env interface, must keep the
    robot upright for the full 500-step episode and settle below 1 deg."""
    env = WheelLeggedBalanceEnv()
    lqr = LQRPolicy(gains=BalanceGains())
    obs, _ = env.reset(seed=42, options={"init_pitch_rad": np.radians(init_deg)})
    steps = 0; pitches = []
    while True:
        a, _ = lqr(obs)
        obs, _, term, trunc, info = env.step(a)
        pitches.append(info["pitch_deg"])
        steps += 1
        if term or trunc:
            break
    assert trunc and not term, f"init {init_deg}: ended early via term={term} reason={info['termination_reason']}"
    assert steps == 500, steps
    settled = np.max(np.abs(np.array(pitches[len(pitches)//2:])))
    assert settled < 1.0, f"init {init_deg}: settled |pitch| = {settled:.3f} deg"


# --- Integration with SB3 API --------------------------------------------

def test_env_accepts_sb3_dummyvecenv():
    """DummyVecEnv wrapping compiles and steps."""
    sb3 = pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.vec_env import DummyVecEnv

    def make():
        return WheelLeggedBalanceEnv()
    vec = DummyVecEnv([make, make])
    obs = vec.reset()
    assert obs.shape == (2, 10)
    for _ in range(5):
        actions = np.zeros((2, 1), dtype=np.float32)
        obs, rew, dones, infos = vec.step(actions)
        assert obs.shape == (2, 10)
        assert rew.shape == (2,)
