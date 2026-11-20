"""Gymnasium environment: planar pitch balance for the wheel-legged robot.

Scope (Milestone 2.1):
  * Planar balance only (symmetric left/right wheel torque, same scalar).
  * Hip/knee posture is held by the validated BalanceController's
    posture + feedforward PD; the POLICY commands only the symmetric wheel
    torque.
  * 100 Hz policy action rate, 2 ms MuJoCo timestep -> 5 sim steps / action.
  * Initial perturbation: pitch uniform in [-perturbation_pitch_rad,
    +perturbation_pitch_rad], rotated about the wheel-axle midline
    (contact-consistent).

Observation (10-dim, all float32):
    0: pitch                     [rad]
    1: pitch_rate                [rad/s]
    2: x (torso forward pos)     [m]
    3: x_dot                     [m/s]
    4: mean wheel velocity       [rad/s]
    5: mean hip pos error        [rad] (pos - Q_HIP_NOM)
    6: mean hip velocity         [rad/s]
    7: mean knee pos error       [rad] (pos - Q_KNEE_NOM)
    8: mean knee velocity        [rad/s]
    9: previous action           [-1, +1]  (already normalised)

Action (1-dim, Box in [-1, +1]):
    a -> wheel_torque = a * WHEEL_TORQUE_MAX, applied equally to L and R.

Reward and termination: see rl/rewards.py.

Reset behaviour:
  * Loads `balanced_ready` keyframe (equilibrium pose + FF ctrl).
  * Applies initial pitch perturbation via rotation-about-axle so the
    wheels remain in contact (physically consistent).
  * Clears previous-action state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

# Allow this module to be imported either from a working tree or an
# installed package. We rely on the sibling `controllers` package.
import os
import sys
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from controllers.balance_controller import (
    BalanceController, BalanceGains, Q_HIP_NOM, Q_KNEE_NOM, TAU_HIP_FF, TAU_KNEE_FF,
)
from rl.rewards import (
    RewardConfig, TerminationConfig, compute_reward, check_termination,
    to_dict_components,
)


MODEL_PATH = os.path.join(_REPO, "models", "wheel_legged.xml")

WHEEL_TORQUE_MAX = 8.0      # Nm - matches MJCF ctrlrange
AXLE_Z = 0.09               # world Z of the wheel-axle midline at trim
# At the trim, the wheel centre is slightly forward of the torso centreline
# (COM/axle offset in X); the correct pivot for "rotate about wheel contact"
# is the ground point directly below the wheel axle midpoint.
WHEEL_CONTACT_X = 0.0145702   # world X of wheel contact point at trim (measured)
WHEEL_CONTACT_Z = 0.0         # ground plane
COM_X_AT_TRIM = 0.0           # torso centre starts at x=0
COM_Z_AT_TRIM = 0.508020032191973


@dataclass
class EnvConfig:
    control_hz: float = 100.0
    max_episode_steps: int = 500       # 5.0 s at 100 Hz
    perturbation_pitch_rad: float = np.radians(3.0)
    seed: Optional[int] = None


class WheelLeggedBalanceEnv(gym.Env):
    """Planar pitch balance via symmetric wheel torque. Hip/knee posture
    held by the Milestone 1.6 controller's posture + feedforward PD."""

    metadata = {"render_modes": [], "render_fps": 100}

    OBS_DIM = 10
    ACT_DIM = 1

    def __init__(
        self,
        env_cfg: Optional[EnvConfig] = None,
        reward_cfg: Optional[RewardConfig] = None,
        term_cfg: Optional[TerminationConfig] = None,
    ):
        super().__init__()
        self.env_cfg = env_cfg or EnvConfig()
        self.reward_cfg = reward_cfg or RewardConfig()
        self.term_cfg = term_cfg or TerminationConfig()

        self.model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.data = mujoco.MjData(self.model)
        self.sim_dt = float(self.model.opt.timestep)

        if self.env_cfg.control_hz <= 0:
            raise ValueError("control_hz must be > 0")
        control_dt = 1.0 / self.env_cfg.control_hz
        self.sim_steps_per_action = int(round(control_dt / self.sim_dt))
        if abs(self.sim_steps_per_action * self.sim_dt - control_dt) > 1e-9:
            raise ValueError(
                f"sim_dt={self.sim_dt} does not divide control_dt={control_dt} evenly"
            )

        # Posture-only controller: we call `compute()` for its hip/knee FF+PD,
        # then override the wheel channel with the policy's symmetric command.
        self.posture = BalanceController(
            self.model,
            control_hz=self.env_cfg.control_hz,
            gains=BalanceGains(),      # defaults are the Milestone 1.6 LQR gains
        )

        # Resolve name->index maps once.
        self._aid = {n: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n))
                     for n in self.posture.ACTUATOR_NAMES}
        self._jid = {n: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n))
                     for n in self.posture.JOINT_NAMES}
        self._qpos_adr = {n: int(self.model.jnt_qposadr[j]) for n, j in self._jid.items()}
        self._qvel_adr = {n: int(self.model.jnt_dofadr[j]) for n, j in self._jid.items()}
        self._keyframe_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "balanced_ready"))
        self._wheel_L_gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_left_geom"))
        self._wheel_R_gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_right_geom"))
        self._torso_col_gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "torso_col"))

        # Spaces
        obs_hi = np.array([
            np.pi,          # pitch
            20.0,           # pitch_rate
            5.0,            # x
            5.0,            # x_dot
            60.0,           # wheel vel
            1.5,            # hip err
            20.0,           # hip vel
            1.5,            # knee err
            20.0,           # knee vel
            1.0,            # prev action
        ], dtype=np.float32)
        self.observation_space = spaces.Box(low=-obs_hi, high=obs_hi, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.ACT_DIM,), dtype=np.float32)

        # Transient state
        self._step_idx = 0
        self._prev_action = 0.0
        self._both_wheels_off_counter = 0

        # RNG
        self._rng = np.random.default_rng(self.env_cfg.seed)

    # ------------------------------------------------------------------
    # Core gym API
    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            # Also seed the gymnasium parent for compatibility with env_checker.
            super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._keyframe_id)

        # Initial pitch perturbation (contact-consistent rotation about axle).
        pitch_init = float(self._rng.uniform(
            -self.env_cfg.perturbation_pitch_rad,
            +self.env_cfg.perturbation_pitch_rad,
        ))
        if options and options.get("init_pitch_rad") is not None:
            pitch_init = float(options["init_pitch_rad"])
        self._apply_pitch_perturbation(pitch_init)

        mujoco.mj_forward(self.model, self.data)
        self._step_idx = 0
        self._prev_action = 0.0
        self._both_wheels_off_counter = 0
        self.posture.reset()

        obs = self._get_obs()
        info = {"init_pitch_rad": pitch_init}
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        assert action.shape == (self.ACT_DIM,), f"action shape {action.shape}"
        a_scalar = float(np.clip(action[0], -1.0, 1.0))

        # Compute posture-side torques (hip/knee) using the saved BalanceController.
        # We overwrite the wheel torque channels with the policy command.
        ctrl, _state = self.posture.compute(self.data)
        wheel_tau = a_scalar * WHEEL_TORQUE_MAX
        ctrl = ctrl.copy()
        ctrl[self._aid["wheel_left_act"]] = wheel_tau
        ctrl[self._aid["wheel_right_act"]] = wheel_tau
        ctrl = np.clip(
            ctrl,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )
        self.data.ctrl[:] = ctrl

        # Advance sim.
        wheels_off_contact_mask_this_cycle = False
        for _ in range(self.sim_steps_per_action):
            mujoco.mj_step(self.model, self.data)

        # After stepping, read contact state.
        fN_L, fN_R, torso_contact = self._contact_summary()
        wheels_off_cycle = (fN_L <= 1e-3) and (fN_R <= 1e-3)
        if wheels_off_cycle:
            self._both_wheels_off_counter += 1
        else:
            self._both_wheels_off_counter = 0

        # Observation and reward.
        obs = self._get_obs()
        pitch = self._pitch()
        pitch_rate = self._pitch_rate()
        x = float(self.data.qpos[0])
        wheel_vel_mean = 0.5 * (
            float(self.data.qvel[self._qvel_adr["wheel_left"]])
            + float(self.data.qvel[self._qvel_adr["wheel_right"]])
        )

        comps = compute_reward(
            self.reward_cfg,
            pitch=pitch, pitch_rate=pitch_rate, x=x,
            wheel_vel_mean=wheel_vel_mean,
            action=a_scalar, prev_action=self._prev_action,
        )

        # Termination
        tilt = self._tilt_from_vertical()
        joint_viol = self._joint_violations()
        term = check_termination(
            self.term_cfg,
            tilt_from_vertical_rad=tilt,
            torso_in_contact=torso_contact,
            joint_violations=joint_viol,
            both_wheels_off_counter=self._both_wheels_off_counter,
        )

        self._step_idx += 1
        truncated = self._step_idx >= self.env_cfg.max_episode_steps

        # If terminated, add a one-time fall penalty so the agent sees the
        # cost of ending the episode without waiting for alive-bonus
        # accumulation over the remaining steps.
        total_reward = comps.total
        if term.terminated:
            remaining = max(0, self.env_cfg.max_episode_steps - self._step_idx)
            total_reward -= 1.0 * remaining  # forfeit survival bonus

        info = {
            "reward_components": to_dict_components(comps),
            "termination_reason": term.reason,
            "tilt_deg": float(np.degrees(tilt)),
            "pitch_deg": float(np.degrees(pitch)),
            "fN_L_N": float(fN_L), "fN_R_N": float(fN_R),
            "wheel_tau_Nm": float(wheel_tau),
            "action_normalised": a_scalar,
            "both_wheels_off_counter": int(self._both_wheels_off_counter),
        }

        self._prev_action = a_scalar

        return obs, float(total_reward), bool(term.terminated), bool(truncated), info

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _apply_pitch_perturbation(self, pitch_rad: float):
        """Rotate the body about the ground-level wheel contact line at
        X = WHEEL_CONTACT_X (parallel to Y at Z = 0). Rotating about the
        contact line - not the axle - preserves wheel-floor contact for a
        pure pitch disturbance (axle is offset in X from torso centerline,
        so rotating about the axle lifts the wheels off the ground)."""
        half = pitch_rad / 2.0
        self.data.qpos[3:7] = [np.cos(half), 0.0, np.sin(half), 0.0]
        pivot = np.array([WHEEL_CONTACT_X, 0.0, WHEEL_CONTACT_Z])
        init_com = np.array([COM_X_AT_TRIM, 0.0, COM_Z_AT_TRIM])
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, self.data.qpos[3:7])
        R = mat.reshape(3, 3)
        self.data.qpos[0:3] = pivot + R @ (init_com - pivot)
        self.data.qvel[:] = 0.0

    def _pitch(self) -> float:
        w, x, y, z = self.data.qpos[3:7]
        s = 2.0 * (w * y - z * x)
        s = float(np.clip(s, -1.0, 1.0))
        return float(np.arcsin(s))

    def _pitch_rate(self) -> float:
        return float(self.data.qvel[4])

    def _tilt_from_vertical(self) -> float:
        w, x, y, z = self.data.qpos[3:7]
        bz_z = 1.0 - 2.0 * (x * x + y * y)
        return float(np.arccos(float(np.clip(bz_z, -1.0, 1.0))))

    def _joint_violations(self) -> list:
        """Return list of violated joint names; empty if all within range + margin."""
        out = []
        margin = self.term_cfg.joint_margin
        for jname in ("hip_pitch_left", "hip_pitch_right", "knee_pitch_left", "knee_pitch_right"):
            jid = self._jid[jname]
            lo, hi = self.model.jnt_range[jid]
            q = float(self.data.qpos[self._qpos_adr[jname]])
            if q < lo - margin or q > hi + margin:
                out.append(jname)
        return out

    def _contact_summary(self) -> tuple[float, float, bool]:
        """Return (sum Fn on wheel_L, sum Fn on wheel_R, torso_in_contact)."""
        fL = 0.0; fR = 0.0; torso_contact = False
        f6 = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            mujoco.mj_contactForce(self.model, self.data, i, f6)
            fn = float(f6[0])
            if c.geom1 == self._wheel_L_gid or c.geom2 == self._wheel_L_gid:
                fL += fn
            elif c.geom1 == self._wheel_R_gid or c.geom2 == self._wheel_R_gid:
                fR += fn
            if c.geom1 == self._torso_col_gid or c.geom2 == self._torso_col_gid:
                torso_contact = True
        return fL, fR, torso_contact

    def _get_obs(self) -> np.ndarray:
        d = self.data
        hip_L_q = float(d.qpos[self._qpos_adr["hip_pitch_left"]])
        hip_R_q = float(d.qpos[self._qpos_adr["hip_pitch_right"]])
        hip_L_v = float(d.qvel[self._qvel_adr["hip_pitch_left"]])
        hip_R_v = float(d.qvel[self._qvel_adr["hip_pitch_right"]])
        knee_L_q = float(d.qpos[self._qpos_adr["knee_pitch_left"]])
        knee_R_q = float(d.qpos[self._qpos_adr["knee_pitch_right"]])
        knee_L_v = float(d.qvel[self._qvel_adr["knee_pitch_left"]])
        knee_R_v = float(d.qvel[self._qvel_adr["knee_pitch_right"]])
        wheel_L_v = float(d.qvel[self._qvel_adr["wheel_left"]])
        wheel_R_v = float(d.qvel[self._qvel_adr["wheel_right"]])
        obs = np.array([
            self._pitch(),
            self._pitch_rate(),
            float(d.qpos[0]),
            float(d.qvel[0]),
            0.5 * (wheel_L_v + wheel_R_v),
            0.5 * (hip_L_q + hip_R_q) - Q_HIP_NOM,
            0.5 * (hip_L_v + hip_R_v),
            0.5 * (knee_L_q + knee_R_q) - Q_KNEE_NOM,
            0.5 * (knee_L_v + knee_R_v),
            self._prev_action,
        ], dtype=np.float32)
        # Clip to observation_space bounds. Values outside bounds indicate a
        # real divergence that should terminate the episode (joint-violation
        # or tilt limit will have fired first); nevertheless clamp to keep
        # SB3 happy with Box boundaries.
        return np.clip(obs, self.observation_space.low, self.observation_space.high)
