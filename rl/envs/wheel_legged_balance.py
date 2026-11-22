"""Gymnasium environment: planar pitch balance for the wheel-legged robot.

Milestone 2.2A revision (versioned):

    version "v1"  (legacy, Milestone 2.1 behaviour)
    --------------------------------------------
        - obs[9] contains the action from the PREVIOUS step (one transition
          late). Do NOT use for training; retained for faithful evaluation
          of pilot_* checkpoints saved before this revision.

    version "v2"  (corrected, Milestone 2.2A default)
    -------------------------------------------------
        - obs[9] contains the action JUST applied on this step.
        - reward_osc still uses the (action, previous-action) pair correctly:
          the previous-action used in the oscillation cost is the obs[9] the
          policy SAW on this call, not the obs[9] we return.
        - Contact forces reported in world coordinates (contact.frame-rotated
          projection), not contact-frame scalars.
        - torso_contact detected by explicit (floor, torso_col) pair.
        - Substep contact events accumulated over all five mj_step() calls,
          so a brief torso touch between substeps is caught.
        - info dict carries full substep aggregates for the evaluator.

Observation (10-dim, float32, same layout in both versions):
    0: pitch                     [rad]
    1: pitch_rate                [rad/s]
    2: x (torso forward pos)     [m]
    3: x_dot                     [m/s]
    4: mean wheel velocity       [rad/s]
    5: mean hip pos error        [rad]
    6: mean hip velocity         [rad/s]
    7: mean knee pos error       [rad]
    8: mean knee velocity        [rad/s]
    9: previous action           [-1, +1]

Action (1-dim, Box in [-1, +1]):  a -> wheel_torque = a * WHEEL_TORQUE_MAX
applied to both wheels.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from controllers.balance_controller import (
    BalanceController, BalanceGains, Q_HIP_NOM, Q_KNEE_NOM,
    TAU_HIP_FF, TAU_KNEE_FF,
)
from rl.reset_distribution import (
    FACTORIAL_RESETS, ORIGINAL_RESET, RECOVERY_RESET, RESET_DISTRIBUTIONS,
    apply_rolling_state, factorial_generators, sample_factorial_reset, sample_recovery_reset,
)
from rl.policies import LQRPolicy
from rl.opposition import MODES, ORIGINAL, REGULARIZED, opposition
from rl.rewards import (
    RewardConfig, TerminationConfig, compute_reward, check_termination,
    to_dict_components,
)


MODEL_PATH = os.path.join(_REPO, "models", "wheel_legged.xml")

WHEEL_TORQUE_MAX = 8.0
AXLE_Z = 0.09
WHEEL_CONTACT_X = 0.0145702
WHEEL_CONTACT_Z = 0.0
COM_X_AT_TRIM = 0.0
COM_Z_AT_TRIM = 0.508020032191973

ENV_VERSIONS = ("v1", "v2")


@dataclass
class EnvConfig:
    control_hz: float = 100.0
    max_episode_steps: int = 500       # 5.0 s at 100 Hz
    perturbation_pitch_rad: float = np.radians(3.0)
    seed: Optional[int] = None
    version: str = "v2"                # default to the corrected environment
    reset_distribution: str = ORIGINAL_RESET
    residual_limit_nm: Optional[float] = None
    opposition_mode: str = ORIGINAL


class WheelLeggedBalanceEnv(gym.Env):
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

        if self.env_cfg.version not in ENV_VERSIONS:
            raise ValueError(f"version must be one of {ENV_VERSIONS}, got {self.env_cfg.version!r}")

        if self.env_cfg.reset_distribution not in RESET_DISTRIBUTIONS:
            raise ValueError(f"Unknown reset distribution {self.env_cfg.reset_distribution!r}")

        limit = self.env_cfg.residual_limit_nm
        if limit is not None and (self.env_cfg.version != "v2" or not 0 < limit <= WHEEL_TORQUE_MAX):
            raise ValueError("Residual mode requires v2 and a finite positive limit up to 8 N·m")
        self._opposition_mode = self.env_cfg.opposition_mode
        if self._opposition_mode not in MODES or (self._opposition_mode == REGULARIZED and limit != 2.):
            raise ValueError("Invalid opposition mode or residual authority")
        self._residual_limit_nm = limit
        self._residual_lqr = LQRPolicy(BalanceGains(), WHEEL_TORQUE_MAX) if limit is not None else None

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

        self.posture = BalanceController(
            self.model, control_hz=self.env_cfg.control_hz, gains=BalanceGains(),
        )

        self._aid = {n: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n))
                     for n in self.posture.ACTUATOR_NAMES}
        self._jid = {n: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n))
                     for n in self.posture.JOINT_NAMES}
        self._qpos_adr = {n: int(self.model.jnt_qposadr[j]) for n, j in self._jid.items()}
        self._qvel_adr = {n: int(self.model.jnt_dofadr[j]) for n, j in self._jid.items()}
        self._keyframe_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "balanced_ready"))
        self._gid = {
            "floor":            int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")),
            "torso_col":        int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "torso_col")),
            "wheel_L":          int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_left_geom")),
            "wheel_R":          int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_right_geom")),
            "upper_leg_L":      int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "upper_leg_left_geom")),
            "upper_leg_R":      int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "upper_leg_right_geom")),
            "lower_leg_L":      int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "lower_leg_left_geom")),
            "lower_leg_R":      int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "lower_leg_right_geom")),
        }

        obs_hi = np.array([
            np.pi, 20.0, 5.0, 5.0, 60.0, 1.5, 20.0, 1.5, 20.0, 1.0,
        ], dtype=np.float32)
        self.observation_space = spaces.Box(low=-obs_hi, high=obs_hi, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.ACT_DIM,), dtype=np.float32)

        self._step_idx = 0
        self._prev_action = 0.0      # value used in the obs we RETURNED last time
        self._last_applied_action = 0.0   # the one actually applied on the previous step
        self._both_wheels_off_counter = 0
        self._rng = np.random.default_rng(self.env_cfg.seed)
        self._factor_rngs = (factorial_generators(self.env_cfg.seed)
                             if self.env_cfg.reset_distribution in FACTORIAL_RESETS else None)

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            super().reset(seed=seed)
            if self._factor_rngs is not None:
                self._factor_rngs = factorial_generators(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._keyframe_id)

        pitch_init = float(self._rng.uniform(
            -self.env_cfg.perturbation_pitch_rad,
            +self.env_cfg.perturbation_pitch_rad,
        ))
        if options and options.get("init_pitch_rad") is not None:
            pitch_init = float(options["init_pitch_rad"])
        self._apply_pitch_perturbation(pitch_init)

        rolling_start = None
        factorial_start = None
        if not (options and options.get("init_pitch_rad") is not None):
            if self.env_cfg.reset_distribution == RECOVERY_RESET:
                rolling_start = sample_recovery_reset(self._rng)
                apply_rolling_state(self.model, self.data, *rolling_start)
            elif self._factor_rngs is not None:
                factorial_start = sample_factorial_reset(self.env_cfg.reset_distribution, self._factor_rngs)
                offset, speed = factorial_start
                if offset or speed:
                    x_m = self.data.joint("root").qpos[0] + offset
                    apply_rolling_state(self.model, self.data, x_m, speed, 0.0)
        mujoco.mj_forward(self.model, self.data)
        self._step_idx = 0
        self._prev_action = 0.0
        self._last_applied_action = 0.0
        self._both_wheels_off_counter = 0
        self.posture.reset()

        obs = self._get_obs()        # obs[9] = 0 in both v1 and v2 (no prior action)
        info = {"init_pitch_rad": pitch_init, "env_version": self.env_cfg.version}
        if rolling_start is not None:
            x_m, axle_speed, pitch_rate = rolling_start
            info.update(init_x_m=x_m, init_axle_speed_m_s=axle_speed, init_pitch_rate_rad_s=pitch_rate)
        if factorial_start is not None:
            offset, speed = factorial_start
            info.update(init_position_offset_m=offset, init_axle_speed_m_s=speed)
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        assert action.shape == (self.ACT_DIM,), f"action shape {action.shape}"
        a_raw = float(action[0])
        a_scalar = float(np.clip(a_raw, -1.0, 1.0))
        action_was_clipped = (abs(a_raw) > 1.0)

        # Posture + policy wheel torque.
        ctrl, _state = self.posture.compute(self.data)
        wheel_tau = a_scalar * WHEEL_TORQUE_MAX
        residual_control = None
        penalty = 0.
        if self._residual_lqr is not None:
            if not np.isfinite(a_raw):
                raise ValueError("Nonfinite residual action")
            observed = self._get_obs()
            baseline = float(self._residual_lqr.predict(observed)[0]) * WHEEL_TORQUE_MAX
            correction = a_scalar * self._residual_limit_nm
            wheel_tau = baseline + correction
            if self._opposition_mode == REGULARIZED:
                _, penalty = opposition(float(observed[2]), float(observed[3]), float(observed[0]),
                                        float(observed[1]), baseline, correction)
            residual_control = {
                "lqr_nm": baseline, "residual_nm": correction, "unclipped_total_nm": wheel_tau,
                "x_m": float(observed[2]), "vx_m_s": float(observed[3]),
                "residual_x_sign": int(np.sign(correction * observed[2])),
                "residual_vx_sign": int(np.sign(correction * observed[3])),
            }
        ctrl = ctrl.copy()
        ctrl[self._aid["wheel_left_act"]] = wheel_tau
        ctrl[self._aid["wheel_right_act"]] = wheel_tau
        ctrl = np.clip(ctrl, self.model.actuator_ctrlrange[:, 0],
                       self.model.actuator_ctrlrange[:, 1])
        if residual_control is not None:
            command = float(ctrl[self._aid["wheel_left_act"]])
            residual_control.update(command_nm=command, total_was_clipped=command != wheel_tau)
            wheel_tau = command
            a_scalar = command / WHEEL_TORQUE_MAX
        self.data.ctrl[:] = ctrl

        # Substep rollout with per-substep event accumulation.
        substep_events = {
            "max_tilt_rad":       float(self._tilt_from_vertical()),
            "max_pitch_abs":      abs(self._pitch()),
            "min_fN_L":           np.inf,
            "min_fN_R":           np.inf,
            "torso_contact_ever": False,
            "leg_contact_ever":   False,
            "wheels_off_substep_count": 0,
        }

        for _ in range(self.sim_steps_per_action):
            mujoco.mj_step(self.model, self.data)
            fL, fR, torso_c, leg_c = self._classified_contacts()
            substep_events["min_fN_L"] = min(substep_events["min_fN_L"], fL)
            substep_events["min_fN_R"] = min(substep_events["min_fN_R"], fR)
            substep_events["max_tilt_rad"] = max(substep_events["max_tilt_rad"],
                                                  self._tilt_from_vertical())
            substep_events["max_pitch_abs"] = max(substep_events["max_pitch_abs"],
                                                   abs(self._pitch()))
            if torso_c: substep_events["torso_contact_ever"] = True
            if leg_c:   substep_events["leg_contact_ever"] = True
            if fL <= 1e-3 and fR <= 1e-3:
                substep_events["wheels_off_substep_count"] += 1

        # End-of-step physical state (used for reward and termination).
        fN_L, fN_R, torso_contact, leg_contact = self._classified_contacts()

        # Counter advances on "both wheels off at END of step", matching the
        # Milestone 2.1 behaviour. Substep-level liftoff is reported but does
        # not affect the counter unless it persists past the cycle boundary.
        wheels_off_cycle = (fN_L <= 1e-3) and (fN_R <= 1e-3)
        if wheels_off_cycle:
            self._both_wheels_off_counter += 1
        else:
            self._both_wheels_off_counter = 0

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
            action=a_scalar, prev_action=self._last_applied_action,
        )

        tilt = self._tilt_from_vertical()
        joint_viol = self._joint_violations()
        term = check_termination(
            self.term_cfg,
            tilt_from_vertical_rad=tilt,
            torso_in_contact=torso_contact or substep_events["torso_contact_ever"],
            joint_violations=joint_viol,
            both_wheels_off_counter=self._both_wheels_off_counter,
        )

        self._step_idx += 1
        truncated = self._step_idx >= self.env_cfg.max_episode_steps

        # Terminal penalty (versioned via reward_cfg.terminal_mode).
        terminal_penalty = 0.0
        total_reward = comps.total
        if term.terminated:
            terminal_penalty = self._compute_terminal_penalty()
            total_reward += terminal_penalty

        if penalty:
            total_reward -= penalty

        # Update stored-action bookkeeping BEFORE emitting the observation.
        # - self._last_applied_action tracks "the action that the current step
        #   used for its osc term" (the prev_action argument to compute_reward).
        #   The reward above already used the correct (pre-update) value, so it
        #   is safe to overwrite now.
        # - self._prev_action is the SCALAR embedded in the next observation.
        #   v1: still trailing by one step (bug kept for legacy checkpoints).
        #   v2: set to the action JUST applied.
        self._last_applied_action = a_scalar
        if self.env_cfg.version == "v2":
            self._prev_action = a_scalar
        # (v1 leaves _prev_action untouched here; it was already the OLD value.)

        obs = self._get_obs()
        if self.env_cfg.version == "v1":
            # v1 bug preservation: now that the observation has been emitted,
            # update _prev_action so the NEXT step sees today's action.
            self._prev_action = a_scalar

        info = {
            "reward_components": to_dict_components(comps),
            "termination_reason": term.reason,
            "terminal_penalty": float(terminal_penalty),
            "tilt_deg": float(np.degrees(tilt)),
            "pitch_deg": float(np.degrees(pitch)),
            "fN_L_N": float(fN_L), "fN_R_N": float(fN_R),
            "torso_contact": bool(torso_contact),
            "leg_contact": bool(leg_contact),
            "wheel_tau_Nm": float(wheel_tau),
            "action_normalised": a_scalar,
            "action_raw_pre_clip": a_raw,
            "action_was_clipped": bool(action_was_clipped),
            "both_wheels_off_counter": int(self._both_wheels_off_counter),
            "substep_events": substep_events,
            "env_version": self.env_cfg.version,
            # Verification helpers: expose the realised actuator forces so an
            # evaluator can diff against the requested torques.
            "actuator_force_wheel_L": float(self.data.actuator_force[self._aid["wheel_left_act"]]),
            "actuator_force_wheel_R": float(self.data.actuator_force[self._aid["wheel_right_act"]]),
        }

        if penalty:
            info["reward_components"].update(opposition=-penalty, total=comps.total-penalty)
        if residual_control is not None:
            info["residual_control"] = residual_control
        return obs, float(total_reward), bool(term.terminated), bool(truncated), info

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _compute_terminal_penalty(self) -> float:
        """Terminal penalty scheme. Controlled by reward_cfg.terminal_mode:
          - "legacy":  forfeit the full survival-bonus remainder (M2.1 behaviour).
              penalty = - w_alive * (max_steps - current_step)
              can be ~500 units.
          - "bounded": fixed bounded penalty.
              penalty = - cfg.terminal_penalty_bounded   (default 20.0)
          - "scaled":  penalty proportional to steps REMAINING / max_steps.
              penalty = - cfg.terminal_penalty_bounded * (max_steps - step) / max_steps
        """
        mode = getattr(self.reward_cfg, "terminal_mode", "legacy")
        max_steps = self.env_cfg.max_episode_steps
        remaining = max(0, max_steps - self._step_idx)
        if mode == "legacy":
            return -float(self.reward_cfg.w_alive) * remaining
        bounded = float(getattr(self.reward_cfg, "terminal_penalty_bounded", 20.0))
        if mode == "bounded":
            return -bounded
        if mode == "scaled":
            return -bounded * remaining / float(max_steps)
        raise ValueError(f"unknown terminal_mode: {mode}")

    def _apply_pitch_perturbation(self, pitch_rad: float):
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
        s = 2.0 * (w * y - z * x); s = float(np.clip(s, -1.0, 1.0))
        return float(np.arcsin(s))

    def _pitch_rate(self) -> float:
        return float(self.data.qvel[4])

    def _tilt_from_vertical(self) -> float:
        w, x, y, z = self.data.qpos[3:7]
        bz_z = 1.0 - 2.0 * (x * x + y * y)
        return float(np.arccos(float(np.clip(bz_z, -1.0, 1.0))))

    def _joint_violations(self) -> list:
        out = []
        margin = self.term_cfg.joint_margin
        for jname in ("hip_pitch_left", "hip_pitch_right", "knee_pitch_left", "knee_pitch_right"):
            jid = self._jid[jname]
            lo, hi = self.model.jnt_range[jid]
            q = float(self.data.qpos[self._qpos_adr[jname]])
            if q < lo - margin or q > hi + margin:
                out.append(jname)
        return out

    def _classified_contacts(self):
        """Return (fN_L_world, fN_R_world, torso_contact, leg_contact).

        - Only (floor, wheel_L) and (floor, wheel_R) pairs contribute to
          wheel normal forces.
        - Normal force is projected onto the WORLD +Z axis via the contact
          frame (contact.frame row 0 is the contact normal in world
          coordinates).
        - torso_contact and leg_contact distinguish body-support classes.
        """
        gid_floor = self._gid["floor"]
        gid_wL = self._gid["wheel_L"]; gid_wR = self._gid["wheel_R"]
        gid_t = self._gid["torso_col"]
        leg_gids = {self._gid["upper_leg_L"], self._gid["upper_leg_R"],
                    self._gid["lower_leg_L"], self._gid["lower_leg_R"]}

        fL = 0.0; fR = 0.0; torso_c = False; leg_c = False
        f6 = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            pair = {int(c.geom1), int(c.geom2)}
            # World +Z component of normal force at this contact point.
            if gid_floor not in pair:
                # non-floor contact (shouldn't be any given excludes); skip
                continue
            mujoco.mj_contactForce(self.model, self.data, i, f6)
            # frame layout: first 9 floats are a 3x3 row-major basis with
            # row 0 = normal direction in world. World +Z force = f6[0] * frame[0,2]
            # (no components along the tangents because tangents are in the
            # floor plane which has zero Z component).
            frame = np.array(c.frame).reshape(3, 3)
            fn_world_z = float(f6[0]) * float(frame[0, 2])
            if gid_wL in pair:
                fL += fn_world_z
            elif gid_wR in pair:
                fR += fn_world_z
            elif gid_t in pair:
                torso_c = True
            elif (pair - {gid_floor}) & leg_gids:
                leg_c = True
        return fL, fR, torso_c, leg_c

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
        if not np.all(np.isfinite(obs)):
            # Protect the policy from NaN propagation - replace with zero and
            # let the termination logic catch the underlying divergence next
            # step.
            obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)
