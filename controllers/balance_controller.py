"""Baseline classical balance controller for the WheelLegged-RL robot.

Designed for a six-actuator floating-base platform with pitch-only hip and
knee joints. The controller has three independent, additive channels:

  1. Pitch stabilization on wheel torque.
     tau_wheel  = +kp_pitch*pitch + kd_pitch*pitch_rate
                  - kv_wheel*wheel_speed    (prevents drift)
     Sign: measured empirically on this model - positive wheel torque pushes
     the base forward and produces a body reaction torque that drives pitch
     negative. Positive-feedback form is therefore correct for an inverted
     pendulum on wheels (move the base under the lean).

  2. Posture PD on hip and knee.
     tau_hip, tau_knee track the analytic balanced_ready pose
     (q_hip = -0.5, q_knee = +0.9187) with PD gains sized for the per-joint
     torque ceiling and the segment inertias.

  3. Roll channel via differential leg length.
     This 6-DoF chain has NO roll-axis actuator (hip joints are pitch only).
     Roll torque about X can only arise from the normal-force asymmetry
     N_L*y_L + N_R*y_R, so the controller leans into a roll by extending the
     opposite leg. The response is gravity-driven and slow compared with the
     wheel-pitch loop; see docs/balance_readiness.md for the physics.

Run at a fixed control rate (default 100 Hz). All commands are clamped to
model.actuator_ctrlrange before being written to data.ctrl.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import mujoco


# Nominal pose - matches balanced_ready keyframe exactly.
Q_HIP_NOM = -0.5
Q_KNEE_NOM = 0.9187


@dataclass
class BalanceGains:
    """Gain set tuned at control_hz=200 for the Milestone 1.5 model.

    The posture loop is deliberately LIGHT because a stiff posture fights
    the pitch loop (the wheel-reaction torque that stabilizes pitch also
    rotates the torso, which a stiff hip would counter by demanding
    saturated torque; that saturation then makes the leg kinematics drift).
    With kp_hip=150 and the pitch loop active, hip/knee saturations are
    zero over a 10 s rollout even with +/-5 deg pitch perturbation.

    The x-regulation channel is critical: without it, a residual pitch
    error of ~7-9 deg and unbounded x drift develop, eventually falling
    beyond controllable range.
    """
    # Pitch loop (wheel torque). Sign is same-direction as pitch (see module docstring).
    kp_pitch: float = 100.0        # N*m / rad
    kd_pitch: float = 12.0         # N*m / (rad/s)
    kv_wheel: float = 0.5          # N*m / (rad/s)  — damps wheel speed drift

    # X position regulation on wheel torque (SAME sign as pitch; see
    # docs/balance_readiness.md for the Segway-style sign derivation).
    kp_x: float = 10.0             # N*m / m
    kd_x: float = 3.0              # N*m / (m/s)

    # Posture loop (hip/knee).
    kp_hip: float = 150.0          # N*m / rad
    kd_hip: float = 5.5            # N*m / (rad/s)
    kp_knee: float = 150.0
    kd_knee: float = 5.5

    # Roll loop (differential leg length). DISABLED BY DEFAULT.
    #
    # Measurement: this architecture (pitch-only hips, 2 wheels on a common Y
    # axle at Y=+/-0.11 m) has no actuator with a roll-axis moment arm. The
    # only source of roll torque is normal-force asymmetry N_L*y_L+N_R*y_R
    # between the two wheels, which responds slowly compared with any wheel-
    # driven pitch dynamics.
    #
    # Empirical result at 100 Hz, 10 s rollout, +/-3 and +/-5 deg impulsive
    # roll perturbations:
    #   roll loop OFF (kp_roll=0): max roll <=0.13 deg (ground friction damps)
    #   roll loop ON  (kp_roll=1.2): max roll = 180 deg - robot falls over
    # The loop destabilizes because the hip asymmetry it commands shifts the
    # two wheels' X positions unequally, injecting a yaw-coupled disturbance
    # that reappears as roll error. See docs/balance_readiness.md for the
    # full analysis and recommended mechanical fix (add hip roll joints).
    kp_roll: float = 0.0
    kd_roll: float = 0.0
    roll_hip_gain: float = 0.3     # kept for when roll channel is enabled externally
    roll_knee_gain: float = 0.45


@dataclass
class BalanceState:
    """Snapshot of what the controller measured on the last call. Useful for
    logging and tests that want to know what the controller actually saw."""
    t: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    pitch_rate: float = 0.0
    roll_rate: float = 0.0
    wheel_vel_left: float = 0.0
    wheel_vel_right: float = 0.0
    tau_cmd: np.ndarray = field(default_factory=lambda: np.zeros(6))
    tau_applied: np.ndarray = field(default_factory=lambda: np.zeros(6))
    saturated: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=bool))


class BalanceController:
    """Classical pitch+posture+roll controller for the wheel-legged robot."""

    # Actuator and joint names must match the MJCF.
    ACTUATOR_NAMES = (
        "hip_pitch_left_act",
        "knee_pitch_left_act",
        "wheel_left_act",
        "hip_pitch_right_act",
        "knee_pitch_right_act",
        "wheel_right_act",
    )
    JOINT_NAMES = (
        "hip_pitch_left",
        "knee_pitch_left",
        "wheel_left",
        "hip_pitch_right",
        "knee_pitch_right",
        "wheel_right",
    )

    def __init__(
        self,
        model: mujoco.MjModel,
        control_hz: float = 100.0,
        gains: Optional[BalanceGains] = None,
    ):
        self.model = model
        self.gains = gains or BalanceGains()
        self.control_hz = float(control_hz)
        self.control_dt = 1.0 / self.control_hz
        self.sim_dt = float(model.opt.timestep)
        if self.control_dt < self.sim_dt:
            raise ValueError(
                f"control_hz {control_hz} too fast for sim dt {self.sim_dt}"
            )
        self.sim_steps_per_control = max(1, int(round(self.control_dt / self.sim_dt)))

        # Resolve actuator and joint indices once.
        self._aid = {
            name: int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))
            for name in self.ACTUATOR_NAMES
        }
        self._qpos_adr = {}
        self._qvel_adr = {}
        for name in self.JOINT_NAMES:
            jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
            self._qpos_adr[name] = int(model.jnt_qposadr[jid])
            self._qvel_adr[name] = int(model.jnt_dofadr[jid])

        self._ctrl_lo = model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_hi = model.actuator_ctrlrange[:, 1].copy()
        self._last_ctrl = np.zeros(model.nu)
        self._n_calls = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def reset(self):
        self._last_ctrl[:] = 0.0
        self._n_calls = 0

    def compute(self, data: mujoco.MjData) -> tuple[np.ndarray, BalanceState]:
        """Return a 6-dim torque command and a BalanceState snapshot.

        The caller is responsible for writing the torques to ``data.ctrl``.
        """
        self._n_calls += 1
        pitch, roll = self._torso_pitch_roll(data)
        pitch_rate, roll_rate = self._torso_angular_rates(data)

        q = self._joint_pos(data)
        v = self._joint_vel(data)

        # ---- Pitch + X stabilization via wheel torque ------------------
        # X regulation uses the same sign as pitch feedback (Segway-style):
        # a forward drift requires a backward lean to decelerate, which is
        # induced by biasing the pitch setpoint negative - equivalently, by
        # adding +k*x to the wheel torque so the pitch loop sees an effective
        # error opposite to the drift direction.
        kp = self.gains.kp_pitch
        kd = self.gains.kd_pitch
        kv = self.gains.kv_wheel
        kx = self.gains.kp_x
        kxd = self.gains.kd_x

        torso_x = float(data.qpos[0])
        torso_xdot = float(data.qvel[0])

        tau_wheel_common = kp * pitch + kd * pitch_rate + kx * torso_x + kxd * torso_xdot
        tau_wheel_L = tau_wheel_common - kv * v["wheel_left"]
        tau_wheel_R = tau_wheel_common - kv * v["wheel_right"]

        # ---- Posture PD on hip + knee -----------------------------------
        g = self.gains
        tau_hip_L  = g.kp_hip  * (Q_HIP_NOM  - q["hip_pitch_left"])  - g.kd_hip  * v["hip_pitch_left"]
        tau_hip_R  = g.kp_hip  * (Q_HIP_NOM  - q["hip_pitch_right"]) - g.kd_hip  * v["hip_pitch_right"]
        tau_knee_L = g.kp_knee * (Q_KNEE_NOM - q["knee_pitch_left"]) - g.kd_knee * v["knee_pitch_left"]
        tau_knee_R = g.kp_knee * (Q_KNEE_NOM - q["knee_pitch_right"])- g.kd_knee * v["knee_pitch_right"]

        # ---- Roll via differential leg length ---------------------------
        # Positive roll means the torso top tilts toward +Y (left). To recover,
        # extend the +Y (left) leg so the body is pushed back to the right.
        # Extending a leg means pushing hip toward 0 (less swing) and knee
        # toward 0 (less bend), i.e. deltas ADD to hip and SUBTRACT from knee
        # relative to Q_*_NOM (since nominal hip is -0.5 and knee +0.9).
        roll_cmd = g.kp_roll * roll + g.kd_roll * roll_rate
        d_hip  = g.roll_hip_gain  * roll_cmd        # positive roll -> delta > 0
        d_knee = g.roll_knee_gain * roll_cmd

        tau_hip_L  += g.kp_hip  *  d_hip
        tau_hip_R  += g.kp_hip  * -d_hip
        tau_knee_L += g.kp_knee * -d_knee
        tau_knee_R += g.kp_knee *  d_knee

        # ---- Assemble control vector in MuJoCo actuator order -----------
        ctrl = np.empty(6)
        ctrl[self._aid["hip_pitch_left_act"]]   = tau_hip_L
        ctrl[self._aid["knee_pitch_left_act"]]  = tau_knee_L
        ctrl[self._aid["wheel_left_act"]]       = tau_wheel_L
        ctrl[self._aid["hip_pitch_right_act"]]  = tau_hip_R
        ctrl[self._aid["knee_pitch_right_act"]] = tau_knee_R
        ctrl[self._aid["wheel_right_act"]]      = tau_wheel_R

        tau_cmd = ctrl.copy()
        saturated = (ctrl < self._ctrl_lo) | (ctrl > self._ctrl_hi)
        ctrl = np.clip(ctrl, self._ctrl_lo, self._ctrl_hi)

        self._last_ctrl[:] = ctrl
        state = BalanceState(
            t=float(data.time),
            pitch=float(pitch),
            roll=float(roll),
            pitch_rate=float(pitch_rate),
            roll_rate=float(roll_rate),
            wheel_vel_left=float(v["wheel_left"]),
            wheel_vel_right=float(v["wheel_right"]),
            tau_cmd=tau_cmd,
            tau_applied=ctrl.copy(),
            saturated=saturated,
        )
        return ctrl, state

    def apply(self, data: mujoco.MjData) -> BalanceState:
        """Convenience: compute and write ctrl into data in one call."""
        ctrl, state = self.compute(data)
        data.ctrl[:] = ctrl
        return state

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _torso_pitch_roll(self, data: mujoco.MjData) -> tuple[float, float]:
        # Freejoint quaternion is stored as (w, x, y, z) in qpos[3:7].
        w, x, y, z = data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6]

        # ZYX intrinsic Euler. roll = rotation about X, pitch = about Y.
        sin_roll = 2.0 * (w * x + y * z)
        cos_roll = 1.0 - 2.0 * (x * x + y * y)
        roll = float(np.arctan2(sin_roll, cos_roll))

        sin_pitch = 2.0 * (w * y - z * x)
        sin_pitch = float(np.clip(sin_pitch, -1.0, 1.0))
        pitch = float(np.arcsin(sin_pitch))
        return pitch, roll

    def _torso_angular_rates(self, data: mujoco.MjData) -> tuple[float, float]:
        # Freejoint linear/angular velocities are in WORLD frame.
        # qvel[3:6] = world-frame angular velocity (omega_x, omega_y, omega_z).
        # For small-angle attitudes this is a good approximation to
        # pitch_rate = omega_y and roll_rate = omega_x; we accept that
        # approximation here because the controller is only valid near upright.
        return float(data.qvel[4]), float(data.qvel[3])

    def _joint_pos(self, data: mujoco.MjData) -> dict:
        return {name: float(data.qpos[self._qpos_adr[name]]) for name in self.JOINT_NAMES}

    def _joint_vel(self, data: mujoco.MjData) -> dict:
        return {name: float(data.qvel[self._qvel_adr[name]]) for name in self.JOINT_NAMES}
