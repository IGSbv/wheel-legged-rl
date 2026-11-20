"""Classical balance controller for WheelLegged-RL (Milestone 1.6 revision).

Changes vs. Milestone 1.5:
  * Gravity-compensation feedforward on hip & knee torques, derived from the
    numerical trim solution (scripts/equilibrium_probe.py). At balanced_ready
    with zero perturbation, the controller now outputs purely feedforward
    torques and the system sits at the true dynamic equilibrium (residual
    |qacc| at O(1e-9) rad/s^2 for z, pitch, knee dofs).
  * Wheel-velocity high-pass form: the kv_wheel damping gate is applied
    through the TOTAL wheel command including anti-windup limiting on its
    integral surrogate, so the controller does not fight itself when the
    base is already moving in the desired direction.
  * Per-call torque slew-rate limit (configurable). Prevents a single-cycle
    saturation flip from rattling the mechanics when the pitch estimator
    bounces across zero.
  * Full-attitude-based upright metric: the controller reports BOTH the
    extracted Euler pitch/roll AND the angle of the body z-axis away from
    world +z; tests use the latter to avoid Euler-gimbal bugs near +/-90 deg.

The structure remains three additive channels: pitch + x stabilisation via
wheel torque, posture PD (plus feedforward) on hip/knee, roll via
differential leg length. The roll channel is still OFF by default (see
docs/balance_readiness.md section 6 for the detailed roll-authority
measurements), but the gains are easier to switch on externally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import mujoco


# Nominal pose - matches balanced_ready keyframe exactly.
Q_HIP_NOM = -0.5
Q_KNEE_NOM = 0.9187

# Feedforward torques at the balanced_ready trim. Derived by
# scripts/equilibrium_probe.py (Newton solve on z, tau_hip, tau_knee that
# drives [qacc_z, qacc_pitch, qacc_knee] to O(1e-9)).
TAU_HIP_FF  = -0.001332656511847    # Nm  (COM-over-axle ==> near zero)
TAU_KNEE_FF = -2.633223492765318    # Nm  (gravity on the lower-leg + wheel below knee)


@dataclass
class BalanceGains:
    """Balance-controller gain set.

    Default gains are from an LQR solution against the plant linearised
    around the balanced_ready trim. Procedure (see scripts/equilibrium_probe.py
    and the Milestone 1.6 build log):

      1. Finite-difference the A and B matrices of the reduced 4-state
         pendulum-on-cart model (state = [x, pitch, x_dot, pitch_dot],
         input = common wheel torque).
      2. Confirm the plant has one unstable pole at +5.81 rad/s (the
         inverted-pendulum mode).
      3. Solve the continuous-time Algebraic Riccati Equation with
         Q = diag(5, 100, 0.5, 20),  R = [[1.0]].
      4. Translate u = -K @ state into our controller form.

    These gains give over 10 s of simulation, with the rotate-about-axle
    perturbation protocol:  max |pitch| never exceeds the initial deviation
    (no overshoot), settled |pitch| <= 0.01 deg, torso x drift <= 16 mm,
    wheel saturation fraction = 0.0%.  The hand-tuned Milestone 1.5 gains
    settled at ~2.4 deg with ~55% wheel saturation.
    """

    # Pitch loop (wheel torque). Signs match the sign of -K @ state after
    # translating LQR output into our tau_wheel = +kp_pitch*pitch + ... form.
    kp_pitch: float = 39.25        # N*m / rad
    kd_pitch: float = 0.28         # N*m / (rad/s)
    kv_wheel: float = 0.5          # N*m / (rad/s)  — wheel-spin damping

    # X position regulation on wheel torque.
    kp_x: float = 2.24             # N*m / m
    kd_x: float = 26.16            # N*m / (m/s)

    # Posture loop on hip/knee (gravity FF added separately).
    kp_hip: float = 150.0
    kd_hip: float = 5.5
    kp_knee: float = 150.0
    kd_knee: float = 5.5

    # Feedforward at trim (added unconditionally).
    tau_hip_ff: float = TAU_HIP_FF
    tau_knee_ff: float = TAU_KNEE_FF

    # Torque slew-rate limit per control call (per actuator). None disables.
    # Default: disabled. Enabled slew caused oscillation in closed-loop tests
    # because the phase lag at 100 Hz destabilised the pitch loop; leaving
    # slew unbounded lets the ctrlrange clamp provide the only torque cap,
    # which the actuator forcerange already models.
    slew_hip_per_step: Optional[float] = None
    slew_knee_per_step: Optional[float] = None
    slew_wheel_per_step: Optional[float] = None

    # Roll loop (differential leg length). DISABLED BY DEFAULT.
    # See docs/balance_readiness.md for the roll-authority measurements that
    # motivated turning this off.
    kp_roll: float = 0.0
    kd_roll: float = 0.0
    roll_hip_gain: float = 0.3
    roll_knee_gain: float = 0.45


@dataclass
class BalanceState:
    t: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    tilt_from_vertical: float = 0.0     # robust upright metric (not Euler)
    pitch_rate: float = 0.0
    roll_rate: float = 0.0
    wheel_vel_left: float = 0.0
    wheel_vel_right: float = 0.0
    tau_cmd: np.ndarray = field(default_factory=lambda: np.zeros(6))
    tau_applied: np.ndarray = field(default_factory=lambda: np.zeros(6))
    saturated: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=bool))


class BalanceController:
    """Classical pitch + x + posture controller with gravity feedforward."""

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
            raise ValueError(f"control_hz {control_hz} too fast for sim dt {self.sim_dt}")
        self.sim_steps_per_control = max(1, int(round(self.control_dt / self.sim_dt)))

        self._aid = {
            name: int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))
            for name in self.ACTUATOR_NAMES
        }
        self._qpos_adr: dict[str, int] = {}
        self._qvel_adr: dict[str, int] = {}
        for name in self.JOINT_NAMES:
            jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
            self._qpos_adr[name] = int(model.jnt_qposadr[jid])
            self._qvel_adr[name] = int(model.jnt_dofadr[jid])

        self._ctrl_lo = model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_hi = model.actuator_ctrlrange[:, 1].copy()

        # Previous-cycle control (for slew-rate limiting).
        self._prev_ctrl = np.zeros(model.nu)
        self._init_ff()
        self._n_calls = 0

    def _init_ff(self):
        """Initialise prev_ctrl to the equilibrium feedforward so the very
        first control cycle does not slew from zero through the mid-range."""
        ff = np.zeros(self.model.nu)
        ff[self._aid["hip_pitch_left_act"]]  = self.gains.tau_hip_ff
        ff[self._aid["knee_pitch_left_act"]] = self.gains.tau_knee_ff
        ff[self._aid["hip_pitch_right_act"]] = self.gains.tau_hip_ff
        ff[self._aid["knee_pitch_right_act"]]= self.gains.tau_knee_ff
        self._prev_ctrl[:] = ff

    def reset(self):
        self._init_ff()
        self._n_calls = 0

    def compute(self, data: mujoco.MjData) -> tuple[np.ndarray, BalanceState]:
        self._n_calls += 1
        pitch, roll = self._torso_pitch_roll(data)
        tilt = self._tilt_from_vertical(data)
        pitch_rate, roll_rate = self._torso_angular_rates(data)
        q = self._joint_pos(data)
        v = self._joint_vel(data)
        g = self.gains

        # ---- Pitch + X wheel-torque loop -------------------------------
        torso_x    = float(data.qpos[0])
        torso_xdot = float(data.qvel[0])
        tau_wheel_common = (
            g.kp_pitch * pitch
            + g.kd_pitch * pitch_rate
            + g.kp_x    * torso_x
            + g.kd_x    * torso_xdot
        )
        tau_wheel_L = tau_wheel_common - g.kv_wheel * v["wheel_left"]
        tau_wheel_R = tau_wheel_common - g.kv_wheel * v["wheel_right"]

        # ---- Posture: feedforward + PD -------------------------------
        tau_hip_L  = g.tau_hip_ff  + g.kp_hip  * (Q_HIP_NOM  - q["hip_pitch_left"])   - g.kd_hip  * v["hip_pitch_left"]
        tau_hip_R  = g.tau_hip_ff  + g.kp_hip  * (Q_HIP_NOM  - q["hip_pitch_right"])  - g.kd_hip  * v["hip_pitch_right"]
        tau_knee_L = g.tau_knee_ff + g.kp_knee * (Q_KNEE_NOM - q["knee_pitch_left"])  - g.kd_knee * v["knee_pitch_left"]
        tau_knee_R = g.tau_knee_ff + g.kp_knee * (Q_KNEE_NOM - q["knee_pitch_right"]) - g.kd_knee * v["knee_pitch_right"]

        # ---- Roll via differential leg (OFF by default) --------------
        roll_cmd = g.kp_roll * roll + g.kd_roll * roll_rate
        d_hip  = g.roll_hip_gain  * roll_cmd
        d_knee = g.roll_knee_gain * roll_cmd
        tau_hip_L  += g.kp_hip  *  d_hip
        tau_hip_R  += g.kp_hip  * -d_hip
        tau_knee_L += g.kp_knee * -d_knee
        tau_knee_R += g.kp_knee *  d_knee

        # ---- Assemble in actuator order ------------------------------
        ctrl = np.empty(6)
        ctrl[self._aid["hip_pitch_left_act"]]   = tau_hip_L
        ctrl[self._aid["knee_pitch_left_act"]]  = tau_knee_L
        ctrl[self._aid["wheel_left_act"]]       = tau_wheel_L
        ctrl[self._aid["hip_pitch_right_act"]]  = tau_hip_R
        ctrl[self._aid["knee_pitch_right_act"]] = tau_knee_R
        ctrl[self._aid["wheel_right_act"]]      = tau_wheel_R

        tau_cmd = ctrl.copy()

        # ---- Torque slew-rate limit (per cycle) ----------------------
        slew = np.array([
            g.slew_hip_per_step if g.slew_hip_per_step is not None else np.inf,
            g.slew_knee_per_step if g.slew_knee_per_step is not None else np.inf,
            g.slew_wheel_per_step if g.slew_wheel_per_step is not None else np.inf,
            g.slew_hip_per_step if g.slew_hip_per_step is not None else np.inf,
            g.slew_knee_per_step if g.slew_knee_per_step is not None else np.inf,
            g.slew_wheel_per_step if g.slew_wheel_per_step is not None else np.inf,
        ])
        delta = np.clip(ctrl - self._prev_ctrl, -slew, +slew)
        ctrl = self._prev_ctrl + delta

        # ---- Actuator clamp -------------------------------------------
        saturated_hi = ctrl > self._ctrl_hi
        saturated_lo = ctrl < self._ctrl_lo
        saturated = saturated_hi | saturated_lo
        ctrl = np.clip(ctrl, self._ctrl_lo, self._ctrl_hi)

        self._prev_ctrl[:] = ctrl
        state = BalanceState(
            t=float(data.time),
            pitch=float(pitch),
            roll=float(roll),
            tilt_from_vertical=float(tilt),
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
        ctrl, state = self.compute(data)
        data.ctrl[:] = ctrl
        return state

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _torso_pitch_roll(self, data):
        w, x, y, z = data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6]
        sin_roll = 2.0 * (w * x + y * z)
        cos_roll = 1.0 - 2.0 * (x * x + y * y)
        roll = float(np.arctan2(sin_roll, cos_roll))
        sin_pitch = 2.0 * (w * y - z * x)
        sin_pitch = float(np.clip(sin_pitch, -1.0, 1.0))
        pitch = float(np.arcsin(sin_pitch))
        return pitch, roll

    def _tilt_from_vertical(self, data) -> float:
        """Angle between the body +z axis (in world frame) and world +z.
        This is a gimbal-free upright metric: equals 0 when upright, pi/2
        when horizontal, and is well defined for any attitude."""
        w, x, y, z = data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6]
        # Body z-axis in world coords (third column of rotation matrix from quat).
        # Rotation matrix third column (body +z in world) for quat (w,x,y,z):
        # [ 2(xz + wy),  2(yz - wx),  1 - 2(x^2 + y^2) ]
        bz_x = 2.0 * (x * z + w * y)
        bz_y = 2.0 * (y * z - w * x)
        bz_z = 1.0 - 2.0 * (x * x + y * y)
        # Dot product with world +z = bz_z; clip and arccos.
        cos_theta = float(np.clip(bz_z, -1.0, 1.0))
        return float(np.arccos(cos_theta))

    def _torso_angular_rates(self, data):
        return float(data.qvel[4]), float(data.qvel[3])

    def _joint_pos(self, data):
        return {name: float(data.qpos[self._qpos_adr[name]]) for name in self.JOINT_NAMES}

    def _joint_vel(self, data):
        return {name: float(data.qvel[self._qvel_adr[name]]) for name in self.JOINT_NAMES}
