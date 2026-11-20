"""Headless demo for the WheelLegged-RL Milestone 1 model.

Runs two independent simulations:

  1. Passive drop test. The robot is released slightly above its natural
     standing height with zero control input and allowed to settle under
     gravity. Trajectory statistics are reported to confirm the passive
     dynamics are physically plausible (no explosion, bounded joint velocities,
     no NaN/Inf).

  2. Scripted PD joint-tracking test. A per-joint PD controller tracks a
     sinusoidal reference on each of the six actuated joints. The torso
     freejoint is NOT anchored - the PD only commands the leg and wheel
     joints, so the full floating-base dynamics are exercised.

No viewer, no GLFW, no window is created. This script must run on a machine
with no display.

Invoke from WSL as:
    source .venv/bin/activate
    python scripts/run_demo.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

# Make absolutely sure no GL context is attempted.
os.environ.setdefault("MUJOCO_GL", "disable")

import mujoco  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "wheel_legged.xml"

# Joint ordering in qpos after the 7-dof freejoint.
# Matches the body-tree traversal order in the MJCF.
LEG_JOINT_NAMES = [
    "hip_pitch_left",
    "knee_pitch_left",
    "wheel_left",
    "hip_pitch_right",
    "knee_pitch_right",
    "wheel_right",
]

ACTUATOR_NAMES = [
    "hip_pitch_left_act",
    "knee_pitch_left_act",
    "wheel_left_act",
    "hip_pitch_right_act",
    "knee_pitch_right_act",
    "wheel_right_act",
]


def load_model() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    return model, data


def joint_qpos_index(model: mujoco.MjModel, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise KeyError(f"joint {name!r} not found")
    return int(model.jnt_qposadr[jid])


def joint_qvel_index(model: mujoco.MjModel, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise KeyError(f"joint {name!r} not found")
    return int(model.jnt_dofadr[jid])


def actuator_index(model: mujoco.MjModel, name: str) -> int:
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if aid < 0:
        raise KeyError(f"actuator {name!r} not found")
    return int(aid)


def reset_to_keyframe(model: mujoco.MjModel, data: mujoco.MjData, key_name: str) -> None:
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key_name)
    if kid < 0:
        raise KeyError(f"keyframe {key_name!r} not found")
    mujoco.mj_resetDataKeyframe(model, data, kid)


def clamp_ctrl(model: mujoco.MjModel, ctrl: np.ndarray) -> np.ndarray:
    lo = model.actuator_ctrlrange[:, 0]
    hi = model.actuator_ctrlrange[:, 1]
    return np.clip(ctrl, lo, hi)


def passive_drop(duration: float = 2.0) -> dict:
    """Release the robot from the standing-ready keyframe with zero torque.

    Reports: min torso height, max torso height, final torso height, max joint
    speed, max contact force magnitude, NaN presence.
    """
    model, data = load_model()
    reset_to_keyframe(model, data, "standing_ready")
    data.ctrl[:] = 0.0

    steps = int(duration / model.opt.timestep)
    torso_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    heights = np.empty(steps)
    max_jvel = 0.0
    max_ncon = 0
    min_body_z = np.inf
    t0 = time.perf_counter()
    for k in range(steps):
        mujoco.mj_step(model, data)
        heights[k] = data.xpos[torso_body_id, 2]
        jvel = float(np.max(np.abs(data.qvel[6:])))  # ignore freejoint
        if jvel > max_jvel:
            max_jvel = jvel
        if data.ncon > max_ncon:
            max_ncon = data.ncon
        # Track whether any body center dips below z=0 (negative penetration).
        bz = float(np.min(data.xpos[1:, 2]))  # ignore world body
        if bz < min_body_z:
            min_body_z = bz
    wall = time.perf_counter() - t0

    any_nan = bool(
        np.any(np.isnan(data.qpos)) or np.any(np.isnan(data.qvel))
    )

    return {
        "steps": steps,
        "sim_seconds": steps * model.opt.timestep,
        "wall_seconds": wall,
        "min_torso_z": float(heights.min()),
        "max_torso_z": float(heights.max()),
        "final_torso_z": float(heights[-1]),
        "max_joint_speed": max_jvel,
        "max_contact_count": int(max_ncon),
        "min_body_center_z": float(min_body_z),
        "nan_state": any_nan,
    }


def pd_tracking(duration: float = 3.0) -> dict:
    """Drive each actuated joint with a scripted PD controller.

    Reference signals are smooth sinusoids with per-joint gains chosen for a
    heavy hip (kp=120, kd=6), moderate knee (kp=80, kd=4), and light wheel
    (kp=2, kd=0.2 - velocity-biased for the wheel).
    """
    model, data = load_model()
    reset_to_keyframe(model, data, "standing_ready")

    jq = np.array([joint_qpos_index(model, n) for n in LEG_JOINT_NAMES])
    jv = np.array([joint_qvel_index(model, n) for n in LEG_JOINT_NAMES])
    au = np.array([actuator_index(model, n) for n in ACTUATOR_NAMES])

    # Per-joint PD gains in the order of LEG_JOINT_NAMES.
    # hip_L, knee_L, wheel_L, hip_R, knee_R, wheel_R
    kp = np.array([120.0, 80.0, 2.0, 120.0, 80.0, 2.0])
    kd = np.array([6.0, 4.0, 0.2, 6.0, 4.0, 0.2])

    # Nominal pose matches the standing_ready keyframe.
    q_nom = np.array([0.30, 0.60, 0.0, 0.30, 0.60, 0.0])

    # Reference signals: hip and knee track a small sinusoid, wheels ramp up
    # to a constant target angular velocity through a sinusoidal position.
    amp = np.array([0.15, 0.20, 0.0, 0.15, 0.20, 0.0])
    freq = np.array([0.8, 0.8, 0.0, 0.8, 0.8, 0.0])  # Hz
    wheel_vel_target = np.array([0.0, 0.0, 2.0, 0.0, 0.0, 2.0])  # rad/s

    steps = int(duration / model.opt.timestep)
    tracking_err = np.zeros((steps, 6))
    torques = np.zeros((steps, 6))

    for k in range(steps):
        t = k * model.opt.timestep
        q_ref = q_nom + amp * np.sin(2 * np.pi * freq * t)
        # For wheels, convert velocity target into a position-derivative via PD
        # (position gain 0, velocity gain only for the wheel joints).
        q_now = data.qpos[jq]
        v_now = data.qvel[jv]

        err = q_ref - q_now
        v_ref = np.zeros(6)
        v_ref[2] = wheel_vel_target[2]
        v_ref[5] = wheel_vel_target[5]
        derr = v_ref - v_now

        tau = kp * err + kd * derr
        tau[2] = kd[2] * (wheel_vel_target[2] - v_now[2])
        tau[5] = kd[5] * (wheel_vel_target[5] - v_now[5])

        data.ctrl[au] = clamp_ctrl(model, tau)
        tracking_err[k] = err
        torques[k] = tau
        mujoco.mj_step(model, data)

    any_nan = bool(
        np.any(np.isnan(data.qpos)) or np.any(np.isnan(data.qvel))
    )

    rms_err_per_joint = np.sqrt(np.mean(tracking_err**2, axis=0))
    peak_torque_per_joint = np.max(np.abs(torques), axis=0)

    return {
        "steps": steps,
        "sim_seconds": steps * model.opt.timestep,
        "rms_tracking_err": {
            name: float(e) for name, e in zip(LEG_JOINT_NAMES, rms_err_per_joint)
        },
        "peak_torque_cmd": {
            name: float(t) for name, t in zip(LEG_JOINT_NAMES, peak_torque_per_joint)
        },
        "final_wheel_speed_left": float(data.qvel[jv[2]]),
        "final_wheel_speed_right": float(data.qvel[jv[5]]),
        "final_torso_z": float(
            data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso"), 2]
        ),
        "nan_state": any_nan,
    }


def model_summary() -> dict:
    model, _ = load_model()
    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "total_mass_kg": float(model.body_mass.sum()),
        "timestep_s": float(model.opt.timestep),
        "gravity": model.opt.gravity.tolist(),
    }


def main() -> int:
    print("=" * 60)
    print("WheelLegged-RL : Milestone 1 headless demo")
    print("MuJoCo:", mujoco.__version__)
    print("=" * 60)

    summary = model_summary()
    print("\n[model]")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\n[passive drop under gravity, 2.0 s]")
    drop = passive_drop(duration=2.0)
    for k, v in drop.items():
        print(f"  {k}: {v}")
    if drop["nan_state"]:
        print("  FAIL: NaN state detected during passive drop.")
        return 1

    print("\n[PD joint-tracking test, 3.0 s]")
    pd = pd_tracking(duration=3.0)
    for k, v in pd.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for jname, jval in v.items():
                print(f"    {jname}: {jval:.4f}")
        else:
            print(f"  {k}: {v}")
    if pd["nan_state"]:
        print("  FAIL: NaN state detected during PD test.")
        return 1

    print("\nAll demos completed without NaN/Inf.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
