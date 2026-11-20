"""Headless balance demo for Milestone 1.5.

Runs the classical balance controller on the floating-base wheel-legged robot
for 10 simulated seconds, with and without attitude perturbations, and reports
the measured pitch envelope, roll envelope, x drift, wheel velocity envelope,
torque saturation count, and wheel-ground normal forces.

No viewer, no GL context, no window. Prints a single structured block per run.

    wsl.exe -d Ubuntu-22.04 -- bash -lc \\
        'cd /home/sbv/projects/wheel-legged-rl && .venv/bin/python scripts/balance_demo.py'
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "disable")

import mujoco  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from controllers.balance_controller import BalanceController  # noqa: E402

MODEL_PATH = REPO / "models" / "wheel_legged.xml"


def _quat_from_pitch_roll(pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Return (w, x, y, z) quaternion for an X-then-Y rotation."""
    p = np.radians(pitch_deg) / 2.0
    r = np.radians(roll_deg) / 2.0
    cp, sp = np.cos(p), np.sin(p)
    cr, sr = np.cos(r), np.sin(r)
    # q_roll (about X) * q_pitch (about Y)
    w = cr * cp
    x = sr * cp
    y = cr * sp
    z = sr * sp
    return np.array([w, x, y, z])


def _total_wheel_normal_forces(model, data) -> tuple[float, float]:
    """Return (sum left wheel normal force, sum right wheel normal force)."""
    f_left = 0.0
    f_right = 0.0
    wheel_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_left_geom")
    wheel_R = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_right_geom")
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        mujoco.mj_contactForce(model, data, i, f6)
        fn = float(f6[0])
        if c.geom1 == wheel_L or c.geom2 == wheel_L:
            f_left += fn
        elif c.geom1 == wheel_R or c.geom2 == wheel_R:
            f_right += fn
    return f_left, f_right


def run_balance(duration=10.0, control_hz=100.0, init_pitch_deg=0.0, init_roll_deg=0.0,
                label="run"):
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "balanced_ready")
    mujoco.mj_resetDataKeyframe(model, data, kid)
    if init_pitch_deg or init_roll_deg:
        data.qpos[3:7] = _quat_from_pitch_roll(init_pitch_deg, init_roll_deg)

    ctrl = BalanceController(model, control_hz=control_hz)
    ctrl.reset()
    spc = ctrl.sim_steps_per_control
    n_sim = int(duration / model.opt.timestep)

    pitches = np.empty(n_sim)
    rolls = np.empty(n_sim)
    xs = np.empty(n_sim)
    ys = np.empty(n_sim)
    wvels = np.empty((n_sim, 2))
    tau_cmds = np.empty((n_sim // spc, 6))
    sat_count = np.zeros(6, dtype=int)
    normal_forces = np.empty((n_sim, 2))

    step_in_ctrl = 0
    state = None
    ctrl_idx = 0
    for k in range(n_sim):
        if step_in_ctrl == 0:
            state = ctrl.apply(data)
            sat_count += state.saturated.astype(int)
            tau_cmds[ctrl_idx] = state.tau_applied
            ctrl_idx += 1
        mujoco.mj_step(model, data)
        step_in_ctrl = (step_in_ctrl + 1) % spc

        pitches[k] = state.pitch
        rolls[k] = state.roll
        xs[k] = data.qpos[0]
        ys[k] = data.qpos[1]
        wvels[k, 0] = state.wheel_vel_left
        wvels[k, 1] = state.wheel_vel_right
        normal_forces[k, 0], normal_forces[k, 1] = _total_wheel_normal_forces(model, data)

    # Settled window excludes the first 2.5 s.
    settle = int(2.5 / model.opt.timestep)
    nan = bool(np.any(np.isnan(data.qpos)) or np.any(np.isnan(data.qvel)))

    out = {
        "label": label,
        "init_pitch_deg": init_pitch_deg,
        "init_roll_deg": init_roll_deg,
        "control_hz": control_hz,
        "duration_s": duration,
        "pitch_max_deg": float(np.degrees(np.max(np.abs(pitches)))),
        "pitch_settled_deg": float(np.degrees(np.max(np.abs(pitches[settle:])))),
        "roll_max_deg": float(np.degrees(np.max(np.abs(rolls)))),
        "roll_settled_deg": float(np.degrees(np.max(np.abs(rolls[settle:])))),
        "x_final_m": float(xs[-1]),
        "x_max_m": float(np.max(np.abs(xs))),
        "y_final_m": float(ys[-1]),
        "wheel_vel_max_rad_s": float(np.max(np.abs(wvels))),
        "wheel_vel_settled_max": float(np.max(np.abs(wvels[settle:]))),
        "mean_normal_force_L_settled_N": float(np.mean(normal_forces[settle:, 0])),
        "mean_normal_force_R_settled_N": float(np.mean(normal_forces[settle:, 1])),
        "mean_total_normal_force_N": float(
            np.mean(normal_forces[settle:, 0] + normal_forces[settle:, 1])
        ),
        "torque_peak_hipL_Nm": float(np.max(np.abs(tau_cmds[:, 0]))),
        "torque_peak_kneeL_Nm": float(np.max(np.abs(tau_cmds[:, 1]))),
        "torque_peak_wheelL_Nm": float(np.max(np.abs(tau_cmds[:, 2]))),
        "sat_count_per_actuator": sat_count.tolist(),
        "nan_or_inf": nan,
    }
    return out


def _print_result(r):
    print(f"\n[{r['label']}]  pitch0={r['init_pitch_deg']:+.1f}deg  roll0={r['init_roll_deg']:+.1f}deg  "
          f"ctrl_hz={r['control_hz']:.0f}  {r['duration_s']:.1f}s")
    for k in [
        "pitch_max_deg", "pitch_settled_deg", "roll_max_deg", "roll_settled_deg",
        "x_final_m", "x_max_m", "wheel_vel_max_rad_s", "wheel_vel_settled_max",
        "mean_normal_force_L_settled_N", "mean_normal_force_R_settled_N",
        "mean_total_normal_force_N",
        "torque_peak_hipL_Nm", "torque_peak_kneeL_Nm", "torque_peak_wheelL_Nm",
        "sat_count_per_actuator", "nan_or_inf",
    ]:
        v = r[k]
        if isinstance(v, float):
            print(f"  {k:36s} {v:+.4f}")
        else:
            print(f"  {k:36s} {v}")


def main() -> int:
    print("=" * 72)
    print("WheelLegged-RL : Milestone 1.5 balance demo")
    print("=" * 72)
    weight_N = 8.0 * 9.81
    print(f"Robot weight mg = {weight_N:.2f} N (expect total normal force to approximate this)")

    scenarios = [
        dict(label="upright hold",        init_pitch_deg=0.0,  init_roll_deg=0.0),
        dict(label="+3deg pitch recovery",init_pitch_deg=+3.0, init_roll_deg=0.0),
        dict(label="-3deg pitch recovery",init_pitch_deg=-3.0, init_roll_deg=0.0),
        dict(label="+5deg pitch recovery",init_pitch_deg=+5.0, init_roll_deg=0.0),
        dict(label="-5deg pitch recovery",init_pitch_deg=-5.0, init_roll_deg=0.0),
        dict(label="+3deg roll (passive)",init_pitch_deg=0.0,  init_roll_deg=+3.0),
        dict(label="-3deg roll (passive)",init_pitch_deg=0.0,  init_roll_deg=-3.0),
        dict(label="+5deg roll (passive)",init_pitch_deg=0.0,  init_roll_deg=+5.0),
        dict(label="pitch+roll combined", init_pitch_deg=+3.0, init_roll_deg=+3.0),
    ]
    any_nan = False
    for s in scenarios:
        r = run_balance(duration=10.0, control_hz=100.0, **s)
        _print_result(r)
        any_nan = any_nan or r["nan_or_inf"]

    print("\n" + ("All scenarios finished without NaN/Inf." if not any_nan else "ERROR: NaN detected"))
    return 0 if not any_nan else 1


if __name__ == "__main__":
    sys.exit(main())
