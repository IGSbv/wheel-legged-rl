"""Milestone 1.6 headless balance demo.

Runs the LQR-based balance controller across a fixed set of scenarios,
exporting per-step CSV logs (pitch, roll, tilt, x, y, wheel velocities,
per-wheel normal forces, contact-point slip) and a summary table.

Perturbations are applied by rotating the whole body about the wheel-axle
midline, which:
  * preserves wheel-ground contact for pure pitch,
  * produces a physically-consistent asymmetric-contact mode for pure roll
    (one wheel just above the plane, the other just below).

Reproducibility: pure simulation, no random seeds required.
"""

from __future__ import annotations

import csv
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "disable")

import mujoco  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from controllers.balance_controller import BalanceController  # noqa: E402

MODEL_PATH = REPO / "models" / "wheel_legged.xml"
WEIGHT_N = 8.0 * 9.81
AXLE_Z = 0.09
COM_Z = 0.50802


def _rotate_about_axle(data, pitch_deg=0.0, roll_deg=0.0):
    p = np.radians(pitch_deg) / 2.0; r = np.radians(roll_deg) / 2.0
    w = np.cos(r) * np.cos(p)
    x = np.sin(r) * np.cos(p)
    y = np.cos(r) * np.sin(p)
    z = np.sin(r) * np.sin(p)
    data.qpos[3:7] = [w, x, y, z]
    axle = np.array([0.0, 0.0, AXLE_Z]); init_com = np.array([0.0, 0.0, COM_Z])
    mat = np.zeros(9); mujoco.mju_quat2Mat(mat, data.qpos[3:7]); R = mat.reshape(3, 3)
    data.qpos[0:3] = axle + R @ (init_com - axle)


def _per_wheel_normal(model, data):
    gid_wL = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_left_geom")
    gid_wR = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_right_geom")
    f6 = np.zeros(6); fL = 0.0; fR = 0.0
    for i in range(data.ncon):
        c = data.contact[i]; mujoco.mj_contactForce(model, data, i, f6)
        if c.geom1 == gid_wL or c.geom2 == gid_wL: fL += float(f6[0])
        elif c.geom1 == gid_wR or c.geom2 == gid_wR: fR += float(f6[0])
    return fL, fR


def _contact_slip(model, data, wheel_geom):
    gid_w = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, wheel_geom)
    gid_f = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    max_slip = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        if {int(c.geom1), int(c.geom2)} != {gid_w, gid_f}: continue
        v = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, gid_w, v, 0)
        omega = v[0:3]; vc = v[3:6]
        contact_p = np.array(c.pos); geom_p = np.array(data.geom_xpos[gid_w])
        v_at_contact = vc + np.cross(omega, contact_p - geom_p)
        frame = np.array(c.frame).reshape(3, 3)
        slip = float(np.hypot(np.dot(v_at_contact, frame[1]), np.dot(v_at_contact, frame[2])))
        if slip > max_slip: max_slip = slip
    return max_slip


@dataclass
class ScenarioResult:
    label: str
    init_pitch_deg: float
    init_roll_deg: float
    duration_s: float
    control_hz: float
    pitch_max_deg: float
    pitch_settled_deg: float
    pitch_final_deg: float
    tilt_max_deg: float
    tilt_settled_deg: float
    roll_max_deg: float
    roll_settled_deg: float
    x_max_m: float
    x_final_m: float
    y_final_m: float
    mean_fN_L_settled_N: float
    mean_fN_R_settled_N: float
    mean_fN_total_settled_N: float
    min_fN_each_wheel_settled_N: float
    max_slip_overall_m_s: float
    max_slip_settled_m_s: float
    peak_wheel_torque_Nm: float
    wheel_sat_frac_overall: float
    wheel_sat_frac_after_1s: float
    nan_or_inf: bool


def run_scenario(label, init_pitch=0.0, init_roll=0.0, duration=10.0,
                 control_hz=100.0, csv_path=None):
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "balanced_ready")
    mujoco.mj_resetDataKeyframe(model, data, kid)
    if init_pitch or init_roll: _rotate_about_axle(data, init_pitch, init_roll)

    ctrl = BalanceController(model, control_hz); ctrl.reset()
    spc = ctrl.sim_steps_per_control
    N = int(duration / model.opt.timestep)

    rows = []
    sat = np.zeros(6, dtype=int)
    tau_log = np.zeros((N // spc, 6))
    k_in = 0; ctrl_idx = 0; st = None

    for k in range(N):
        if k_in == 0:
            st = ctrl.apply(data)
            sat += st.saturated.astype(int)
            tau_log[ctrl_idx] = st.tau_applied; ctrl_idx += 1
        mujoco.mj_step(model, data); k_in = (k_in + 1) % spc
        fL, fR = _per_wheel_normal(model, data)
        slip_L = _contact_slip(model, data, "wheel_left_geom")
        slip_R = _contact_slip(model, data, "wheel_right_geom")
        rows.append({
            "t": float(data.time),
            "pitch_deg": float(np.degrees(st.pitch)),
            "roll_deg": float(np.degrees(st.roll)),
            "tilt_deg": float(np.degrees(st.tilt_from_vertical)),
            "x_m": float(data.qpos[0]),
            "y_m": float(data.qpos[1]),
            "wheel_vel_L_rad_s": st.wheel_vel_left,
            "wheel_vel_R_rad_s": st.wheel_vel_right,
            "fN_L_N": fL, "fN_R_N": fR,
            "slip_L_m_s": slip_L, "slip_R_m_s": slip_R,
            "tau_hipL_Nm": float(st.tau_applied[0]),
            "tau_kneeL_Nm": float(st.tau_applied[1]),
            "tau_wheelL_Nm": float(st.tau_applied[2]),
            "tau_hipR_Nm": float(st.tau_applied[3]),
            "tau_kneeR_Nm": float(st.tau_applied[4]),
            "tau_wheelR_Nm": float(st.tau_applied[5]),
        })

    pitches = np.array([r["pitch_deg"] for r in rows])
    rolls = np.array([r["roll_deg"] for r in rows])
    tilts = np.array([r["tilt_deg"] for r in rows])
    xs = np.array([r["x_m"] for r in rows]); ys = np.array([r["y_m"] for r in rows])
    fLs = np.array([r["fN_L_N"] for r in rows]); fRs = np.array([r["fN_R_N"] for r in rows])
    slips_L = np.array([r["slip_L_m_s"] for r in rows])
    slips_R = np.array([r["slip_R_m_s"] for r in rows])

    settle = int(5.0 / model.opt.timestep)
    ctrl_dt = 1.0 / control_hz; after_1s_idx = int(1.0 / ctrl_dt)
    tau_wheel = tau_log[:, [2, 5]]
    sat_cycle = (np.abs(tau_wheel) >= 7.999).any(axis=1)

    result = ScenarioResult(
        label=label,
        init_pitch_deg=init_pitch, init_roll_deg=init_roll,
        duration_s=duration, control_hz=control_hz,
        pitch_max_deg=float(np.max(np.abs(pitches))),
        pitch_settled_deg=float(np.max(np.abs(pitches[settle:]))),
        pitch_final_deg=float(pitches[-1]),
        tilt_max_deg=float(np.max(tilts)),
        tilt_settled_deg=float(np.max(tilts[settle:])),
        roll_max_deg=float(np.max(np.abs(rolls))),
        roll_settled_deg=float(np.max(np.abs(rolls[settle:]))),
        x_max_m=float(np.max(np.abs(xs))),
        x_final_m=float(xs[-1]),
        y_final_m=float(ys[-1]),
        mean_fN_L_settled_N=float(np.mean(fLs[settle:])),
        mean_fN_R_settled_N=float(np.mean(fRs[settle:])),
        mean_fN_total_settled_N=float(np.mean(fLs[settle:] + fRs[settle:])),
        min_fN_each_wheel_settled_N=float(min(np.min(fLs[settle:]), np.min(fRs[settle:]))),
        max_slip_overall_m_s=float(max(np.max(slips_L), np.max(slips_R))),
        max_slip_settled_m_s=float(max(np.max(slips_L[settle:]), np.max(slips_R[settle:]))),
        peak_wheel_torque_Nm=float(np.max(np.abs(tau_wheel))),
        wheel_sat_frac_overall=float(np.mean(sat_cycle)),
        wheel_sat_frac_after_1s=float(np.mean(sat_cycle[after_1s_idx:])) if after_1s_idx < len(sat_cycle) else 0.0,
        nan_or_inf=bool(np.any(np.isnan(data.qpos)) or np.any(np.isnan(data.qvel))),
    )

    if csv_path:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    return result


def _print(result: ScenarioResult):
    d = asdict(result)
    print(f"\n[{d['label']}]  pitch0={d['init_pitch_deg']:+.1f}deg  roll0={d['init_roll_deg']:+.1f}deg  "
          f"ctrl_hz={d['control_hz']:.0f}  {d['duration_s']:.1f}s")
    for k, v in d.items():
        if k in ("label", "init_pitch_deg", "init_roll_deg", "duration_s", "control_hz"): continue
        if isinstance(v, float):
            print(f"  {k:36s} {v:+.5f}")
        else:
            print(f"  {k:36s} {v}")


def main():
    print("=" * 72); print("WheelLegged-RL : Milestone 1.6 balance demo"); print("=" * 72)
    print(f"Robot weight mg = {WEIGHT_N:.2f} N\n")

    logs_dir = REPO / "runs" / "balance_demo"
    scenarios = [
        ("upright_hold",       0.0, 0.0),
        ("pitch_pos3",        +3.0, 0.0),
        ("pitch_neg3",        -3.0, 0.0),
        ("pitch_pos5",        +5.0, 0.0),
        ("pitch_neg5",        -5.0, 0.0),
        ("roll_pos3",          0.0, +3.0),
        ("roll_neg3",          0.0, -3.0),
        ("roll_pos5",          0.0, +5.0),
        ("pitch3_roll3",      +3.0, +3.0),
    ]
    any_nan = False
    results = []
    for label, p, r in scenarios:
        csv_path = logs_dir / f"{label}.csv"
        res = run_scenario(label, p, r, 10.0, 100.0, csv_path=csv_path)
        _print(res)
        results.append(res)
        if res.nan_or_inf: any_nan = True
    print()
    print(f"Per-step CSV logs saved under: {logs_dir}")

    print()
    print("Summary table (TARGET: settled pitch <= 1 deg, drift < 0.2 m, min Fn >= 5% mg, sat < 5%):")
    print(f"{'scenario':20s} {'pitch_set':>10s} {'drift':>8s} {'min_Fn':>8s} {'sat_1s+':>9s}  verdict")
    targets_met = True
    for r in results:
        verdict = "PASS"
        reasons = []
        if r.pitch_settled_deg > 1.0 and abs(r.init_pitch_deg) > 0: reasons.append("pitch>1")
        drift_lim = 0.1 if r.init_pitch_deg == 0 and r.init_roll_deg == 0 else 0.2
        if r.x_max_m > drift_lim: reasons.append(f"drift>{drift_lim}")
        if r.min_fN_each_wheel_settled_N < 0.05 * WEIGHT_N: reasons.append("Fn<5%mg")
        if r.wheel_sat_frac_after_1s > 0.05: reasons.append("sat>5%")
        if reasons:
            verdict = "FAIL (" + ",".join(reasons) + ")"
            targets_met = False
        print(f"{r.label:20s} {r.pitch_settled_deg:+10.3f} {r.x_max_m:+8.3f} "
              f"{r.min_fN_each_wheel_settled_N:+8.3f} {r.wheel_sat_frac_after_1s*100:>8.2f}%  {verdict}")

    print("\nStatus:", "ALL SCENARIO TARGETS PASS" if targets_met and not any_nan else "FAIL - see summary above")
    return 0 if targets_met and not any_nan else 1


if __name__ == "__main__":
    sys.exit(main())
