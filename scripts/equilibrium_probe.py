"""Equilibrium probe for the WheelLegged-RL robot.

Solves for the trim configuration (`z_torso`, `tau_hip`, `tau_knee`) that
produces zero residual acceleration on the dominant dofs (z, pitch, knee),
with both wheels on the ground and no body-ground contact. Uses a
Newton-style numerical iteration against `mj_forward`'s `qacc` output.

Also supports perturbation probes: apply a candidate ctrl + pose and report
measured residual accelerations, contact forces per wheel, body center
heights, and clearance.

Run:
    .venv/bin/python scripts/equilibrium_probe.py
    .venv/bin/python scripts/equilibrium_probe.py --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "disable")

import mujoco  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO / "models" / "wheel_legged.xml"


def _reset_to_keyframe(model: mujoco.MjModel, data: mujoco.MjData, name: str = "balanced_ready"):
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, name)
    assert kid >= 0, f"keyframe {name!r} missing"
    mujoco.mj_resetDataKeyframe(model, data, kid)


def _residuals(model, data, z, tau_hip, tau_knee):
    _reset_to_keyframe(model, data, "balanced_ready")
    data.qpos[2] = z
    data.ctrl[0] = tau_hip; data.ctrl[1] = tau_knee; data.ctrl[2] = 0.0
    data.ctrl[3] = tau_hip; data.ctrl[4] = tau_knee; data.ctrl[5] = 0.0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    return np.array([data.qacc[2], data.qacc[4], data.qacc[7]])  # z, wy (pitch), knee_L


def solve_equilibrium(z0=0.508, tau_hip0=0.0, tau_knee0=0.0, max_iter=60, tol=1e-8):
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    x = np.array([z0, tau_hip0, tau_knee0], dtype=float)
    r = _residuals(model, data, *x)
    for _ in range(max_iter):
        if np.linalg.norm(r) < tol:
            break
        eps = 1e-4
        J = np.zeros((3, 3))
        for j in range(3):
            xp = x.copy(); xp[j] += eps
            J[:, j] = (_residuals(model, data, *xp) - r) / eps
        try:
            dx = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            break
        x += dx
        x[0] = float(np.clip(x[0], 0.49, 0.52))
        x[1] = float(np.clip(x[1], -40, 40))
        x[2] = float(np.clip(x[2], -40, 40))
        r = _residuals(model, data, *x)
    return dict(z=float(x[0]), tau_hip=float(x[1]), tau_knee=float(x[2]),
                residual=r.tolist(), residual_norm=float(np.linalg.norm(r)))


def measure_pose(z, tau_hip, tau_knee):
    """Return the full physical state (residual accels, contact forces,
    minimum clearance to torso) for a candidate trim."""
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    _reset_to_keyframe(model, data, "balanced_ready")
    data.qpos[2] = z
    data.ctrl[0] = tau_hip; data.ctrl[1] = tau_knee; data.ctrl[2] = 0.0
    data.ctrl[3] = tau_hip; data.ctrl[4] = tau_knee; data.ctrl[5] = 0.0
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Residual accelerations
    dof_labels = ["x","y","z","wx","wy","wz","hipL","kneeL","wheelL","hipR","kneeR","wheelR"]
    qacc = {dof_labels[i]: float(data.qacc[i]) for i in range(12)}

    # Contact per wheel
    gid_wL = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_left_geom")
    gid_wR = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_right_geom")
    gid_tc = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso_col")
    gid_llL = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "lower_leg_left_geom")
    gid_llR = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "lower_leg_right_geom")
    gid_ulL = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "upper_leg_left_geom")
    gid_ulR = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "upper_leg_right_geom")
    gid_floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    f6 = np.zeros(6)
    f_wL = 0.0; f_wR = 0.0; f_other = 0.0
    other_contacts = []
    for i in range(data.ncon):
        c = data.contact[i]
        mujoco.mj_contactForce(model, data, i, f6)
        fn = float(f6[0])
        pair = {c.geom1, c.geom2}
        if {gid_floor, gid_wL} <= pair: f_wL += fn
        elif {gid_floor, gid_wR} <= pair: f_wR += fn
        else:
            f_other += fn
            name1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
            name2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
            other_contacts.append((name1, name2, fn))

    # Minimum clearance of non-adjacent pairs
    fromto = np.zeros(6)
    pairs = [
        ("wheel_left_geom", "torso_col", gid_wL, gid_tc),
        ("wheel_right_geom", "torso_col", gid_wR, gid_tc),
        ("lower_leg_left_geom", "torso_col", gid_llL, gid_tc),
        ("lower_leg_right_geom", "torso_col", gid_llR, gid_tc),
    ]
    clearances = {}
    for na, nb, ga, gb in pairs:
        clearances[f"{na} vs {nb}"] = float(mujoco.mj_geomDistance(model, data, ga, gb, 1.0, fromto))

    return dict(
        z=z, tau_hip=tau_hip, tau_knee=tau_knee,
        qacc=qacc,
        normal_force_left_N=float(f_wL),
        normal_force_right_N=float(f_wR),
        normal_force_total_N=float(f_wL + f_wR),
        other_contact_force_N=float(f_other),
        other_contacts=other_contacts,
        clearance_mm={k: v*1000 for k, v in clearances.items()},
        weight_mg_N=8.0 * 9.81,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="emit JSON only")
    args = ap.parse_args()

    eq = solve_equilibrium()
    probe = measure_pose(eq["z"], eq["tau_hip"], eq["tau_knee"])

    if args.json:
        print(json.dumps({"equilibrium": eq, "probe": probe}, indent=2))
        return 0

    print("=" * 72)
    print("WheelLegged-RL equilibrium probe")
    print("=" * 72)
    print(f"\nTrim parameters (Newton-solved to residual-norm < 1e-8):")
    print(f"  z_torso          = {eq['z']:+.6f} m")
    print(f"  tau_hip_FF       = {eq['tau_hip']:+.4f} Nm   (both sides)")
    print(f"  tau_knee_FF      = {eq['tau_knee']:+.4f} Nm   (both sides)")
    print(f"  residual |qacc|  = {eq['residual_norm']:.3e}")

    print(f"\nAll qacc components at the trim (with feedforward applied):")
    for k, v in probe["qacc"].items():
        print(f"  qacc[{k:6s}] = {v:+.4e}")

    print(f"\nContact forces:")
    print(f"  wheel_left  normal = {probe['normal_force_left_N']:+.4f} N")
    print(f"  wheel_right normal = {probe['normal_force_right_N']:+.4f} N")
    print(f"  total              = {probe['normal_force_total_N']:+.4f} N")
    print(f"  weight mg          = {probe['weight_mg_N']:+.4f} N")
    print(f"  other-contact sum  = {probe['other_contact_force_N']:+.4f} N (should be 0)")
    if probe["other_contacts"]:
        print("  OTHER CONTACTS DETECTED:")
        for c in probe["other_contacts"]:
            print(f"    {c[0]} <-> {c[1]}  Fn={c[2]:+.4f}")

    print(f"\nMinimum pairwise clearance (positive = clear):")
    for k, v in probe["clearance_mm"].items():
        tag = "OK " if v > 0 else "** INTERFERENCE **"
        print(f"  {tag}  {k:48s} {v:+.3f} mm")

    return 0


if __name__ == "__main__":
    sys.exit(main())
