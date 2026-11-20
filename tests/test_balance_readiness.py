"""Milestone 1.5 regression suite: grounded reset, COM alignment, wheel
normal-forces, self-collision, joint limits, actuator saturation, wheel
slip, and closed-loop balance under perturbations.

Runs headless. Expects MUJOCO_GL=disable; the scripts/test.sh wrapper sets this.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "disable")

import mujoco  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from controllers.balance_controller import BalanceController  # noqa: E402

MODEL_PATH = REPO / "models" / "wheel_legged.xml"
WEIGHT_N = 8.0 * 9.81    # total robot weight in newtons
G = 9.81

# --- fixtures ---------------------------------------------------------------

@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


def _reset(model, key="balanced_ready") -> mujoco.MjData:
    d = mujoco.MjData(model)
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key)
    assert kid >= 0, f"keyframe {key!r} missing"
    mujoco.mj_resetDataKeyframe(model, d, kid)
    mujoco.mj_forward(model, d)
    return d


def _quat_pitch_roll(pitch_deg, roll_deg):
    p = np.radians(pitch_deg)/2; r = np.radians(roll_deg)/2
    cp, sp = np.cos(p), np.sin(p); cr, sr = np.cos(r), np.sin(r)
    return np.array([cr*cp, sr*cp, cr*sp, sr*sp])  # w,x,y,z


def _total_normal(model, data, geom_name):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    f = 0.0; f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 == gid or c.geom2 == gid:
            mujoco.mj_contactForce(model, data, i, f6)
            f += float(f6[0])
    return f


def _min_contact_dist(data):
    if data.ncon == 0: return 0.0
    return min(data.contact[i].dist for i in range(data.ncon))


# --- 1. Grounded balanced reset ---------------------------------------------

def test_balanced_ready_grounded_reset(model):
    d = _reset(model, "balanced_ready")
    # Both wheels must register at least one contact point at t=0.
    assert d.ncon >= 2, f"expected >=2 ground contacts, got {d.ncon}"
    f_L = _total_normal(model, d, "wheel_left_geom")
    f_R = _total_normal(model, d, "wheel_right_geom")
    assert f_L > 0.0, f"left wheel has no normal force at reset ({f_L})"
    assert f_R > 0.0, f"right wheel has no normal force at reset ({f_R})"


def test_no_initial_ground_penetration_balanced(model):
    d = _reset(model, "balanced_ready")
    for i in range(1, model.nbody):   # skip world body
        assert d.xpos[i, 2] >= -1e-6, f"body {i} below ground at z={d.xpos[i,2]}"
    assert _min_contact_dist(d) >= -5e-4, (
        f"initial penetration {_min_contact_dist(d)*1000:.3f} mm (>0.5 mm threshold)"
    )


def test_com_alignment_over_axle(model):
    """COM_X must be within 1cm of the wheel axle X at balanced_ready."""
    d = _reset(model, "balanced_ready")
    mujoco.mj_subtreeVel(model, d)
    torso_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    com_x = float(d.subtree_com[torso_body, 0])
    wheel_L = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wheel_left")
    axle_x = float(d.xpos[wheel_L, 0])
    offset = abs(com_x - axle_x)
    assert offset < 0.010, (
        f"COM-over-axle offset {offset*1000:.2f} mm exceeds 10 mm"
    )


# --- 2. Wheel normal-force sanity under closed-loop hold --------------------

def test_wheel_normal_force_matches_weight_under_hold(model):
    """Under balance control, mean total normal force after settling must be
    within 5% of total weight."""
    d = _reset(model, "balanced_ready")
    ctrl = BalanceController(model, 100.0); ctrl.reset()
    spc = ctrl.sim_steps_per_control
    N = int(5.0 / model.opt.timestep)
    settle = int(2.5 / model.opt.timestep)
    ntot = np.empty(N)
    k_in = 0
    for k in range(N):
        if k_in == 0:
            ctrl.apply(d)
        mujoco.mj_step(model, d)
        k_in = (k_in + 1) % spc
        ntot[k] = _total_normal(model, d, "wheel_left_geom") + _total_normal(model, d, "wheel_right_geom")

    mean_N = float(np.mean(ntot[settle:]))
    err = abs(mean_N - WEIGHT_N) / WEIGHT_N
    assert err < 0.05, (
        f"settled total normal force {mean_N:.2f} N differs from mg={WEIGHT_N:.2f} N by {err*100:.1f}%"
    )


def test_no_torso_ground_contact_under_hold(model):
    """Under balance control, the torso should never touch the floor."""
    d = _reset(model, "balanced_ready")
    ctrl = BalanceController(model, 100.0); ctrl.reset()
    spc = ctrl.sim_steps_per_control
    N = int(5.0 / model.opt.timestep)
    torso_col_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso_col")
    k_in = 0
    for k in range(N):
        if k_in == 0:
            ctrl.apply(d)
        mujoco.mj_step(model, d)
        k_in = (k_in + 1) % spc
        for i in range(d.ncon):
            c = d.contact[i]
            assert c.geom1 != torso_col_gid and c.geom2 != torso_col_gid, (
                f"torso_col contacted floor at step {k}"
            )


# --- 3. Joint-limit + self-collision checks ---------------------------------

def test_joint_limits_balanced_ready_not_near_bounds(model):
    d = _reset(model, "balanced_ready")
    joints = ["hip_pitch_left", "knee_pitch_left", "hip_pitch_right", "knee_pitch_right"]
    MARGIN = 0.2  # rad
    for jn in joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        lo, hi = model.jnt_range[jid]
        adr = model.jnt_qposadr[jid]
        q = float(d.qpos[adr])
        assert (q - lo) > MARGIN and (hi - q) > MARGIN, (
            f"{jn}={q} too close to limits [{lo},{hi}] (margin < {MARGIN} rad)"
        )


def test_wheel_torso_contact_is_excluded(model):
    """In the folded configuration (hip=0.5, knee=2.2) the wheel geometry
    overlaps the torso in Cartesian space - but the exclude block must mean
    no contact is generated."""
    d = _reset(model, "balanced_ready")
    d.qpos[7] = 0.5; d.qpos[10] = 0.5
    d.qpos[8] = 2.2; d.qpos[11] = 2.2
    mujoco.mj_forward(model, d)
    torso_col_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso_col")
    wheel_L_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_left_geom")
    wheel_R_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_right_geom")
    for i in range(d.ncon):
        c = d.contact[i]
        pair = {c.geom1, c.geom2}
        assert not ({torso_col_gid, wheel_L_gid} <= pair), "torso<->wheel_left contact leaked"
        assert not ({torso_col_gid, wheel_R_gid} <= pair), "torso<->wheel_right contact leaked"


def test_leg_capsules_are_collidable(model):
    """Legs must have contype/conaffinity set so they block the floor."""
    for name in ["upper_leg_left_geom", "lower_leg_left_geom",
                 "upper_leg_right_geom", "lower_leg_right_geom"]:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert gid >= 0, f"geom {name} missing"
        assert model.geom_contype[gid] == 1 and model.geom_conaffinity[gid] == 1, (
            f"{name} not marked collidable"
        )


# --- 4. Actuator-side behaviour: saturation, wheel acceleration, slip ------

def test_actuator_forces_bounded_by_forcerange(model):
    """Even with all ctrl commands pushed to +40/+8 and held for 0.5s,
    data.actuator_force must stay inside the model's forcerange."""
    d = _reset(model, "balanced_ready")
    d.ctrl[:] = model.actuator_ctrlrange[:, 1]  # all max
    for _ in range(250):  # 0.5s
        mujoco.mj_step(model, d)
    for i in range(model.nu):
        lo, hi = model.actuator_forcerange[i]
        f = float(d.actuator_force[i])
        assert lo - 1e-6 <= f <= hi + 1e-6, (
            f"actuator {i} force {f} outside [{lo},{hi}]"
        )


def test_wheel_torque_saturation_produces_bounded_acceleration(model):
    """Saturated wheel torque (+8 Nm) applied with everything else zero should
    produce a bounded wheel acceleration. We measure the actual
    data.qacc[wheel_dof] and verify it is finite and |alpha| < 10000 rad/s^2
    (sanity cap; theoretical value is around a few thousand)."""
    d = _reset(model, "balanced_ready")
    d.ctrl[:] = 0.0
    d.ctrl[2] = model.actuator_ctrlrange[2, 1]  # wheel_left max
    d.ctrl[5] = model.actuator_ctrlrange[5, 1]
    mujoco.mj_forward(model, d)
    wheel_L_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wheel_left")
    dof = int(model.jnt_dofadr[wheel_L_jid])
    alpha = float(d.qacc[dof])
    assert np.isfinite(alpha)
    assert abs(alpha) < 1e4, f"wheel acceleration {alpha} rad/s^2 implausible"


def test_wheel_slip_measurement(model):
    """Drive wheels at max torque for 0.1 s and verify whether rolling-without
    -slip holds by comparing contact tangential velocity to zero. Report but
    do NOT assert that slip==0 (model has friction mu=1.5, coeff limited
    friction force can be exceeded by motor torque)."""
    d = _reset(model, "balanced_ready")
    for _ in range(50):
        d.ctrl[:] = 0.0
        d.ctrl[2] = model.actuator_ctrlrange[2, 1]
        d.ctrl[5] = model.actuator_ctrlrange[5, 1]
        mujoco.mj_step(model, d)

    # Measure contact tangential slip velocity for each wheel contact.
    # mj_contactForce returns [normal, tangent1, tangent2, mx, my, mz];
    # for slip we instead look at the relative velocity at the contact point
    # using the contact frame.
    wheel_L_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_left_geom")
    max_slip = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if c.geom1 != wheel_L_gid and c.geom2 != wheel_L_gid:
            continue
        # Relative velocity in contact frame (6-dim, linear+angular).
        rel6 = np.zeros(6)
        mujoco.mj_contactForce(model, d, i, rel6)  # returns forces, not what we want
        # Use mj_objectVelocity to get 6D velocity of the geom in contact frame.
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_GEOM, c.geom1, vel, 0)
        vel2 = np.zeros(6)
        mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_GEOM, c.geom2, vel2, 0)
        # Approximate slip as magnitude of translational-velocity difference in XY plane.
        vrel = vel[3:6] - vel2[3:6]
        vxy = np.linalg.norm(vrel[:2])
        max_slip = max(max_slip, float(vxy))

    # Sanity-level assertion: velocity values must be finite and bounded.
    # Report-only: we don't fail on slip presence.
    assert np.isfinite(max_slip) and max_slip < 50.0, (
        f"implausible slip measurement {max_slip} m/s"
    )
    print(f"\n  [wheel_slip_measurement] max contact slip after 0.1s "
          f"full-torque drive: {max_slip:.3f} m/s (at wheel_vel "
          f"{d.qvel[model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'wheel_left')]]:+.2f} rad/s)")


# --- 5. Closed-loop balance under perturbation ------------------------------

def _run_balance(model, dur=10.0, control_hz=100.0, init_pitch=0.0, init_roll=0.0):
    d = _reset(model, "balanced_ready")
    if init_pitch or init_roll:
        d.qpos[3:7] = _quat_pitch_roll(init_pitch, init_roll)
    ctrl = BalanceController(model, control_hz); ctrl.reset()
    spc = ctrl.sim_steps_per_control
    N = int(dur / model.opt.timestep)
    pitches = np.empty(N); rolls = np.empty(N); xs = np.empty(N)
    k_in = 0; st = None
    for k in range(N):
        if k_in == 0: st = ctrl.apply(d)
        mujoco.mj_step(model, d)
        k_in = (k_in + 1) % spc
        pitches[k] = st.pitch; rolls[k] = st.roll; xs[k] = float(d.qpos[0])
    settle = int(2.5 / model.opt.timestep)
    return dict(
        max_pitch=float(np.degrees(np.max(np.abs(pitches)))),
        settled_pitch=float(np.degrees(np.max(np.abs(pitches[settle:])))),
        max_roll=float(np.degrees(np.max(np.abs(rolls)))),
        settled_roll=float(np.degrees(np.max(np.abs(rolls[settle:])))),
        final_x=float(xs[-1]),
        nan=bool(np.any(np.isnan(d.qpos))),
        final_data=d,
    )


def test_closed_loop_upright_10_seconds(model):
    r = _run_balance(model, dur=10.0, control_hz=100.0)
    assert not r["nan"]
    assert r["settled_pitch"] < 5.0, f"settled pitch {r['settled_pitch']:.2f} deg > 5"
    assert r["settled_roll"] < 5.0, f"settled roll {r['settled_roll']:.2f} deg > 5"
    assert r["max_pitch"] < 10.0, f"peak pitch {r['max_pitch']:.2f} deg > 10"


@pytest.mark.parametrize("init_pitch", [+3.0, -3.0, +5.0, -5.0])
def test_pitch_perturbation_recovery(model, init_pitch):
    r = _run_balance(model, dur=10.0, init_pitch=init_pitch)
    assert not r["nan"]
    # Peak must not exceed initial perturbation + 2 deg overshoot.
    assert r["max_pitch"] <= abs(init_pitch) + 2.0, (
        f"peak pitch {r['max_pitch']:.2f} deg exceeded init+2 ({abs(init_pitch)+2})"
    )
    # After 2.5 s, pitch must be bounded.
    assert r["settled_pitch"] < 5.0, (
        f"settled pitch {r['settled_pitch']:.2f} deg not within 5 deg of upright"
    )


@pytest.mark.parametrize("init_roll", [+3.0, -3.0, +5.0, -5.0])
def test_roll_perturbation_damps_passively(model, init_roll):
    """This 6-DoF architecture has no roll-axis actuator. The controller
    relies on wheel-ground friction to damp small roll disturbances
    passively. Target: roll settles below 1 deg within 2.5 s for |init|<=5 deg."""
    r = _run_balance(model, dur=10.0, init_roll=init_roll)
    assert not r["nan"]
    assert r["settled_roll"] < 1.0, (
        f"roll did not damp: settled {r['settled_roll']:.2f} deg > 1 deg "
        f"(init perturbation {init_roll} deg)"
    )


def test_repeated_reset_reproducibility(model):
    """Same initial state must yield same trajectory across resets."""
    def rollout():
        d = _reset(model, "balanced_ready")
        ctrl = BalanceController(model, 100.0); ctrl.reset()
        for k in range(500):   # 1 s
            if k % ctrl.sim_steps_per_control == 0: ctrl.apply(d)
            mujoco.mj_step(model, d)
        return d.qpos.copy(), d.qvel.copy()

    q1, v1 = rollout()
    q2, v2 = rollout()
    np.testing.assert_allclose(q1, q2, atol=1e-10)
    np.testing.assert_allclose(v1, v2, atol=1e-10)


def test_10_second_finite_state(model):
    """10 s balance rollout must produce finite qpos and qvel everywhere."""
    d = _reset(model, "balanced_ready")
    ctrl = BalanceController(model, 100.0); ctrl.reset()
    spc = ctrl.sim_steps_per_control
    N = int(10.0 / model.opt.timestep)
    k_in = 0
    for k in range(N):
        if k_in == 0: ctrl.apply(d)
        mujoco.mj_step(model, d)
        k_in = (k_in + 1) % spc
        assert np.all(np.isfinite(d.qpos)), f"non-finite qpos at step {k}"
        assert np.all(np.isfinite(d.qvel)), f"non-finite qvel at step {k}"


def test_torque_commands_respect_ctrlrange_during_balance(model):
    """Every ctrl command written by the controller lies inside ctrlrange."""
    d = _reset(model, "balanced_ready")
    ctrl = BalanceController(model, 100.0); ctrl.reset()
    N = int(5.0 / model.opt.timestep)
    spc = ctrl.sim_steps_per_control
    lo = model.actuator_ctrlrange[:, 0]
    hi = model.actuator_ctrlrange[:, 1]
    k_in = 0
    for k in range(N):
        if k_in == 0:
            st = ctrl.apply(d)
            assert np.all(st.tau_applied >= lo - 1e-9)
            assert np.all(st.tau_applied <= hi + 1e-9)
        mujoco.mj_step(model, d)
        k_in = (k_in + 1) % spc


def test_balance_demo_runs(tmp_path):
    """The headless balance demo must return exit code 0."""
    import subprocess, sys as _sys
    demo = REPO / "scripts" / "balance_demo.py"
    env = dict(os.environ)
    env["MUJOCO_GL"] = "disable"
    env.pop("DISPLAY", None)
    r = subprocess.run(
        [_sys.executable, str(demo)],
        capture_output=True, text=True, env=env, timeout=600,
    )
    assert r.returncode == 0, (
        f"balance_demo exited {r.returncode}\nstdout:\n{r.stdout[-2000:]}\n"
        f"stderr:\n{r.stderr[-2000:]}"
    )
    assert "All scenarios finished without NaN/Inf." in r.stdout


# --- 6. Measured contact penetration during balance -------------------------

def test_no_significant_ground_penetration_during_balance(model):
    """Over a 10 s balance rollout, contact penetration must never exceed 2 mm."""
    d = _reset(model, "balanced_ready")
    ctrl = BalanceController(model, 100.0); ctrl.reset()
    spc = ctrl.sim_steps_per_control
    N = int(10.0 / model.opt.timestep)
    max_pen = 0.0
    k_in = 0
    for k in range(N):
        if k_in == 0: ctrl.apply(d)
        mujoco.mj_step(model, d)
        k_in = (k_in + 1) % spc
        for i in range(d.ncon):
            dist = float(d.contact[i].dist)
            if dist < 0.0:
                max_pen = max(max_pen, -dist)
    assert max_pen < 2e-3, f"max penetration during balance = {max_pen*1000:.3f} mm > 2 mm"
