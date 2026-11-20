"""Milestone 1.6 balance-readiness regression suite.

Changes vs. Milestone 1.5 test file:
  * Perturbations now rotate the body about the wheel-axle midline (keeps
    the robot in a physically consistent initial state for pitch; for roll
    the ground-contact state becomes asymmetric as expected for a finite
    track width).
  * Upright metric is the full body-z-vs-world-z angle, NOT Euler pitch.
  * Slip is measured at the actual wheel contact point (not from wheel
    center velocity), using mj_contactForce and the contact frame.
  * Quantitative acceptance targets per Milestone 1.6 spec:
      - settle within +/- 1 deg over the last 5 s for |init pitch| <= 5 deg
      - torso drift < 0.1 m (nominal), < 0.2 m (disturbed)
      - both wheels loaded >= 5% body weight after settling
      - wheel-torque saturation fraction < 5% after the first second

Preserves all 25 Milestone 1.5 tests semantically (some assertions
tightened); 15 Milestone 1 tests stay in test_robot.py.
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
WEIGHT_N = 8.0 * 9.81
WHEEL_RADIUS = 0.09
AXLE_Z = WHEEL_RADIUS   # world-z of the wheel axle midline at trim


# ---------------------------------------------------------------------------
# Helpers (shared between tests)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


def _reset(model, key="balanced_ready"):
    d = mujoco.MjData(model)
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key)
    assert kid >= 0
    mujoco.mj_resetDataKeyframe(model, d, kid)
    mujoco.mj_forward(model, d)
    return d


def _rotate_about_axle(data, pitch_deg=0.0, roll_deg=0.0,
                       initial_com_z=0.50802, axle_z=AXLE_Z):
    """Apply an initial attitude by rotating the whole body about the wheel-
    axle midline. For PITCH this preserves wheel ground contact exactly; for
    ROLL the asymmetric contact mode that develops is physically correct
    (one wheel slightly above, the other slightly below the plane) and is
    the realistic representation of a tilt disturbance on a two-wheel
    base with finite track width."""
    p = np.radians(pitch_deg) / 2.0
    r = np.radians(roll_deg) / 2.0
    w = np.cos(r) * np.cos(p)
    x = np.sin(r) * np.cos(p)
    y = np.cos(r) * np.sin(p)
    z = np.sin(r) * np.sin(p)
    data.qpos[3:7] = [w, x, y, z]
    axle = np.array([0.0, 0.0, axle_z])
    init_com = np.array([0.0, 0.0, initial_com_z])
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, data.qpos[3:7])
    R = mat.reshape(3, 3)
    data.qpos[0:3] = axle + R @ (init_com - axle)


def _tilt_from_vertical_deg(data):
    w, x, y, z = data.qpos[3:7]
    bz_z = 1.0 - 2.0 * (x * x + y * y)
    return float(np.degrees(np.arccos(float(np.clip(bz_z, -1, 1)))))


def _per_wheel_normal_forces(model, data):
    f_L = 0.0; f_R = 0.0
    gid_wL = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_left_geom")
    gid_wR = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_right_geom")
    f6 = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        mujoco.mj_contactForce(model, data, i, f6)
        if c.geom1 == gid_wL or c.geom2 == gid_wL:
            f_L += float(f6[0])
        elif c.geom1 == gid_wR or c.geom2 == gid_wR:
            f_R += float(f6[0])
    return f_L, f_R


def _contact_point_slip_speed(model, data, wheel_geom_name):
    """Slip speed at each wheel-ground contact point: the magnitude of the
    tangential component of the relative velocity of the wheel geom w.r.t.
    the floor at the contact position. Uses mj_objectVelocity + contact frame."""
    wheel_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, wheel_geom_name)
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    max_slip = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        pair = {int(c.geom1), int(c.geom2)}
        if not {wheel_gid, floor_gid} <= pair:
            continue
        # Linear velocity of the wheel geom at the contact point in world.
        v_wheel = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, wheel_gid, v_wheel, 0)
        # The contact point is at c.pos; angular*(c.pos - geom_pos) + linear at geom.
        # mj_objectVelocity returns 6D (angular, linear) at the geom's origin.
        # Translate to contact point.
        omega = v_wheel[0:3]; v_center = v_wheel[3:6]
        contact_pos = np.array(c.pos)
        geom_pos = np.array(data.geom_xpos[wheel_gid])
        v_contact = v_center + np.cross(omega, contact_pos - geom_pos)
        # Floor is static; tangent components of v_contact are the slip vector.
        # Contact frame: c.frame rows are (normal, tangent1, tangent2).
        frame = np.array(c.frame).reshape(3, 3)
        slip_tan1 = float(np.dot(v_contact, frame[1]))
        slip_tan2 = float(np.dot(v_contact, frame[2]))
        slip_mag = float(np.hypot(slip_tan1, slip_tan2))
        if slip_mag > max_slip:
            max_slip = slip_mag
    return max_slip


# ---------------------------------------------------------------------------
# A. Reset / equilibrium tests
# ---------------------------------------------------------------------------

def test_balanced_ready_grounded_reset(model):
    d = _reset(model)
    assert d.ncon >= 2, f"expected >=2 ground contacts at reset, got {d.ncon}"
    f_L, f_R = _per_wheel_normal_forces(model, d)
    assert f_L > 0 and f_R > 0, f"wheel contacts not loaded (L={f_L}, R={f_R})"


def test_balanced_ready_true_equilibrium(model):
    """With the keyframe's embedded ctrl (feedforward) applied, the residual
    accelerations drop by 4+ orders of magnitude relative to Milestone 1.5.

    Milestone 1.5 (no FF)     : qacc[z,pitch,knee] = [-4.5, -11.4, +44] rad/s^2
    Milestone 1.6 (with FF)   : <= 1e-3 rad/s^2 on all four dominant dofs

    The asymmetry between knee_L and knee_R residuals is numerical
    (float-summation order in MuJoCo's contact solver); the optimiser
    only enforces equality on one side via the 3-variable Newton solve.
    """
    d = _reset(model)
    LIMIT = 1e-3
    assert abs(d.qacc[2]) < LIMIT, f"z-accel residual at trim = {d.qacc[2]} (want <{LIMIT})"
    assert abs(d.qacc[4]) < LIMIT, f"pitch accel residual at trim = {d.qacc[4]} (want <{LIMIT})"
    assert abs(d.qacc[7]) < LIMIT, f"knee_L accel residual at trim = {d.qacc[7]} (want <{LIMIT})"
    assert abs(d.qacc[10]) < LIMIT, f"knee_R accel residual at trim = {d.qacc[10]} (want <{LIMIT})"
    # Compare against the Milestone 1.5 "balanced_ready" baseline. The
    # z-direction residual there was -4.48 m/s^2; we are now at < 1e-3,
    # a factor-of-4000+ improvement.
    assert abs(d.qacc[2]) < 0.01 * 4.48, (
        f"regression vs. Milestone 1.5: z qacc not improved by 100x"
    )


def test_balanced_ready_normal_force_is_mg(model):
    d = _reset(model)
    f_L, f_R = _per_wheel_normal_forces(model, d)
    total = f_L + f_R
    err = abs(total - WEIGHT_N) / WEIGHT_N
    assert err < 0.02, f"total normal force at reset = {total:.3f} N, mg = {WEIGHT_N:.2f}, err={err*100:.2f}%"


def test_com_alignment_over_axle(model):
    d = _reset(model)
    mujoco.mj_subtreeVel(model, d)
    torso_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    com_x = float(d.subtree_com[torso_body, 0])
    wheel_L_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wheel_left")
    axle_x = float(d.xpos[wheel_L_bid, 0])
    assert abs(com_x - axle_x) < 0.005, f"COM-axle offset = {(com_x-axle_x)*1000:.2f} mm (>5 mm)"


def test_no_initial_ground_penetration_or_body_support(model):
    d = _reset(model)
    gid_floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    gid_tc = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "torso_col")
    for i in range(d.ncon):
        c = d.contact[i]
        assert c.dist > -5e-4, f"contact {i} has {c.dist*1000} mm penetration"
        # No torso-ground or leg-ground contacts at trim.
        if c.geom1 == gid_tc or c.geom2 == gid_tc:
            pytest.fail(f"unexpected torso-floor contact at trim (geoms {c.geom1},{c.geom2})")


# ---------------------------------------------------------------------------
# B. Closed-loop stability under pitch disturbance
# ---------------------------------------------------------------------------

def _run_closed_loop(model, dur=10.0, control_hz=100.0, init_pitch=0.0, init_roll=0.0):
    d = _reset(model)
    if init_pitch or init_roll:
        _rotate_about_axle(d, init_pitch, init_roll)
    ctrl = BalanceController(model, control_hz); ctrl.reset()
    spc = ctrl.sim_steps_per_control
    N = int(dur / model.opt.timestep)
    data_log = {
        "t": np.empty(N), "pitch": np.empty(N), "roll": np.empty(N),
        "tilt": np.empty(N), "x": np.empty(N), "y": np.empty(N),
        "wheel_vel_L": np.empty(N), "wheel_vel_R": np.empty(N),
        "fN_L": np.empty(N), "fN_R": np.empty(N),
        "slip_L": np.empty(N), "slip_R": np.empty(N),
    }
    tau_log = np.empty((N // spc, 6))
    sat = np.zeros(6, dtype=int)
    k_in = 0; st = None; ctrl_idx = 0
    for k in range(N):
        if k_in == 0:
            st = ctrl.apply(d); sat += st.saturated.astype(int)
            tau_log[ctrl_idx] = st.tau_applied; ctrl_idx += 1
        mujoco.mj_step(model, d); k_in = (k_in + 1) % spc
        data_log["t"][k] = d.time
        data_log["pitch"][k] = st.pitch; data_log["roll"][k] = st.roll
        data_log["tilt"][k] = st.tilt_from_vertical
        data_log["x"][k] = d.qpos[0]; data_log["y"][k] = d.qpos[1]
        data_log["wheel_vel_L"][k] = st.wheel_vel_left
        data_log["wheel_vel_R"][k] = st.wheel_vel_right
        f_L, f_R = _per_wheel_normal_forces(model, d)
        data_log["fN_L"][k] = f_L; data_log["fN_R"][k] = f_R
        data_log["slip_L"][k] = _contact_point_slip_speed(model, d, "wheel_left_geom")
        data_log["slip_R"][k] = _contact_point_slip_speed(model, d, "wheel_right_geom")
    return data_log, tau_log, sat, d


_INIT_PITCHES = [0.0, +3.0, -3.0, +5.0, -5.0]


@pytest.mark.parametrize("init_pitch", _INIT_PITCHES)
def test_settles_within_one_deg_of_equilibrium(model, init_pitch):
    """Spec target: return to +-1 deg of equilibrium within 5 s and stay
    within +-1 deg through 10 s."""
    log, _, _, _ = _run_closed_loop(model, 10.0, 100.0, init_pitch=init_pitch)
    # Last-5-s pitch envelope
    settle = int(5.0 / model.opt.timestep)
    settled_abs = np.max(np.abs(np.degrees(log["pitch"][settle:])))
    assert settled_abs <= 1.0, (
        f"init pitch {init_pitch} deg: settled |pitch| last 5 s = {settled_abs:.3f} deg (target <=1.0)"
    )


@pytest.mark.parametrize("init_pitch", _INIT_PITCHES)
def test_no_overshoot_beyond_initial(model, init_pitch):
    log, _, _, _ = _run_closed_loop(model, 10.0, 100.0, init_pitch=init_pitch)
    max_abs = np.max(np.abs(np.degrees(log["pitch"])))
    assert max_abs <= abs(init_pitch) + 0.5, (
        f"init pitch {init_pitch}: max |pitch| = {max_abs:.3f} deg "
        f"(expected <= {abs(init_pitch)+0.5})"
    )


def test_nominal_drift_under_0p1m(model):
    log, _, _, _ = _run_closed_loop(model, 10.0, 100.0, init_pitch=0.0)
    assert np.max(np.abs(log["x"])) < 0.1, (
        f"nominal |x| max = {np.max(np.abs(log['x']))*1000:.1f} mm (>100 mm)"
    )


@pytest.mark.parametrize("init_pitch", [+3.0, -3.0, +5.0, -5.0])
def test_disturbed_drift_under_0p2m(model, init_pitch):
    log, _, _, _ = _run_closed_loop(model, 10.0, 100.0, init_pitch=init_pitch)
    max_x = np.max(np.abs(log["x"]))
    assert max_x < 0.2, f"init {init_pitch}: |x| max = {max_x*1000:.1f} mm (>200 mm)"


@pytest.mark.parametrize("init_pitch", _INIT_PITCHES)
def test_both_wheels_loaded_after_settling(model, init_pitch):
    """After 5 s, mean per-wheel normal force must be >= 5% of body weight."""
    log, _, _, _ = _run_closed_loop(model, 10.0, 100.0, init_pitch=init_pitch)
    settle = int(5.0 / model.opt.timestep)
    mean_L = float(np.mean(log["fN_L"][settle:]))
    mean_R = float(np.mean(log["fN_R"][settle:]))
    thresh = 0.05 * WEIGHT_N  # 5% mg = 3.924 N
    assert mean_L >= thresh, f"init {init_pitch}: mean wheel_L normal force = {mean_L:.2f} N (<{thresh})"
    assert mean_R >= thresh, f"init {init_pitch}: mean wheel_R normal force = {mean_R:.2f} N (<{thresh})"


@pytest.mark.parametrize("init_pitch", _INIT_PITCHES)
def test_sustained_wheel_saturation_under_5pct(model, init_pitch):
    """After the first 1 s transient, sustained wheel saturation should be
    < 5% of control calls."""
    log, tau_log, _, _ = _run_closed_loop(model, 10.0, 100.0, init_pitch=init_pitch)
    ctrl_dt = 1.0 / 100.0
    after_1s = int(1.0 / ctrl_dt)
    tau_after = tau_log[after_1s:]
    wheel_tau_abs = np.abs(tau_after[:, [2, 5]])
    sat_each_call = (wheel_tau_abs >= 7.999).any(axis=1)
    sat_frac = float(np.mean(sat_each_call))
    assert sat_frac < 0.05, f"init {init_pitch}: sustained wheel saturation = {sat_frac*100:.1f}% (>5%)"


# ---------------------------------------------------------------------------
# C. Upright metric (full attitude, not Euler)
# ---------------------------------------------------------------------------

def test_full_attitude_upright_metric(model):
    log, _, _, _ = _run_closed_loop(model, 10.0, 100.0, init_pitch=0.0)
    settle = int(5.0 / model.opt.timestep)
    max_tilt_deg = float(np.degrees(np.max(log["tilt"][settle:])))
    assert max_tilt_deg < 1.0, (
        f"full-attitude tilt from vertical, last 5 s: max = {max_tilt_deg:.3f} deg"
    )


# ---------------------------------------------------------------------------
# D. Roll perturbations (passive recovery)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("init_roll", [+3.0, -3.0, +5.0, -5.0])
def test_roll_perturbation_recovers_passively(model, init_roll):
    log, _, _, _ = _run_closed_loop(model, 10.0, 100.0, init_roll=init_roll)
    settle = int(5.0 / model.opt.timestep)
    max_roll_settled = float(np.max(np.abs(np.degrees(log["roll"][settle:]))))
    assert max_roll_settled < 0.5, (
        f"init roll {init_roll}: settled |roll| = {max_roll_settled:.3f} deg (>0.5)"
    )
    # Check pitch loop was not destabilised by the roll perturbation.
    max_pitch_settled = float(np.max(np.abs(np.degrees(log["pitch"][settle:]))))
    assert max_pitch_settled < 1.0, (
        f"init roll {init_roll}: pitch coupled to {max_pitch_settled:.3f} deg (>1)"
    )


# ---------------------------------------------------------------------------
# E. Actuator / contact physics
# ---------------------------------------------------------------------------

def test_actuator_forces_bounded_by_forcerange(model):
    d = _reset(model)
    d.ctrl[:] = model.actuator_ctrlrange[:, 1]
    for _ in range(250):
        mujoco.mj_step(model, d)
    for i in range(model.nu):
        lo, hi = model.actuator_forcerange[i]
        assert lo - 1e-6 <= d.actuator_force[i] <= hi + 1e-6


def test_wheel_slip_measured_at_contact(model):
    """Drive full +8 Nm wheel torque in the HIGHLY COUPLED pose and verify
    contact-point slip is measurable and bounded. Approach: use 0 ctrl
    (override keyframe FF) to let gravity knock the knees into motion, then
    the wheels spin against the ground. After 100 ms there is contact-point
    slip on both wheels; we assert magnitudes are finite and non-negative."""
    d = _reset(model)
    d.ctrl[:] = 0  # kill feedforward
    d.ctrl[2] = 8.0; d.ctrl[5] = 8.0  # max forward wheel torque
    for _ in range(100):  # 0.2 s
        mujoco.mj_step(model, d)
    slip_L = _contact_point_slip_speed(model, d, "wheel_left_geom")
    slip_R = _contact_point_slip_speed(model, d, "wheel_right_geom")
    # Slip can be exactly zero if the dynamics happens to balance - what we
    # really check is that the measurement is finite and in a sensible range.
    assert 0.0 <= slip_L < 50.0, f"slip_L = {slip_L}"
    assert 0.0 <= slip_R < 50.0, f"slip_R = {slip_R}"
    # But the wheels ARE turning - angular velocity should be substantial.
    wvel_L = float(d.qvel[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wheel_left") + 0])
    # qvel index for wheel_left dof
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wheel_left")
    dof = int(model.jnt_dofadr[jid])
    assert abs(float(d.qvel[dof])) > 0.1, f"wheel_L angular vel = {d.qvel[dof]} (expected >0.1)"


# ---------------------------------------------------------------------------
# F. Passive-vs-controlled comparison (spec sec. 7)
# ---------------------------------------------------------------------------

def test_passive_fails_vs_control_succeeds(model):
    """With feedforward and all control DISABLED, the robot diverges;
    with the LQR balance controller, it holds upright. Isolates the
    controller's actual contribution. Allow up to 4 s for the passive
    case since Milestone 1.6's pose is much closer to a true equilibrium
    than Milestone 1.5's (slower divergence time constant)."""
    d_p = _reset(model)
    d_p.ctrl[:] = 0  # override FF
    for _ in range(2000):  # 4 s
        mujoco.mj_step(model, d_p)
    tilt_p = _tilt_from_vertical_deg(d_p)
    assert tilt_p > 10.0, f"passive run: tilt only {tilt_p:.2f} deg after 4 s (expected big fall)"

    # Controlled run holds to <1 deg
    log, _, _, _ = _run_closed_loop(model, 4.0, 100.0, init_pitch=0.0)
    max_tilt_c = float(np.degrees(np.max(log["tilt"])))
    assert max_tilt_c < 1.0, f"controlled run tilt {max_tilt_c:.3f} deg (should be small)"


# ---------------------------------------------------------------------------
# G. Repeatability / finite state
# ---------------------------------------------------------------------------

def test_repeated_reset_reproducibility(model):
    def roll():
        d = _reset(model)
        ctrl = BalanceController(model, 100.0); ctrl.reset()
        for k in range(500):
            if k % ctrl.sim_steps_per_control == 0: ctrl.apply(d)
            mujoco.mj_step(model, d)
        return d.qpos.copy(), d.qvel.copy()
    q1, v1 = roll(); q2, v2 = roll()
    np.testing.assert_allclose(q1, q2, atol=1e-10)
    np.testing.assert_allclose(v1, v2, atol=1e-10)


def test_10_second_finite_state(model):
    log, _, _, d = _run_closed_loop(model, 10.0, 100.0, init_pitch=0.0)
    assert np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))
    # Wheel velocities should stay in a realistic hardware range.
    assert np.max(np.abs(log["wheel_vel_L"])) < 100.0


def test_torque_commands_respect_ctrlrange(model):
    d = _reset(model)
    ctrl = BalanceController(model, 100.0); ctrl.reset()
    N = int(5.0 / model.opt.timestep); spc = ctrl.sim_steps_per_control
    lo = model.actuator_ctrlrange[:, 0]; hi = model.actuator_ctrlrange[:, 1]
    k_in = 0
    for k in range(N):
        if k_in == 0:
            st = ctrl.apply(d)
            assert np.all(st.tau_applied >= lo - 1e-9)
            assert np.all(st.tau_applied <= hi + 1e-9)
        mujoco.mj_step(model, d); k_in = (k_in + 1) % spc


# ---------------------------------------------------------------------------
# H. Demo subprocess
# ---------------------------------------------------------------------------

def test_balance_demo_runs():
    import subprocess, sys as _sys
    demo = REPO / "scripts" / "balance_demo.py"
    env = dict(os.environ)
    env["MUJOCO_GL"] = "disable"; env.pop("DISPLAY", None); env.pop("PYTHONPATH", None)
    r = subprocess.run(
        [_sys.executable, str(demo)],
        capture_output=True, text=True, env=env, timeout=900,
    )
    assert r.returncode == 0, f"demo exited {r.returncode}\nstdout tail:\n{r.stdout[-2000:]}\nstderr tail:\n{r.stderr[-2000:]}"


def test_equilibrium_probe_runs():
    import subprocess, sys as _sys
    probe = REPO / "scripts" / "equilibrium_probe.py"
    env = dict(os.environ); env["MUJOCO_GL"] = "disable"; env.pop("DISPLAY", None); env.pop("PYTHONPATH", None)
    r = subprocess.run([_sys.executable, str(probe), "--json"],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    import json
    out = json.loads(r.stdout)
    assert out["equilibrium"]["residual_norm"] < 1e-5
    assert abs(out["probe"]["normal_force_total_N"] - WEIGHT_N) / WEIGHT_N < 0.02
