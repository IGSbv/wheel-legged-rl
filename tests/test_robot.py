"""Validation tests for the WheelLegged-RL Milestone 1 model.

Runs headless. No viewer or GL context is created. Executes with:

    pytest -v tests/test_robot.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "disable")

import mujoco  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "wheel_legged.xml"

EXPECTED_ACTUATORS = [
    "hip_pitch_left_act",
    "knee_pitch_left_act",
    "wheel_left_act",
    "hip_pitch_right_act",
    "knee_pitch_right_act",
    "wheel_right_act",
]

EXPECTED_JOINTS = [
    "hip_pitch_left",
    "knee_pitch_left",
    "wheel_left",
    "hip_pitch_right",
    "knee_pitch_right",
    "wheel_right",
]

LEFT_MIRROR_RIGHT = [
    ("upper_leg_left", "upper_leg_right"),
    ("lower_leg_left", "lower_leg_right"),
    ("wheel_left", "wheel_right"),
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


@pytest.fixture()
def data(model: mujoco.MjModel) -> mujoco.MjData:
    d = mujoco.MjData(model)
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "standing_ready")
    assert kid >= 0, "keyframe 'standing_ready' must exist"
    mujoco.mj_resetDataKeyframe(model, d, kid)
    return d


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_mjcf_compiles(model: mujoco.MjModel):
    assert model.nq == 13, f"expected nq=13 (7 freejoint + 6 hinges), got {model.nq}"
    assert model.nv == 12, f"expected nv=12, got {model.nv}"
    assert model.nbody == 8, f"expected 8 bodies (world + torso + 2*(upper+lower+wheel)), got {model.nbody}"


def test_six_actuators(model: mujoco.MjModel):
    assert model.nu == 6, f"expected exactly 6 actuators, got {model.nu}"
    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        for i in range(model.nu)
    ]
    assert sorted(names) == sorted(EXPECTED_ACTUATORS), (
        f"actuator names mismatch: {names}"
    )


def test_actuator_force_limits(model: mujoco.MjModel):
    """Hip and knee peak at 40 Nm; wheels at 8 Nm. ctrlrange == forcerange (gear=1)."""
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        ctrl_lo, ctrl_hi = model.actuator_ctrlrange[i]
        force_lo, force_hi = model.actuator_forcerange[i]
        if "wheel" in name:
            assert ctrl_lo == -8 and ctrl_hi == 8
            assert force_lo == -8 and force_hi == 8
        else:
            assert ctrl_lo == -40 and ctrl_hi == 40
            assert force_lo == -40 and force_hi == 40


def test_joint_axes_and_types(model: mujoco.MjModel):
    """All six actuated joints are hinges around Y with correct limits."""
    for jname in EXPECTED_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        assert jid >= 0, f"joint {jname!r} missing"
        assert model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE
        axis = model.jnt_axis[jid]
        np.testing.assert_allclose(axis, [0, 1, 0], atol=1e-8,
                                   err_msg=f"{jname} axis is {axis}, expected [0,1,0]")

        if "hip" in jname:
            lo, hi = model.jnt_range[jid]
            assert lo == pytest.approx(-1.0) and hi == pytest.approx(1.5)
            assert bool(model.jnt_limited[jid])
        elif "knee" in jname:
            lo, hi = model.jnt_range[jid]
            # Milestone 1.6 further tightened knee range to [-0.2, 1.6]
            # after mj_geomDistance sweep confirmed [-0.2, 2.2] still allowed
            # a reachable wheel<->torso intersection.
            assert lo == pytest.approx(-0.2) and hi == pytest.approx(1.6)
            assert bool(model.jnt_limited[jid])
        elif "wheel" in jname:
            assert not bool(model.jnt_limited[jid]), "wheel should be unlimited"


def test_root_is_freejoint(model: mujoco.MjModel):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    assert jid >= 0
    assert model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE


def test_left_right_symmetry(model: mujoco.MjModel):
    """Bodies on the left/right must have identical mass, inertia, and leg geometry."""
    for left, right in LEFT_MIRROR_RIGHT:
        lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, left)
        rid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, right)
        assert lid >= 0 and rid >= 0

        # Equal mass and inertia.
        assert model.body_mass[lid] == pytest.approx(model.body_mass[rid])
        np.testing.assert_allclose(model.body_inertia[lid], model.body_inertia[rid], atol=1e-9)

        # Mirrored body position in parent frame: x and z equal, y sign-flipped.
        lp = model.body_pos[lid]
        rp = model.body_pos[rid]
        assert lp[0] == pytest.approx(rp[0])
        assert lp[2] == pytest.approx(rp[2])
        assert lp[1] == pytest.approx(-rp[1])


def test_total_mass_in_expected_range(model: mujoco.MjModel):
    total = float(model.body_mass.sum())
    assert 7.0 <= total <= 9.0, f"total mass {total} kg outside expected envelope [7, 9]"


def test_wheel_radius(model: mujoco.MjModel):
    for geom_name in ["wheel_left_geom", "wheel_right_geom"]:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        assert gid >= 0
        # geom_size[gid] for cylinder is (radius, half-height, 0)
        r = model.geom_size[gid, 0]
        assert r == pytest.approx(0.09), f"{geom_name} radius {r} != 0.09"


def test_no_initial_ground_penetration(model: mujoco.MjModel, data: mujoco.MjData):
    """With the standing_ready keyframe, no body center dips below z=0 and no
    contact is in penetration."""
    mujoco.mj_forward(model, data)

    # Every body center must be at z >= 0.
    for i in range(1, model.nbody):  # skip world
        z = data.xpos[i, 2]
        assert z >= -1e-6, f"body {i} center at z={z} (below ground)"

    # No contact should have negative penetration distance.
    for i in range(data.ncon):
        c = data.contact[i]
        assert c.dist >= -1e-5, f"contact {i} penetrating ({c.dist})"


def test_actuator_transmission_is_one_to_one(model: mujoco.MjModel):
    """Each actuator must be transmitted to exactly one joint, and the mapping
    must be bijective between the six actuators and the six actuated joints."""
    expected_pairs = {
        "hip_pitch_left_act":  "hip_pitch_left",
        "knee_pitch_left_act": "knee_pitch_left",
        "wheel_left_act":      "wheel_left",
        "hip_pitch_right_act": "hip_pitch_right",
        "knee_pitch_right_act":"knee_pitch_right",
        "wheel_right_act":     "wheel_right",
    }
    seen_joints = set()
    for act_name, expected_joint in expected_pairs.items():
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
        assert aid >= 0, f"missing actuator {act_name}"
        # trntype must be joint (not tendon/site).
        assert model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT
        jid = int(model.actuator_trnid[aid, 0])
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        assert jname == expected_joint, (
            f"actuator {act_name} drives {jname!r}, expected {expected_joint!r}"
        )
        seen_joints.add(jname)

    assert len(seen_joints) == 6, f"expected 6 unique driven joints, got {seen_joints}"


def test_each_actuator_moves_its_joint(model: mujoco.MjModel):
    """Driving each actuator alone must produce measurable motion on its own
    joint. We lock the floating base by writing its state back each step; the
    *mapped* joint must respond even though cross-leg reaction torques also
    perturb other joints (which is physically correct for a floating base).
    This test is strictly about the actuator -> joint response, not about
    cross-joint isolation."""
    for act_name, expected_joint in {
        "hip_pitch_left_act":  "hip_pitch_left",
        "knee_pitch_left_act": "knee_pitch_left",
        "wheel_left_act":      "wheel_left",
        "hip_pitch_right_act": "hip_pitch_right",
        "knee_pitch_right_act":"knee_pitch_right",
        "wheel_right_act":     "wheel_right",
    }.items():
        data = mujoco.MjData(model)
        kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "legs_straight")
        mujoco.mj_resetDataKeyframe(model, data, kid)
        mujoco.mj_forward(model, data)
        init_qpos = data.qpos.copy()

        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
        data.ctrl[:] = 0.0
        data.ctrl[aid] = model.actuator_ctrlrange[aid, 1]

        for _ in range(100):  # 0.2 s
            data.qpos[:7] = init_qpos[:7]
            data.qvel[:6] = 0.0
            mujoco.mj_step(model, data)

        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, expected_joint)
        adr = int(model.jnt_qposadr[jid])
        dq = data.qpos[adr] - init_qpos[adr]
        assert abs(dq) > 1e-3, (
            f"actuator {act_name}: joint {expected_joint} did not move "
            f"(dq={dq:.6f})"
        )


def test_passive_gravity_falls_naturally(model: mujoco.MjModel):
    """Released from the standing-ready keyframe with zero torque, the robot
    must fall (torso descends), collide (wheel contacts the ground), and come
    to a quiescent state without any NaN/Inf."""
    data = mujoco.MjData(model)
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "standing_ready")
    mujoco.mj_resetDataKeyframe(model, data, kid)
    mujoco.mj_forward(model, data)  # xpos is not populated until a forward call
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    z_initial = float(data.xpos[torso_id, 2])
    contact_fired = False
    for k in range(1500):  # 3 s
        mujoco.mj_step(model, data)
        if data.ncon > 0:
            contact_fired = True

    assert contact_fired, "ground contact never engaged over 3 s"
    assert not np.any(np.isnan(data.qpos)), "NaN in qpos"
    assert not np.any(np.isinf(data.qpos)), "Inf in qpos"
    assert not np.any(np.isnan(data.qvel)), "NaN in qvel"
    assert not np.any(np.isinf(data.qvel)), "Inf in qvel"

    # Torso must have fallen below the starting height (robot is unstable).
    z_final = float(data.xpos[torso_id, 2])
    assert z_final < z_initial - 0.05, (
        f"torso z barely changed ({z_initial} -> {z_final}); passive fall missing"
    )

    # Joint velocities must remain bounded.
    assert float(np.max(np.abs(data.qvel))) < 100.0, (
        f"joint velocities blew up: max |qvel|={float(np.max(np.abs(data.qvel)))}"
    )


def test_five_second_rollout_no_nan(model: mujoco.MjModel):
    """Full 5-second passive + PD-driven rollout. No NaN/Inf allowed."""
    data = mujoco.MjData(model)
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "standing_ready")
    mujoco.mj_resetDataKeyframe(model, data, kid)

    n_steps = int(5.0 / model.opt.timestep)  # 2500 steps at dt=0.002
    rng = np.random.default_rng(0)
    for k in range(n_steps):
        # Small random hip/knee commands + small wheel commands.
        data.ctrl[:] = 0.0
        if k > 100:  # settle first
            data.ctrl[0] = 5.0 * np.sin(2 * np.pi * 0.5 * k * model.opt.timestep)  # hip L
            data.ctrl[3] = 5.0 * np.sin(2 * np.pi * 0.5 * k * model.opt.timestep)  # hip R
            data.ctrl[1] = 5.0 * np.cos(2 * np.pi * 0.5 * k * model.opt.timestep)  # knee L
            data.ctrl[4] = 5.0 * np.cos(2 * np.pi * 0.5 * k * model.opt.timestep)  # knee R
            data.ctrl[2] = 1.5  # wheel L
            data.ctrl[5] = 1.5  # wheel R
        mujoco.mj_step(model, data)
        assert not np.any(np.isnan(data.qpos)), f"NaN in qpos at step {k}"
        assert not np.any(np.isinf(data.qpos)), f"Inf in qpos at step {k}"
        assert not np.any(np.isnan(data.qvel)), f"NaN in qvel at step {k}"
        assert not np.any(np.isinf(data.qvel)), f"Inf in qvel at step {k}"


def test_gravity_direction_and_magnitude(model: mujoco.MjModel):
    g = model.opt.gravity
    np.testing.assert_allclose(g, [0, 0, -9.81], atol=1e-6)


def test_headless_demo_runs(tmp_path):
    """The headless demo script must return exit code 0 with no GUI deps."""
    import subprocess, sys as _sys
    demo = Path(__file__).resolve().parent.parent / "scripts" / "run_demo.py"
    env = dict(os.environ)
    env["MUJOCO_GL"] = "disable"
    env.pop("DISPLAY", None)
    r = subprocess.run(
        [_sys.executable, str(demo)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert r.returncode == 0, (
        f"demo exited {r.returncode}\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}"
    )
    assert "All demos completed without NaN/Inf." in r.stdout, r.stdout
