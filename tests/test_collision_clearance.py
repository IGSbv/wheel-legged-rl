"""Milestone 1.6 collision-clearance regression suite.

Uses `mj_geomDistance` (signed) to verify that for every joint configuration
in the model's joint-range envelope, non-adjacent geom pairs maintain a
positive clearance. These tests would fail if someone re-opens the knee
range or removes/weakens a mechanical constraint.

The excludes block in the MJCF now covers only joint-adjacent pairs; any
reachable wheel-torso or lower_leg-torso interpenetration must trigger a
failure here, NOT be silently hidden by an exclude.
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
MODEL_PATH = REPO / "models" / "wheel_legged.xml"

MIN_SAFE_CLEARANCE_MM = 2.0


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(MODEL_PATH))


def _gid(model, name):
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))


def _set_pose(model, data, q_hip_L, q_knee_L, q_hip_R=None, q_knee_R=None):
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 0.60   # high enough that wheels don't collide with floor
    data.qpos[7] = q_hip_L; data.qpos[8] = q_knee_L
    data.qpos[10] = q_hip_R if q_hip_R is not None else q_hip_L
    data.qpos[11] = q_knee_R if q_knee_R is not None else q_knee_L
    mujoco.mj_forward(model, data)


def _distance(model, data, ga_name, gb_name):
    ga, gb = _gid(model, ga_name), _gid(model, gb_name)
    return float(mujoco.mj_geomDistance(model, data, ga, gb, 1.0, np.zeros(6)))


# --- Symmetric-pose grid sweep ---------------------------------------------
# These are the physically dangerous pairs: wheel/lower_leg vs torso.
# For each pair we require >= MIN_SAFE_CLEARANCE_MM over the entire joint
# envelope defined by the MJCF.

@pytest.mark.parametrize("pair", [
    ("wheel_left_geom", "torso_col"),
    ("wheel_right_geom", "torso_col"),
    ("lower_leg_left_geom", "torso_col"),
    ("lower_leg_right_geom", "torso_col"),
])
def test_symmetric_pose_clearance_over_envelope(model, pair):
    """Sweep (hip, knee) over the entire joint-range grid; assert min
    clearance >= 2 mm."""
    data = mujoco.MjData(model)

    hip_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hip_pitch_left")
    knee_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_pitch_left")
    hip_lo, hip_hi = model.jnt_range[hip_jid]
    knee_lo, knee_hi = model.jnt_range[knee_jid]

    # Dense sweep (26 x 25 points)
    worst = (np.inf, None, None)
    for qh in np.linspace(hip_lo, hip_hi, 26):
        for qk in np.linspace(knee_lo, knee_hi, 25):
            _set_pose(model, data, qh, qk)
            d = _distance(model, data, pair[0], pair[1])
            if d < worst[0]:
                worst = (d, float(qh), float(qk))
    dmin_mm = worst[0] * 1000
    assert dmin_mm >= MIN_SAFE_CLEARANCE_MM, (
        f"{pair[0]}<->{pair[1]} min clearance = {dmin_mm:+.3f} mm at (hip={worst[1]:+.3f}, knee={worst[2]:+.3f}); "
        f"must be >= {MIN_SAFE_CLEARANCE_MM} mm across the permitted joint envelope."
    )


# --- Asymmetric-pose spot-check --------------------------------------------
# Test that left-only or right-only extreme poses also clear.

@pytest.mark.parametrize("left_hip,left_knee,right_hip,right_knee", [
    # left extreme, right nominal
    (1.5, 1.6, -0.5, 0.9187),
    (-1.0, -0.2, -0.5, 0.9187),
    # left nominal, right extreme
    (-0.5, 0.9187, 1.5, 1.6),
    (-0.5, 0.9187, -1.0, -0.2),
    # opposite extremes (max splay)
    (1.5, 1.6, -1.0, -0.2),
    (-1.0, -0.2, 1.5, 1.6),
])
def test_asymmetric_pose_clearance(model, left_hip, left_knee, right_hip, right_knee):
    data = mujoco.MjData(model)
    _set_pose(model, data, left_hip, left_knee, right_hip, right_knee)
    pairs = [
        ("wheel_left_geom", "torso_col"),
        ("wheel_right_geom", "torso_col"),
        ("lower_leg_left_geom", "torso_col"),
        ("lower_leg_right_geom", "torso_col"),
    ]
    for pa, pb in pairs:
        d = _distance(model, data, pa, pb)
        assert d * 1000 >= MIN_SAFE_CLEARANCE_MM, (
            f"{pa}<->{pb} = {d*1000:+.3f} mm at (L hip={left_hip}, L knee={left_knee}, "
            f"R hip={right_hip}, R knee={right_knee})"
        )


# --- Exclude block correctness --------------------------------------------
# The MJCF now excludes ONLY joint-adjacent pairs. If someone adds a
# non-adjacent exclude, this test fails.

def test_exclude_block_only_joint_adjacent(model):
    expected = {
        frozenset({"torso", "upper_leg_left"}),
        frozenset({"torso", "upper_leg_right"}),
        frozenset({"upper_leg_left", "lower_leg_left"}),
        frozenset({"upper_leg_right", "lower_leg_right"}),
        frozenset({"lower_leg_left", "wheel_left"}),
        frozenset({"lower_leg_right", "wheel_right"}),
    }
    found = set()
    for i in range(model.nexclude):
        b1 = int(model.exclude_signature[i] >> 16)
        b2 = int(model.exclude_signature[i] & 0xFFFF)
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b1)
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b2)
        found.add(frozenset({n1, n2}))
    assert found == expected, (
        f"Unexpected excludes.\n  got: {found}\n  expected: {expected}"
    )


def test_exclude_count_is_six(model):
    assert model.nexclude == 6, f"expected exactly 6 contact excludes; got {model.nexclude}"


# --- Balanced_ready specifically ------------------------------------------
# The trim pose must have ample clearance on every pair.

def test_balanced_ready_has_ample_clearance(model):
    data = mujoco.MjData(model)
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "balanced_ready")
    mujoco.mj_resetDataKeyframe(model, data, kid)
    mujoco.mj_forward(model, data)
    pairs = [
        ("wheel_left_geom", "torso_col"),
        ("wheel_right_geom", "torso_col"),
        ("lower_leg_left_geom", "torso_col"),
        ("lower_leg_right_geom", "torso_col"),
    ]
    for pa, pb in pairs:
        d = _distance(model, data, pa, pb)
        # >> 2 mm at the trim; anything less means the trim is pathologically
        # close to a mechanical limit.
        assert d * 1000 >= 50.0, f"{pa}<->{pb} at balanced_ready = {d*1000:+.3f} mm (expected >>50)"
