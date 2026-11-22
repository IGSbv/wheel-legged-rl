"""Versioned sagittal training starts and physically consistent rolling states."""

from itertools import product

import mujoco
import numpy as np

ORIGINAL_RESET = "pitch_only_v1"
RECOVERY_RESET = "position_velocity_v1"
RESET_DISTRIBUTIONS = (ORIGINAL_RESET, RECOVERY_RESET)
POSITIONS_M = tuple(index * 0.02 for index in range(-4, 5))
AXLE_SPEEDS_M_S = tuple(index * 0.08 for index in range(-3, 4))
PITCH_RATE_LIMIT_RAD_S = 0.18


def sample_recovery_reset(rng):
    return (float(rng.choice(POSITIONS_M)),
            float(rng.choice(AXLE_SPEEDS_M_S)),
            float(rng.uniform(-PITCH_RATE_LIMIT_RAD_S, PITCH_RATE_LIMIT_RAD_S)))


def apply_rolling_state(model, data, x_m, axle_speed_m_s, pitch_rate_rad_s):
    """Set a planar start after the caller has initialized pitch and height."""
    root = data.joint("root")
    root.qpos[0] = x_m
    root.qvel[4] = pitch_rate_rad_s
    mujoco.mj_forward(model, data)
    jacobian = np.empty((3, model.nv))
    center = data.body("wheel_left").xpos
    mujoco.mj_jac(model, data, jacobian, None, center, model.body("wheel_left").id)
    axle_velocity = jacobian @ data.qvel
    root.qvel[0] += axle_speed_m_s - axle_velocity[0]
    root.qvel[2] -= axle_velocity[2]

    for side in ("left", "right"):
        name = f"wheel_{side}"
        bottom = data.body(name).xpos.copy()
        bottom[2] -= model.geom(f"{name}_geom").size[0]
        mujoco.mj_jac(model, data, jacobian, None, bottom, model.body(name).id)
        dof = model.joint(name).dofadr.item()
        data.joint(name).qvel[0] -= (jacobian[0] @ data.qvel) / jacobian[0, dof]


def validate_rolling_state(env, x_m, axle_speed_m_s, pitch_rate_rad_s):
    """Fail if either wheel fails contact, load or no-slip requirements."""
    m, d = env.model, env.data
    left, right, torso, leg = env._classified_contacts()
    floor = m.geom("floor").id
    wheels = {m.geom(f"wheel_{side}_geom").id for side in ("left", "right")}
    distances = [contact.dist for contact in d.contact]
    if (not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all()
            or not np.isfinite([left, right, *distances]).all()
            or min(left, right) < 3.924 or max(left, right) > 120
            or not distances or min(distances) < -0.002 or torso or leg
            or env._joint_violations()
            or any(floor not in c.geom or not wheels.intersection(c.geom) for c in d.contact)):
        raise ValueError(f"Invalid rolling support for x={x_m}, vx={axle_speed_m_s}")
    np.testing.assert_allclose(d.joint("root").qpos[0], x_m, atol=1e-12)
    np.testing.assert_allclose(d.joint("root").qvel[4], pitch_rate_rad_s, atol=1e-12)
    jacobian = np.empty((3, m.nv))
    for side in ("left", "right"):
        name = f"wheel_{side}"
        body = m.body(name).id
        point = d.body(name).xpos.copy()
        mujoco.mj_jac(m, d, jacobian, None, point, body)
        np.testing.assert_allclose(jacobian @ d.qvel, [axle_speed_m_s, 0, 0], atol=1e-10)
        point[2] -= m.geom(f"{name}_geom").size[0]
        mujoco.mj_jac(m, d, jacobian, None, point, body)
        np.testing.assert_allclose(jacobian @ d.qvel, 0, atol=1e-10)
    return min(left, right), max(left, right), min(distances)


def validate_training_support(env):
    """Cover every discrete combination at the pitch and pitch-rate endpoints."""
    checked = []
    for x_m, speed, pitch, rate in product(
        POSITIONS_M, AXLE_SPEEDS_M_S, (-3., 0., 3.),
        (-PITCH_RATE_LIMIT_RAD_S, 0., PITCH_RATE_LIMIT_RAD_S),
    ):
        env.reset(options={"init_pitch_rad": np.radians(pitch)})
        apply_rolling_state(env.model, env.data, x_m, speed, rate)
        mujoco.mj_forward(env.model, env.data)
        checked.append(validate_rolling_state(env, x_m, speed, rate))
    minima, maxima, distances = zip(*checked)
    return {"states_checked": len(checked), "min_load_N": min(minima),
            "max_load_N": max(maxima), "min_contact_distance_m": min(distances)}


# The position factor translates the historical pitched pose. Staying within
# ±60 mm keeps even the largest pitched training offsets inside the X cap.
POSITION_OFFSETS_M = tuple(index * 0.02 for index in range(-3, 4))
FACTORIAL_RESETS = {
    "position_only_v1": (True, False),
    "velocity_only_v1": (False, True),
    "factorized_position_velocity_v1": (True, True),
}
RESET_DISTRIBUTIONS += tuple(FACTORIAL_RESETS)


def factorial_generators(seed):
    return tuple(np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2))


def sample_factorial_reset(profile, generators):
    position_enabled, speed_enabled = FACTORIAL_RESETS[profile]
    position_rng, speed_rng = generators
    offset = float(position_rng.choice(POSITION_OFFSETS_M)) if position_enabled else 0.0
    speed = float(speed_rng.choice(AXLE_SPEEDS_M_S)) if speed_enabled else 0.0
    return offset, speed
