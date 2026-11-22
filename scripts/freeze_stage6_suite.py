"""Freeze 16 nominal plus 64 paired directional recovery states."""

import json
from itertools import product

import mujoco
import numpy as np

from rl.envs import WheelLeggedBalanceEnv
from rl.reset_distribution import apply_rolling_state
from rl.stage6_suite import PATH, VERSION, fingerprint, validate_recovery_suite


def configurations():
    for pitch, sign, speed in product((-1.8, -.6, .6, 1.8), (-1, 1), (0., .035)):
        yield "nominal", pitch, sign*.012, -sign*speed
    for group, positions, speeds, pitch_abs in (
        ("moderate", (.034, .062), (.13, .195), 2.2), ("stress", (.075, .088), (.255, .305), 4.9),
    ):
        for x, v, sign, direction, pitch_sign in product(positions, speeds, (-1, 1), (-1, 1), (-1, 1)):
            yield group, pitch_sign*pitch_abs, sign*x, sign*direction*v


def make_states(env):
    for i, (group, pitch, x, speed) in enumerate(configurations()):
        seed = 600_000+i
        env.reset(seed=seed, options={"init_pitch_rad": np.radians(pitch)})
        apply_rolling_state(env.model, env.data, x, speed, 0.)
        mujoco.mj_forward(env.model, env.data)
        yield {
            "group": group, "direction": ("outward" if x*speed > 0 else "inward") if speed else None,
            "condition": {"name": f"{group}_{i:02d}", "seed": seed, "init_pitch_deg": pitch,
                          "init_pitch_rate_rad_s": 0., "init_x_offset_m": 0.},
            "torso_x_m": x, "axle_speed_m_s": speed,
            "qpos": env.data.qpos.tolist(), "qvel": env.data.qvel.tolist(),
        }


def main():
    env = WheelLeggedBalanceEnv()
    states = list(make_states(env))
    sha = fingerprint(states)
    suite = {"version": VERSION, "sha256": sha, "states": states}
    print(validate_recovery_suite(env, suite))
    with PATH.open("x") as output:
        json.dump(suite, output, indent=2, allow_nan=False)
        output.write("\n")
    print(sha)


if __name__ == "__main__":
    main()
