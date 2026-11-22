"""Write the prospective Stage 4 recovery suite to an exclusive new path."""

from itertools import product
import json

import mujoco
import numpy as np

from rl.envs import WheelLeggedBalanceEnv
from rl.recovery_suite import PATH, VERSION, fingerprint, validate_recovery_suite
from rl.reset_distribution import apply_rolling_state


def make_states(env):
    # Cross interpolation and extrapolation in position, speed and pitch.
    axes = ((.03, .055, .085), (.11, .20, .29), (-1, 1), (-1, 1), (0, 1))
    for i, (position, speed, mirror, velocity_sign, disturbance) in enumerate(product(*axes)):
        x_m = mirror * position
        axle_speed = mirror * velocity_sign * speed
        pitch, rate = ((1.5, -.07), (-4.5, .23))[disturbance]
        pitch, rate = mirror * pitch, mirror * rate
        seed = 400_000 + i
        env.reset(seed=seed, options={"init_pitch_rad": np.radians(pitch)})
        apply_rolling_state(env.model, env.data, x_m, axle_speed, rate)
        mujoco.mj_forward(env.model, env.data)
        yield {
            "condition": {"name": f"recovery_{i:02d}", "seed": seed, "init_pitch_deg": pitch,
                          "init_pitch_rate_rad_s": rate, "init_x_offset_m": 0.},
            "direction": "outward" if velocity_sign > 0 else "inward",
            "torso_x_m": x_m, "axle_speed_m_s": axle_speed,
            "qpos": env.data.qpos.tolist(), "qvel": env.data.qvel.tolist(),
        }


def main():
    env = WheelLeggedBalanceEnv()
    states = list(make_states(env))
    suite = {"version": VERSION, "sha256": fingerprint(states), "states": states}
    print(validate_recovery_suite(env, suite))
    with PATH.open("x") as stream:
        json.dump(suite, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(suite["sha256"])


if __name__ == "__main__":
    main()
