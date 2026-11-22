"""Write a new Stage 5 confirmation table and verify it before freezing."""

from itertools import product
import json

import mujoco
import numpy as np

from rl.confirmation_suite import PATH, VERSION, fingerprint, validate_confirmation_suite
from rl.envs import WheelLeggedBalanceEnv
from rl.reset_distribution import apply_rolling_state

STRATA = (
    ("moderate", (0.026, 0.049), (0.100, 0.175), 2.6),
    ("stress", (0.068, 0.092), (0.235, 0.315), 5.5),
)


def make_states(env):
    for stratum, (group, positions, speeds, pitch_abs) in enumerate(STRATA):
        for i, (x_abs, v_abs, x_sign, v_direction, pitch_sign) in enumerate(
            product(positions, speeds, (-1, 1), (-1, 1), (-1, 1))
        ):
            x_m, speed, pitch = x_sign * x_abs, x_sign * v_direction * v_abs, pitch_sign * pitch_abs
            seed = 500_000 + stratum * 32 + i
            env.reset(seed=seed, options={"init_pitch_rad": np.radians(pitch)})
            apply_rolling_state(env.model, env.data, x_m, speed, 0.0)
            mujoco.mj_forward(env.model, env.data)
            yield {
                "group": group, "direction": "outward" if v_direction > 0 else "inward",
                "condition": {"name": f"{group}_{i:02d}", "seed": seed, "init_pitch_deg": pitch,
                              "init_pitch_rate_rad_s": 0., "init_x_offset_m": 0.},
                "torso_x_m": x_m, "axle_speed_m_s": speed,
                "qpos": env.data.qpos.tolist(), "qvel": env.data.qvel.tolist(),
            }


def main():
    env = WheelLeggedBalanceEnv()
    states = list(make_states(env))
    sha = fingerprint(states)
    bundle = {"version": VERSION, "sha256": sha, "states": states}
    print(validate_confirmation_suite(env, bundle))
    with PATH.open("x") as output:
        json.dump(bundle, output, indent=2, allow_nan=False)
        output.write("\n")
    print(sha)


if __name__ == "__main__":
    main()
