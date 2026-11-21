"""Generate Stage 3 robustness-v1 before any policy evaluation."""
import hashlib
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from rl.envs import WheelLeggedBalanceEnv

PATH = Path(__file__).resolve().parents[1] / "rl/configs/stage3_robustness_v1.json"
GROUPS = (
    ("nominal", (-4, -2, 2, 4), .035, .12, .12, 0.0),
    ("stress", (-6, -5, 5, 6), .065, .28, .26, .025),
)


def make_states(env):
    m, d = env.model, env.data
    jac = np.zeros((3, m.nv))
    for group, angles, position, rate, speed, slip in GROUPS:
        for i, (pitch, sx, sr, sv) in enumerate(itertools.product(angles, (-1, 1), (-1, 1), (-1, 1))):
            seed = 300000 + (32 if group == "stress" else 0) + i
            env.reset(seed=seed, options={"init_pitch_rad": np.radians(pitch)})
            d.qpos[0] = sx * position
            d.qvel[4] = sr * rate
            mujoco.mj_forward(m, d)

            # Translate the root so the wheel axle has the prescribed
            # longitudinal velocity and no initial vertical velocity.
            wheel = m.body("wheel_left").id
            center = d.xpos[wheel].copy()
            mujoco.mj_jac(m, d, jac, None, center, wheel)
            d.qvel[[0, 2]] += np.array([sv * speed, 0.]) - (jac @ d.qvel)[[0, 2]]
            for side in ("left", "right"):
                joint = m.joint(f"wheel_{side}")
                body = m.body(f"wheel_{side}").id
                bottom = d.xpos[body].copy()
                bottom[2] -= m.geom(f"wheel_{side}_geom").size[0]
                mujoco.mj_jac(m, d, jac, None, bottom, body)
                # Match rolling speed, with a small signed slip only in stress.
                dof = joint.dofadr.item()
                d.qvel[dof] += (sr * slip - jac[0] @ d.qvel) / jac[0, dof]

            yield {
                "group": group,
                "condition": {"name": f"{group}_{i:02d}", "seed": seed, "init_pitch_deg": pitch,
                              "init_pitch_rate_rad_s": sr * rate, "init_x_offset_m": 0.},
                "torso_x_m": sx * position, "axle_speed_m_s": sv * speed,
                "initial_slip_m_s": sr * slip, "qpos": d.qpos.tolist(), "qvel": d.qvel.tolist(),
            }


if __name__ == "__main__":
    states = list(make_states(WheelLeggedBalanceEnv()))
    sha = hashlib.sha256(json.dumps(states, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with PATH.open("x") as output:
        json.dump({"version": "stage3-robustness-v1", "sha256": sha, "states": states}, output, indent=2)
    print(sha)
