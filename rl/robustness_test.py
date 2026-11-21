"""Read and validate the frozen Stage 3 evaluation states."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from rl.independent_test import validate_suite

PATH = Path(__file__).with_name("configs") / "stage3_robustness_v1.json"
FINGERPRINT = "e961a96afe7b124750f866ba1da8978251da883d983ec8d20948245cb99dd2a4"


def load_suite():
    suite = json.loads(PATH.read_text())
    data = json.dumps(suite["states"], sort_keys=True, separators=(",", ":")).encode()
    if suite["sha256"] != FINGERPRINT or hashlib.sha256(data).hexdigest() != FINGERPRINT:
        raise ValueError("Stage 3 state fingerprint mismatch")
    return suite


def validate_robustness(env, suite):
    report = {}
    m, d = env.model, env.data
    jac = np.zeros((3, m.nv))
    for group in ("nominal", "stress"):
        rows = [row for row in suite["states"] if row["group"] == group]
        if len(rows) != 32:
            raise ValueError(f"Invalid state count for {group}")
        metrics = validate_suite(env, {"states": rows})
        floor = m.geom("floor").id
        wheels = {m.geom(f"wheel_{side}_geom").id for side in ("left", "right")}
        for row in rows:
            d.qpos[:], d.qvel[:] = row["qpos"], row["qvel"]
            mujoco.mj_forward(m, d)
            if any(floor not in c.geom or not wheels.intersection(c.geom) for c in d.contact):
                raise ValueError(f"Unintended contact in {row['condition']['name']}")
            for side in ("left", "right"):
                body = m.body(f"wheel_{side}").id
                pos = d.xpos[body].copy()
                mujoco.mj_jac(m, d, jac, None, pos, body)
                np.testing.assert_allclose((jac @ d.qvel)[[0, 2]],
                                           [row["axle_speed_m_s"], 0.], atol=1e-10)
                pos[2] -= m.geom(f"wheel_{side}_geom").size[0]
                mujoco.mj_jac(m, d, jac, None, pos, body)
                np.testing.assert_allclose(jac[0] @ d.qvel, row["initial_slip_m_s"], atol=1e-10)
        if metrics["max_load_N"] > 120:
            raise ValueError(f"Excessive initial wheel load in {group}")
        report[group] = metrics
    return report
