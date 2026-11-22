"""Frozen Stage 6 evaluation starts and physical integrity checks."""

import json
from pathlib import Path

import mujoco
import numpy as np

from rl.confirmation_suite import load_confirmation_suite, validate_hard_joint_limits
from rl.independent_test import load_suite as load_stage2, validate_suite
from rl.recovery_suite import fingerprint, load_recovery_suite
from rl.reset_distribution import validate_rolling_state
from rl.robustness_test import load_suite as load_stage3

PATH = Path(__file__).with_name("configs") / "stage6_recovery_v1.json"
VERSION = "stage6-recovery-v1"
FINGERPRINT = "7ff6b9707965d04690ad48d1476ad9c83b79a30a327c5f6317984cf3ea29b6e2"


def load_suite():
    bundle = json.loads(PATH.read_text())
    if (bundle["version"] != VERSION or bundle["sha256"] != FINGERPRINT
            or fingerprint(bundle["states"]) != FINGERPRINT):
        raise ValueError("Stage 6 state fingerprint mismatch")
    return bundle


def validate_recovery_suite(env, bundle):
    rows = bundle["states"]
    if len(rows) != 80 or len({row["condition"]["name"] for row in rows}) != 80:
        raise ValueError("Stage 6 requires 80 named distinct starts")
    result = validate_suite(env, bundle)
    historical = {tuple(r["qpos"] + r["qvel"]) for loader in
                  (load_stage2, load_stage3, load_recovery_suite, load_confirmation_suite)
                  for r in loader()["states"]}
    counts = {key: 0 for key in ("nominal", "moderate_inward", "moderate_outward", "stress_inward", "stress_outward")}
    for row in rows:
        x, v = row["torso_x_m"], row["axle_speed_m_s"]
        group, state = row["group"], row["condition"]
        direction = ("outward" if x*v > 0 else "inward") if x*v else None
        if (direction != row["direction"] or tuple(row["qpos"] + row["qvel"]) in historical
                or (group != "nominal" and direction is None)):
            raise ValueError(f"Stage 6 direction or novelty check failed: {state['name']}")
        counts[group if group == "nominal" else f"{group}_{direction}"] += 1
        env.reset(seed=state["seed"], options={"init_pitch_rad": np.radians(state["init_pitch_deg"])})
        env.data.qpos[:], env.data.qvel[:] = row["qpos"], row["qvel"]
        mujoco.mj_forward(env.model, env.data)
        np.testing.assert_allclose(env._pitch(), np.radians(state["init_pitch_deg"]), atol=1e-12)
        validate_hard_joint_limits(env)
        validate_rolling_state(env, x, v, 0.)
    if set(counts.values()) != {16}:
        raise ValueError(f"Stage 6 strata are unbalanced: {counts}")
    return {**result, **counts}
