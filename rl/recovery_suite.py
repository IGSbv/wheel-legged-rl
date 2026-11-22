"""Evaluation-only loader for the independent Stage 4 rolling states."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from rl.independent_test import validate_suite
from rl.reset_distribution import POSITIONS_M, AXLE_SPEEDS_M_S, validate_rolling_state

PATH = Path(__file__).with_name("configs") / "stage4_recovery_v1.json"
VERSION = "stage4-recovery-v1"
FINGERPRINT = "a00fb57b5b4b7f3fcf86676a84aea5b939e79b679daeaa6daccc50708cac455f"


def fingerprint(states):
    return hashlib.sha256(json.dumps(states, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_recovery_suite():
    bundle = json.loads(PATH.read_text())
    if (bundle["version"] != VERSION or bundle["sha256"] != FINGERPRINT
            or fingerprint(bundle["states"]) != FINGERPRINT):
        raise ValueError("Stage 4 recovery suite fingerprint mismatch")
    return bundle


def validate_recovery_suite(env, bundle):
    states = bundle["states"]
    if len(states) != 72 or len({row["condition"]["name"] for row in states}) != len(states):
        raise ValueError("Stage 4 recovery suite must contain 72 named distinct states")
    report = validate_suite(env, bundle)
    counts = {"inward": 0, "outward": 0}
    for row in states:
        condition = row["condition"]
        x_m, speed = row["torso_x_m"], row["axle_speed_m_s"]
        if x_m in POSITIONS_M or speed in AXLE_SPEEDS_M_S or not x_m * speed:
            raise ValueError(f"Overlapping or unclassified reset: {condition['name']}")
        direction = "outward" if x_m * speed > 0 else "inward"
        if row["direction"] != direction:
            raise ValueError(f"Incorrect direction: {condition['name']}")
        counts[direction] += 1
        env.reset(seed=condition["seed"], options={"init_pitch_rad": np.radians(condition["init_pitch_deg"])})
        env.data.qpos[:], env.data.qvel[:] = row["qpos"], row["qvel"]
        mujoco.mj_forward(env.model, env.data)
        np.testing.assert_allclose(env._pitch(), np.radians(condition["init_pitch_deg"]), atol=1e-12)
        validate_rolling_state(env, x_m, speed, condition["init_pitch_rate_rad_s"])
    if counts != {"inward": 36, "outward": 36}:
        raise ValueError("The independent recovery suite is unbalanced")
    return {**report, **counts}
