"""Physical validation and fingerprinting for Stage 5 confirmation starts."""

from pathlib import Path

import mujoco
import numpy as np

from rl.independent_test import validate_suite
from rl.recovery_suite import fingerprint
from rl.reset_distribution import AXLE_SPEEDS_M_S, validate_rolling_state
from rl.robustness_test import load_suite as load_stage3
from rl.recovery_suite import load_recovery_suite
import json

PATH = Path(__file__).with_name("configs") / "stage5_confirmation_v1.json"
VERSION = "stage5-confirmation-v1"
FINGERPRINT = "695696edd4c767c3174c74ea73be74777a08e7f5a7f220dce83f02c920acbac8"


def load_confirmation_suite():
    bundle = json.loads(PATH.read_text())
    if (bundle["version"] != VERSION or bundle["sha256"] != FINGERPRINT
            or fingerprint(bundle["states"]) != FINGERPRINT):
        raise ValueError("Stage 5 confirmation suite fingerprint mismatch")
    return bundle


def validate_hard_joint_limits(env):
    for side in ("left", "right"):
        for joint in ("hip_pitch", "knee_pitch"):
            name = f"{joint}_{side}"
            low, high = env.model.joint(name).range
            position = env.data.joint(name).qpos.item()
            if not low <= position <= high:
                raise ValueError(f"Initial {name} exceeds exact joint limits")


def validate_confirmation_suite(env, bundle):
    rows = bundle["states"]
    if len(rows) != 64 or len({row["condition"]["name"] for row in rows}) != len(rows):
        raise ValueError("Stage 5 confirmation requires 64 named distinct starts")
    diagnostics = validate_suite(env, bundle)
    historical = {tuple(row["qpos"]) + tuple(row["qvel"])
                  for suite in (load_stage3(), load_recovery_suite()) for row in suite["states"]}
    counts = {(group, direction): 0 for group in ("moderate", "stress")
              for direction in ("inward", "outward")}
    for row in rows:
        condition = row["condition"]
        x_m, speed = row["torso_x_m"], row["axle_speed_m_s"]
        direction = "outward" if x_m * speed > 0 else "inward"
        if (tuple(row["qpos"]) + tuple(row["qvel"]) in historical or speed in AXLE_SPEEDS_M_S
                or not x_m * speed or direction != row["direction"]):
            raise ValueError(f"Overlap or direction mismatch: {condition['name']}")
        counts[row["group"], direction] += 1
        env.reset(seed=condition["seed"], options={"init_pitch_rad": np.radians(condition["init_pitch_deg"])})
        env.data.qpos[:], env.data.qvel[:] = row["qpos"], row["qvel"]
        mujoco.mj_forward(env.model, env.data)
        validate_hard_joint_limits(env)
        np.testing.assert_allclose(env._pitch(), np.radians(condition["init_pitch_deg"]), atol=1e-12)
        validate_rolling_state(env, x_m, speed, 0.0)
    if set(counts.values()) != {16}:
        raise ValueError(f"Confirmation suite is unbalanced: {counts}")
    return {**diagnostics, **{f"{group}_{d}": count for (group, d), count in counts.items()}}
