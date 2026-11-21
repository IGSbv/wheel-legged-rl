"""Frozen Stage 2 reset states. Only the comparative evaluator imports this."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from rl.heldout_suite import HeldoutState

SUITE_PATH = Path(__file__).with_name("configs") / "stage2_test_v1.json"


def load_suite():
    bundle = json.loads(SUITE_PATH.read_text())
    encoded = json.dumps(bundle["states"], sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != bundle["sha256"]:
        raise ValueError("Independent state fingerprint mismatch")
    return bundle


def validate_suite(env, bundle):
    """Validate collision geometry and support before any policy is queried."""
    distinct = set()
    support = []
    min_distance = 0.0
    for row in bundle["states"]:
        state = HeldoutState(**row["condition"])
        env.reset(seed=state.seed)
        env.data.qpos[:] = row["qpos"]
        env.data.qvel[:] = row["qvel"]
        mujoco.mj_forward(env.model, env.data)
        left, right, torso, leg = env._classified_contacts()
        distance = min((c.dist for c in env.data.contact), default=0.0)
        if (not np.isfinite(env.data.qpos).all() or not np.isfinite(env.data.qvel).all()
                or not np.isfinite([left, right, distance]).all()
                or min(left, right) < 3.924 or torso or leg or distance < -0.002
                or env._joint_violations() or abs(env.data.qpos[0]) >= 0.1):
            raise ValueError(f"Invalid initial state {state.name}")
        distinct.add((tuple(row["qpos"]), tuple(row["qvel"])))
        support.extend([left, right])
        min_distance = min(min_distance, distance)
    if len(distinct) != len(bundle["states"]) or len(distinct) < 30:
        raise ValueError("Independent suite requires at least 30 unique states")
    return {"min_load_N": min(support), "max_load_N": max(support),
            "min_contact_distance_m": min_distance}
