"""Frozen Stage 5 factorial protocol and initial-state recording."""

import json

import gymnasium as gym

from rl.reset_distribution import ORIGINAL_RESET
from rl.stage4 import (
    ACTUAL, BASE_CONFIG_SHA256, CONFIG, MODEL_SHA1, REQUESTED, REQUIRED_CHECKPOINTS,
    ROLLOUT_SIZE, ROOT, SELECTION_SHA1, UPDATES,
    frozen_training_config as stage4_config, stage4_config_hash as config_hash,
    verify_training_config as verify_stage4_config,
)

ARMS = {
    "pitch_only_control": ORIGINAL_RESET,
    "position_only_reset": "position_only_v1",
    "velocity_only_reset": "velocity_only_v1",
    "position_velocity_reset": "factorized_position_velocity_v1",
}
SEEDS = tuple(range(55, 60))
JOBS = tuple((arm, seed) for seed in SEEDS for arm in ARMS)
SMOKE_JOB = ("position_velocity_reset", 109)
PROTOCOL = "stage5"
SMOKE_PROTOCOL = "stage5-smoke"
CHECKPOINT_BASE = ROOT / "runs/stage5_models"
SMOKE_BASE = ROOT / "runs/stage5_smoke_models"


def frozen_training_config(arm):
    cfg = stage4_config("original_reset_control")
    cfg["env"]["reset_distribution"] = ARMS[arm]
    return cfg


def verify_training_config(arm, seed, requested, cfg, protocol):
    smoke = protocol == SMOKE_PROTOCOL
    approved = (SMOKE_JOB,) if smoke else JOBS
    if ((arm, seed) not in approved or requested != (ROLLOUT_SIZE if smoke else REQUESTED)
            or cfg != frozen_training_config(arm)):
        raise ValueError(f"Invalid {protocol} frozen job for {arm} seed {seed}")
    verify_stage4_config("original_reset_control", 50, REQUESTED, stage4_config("original_reset_control"))
    return {"reset_distribution": ARMS[arm], "stage5_config_sha256": config_hash(cfg),
            "reset_protocol": protocol}


def reset_category(offset, speed):
    if offset and speed:
        return "position_and_velocity"
    if offset:
        return "position_only"
    return "velocity_only" if speed else "nominal"


class InitialStateRecorder(gym.Wrapper):
    """Record every training episode start, outside the physics reset API."""

    def __init__(self, env, log):
        super().__init__(env)
        self.log = log
        self.index = 0
        with log.open("x"):
            pass

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        offset = info.get("init_position_offset_m", 0.0)
        speed = info.get("init_axle_speed_m_s", 0.0)
        row = {
            "reset_index": self.index, "seed": kwargs.get("seed"), "category": reset_category(offset, speed),
            "pitch_rad": info["init_pitch_rad"], "position_offset_m": offset, "axle_speed_m_s": speed,
            "qpos": self.unwrapped.data.qpos.tolist(), "qvel": self.unwrapped.data.qvel.tolist(),
        }
        with self.log.open("a") as stream:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        self.index += 1
        return obs, info
