"""Frozen Stage 6 residual pilot configuration and training telemetry."""

import gzip
import json

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from rl.stage4 import (
    BASE_CONFIG_SHA256, CONFIG, MODEL_SHA1, ROOT, ROLLOUT_SIZE, SELECTION_SHA1,
    REQUESTED as STAGE4_REQUESTED, frozen_training_config as stage4_config,
    stage4_config_hash as config_hash, verify_training_config as verify_stage4,
)
from rl.stage5 import ARMS as RESET_ARMS, frozen_training_config as stage5_config

ARMS = {"R1": 0.5, "R2": 2.0}
SEEDS = (60, 61, 62)
JOBS = tuple((arm, seed) for seed in SEEDS for arm in ARMS)
REQUESTED = 50_000
UPDATES = 13
ACTUAL = UPDATES * ROLLOUT_SIZE
RESET_PROFILE = RESET_ARMS["position_velocity_reset"]
ACTION_MAPPING = "lqr_residual_v1"
PROTOCOL, SMOKE_PROTOCOL = "stage6", "stage6-smoke"
SMOKE_JOB = ("R2", 110)
CHECKPOINT_BASE = ROOT / "runs/stage6_models"
SMOKE_BASE = ROOT / "runs/stage6_smoke_models"


def frozen_training_config(arm):
    cfg = stage5_config("position_velocity_reset")
    cfg["env"]["residual_limit_nm"] = ARMS[arm]
    return cfg


def verify_training_config(arm, seed, requested, cfg, protocol):
    smoke = protocol == SMOKE_PROTOCOL
    approved = (SMOKE_JOB,) if smoke else JOBS
    if (protocol not in (PROTOCOL, SMOKE_PROTOCOL) or (arm, seed) not in approved
            or requested != (ROLLOUT_SIZE if smoke else REQUESTED) or cfg != frozen_training_config(arm)
            or (REQUESTED + ROLLOUT_SIZE - 1) // ROLLOUT_SIZE != UPDATES):
        raise ValueError(f"Invalid frozen {protocol} job for {arm} seed {seed}")
    base = stage4_config("original_reset_control")
    verify_stage4("original_reset_control", 50, STAGE4_REQUESTED, base)
    return {"action_mapping": ACTION_MAPPING, "residual_limit_nm": ARMS[arm],
            "reset_distribution": RESET_PROFILE, "reset_protocol": protocol,
            "stage6_config_sha256": config_hash(cfg)}


def replay_limit(metadata, base):
    """Reconstruct a residual checkpoint's required action semantics."""
    extra = metadata["extra"]
    limit = extra.get("residual_limit_nm")
    arm = next((name for name, value in ARMS.items() if limit == value), None)
    if (arm is None or extra.get("action_mapping") != ACTION_MAPPING
            or extra.get("reset_protocol") not in (PROTOCOL, SMOKE_PROTOCOL)
            or extra.get("reset_distribution") != RESET_PROFILE
            or metadata["env_version"] != "v2" or metadata["obs_norm"] != "none"):
        raise ValueError("Invalid Stage 6 residual action metadata")
    cfg = {**base, "env": {**base["env"], "residual_limit_nm": limit, "reset_distribution": RESET_PROFILE}}
    if (cfg != frozen_training_config(arm) or extra.get("stage6_config_sha256") != config_hash(cfg)
            or metadata.get("reward_cfg") != cfg["reward"] or metadata.get("ppo_cfg") != cfg["ppo"]):
        raise ValueError("Stage 6 replay requires the matching frozen base configuration")
    return limit


def forced_zero(_obs):
    return np.zeros(1, dtype=np.float32)


class ResidualActionRecorder(BaseCallback):
    """Capture network actions before SB3 clipping and the measured wheel response."""

    def __init__(self, path):
        super().__init__()
        self.path = path
        self.rows = []
        with gzip.open(path, "xt"):
            pass

    def _on_step(self):
        infos = self.locals["infos"]
        actions = np.asarray(self.locals["actions"]).reshape(len(infos))
        clipped = np.asarray(self.locals["clipped_actions"]).reshape(len(infos))
        for index, (info, raw, bounded) in enumerate(zip(infos, actions, clipped)):
            ctrl = info["residual_control"]
            left = info["actuator_force_wheel_L"]
            right = info["actuator_force_wheel_R"]
            self.rows.append({
                "transition": self.num_timesteps - len(infos) + index + 1, "env": index,
                "network_action": float(raw), "bounded_action": float(bounded),
                "residual_was_clipped": bool(raw != bounded), **ctrl,
                "left_nm": left, "right_nm": right,
                "actuator_saturated": max(abs(left), abs(right)) >= 7.999,
            })
        return True

    def _on_rollout_end(self):
        with gzip.open(self.path, "at", compresslevel=3) as stream:
            for row in self.rows:
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        for key in ("lqr_nm", "residual_nm", "command_nm"):
            self.logger.record(f"residual/{key}_rms", float(np.sqrt(np.mean([r[key]**2 for r in self.rows]))))
        self.logger.record("residual/total_clip_frac", float(np.mean([r["total_was_clipped"] for r in self.rows])))
        self.rows.clear()
