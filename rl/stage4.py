"""Frozen Milestone 2.2B Stage 4 training protocol."""

import hashlib
import json
from pathlib import Path

import yaml

from rl.heldout_suite import HELDOUT_SUITE_V2_FINGERPRINT
from rl.provenance import mjcf_hash
from rl.reset_distribution import ORIGINAL_RESET, RECOVERY_RESET

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "rl/configs/ppo_balance.yaml"
BASE_CONFIG_SHA256 = "a84a064863d4426881a433f66525344493317376960a455553f9a94b567ee06a"
MODEL_SHA1 = "d02d7cb752932885ad48cf8edb38c6b4ddd80252"
SELECTION_SHA1 = "422e236993ee4f59d888e3f02414619d5bc37899"
ARMS = {"original_reset_control": ORIGINAL_RESET, "position_velocity_reset": RECOVERY_RESET}
SEEDS = tuple(range(50, 55))
REQUESTED = 150_000
ROLLOUT_SIZE = 4_096
UPDATES = 37
ACTUAL = UPDATES * ROLLOUT_SIZE
REQUIRED_CHECKPOINTS = (13, UPDATES)
JOBS = tuple((arm, seed) for seed in SEEDS for arm in ARMS)


def frozen_training_config(arm):
    base = CONFIG.read_bytes()
    if hashlib.sha256(base).hexdigest() != BASE_CONFIG_SHA256:
        raise RuntimeError("Stage 4 base PPO configuration changed")
    cfg = yaml.safe_load(base)
    cfg["env"]["reset_distribution"] = ARMS[arm]
    return cfg


def stage4_config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_training_config(arm, seed, requested, cfg):
    if (arm, seed) not in JOBS or requested != REQUESTED or cfg != frozen_training_config(arm):
        raise ValueError(f"Invalid frozen Stage 4 training configuration for {arm}, seed {seed}")
    if mjcf_hash() != MODEL_SHA1 or HELDOUT_SUITE_V2_FINGERPRINT != SELECTION_SHA1:
        raise ValueError("Stage 4 model or selection suite changed")
    if (cfg["training"]["n_envs"] * cfg["ppo"]["n_steps"] != ROLLOUT_SIZE
            or (requested + ROLLOUT_SIZE - 1) // ROLLOUT_SIZE != UPDATES
            or tuple(cfg["training"]["checkpoint_updates"]) != REQUIRED_CHECKPOINTS
            or cfg["ppo"]["device"] != "cpu"):
        raise ValueError("Stage 4 optimizer budget or CPU setting changed")
