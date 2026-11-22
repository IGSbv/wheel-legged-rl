"""Stage 7 fixed configuration, release binding and observed reward telemetry."""

import re

import numpy as np

from rl.opposition import ORIGINAL, REGULARIZED, SPEC_SHA256, opposition
from rl.stage6 import (
    ACTION_MAPPING, ACTUAL, CONFIG, REQUESTED, RESET_PROFILE, ROLLOUT_SIZE, ROOT, UPDATES,
    ResidualActionRecorder, config_hash, frozen_training_config as stage6_config,
    verify_training_config as verify_stage6,
)

ARMS = {"R2_original_objective": ORIGINAL, "R2_opposition_regularized": REGULARIZED}
SEEDS = (63, 64, 65)
JOBS = tuple((arm, seed) for seed in SEEDS for arm in ARMS)
PROTOCOL, SMOKE_PROTOCOL = "stage7", "stage7-smoke"
SMOKE_JOB = ("R2_opposition_regularized", 111)
CHECKPOINT_BASE = ROOT / "runs/stage7_models"
SMOKE_BASE = ROOT / "runs/stage7_smoke_models"
LIMIT = 2.


def frozen_training_config(arm):
    cfg = stage6_config("R2")
    cfg["reward"]["opposition_mode"] = ARMS[arm]
    return cfg


def verify_training_config(arm, seed, requested, cfg, protocol):
    smoke = protocol == SMOKE_PROTOCOL
    approved = (SMOKE_JOB,) if smoke else JOBS
    if (protocol not in (PROTOCOL, SMOKE_PROTOCOL) or (arm, seed) not in approved
            or requested != (ROLLOUT_SIZE if smoke else REQUESTED) or cfg != frozen_training_config(arm)):
        raise ValueError(f"Invalid frozen {protocol} job for {arm} seed {seed}")
    verify_stage6("R2", 60, REQUESTED, stage6_config("R2"), "stage6")
    return {"action_mapping": ACTION_MAPPING, "residual_limit_nm": LIMIT,
            "reset_distribution": RESET_PROFILE, "reset_protocol": protocol,
            "opposition_mode": ARMS[arm], "opposition_spec_sha256": SPEC_SHA256,
            "stage7_config_sha256": config_hash(cfg)}


def authorize_training(arm, seed, requested, cfg, protocol, evidence):
    from rl.provenance import source_hash
    from rl.stage7_suite import FINGERPRINT
    from scripts.run_stage7 import check_parity, require_release

    metadata = verify_training_config(arm, seed, requested, cfg, protocol)
    if evidence is None:
        raise ValueError("Stage 7 training requires --stage7-evidence")
    digest = source_hash()
    proof = {"provenance": {"source_hash": digest}, "confirmation_sha256": FINGERPRINT}
    if protocol == SMOKE_PROTOCOL:
        check_parity(evidence, proof)
        return metadata, SMOKE_BASE / digest
    require_release(evidence, proof)
    return metadata, CHECKPOINT_BASE


def replay_settings(metadata, base):
    digest = metadata.get("model_sha1")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{40}",digest):
        raise ValueError("Stage 7 checkpoint requires a valid model SHA-1")
    extra = metadata.get("extra", {})
    mode = extra.get("opposition_mode")
    arm = next((arm for arm, value in ARMS.items() if value == mode), None)
    protocol = extra.get("reset_protocol")
    if arm is None or protocol not in (PROTOCOL, SMOKE_PROTOCOL):
        raise ValueError("Invalid Stage 7 reward metadata")
    cfg = frozen_training_config(arm)
    seed = metadata["training_seed"]
    required = verify_training_config(arm, seed, ROLLOUT_SIZE if protocol == SMOKE_PROTOCOL else REQUESTED,
                                      cfg, protocol)
    reward = dict(base["reward"])
    if reward.get("opposition_mode", mode) != mode:
        raise ValueError("Stage 7 reward mode mismatches YAML")
    reward["opposition_mode"] = mode
    resolved = {**base, "reward": reward, "env": {
        **base["env"], "residual_limit_nm": LIMIT, "reset_distribution": RESET_PROFILE}}
    if (resolved != cfg or any(extra.get(key) != val for key, val in required.items())
            or metadata["env_version"] != "v2" or metadata["obs_norm"] != "none"
            or metadata["reward_cfg"] != cfg["reward"] or metadata["ppo_cfg"] != cfg["ppo"]):
        raise ValueError("Stage 7 requires the matching frozen reward and residual metadata")
    return {"residual_limit_nm": LIMIT, "opposition_mode": mode}


def reward_fields(observed, baseline, correction, info, mode):
    pitch, rate, x, vx = map(float, observed[:4])
    gate, shadow = opposition(x, vx, pitch, rate, baseline, correction)
    values = info["reward_components"]
    penalty = -values.get("opposition", 0.)
    if penalty != (shadow if mode == REGULARIZED else 0.):
        raise ValueError("Observed opposition deduction disagrees with frozen reward")
    return {"pre_pitch_rad": pitch, "pre_pitch_rate": rate, "pre_x_m": x, "pre_vx_m_s": vx,
            "opposition_gate": gate, "shadow_penalty": shadow, "opposition_penalty": penalty,
            "reward_components": dict(values), "terminal_penalty": info["terminal_penalty"]}


class RewardRecorder(ResidualActionRecorder):
    def __init__(self, path, mode):
        super().__init__(path)
        self.mode = mode

    def _on_step(self):
        super()._on_step()
        infos = self.locals["infos"]
        obs = self.locals["obs_tensor"].detach().cpu().numpy()
        for row, observed, info in zip(self.rows[-len(infos):], obs, infos, strict=True):
            row.update(reward_fields(observed, row["lqr_nm"], row["residual_nm"], info, self.mode))
        return True

    def _on_rollout_end(self):
        self.logger.record("reward/opposition_mean", -float(np.mean([r["opposition_penalty"] for r in self.rows])))
        self.logger.record("residual/opposition_gate_frac", float(np.mean([r["opposition_gate"] for r in self.rows])))
        self.logger.record("residual/shadow_penalty_mean", float(np.mean([r["shadow_penalty"] for r in self.rows])))
        super()._on_rollout_end()
