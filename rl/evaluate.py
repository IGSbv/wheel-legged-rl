"""Milestone 2.2A.3 public evaluator.

Changes:
  * Checkpoint metadata is AUTHORITATIVE for env_version, obs_norm,
    reward_cfg. The evaluator builds its env from that metadata, NOT
    from CLI/YAML. CLI/YAML overrides are REJECTED when they would
    conflict with recorded metadata; a separate --counterfactual flag
    exists for cross-reward research evaluation.
  * The --legacy-v1 pathway explicitly adapts the 5-state v1 suite
    into the shared HeldoutState type so it flows through
    run_heldout_episode unchanged.
  * The evaluator validates the recorded heldout_suite_fingerprint
    against what is actually being run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import numpy as np
import yaml

os.environ.setdefault("MUJOCO_GL", "disable")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import mujoco
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

from controllers.balance_controller import BalanceGains
from rl.envs import WheelLeggedBalanceEnv, EnvConfig
from rl.policies import LQRPolicy
from rl.rewards import RewardConfig, TerminationConfig
from rl.normalization import apply_fixed_engineering
from rl.success_criteria import (
    evaluate_episode, EXPECTED_HORIZON_STEPS,
    VERDICT_SUCCESS, VERDICT_FAILURE, VERDICT_INVALID,
)
from rl.heldout_suite import (
    heldout_v2_states, heldout_v1_as_states, HELDOUT_SUITE_V2_FINGERPRINT,
)
from rl.heldout_rollout import run_heldout_episode, RolloutDataCorruptError
from rl.checkpoint_metadata import (
    enforce_pairing, read_metadata, CheckpointPairingError,
    resolve_vec_normalize_path,
)


WEIGHT_N = 8.0 * 9.81


class FaithfulReplayViolation(RuntimeError):
    """CLI / YAML specifies a value that conflicts with the checkpoint's
    recorded metadata, and --counterfactual was not supplied."""


# ---------------------------------------------------------------------------
# ObservationPreprocessor
# ---------------------------------------------------------------------------
class ObservationPreprocessor:
    def __init__(self, mode: str, vec_normalize_path: Optional[Path] = None):
        self.mode = mode
        self.vec_normalize_path = vec_normalize_path
        self._vec_normalizer = None
        if mode == "none" or mode == "fixed_engineering":
            return
        if mode == "vec_normalize":
            if vec_normalize_path is None or not Path(vec_normalize_path).exists():
                raise FileNotFoundError(
                    f"obs_norm=vec_normalize requires a loadable vec_normalize artifact; "
                    f"got {vec_normalize_path!r}"
                )
            def _dummy(): return WheelLeggedBalanceEnv()
            self._vec_normalizer = VecNormalize.load(str(vec_normalize_path), DummyVecEnv([_dummy]))
            self._vec_normalizer.training = False
            self._vec_normalizer.norm_reward = False
            return
        raise ValueError(f"unknown obs_norm mode: {mode!r}")

    def __call__(self, obs):
        if self.mode == "none":
            return obs.astype(np.float32, copy=False)
        if self.mode == "fixed_engineering":
            return apply_fixed_engineering(obs)
        batched = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        return self._vec_normalizer.normalize_obs(batched)[0].astype(np.float32)


# ---------------------------------------------------------------------------
# Faithful-replay config resolution
# ---------------------------------------------------------------------------
def _resolve_replay_config(args, cfg_yaml: dict) -> dict:
    """Return the AUTHORITATIVE evaluation config.

    Precedence:
      1. If a model is given, its metadata (.meta.json) wins.
      2. The YAML config is used for fields not stored in metadata
         (termination thresholds, control_hz, termination gates).
      3. CLI flags (--obs-norm, --env-version) MUST match metadata
         when both are present. A mismatch raises FaithfulReplayViolation
         unless --counterfactual is passed.

    The resolved config is the single source of truth downstream.
    """
    resolved = {
        "env_version": None,
        "obs_norm": None,
        "vec_normalize_path": None,
        "reward_cfg": None,
        "control_hz": float(cfg_yaml["env"]["control_hz"]),
        "max_episode_steps": int(cfg_yaml["env"]["max_episode_steps"]),
        "perturbation_pitch_deg": float(cfg_yaml["env"]["perturbation_pitch_deg"]),
        "termination": dict(cfg_yaml["termination"]),
        "eval_seed": int(cfg_yaml["eval"]["seed_eval"]),
        "from_metadata": False,
        "heldout_suite_fingerprint": None,
    }

    if args.model:
        md = enforce_pairing(Path(args.model),
                             cli_obs_norm=args.obs_norm,
                             cli_env_version=args.env_version,
                             legacy_v1_ok=args.legacy_v1)
        resolved["env_version"] = md["env_version"]
        resolved["obs_norm"] = md["obs_norm"]
        # Relative vec_normalize_path in metadata is resolved against the
        # checkpoint's actual on-disk location so a moved best/ bundle
        # still works.
        resolved["vec_normalize_path"] = resolve_vec_normalize_path(Path(args.model), md)
        resolved["reward_cfg"] = dict(md.get("reward_cfg", {}))
        resolved["heldout_suite_fingerprint"] = md.get("heldout_suite_fingerprint", "")
        resolved["from_metadata"] = True
        extra = md.get("extra", {})
        if (extra.get("reset_protocol") in ("stage7", "stage7-smoke")
                or "opposition_mode" in resolved["reward_cfg"]
                or set(extra).intersection({"stage7_config_sha256", "opposition_spec_sha256", "opposition_mode"})):
            from rl.stage7 import replay_settings
            try:
                resolved.update(replay_settings(md, cfg_yaml))
            except ValueError as error:
                raise FaithfulReplayViolation(str(error)) from error
        elif (extra.get("reset_protocol") in ("stage6", "stage6-smoke")
                or set(extra).intersection({"action_mapping", "residual_limit_nm", "stage6_config_sha256"})):
            from rl.stage6 import replay_limit
            try:
                resolved["residual_limit_nm"] = replay_limit(md, cfg_yaml)
            except ValueError as error:
                raise FaithfulReplayViolation(str(error)) from error

        # Counterfactual gate: reject reward-config overrides unless explicit.
        if not args.counterfactual:
            # Any explicit flag that would differ from the recorded reward
            # config would be a silent replay violation.
            yaml_reward = cfg_yaml.get("reward", {})
            diffs = []
            for key in ("position_loss", "terminal_mode"):
                if key in yaml_reward and key in resolved["reward_cfg"]:
                    if yaml_reward[key] != resolved["reward_cfg"][key]:
                        diffs.append(f"{key}:yaml={yaml_reward[key]!r}!=meta={resolved['reward_cfg'][key]!r}")
            if diffs:
                raise FaithfulReplayViolation(
                    "YAML reward config conflicts with checkpoint metadata: "
                    + ", ".join(diffs)
                    + ". Pass --counterfactual to intentionally evaluate the "
                    "policy under a DIFFERENT reward (research only; this is NOT a "
                    "faithful checkpoint replay)."
                )
    else:
        resolved["env_version"] = args.env_version or cfg_yaml["env"].get("version", "v2")
        resolved["obs_norm"] = args.obs_norm or cfg_yaml["env"].get("obs_norm", "none")
        resolved["reward_cfg"] = dict(cfg_yaml.get("reward", {}))

    # Validate held-out suite fingerprint if metadata recorded one.
    if resolved["heldout_suite_fingerprint"] and not args.legacy_v1:
        if resolved["heldout_suite_fingerprint"] != HELDOUT_SUITE_V2_FINGERPRINT:
            raise FaithfulReplayViolation(
                f"checkpoint heldout_suite_fingerprint "
                f"{resolved['heldout_suite_fingerprint'][:12]} does not match current "
                f"v2 suite {HELDOUT_SUITE_V2_FINGERPRINT[:12]}"
            )
    return resolved


def _build_env_from_resolved(resolved: dict) -> WheelLeggedBalanceEnv:
    rc = resolved["reward_cfg"]
    tc = resolved["termination"]
    env_cfg = EnvConfig(
        control_hz=resolved["control_hz"],
        max_episode_steps=resolved["max_episode_steps"],
        perturbation_pitch_rad=np.radians(resolved["perturbation_pitch_deg"]),
        seed=resolved["eval_seed"],
        version=resolved["env_version"],
        residual_limit_nm=resolved.get("residual_limit_nm"),
        opposition_mode=resolved.get("opposition_mode", "original"),
    )
    reward_cfg = RewardConfig(**{k: v for k, v in rc.items()
                                 if k in RewardConfig.__dataclass_fields__})
    term_cfg = TerminationConfig(
        tilt_fall_rad=np.radians(float(tc["tilt_fall_deg"])),
        body_support_terminates=bool(tc["body_support_terminates"]),
        joint_margin=float(tc["joint_margin_rad"]),
        both_wheels_off_cycles=int(tc["both_wheels_off_cycles"]),
    )
    return WheelLeggedBalanceEnv(env_cfg=env_cfg, reward_cfg=reward_cfg, term_cfg=term_cfg)


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------
def evaluate(args):
    with open(args.config, "r") as f:
        cfg_yaml = yaml.safe_load(f)

    resolved = _resolve_replay_config(args, cfg_yaml)
    print(f"[evaluate] resolved config: env_version={resolved['env_version']}  "
          f"obs_norm={resolved['obs_norm']}  "
          f"source={'checkpoint-meta' if resolved['from_metadata'] else 'YAML/CLI'}  "
          f"counterfactual={args.counterfactual}")

    env = _build_env_from_resolved(resolved)
    states = heldout_v1_as_states() if args.legacy_v1 else heldout_v2_states()

    # LQR baseline.
    lqr = LQRPolicy(gains=BalanceGains())
    lqr_preprocessor = ObservationPreprocessor("none")
    def lqr_policy(obs):
        if env.env_cfg.residual_limit_nm is not None:
            return np.zeros(1, dtype=np.float32)
        return np.asarray(lqr.predict(lqr_preprocessor(obs)), dtype=np.float32)

    # PPO (if provided).
    model = None; ppo_preprocessor = None; md = None
    if args.model:
        model_path = Path(args.model)
        model = PPO.load(str(model_path), device="cpu")
        md = read_metadata(model_path)
        ppo_preprocessor = ObservationPreprocessor(
            resolved["obs_norm"],
            vec_normalize_path=resolved["vec_normalize_path"],
        )
        def ppo_policy(obs):
            a, _ = model.predict(ppo_preprocessor(obs), deterministic=True)
            return np.asarray(a, dtype=np.float32)
        policies = {"LQR": lqr_policy, "PPO": ppo_policy}
    else:
        policies = {"LQR": lqr_policy}

    results: dict = {k: [] for k in policies}
    for state in states:
        for name, pfn in policies.items():
            try:
                roll = run_heldout_episode(env, state, pfn)
            except RolloutDataCorruptError as e:
                results[name].append({
                    "state": asdict(state), "passed": False,
                    "verdict": VERDICT_INVALID,
                    "reasons": [f"rollout_data_corrupt({e})"],
                    "n_steps": 0, "terminated": False, "truncated": False,
                })
                continue
            res = evaluate_episode(roll.trace)
            results[name].append({
                "state": asdict(state), "passed": res.passed,
                "verdict": res.verdict, "reasons": res.reasons,
                "n_steps": roll.n_steps, "terminated": roll.terminated,
                "truncated": roll.truncated,
                "total_reward": roll.total_env_reward,
                "peak_x_m": roll.peak_x_m,
                "rms_pitch_window_deg": roll.rms_pitch_window_deg,
                "rms_actuator_force_Nm": roll.rms_actuator_force_Nm,
            })

    print("\n" + "=" * 110)
    print(f"Milestone 2.2A.3 public evaluator  env={resolved['env_version']}  "
          f"suite={'v1 LEGACY' if args.legacy_v1 else 'v2'}  "
          f"fingerprint={HELDOUT_SUITE_V2_FINGERPRINT[:12]}")
    print("=" * 110)
    for pname, lst in results.items():
        if not lst: continue
        n = len(lst)
        passes = sum(1 for e in lst if e["passed"])
        invalids = sum(1 for e in lst if e["verdict"] == VERDICT_INVALID)
        print(f"\n[{pname}]  ({n} episodes)")
        print(f"  VALID_SUCCESS    = {passes}/{n}")
        print(f"  VALID_FAILURE    = {sum(1 for e in lst if e['verdict'] == VERDICT_FAILURE)}/{n}")
        print(f"  INVALID_EVIDENCE = {invalids}/{n}")

    out_path = Path(args.out) if args.out else (REPO / "runs" / "evaluation_summary_v2_2a_3.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "config_path": args.config,
            "model_path": args.model,
            "metadata": md,
            "resolved_config": {k: str(v) if isinstance(v, Path) else v
                                for k, v in resolved.items()},
            "heldout_fingerprint": HELDOUT_SUITE_V2_FINGERPRINT,
            "counterfactual": bool(args.counterfactual),
            "legacy_v1": bool(args.legacy_v1),
            "results": results,
        }, f, indent=2, default=str)
    print(f"\nFull results: {out_path}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--lqr-only", action="store_true")
    ap.add_argument("--config", default=str(REPO / "rl" / "configs" / "ppo_balance.yaml"))
    ap.add_argument("--obs-norm", type=str, default=None,
                    choices=["none", "fixed_engineering", "vec_normalize"])
    ap.add_argument("--env-version", type=str, default=None, choices=["v1", "v2"])
    ap.add_argument("--legacy-v1", action="store_true",
                    help="Evaluate on the legacy v1 5-state suite.")
    ap.add_argument("--counterfactual", action="store_true",
                    help="Intentionally use a DIFFERENT reward from the one recorded in "
                         "checkpoint metadata. Research-only; does NOT constitute "
                         "faithful replay and must NOT be used for production selection.")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    if args.lqr_only:
        args.model = None
    evaluate(args)


if __name__ == "__main__":
    main()
