"""Milestone 2.2A.2 public evaluator.

Changes over Milestone 2.2A.1:

  * Uses the versioned 15-state held-out suite (rl.heldout_suite v2).
  * Consumes checkpoint metadata (.meta.json sidecar); refuses to load a
    checkpoint whose recorded (env_version, obs_norm) differ from the CLI
    request. `--legacy-v1` opens the historical v1 pathway.
  * VecNormalize bytes are hash-verified (not merely "file exists") before
    loading.
  * Produces a public evaluation report with the full held-out-suite v2
    fingerprint pinned.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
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
from rl.success_criteria import evaluate_episode, EXPECTED_HORIZON_STEPS
from rl.heldout_suite import (
    heldout_v2_states, HELDOUT_SUITE_V2_FINGERPRINT, heldout_v1_states,
)
from rl.heldout_rollout import run_heldout_episode
from rl.checkpoint_metadata import (
    enforce_pairing, read_metadata, CheckpointPairingError,
)


WEIGHT_N = 8.0 * 9.81


# ---------------------------------------------------------------------------
# Observation preprocessing (M2.2A.1 impl, extended with meta-driven loading)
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

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.mode == "none":
            return obs.astype(np.float32, copy=False)
        if self.mode == "fixed_engineering":
            return apply_fixed_engineering(obs)
        if self.mode == "vec_normalize":
            batched = np.asarray(obs, dtype=np.float32).reshape(1, -1)
            return self._vec_normalizer.normalize_obs(batched)[0].astype(np.float32)
        raise RuntimeError("unreachable")


def load_checkpoint_with_pairing(model_path: Path,
                                 cli_obs_norm: Optional[str],
                                 cli_env_version: Optional[str],
                                 legacy_v1_ok: bool):
    """Load the PPO model AND build the matching preprocessor from metadata."""
    md = enforce_pairing(model_path,
                         cli_obs_norm=cli_obs_norm,
                         cli_env_version=cli_env_version,
                         legacy_v1_ok=legacy_v1_ok)
    obs_norm = md["obs_norm"]
    vn_path = Path(md["vec_normalize_path"]) if md.get("vec_normalize_path") else None
    preprocessor = ObservationPreprocessor(obs_norm, vec_normalize_path=vn_path)
    model = PPO.load(str(model_path), device="cpu")
    return model, preprocessor, md


# ---------------------------------------------------------------------------
# Episode execution + eval table
# ---------------------------------------------------------------------------
def _policy_from_model(model: Optional[PPO],
                       lqr: Optional[LQRPolicy],
                       preprocessor: ObservationPreprocessor):
    if model is not None:
        def _p(obs):
            a, _ = model.predict(preprocessor(obs), deterministic=True)
            return np.asarray(a, dtype=np.float32)
        return _p
    if lqr is not None:
        def _p(obs):
            return np.asarray(lqr.predict(obs), dtype=np.float32)
        return _p
    raise ValueError("no policy provided")


def evaluate(args):
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    env_cfg = EnvConfig(
        control_hz=float(cfg["env"]["control_hz"]),
        max_episode_steps=int(cfg["env"]["max_episode_steps"]),
        perturbation_pitch_rad=np.radians(float(cfg["env"]["perturbation_pitch_deg"])),
        seed=int(cfg["eval"]["seed_eval"]),
        version=cfg["env"].get("version", "v2"),
    )
    reward_cfg = RewardConfig(**{k: v for k, v in cfg["reward"].items()
                                 if k in RewardConfig.__dataclass_fields__})
    term_cfg = TerminationConfig(
        tilt_fall_rad=np.radians(float(cfg["termination"]["tilt_fall_deg"])),
        body_support_terminates=bool(cfg["termination"]["body_support_terminates"]),
        joint_margin=float(cfg["termination"]["joint_margin_rad"]),
        both_wheels_off_cycles=int(cfg["termination"]["both_wheels_off_cycles"]),
    )

    env = WheelLeggedBalanceEnv(env_cfg=env_cfg, reward_cfg=reward_cfg, term_cfg=term_cfg)

    use_v2_suite = not args.legacy_v1
    states = heldout_v2_states() if use_v2_suite else heldout_v1_states()

    # LQR (always).
    lqr = LQRPolicy(gains=BalanceGains())
    preprocessor_lqr = ObservationPreprocessor("none")
    lqr_policy = _policy_from_model(None, lqr, preprocessor_lqr)

    # PPO (if provided).
    model = None; preprocessor_ppo = None; md = None
    if args.model:
        model_path = Path(args.model)
        model, preprocessor_ppo, md = load_checkpoint_with_pairing(
            model_path,
            cli_obs_norm=args.obs_norm,
            cli_env_version=args.env_version,
            legacy_v1_ok=args.legacy_v1,
        )
        print(f"[evaluate] loaded {model_path.name}  "
              f"env_version={md['env_version']}  obs_norm={md['obs_norm']}  "
              f"vec_normalize={md.get('vec_normalize_path')}")

    policies = {"LQR": lqr_policy}
    if model is not None:
        policies["PPO"] = _policy_from_model(model, None, preprocessor_ppo)

    results: dict = {k: [] for k in policies}
    for state in states:
        for name, pfn in policies.items():
            roll = run_heldout_episode(env, state, pfn)
            res = evaluate_episode(roll.trace)
            results[name].append({
                "state": asdict(state) if hasattr(state, "__dataclass_fields__") else {"pitch_deg": state[0], "seed": state[1]},
                "passed": res.passed, "reasons": res.reasons,
                "n_steps": roll.n_steps, "terminated": roll.terminated, "truncated": roll.truncated,
                "total_reward": roll.total_env_reward,
                "peak_x_m": roll.peak_x_m,
                "rms_pitch_window_deg": roll.rms_pitch_window_deg,
                "rms_actuator_force_Nm": roll.rms_actuator_force_Nm,
                "settling_time_s": res.settling_time_s,
            })

    # Report.
    print("\n" + "=" * 110)
    print(f"Milestone 2.2A.2 public evaluator  env={env_cfg.version}  "
          f"heldout_fingerprint={HELDOUT_SUITE_V2_FINGERPRINT[:12]}  "
          f"({'v2 suite' if use_v2_suite else 'v1 legacy suite'})")
    print("=" * 110)
    for pname, lst in results.items():
        if not lst: continue
        n = len(lst); passes = sum(1 for e in lst if e["passed"])
        mx = max(e["peak_x_m"] for e in lst)
        rmp = float(np.sqrt(np.mean([e["rms_pitch_window_deg"] ** 2 for e in lst])))
        rmt = float(np.sqrt(np.mean([e["rms_actuator_force_Nm"] ** 2 for e in lst])))
        mean_r = float(np.mean([e["total_reward"] for e in lst]))
        print(f"\n[{pname}]  ({n} episodes)")
        print(f"  pass_rate        = {passes}/{n} ({passes/n*100:.1f}%)")
        print(f"  peak_x_max       = {mx*1000:.1f} mm")
        print(f"  rms_pitch_window = {rmp:.3f} deg")
        print(f"  rms_applied_tau  = {rmt:.3f} Nm")
        print(f"  mean_reward      = {mean_r:+.2f}")

    out_path = Path(args.out) if args.out else (REPO / "runs" / "evaluation_summary_v2_2a_2.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "config_path": args.config,
            "model_path": args.model,
            "metadata": md,
            "env_version": env_cfg.version,
            "heldout_fingerprint": HELDOUT_SUITE_V2_FINGERPRINT,
            "using_v1_legacy": not use_v2_suite,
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
                    help="Allow loading a checkpoint recorded with env_version=v1 "
                         "(historical only).")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    if args.lqr_only:
        args.model = None
    evaluate(args)


if __name__ == "__main__":
    main()
