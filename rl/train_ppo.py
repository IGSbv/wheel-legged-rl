"""Milestone 2.1 PPO training script.

Two entry points:

  # 10k-step smoke test
  .venv-rl/bin/python -m rl.train_ppo --smoke

  # 50k-step pilot (default)
  .venv-rl/bin/python -m rl.train_ppo --pilot

Writes to runs/{smoke,pilot}_<timestamp>/:
  - model_final.zip
  - checkpoints/*.zip
  - monitor.csv (per-episode returns)
  - summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

os.environ.setdefault("MUJOCO_GL", "disable")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import torch

from rl.envs import WheelLeggedBalanceEnv, EnvConfig
from rl.rewards import RewardConfig, TerminationConfig


DEFAULT_CFG_PATH = REPO / "rl" / "configs" / "ppo_balance.yaml"


class RewardComponentLogger(BaseCallback):
    """Log mean per-component reward every N rollouts to TensorBoard."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._buf = {k: [] for k in (
            "alive", "pitch", "pitch_rate", "position",
            "wheel_speed", "action", "action_osc",
        )}

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            comps = info.get("reward_components")
            if comps:
                for k in self._buf:
                    self._buf[k].append(float(comps[k]))
        return True

    def _on_rollout_end(self) -> None:
        if self.logger is None:
            return
        for k, buf in self._buf.items():
            if buf:
                self.logger.record(f"reward/{k}_mean", float(np.mean(buf)))
                buf.clear()


def _build_envs(cfg: dict, n_envs: int, seed: int):
    env_sect = cfg["env"]; reward_sect = cfg["reward"]; term_sect = cfg["termination"]
    env_cfg = EnvConfig(
        control_hz=float(env_sect["control_hz"]),
        max_episode_steps=int(env_sect["max_episode_steps"]),
        perturbation_pitch_rad=np.radians(float(env_sect["perturbation_pitch_deg"])),
        seed=seed,
    )
    reward_cfg = RewardConfig(**reward_sect)
    term_cfg = TerminationConfig(
        tilt_fall_rad=np.radians(float(term_sect["tilt_fall_deg"])),
        body_support_terminates=bool(term_sect["body_support_terminates"]),
        joint_margin=float(term_sect["joint_margin_rad"]),
        both_wheels_off_cycles=int(term_sect["both_wheels_off_cycles"]),
    )

    def make(i):
        def _init():
            env = WheelLeggedBalanceEnv(env_cfg=env_cfg, reward_cfg=reward_cfg, term_cfg=term_cfg)
            # Separate seed per sub-env
            env.reset(seed=seed + 1000 * i)
            return Monitor(env)
        return _init

    vec = DummyVecEnv([make(i) for i in range(n_envs)])
    return vec, env_cfg, reward_cfg, term_cfg


def train(args):
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    run_name = f"{'smoke' if args.smoke else 'pilot'}_{int(time.time())}"
    run_dir = REPO / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)

    print(f"[train_ppo] run_dir = {run_dir}")

    n_envs = int(cfg["training"]["n_envs"])
    seed_train = int(cfg["eval"]["seed_train"])

    vec, env_cfg, reward_cfg, term_cfg = _build_envs(cfg, n_envs, seed_train)

    total_steps = int(
        cfg["training"]["smoke_total_timesteps"] if args.smoke
        else cfg["training"]["pilot_total_timesteps"]
    )

    ppo_sect = cfg["ppo"]
    model = PPO(
        policy=ppo_sect["policy"],
        env=vec,
        learning_rate=float(ppo_sect["learning_rate"]),
        n_steps=int(ppo_sect["n_steps"]),
        batch_size=int(ppo_sect["batch_size"]),
        n_epochs=int(ppo_sect["n_epochs"]),
        gamma=float(ppo_sect["gamma"]),
        gae_lambda=float(ppo_sect["gae_lambda"]),
        clip_range=float(ppo_sect["clip_range"]),
        ent_coef=float(ppo_sect["ent_coef"]),
        vf_coef=float(ppo_sect["vf_coef"]),
        max_grad_norm=float(ppo_sect["max_grad_norm"]),
        policy_kwargs=ppo_sect["policy_kwargs"],
        verbose=int(ppo_sect.get("verbose", 1)),
        device=ppo_sect.get("device", "cpu"),
        seed=seed_train,
        tensorboard_log=str(run_dir / "tensorboard"),
    )

    save_freq = int(cfg["training"]["save_freq"]) // n_envs
    callbacks = [
        CheckpointCallback(save_freq=save_freq, save_path=str(run_dir / "checkpoints"),
                           name_prefix="ppo"),
        RewardComponentLogger(),
    ]

    t0 = time.perf_counter()
    model.learn(total_timesteps=total_steps, callback=callbacks, progress_bar=False)
    wall = time.perf_counter() - t0

    model.save(run_dir / "model_final.zip")

    summary = {
        "run_name": run_name,
        "run_dir": str(run_dir),
        "mode": "smoke" if args.smoke else "pilot",
        "total_timesteps": total_steps,
        "n_envs": n_envs,
        "wall_seconds": wall,
        "steps_per_second": total_steps / wall,
        "device": model.device.type if hasattr(model.device, "type") else str(model.device),
        "ppo": ppo_sect,
        "env_cfg": asdict(env_cfg),
        "reward_cfg": asdict(reward_cfg),
        "term_cfg": {
            "tilt_fall_rad": float(term_cfg.tilt_fall_rad),
            "body_support_terminates": term_cfg.body_support_terminates,
            "joint_margin": term_cfg.joint_margin,
            "both_wheels_off_cycles": term_cfg.both_wheels_off_cycles,
        },
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # NaN check on final weights.
    nan_params = 0
    with torch.no_grad():
        for p in model.policy.parameters():
            if torch.isnan(p).any() or torch.isinf(p).any():
                nan_params += 1
    summary["nan_or_inf_params"] = nan_params
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"[train_ppo] wall={wall:.1f}s, steps/s={total_steps/wall:.1f}, nan/inf params={nan_params}")
    print(f"[train_ppo] saved final model: {run_dir / 'model_final.zip'}")
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CFG_PATH))
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="10k-step smoke test")
    mode.add_argument("--pilot", action="store_true", help="50k-step pilot run")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
