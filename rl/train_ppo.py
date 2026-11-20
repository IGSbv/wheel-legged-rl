"""Milestone 2.2A PPO training script.

New knobs vs. Milestone 2.1:

  --env-version v2            (v1 only for legacy evaluation; training is v2)
  --reward-variant original/revised
  --obs-norm none/fixed_engineering/vec_normalize
  --log-std-init <float>      (sets Gaussian action log-std initial value;
                               default from YAML, usually 0 i.e. std=1)
  --seed <int>

Training instrumentation (TensorBoard + text log):

  * total transitions, episode length and return distributions
  * PPO clip fraction, value loss, policy loss, approx KL, entropy
  * Gaussian policy std (log_std.exp())
  * PHYSICAL actuator-saturation fraction (|tau| == 8 Nm)
  * PPO ACTION clipping fraction (|raw action| > 1)
  * Per-component reward means
  * Deterministic eval every eval_freq transitions on a SEPARATE eval env
  * Checkpoint selection on deterministic eval score
"""

from __future__ import annotations

import argparse
import copy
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

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl.envs import WheelLeggedBalanceEnv, EnvConfig
from rl.rewards import RewardConfig, TerminationConfig
from rl.normalization import apply_fixed_engineering


DEFAULT_CFG_PATH = REPO / "rl" / "configs" / "ppo_balance.yaml"


class FixedEngineeringObsWrapper(gym.Wrapper):
    """Scales observations by rl.normalization.FIXED_ENGINEERING_SCALE."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return apply_fixed_engineering(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return apply_fixed_engineering(obs), r, term, trunc, info


class RichRolloutLogger(BaseCallback):
    """Log reward components, action-clipping, physical saturation, policy std."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._reset_buffers()

    def _reset_buffers(self):
        self.comp = {k: [] for k in ("alive","pitch","pitch_rate","position","wheel_speed","action","action_osc")}
        self.ppo_clip_count = 0
        self.phys_sat_count = 0
        self.n_steps = 0
        self.ep_lens = []
        self.ep_rets = []
        self.ep_terminated = 0
        self.ep_truncated = 0
        self.terminal_penalty_sum = 0.0
        self.terminal_count = 0

    def _on_step(self):
        infos = self.locals.get("infos", [])
        for info in infos:
            self.n_steps += 1
            if info.get("action_was_clipped"):
                self.ppo_clip_count += 1
            if abs(info.get("wheel_tau_Nm", 0.0)) >= 7.999:
                self.phys_sat_count += 1
            comps = info.get("reward_components")
            if comps:
                for k in self.comp:
                    self.comp[k].append(float(comps[k]))
            if "episode" in info:
                self.ep_lens.append(int(info["episode"]["l"]))
                self.ep_rets.append(float(info["episode"]["r"]))
            tp = info.get("terminal_penalty", 0.0)
            if abs(tp) > 0:
                self.terminal_penalty_sum += float(tp)
                self.terminal_count += 1
            if info.get("termination_reason"):
                self.ep_terminated += 1
        dones = self.locals.get("dones", [])
        for d in dones:
            if d:
                self.ep_truncated += 1
        return True

    def _on_rollout_end(self):
        if self.logger is None: return
        for k, buf in self.comp.items():
            if buf: self.logger.record(f"reward/{k}_mean", float(np.mean(buf)))
        if self.n_steps > 0:
            self.logger.record("env/ppo_action_clip_frac", self.ppo_clip_count / self.n_steps)
            self.logger.record("env/physical_sat_frac", self.phys_sat_count / self.n_steps)
        if self.ep_lens:
            self.logger.record("rollout/ep_len_std", float(np.std(self.ep_lens)))
        if self.ep_rets:
            self.logger.record("rollout/ep_rew_std", float(np.std(self.ep_rets)))
        if self.terminal_count > 0:
            self.logger.record("env/terminal_penalty_mean", self.terminal_penalty_sum / self.terminal_count)
            self.logger.record("env/terminal_count", self.terminal_count)
        # Policy Gaussian std (constant per-dim or state-dependent diag Gaussian).
        try:
            log_std = self.model.policy.log_std.detach().cpu().numpy()
            self.logger.record("policy/log_std_mean", float(np.mean(log_std)))
            self.logger.record("policy/std_mean", float(np.mean(np.exp(log_std))))
        except Exception:
            pass
        self._reset_buffers()


def _build_env(cfg: dict, seed: int, n_envs: int, vec_normalize: bool, wrapper_fixed: bool):
    env_sect = cfg["env"]; reward_sect = cfg["reward"]; term_sect = cfg["termination"]
    env_cfg = EnvConfig(
        control_hz=float(env_sect["control_hz"]),
        max_episode_steps=int(env_sect["max_episode_steps"]),
        perturbation_pitch_rad=np.radians(float(env_sect["perturbation_pitch_deg"])),
        seed=seed,
        version=env_sect.get("version", "v2"),
    )
    r_fields = RewardConfig.__dataclass_fields__
    reward_cfg = RewardConfig(**{k: v for k, v in reward_sect.items() if k in r_fields})
    term_cfg = TerminationConfig(
        tilt_fall_rad=np.radians(float(term_sect["tilt_fall_deg"])),
        body_support_terminates=bool(term_sect["body_support_terminates"]),
        joint_margin=float(term_sect["joint_margin_rad"]),
        both_wheels_off_cycles=int(term_sect["both_wheels_off_cycles"]),
    )

    def make(i):
        def _init():
            e = WheelLeggedBalanceEnv(env_cfg=env_cfg, reward_cfg=reward_cfg, term_cfg=term_cfg)
            e.reset(seed=seed + 1000 * i)
            if wrapper_fixed:
                e = FixedEngineeringObsWrapper(e)
            return Monitor(e)
        return _init

    vec = DummyVecEnv([make(i) for i in range(n_envs)])
    if vec_normalize:
        vec = VecNormalize(vec, norm_obs=True, norm_reward=False)
    return vec, env_cfg, reward_cfg, term_cfg


def train(args):
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Overrides from CLI flags
    if args.env_version: cfg["env"]["version"] = args.env_version
    if args.obs_norm:    cfg["env"]["obs_norm"] = args.obs_norm
    if args.reward_variant:
        rv = args.reward_variant
        if rv == "revised":
            cfg["reward"]["position_loss"] = "huber"
            cfg["reward"]["terminal_mode"] = "bounded"
            cfg["reward"]["terminal_penalty_bounded"] = 20.0
        elif rv == "original":
            cfg["reward"]["position_loss"] = "quad"
            cfg["reward"]["terminal_mode"] = "legacy"
        else:
            raise ValueError(f"unknown reward-variant {rv}")

    obs_norm_mode = cfg["env"].get("obs_norm", "none")
    wrapper_fixed = (obs_norm_mode == "fixed_engineering")
    use_vecnormalize = (obs_norm_mode == "vec_normalize")

    run_name = f"{'smoke' if args.smoke else 'pilot'}_{int(time.time())}"
    run_dir = REPO / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    print(f"[train_ppo] run_dir = {run_dir}")

    n_envs = int(cfg["training"]["n_envs"])
    seed = int(args.seed) if args.seed is not None else int(cfg["eval"]["seed_train"])

    vec, env_cfg, reward_cfg, term_cfg = _build_env(cfg, seed, n_envs, use_vecnormalize, wrapper_fixed)
    eval_vec, _, _, _ = _build_env(cfg, seed + 10_000, n_envs=1, vec_normalize=use_vecnormalize, wrapper_fixed=wrapper_fixed)
    if use_vecnormalize:
        # eval env must share the training normalizer and NOT update it.
        eval_vec.training = False
        eval_vec.norm_reward = False

    total_steps = int(cfg["training"]["smoke_total_timesteps"] if args.smoke
                      else cfg["training"]["pilot_total_timesteps"])

    ppo_sect = cfg["ppo"]
    policy_kwargs = dict(ppo_sect.get("policy_kwargs", {}))
    if args.log_std_init is not None:
        policy_kwargs["log_std_init"] = float(args.log_std_init)

    model = PPO(
        policy=ppo_sect["policy"], env=vec,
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
        policy_kwargs=policy_kwargs,
        verbose=int(ppo_sect.get("verbose", 1)),
        device=ppo_sect.get("device", "cpu"),
        seed=seed,
        tensorboard_log=str(run_dir / "tensorboard"),
    )

    save_freq = int(cfg["training"]["save_freq"]) // n_envs
    eval_freq = int(cfg["training"]["eval_freq"]) // n_envs
    callbacks = [
        CheckpointCallback(save_freq=save_freq, save_path=str(run_dir / "checkpoints"),
                           name_prefix="ppo"),
        RichRolloutLogger(),
        EvalCallback(eval_vec,
                     best_model_save_path=str(run_dir / "best"),
                     log_path=str(run_dir / "eval"),
                     eval_freq=eval_freq,
                     deterministic=True,
                     n_eval_episodes=5,
                     render=False),
    ]

    t0 = time.perf_counter()
    model.learn(total_timesteps=total_steps, callback=callbacks, progress_bar=False)
    wall = time.perf_counter() - t0

    model.save(run_dir / "model_final.zip")
    if use_vecnormalize:
        vec.save(str(run_dir / "vec_normalize.pkl"))

    nan_params = 0
    with torch.no_grad():
        for p in model.policy.parameters():
            if torch.isnan(p).any() or torch.isinf(p).any():
                nan_params += 1

    summary = {
        "run_name": run_name, "run_dir": str(run_dir),
        "mode": "smoke" if args.smoke else "pilot",
        "total_timesteps": total_steps, "n_envs": n_envs,
        "wall_seconds": wall, "steps_per_second": total_steps / wall,
        "device": str(model.device),
        "seed": seed,
        "env_version": cfg["env"].get("version"),
        "reward_variant": f"{cfg['reward'].get('position_loss','quad')}/{cfg['reward'].get('terminal_mode','legacy')}",
        "obs_norm": obs_norm_mode,
        "log_std_init": policy_kwargs.get("log_std_init"),
        "ppo": ppo_sect,
        "env_cfg": asdict(env_cfg),
        "reward_cfg": asdict(reward_cfg),
        "term_cfg": {
            "tilt_fall_rad": float(term_cfg.tilt_fall_rad),
            "body_support_terminates": term_cfg.body_support_terminates,
            "joint_margin": term_cfg.joint_margin,
            "both_wheels_off_cycles": term_cfg.both_wheels_off_cycles,
        },
        "nan_or_inf_params": nan_params,
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"[train_ppo] wall={wall:.1f}s, steps/s={total_steps/wall:.1f}, nan/inf params={nan_params}")
    print(f"[train_ppo] env_version={cfg['env'].get('version')} reward={summary['reward_variant']} obs_norm={obs_norm_mode}")
    print(f"[train_ppo] saved final model: {run_dir / 'model_final.zip'}")
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CFG_PATH))
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    ap.add_argument("--env-version", type=str, default=None, choices=["v1", "v2"])
    ap.add_argument("--reward-variant", type=str, default=None, choices=["original", "revised"])
    ap.add_argument("--obs-norm", type=str, default=None, choices=["none", "fixed_engineering", "vec_normalize"])
    ap.add_argument("--log-std-init", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
