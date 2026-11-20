"""Milestone 2.2A.1 PPO training with full experiment-integrity plumbing.

Fixes vs. Milestone 2.2A:

  * Collision-safe run directories (uuid4 suffix; mkdir(exist_ok=False)).
  * Explicit manifest with status machine
    CREATED -> RUNNING -> {COMPLETED, FAILED, INTERRUPTED}.
  * Pre-clipping Gaussian action telemetry via a minimally invasive
    callback that reads `self.locals["actions"]` (raw torch tensor from
    the policy) and `self.locals["clipped_actions"]` (numpy sent to env).
  * Exact transition accounting: requested_timesteps vs actual_timesteps,
    plus rollouts_completed and updates_completed; checkpoint-at-boundary.
  * Normalization pairing: when obs_norm=vec_normalize the VecNormalize
    artifact is saved next to each checkpoint; its path is pinned in
    the manifest so the evaluator can verify compatibility.
  * Reward-arm attribution: the `--reward-variant revised` shortcut is
    REMOVED. Use the single-factor flags (--terminal-mode / --obs-norm /
    --log-std-init / --position-loss) one at a time.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

os.environ.setdefault("MUJOCO_GL", "disable")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl.envs import WheelLeggedBalanceEnv, EnvConfig
from rl.rewards import RewardConfig, TerminationConfig
from rl.normalization import apply_fixed_engineering
from rl.manifest import (
    RunManifest, RunStatus, build_manifest, allocate_run_dir,
)


DEFAULT_CFG_PATH = REPO / "rl" / "configs" / "ppo_balance.yaml"


# ---------------------------------------------------------------------------
# Fixed-engineering obs wrapper (unchanged from M2.2A)
# ---------------------------------------------------------------------------
class FixedEngineeringObsWrapper(gym.Wrapper):
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return apply_fixed_engineering(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return apply_fixed_engineering(obs), r, term, trunc, info


# ---------------------------------------------------------------------------
# Callback: rich logging + PRE-clipping action telemetry
# ---------------------------------------------------------------------------
class PreClipActionLogger(BaseCallback):
    """Read raw Gaussian actions (`self.locals['actions']`) BEFORE SB3's
    internal clip-to-action-space, and compare them to the clipped actions
    SB3 actually sends to env.step (`self.locals['clipped_actions']`).

    Emits:
      policy/gaussian_clip_frac    - fraction of raw samples with |a|>1
      env/env_step_action_clip_frac- fraction of env commands with |a|=1
                                     (should be 0 if the Gaussian never
                                      touched the boundary; non-zero means
                                      SB3 is clipping actions on our behalf)
      env/physical_sat_frac        - fraction of applied torques at +/-8 Nm
    """

    def __init__(self):
        super().__init__()
        # Cumulative counters that PERSIST across rollouts (surviveable by tests
        # and training reports). Per-rollout buffers below are reset on
        # _on_rollout_end for TB logging.
        self.total_steps = 0
        self.total_raw_out_of_bounds = 0
        self.total_clipped_at_bound = 0
        self.total_phys_sat = 0
        self._reset()

    def _reset(self):
        self.n = 0
        self.raw_out_of_bounds = 0
        self.clipped_at_bound = 0
        self.phys_sat = 0
        self.comp = {k: [] for k in
                     ("alive","pitch","pitch_rate","position","wheel_speed","action","action_osc")}
        self.ep_lens = []
        self.ep_rets = []
        self.terminal_penalty_sum = 0.0
        self.terminal_count = 0

    def _on_step(self) -> bool:
        # self.locals["actions"]        : torch tensor, raw sampled actions (n_envs, act_dim)
        # self.locals["clipped_actions"]: numpy array,  what env.step received
        raw = self.locals.get("actions")
        clipped = self.locals.get("clipped_actions")
        if raw is not None:
            if isinstance(raw, torch.Tensor):
                raw_np = raw.detach().cpu().numpy()
            else:
                raw_np = np.asarray(raw)
            size = int(raw_np.size)
            oob = int(np.sum(np.abs(raw_np) > 1.0))
            self.n += size
            self.raw_out_of_bounds += oob
            self.total_steps += size
            self.total_raw_out_of_bounds += oob
        if clipped is not None:
            cl = np.asarray(clipped)
            at_b = int(np.sum(np.abs(cl) >= 0.999))
            self.clipped_at_bound += at_b
            self.total_clipped_at_bound += at_b

        infos = self.locals.get("infos", [])
        for info in infos:
            if abs(info.get("wheel_tau_Nm", 0.0)) >= 7.999:
                self.phys_sat += 1
                self.total_phys_sat += 1
            comps = info.get("reward_components")
            if comps:
                for k in self.comp:
                    self.comp[k].append(float(comps[k]))
            if info.get("terminal_penalty"):
                self.terminal_penalty_sum += float(info["terminal_penalty"])
                self.terminal_count += 1
            if "episode" in info:
                self.ep_lens.append(int(info["episode"]["l"]))
                self.ep_rets.append(float(info["episode"]["r"]))
        return True

    def _on_rollout_end(self):
        log = self.logger
        if log is None:
            return
        if self.n > 0:
            log.record("policy/gaussian_clip_frac", self.raw_out_of_bounds / self.n)
            log.record("env/env_step_action_clip_frac", self.clipped_at_bound / self.n)
            log.record("env/physical_sat_frac", self.phys_sat / self.n)
        for k, buf in self.comp.items():
            if buf: log.record(f"reward/{k}_mean", float(np.mean(buf)))
        if self.ep_lens:
            log.record("rollout/ep_len_std", float(np.std(self.ep_lens)))
        if self.ep_rets:
            log.record("rollout/ep_rew_std", float(np.std(self.ep_rets)))
        if self.terminal_count > 0:
            log.record("env/terminal_penalty_mean", self.terminal_penalty_sum / self.terminal_count)
            log.record("env/terminal_count", self.terminal_count)
        try:
            log_std = self.model.policy.log_std.detach().cpu().numpy()
            log.record("policy/log_std_mean", float(np.mean(log_std)))
            log.record("policy/std_mean", float(np.mean(np.exp(log_std))))
        except Exception:
            pass
        self._reset()


class ManifestUpdater(BaseCallback):
    """Tracks rollout/update counts and syncs the manifest on each boundary."""
    def __init__(self, manifest: RunManifest, n_envs: int, n_steps_per_rollout: int):
        super().__init__()
        self.mf = manifest
        self.n_envs = n_envs
        self.n_steps_per_rollout = n_steps_per_rollout

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self):
        self.mf.rollouts_completed += 1
        self.mf.updates_completed = self.mf.rollouts_completed   # 1 update per rollout in PPO
        self.mf.actual_timesteps = self.n_envs * self.n_steps_per_rollout * self.mf.rollouts_completed
        self.mf.save()


class PairingCheckpointCallback(CheckpointCallback):
    """CheckpointCallback that ALSO saves the matching VecNormalize artifact
    beside every checkpoint so reload can never fetch a stale normaliser."""
    def __init__(self, vec_env_for_normalise: Optional[VecNormalize],
                 manifest: RunManifest, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vec_env_for_normalise = vec_env_for_normalise
        self.manifest = manifest

    def _on_step(self) -> bool:
        res = super()._on_step()
        # If a checkpoint was just written, mirror the VecNormalize stats next to it.
        n_calls = self.n_calls
        # The parent writes when self.n_calls % save_freq == 0 (and n_calls > 0).
        if n_calls > 0 and n_calls % self.save_freq == 0:
            ckpt_name = f"{self.name_prefix}_{self.num_timesteps}_steps.zip"
            ckpt_path = Path(self.save_path) / ckpt_name
            if self.vec_env_for_normalise is not None and ckpt_path.exists():
                vn_path = ckpt_path.with_suffix(".vecnormalize.pkl")
                self.vec_env_for_normalise.save(str(vn_path))
                self.manifest.vec_normalize_path = str(vn_path)
            if ckpt_path.exists():
                self.manifest.checkpoint_paths.append(str(ckpt_path))
                self.manifest.save()
        return res


# ---------------------------------------------------------------------------
# Env building
# ---------------------------------------------------------------------------
def _build_env(cfg: dict, seed: int, n_envs: int, obs_norm_mode: str):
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
            if obs_norm_mode == "fixed_engineering":
                e = FixedEngineeringObsWrapper(e)
            return Monitor(e)
        return _init
    vec = DummyVecEnv([make(i) for i in range(n_envs)])
    normaliser = None
    if obs_norm_mode == "vec_normalize":
        vec = VecNormalize(vec, norm_obs=True, norm_reward=False)
        normaliser = vec
    return vec, env_cfg, reward_cfg, term_cfg, normaliser


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
def train(args):
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Apply CLI overrides as single-factor edits.
    if args.env_version:     cfg["env"]["version"] = args.env_version
    if args.obs_norm:        cfg["env"]["obs_norm"] = args.obs_norm
    if args.position_loss:   cfg["reward"]["position_loss"] = args.position_loss
    if args.terminal_mode:   cfg["reward"]["terminal_mode"] = args.terminal_mode

    obs_norm_mode = cfg["env"].get("obs_norm", "none")
    seed = int(args.seed) if args.seed is not None else int(cfg["eval"]["seed_train"])
    n_envs = int(cfg["training"]["n_envs"])
    n_steps_per_env = int(cfg["ppo"]["n_steps"])

    # Collision-safe run directory + manifest BEFORE training begins.
    base_runs = REPO / "runs"
    arm = args.arm or ("smoke" if args.smoke else "pilot")
    run_dir = allocate_run_dir(base_runs, arm, seed)
    print(f"[train_ppo] run_dir = {run_dir}")

    policy_kwargs = dict(cfg["ppo"].get("policy_kwargs", {}))
    if args.log_std_init is not None:
        policy_kwargs["log_std_init"] = float(args.log_std_init)
    log_std_init_val = float(policy_kwargs.get("log_std_init", 0.0))

    total_steps_requested = int(
        cfg["training"]["smoke_total_timesteps"] if args.smoke
        else cfg["training"]["pilot_total_timesteps"]
    )

    manifest = build_manifest(
        run_dir,
        arm=arm,
        seed=seed,
        requested_timesteps=total_steps_requested,
        env_version=cfg["env"]["version"],
        reward_cfg=cfg["reward"],
        obs_norm=obs_norm_mode,
        log_std_init=log_std_init_val,
        ppo_cfg=cfg["ppo"],
        n_envs=n_envs,
    )

    def _handle_signal(signum, frame):
        manifest.set_status(RunStatus.INTERRUPTED)
        sys.exit(130)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    (run_dir / "checkpoints").mkdir(exist_ok=True)

    try:
        vec, env_cfg, reward_cfg, term_cfg, normaliser = _build_env(cfg, seed, n_envs, obs_norm_mode)

        model = PPO(
            policy=cfg["ppo"]["policy"], env=vec,
            learning_rate=float(cfg["ppo"]["learning_rate"]),
            n_steps=n_steps_per_env,
            batch_size=int(cfg["ppo"]["batch_size"]),
            n_epochs=int(cfg["ppo"]["n_epochs"]),
            gamma=float(cfg["ppo"]["gamma"]),
            gae_lambda=float(cfg["ppo"]["gae_lambda"]),
            clip_range=float(cfg["ppo"]["clip_range"]),
            ent_coef=float(cfg["ppo"]["ent_coef"]),
            vf_coef=float(cfg["ppo"]["vf_coef"]),
            max_grad_norm=float(cfg["ppo"]["max_grad_norm"]),
            policy_kwargs=policy_kwargs,
            verbose=int(cfg["ppo"].get("verbose", 1)),
            device=cfg["ppo"].get("device", "cpu"),
            seed=seed,
            tensorboard_log=str(run_dir / "tensorboard"),
        )

        save_freq = int(cfg["training"]["save_freq"]) // n_envs
        checkpoint_cb = PairingCheckpointCallback(
            vec_env_for_normalise=normaliser,
            manifest=manifest,
            save_freq=save_freq,
            save_path=str(run_dir / "checkpoints"),
            name_prefix="ppo",
        )
        callbacks = [
            checkpoint_cb,
            PreClipActionLogger(),
            ManifestUpdater(manifest, n_envs, n_steps_per_env),
        ]

        manifest.set_status(RunStatus.RUNNING)
        t0 = time.perf_counter()
        model.learn(total_timesteps=total_steps_requested, callback=callbacks,
                    progress_bar=False)
        wall = time.perf_counter() - t0

        final_path = run_dir / "model_final.zip"
        model.save(final_path)
        manifest.checkpoint_paths.append(str(final_path))
        if normaliser is not None:
            vn_path = run_dir / "vec_normalize.pkl"
            normaliser.save(str(vn_path))
            manifest.vec_normalize_path = str(vn_path)

        nan_params = 0
        with torch.no_grad():
            for p in model.policy.parameters():
                if torch.isnan(p).any() or torch.isinf(p).any():
                    nan_params += 1

        manifest.extra["wall_seconds"] = float(wall)
        manifest.extra["steps_per_second"] = float(total_steps_requested / wall) if wall > 0 else 0.0
        manifest.extra["nan_or_inf_params"] = int(nan_params)
        manifest.extra["actual_total_timesteps"] = int(manifest.actual_timesteps or 0)
        manifest.set_status(RunStatus.COMPLETED)

        print(f"[train_ppo] wall={wall:.1f}s  "
              f"requested={total_steps_requested}  actual={manifest.actual_timesteps}  "
              f"rollouts={manifest.rollouts_completed}  nan/inf={nan_params}")
        print(f"[train_ppo] env={cfg['env']['version']}  "
              f"reward=({cfg['reward']['position_loss']},{cfg['reward']['terminal_mode']})  "
              f"obs_norm={obs_norm_mode}  log_std_init={log_std_init_val}")
        print(f"[train_ppo] run_dir = {run_dir}")
        return run_dir

    except KeyboardInterrupt:
        manifest.set_status(RunStatus.INTERRUPTED)
        raise
    except Exception as e:
        manifest.extra["error"] = f"{type(e).__name__}: {e}"
        manifest.set_status(RunStatus.FAILED)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CFG_PATH))
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    ap.add_argument("--arm", type=str, default=None, help="arm name used in run_dir")
    ap.add_argument("--env-version", type=str, default=None, choices=["v1", "v2"])
    ap.add_argument("--obs-norm", type=str, default=None,
                    choices=["none", "fixed_engineering", "vec_normalize"])
    ap.add_argument("--position-loss", type=str, default=None, choices=["quad", "huber"])
    ap.add_argument("--terminal-mode", type=str, default=None,
                    choices=["legacy", "bounded", "scaled"])
    ap.add_argument("--log-std-init", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
