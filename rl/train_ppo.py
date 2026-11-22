"""Milestone 2.2A.2 PPO training with POST-UPDATE selection pipeline.

Pipeline (per run):

  1. Resolve CLI overrides into an effective frozen configuration.
  2. Allocate a collision-safe run directory and create the manifest.
  3. Build the training env (DummyVecEnv, optionally wrapped in
     FixedEngineeringObsWrapper or VecNormalize).
  4. UPDATE LOOP:
        for each of N planned optimizer updates:
            model.learn(total_timesteps = n_envs * n_steps_per_rollout,
                        reset_num_timesteps = (update_idx == 0))
            # PPO's learn() does collect_rollouts() AND train().  At this
            # point a FULL optimizer update is complete.
            if update_idx in checkpoint_schedule:
                save_post_update_checkpoint(...)    # with .meta.json
  5. Save a final post-update checkpoint.
  6. Build an eval env (independent from training, same config).
  7. Score every saved candidate on the held-out v2 suite (15 states).
  8. Run the physical ranking (rl.checkpoint_selection); write selection
     report.
  9. Copy the chosen checkpoint to <run>/best/model.zip, with its
     meta.json and (if applicable) its paired VecNormalize pkl.
 10. Mark manifest COMPLETED.

Signals: SIGINT/SIGTERM mark the run INTERRUPTED and exit.
Any other exception marks the run FAILED (including message) and re-raises.

Telemetry definition fixes:

  * env/env_step_action_clip_frac now = fraction of samples where
    clipped_action != raw_action (any numeric difference), NOT a
    distance to the boundary.
  * env/physical_sat_frac now = fraction of steps where
    |actuator_force| == MAX_WHEEL_TORQUE, not where |commanded torque| ==.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import signal
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import yaml

os.environ.setdefault("MUJOCO_GL", "disable")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl.envs import WheelLeggedBalanceEnv, EnvConfig
from rl.rewards import RewardConfig, TerminationConfig
from rl.normalization import apply_fixed_engineering
from rl.heldout_suite import heldout_v2_states, HELDOUT_SUITE_V2_FINGERPRINT
from rl.heldout_rollout import run_heldout_episode
from rl.success_criteria import evaluate_episode
from rl.reset_distribution import ORIGINAL_RESET, RESET_DISTRIBUTIONS
from rl.checkpoint_selection import (
    CheckpointScore, rank_checkpoints, select_best_checkpoint, write_selection_report,
)
from rl.checkpoint_metadata import (
    write_metadata, read_metadata, enforce_pairing,
    effective_config_hash, PIPELINE_REVISION, resolve_vec_normalize_path,
)
from rl.manifest import (
    RunManifest, RunStatus, build_manifest, allocate_run_dir,
)
from rl.provenance import full_provenance


DEFAULT_CFG_PATH = REPO / "rl" / "configs" / "ppo_balance.yaml"
MAX_WHEEL_TORQUE = 8.0


# ---------------------------------------------------------------------------
# FixedEngineeringObsWrapper (unchanged)
# ---------------------------------------------------------------------------
class FixedEngineeringObsWrapper(gym.Wrapper):
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return apply_fixed_engineering(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return apply_fixed_engineering(obs), r, term, trunc, info


# ---------------------------------------------------------------------------
# Callback: per-rollout telemetry (M2.2A.2 definition fixes)
# ---------------------------------------------------------------------------
class PreClipActionLogger(BaseCallback):
    def __init__(self):
        super().__init__()
        self.total_steps = 0
        self.total_raw_out_of_bounds = 0
        self.total_actually_clipped = 0       # raw != clipped (numeric difference)
        self.total_phys_sat = 0               # measured actuator_force at limit
        self._reset()

    def _reset(self):
        self.n = 0
        self.raw_out_of_bounds = 0
        self.actually_clipped = 0
        self.phys_sat = 0
        self.comp = {k: [] for k in
                     ("alive","pitch","pitch_rate","position","wheel_speed","action","action_osc")}
        self.ep_lens = []
        self.ep_rets = []
        self.terminal_penalty_sum = 0.0
        self.terminal_count = 0

    def _on_step(self) -> bool:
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
                cl = np.asarray(clipped, dtype=raw_np.dtype)
                # "Actually clipped" means SB3 REPLACED the raw value, not
                # that the clipped value is near the action-space boundary.
                # Tolerance 1e-6 absorbs float32/float64 dtype-crossing noise
                # without confusing a genuine clip (which changes the value
                # by orders of magnitude more than that).
                diff = int(np.sum(np.abs(raw_np - cl) > 1e-6))
                self.actually_clipped += diff
                self.total_actually_clipped += diff

        infos = self.locals.get("infos", [])
        for info in infos:
            # Fix: physical saturation is measured on actuator_force, not on
            # the commanded wheel torque.
            af_L = abs(float(info.get("actuator_force_wheel_L", 0.0)))
            af_R = abs(float(info.get("actuator_force_wheel_R", 0.0)))
            if af_L >= MAX_WHEEL_TORQUE - 1e-6 or af_R >= MAX_WHEEL_TORQUE - 1e-6:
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
            log.record("env/env_step_action_clip_frac", self.actually_clipped / self.n)
            log.record("env/physical_sat_frac", self.phys_sat / self.n)
        for k, buf in self.comp.items():
            if buf: log.record(f"reward/{k}_mean", float(np.mean(buf)))
        if self.ep_lens: log.record("rollout/ep_len_std", float(np.std(self.ep_lens)))
        if self.ep_rets: log.record("rollout/ep_rew_std", float(np.std(self.ep_rets)))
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


# ---------------------------------------------------------------------------
# Env builders
# ---------------------------------------------------------------------------
def _make_env_cfg(cfg: dict, seed: int) -> EnvConfig:
    return EnvConfig(
        control_hz=float(cfg["env"]["control_hz"]),
        max_episode_steps=int(cfg["env"]["max_episode_steps"]),
        perturbation_pitch_rad=np.radians(float(cfg["env"]["perturbation_pitch_deg"])),
        seed=seed,
        version=cfg["env"].get("version", "v2"),
        reset_distribution=cfg["env"].get("reset_distribution", ORIGINAL_RESET),
        residual_limit_nm=cfg["env"].get("residual_limit_nm"),
        opposition_mode=cfg["reward"].get("opposition_mode", "original"),
    )


def _make_reward_cfg(cfg: dict) -> RewardConfig:
    fields = RewardConfig.__dataclass_fields__
    return RewardConfig(**{k: v for k, v in cfg["reward"].items() if k in fields})


def _make_term_cfg(cfg: dict) -> TerminationConfig:
    t = cfg["termination"]
    return TerminationConfig(
        tilt_fall_rad=np.radians(float(t["tilt_fall_deg"])),
        body_support_terminates=bool(t["body_support_terminates"]),
        joint_margin=float(t["joint_margin_rad"]),
        both_wheels_off_cycles=int(t["both_wheels_off_cycles"]),
    )


def _build_training_env(cfg: dict, seed: int, n_envs: int, obs_norm_mode: str,
                        episode_log_dir: Path | None = None, reset_log_dir: Path | None = None):
    env_cfg = _make_env_cfg(cfg, seed)
    reward_cfg = _make_reward_cfg(cfg)
    term_cfg = _make_term_cfg(cfg)

    def make(i):
        def _init():
            e = WheelLeggedBalanceEnv(env_cfg=env_cfg, reward_cfg=reward_cfg, term_cfg=term_cfg)
            e.reset(seed=seed + 1000 * i)
            if reset_log_dir is not None:
                from rl.stage5 import InitialStateRecorder
                e = InitialStateRecorder(e, reset_log_dir / f"env_{i}.jsonl")
            if obs_norm_mode == "fixed_engineering":
                e = FixedEngineeringObsWrapper(e)
            filename = str(episode_log_dir / f"env_{i}") if episode_log_dir else None
            return Monitor(e, filename=filename)
        return _init
    vec = DummyVecEnv([make(i) for i in range(n_envs)])
    if obs_norm_mode == "vec_normalize":
        vec = VecNormalize(vec, norm_obs=True, norm_reward=False)
    return vec


def _build_eval_env(cfg: dict) -> WheelLeggedBalanceEnv:
    """A FRESH mujoco env for held-out rollouts. Not wrapped in VecNormalize;
    the evaluator applies normalisation on raw obs before predict()."""
    env_cfg = _make_env_cfg(cfg, seed=cfg["eval"]["seed_eval"])
    env_cfg.reset_distribution = ORIGINAL_RESET
    reward_cfg = _make_reward_cfg(cfg)
    term_cfg = _make_term_cfg(cfg)
    return WheelLeggedBalanceEnv(env_cfg=env_cfg, reward_cfg=reward_cfg, term_cfg=term_cfg)


# ---------------------------------------------------------------------------
# Held-out evaluation of a saved checkpoint
# ---------------------------------------------------------------------------
def _score_checkpoint(cfg: dict,
                      model_path: Path,
                      obs_norm_mode: str,
                      vec_normalize_path: Optional[Path]) -> CheckpointScore:
    """Load the model, run the full 15-state held-out suite, build a
    CheckpointScore. Fails gracefully with rejection_reason if ANY episode
    trace is invalid or non-finite."""
    try:
        model = PPO.load(str(model_path), device="cpu")
    except Exception as e:
        return CheckpointScore(
            checkpoint_path=str(model_path),
            pass_rate=0.0, peak_x_m=float("inf"),
            rms_pitch_window_deg=float("inf"),
            rms_wheel_tau_Nm=float("inf"),
            mean_training_env_reward=0.0, mean_eval_env_reward=0.0,
            n_eval_episodes=0,
            rejection_reason=f"load_failed({type(e).__name__}:{e})",
        )

    # Rebuild normalizer if needed.
    vec_normaliser = None
    if obs_norm_mode == "vec_normalize":
        if vec_normalize_path is None or not vec_normalize_path.exists():
            return CheckpointScore(
                checkpoint_path=str(model_path),
                pass_rate=0.0, peak_x_m=float("inf"),
                rms_pitch_window_deg=float("inf"),
                rms_wheel_tau_Nm=float("inf"),
                mean_training_env_reward=0.0, mean_eval_env_reward=0.0,
                n_eval_episodes=0,
                rejection_reason=f"vec_normalize_missing_for_{model_path.name}",
            )
        def _dummy(): return WheelLeggedBalanceEnv(env_cfg=_make_env_cfg(cfg, cfg["eval"]["seed_eval"]))
        vec_normaliser = VecNormalize.load(str(vec_normalize_path), DummyVecEnv([_dummy]))
        vec_normaliser.training = False
        vec_normaliser.norm_reward = False

    def _preprocess(obs: np.ndarray) -> np.ndarray:
        if obs_norm_mode == "fixed_engineering":
            return apply_fixed_engineering(obs)
        if obs_norm_mode == "vec_normalize":
            batched = np.asarray(obs, dtype=np.float32).reshape(1, -1)
            return vec_normaliser.normalize_obs(batched)[0].astype(np.float32)
        return obs.astype(np.float32, copy=False)

    def policy(obs: np.ndarray) -> np.ndarray:
        obs_in = _preprocess(obs)
        a, _ = model.predict(obs_in, deterministic=True)
        return np.asarray(a, dtype=np.float32)

    from rl.heldout_rollout import RolloutDataCorruptError
    from rl.success_criteria import VERDICT_INVALID

    env = _build_eval_env(cfg)
    passes = 0; peak_xs = []; rms_pitches = []; rms_taus = []
    eval_rewards = []
    all_states = list(heldout_v2_states())
    for state in all_states:
        try:
            roll = run_heldout_episode(env, state, policy)
        except RolloutDataCorruptError as e:
            return CheckpointScore(
                checkpoint_path=str(model_path),
                pass_rate=0.0, peak_x_m=float("inf"),
                rms_pitch_window_deg=float("inf"),
                rms_wheel_tau_Nm=float("inf"),
                mean_training_env_reward=0.0, mean_eval_env_reward=0.0,
                n_eval_episodes=0,
                rejection_reason=f"rollout_data_corrupt({state.name}:{e})",
            )
        except Exception as e:
            return CheckpointScore(
                checkpoint_path=str(model_path),
                pass_rate=0.0, peak_x_m=float("inf"),
                rms_pitch_window_deg=float("inf"),
                rms_wheel_tau_Nm=float("inf"),
                mean_training_env_reward=0.0, mean_eval_env_reward=0.0,
                n_eval_episodes=0,
                rejection_reason=f"rollout_exception({state.name}:{type(e).__name__}:{e})",
            )

        res = evaluate_episode(roll.trace)
        if res.verdict == VERDICT_INVALID:
            return CheckpointScore(
                checkpoint_path=str(model_path),
                pass_rate=0.0, peak_x_m=float("inf"),
                rms_pitch_window_deg=float("inf"),
                rms_wheel_tau_Nm=float("inf"),
                mean_training_env_reward=0.0, mean_eval_env_reward=0.0,
                n_eval_episodes=0,
                rejection_reason=f"invalid_evidence({state.name}:{res.reasons[:3]})",
            )
        if res.passed:
            passes += 1
        peak_xs.append(roll.peak_x_m)
        rms_pitches.append(roll.rms_pitch_window_deg)
        rms_taus.append(roll.rms_actuator_force_Nm)
        eval_rewards.append(roll.total_env_reward)

    # Aggregate ranking metrics must be finite.
    agg_peak_x = float(np.max(peak_xs)) if peak_xs else float("inf")
    agg_rms_pitch = float(np.sqrt(np.mean(np.array(rms_pitches) ** 2))) if rms_pitches else float("inf")
    agg_rms_tau = float(np.sqrt(np.mean(np.array(rms_taus) ** 2))) if rms_taus else float("inf")
    for name, v in [("peak_x_m", agg_peak_x),
                    ("rms_pitch_window_deg", agg_rms_pitch),
                    ("rms_wheel_tau_Nm", agg_rms_tau)]:
        if not np.isfinite(v):
            return CheckpointScore(
                checkpoint_path=str(model_path),
                pass_rate=0.0, peak_x_m=float("inf"),
                rms_pitch_window_deg=float("inf"),
                rms_wheel_tau_Nm=float("inf"),
                mean_training_env_reward=0.0, mean_eval_env_reward=0.0,
                n_eval_episodes=0,
                rejection_reason=f"non_finite_ranking_metric({name}={v})",
            )

    n = len(all_states)
    return CheckpointScore(
        checkpoint_path=str(model_path),
        pass_rate=passes / n,
        peak_x_m=agg_peak_x,
        rms_pitch_window_deg=agg_rms_pitch,
        rms_wheel_tau_Nm=agg_rms_tau,
        mean_training_env_reward=0.0,
        mean_eval_env_reward=float(np.mean(eval_rewards)),
        n_eval_episodes=n,
    )


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
def _resolve_effective_config(cli_args, base_cfg: dict) -> dict:
    """Apply CLI overrides, lock the one-factor fields, return resolved dict."""
    cfg = copy.deepcopy(base_cfg)
    if getattr(cli_args, "reset_distribution", None):
        cfg["env"]["reset_distribution"] = cli_args.reset_distribution
    if getattr(cli_args, "residual_limit_nm", None) is not None:
        cfg["env"]["residual_limit_nm"] = cli_args.residual_limit_nm
    if getattr(cli_args, "opposition_mode", None):
        cfg["reward"]["opposition_mode"] = cli_args.opposition_mode
    if cli_args.env_version: cfg["env"]["version"] = cli_args.env_version
    if cli_args.obs_norm: cfg["env"]["obs_norm"] = cli_args.obs_norm
    if cli_args.position_loss: cfg["reward"]["position_loss"] = cli_args.position_loss
    if cli_args.terminal_mode: cfg["reward"]["terminal_mode"] = cli_args.terminal_mode
    if cli_args.log_std_init is not None:
        cfg["ppo"].setdefault("policy_kwargs", {})["log_std_init"] = float(cli_args.log_std_init)
    return cfg


def train(args):
    with open(args.config, "r") as f:
        base_cfg = yaml.safe_load(f)

    cfg = _resolve_effective_config(args, base_cfg)
    obs_norm_mode = cfg["env"].get("obs_norm", "none")
    seed = int(args.seed) if args.seed is not None else int(cfg["eval"]["seed_train"])
    n_envs = int(cfg["training"]["n_envs"])
    n_steps_per_env = int(cfg["ppo"]["n_steps"])
    log_std_init_val = float(cfg["ppo"].get("policy_kwargs", {}).get("log_std_init", 0.0))

    base_runs = REPO / "runs"
    arm = args.arm or ("smoke" if args.smoke else "pilot")

    # Explicit --total-timesteps wins. Otherwise fall back to the YAML
    # smoke/pilot budget.
    if getattr(args, "total_timesteps", None) is not None:
        total_steps_requested = int(args.total_timesteps)
    elif args.smoke:
        total_steps_requested = int(cfg["training"]["smoke_total_timesteps"])
    elif args.pilot:
        total_steps_requested = int(cfg["training"]["pilot_total_timesteps"])
    else:
        raise ValueError(
            "no training budget: supply --total-timesteps N, or --smoke, or --pilot"
        )

    checkpoint_extra = None
    from rl.stage4 import ARMS, stage4_config_hash, verify_training_config
    protocol = getattr(args, "reset_protocol", None)
    residual_pilot = protocol in ("stage6", "stage6-smoke")
    opposition_pilot = protocol in ("stage7", "stage7-smoke")
    if opposition_pilot:
        from rl import stage7
        checkpoint_extra, base_runs = stage7.authorize_training(
            arm, seed, total_steps_requested, cfg, protocol, getattr(args, "stage7_evidence", None)
        )
    elif "opposition_mode" in cfg["reward"]:
        raise ValueError("Opposition training requires the frozen Stage 7 protocol")
    elif residual_pilot:
        from rl import stage6
        checkpoint_extra = stage6.verify_training_config(arm, seed, total_steps_requested, cfg, protocol)
        from rl.provenance import source_hash
        from rl.stage6_suite import FINGERPRINT
        from scripts.run_stage6 import check_parity, require_release

        evidence = getattr(args, "stage6_evidence", None)
        if evidence is None:
            raise ValueError("Stage 6 training requires --stage6-evidence from the release runner")
        digest = source_hash()
        proof_config = {"provenance": {"source_hash": digest}, "pilot_suite_sha256": FINGERPRINT}
        if protocol == stage6.SMOKE_PROTOCOL:
            check_parity(evidence, proof_config)
            base_runs = stage6.SMOKE_BASE / digest
        else:
            require_release(evidence, proof_config)
            base_runs = stage6.CHECKPOINT_BASE
    elif "residual_limit_nm" in cfg["env"]:
        raise ValueError("Residual training requires the frozen Stage 6 protocol")
    elif protocol:
        from rl import stage5
        checkpoint_extra = stage5.verify_training_config(arm, seed, total_steps_requested, cfg, protocol)
        base_runs = stage5.SMOKE_BASE if protocol == stage5.SMOKE_PROTOCOL else stage5.CHECKPOINT_BASE
    elif arm in ARMS or "reset_distribution" in cfg["env"]:
        verify_training_config(arm, seed, total_steps_requested, cfg)
        checkpoint_extra = {
            "reset_distribution": ARMS[arm],
            "stage4_config_sha256": stage4_config_hash(cfg),
        }

    run_dir = allocate_run_dir(base_runs, arm, seed)
    print(f"[train_ppo] run_dir = {run_dir}")
    manifest = build_manifest(
        run_dir, arm=arm, seed=seed,
        requested_timesteps=total_steps_requested,
        env_version=cfg["env"]["version"],
        reward_cfg=cfg["reward"], obs_norm=obs_norm_mode,
        log_std_init=log_std_init_val,
        ppo_cfg=cfg["ppo"], n_envs=n_envs,
    )
    # Pin the effective-config hash and the held-out suite fingerprint.
    manifest.extra["effective_config_hash"] = effective_config_hash(
        cfg["reward"], cfg["ppo"], cfg["env"]["version"], obs_norm_mode, log_std_init_val,
    )
    if checkpoint_extra is not None:
        manifest.extra.update(checkpoint_extra)
    manifest.extra["heldout_suite_fingerprint"] = HELDOUT_SUITE_V2_FINGERPRINT
    manifest.extra["provenance"] = full_provenance()
    manifest.save()

    def _handler(signum, frame):
        try:
            manifest.set_status(RunStatus.INTERRUPTED)
        finally:
            sys.exit(130)
    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)

    ckpt_dir = run_dir / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
    best_dir = run_dir / "best"

    try:
        episode_log_dir = run_dir / "episodes"
        episode_log_dir.mkdir()
        reset_log_dir = None
        if protocol:
            reset_log_dir = run_dir / "initial_states"
            reset_log_dir.mkdir()
        vec = _build_training_env(cfg, seed, n_envs, obs_norm_mode, episode_log_dir, reset_log_dir)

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
            policy_kwargs=cfg["ppo"].get("policy_kwargs", {}),
            verbose=int(cfg["ppo"].get("verbose", 1)),
            device=cfg["ppo"].get("device", "cpu"),
            seed=seed,
            tensorboard_log=str(run_dir / "tensorboard"),
        )

        manifest.set_status(RunStatus.RUNNING)

        # POST-UPDATE LOOP. Each learn() call collects one rollout and runs
        # one PPO optimization pass (because total_timesteps = chunk_size).
        chunk = n_envs * n_steps_per_env
        n_target_updates = max(1, int(np.ceil(total_steps_requested / chunk)))

        # Checkpoint at the first update that reaches each schedule target.
        save_every = max(1, int(cfg["training"]["save_freq"]) // chunk)
        required_updates = set(cfg["training"].get("checkpoint_updates", []))
        callbacks = [PreClipActionLogger()]
        if opposition_pilot:
            callbacks.append(stage7.RewardRecorder(run_dir / "residual_actions.jsonl.gz",
                                                    cfg["reward"]["opposition_mode"]))
        elif residual_pilot:
            callbacks.append(stage6.ResidualActionRecorder(run_dir / "residual_actions.jsonl.gz"))
        t0 = time.perf_counter()

        for u in range(n_target_updates):
            model.learn(total_timesteps=chunk,
                        callback=callbacks,
                        reset_num_timesteps=(u == 0),
                        progress_bar=False)
            model.logger.dump(step=model.num_timesteps)
            manifest.rollouts_completed += 1
            manifest.updates_completed += 1
            manifest.actual_timesteps = chunk * manifest.updates_completed
            # POST-UPDATE periodic save.
            if (u + 1) in required_updates or (u + 1) % save_every == 0 or (u + 1) == n_target_updates:
                ckpt_path = ckpt_dir / f"post_update_{manifest.updates_completed:05d}.zip"
                model.save(str(ckpt_path))
                vn_path: Optional[Path] = None
                if obs_norm_mode == "vec_normalize":
                    vn_path = ckpt_path.with_suffix(".vecnormalize.pkl")
                    vec.save(str(vn_path))
                write_metadata(
                    ckpt_path,
                    env_version=cfg["env"]["version"],
                    obs_norm=obs_norm_mode,
                    reward_cfg=cfg["reward"],
                    ppo_cfg=cfg["ppo"],
                    training_seed=seed,
                    completed_optimizer_updates=manifest.updates_completed,
                    collected_transitions=manifest.actual_timesteps,
                    env_source_rev=manifest.git_sha,
                    vec_normalize_path=vn_path,
                    heldout_suite_fingerprint=HELDOUT_SUITE_V2_FINGERPRINT,
                    extra=checkpoint_extra,
                )
                manifest.checkpoint_paths.append(str(ckpt_path))
                if vn_path is not None:
                    manifest.vec_normalize_path = str(vn_path)
                manifest.save()

        wall = time.perf_counter() - t0

        # Final post-update checkpoint (always saved).
        final_path = run_dir / "model_final.zip"
        model.save(str(final_path))
        final_vn: Optional[Path] = None
        if obs_norm_mode == "vec_normalize":
            final_vn = run_dir / "vec_normalize.pkl"
            vec.save(str(final_vn))
            manifest.vec_normalize_path = str(final_vn)
        write_metadata(
            final_path,
            env_version=cfg["env"]["version"],
            obs_norm=obs_norm_mode,
            reward_cfg=cfg["reward"],
            ppo_cfg=cfg["ppo"],
            training_seed=seed,
            completed_optimizer_updates=manifest.updates_completed,
            collected_transitions=manifest.actual_timesteps,
            env_source_rev=manifest.git_sha,
            vec_normalize_path=final_vn,
            heldout_suite_fingerprint=HELDOUT_SUITE_V2_FINGERPRINT,
            extra=checkpoint_extra,
        )
        manifest.checkpoint_paths.append(str(final_path))

        # -------- End-of-training physical evaluation + selection --------
        candidate_paths = [Path(p) for p in manifest.checkpoint_paths]
        scores: List[CheckpointScore] = []
        for p in candidate_paths:
            # Resolve normalizer path for THIS candidate.
            if obs_norm_mode == "vec_normalize":
                vn_candidate = p.with_suffix(".vecnormalize.pkl")
                if not vn_candidate.exists() and p.name == "model_final.zip":
                    vn_candidate = final_vn
            else:
                vn_candidate = None
            scores.append(_score_checkpoint(cfg, p, obs_norm_mode, vn_candidate))

        best, rationale = select_best_checkpoint(scores)
        write_selection_report(run_dir / "selection_report.json",
                               scores, best, rationale)

        if (checkpoint_extra is not None or getattr(args, "require_valid_evidence", False)) and any(
            score.rejection_reason is not None for score in scores
        ):
            raise RuntimeError(f"Invalid candidate evidence in {run_dir / 'selection_report.json'}")

        if best is None:
            # No eligible checkpoint: the training is NOT a successful
            # experiment. Preserve every candidate's rejection reason, write
            # a structured failure report, and fail the run (nonzero exit).
            # The outer runner records the child as FAILED and stops Stage 1.
            failure_payload = {
                "run_id": manifest.run_id,
                "reason": "no_eligible_checkpoint",
                "candidate_count": len(scores),
                "candidate_rejections": [
                    {
                        "checkpoint_path": s.checkpoint_path,
                        "rejection_reason": s.rejection_reason,
                        "pass_rate": s.pass_rate,
                        "peak_x_m": s.peak_x_m,
                        "rms_pitch_window_deg": s.rms_pitch_window_deg,
                        "rms_wheel_tau_Nm": s.rms_wheel_tau_Nm,
                    }
                    for s in scores
                ],
            }
            failure_path = run_dir / "selection_failure_report.json"
            with open(failure_path, "w") as f:
                json.dump(failure_payload, f, indent=2, default=str)
            manifest.extra["error"] = "no_eligible_checkpoint"
            manifest.extra["selection_failure_report"] = str(failure_path)
            manifest.extra["selection_report"] = str(run_dir / "selection_report.json")
            # Explicitly do NOT write runs/<id>/best/.  Preserve the periodic
            # checkpoints for investigation.
            manifest.set_status(RunStatus.FAILED)
            print(f"[train_ppo] FAILED: no_eligible_checkpoint. See {failure_path}")
            # sys.exit raises SystemExit which is not caught by `except Exception`
            # above, so we exit with the intended nonzero code without the
            # generic exception handler overwriting the manifest fields.
            sys.exit(2)
        if best is not None:
            best_dir.mkdir(exist_ok=True)
            best_src = Path(best.checkpoint_path)
            best_dst = best_dir / "model.zip"
            shutil.copy2(best_src, best_dst)
            # Determine the paired normaliser BEFORE rewriting the meta.
            local_vn_path: Optional[Path] = None
            if obs_norm_mode == "vec_normalize":
                src_vn = best_src.with_suffix(".vecnormalize.pkl")
                if not src_vn.exists() and best_src.name == "model_final.zip" and final_vn is not None:
                    src_vn = final_vn
                if src_vn.exists():
                    local_vn_path = best_dir / "vec_normalize.pkl"
                    shutil.copy2(src_vn, local_vn_path)
            # Write a FRESH metadata JSON pointing at the LOCAL copies. This
            # makes best/ self-contained: removing the original source checkpoint
            # or its normaliser does not break reload.
            src_md = read_metadata(best_src)
            write_metadata(
                best_dst,
                env_version=src_md["env_version"],
                obs_norm=src_md["obs_norm"],
                reward_cfg=src_md["reward_cfg"],
                ppo_cfg=src_md["ppo_cfg"],
                training_seed=src_md["training_seed"],
                completed_optimizer_updates=src_md["completed_optimizer_updates"],
                collected_transitions=src_md["collected_transitions"],
                env_source_rev=src_md.get("env_source_rev"),
                vec_normalize_path=local_vn_path,       # LOCAL path, not source
                heldout_suite_fingerprint=src_md.get("heldout_suite_fingerprint", ""),
                extra={**(checkpoint_extra or {}), "copied_from": str(best_src),
                       "selected_rationale": rationale,
                       "portable_best": True},
            )
            manifest.best_checkpoint_path = str(best_dst)
            manifest.best_checkpoint_rationale = rationale
            # Verify the pairing on the chosen best copy.
            enforce_pairing(best_dst, cli_obs_norm=obs_norm_mode,
                            cli_env_version=cfg["env"]["version"])

        nan_params = 0
        with torch.no_grad():
            for p in model.policy.parameters():
                if torch.isnan(p).any() or torch.isinf(p).any():
                    nan_params += 1
        manifest.extra["wall_seconds"] = float(wall)
        manifest.extra["steps_per_second"] = float(manifest.actual_timesteps / wall) if wall > 0 else 0.0
        manifest.extra["nan_or_inf_params"] = int(nan_params)
        manifest.extra["selection_report"] = str(run_dir / "selection_report.json")
        manifest.set_status(RunStatus.COMPLETED)

        print(f"[train_ppo] wall={wall:.1f}s  "
              f"requested={total_steps_requested}  actual={manifest.actual_timesteps}  "
              f"rollouts={manifest.rollouts_completed}  updates={manifest.updates_completed}  "
              f"nan/inf={nan_params}")
        print(f"[train_ppo] env={cfg['env']['version']}  "
              f"reward=({cfg['reward']['position_loss']},{cfg['reward']['terminal_mode']})  "
              f"obs_norm={obs_norm_mode}  log_std_init={log_std_init_val}")
        if best is not None:
            print(f"[train_ppo] selected best: {Path(best.checkpoint_path).name}  "
                  f"(pass_rate={best.pass_rate*100:.1f}%, peak_x={best.peak_x_m*1000:.1f}mm)")
            print(f"[train_ppo] rationale: {rationale}")
        else:
            print(f"[train_ppo] NO BEST CHECKPOINT SELECTED (all candidates rejected). "
                  f"See {run_dir / 'selection_report.json'}.")
        print(f"[train_ppo] run_dir = {run_dir}")
        return run_dir

    except KeyboardInterrupt:
        manifest.set_status(RunStatus.INTERRUPTED)
        raise
    except Exception as e:
        manifest.extra["error"] = f"{type(e).__name__}: {e}"
        manifest.extra["traceback"] = traceback.format_exc()
        manifest.set_status(RunStatus.FAILED)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CFG_PATH))
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--total-timesteps", type=int, default=None,
                      help="Explicit training budget (overrides YAML smoke/pilot defaults).")
    ap.add_argument("--arm", type=str, default=None)
    ap.add_argument("--env-version", type=str, default=None, choices=["v1", "v2"])
    ap.add_argument("--obs-norm", type=str, default=None,
                    choices=["none", "fixed_engineering", "vec_normalize"])
    ap.add_argument("--position-loss", type=str, default=None, choices=["quad", "huber"])
    ap.add_argument("--terminal-mode", type=str, default=None,
                    choices=["legacy", "bounded", "scaled"])
    ap.add_argument("--log-std-init", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--reset-distribution", choices=RESET_DISTRIBUTIONS)
    ap.add_argument("--residual-limit-nm", type=float)
    ap.add_argument("--stage6-evidence", type=Path)
    ap.add_argument("--stage7-evidence", type=Path)
    ap.add_argument("--opposition-mode", choices=("original", "settled_opposition_v1"))
    ap.add_argument("--reset-protocol", choices=("stage5", "stage5-smoke", "stage6", "stage6-smoke", "stage7", "stage7-smoke"))
    ap.add_argument("--require-valid-evidence", action="store_true")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
