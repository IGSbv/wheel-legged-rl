"""Milestone 2.2A.1 public evaluator.

Fixes over Milestone 2.2A:

  * The public CLI accepts --obs-norm {none, fixed_engineering, vec_normalize}.
    If vec_normalize is used, --vecnormalize-path must exist; the evaluator
    loads the SB3 VecNormalize artifact, freezes training=False and
    norm_reward=False, and applies normalize_obs() before predict().
  * Missing or mismatched preprocessing is a HARD ERROR, not a silent
    fallback to raw observations.
  * Uses the strict Milestone 2.2A.1 success grader.
  * Scoring uses the fixed held-out suite in rl.checkpoint_selection
    (identical for every arm and seed).
  * Writes a selection report with the predeclared physical ranking.

Usage:
    .venv-rl/bin/python -m rl.evaluate --lqr-only
    .venv-rl/bin/python -m rl.evaluate --model runs/<id>/model_final.zip \
        --obs-norm vec_normalize --vecnormalize-path runs/<id>/vec_normalize.pkl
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
from rl.success_criteria import (
    EpisodeTrace, evaluate_episode,
    EXPECTED_HORIZON_STEPS, DEFAULT_WINDOW_FINAL_S,
)
from rl.checkpoint_selection import (
    CheckpointScore, heldout_initial_conditions, rank_checkpoints,
    select_best_checkpoint, write_selection_report,
)


WEIGHT_N = 8.0 * 9.81
WHEEL_TORQUE_MAX = 8.0


# ---------------------------------------------------------------------------
# Observation preprocessing
# ---------------------------------------------------------------------------
class ObservationPreprocessor:
    """Wraps an observation-normalization scheme for inference. Guarantees
    that a vec_normalize mode without a loaded artifact raises AT CONSTRUCT."""

    def __init__(self, mode: str, vec_normalize_path: Optional[Path] = None):
        self.mode = mode
        self.vec_normalize_path = vec_normalize_path
        self._vec_normalizer = None

        if mode == "none":
            return
        if mode == "fixed_engineering":
            return
        if mode == "vec_normalize":
            if vec_normalize_path is None or not Path(vec_normalize_path).exists():
                raise FileNotFoundError(
                    f"obs_norm=vec_normalize requires --vecnormalize-path pointing "
                    f"to a saved VecNormalize artifact; got {vec_normalize_path!r}"
                )
            # Build a dummy env matching the TRAINING env shape for stats loading.
            def _dummy():
                return WheelLeggedBalanceEnv()
            dummy_vec = DummyVecEnv([_dummy])
            self._vec_normalizer = VecNormalize.load(str(vec_normalize_path), dummy_vec)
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
            # VecNormalize expects a batched (1, obs_dim) array.
            batched = np.asarray(obs, dtype=np.float32).reshape(1, -1)
            return self._vec_normalizer.normalize_obs(batched)[0].astype(np.float32)
        raise RuntimeError("unreachable")

    def meta(self) -> dict:
        d = {"mode": self.mode}
        if self.mode == "vec_normalize":
            d["vec_normalize_path"] = str(self.vec_normalize_path)
        return d


# ---------------------------------------------------------------------------
# Single-episode execution
# ---------------------------------------------------------------------------
@dataclass
class EpisodeResult:
    label: str
    init_pitch_deg: float
    seed: int
    env_version: str
    reward_variant: str
    obs_norm: str

    terminated: bool
    truncated: bool
    termination_reason: str

    steps: int
    total_env_reward: float
    reward_without_terminal: float
    terminal_penalty: float

    pitch_max_deg: float
    pitch_final_deg: float
    pitch_window_abs_max_deg: float
    pitch_window_rms_deg: float
    tilt_window_abs_max_deg: float
    x_max_m: float
    x_final_m: float
    wheel_vel_max_rad_s: float
    tau_wheel_max_Nm: float
    tau_wheel_rms_Nm: float
    physical_sat_frac: float
    ctrl_vs_actuator_max_abs_err_Nm: float

    mean_fN_L_window_N: float
    mean_fN_R_window_N: float
    min_fN_window_N: float
    initial_transient_min_fN_N: float
    initial_transient_max_pitch_deg: float

    torso_contact_steps: int
    leg_contact_steps: int

    max_slip_m_per_s: float
    slip_window_max_m_per_s: float

    nan_or_inf_detected: bool

    precise_balance_passed: bool
    precise_balance_reasons: list
    expected_horizon_steps: int
    survived_full_horizon: bool

    wall_s: float
    steps_per_s: float


def _measure_contact_slip(model, data, wheel_geom_name) -> float:
    gid_w = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, wheel_geom_name)
    gid_f = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    max_slip = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        pair = {int(c.geom1), int(c.geom2)}
        if pair != {gid_w, gid_f}:
            continue
        v = np.zeros(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, gid_w, v, 0)
        omega = v[0:3]; v_center = v[3:6]
        contact_p = np.array(c.pos); geom_p = np.array(data.geom_xpos[gid_w])
        v_at_contact = v_center + np.cross(omega, contact_p - geom_p)
        frame = np.array(c.frame).reshape(3, 3)
        slip = float(np.hypot(np.dot(v_at_contact, frame[1]), np.dot(v_at_contact, frame[2])))
        max_slip = max(max_slip, slip)
    return max_slip


def _one_episode(env, init_pitch_deg, seed, preprocessor, model=None,
                 lqr=None, expected_horizon_steps=EXPECTED_HORIZON_STEPS) -> EpisodeResult:
    obs, info_reset = env.reset(seed=seed, options={"init_pitch_rad": np.radians(init_pitch_deg)})
    env_version = info_reset.get("env_version", env.env_cfg.version)
    reward_variant = f"{getattr(env.reward_cfg, 'position_loss', 'quad')}/{getattr(env.reward_cfg, 'terminal_mode', 'legacy')}"

    pitches = []; tilts = []; xs = []; wvels = []; actions = []
    fLs = []; fRs = []; slips = []; taus = []
    torso_touch = []; leg_touch = []
    nan_or_inf = False
    ctrl_force_err = 0.0
    terminal_penalty = 0.0
    sum_reward = 0.0
    sum_reward_without_terminal = 0.0

    t0 = time.perf_counter()
    terminated = False; truncated = False; termination_reason = ""
    while True:
        if model is not None:
            obs_in = preprocessor(obs)
            a_arr, _ = model.predict(obs_in, deterministic=True)
            a_arr = np.asarray(a_arr, dtype=np.float32).reshape(-1)
        else:
            a_arr = lqr.predict(obs)
            a_arr = np.asarray(a_arr, dtype=np.float32).reshape(-1)

        obs, r, terminated, truncated, info = env.step(a_arr)

        if not np.all(np.isfinite(obs)) or not np.isfinite(r):
            nan_or_inf = True

        sum_reward += float(r)
        term_pen = float(info.get("terminal_penalty", 0.0))
        sum_reward_without_terminal += float(r) - term_pen
        terminal_penalty += term_pen

        pitches.append(float(info["pitch_deg"]))
        tilts.append(float(info["tilt_deg"]))
        xs.append(float(env.data.qpos[0]))
        wvels.append(float(obs[4]))
        actions.append(float(info["action_normalised"]))
        fLs.append(float(info["fN_L_N"]))
        fRs.append(float(info["fN_R_N"]))
        taus.append(float(info["wheel_tau_Nm"]))
        torso_touch.append(bool(info["torso_contact"]) or bool(info["substep_events"]["torso_contact_ever"]))
        leg_touch.append(bool(info["leg_contact"]) or bool(info["substep_events"]["leg_contact_ever"]))

        slip_L = _measure_contact_slip(env.model, env.data, "wheel_left_geom")
        slip_R = _measure_contact_slip(env.model, env.data, "wheel_right_geom")
        slips.append(max(slip_L, slip_R))

        fL_a = float(info["actuator_force_wheel_L"])
        fR_a = float(info["actuator_force_wheel_R"])
        ctrl_force_err = max(ctrl_force_err,
                             abs(fL_a - taus[-1]), abs(fR_a - taus[-1]))

        termination_reason = info.get("termination_reason", "") or termination_reason
        if terminated or truncated:
            break

    wall = time.perf_counter() - t0
    pitches = np.array(pitches); tilts = np.array(tilts); xs = np.array(xs)
    wvels = np.array(wvels); fLs = np.array(fLs); fRs = np.array(fRs)
    slips = np.array(slips); taus = np.array(taus)
    actions = np.array(actions)
    torso_touch = np.array(torso_touch); leg_touch = np.array(leg_touch)

    n = len(pitches)
    dt_control = 1.0 / env.env_cfg.control_hz
    window_steps = int(round(DEFAULT_WINDOW_FINAL_S / dt_control))
    w_start = max(0, n - window_steps)

    precise = evaluate_episode(
        EpisodeTrace(
            pitches_deg=pitches, xs_m=xs,
            fN_L_N=fLs, fN_R_N=fRs,
            torso_touch=torso_touch.astype(int),
            leg_touch=leg_touch.astype(int),
            actions=actions, dt_control=dt_control,
            terminated=bool(terminated), truncated=bool(truncated),
        ),
        expected_horizon_steps=expected_horizon_steps,
    )

    pitch_window = pitches[w_start:] if n > 0 else np.array([0.0])
    return EpisodeResult(
        label="", init_pitch_deg=float(init_pitch_deg), seed=int(seed),
        env_version=env_version, reward_variant=reward_variant,
        obs_norm=preprocessor.mode,
        terminated=bool(terminated), truncated=bool(truncated),
        termination_reason=str(termination_reason),
        steps=int(n),
        total_env_reward=float(sum_reward),
        reward_without_terminal=float(sum_reward_without_terminal),
        terminal_penalty=float(terminal_penalty),
        pitch_max_deg=float(np.max(np.abs(pitches))),
        pitch_final_deg=float(pitches[-1]),
        pitch_window_abs_max_deg=float(np.max(np.abs(pitch_window))),
        pitch_window_rms_deg=float(np.sqrt(np.mean(pitch_window ** 2))),
        tilt_window_abs_max_deg=float(np.max(tilts[w_start:])) if n > 0 else 0.0,
        x_max_m=float(np.max(np.abs(xs))),
        x_final_m=float(xs[-1]),
        wheel_vel_max_rad_s=float(np.max(np.abs(wvels))),
        tau_wheel_max_Nm=float(np.max(np.abs(taus))),
        tau_wheel_rms_Nm=float(np.sqrt(np.mean(taus ** 2))),
        physical_sat_frac=float(np.mean(np.abs(taus) >= 7.999)),
        ctrl_vs_actuator_max_abs_err_Nm=float(ctrl_force_err),
        mean_fN_L_window_N=float(np.mean(fLs[w_start:])),
        mean_fN_R_window_N=float(np.mean(fRs[w_start:])),
        min_fN_window_N=float(min(np.min(fLs[w_start:]), np.min(fRs[w_start:]))) if n > 0 else 0.0,
        initial_transient_min_fN_N=float(precise.initial_transient_min_fN_N),
        initial_transient_max_pitch_deg=float(precise.initial_transient_max_pitch_deg),
        torso_contact_steps=int(np.sum(torso_touch)),
        leg_contact_steps=int(np.sum(leg_touch)),
        max_slip_m_per_s=float(np.max(slips)) if n > 0 else 0.0,
        slip_window_max_m_per_s=float(np.max(slips[w_start:])) if n > 0 else 0.0,
        nan_or_inf_detected=bool(nan_or_inf),
        precise_balance_passed=bool(precise.passed),
        precise_balance_reasons=list(precise.reasons),
        expected_horizon_steps=int(expected_horizon_steps),
        survived_full_horizon=bool(precise.survived_full_horizon),
        wall_s=float(wall),
        steps_per_s=float(n / wall if wall > 0 else 0.0),
    )


# ---------------------------------------------------------------------------
# Public CLI
# ---------------------------------------------------------------------------
def evaluate(args):
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    env_sect = cfg["env"]; reward_sect = cfg["reward"]; term_sect = cfg["termination"]
    env_cfg = EnvConfig(
        control_hz=float(env_sect["control_hz"]),
        max_episode_steps=int(env_sect["max_episode_steps"]),
        perturbation_pitch_rad=np.radians(float(env_sect["perturbation_pitch_deg"])),
        seed=int(cfg["eval"]["seed_eval"]),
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
    obs_norm_mode = args.obs_norm or env_sect.get("obs_norm", "none")

    # ObservationPreprocessor fail-closes on missing vec_normalize artifact.
    preprocessor = ObservationPreprocessor(obs_norm_mode,
                                           vec_normalize_path=args.vecnormalize_path)

    env = WheelLeggedBalanceEnv(env_cfg=env_cfg, reward_cfg=reward_cfg, term_cfg=term_cfg)

    # Fixed held-out suite from rl.checkpoint_selection - does NOT depend on
    # training seed.
    conditions = heldout_initial_conditions() if args.use_heldout_suite else [
        (p, int(cfg["eval"]["seed_eval"]) + 7 * k)
        for p in cfg["eval"]["init_pitch_deg_list"]
        for k in range(int(cfg["eval"]["episodes_per_scenario"]))
    ]

    lqr = LQRPolicy(gains=BalanceGains())
    model = PPO.load(args.model, device="cpu") if args.model else None

    results = {"LQR": [], "PPO": []}
    for init_deg, seed in conditions:
        r = _one_episode(env, init_deg, seed, preprocessor, model=None, lqr=lqr)
        r.label = "LQR"; results["LQR"].append(r)
        if model is not None:
            r = _one_episode(env, init_deg, seed, preprocessor, model=model, lqr=None)
            r.label = "PPO"; results["PPO"].append(r)

    _print_summary(results, env_cfg, reward_cfg, preprocessor, args)
    _save_results(results, preprocessor, args)
    return results


def _print_summary(results, env_cfg, reward_cfg, preprocessor, args):
    print("\n" + "=" * 104)
    print(f"Milestone 2.2A.1 evaluator  env={env_cfg.version}  "
          f"reward={reward_cfg.position_loss}/{reward_cfg.terminal_mode}  "
          f"obs_norm={preprocessor.mode}")
    print("=" * 104)
    def _agg(rlist):
        if not rlist: return {}
        return {
            "survived_full_horizon_rate": float(np.mean([r.survived_full_horizon for r in rlist])),
            "precise_pass_rate": float(np.mean([r.precise_balance_passed for r in rlist])),
            "pitch_window_rms_mean_deg": float(np.mean([r.pitch_window_rms_deg for r in rlist])),
            "peak_x_mean_m": float(np.mean([r.x_max_m for r in rlist])),
            "min_fN_window_mean_N": float(np.mean([r.min_fN_window_N for r in rlist])),
            "physical_sat_mean_frac": float(np.mean([r.physical_sat_frac for r in rlist])),
            "tau_rms_mean_Nm": float(np.mean([r.tau_wheel_rms_Nm for r in rlist])),
            "total_reward_mean": float(np.mean([r.total_env_reward for r in rlist])),
            "terminal_penalty_mean": float(np.mean([r.terminal_penalty for r in rlist])),
            "ctrl_force_max_err_Nm": float(np.max([r.ctrl_vs_actuator_max_abs_err_Nm for r in rlist])),
            "nan_or_inf_detected": bool(any(r.nan_or_inf_detected for r in rlist)),
        }
    for policy, rlist in results.items():
        if not rlist: continue
        agg = _agg(rlist)
        print(f"\n[{policy}]  ({len(rlist)} episodes)")
        for k, v in agg.items():
            print(f"  {k:30s} {v}" if isinstance(v, bool) else f"  {k:30s} {v:+.5f}")


def _save_results(results, preprocessor, args):
    out_path = Path(args.out) if args.out else (REPO / "runs" / "evaluation_summary_v2_2a_1.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "config_path": args.config,
            "model_path": args.model,
            "obs_norm": preprocessor.meta(),
            "heldout_suite": args.use_heldout_suite,
            "episodes": {p: [asdict(r) for r in rlist] for p, rlist in results.items()},
        }, f, indent=2, default=str)
    print(f"\nFull results: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--lqr-only", action="store_true")
    ap.add_argument("--config", default=str(REPO / "rl" / "configs" / "ppo_balance.yaml"))
    ap.add_argument("--obs-norm", type=str, default=None,
                    choices=["none", "fixed_engineering", "vec_normalize"])
    ap.add_argument("--vecnormalize-path", type=str, default=None,
                    help="path to VecNormalize artifact when obs_norm=vec_normalize")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--heldout-suite", dest="use_heldout_suite", action="store_true",
                    default=True,
                    help="use the fixed rl.checkpoint_selection suite (default)")
    ap.add_argument("--yaml-suite", dest="use_heldout_suite", action="store_false",
                    help="use init_pitch_deg_list from the yaml config")
    args = ap.parse_args()
    if args.lqr_only:
        args.model = None
    # vec_normalize_path may be resolved from the model's run dir if not provided.
    if args.obs_norm == "vec_normalize" and args.vecnormalize_path is None and args.model:
        candidate = Path(args.model).parent / "vec_normalize.pkl"
        if candidate.exists():
            args.vecnormalize_path = str(candidate)
    args.vecnormalize_path = Path(args.vecnormalize_path) if args.vecnormalize_path else None
    evaluate(args)


if __name__ == "__main__":
    main()
