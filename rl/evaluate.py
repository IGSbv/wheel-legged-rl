"""Milestone 2.2A evaluator with corrected metric accounting.

Fixes vs. Milestone 2.1 evaluator:
  1. Use the actual (terminated, truncated) returned by env.step().
  2. Accumulate the actual per-step reward from env (not a reconstructed
     sum of component means), and log the terminal penalty separately.
  3. Use info['wheel_tau_Nm'] and info['action_normalised'] for torques
     and actions; separately report info['action_was_clipped'] percentages.
  4. Wheel velocity is obs[4] directly (mean of wheel_L, wheel_R).  The
     M2.1 evaluator multiplied by 2 - that was the doubling bug.
  5. Contact forces are the world +Z projection returned by the env's
     _classified_contacts helper, not raw contact-frame scalars.
  6. Contact classification uses the explicit (floor, wheel)/ (floor, torso)/
     (floor, leg) pair test from the env, not a termination-reason string.
  7. Substep events (torso touches between the five physics substeps) are
     observed via info['substep_events'].
  8. Contact-point slip is computed with the full rigid-body velocity at
     the contact point:  v_contact = v_center + omega x (contact - center).
  9. Every rollout verifies control-vs-actuator-force agreement (max |delta|
     reported).
 10. Finite-check on obs/reward/info every step; any NaN/Inf becomes a hard
     failure in the test suite.

LQR baseline and PPO model are evaluated through the SAME env interface,
same seeds, same initial conditions. Evaluation always runs on the
corrected v2 env.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import psutil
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
from rl.success_criteria import EpisodeTrace, evaluate_episode


WEIGHT_N = 8.0 * 9.81
WHEEL_TORQUE_MAX = 8.0


@dataclass
class EpisodeResult:
    label: str                       # "LQR" or "PPO"
    init_pitch_deg: float
    seed: int
    env_version: str
    reward_variant: str
    obs_norm: str

    # Core flags (preserved from env, not reconstructed)
    terminated: bool
    truncated: bool
    termination_reason: str

    # Accounting
    steps: int
    total_reward: float              # exact sum of env rewards (incl. terminal_penalty)
    reward_without_terminal: float   # total_reward - terminal_penalty
    terminal_penalty: float
    sum_components: dict             # per-component sum over the episode

    # Motion
    pitch_max_deg: float
    pitch_final_deg: float
    pitch_last2p5s_abs_max_deg: float
    tilt_max_deg: float
    tilt_last2p5s_abs_max_deg: float
    x_max_m: float
    x_final_m: float
    wheel_vel_max_rad_s: float
    wheel_vel_final_rad_s: float

    # Actuation
    tau_wheel_max_Nm: float
    ppo_action_clip_frac: float        # fraction of steps with |raw action| > 1
    physical_sat_frac: float           # fraction of steps with |tau| >= 7.999 Nm
    ctrl_vs_actuator_max_abs_err_Nm: float  # verification

    # Contacts
    mean_fN_L_last2p5s_N: float
    mean_fN_R_last2p5s_N: float
    min_fN_each_wheel_last2p5s_N: float
    torso_contact_steps: int
    leg_contact_steps: int

    # Slip and traction
    max_slip_m_per_s: float
    slip_last2p5s_max_m_per_s: float

    # Numerical
    nan_or_inf_detected: bool
    finite_checks_passed: int

    # Precise success
    precise_balance_passed: bool
    precise_balance_reasons: list

    # Wall / throughput
    wall_s: float
    steps_per_s: float


def _measure_contact_slip(model, data, wheel_geom_name) -> float:
    """Contact-point slip magnitude for a wheel: |v_center + ω × (p_c - p_center)|
    projected onto the floor tangent plane."""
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
        tan1 = frame[1]; tan2 = frame[2]
        slip = float(np.hypot(np.dot(v_at_contact, tan1), np.dot(v_at_contact, tan2)))
        max_slip = max(max_slip, slip)
    return max_slip


def _load_ppo_with_normalize(model_path: Path, vec_env, vec_normalize_path: Optional[Path]):
    """Load PPO model and (optionally) VecNormalize stats. Normalize frozen."""
    model = PPO.load(str(model_path), device="cpu", env=vec_env)
    if vec_normalize_path and Path(vec_normalize_path).exists():
        vec_env = VecNormalize.load(str(vec_normalize_path), vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        model.set_env(vec_env)
    return model, vec_env


def _one_episode(env, policy_fn, init_pitch_deg, seed,
                 obs_norm_mode: str, model=None) -> EpisodeResult:
    obs, info_reset = env.reset(seed=seed, options={"init_pitch_rad": np.radians(init_pitch_deg)})
    env_version = info_reset.get("env_version", env.env_cfg.version)
    reward_variant = getattr(env.reward_cfg, "position_loss", "quad") + "/" + \
                     getattr(env.reward_cfg, "terminal_mode", "legacy")

    pitches = []; tilts = []; xs = []; wvels = []; actions = []; actions_raw = []
    fLs = []; fRs = []; slips = []; taus = []
    torso_touch = []; leg_touch = []
    comps_accum = {k: 0.0 for k in ("alive","pitch","pitch_rate","position","wheel_speed","action","action_osc")}
    nan_or_inf = False; finite_ok = 0
    ctrl_force_err = 0.0
    terminal_penalty = 0.0
    sum_reward = 0.0
    sum_reward_without_terminal = 0.0

    t0 = time.perf_counter()
    terminated = False; truncated = False; termination_reason = ""
    while True:
        if model is not None:
            if obs_norm_mode == "fixed_engineering":
                obs_in = apply_fixed_engineering(obs)
            else:
                obs_in = obs
            a_arr, _ = model.predict(obs_in, deterministic=True)
            a_arr = np.asarray(a_arr, dtype=np.float32).reshape(-1)
        else:
            a_arr = policy_fn(obs)
            a_arr = np.asarray(a_arr, dtype=np.float32).reshape(-1)

        obs, r, terminated, truncated, info = env.step(a_arr)

        if not np.all(np.isfinite(obs)) or not np.isfinite(r):
            nan_or_inf = True
        else:
            finite_ok += 1

        sum_reward += float(r)
        term_pen = float(info.get("terminal_penalty", 0.0))
        sum_reward_without_terminal += float(r) - term_pen
        terminal_penalty += term_pen

        comps = info["reward_components"]
        for k in comps_accum:
            comps_accum[k] += float(comps[k])

        pitches.append(float(info["pitch_deg"]))
        tilts.append(float(info["tilt_deg"]))
        xs.append(float(env.data.qpos[0]))
        wvels.append(float(obs[4]))   # NOT doubled
        actions.append(float(info["action_normalised"]))
        actions_raw.append(float(info["action_raw_pre_clip"]))
        fLs.append(float(info["fN_L_N"]))
        fRs.append(float(info["fN_R_N"]))
        taus.append(float(info["wheel_tau_Nm"]))
        torso_touch.append(bool(info["torso_contact"]) or bool(info["substep_events"]["torso_contact_ever"]))
        leg_touch.append(bool(info["leg_contact"]) or bool(info["substep_events"]["leg_contact_ever"]))

        # Slip at contact point (post-substep state).
        slip_L = _measure_contact_slip(env.model, env.data, "wheel_left_geom")
        slip_R = _measure_contact_slip(env.model, env.data, "wheel_right_geom")
        slips.append(max(slip_L, slip_R))

        # ctrl vs actuator_force agreement
        fL_a = float(info["actuator_force_wheel_L"])
        fR_a = float(info["actuator_force_wheel_R"])
        err = max(abs(fL_a - taus[-1]), abs(fR_a - taus[-1]))
        ctrl_force_err = max(ctrl_force_err, err)

        termination_reason = info.get("termination_reason", "") or termination_reason
        if terminated or truncated:
            break

    wall = time.perf_counter() - t0
    pitches = np.array(pitches); tilts = np.array(tilts); xs = np.array(xs)
    wvels = np.array(wvels); fLs = np.array(fLs); fRs = np.array(fRs)
    slips = np.array(slips); taus = np.array(taus)
    actions = np.array(actions); actions_raw = np.array(actions_raw)
    torso_touch = np.array(torso_touch); leg_touch = np.array(leg_touch)

    n = len(pitches)
    dt_control = 1.0 / env.env_cfg.control_hz
    window_steps = int(2.5 / dt_control)
    w_start = max(0, n - window_steps)

    precise = evaluate_episode(
        EpisodeTrace(
            pitches_deg=pitches, xs_m=xs,
            fN_L_N=fLs, fN_R_N=fRs,
            torso_touch=torso_touch.astype(int),
            leg_touch=leg_touch.astype(int),
            actions=actions, dt_control=dt_control,
            terminated=bool(terminated), truncated=bool(truncated),
        )
    )

    return EpisodeResult(
        label=info.get("label", ""),   # set by caller
        init_pitch_deg=float(init_pitch_deg), seed=int(seed),
        env_version=env_version,
        reward_variant=reward_variant,
        obs_norm=obs_norm_mode,
        terminated=bool(terminated), truncated=bool(truncated),
        termination_reason=str(termination_reason),
        steps=int(n),
        total_reward=float(sum_reward),
        reward_without_terminal=float(sum_reward_without_terminal),
        terminal_penalty=float(terminal_penalty),
        sum_components={k: float(v) for k, v in comps_accum.items()},
        pitch_max_deg=float(np.max(np.abs(pitches))),
        pitch_final_deg=float(pitches[-1]),
        pitch_last2p5s_abs_max_deg=float(np.max(np.abs(pitches[w_start:]))),
        tilt_max_deg=float(np.max(tilts)),
        tilt_last2p5s_abs_max_deg=float(np.max(tilts[w_start:])),
        x_max_m=float(np.max(np.abs(xs))),
        x_final_m=float(xs[-1]),
        wheel_vel_max_rad_s=float(np.max(np.abs(wvels))),
        wheel_vel_final_rad_s=float(wvels[-1]),
        tau_wheel_max_Nm=float(np.max(np.abs(taus))),
        ppo_action_clip_frac=float(np.mean(np.abs(actions_raw) > 1.0)),
        physical_sat_frac=float(np.mean(np.abs(taus) >= 7.999)),
        ctrl_vs_actuator_max_abs_err_Nm=float(ctrl_force_err),
        mean_fN_L_last2p5s_N=float(np.mean(fLs[w_start:])),
        mean_fN_R_last2p5s_N=float(np.mean(fRs[w_start:])),
        min_fN_each_wheel_last2p5s_N=float(min(np.min(fLs[w_start:]), np.min(fRs[w_start:]))),
        torso_contact_steps=int(np.sum(torso_touch)),
        leg_contact_steps=int(np.sum(leg_touch)),
        max_slip_m_per_s=float(np.max(slips)),
        slip_last2p5s_max_m_per_s=float(np.max(slips[w_start:])),
        nan_or_inf_detected=bool(nan_or_inf),
        finite_checks_passed=int(finite_ok),
        precise_balance_passed=bool(precise.passed),
        precise_balance_reasons=list(precise.reasons),
        wall_s=float(wall),
        steps_per_s=float(n / wall if wall > 0 else 0.0),
    )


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
    reward_cfg = RewardConfig(**{k: v for k, v in reward_sect.items() if k in RewardConfig.__dataclass_fields__})
    term_cfg = TerminationConfig(
        tilt_fall_rad=np.radians(float(term_sect["tilt_fall_deg"])),
        body_support_terminates=bool(term_sect["body_support_terminates"]),
        joint_margin=float(term_sect["joint_margin_rad"]),
        both_wheels_off_cycles=int(term_sect["both_wheels_off_cycles"]),
    )
    obs_norm_mode = args.obs_norm or env_sect.get("obs_norm", "none")

    env = WheelLeggedBalanceEnv(env_cfg=env_cfg, reward_cfg=reward_cfg, term_cfg=term_cfg)

    init_list = cfg["eval"]["init_pitch_deg_list"]
    episodes_per = int(cfg["eval"]["episodes_per_scenario"])
    seed_eval = int(cfg["eval"]["seed_eval"])

    policies = {}
    policies["LQR"] = (lambda obs: LQRPolicy(gains=BalanceGains()).predict(obs))
    model = None
    if args.model:
        print(f"[evaluate] loading PPO model: {args.model}")
        # No vec env needed if we only call .predict on raw obs; obs_norm_mode
        # handles any scaling before predict.
        model = PPO.load(args.model, device="cpu")

    results = {"LQR": [], "PPO": []}
    for init_deg in init_list:
        for ep_i in range(episodes_per):
            seed = seed_eval + 7 * ep_i
            # LQR
            res = _one_episode(env, policies["LQR"], init_deg, seed, obs_norm_mode, model=None)
            res.label = "LQR"
            results["LQR"].append(res)
            # PPO (if provided)
            if model is not None:
                res = _one_episode(env, None, init_deg, seed, obs_norm_mode, model=model)
                res.label = "PPO"
                results["PPO"].append(res)

    # Print summary.
    def _agg(rlist):
        if not rlist: return {}
        return {
            "survive_full_horizon_rate": float(np.mean([r.truncated and not r.terminated for r in rlist])),
            "precise_pass_rate": float(np.mean([r.precise_balance_passed for r in rlist])),
            "pitch_window_mean_deg": float(np.mean([r.pitch_last2p5s_abs_max_deg for r in rlist])),
            "x_peak_mean_m": float(np.mean([r.x_max_m for r in rlist])),
            "min_fN_window_mean_N": float(np.mean([r.min_fN_each_wheel_last2p5s_N for r in rlist])),
            "physical_sat_mean_frac": float(np.mean([r.physical_sat_frac for r in rlist])),
            "ppo_clip_mean_frac": float(np.mean([r.ppo_action_clip_frac for r in rlist])),
            "total_reward_mean": float(np.mean([r.total_reward for r in rlist])),
            "terminal_penalty_mean": float(np.mean([r.terminal_penalty for r in rlist])),
            "ctrl_force_max_err_Nm": float(np.max([r.ctrl_vs_actuator_max_abs_err_Nm for r in rlist])),
            "max_slip_m_per_s": float(np.max([r.max_slip_m_per_s for r in rlist])),
            "nan_or_inf_detected": bool(any(r.nan_or_inf_detected for r in rlist)),
        }

    print("\n" + "=" * 100)
    print(f"Milestone 2.2A evaluator  env={env_cfg.version}  reward={reward_cfg.position_loss}/{reward_cfg.terminal_mode}  obs_norm={obs_norm_mode}")
    print("=" * 100)
    agg = {k: _agg(v) for k, v in results.items() if v}
    for policy, stats in agg.items():
        print(f"\n[{policy}]  ({len(results[policy])} episodes)")
        for k, v in stats.items():
            if isinstance(v, float):
                print(f"  {k:30s} {v:+.5f}")
            else:
                print(f"  {k:30s} {v}")

    # Per-scenario precise table.
    print("\nPer-scenario precise-balance table:")
    print(f"{'policy':6s} {'init':>5s} {'survive%':>9s} {'precise%':>9s} {'pitch_win':>10s} {'x_peak':>8s} {'min_fN':>8s} {'sat%':>6s} {'rew/ep':>9s}")
    for policy, rlist in results.items():
        if not rlist: continue
        by_init = {}
        for r in rlist: by_init.setdefault(r.init_pitch_deg, []).append(r)
        for init_deg, lst in sorted(by_init.items(), key=lambda kv: kv[0]):
            sv = np.mean([r.truncated and not r.terminated for r in lst])
            pp = np.mean([r.precise_balance_passed for r in lst])
            pw = np.mean([r.pitch_last2p5s_abs_max_deg for r in lst])
            xp = np.mean([r.x_max_m for r in lst])
            fN = np.mean([r.min_fN_each_wheel_last2p5s_N for r in lst])
            sat = np.mean([r.physical_sat_frac for r in lst])
            rew = np.mean([r.total_reward for r in lst])
            print(f"{policy:6s} {init_deg:+5.1f} {sv*100:>8.1f}% {pp*100:>8.1f}% "
                  f"{pw:+10.3f} {xp:+8.3f} {fN:+8.2f} {sat*100:>5.1f}% {rew:+9.2f}")

    out_path = Path(args.out) if args.out else (REPO / "runs" / "evaluation_summary_v2.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config_path": args.config,
        "model_path": args.model,
        "env_version": env_cfg.version,
        "reward_variant": f"{reward_cfg.position_loss}/{reward_cfg.terminal_mode}",
        "obs_norm": obs_norm_mode,
        "aggregate": agg,
        "episodes": {p: [asdict(r) for r in rlist] for p, rlist in results.items()},
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"\nFull results: {out_path}")
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--lqr-only", action="store_true")
    ap.add_argument("--config", default=str(REPO / "rl" / "configs" / "ppo_balance.yaml"))
    ap.add_argument("--obs-norm", type=str, default=None, choices=["none", "fixed_engineering"],
                    help="override obs normalization mode for this evaluation")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    if args.lqr_only:
        args.model = None
    evaluate(args)


if __name__ == "__main__":
    main()
