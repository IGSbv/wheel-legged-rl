"""Evaluate learned PPO policy vs. the validated LQR baseline.

Runs each policy through the SAME env interface, at the SAME initial
conditions, with the SAME seeds, and reports:

  - survival (terminated vs truncated)
  - max / final / settled pitch error
  - torso drift
  - wheel velocity envelope
  - applied torque and saturation fraction
  - wheel-support (per-wheel Fn mean / min over the settled window)
  - non-wheel body support (yes/no)
  - reward components (mean per step)
  - sim steps per second

Usage:
    .venv-rl/bin/python -m rl.evaluate --model runs/pilot_XXX/model_final.zip
    .venv-rl/bin/python -m rl.evaluate --lqr-only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import psutil
import yaml

os.environ.setdefault("MUJOCO_GL", "disable")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch
from stable_baselines3 import PPO

from controllers.balance_controller import BalanceGains
from rl.envs import WheelLeggedBalanceEnv, EnvConfig
from rl.policies import LQRPolicy
from rl.rewards import RewardConfig, TerminationConfig


WEIGHT_N = 8.0 * 9.81


@dataclass
class EvalResult:
    label: str
    init_pitch_deg: float
    steps: int
    terminated: bool
    truncated: bool
    termination_reason: str
    total_reward: float
    pitch_max_deg: float
    pitch_final_deg: float
    pitch_settled_max_deg: float   # abs max over the SECOND half of the episode
    tilt_max_deg: float
    tilt_settled_max_deg: float
    x_max_m: float
    x_final_m: float
    wheel_vel_max_rad_s: float
    tau_wheel_max_Nm: float
    tau_wheel_sat_frac: float
    mean_fN_left_settled_N: float
    mean_fN_right_settled_N: float
    min_fN_each_wheel_settled_N: float
    torso_contact_ever: bool
    reward_components_mean: dict
    steps_per_second_sim: float


def _run_episode(env, policy_fn, init_pitch_deg, seed):
    """Run one episode. policy_fn(obs) -> np.array shape (1,) in [-1,1]."""
    obs, info = env.reset(seed=seed, options={"init_pitch_rad": np.radians(init_pitch_deg)})
    pitches = []; tilts = []; xs = []; wvels = []; taus = []; fLs = []; fRs = []
    comps_accum = {}
    torso_contact = False
    t0 = time.perf_counter()
    while True:
        a = policy_fn(obs)
        obs, r, term, trunc, info = env.step(a)
        pitches.append(info["pitch_deg"])
        tilts.append(info["tilt_deg"])
        xs.append(obs[2])  # x from observation
        wvels.append(float(obs[4]) * 2.0)  # obs[4] is mean wheel vel
        taus.append(info["wheel_tau_Nm"])
        fLs.append(info["fN_L_N"]); fRs.append(info["fN_R_N"])
        if info["fN_L_N"] < 1e-3 and info["fN_R_N"] < 1e-3:
            pass   # brief liftoff OK; termination counter handles prolonged ones
        if "termination_reason" in info and ("torso" in info["termination_reason"]):
            torso_contact = True
        for k, v in info["reward_components"].items():
            if k == "total":   # exclude total; we recompute it as the sum
                continue
            comps_accum.setdefault(k, []).append(v)
        if term or trunc:
            break
    wall = time.perf_counter() - t0
    pitches = np.array(pitches); tilts = np.array(tilts); xs = np.array(xs)
    wvels = np.array(wvels); taus = np.array(taus)
    fLs = np.array(fLs); fRs = np.array(fRs)

    half = len(pitches) // 2
    settled_max = float(np.max(np.abs(pitches[half:]))) if len(pitches) > 1 else float(pitches[-1])
    settled_tilt = float(np.max(tilts[half:])) if len(tilts) > 1 else float(tilts[-1])
    fL_mean = float(np.mean(fLs[half:])) if len(fLs) > 1 else 0.0
    fR_mean = float(np.mean(fRs[half:])) if len(fRs) > 1 else 0.0
    min_fN = float(min(np.min(fLs[half:]), np.min(fRs[half:]))) if len(fLs) > 1 else 0.0
    sat_frac = float(np.mean(np.abs(taus) >= 7.999))

    reward_means = {k: float(np.mean(v)) for k, v in comps_accum.items()}

    return dict(
        pitches=pitches, tilts=tilts, xs=xs, wvels=wvels, taus=taus,
        fLs=fLs, fRs=fRs,
        settled_max=settled_max, settled_tilt=settled_tilt,
        fL_mean=fL_mean, fR_mean=fR_mean, min_fN=min_fN, sat_frac=sat_frac,
        reward_means=reward_means, wall=wall,
        term_reason=info.get("termination_reason", ""),
        torso_contact=torso_contact,
    )


def _summarise(label, result, init_pitch_deg, total_reward, term, trunc, n_steps):
    return EvalResult(
        label=label, init_pitch_deg=init_pitch_deg, steps=n_steps,
        terminated=bool(term), truncated=bool(trunc),
        termination_reason=result["term_reason"],
        total_reward=float(total_reward),
        pitch_max_deg=float(np.max(np.abs(result["pitches"]))),
        pitch_final_deg=float(result["pitches"][-1]),
        pitch_settled_max_deg=float(result["settled_max"]),
        tilt_max_deg=float(np.max(result["tilts"])),
        tilt_settled_max_deg=float(result["settled_tilt"]),
        x_max_m=float(np.max(np.abs(result["xs"]))),
        x_final_m=float(result["xs"][-1]),
        wheel_vel_max_rad_s=float(np.max(np.abs(result["wvels"]))),
        tau_wheel_max_Nm=float(np.max(np.abs(result["taus"]))),
        tau_wheel_sat_frac=float(result["sat_frac"]),
        mean_fN_left_settled_N=float(result["fL_mean"]),
        mean_fN_right_settled_N=float(result["fR_mean"]),
        min_fN_each_wheel_settled_N=float(result["min_fN"]),
        torso_contact_ever=bool(result["torso_contact"]),
        reward_components_mean=result["reward_means"],
        steps_per_second_sim=float(n_steps / result["wall"]),
    )


def evaluate(args):
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Build env (single, for deterministic eval).
    env_sect = cfg["env"]; reward_sect = cfg["reward"]; term_sect = cfg["termination"]
    env = WheelLeggedBalanceEnv(
        env_cfg=EnvConfig(
            control_hz=float(env_sect["control_hz"]),
            max_episode_steps=int(env_sect["max_episode_steps"]),
            perturbation_pitch_rad=np.radians(float(env_sect["perturbation_pitch_deg"])),
            seed=int(cfg["eval"]["seed_eval"]),
        ),
        reward_cfg=RewardConfig(**reward_sect),
        term_cfg=TerminationConfig(
            tilt_fall_rad=np.radians(float(term_sect["tilt_fall_deg"])),
            body_support_terminates=bool(term_sect["body_support_terminates"]),
            joint_margin=float(term_sect["joint_margin_rad"]),
            both_wheels_off_cycles=int(term_sect["both_wheels_off_cycles"]),
        ),
    )

    init_list = cfg["eval"]["init_pitch_deg_list"]
    episodes = int(cfg["eval"]["episodes_per_scenario"])
    seed_eval = int(cfg["eval"]["seed_eval"])

    policies = {}
    policies["LQR"] = (lambda obs: LQRPolicy(gains=BalanceGains()).predict(obs))
    if args.model:
        print(f"Loading PPO model: {args.model}")
        ppo = PPO.load(args.model, device="cpu")
        def ppo_pred(obs):
            a, _ = ppo.predict(obs, deterministic=True)
            return a.astype(np.float32)
        policies["PPO"] = ppo_pred

    all_results = {k: [] for k in policies}

    for init_deg in init_list:
        for ep_i in range(episodes):
            for pname, pfn in policies.items():
                res_dict = _run_episode(env, pfn, init_deg, seed=seed_eval + 7 * ep_i)
                pitches = res_dict["pitches"]
                n_steps = len(pitches)
                # Sum reward components per-step means times steps = approx total.
                # 'total' component is NOT in the per-component dict; recompute.
                comp_sum_per_step = sum(res_dict["reward_means"].values())
                total_r = comp_sum_per_step * n_steps
                term = (res_dict["term_reason"] != "")
                trunc = not term
                r = _summarise(pname, res_dict, init_deg, total_r, term, trunc, n_steps)
                all_results[pname].append(r)

    # Print summary table.
    print("\n" + "=" * 100)
    print(f"Evaluation summary: {episodes} episodes per scenario, seed_eval={seed_eval}")
    print("=" * 100)
    print(f"{'policy':6s} {'init':>5s} {'survive%':>8s} {'max_p':>7s} {'set_p':>7s} {'drift':>7s} "
          f"{'tau_max':>8s} {'sat%':>6s} {'fN_min':>7s} {'torso':>6s} {'rew/step':>9s}")
    summaries = {}
    for pname, rlist in all_results.items():
        by_init = {}
        for r in rlist:
            by_init.setdefault(r.init_pitch_deg, []).append(r)
        for init_deg, episodes_r in sorted(by_init.items(), key=lambda kv: kv[0]):
            survive = np.mean([e.truncated and not e.terminated for e in episodes_r])
            avg_max_p = np.mean([e.pitch_max_deg for e in episodes_r])
            avg_set_p = np.mean([e.pitch_settled_max_deg for e in episodes_r])
            avg_drift = np.mean([e.x_max_m for e in episodes_r])
            avg_tau = np.mean([e.tau_wheel_max_Nm for e in episodes_r])
            avg_sat = np.mean([e.tau_wheel_sat_frac for e in episodes_r])
            avg_fN = np.mean([e.min_fN_each_wheel_settled_N for e in episodes_r])
            any_torso = any(e.torso_contact_ever for e in episodes_r)
            avg_rew_per_step = np.mean([e.total_reward / max(1, e.steps) for e in episodes_r])
            print(f"{pname:6s} {init_deg:+5.1f} {survive*100:>7.1f}% {avg_max_p:+7.2f} {avg_set_p:+7.2f} "
                  f"{avg_drift:+7.3f} {avg_tau:+8.2f} {avg_sat*100:>5.1f}% {avg_fN:+7.2f} "
                  f"{'YES' if any_torso else '  -':>6s} {avg_rew_per_step:+9.3f}")
            summaries[f"{pname}_init_{init_deg:+.1f}"] = dict(
                survive_rate=float(survive), avg_max_pitch_deg=float(avg_max_p),
                avg_settled_pitch_deg=float(avg_set_p), avg_drift_m=float(avg_drift),
                avg_tau_max=float(avg_tau), avg_sat_frac=float(avg_sat),
                avg_min_fN=float(avg_fN), torso_contact=bool(any_torso),
                avg_rew_per_step=float(avg_rew_per_step),
            )

    out_path = Path(args.out) if args.out else (REPO / "runs" / "evaluation_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "config_path": args.config,
            "model_path": args.model,
            "policies": list(policies.keys()),
            "per_scenario": summaries,
            "all_episodes": {
                p: [asdict(r) for r in rlist] for p, rlist in all_results.items()
            },
        }, f, indent=2, default=str)
    print(f"\nFull results JSON: {out_path}")
    return summaries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None, help="path to PPO model.zip")
    ap.add_argument("--lqr-only", action="store_true", help="evaluate only LQR")
    ap.add_argument("--config", default=str(REPO / "rl" / "configs" / "ppo_balance.yaml"))
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    if args.lqr_only:
        args.model = None
    evaluate(args)


if __name__ == "__main__":
    main()
