"""Reward and termination logic for WheelLegged-RL planar pitch balance.

All functions are pure numpy / python; no MuJoCo dependency so tests can
import this without a model. The environment hands over the measured state
and calls these functions to compute per-step reward plus the termination
conditions.

Each component is weighted by the config and logged separately in
``info["reward_components"]`` by the environment, so training curves can
diagnose which term dominated when the agent learns or fails to learn.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import NamedTuple

import numpy as np


# ---------------------------------------------------------------------------
# Config (defaults match rl/configs/ppo_balance.yaml; v2 revised variant
# overrides position_loss and terminal_mode via rl/configs/ppo_balance_v2.yaml)
# ---------------------------------------------------------------------------
@dataclass
class RewardConfig:
    # Per-component weights (always non-negative; cost terms are negated
    # inside compute_reward).
    w_alive: float = 1.0
    w_pitch: float = 20.0           # quadratic in pitch (rad^2)
    w_pitch_rate: float = 0.05
    w_position: float = 2.0         # quadratic in x (m^2) for position_loss="quad"
    w_wheel_speed: float = 0.001
    w_action: float = 0.01
    w_action_osc: float = 0.05
    wheel_speed_scale_rad_s: float = 10.0

    # --- Milestone 2.2A additions (do NOT change defaults of the fields
    # above; Milestone 2.1 checkpoints evaluate against these weights).
    #
    # position_loss:
    #   "quad"   : -w_position * x^2                        (M2.1 default)
    #   "huber"  : -w_position * huber(x, delta=huber_delta_m)
    position_loss: str = "quad"
    huber_delta_m: float = 0.05     # ~5 cm dead-zone before linear region

    # terminal_mode is interpreted by the env (not compute_reward), but is
    # stored on the reward config so experiments carry one coherent reward
    # specification.
    #   "legacy"  : forfeit all remaining alive bonus      (M2.1 default, discontinuity)
    #   "bounded" : fixed penalty of magnitude terminal_penalty_bounded
    #   "scaled"  : terminal_penalty_bounded * remaining_frac
    terminal_mode: str = "legacy"
    terminal_penalty_bounded: float = 20.0


@dataclass
class TerminationConfig:
    # Fall detection by tilt angle of the body +z from world +z.
    tilt_fall_rad: float = np.radians(20.0)      # 20 deg
    # Non-wheel body ground support -> immediate termination.
    body_support_terminates: bool = True
    # Joints must stay within [lo - margin, hi + margin]. If model says
    # hip [-1.0, 1.5] and margin 0.1, env fails if hip < -1.1 or > 1.6.
    joint_margin: float = 0.1
    # If BOTH wheels are off the ground for more than this many consecutive
    # control cycles, terminate. Codex noted brief unloadings during
    # successful recoveries; the window must be long enough to tolerate those.
    both_wheels_off_cycles: int = 10             # 0.1 s at 100 Hz


# ---------------------------------------------------------------------------
# Per-step computation
# ---------------------------------------------------------------------------
class RewardComponents(NamedTuple):
    alive: float
    pitch: float
    pitch_rate: float
    position: float
    wheel_speed: float
    action: float
    action_osc: float
    total: float


def _position_loss(cfg: RewardConfig, x: float) -> float:
    """Return the NEGATIVE cost contribution of the position term.

    Modes:
      "quad"   : -w_position * x^2        (M2.1 default, quadratic everywhere)
      "huber"  : -w_position * huber(x, delta)  where
                     huber(x, d) = 0.5 x^2                if |x| <= d
                                 = d (|x| - 0.5 d)        if |x| >  d

    CAUTION (Codex M2.2A.1): "huber" is NOT a quadratic-scaled replacement;
    it grows LINEARLY beyond the delta threshold whereas "quad" grows
    quadratically. Concrete numbers at w_position = 2.0, delta = 0.05 m:

       |x| (m)  |  quad cost   huber cost   huber/quad
       --------+------------------------------------
         0.05  |     0.0050     0.0050          1.00
         0.10  |     0.0200     0.0075          0.38
         0.50  |     0.5000     0.0475          0.10
         1.00  |     2.0000     0.0975          0.05

    Picking "huber" INTENTIONALLY lowers the penalty on large drifts in
    exchange for a smoother gradient near zero. Use it only when this
    trade-off is the hypothesis you want to test; do NOT pair it with
    other reward changes in the same ablation arm.
    """
    if cfg.position_loss == "quad":
        return -cfg.w_position * (x ** 2)
    if cfg.position_loss == "huber":
        d = cfg.huber_delta_m
        ax = abs(x)
        if ax <= d:
            huber = 0.5 * x * x
        else:
            huber = d * (ax - 0.5 * d)
        return -cfg.w_position * huber
    raise ValueError(f"unknown position_loss: {cfg.position_loss}")


def compute_reward(
    cfg: RewardConfig,
    *,
    pitch: float,
    pitch_rate: float,
    x: float,
    wheel_vel_mean: float,
    action: float,
    prev_action: float,
) -> RewardComponents:
    """Compute reward components and total. Costs enter with NEGATIVE sign."""
    r_alive = +cfg.w_alive
    r_pitch = -cfg.w_pitch * (pitch ** 2)
    r_pitch_rate = -cfg.w_pitch_rate * (pitch_rate ** 2)
    r_position = _position_loss(cfg, x)
    r_wheel = -cfg.w_wheel_speed * (
        np.tanh(wheel_vel_mean / cfg.wheel_speed_scale_rad_s) ** 2
    ) * (cfg.wheel_speed_scale_rad_s ** 2)
    r_action = -cfg.w_action * (action ** 2)
    r_action_osc = -cfg.w_action_osc * ((action - prev_action) ** 2)

    total = float(r_alive + r_pitch + r_pitch_rate + r_position + r_wheel + r_action + r_action_osc)
    return RewardComponents(
        alive=float(r_alive),
        pitch=float(r_pitch),
        pitch_rate=float(r_pitch_rate),
        position=float(r_position),
        wheel_speed=float(r_wheel),
        action=float(r_action),
        action_osc=float(r_action_osc),
        total=total,
    )


# ---------------------------------------------------------------------------
# Termination
# ---------------------------------------------------------------------------
@dataclass
class TerminationResult:
    terminated: bool
    reason: str      # "" if not terminated


def check_termination(
    cfg: TerminationConfig,
    *,
    tilt_from_vertical_rad: float,
    torso_in_contact: bool,
    joint_violations: list,
    both_wheels_off_counter: int,
) -> TerminationResult:
    """Return (terminated, reason)."""
    if tilt_from_vertical_rad > cfg.tilt_fall_rad:
        return TerminationResult(
            True, f"tilt={np.degrees(tilt_from_vertical_rad):.2f}deg>{np.degrees(cfg.tilt_fall_rad):.1f}deg"
        )
    if cfg.body_support_terminates and torso_in_contact:
        return TerminationResult(True, "torso_contacted_floor")
    if joint_violations:
        return TerminationResult(True, f"joint_outside_limit({','.join(joint_violations)})")
    if both_wheels_off_counter > cfg.both_wheels_off_cycles:
        return TerminationResult(
            True, f"both_wheels_off_for_{both_wheels_off_counter}_cycles"
        )
    return TerminationResult(False, "")


def to_dict_components(rc: RewardComponents) -> dict:
    return rc._asdict()
