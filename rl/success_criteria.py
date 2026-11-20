"""Milestone 2.2A precise balance success criteria.

A PASS requires ALL of:
  * episode completes the full horizon (truncated==True, terminated==False),
  * no torso-ground contact during any step (incl. mid-substep events),
  * no leg-ground contact during any step (incl. mid-substep events),
  * both wheels loaded >= 5% of mg each on EVERY step in the final 2.5 s,
  * |pitch| <= 1 deg on EVERY step of the final 2.5 s,
  * peak |x| across the WHOLE episode <= 0.10 m.

These are physical acceptance criteria applied to any policy (LQR, PPO,
anything). They are NOT the same as the reward formulation and are NOT
used to shape training - they only grade an evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class EpisodeTrace:
    """Per-step traces used to grade a single evaluation episode."""
    pitches_deg: np.ndarray
    xs_m:        np.ndarray
    fN_L_N:      np.ndarray
    fN_R_N:      np.ndarray
    torso_touch: np.ndarray            # 1 if torso contacted floor (including substeps)
    leg_touch:   np.ndarray            # 1 if any leg contacted floor
    actions:     np.ndarray            # normalised [-1, +1]
    dt_control:  float                 # 1/control_hz, seconds
    terminated:  bool
    truncated:   bool


@dataclass
class SuccessResult:
    passed: bool
    reasons: list
    survived_full_horizon: bool
    peak_pitch_window_deg: float
    peak_x_m: float
    min_fN_each_wheel_window_N: float
    torso_touch_ever: bool
    leg_touch_ever: bool
    settling_time_s: float             # when |pitch| first stays within band


def evaluate_episode(trace: EpisodeTrace,
                     *, window_final_s: float = 2.5,
                     pitch_band_deg: float = 1.0,
                     drift_cap_m: float = 0.10,
                     wheel_load_frac_mg: float = 0.05,
                     mg_N: float = 8.0 * 9.81) -> SuccessResult:
    reasons = []
    n = len(trace.pitches_deg)
    if n == 0:
        return SuccessResult(False, ["empty episode"], False, 0.0, 0.0, 0.0,
                             False, False, float("inf"))
    window_steps = int(window_final_s / trace.dt_control)
    window_start = max(0, n - window_steps)

    pitches_window = trace.pitches_deg[window_start:]
    xs_full = trace.xs_m
    fL_window = trace.fN_L_N[window_start:]
    fR_window = trace.fN_R_N[window_start:]

    survived_full_horizon = trace.truncated and not trace.terminated
    if not survived_full_horizon:
        reasons.append(f"did_not_survive(terminated={trace.terminated},truncated={trace.truncated})")

    peak_pitch_window = float(np.max(np.abs(pitches_window))) if len(pitches_window) else float("inf")
    if peak_pitch_window > pitch_band_deg:
        reasons.append(f"pitch_window={peak_pitch_window:.3f}deg>{pitch_band_deg:.2f}")

    peak_x = float(np.max(np.abs(xs_full)))
    if peak_x > drift_cap_m:
        reasons.append(f"peak_x={peak_x*1000:.1f}mm>{drift_cap_m*1000:.0f}")

    thresh = wheel_load_frac_mg * mg_N
    min_fN = float(min(np.min(fL_window), np.min(fR_window))) if len(fL_window) else 0.0
    if min_fN < thresh:
        reasons.append(f"min_per_wheel_fN={min_fN:.2f}N<thresh={thresh:.2f}N")

    torso_touch_ever = bool(np.any(trace.torso_touch))
    if torso_touch_ever:
        reasons.append("torso_contact")
    leg_touch_ever = bool(np.any(trace.leg_touch))
    if leg_touch_ever:
        reasons.append("leg_contact")

    # Settling time: first step after which |pitch| stays within band.
    in_band = (np.abs(trace.pitches_deg) <= pitch_band_deg)
    settling = float("inf")
    for k in range(n):
        if np.all(in_band[k:]):
            settling = k * trace.dt_control
            break

    return SuccessResult(
        passed=(len(reasons) == 0),
        reasons=reasons,
        survived_full_horizon=survived_full_horizon,
        peak_pitch_window_deg=peak_pitch_window,
        peak_x_m=peak_x,
        min_fN_each_wheel_window_N=min_fN,
        torso_touch_ever=torso_touch_ever,
        leg_touch_ever=leg_touch_ever,
        settling_time_s=settling,
    )
