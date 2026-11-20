"""Milestone 2.2A.1 strict physical success grader.

A PASS requires ALL of (fail-closed on any missing/non-finite data):

  1. Trace is the EXPECTED length - defaults to 500 transitions at 100 Hz
     (5 seconds). An episode that was truncated early is NOT the full
     evaluation horizon.
  2. terminated == False AND truncated == True.
  3. Every per-step value in (pitches, xs, fN_L, fN_R) is finite
     (no NaN, no Inf).  Finite-ness is checked BEFORE any threshold
     comparison; NaN never silently satisfies "<= threshold".
  4. No torso-ground contact at any step.
  5. No leg-ground contact at any step.
  6. Peak |x| across the WHOLE trajectory <= 0.10 m.
  7. During the FINAL 2.5 s regulation window, STEP-BY-STEP:
        - |pitch| <= 1 deg at EVERY step in the window, and
        - fN_L >= 5% of mg at EVERY step in the window, and
        - fN_R >= 5% of mg at EVERY step in the window.
     (Earlier liftoff or pitch excursion is a separately reported metric
      but does NOT affect pass/fail, as instructed.)

These are physical acceptance criteria; they are applied identically to
PPO and LQR policies. They do NOT shape training.

Codex-reproducible failures that this grader now correctly fails closed:

  * 1-sample truncated trace     -> incomplete_horizon
  * all-NaN trace                -> non_finite(<field>)
  * single-step zero wheel load during regulation window
                                 -> per_step_window_fN
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


# Default physical constants for the Milestone 2.2A.1 nominal task.
EXPECTED_HORIZON_STEPS = 500             # 100 Hz * 5 s
DEFAULT_WINDOW_FINAL_S = 2.5
DEFAULT_PITCH_BAND_DEG = 1.0
DEFAULT_DRIFT_CAP_M    = 0.10
DEFAULT_WHEEL_LOAD_FRAC_MG = 0.05
DEFAULT_MG_N = 8.0 * 9.81


@dataclass
class EpisodeTrace:
    """Per-step traces used to grade a single evaluation episode."""
    pitches_deg: np.ndarray
    xs_m:        np.ndarray
    fN_L_N:      np.ndarray
    fN_R_N:      np.ndarray
    torso_touch: np.ndarray
    leg_touch:   np.ndarray
    actions:     np.ndarray
    dt_control:  float
    terminated:  bool
    truncated:   bool


@dataclass
class SuccessResult:
    passed: bool
    reasons: list
    # Diagnostics
    n_samples: int
    horizon_ok: bool
    finite_fields: dict
    survived_full_horizon: bool
    peak_pitch_window_deg: float
    peak_x_m: float
    min_fN_each_wheel_window_N: float
    torso_touch_ever: bool
    leg_touch_ever: bool
    settling_time_s: float
    # Separately-reported transient metrics (do NOT affect pass/fail).
    initial_transient_min_fN_N: float      # min Fn ANY wheel BEFORE the window
    initial_transient_max_pitch_deg: float # max |pitch| BEFORE the window


def _is_finite_array(a: np.ndarray) -> bool:
    return np.all(np.isfinite(a))


def evaluate_episode(
    trace: EpisodeTrace,
    *,
    expected_horizon_steps: int = EXPECTED_HORIZON_STEPS,
    window_final_s: float = DEFAULT_WINDOW_FINAL_S,
    pitch_band_deg: float = DEFAULT_PITCH_BAND_DEG,
    drift_cap_m: float = DEFAULT_DRIFT_CAP_M,
    wheel_load_frac_mg: float = DEFAULT_WHEEL_LOAD_FRAC_MG,
    mg_N: float = DEFAULT_MG_N,
) -> SuccessResult:
    reasons: List[str] = []

    pitches = np.asarray(trace.pitches_deg)
    xs = np.asarray(trace.xs_m)
    fL = np.asarray(trace.fN_L_N)
    fR = np.asarray(trace.fN_R_N)
    torso_touch = np.asarray(trace.torso_touch)
    leg_touch = np.asarray(trace.leg_touch)
    n = int(len(pitches))

    # ----------------------- (1) HORIZON ------------------------------
    if n < expected_horizon_steps:
        reasons.append(f"incomplete_horizon(n={n},expected>={expected_horizon_steps})")
    horizon_ok = (n >= expected_horizon_steps)

    # Validate array shapes BEFORE reading them.
    for name, arr in (("xs_m", xs), ("fN_L_N", fL), ("fN_R_N", fR),
                      ("torso_touch", torso_touch), ("leg_touch", leg_touch)):
        if len(arr) != n:
            reasons.append(f"shape_mismatch({name}: len={len(arr)} vs pitches={n})")

    # ----------------------- (2) TERMINATION --------------------------
    if not trace.truncated:
        reasons.append(f"not_truncated(truncated={trace.truncated})")
    if trace.terminated:
        reasons.append(f"terminated=true")
    survived_full_horizon = bool(trace.truncated and not trace.terminated and horizon_ok)

    # ----------------------- (3) FINITE-CHECK FIRST -------------------
    finite = {
        "pitches_deg": _is_finite_array(pitches),
        "xs_m":        _is_finite_array(xs),
        "fN_L_N":      _is_finite_array(fL),
        "fN_R_N":      _is_finite_array(fR),
    }
    for name, ok in finite.items():
        if not ok:
            reasons.append(f"non_finite({name})")

    # If anything above failed, the remaining threshold comparisons are
    # unreliable; fail closed by returning here with diagnostic info.
    if reasons:
        return SuccessResult(
            passed=False, reasons=reasons, n_samples=n,
            horizon_ok=horizon_ok, finite_fields=finite,
            survived_full_horizon=survived_full_horizon,
            peak_pitch_window_deg=float("nan"),
            peak_x_m=float("nan"),
            min_fN_each_wheel_window_N=float("nan"),
            torso_touch_ever=bool(np.any(torso_touch != 0)),
            leg_touch_ever=bool(np.any(leg_touch != 0)),
            settling_time_s=float("inf"),
            initial_transient_min_fN_N=float("nan"),
            initial_transient_max_pitch_deg=float("nan"),
        )

    # ----------------------- (4, 5) BODY/LEG CONTACTS ----------------
    torso_touch_ever = bool(np.any(torso_touch != 0))
    if torso_touch_ever:
        reasons.append("torso_contact")
    leg_touch_ever = bool(np.any(leg_touch != 0))
    if leg_touch_ever:
        reasons.append("leg_contact")

    # ----------------------- (6) PEAK X ------------------------------
    peak_x = float(np.max(np.abs(xs)))
    if peak_x > drift_cap_m:
        reasons.append(f"peak_x={peak_x*1000:.1f}mm>{drift_cap_m*1000:.0f}")

    # ----------------------- (7) WINDOW PITCH + Fn (per-step) --------
    window_steps = int(round(window_final_s / trace.dt_control))
    window_start = max(0, n - window_steps)
    thresh_fN = wheel_load_frac_mg * mg_N

    pitches_window = pitches[window_start:]
    peak_pitch_window = float(np.max(np.abs(pitches_window))) if len(pitches_window) else float("inf")
    if peak_pitch_window > pitch_band_deg:
        # Report first offending index for debugging.
        bad = np.argmax(np.abs(pitches_window) > pitch_band_deg)
        reasons.append(f"per_step_window_pitch(idx={window_start + int(bad)},"
                       f"max={peak_pitch_window:.3f}deg>{pitch_band_deg:.2f})")

    # Strict per-step per-wheel check (NaN would be caught by step 3 above,
    # but using explicit comparison here fails closed regardless).
    fL_window = fL[window_start:]
    fR_window = fR[window_start:]
    low_L = np.where(fL_window < thresh_fN)[0]
    low_R = np.where(fR_window < thresh_fN)[0]
    if len(low_L) or len(low_R):
        where = sorted(set(low_L.tolist() + low_R.tolist()))[:3]
        reasons.append(f"per_step_window_fN(idx={[window_start+i for i in where]},"
                       f"thresh={thresh_fN:.2f}N)")
    min_fN_window = float(min(np.min(fL_window), np.min(fR_window)))

    # Initial-transient metrics (reported, not graded).
    if window_start > 0:
        pre_window_f = np.concatenate([fL[:window_start], fR[:window_start]])
        pre_window_p = pitches[:window_start]
        initial_min_fN = float(np.min(pre_window_f))
        initial_max_pitch = float(np.max(np.abs(pre_window_p)))
    else:
        initial_min_fN = float("nan")
        initial_max_pitch = float("nan")

    # ---------------- settling time (for continuous diagnostic) -------
    in_band = (np.abs(pitches) <= pitch_band_deg)
    settling = float("inf")
    for k in range(n):
        if np.all(in_band[k:]):
            settling = k * trace.dt_control
            break

    return SuccessResult(
        passed=(len(reasons) == 0),
        reasons=reasons,
        n_samples=n,
        horizon_ok=horizon_ok,
        finite_fields=finite,
        survived_full_horizon=survived_full_horizon,
        peak_pitch_window_deg=peak_pitch_window,
        peak_x_m=peak_x,
        min_fN_each_wheel_window_N=min_fN_window,
        torso_touch_ever=torso_touch_ever,
        leg_touch_ever=leg_touch_ever,
        settling_time_s=settling,
        initial_transient_min_fN_N=initial_min_fN,
        initial_transient_max_pitch_deg=initial_max_pitch,
    )
