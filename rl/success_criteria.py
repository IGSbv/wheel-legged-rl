"""Milestone 2.2A.2 strict physical success grader.

Defects fixed in this revision (reproduced in tests before fixing):

  * 500-step trace claiming final simulated time 4.0 s  (duration mismatch)
  * 500-sample trace passes when expected_horizon_steps = 499
  * NaN / Inf in action history passes
  * Insufficient action samples (len(actions) != len(pitches)) passes
  * Measured actuator_force is NaN passes
  * Missing per-physics-step wheel-load coverage passes
  * The data contract silently filled missing substep information

Required fields on EpisodeTrace (ALL must be the same length as
pitches_deg; the grader fails closed on any mismatch, any non-finite
value, and any missing per-physics-step minimum):

    pitches_deg          per-control-step body pitch, deg
    xs_m                 per-control-step torso x position
    fN_L_N / fN_R_N      per-control-step UPWARD normal force on each wheel
                         [legacy, end-of-step-only; see substep mins below]
    substep_min_fN_L_N   MINIMUM fN_L across every physics substep inside
    substep_min_fN_R_N   each control step. If the env can't supply this,
                         the trace is treated as INCOMPLETE and the grader
                         fails closed (missing_substep_fN).
    torso_touch          per-control-step union across substeps (0/1)
    leg_touch            idem
    actions              per-control-step applied action (post-clip), must be finite
    actuator_force_wheel_L_Nm  per-control-step realised actuator torque, finite
    actuator_force_wheel_R_Nm  idem

A PASS requires ALL of:

  1. n_samples == expected_horizon_steps
  2. truncated == True AND terminated == False
  3. abs(n_samples * dt_control - expected_duration_s) < DURATION_TOL_S
  4. dt_control matches the declared control rate (100 Hz => 10 ms)
  5. All required fields have the same length as n_samples
  6. All required numeric fields are entirely finite
  7. No torso-ground touch at any step
  8. No leg-ground touch at any step
  9. peak |x_m| over the whole trajectory <= 0.10 m
 10. In the last 2.5 s window, STEP-BY-STEP:
        |pitch| <= 1 deg,
        substep_min_fN_L >= 5% mg,
        substep_min_fN_R >= 5% mg.

Transient (initial-window) unloading is RECORDED separately and does
NOT affect pass/fail.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


EXPECTED_HORIZON_STEPS = 500             # 100 Hz * 5 s
EXPECTED_DURATION_S    = 5.0
EXPECTED_CONTROL_HZ    = 100.0
EXPECTED_DT_CONTROL    = 1.0 / EXPECTED_CONTROL_HZ
DURATION_TOL_S         = 1e-9
DT_TOL                 = 1e-9
SIM_TIME_TOL_S         = 1e-6            # MuJoCo has float32 time; 1us is safe


# Verdict categories (Milestone 2.2A.3)
VERDICT_SUCCESS       = "VALID_SUCCESS"
VERDICT_FAILURE       = "VALID_FAILURE"
VERDICT_INVALID       = "INVALID_EVIDENCE"

# Reason prefixes classified as data-integrity failures. If ANY reason
# matches, the trace is INVALID_EVIDENCE regardless of physical outcome.
_INVALID_REASON_PREFIXES = (
    "non_finite(",
    "shape_mismatch(",
    "missing_substep_fN",
    "missing_actuator_force",
    "dt_control=",
    "duration_mismatch(",
    "sim_time_mismatch(",
)

# Physical reasons are everything else: horizon_mismatch, terminated,
# not_truncated, torso_contact, leg_contact, peak_x, per_step_window_pitch,
# per_substep_window_fN.

DEFAULT_WINDOW_FINAL_S = 2.5
DEFAULT_PITCH_BAND_DEG = 1.0
DEFAULT_DRIFT_CAP_M    = 0.10
DEFAULT_WHEEL_LOAD_FRAC_MG = 0.05
DEFAULT_MG_N = 8.0 * 9.81


@dataclass
class EpisodeTrace:
    """Required per-step traces. ALL fields must be non-None, len==n_samples,
    finite in every entry.  A missing substep-minimum field is treated as
    a corrupted data contract and the trace fails closed."""
    pitches_deg: np.ndarray
    xs_m:        np.ndarray
    fN_L_N:      np.ndarray            # end-of-step wheel loads (diagnostic)
    fN_R_N:      np.ndarray
    torso_touch: np.ndarray            # 0/1 per control step
    leg_touch:   np.ndarray
    actions:     np.ndarray
    dt_control:  float
    terminated:  bool
    truncated:   bool
    # New in M2.2A.2 (required for a PASS):
    substep_min_fN_L_N: Optional[np.ndarray] = None
    substep_min_fN_R_N: Optional[np.ndarray] = None
    actuator_force_wheel_L_Nm: Optional[np.ndarray] = None
    actuator_force_wheel_R_Nm: Optional[np.ndarray] = None
    # New in M2.2A.3: measured MuJoCo simulated time at episode start and end.
    # If supplied, the grader cross-checks (end - start) against n * dt_control
    # to catch a forged dt_control or a mid-episode clock reset.
    sim_time_start_s: Optional[float] = None
    sim_time_end_s:   Optional[float] = None


@dataclass
class SuccessResult:
    passed: bool
    verdict: str                             # VALID_SUCCESS / VALID_FAILURE / INVALID_EVIDENCE
    reasons: List[str]
    # Diagnostics
    n_samples: int
    expected_horizon_steps: int
    survived_full_horizon: bool
    peak_pitch_window_deg: float
    peak_x_m: float
    min_fN_each_wheel_window_N: float
    torso_touch_ever: bool
    leg_touch_ever: bool
    settling_time_s: float
    initial_transient_min_fN_N: float
    initial_transient_max_pitch_deg: float


def _classify(reasons: List[str]) -> str:
    if not reasons:
        return VERDICT_SUCCESS
    for r in reasons:
        for prefix in _INVALID_REASON_PREFIXES:
            if r.startswith(prefix):
                return VERDICT_INVALID
    return VERDICT_FAILURE


def _is_finite_array(a: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(a)))


def evaluate_episode(
    trace: EpisodeTrace,
    *,
    expected_horizon_steps: int = EXPECTED_HORIZON_STEPS,
    expected_duration_s: float = EXPECTED_DURATION_S,
    window_final_s: float = DEFAULT_WINDOW_FINAL_S,
    pitch_band_deg: float = DEFAULT_PITCH_BAND_DEG,
    drift_cap_m: float = DEFAULT_DRIFT_CAP_M,
    wheel_load_frac_mg: float = DEFAULT_WHEEL_LOAD_FRAC_MG,
    mg_N: float = DEFAULT_MG_N,
) -> SuccessResult:
    reasons: List[str] = []

    pitches = np.asarray(trace.pitches_deg)
    xs = np.asarray(trace.xs_m)
    fL_end = np.asarray(trace.fN_L_N)
    fR_end = np.asarray(trace.fN_R_N)
    torso_touch = np.asarray(trace.torso_touch)
    leg_touch = np.asarray(trace.leg_touch)
    n = int(len(pitches))

    # ----- (1) EXACT horizon -----
    if n != expected_horizon_steps:
        reasons.append(f"horizon_mismatch(n={n},expected={expected_horizon_steps})")

    # ----- (2) termination semantics -----
    if not trace.truncated:
        reasons.append(f"not_truncated(truncated={trace.truncated})")
    if trace.terminated:
        reasons.append("terminated=true")
    survived_full_horizon = bool(trace.truncated and not trace.terminated and n == expected_horizon_steps)

    # ----- (3) duration consistency -----
    # Only meaningful when the horizon IS complete. If n != expected
    # (early termination), the grader already flagged the physical fall;
    # computing a duration delta then would misclassify an early fall as
    # data corruption.
    if n == expected_horizon_steps:
        duration = n * float(trace.dt_control)
        if abs(duration - expected_duration_s) > DURATION_TOL_S:
            reasons.append(
                f"duration_mismatch(n*dt={duration:.6f}s,expected={expected_duration_s}s)"
            )

    # ----- (4) control-rate timing -----
    if abs(float(trace.dt_control) - EXPECTED_DT_CONTROL) > DT_TOL:
        reasons.append(f"dt_control={trace.dt_control}!=1/{EXPECTED_CONTROL_HZ}")

    # ----- (4b) measured MuJoCo sim time vs n * dt_control -----
    if trace.sim_time_start_s is not None and trace.sim_time_end_s is not None:
        measured = float(trace.sim_time_end_s) - float(trace.sim_time_start_s)
        expected_from_trace = n * float(trace.dt_control)
        if not (np.isfinite(measured)):
            reasons.append(f"non_finite(sim_time_end_s)")
        elif abs(measured - expected_from_trace) > SIM_TIME_TOL_S:
            reasons.append(
                f"sim_time_mismatch(measured={measured:.6f}s,trace={expected_from_trace:.6f}s)"
            )

    # ----- (5) shape consistency -----
    required = {
        "xs_m": xs, "fN_L_N": fL_end, "fN_R_N": fR_end,
        "torso_touch": torso_touch, "leg_touch": leg_touch,
        "actions": np.asarray(trace.actions),
    }
    for fname, arr in required.items():
        if len(arr) != n:
            reasons.append(f"shape_mismatch({fname}:len={len(arr)} vs pitches={n})")

    # ----- (5b) REQUIRED substep-min fields -----
    if trace.substep_min_fN_L_N is None or trace.substep_min_fN_R_N is None:
        reasons.append("missing_substep_fN")
        sL = np.array([]); sR = np.array([])
    else:
        sL = np.asarray(trace.substep_min_fN_L_N)
        sR = np.asarray(trace.substep_min_fN_R_N)
        if len(sL) != n: reasons.append(f"shape_mismatch(substep_min_fN_L_N:len={len(sL)})")
        if len(sR) != n: reasons.append(f"shape_mismatch(substep_min_fN_R_N:len={len(sR)})")

    # ----- (5c) REQUIRED measured actuator-force fields -----
    if trace.actuator_force_wheel_L_Nm is None or trace.actuator_force_wheel_R_Nm is None:
        reasons.append("missing_actuator_force")
        aL = np.array([]); aR = np.array([])
    else:
        aL = np.asarray(trace.actuator_force_wheel_L_Nm)
        aR = np.asarray(trace.actuator_force_wheel_R_Nm)
        if len(aL) != n: reasons.append(f"shape_mismatch(actuator_force_wheel_L_Nm:len={len(aL)})")
        if len(aR) != n: reasons.append(f"shape_mismatch(actuator_force_wheel_R_Nm:len={len(aR)})")

    # ----- (6) finite-ness check for every required array -----
    finite_fields = {
        "pitches_deg": _is_finite_array(pitches),
        "xs_m":        _is_finite_array(xs),
        "fN_L_N":      _is_finite_array(fL_end),
        "fN_R_N":      _is_finite_array(fR_end),
        "actions":     _is_finite_array(required["actions"]),
    }
    if trace.substep_min_fN_L_N is not None:
        finite_fields["substep_min_fN_L_N"] = _is_finite_array(sL)
    if trace.substep_min_fN_R_N is not None:
        finite_fields["substep_min_fN_R_N"] = _is_finite_array(sR)
    if trace.actuator_force_wheel_L_Nm is not None:
        finite_fields["actuator_force_wheel_L_Nm"] = _is_finite_array(aL)
    if trace.actuator_force_wheel_R_Nm is not None:
        finite_fields["actuator_force_wheel_R_Nm"] = _is_finite_array(aR)
    for name, ok in finite_fields.items():
        if not ok:
            reasons.append(f"non_finite({name})")

    # If ANY integrity check failed, return early with diagnostic info.
    # Downstream threshold comparisons on non-finite / shape-broken arrays
    # are unreliable and would silently pass.
    if reasons:
        return SuccessResult(
            passed=False, verdict=_classify(reasons), reasons=reasons, n_samples=n,
            expected_horizon_steps=int(expected_horizon_steps),
            survived_full_horizon=survived_full_horizon,
            peak_pitch_window_deg=float("nan"),
            peak_x_m=float("nan"),
            min_fN_each_wheel_window_N=float("nan"),
            torso_touch_ever=bool(np.any(torso_touch != 0)) if torso_touch.size else False,
            leg_touch_ever=bool(np.any(leg_touch != 0)) if leg_touch.size else False,
            settling_time_s=float("inf"),
            initial_transient_min_fN_N=float("nan"),
            initial_transient_max_pitch_deg=float("nan"),
        )

    # ----- (7, 8) body-contact gates -----
    torso_touch_ever = bool(np.any(torso_touch != 0))
    if torso_touch_ever:
        reasons.append("torso_contact")
    leg_touch_ever = bool(np.any(leg_touch != 0))
    if leg_touch_ever:
        reasons.append("leg_contact")

    # ----- (9) peak x -----
    peak_x = float(np.max(np.abs(xs)))
    if peak_x > drift_cap_m:
        reasons.append(f"peak_x={peak_x*1000:.1f}mm>{drift_cap_m*1000:.0f}")

    # ----- (10) window pitch + per-physics-step min fN -----
    window_steps = int(round(window_final_s / trace.dt_control))
    w_start = max(0, n - window_steps)
    thresh_fN = wheel_load_frac_mg * mg_N

    p_win = pitches[w_start:]
    peak_pitch_window = float(np.max(np.abs(p_win)))
    if peak_pitch_window > pitch_band_deg:
        bad = int(np.argmax(np.abs(p_win) > pitch_band_deg))
        reasons.append(f"per_step_window_pitch(idx={w_start + bad},"
                       f"max={peak_pitch_window:.3f}deg>{pitch_band_deg:.2f})")

    # Per-SUBSTEP min check; substep_min_fN is the minimum seen DURING the
    # 5 physics substeps that make up a control cycle.
    sL_win = sL[w_start:]; sR_win = sR[w_start:]
    low_L = np.where(sL_win < thresh_fN)[0]
    low_R = np.where(sR_win < thresh_fN)[0]
    if len(low_L) or len(low_R):
        where = sorted(set(low_L.tolist() + low_R.tolist()))[:3]
        reasons.append(
            f"per_substep_window_fN(idx={[w_start + i for i in where]},"
            f"thresh={thresh_fN:.2f}N)"
        )
    min_fN_window = float(min(np.min(sL_win), np.min(sR_win)))

    # Initial-transient metrics (reported, not graded).
    if w_start > 0:
        pre = np.concatenate([sL[:w_start], sR[:w_start]])
        pre_p = pitches[:w_start]
        initial_min_fN = float(np.min(pre))
        initial_max_pitch = float(np.max(np.abs(pre_p)))
    else:
        initial_min_fN = float("nan")
        initial_max_pitch = float("nan")

    # Settling time (continuous diagnostic)
    in_band = (np.abs(pitches) <= pitch_band_deg)
    settling = float("inf")
    for k in range(n):
        if np.all(in_band[k:]):
            settling = k * float(trace.dt_control)
            break

    return SuccessResult(
        passed=(len(reasons) == 0),
        verdict=_classify(reasons),
        reasons=reasons,
        n_samples=n,
        expected_horizon_steps=int(expected_horizon_steps),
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
