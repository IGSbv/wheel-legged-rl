"""Fixed Stage 7 reward intervention in physical wheel-torque units."""

import hashlib
import json
import math

ORIGINAL = "original"
REGULARIZED = "settled_opposition_v1"
MODES = (ORIGINAL, REGULARIZED)
MIN_ABS_X_M = .05
MAX_ABS_VX_M_S = .08
MAX_ABS_PITCH_RAD = math.radians(1.)
MAX_ABS_PITCH_RATE_RAD_S = .15
MIN_LQR_NM = .10
TORQUE_REF_NM = 1.
COEFFICIENT = .002
SPEC = {
    "version": REGULARIZED, "phase": "pre_command", "min_abs_x_m": MIN_ABS_X_M,
    "max_abs_vx_m_s": MAX_ABS_VX_M_S, "max_abs_pitch_rad": MAX_ABS_PITCH_RAD,
    "max_abs_pitch_rate_rad_s": MAX_ABS_PITCH_RATE_RAD_S, "min_abs_lqr_nm": MIN_LQR_NM,
    "requires_x_lqr_same_sign": True, "torque_reference_nm": TORQUE_REF_NM,
    "coefficient": COEFFICIENT, "residual": "bounded_requested",
}
SPEC_SHA256 = hashlib.sha256(json.dumps(SPEC, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def opposition(x_m, vx_m_s, pitch_rad, pitch_rate_rad_s, lqr_nm, correction_nm):
    """Return the gate and nonnegative, positively scaled cost for one cycle."""
    settled_restoring = (
        abs(x_m) >= MIN_ABS_X_M and abs(vx_m_s) <= MAX_ABS_VX_M_S
        and abs(pitch_rad) <= MAX_ABS_PITCH_RAD and abs(pitch_rate_rad_s) <= MAX_ABS_PITCH_RATE_RAD_S
        and abs(lqr_nm) >= MIN_LQR_NM and x_m * lqr_nm > 0
    )
    penalty = COEFFICIENT * max(0., -lqr_nm * correction_nm) / TORQUE_REF_NM**2 if settled_restoring else 0.
    return settled_restoring, penalty
