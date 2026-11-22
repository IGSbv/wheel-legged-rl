"""Bounded post-motion position feedback for the existing reference tracker."""

from dataclasses import replace
from math import isfinite

from controllers.reference_tracking import ReferenceLQR

BLEND_SECONDS = 0.50
SUPPLEMENT_LIMIT_NM = 0.12


class HoldPositionLQR(ReferenceLQR):
    """Blend in one bounded proportional term after the reference reaches hold."""

    def __init__(self, wheel_radius_m, extra_kp_nm_per_m):
        super().__init__(wheel_radius_m)
        if not isfinite(extra_kp_nm_per_m) or extra_kp_nm_per_m < 0:
            raise ValueError("Added position gain must be finite and nonnegative")
        self.extra_kp = extra_kp_nm_per_m
        self.reset()

    def reset(self):
        self._last_time = None
        self._motion_seen = False
        self._previous_hold = False
        self.blend = 0.
        self.supplement_nm = 0.

    def predict(self, observation, reference=None):
        if reference is None:
            return super().predict(observation)
        time = reference.time_s
        x_error = float(observation[2]) - reference.x_m
        if not isfinite(time) or not isfinite(x_error):
            raise ValueError("Hold feedback position and clock must be finite")
        if reference.holding and (reference.hold_x_m != reference.x_m
                                  or reference.vx_m_s != 0. or reference.ax_m_s2 != 0.):
            raise ValueError("Holding reference must be fixed and at rest")
        if self._last_time is not None:
            elapsed = time - self._last_time
            if elapsed < 0.:
                raise ValueError("Tracking clock moved backwards. Reset at episode start.")
            increment = elapsed / BLEND_SECONDS
            # Advance using the mode over the previous interval. A newly
            # received mode therefore never jumps the blend at its boundary.
            self.blend = (min(1., self.blend + increment) if self._previous_hold
                          else max(0., self.blend - increment))
        self._last_time = time
        self._motion_seen |= not reference.holding
        self._previous_hold = self._motion_seen and reference.holding
        requested = self.extra_kp * x_error
        limited = max(-SUPPLEMENT_LIMIT_NM, min(SUPPLEMENT_LIMIT_NM, requested))
        self.supplement_nm = self.blend * limited
        if not self.supplement_nm:
            return super().predict(observation, reference)

        # Reuse the original feedback and its one physical limit on the sum.
        # This internal evaluation target never changes the reference planner.
        effective = replace(reference, x_m=reference.x_m - self.supplement_nm/self.stationary.gains.kp_x)
        return super().predict(observation, effective)
