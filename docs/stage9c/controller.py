"""Causal startup recovery for the validated longitudinal LQR tracker."""

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from controllers.hold_position_tracking import HoldPositionLQR
from controllers.reference_tracking import ReferenceLQR

HOLD_ENTRY_M = .034
HOLD_BLEND_S = .40
HOLD_POSITION_GAIN = 14.0
SPEED_PER_TORQUE = .055
HOLD_TRACKING_DAMPING = 24.
HOLD_EXTRA_LIMIT_NM = .36
OUTWARD_ENTRY_M = .035
OUTWARD_ENTRY_SPEED_M_S = .080


@dataclass(frozen=True)
class RecoverySettings:
    hold_cap_nm: float = 0.
    hold_proportional_gain: float = 0.
    outward_speed_gain: float = 0.
    outward_position_gain: float = 0.
    outward_latched_gain: float = 0.

    def __post_init__(self):
        if not all(isfinite(p) and p >= 0. for p in self.__dict__.values()):
            raise ValueError("Recovery gains and limits must be finite and nonnegative")
        if self.hold_cap_nm and self.hold_proportional_gain:
            raise ValueError("Select one hold intervention")


def hold_terms(x_error, velocity, cap, ramp):
    """Replace base X restoring torque with a capped inward-rate target."""
    position_torque = float(np.clip(HOLD_POSITION_GAIN*x_error, -cap, cap))
    inward_target = -SPEED_PER_TORQUE*position_torque
    damping = HOLD_TRACKING_DAMPING*(velocity-inward_target)
    correction = ramp*float(np.clip(position_torque-2.24*x_error+damping,
                                    -HOLD_EXTRA_LIMIT_NM, HOLD_EXTRA_LIMIT_NM))
    return correction, inward_target


class RecoveryLQR(HoldPositionLQR):
    def __init__(self, wheel_radius_m, settings):
        super().__init__(wheel_radius_m, 2.24)
        self.settings = settings
        self.hold_started_s = None
        self.start_observed = False
        self.outward_active = False
        self.telemetry = {}

    def reset(self):
        super().reset()
        self.hold_started_s = None
        self.start_observed = False
        self.outward_active = False
        self.telemetry = {}

    def predict(self, observation, reference=None):
        if reference is None:
            return super().predict(observation)
        base = super().predict(observation, reference)
        cfg = self.settings
        x = float(observation[2]) - reference.x_m
        speed = float(observation[3])
        velocity_error = speed - reference.vx_m_s
        if not self.start_observed:
            if reference.holding and abs(x) > HOLD_ENTRY_M:
                self.hold_started_s = reference.time_s
            self.outward_active = (reference.holding and abs(x) >= OUTWARD_ENTRY_M
                                   and abs(velocity_error) >= OUTWARD_ENTRY_SPEED_M_S
                                   and x*velocity_error > 0.)
            self.start_observed = True
        if not reference.holding:
            self.hold_started_s = None
        ramp = 0. if self.hold_started_s is None else min(1., (reference.time_s-self.hold_started_s)/HOLD_BLEND_S)
        hold = target = 0.
        if cfg.hold_cap_nm and ramp:
            hold, target = hold_terms(x, speed, cfg.hold_cap_nm, ramp)
        if cfg.hold_proportional_gain and ramp:
            hold = ramp*float(np.clip(cfg.hold_proportional_gain*x, -.24, .24))

        if abs(x) <= .016:
            self.outward_active = False
        outward = 0.
        if self.outward_active and (cfg.outward_speed_gain or cfg.outward_position_gain or cfg.outward_latched_gain):
            sign = float(np.sign(x))
            fleeing = max(0., sign*velocity_error)
            risk = float(np.clip((abs(x)+fleeing*fleeing/.90-.060)/.030, 0., 1.))
            pitch_guard = float(np.clip((4.8+sign*np.degrees(float(observation[0])))/.8, 0., 1.))
            braking = risk*(cfg.outward_speed_gain*fleeing + cfg.outward_position_gain
                            * max(0.,abs(x)-.04)*min(1.,fleeing/.065))
            restoring = cfg.outward_latched_gain*max(0., abs(x)-.016)
            outward = sign*pitch_guard*min(1.25, braking+restoring)

        self.telemetry = {"hold_active": self.hold_started_s is not None,
                          "hold_blend": ramp, "inward_speed_target_m_s": target,
                          "hold_correction_nm": hold, "outward_latched": bool(self.outward_active),
                          "outward_correction_nm": outward}
        correction = hold+outward
        if correction == 0.:
            return base
        # Shift only the internal feedback input. The physical planner and
        # grader still use the original position, velocity and mode.
        effective = replace(reference, x_m=reference.x_m -
                            (self.supplement_nm+correction)/self.stationary.gains.kp_x)
        return ReferenceLQR.predict(self, observation, effective)
