"""Startup-only target shaping over the frozen H expert."""

from dataclasses import replace

import numpy as np

from controllers.reference_tracking import ReferenceLQR
from docs.stage9c.controller import (HOLD_EXTRA_LIMIT_NM, HOLD_POSITION_GAIN, HOLD_TRACKING_DAMPING,
                                      SPEED_PER_TORQUE, RecoveryLQR, RecoverySettings)
from docs.stage9d.protocol import H_CFG

METHODS = {"R": None, "V65": .0065, "V75": .0075, "V85": .0085, "G": None}
GOVERNOR = {"near_m": .037, "far_m": .065, "near_cap_m_s": .0065, "far_cap_m_s": .0075}
HOLD_BASE_KP = 2.24


def speed_cap(method, x_error):
    if method != "G":
        return METHODS[method]
    u = min(1., max(0., (abs(x_error)-GOVERNOR["near_m"])/(GOVERNOR["far_m"]-GOVERNOR["near_m"])))
    blend = u*u*(3.-2.*u)
    return GOVERNOR["near_cap_m_s"]+blend*(GOVERNOR["far_cap_m_s"]-GOVERNOR["near_cap_m_s"])


def revised_terms(method, x_error, measured_velocity, cap, ramp):
    position = float(np.clip(HOLD_POSITION_GAIN*x_error, -cap, cap))
    original = -SPEED_PER_TORQUE*position
    limit = speed_cap(method, x_error)
    target = original if limit is None else max(-limit,min(limit,original))
    requested = position-HOLD_BASE_KP*x_error+HOLD_TRACKING_DAMPING*(measured_velocity-target)
    correction = ramp*max(-HOLD_EXTRA_LIMIT_NM,min(HOLD_EXTRA_LIMIT_NM,requested))
    return correction,target,position,requested,original


class TargetShapedH(RecoveryLQR):
    """Reuse the historical latch, ramp, base evaluation and torque conversion."""

    def __init__(self, wheel_radius_m, method):
        if method not in METHODS or method == "R":
            raise ValueError("Only a frozen target-shaped arm is accepted")
        self.method = method
        super().__init__(wheel_radius_m,RecoverySettings(**H_CFG))

    def predict(self, observation, reference=None):
        action = super().predict(observation, reference)
        if reference is None or not (ramp := self.telemetry["hold_blend"]):
            return action
        error = float(observation[2])-reference.x_m
        correction,target,position,requested,original = revised_terms(
            self.method,error,float(observation[3]),self.settings.hold_cap_nm,ramp)
        old_correction = self.telemetry["hold_correction_nm"]
        self.telemetry.update(inward_speed_target_m_s=target,hold_correction_nm=correction,
                              stage9g_original_target_m_s=original,stage9g_position_torque_nm=position,
                              stage9g_requested_supplement_nm=requested)
        if correction == old_correction:
            return action

        # The historical target shift applies the one existing ±8 N·m
        # limit to the final sum. Reference and posture remain unmodified.
        internal = replace(reference,x_m=reference.x_m-
                           (self.supplement_nm+correction)/self.stationary.gains.kp_x)
        return ReferenceLQR.predict(self,observation,internal)


def factory(method):
    if method == "R":
        return lambda wheel_radius:RecoveryLQR(wheel_radius,RecoverySettings(**H_CFG))
    return lambda wheel_radius:TargetShapedH(wheel_radius,method)
