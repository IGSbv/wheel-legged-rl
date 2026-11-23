"""Causal scalar velocity estimator and a single-input frozen-policy adapter."""

from math import expm1, isfinite

import numpy as np

from controllers.command_imitation import feature_vector
from scripts import run_stage8 as phys

CANDIDATES = {"R":0,"E5":5,"E10":10,"E20":20}


class VelocityEstimate:
    def __init__(self, tau_ms):
        if tau_ms not in CANDIDATES.values():
            raise ValueError("Unknown frozen estimator time constant")
        self.alpha = -expm1(-phys.DT/(tau_ms/1000.)) if tau_ms else 1.
        self.reset()

    def reset(self):
        self.value = None

    def update(self, measured):
        measured = float(measured)
        if not isfinite(measured):
            raise ValueError("Invalid measured longitudinal velocity")
        self.value = measured if self.value is None or self.alpha == 1. else (
            self.alpha*measured + (1.-self.alpha)*self.value)
        return self.value


class FilteredController:
    """Replace one field before any frozen features, with original reference at this tick."""

    def __init__(self, make, radius, method):
        self.make = make
        self.radius = radius
        self.estimator = VelocityEstimate(CANDIDATES[method])
        self.reset()

    def reset(self):
        self.controller = self.make(self.radius)
        self.estimator.reset()
        self.last_obs = self.last_reference = None

    def __getattr__(self, name):
        return getattr(self.controller,name)

    def predict(self, observation, reference):
        adapted = observation.copy()
        adapted[3] = self.estimator.update(observation[3])
        self.last_obs = adapted
        self.last_reference = reference
        return self.controller.predict(adapted,reference)

    @property
    def telemetry(self):
        # Stage 9E captures this property after the timed control call.
        b = self.controller.clock.value if hasattr(self.controller,"clock") else self.controller.blend
        fields = dict(self.controller.telemetry)
        actual = feature_vector(self.last_obs,self.last_reference,b)
        fields["velocity_estimation"] = {"state_m_s":self.estimator.value,
            "input_velocity_m_s":float(self.last_obs[3]),
            "actual_observation":self.last_obs.tolist(),"feature_projection":actual.tolist()}
        return fields


def wrap(make, method):
    return make if method=="R" else lambda radius:FilteredController(make,radius,method)


def characteristics():
    out={}
    for name,tau in CANDIDATES.items():
        alpha=VelocityEstimate(tau).alpha
        r=1.-alpha
        model=VelocityEstimate(tau)
        model.update(0.)
        step=[model.update(1.) for _ in range(8)]
        model.reset()
        model.update(0.)
        slope=.10  # m/s² reference-scale ramp
        ramp=np.arange(250)*phys.DT*slope
        estimated=np.array([model.update(x) for x in ramp])
        out[name]={"tau_ms":tau,"alpha":alpha,"white_noise_rms_ratio":float(np.sqrt(alpha/(2.-alpha))),
                   "white_difference_rms_ratio":alpha/float(np.sqrt(2.-alpha)),
                   "low_frequency_group_delay_ms":1000.*phys.DT*r/alpha,
                   "unit_step_first_8_ticks":step,
                   "first_90_percent_step_ms":10.*next((i for i,y in enumerate(step) if y>=.90),len(step)),
                   "synthetic_ramp_acceleration_m_s2":slope,
                   "steady_ramp_error_mm_s":1000.*(estimated[-1]-ramp[-1]),
                   "initialized_to_first_measurement":True}
    return out
