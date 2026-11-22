"""Causal coordinates and small supervised wheel policy for Stage 9A."""

from math import isfinite

import numpy as np
import torch
from torch import nn

from controllers.hold_position_tracking import BLEND_SECONDS, SUPPLEMENT_LIMIT_NM

FEATURES = ("pitch_rad", "pitch_rate_rad_s", "position_error_m", "velocity_error_m_s",
            "rolling_discrepancy_rad_s", "blended_bounded_position_error_m")
SCALE = (.04, .50, .05, .10, .80, .04)
WHEEL_RADIUS_M = .09
HOLD_GAIN_NM_M = 2.24
HOLD_ERROR_BOUND_M = SUPPLEMENT_LIMIT_NM / HOLD_GAIN_NM_M
FEATURE_VERSION = "causal-tracking-errors-bounded-hold-v1"
MODEL_VERSION = "odd-bias-free-leakyrelu-64x64-v1"
ACTION_SCALE_NM = 8.


class ReferenceBlend:
    """Maintain the current blend from causal reference flags at controller ticks."""

    def __init__(self):
        self.time = None
        self.moved = False
        self.previous_hold = False
        self.value = 0.

    def update(self, reference):
        if not isfinite(reference.time_s):
            raise ValueError("Reference clock must be finite")
        if self.time is not None:
            elapsed = reference.time_s - self.time
            if elapsed < 0.:
                raise ValueError("Reference clock moved backwards")
            increment = elapsed / BLEND_SECONDS
            self.value = (min(1., self.value + increment) if self.previous_hold
                          else max(0., self.value - increment))
        self.time = reference.time_s
        self.moved |= not reference.holding
        self.previous_hold = self.moved and reference.holding
        return self.value


def feature_vector(observation, reference, blend):
    values = np.asarray(observation)
    if values.shape != (10,) or not np.isfinite(values).all() or not 0. <= blend <= 1.:
        raise ValueError("Invalid causal input or blend")
    pitch, rate, x, v, wheel = map(float, values[:5])
    error = x - reference.x_m
    bounded = max(-HOLD_ERROR_BOUND_M, min(HOLD_ERROR_BOUND_M, error))
    features = np.asarray((pitch, rate, error, v - reference.vx_m_s,
                           wheel - v/WHEEL_RADIUS_M, blend*bounded), dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Tracking feature is nonfinite")
    return features


class CommandMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(FEATURES),64,bias=False), nn.LeakyReLU(.1),
                                 nn.Linear(64,64,bias=False), nn.LeakyReLU(.1),
                                 nn.Linear(64,1,bias=False))
        self.register_buffer("scales", torch.tensor(SCALE,dtype=torch.float32))

    def forward(self, features):
        normalized = features / self.scales
        return (self.net(normalized) - self.net(-normalized)).squeeze(-1) * .5


class StudentPolicy:
    """Compute the command from a frozen network on current causal features."""

    def __init__(self, model):
        self.model = model.eval()

    @torch.inference_mode()
    def command(self, features):
        raw = float(self.model(torch.as_tensor(features,dtype=torch.float32)).item())
        if not isfinite(raw):
            raise ValueError("Student output is nonfinite")
        action = np.float32(max(-1., min(1.,raw)))
        return np.array([action],dtype=np.float32), raw
