"""Frozen BC and a learned, gated startup-hold torque correction."""

from math import isfinite

import numpy as np
import torch
from torch import nn

from controllers.command_imitation import SCALE, ReferenceBlend, StudentPolicy, feature_vector
from docs.stage9c.controller import HOLD_BLEND_S, HOLD_ENTRY_M
from docs.stage9d.protocol import BASE
from rl.stage9b import bc_actor

FEATURE_SCALES = (*SCALE, 1.)
BOUND_NM = .40
TRIM_BOUND_NM = .14
FEATURE_VERSION = "stage9a-six-startup-hold-ramp-v1"
ARCHITECTURE = "odd-structured-7x16x16x1-v1"


class StartupBlend:
    def __init__(self):
        self.first = True
        self.started = None
        self.time = None

    def update(self, observation, reference):
        x_error = float(observation[2])-reference.x_m
        time = reference.time_s
        if not isfinite(time) or not isfinite(x_error) or (self.time is not None and time < self.time):
            raise ValueError("Invalid startup recovery state or clock")
        self.time = time
        if self.first:
            if reference.holding and abs(x_error) > HOLD_ENTRY_M:
                self.started = time
            self.first = False
        if not reference.holding:
            self.started = None
        return 0. if self.started is None else min(1.,(time-self.started)/HOLD_BLEND_S)


class CorrectionNet(nn.Module):
    """Odd clipping basis plus a small MLP that can learn paired BC mismatch."""

    def __init__(self):
        super().__init__()
        self.register_buffer("scales",torch.tensor(FEATURE_SCALES,dtype=torch.float32))
        self.register_buffer("reflection",torch.tensor([-1.,-1.,-1.,-1.,-1.,-1.,1.]))
        self.amplitude = nn.Parameter(torch.tensor(.30))
        self.log_knee = nn.Parameter(torch.tensor(.32).log())
        self.position = nn.Parameter(torch.tensor(-.10))
        self.velocity = nn.Parameter(torch.tensor(2.15))
        self.limit_logit = nn.Parameter(torch.tensor(.80/(1.-.80)).log())
        self.trim = nn.Sequential(nn.Linear(7,16),nn.SiLU(),nn.Linear(16,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.trim[-1].weight)
        nn.init.zeros_(self.trim[-1].bias)

    def requested(self, x):
        z = x/self.scales
        b = z[...,6]
        knee = self.log_knee.clamp(-3.5,1.).exp()
        limit = self.limit_logit.sigmoid()*BOUND_NM
        shaped = self.amplitude*(z[...,2]/knee).clamp(-1.,1.)
        linear = self.position*z[...,2]+self.velocity*z[...,3]
        core = (shaped+linear).clamp(-limit,limit)
        trim = (self.trim(z)-self.trim(z*self.reflection)).squeeze(-1)*.5
        # Full signed correction remains continuous in b. The trim can
        # compensate baseline imitation error by the first 10 ms ramp tick.
        return b*core + (40.*b).clamp(0.,1.)*TRIM_BOUND_NM*trim.tanh()

    def forward(self, x):
        return self.requested(x).clamp(-BOUND_NM,BOUND_NM)


class RecoveryStudent:
    def __init__(self, seed, model):
        self.seed = seed
        self.backbone = StudentPolicy(bc_actor(BASE[seed]).requires_grad_(False))
        self.model = model.eval().requires_grad_(False)
        self.clock = ReferenceBlend()
        self.startup = StartupBlend()
        self.telemetry = {}

    @torch.inference_mode()
    def predict(self, observation, reference):
        six = feature_vector(observation,reference,self.clock.update(reference))
        b = self.startup.update(observation,reference)
        action,_ = self.backbone.command(six)
        base = 8.*float(action[0])
        delta = requested = 0.
        saturated = wheel_clip = False
        if b > 0.:
            x = torch.from_numpy(np.r_[six,np.float32(b)])
            requested = float(self.model.requested(x))
            if not isfinite(requested):
                raise ValueError("Nonfinite learned correction")
            delta = float(np.clip(requested,-BOUND_NM,BOUND_NM))
            saturated = abs(requested) > BOUND_NM
            wheel_clip = abs(base+delta) > 8.
            action = np.asarray([np.clip((base+delta)/8.,-1.,1.)],dtype=np.float32)
        self.telemetry = {"hold_blend":b,"base_nm":base,"requested_residual_nm":requested,
                          "residual_nm":delta,"residual_clipped":saturated,"wheel_clipped":wheel_clip}
        return action
