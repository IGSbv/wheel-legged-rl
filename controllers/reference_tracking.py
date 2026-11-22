"""Continuous longitudinal references and an optional moving LQR setpoint."""

from dataclasses import dataclass
from math import copysign, isfinite, sqrt

import numpy as np

from controllers.balance_controller import BalanceGains
from rl.policies import LQRPolicy

CONTROL_DT_S = 0.01
TRACKING_VERSION = "shifted-lqr-v1"


@dataclass(frozen=True)
class Reference:
    time_s: float
    x_m: float
    vx_m_s: float
    ax_m_s2: float
    hold_x_m: float | None
    holding: bool


@dataclass(frozen=True)
class _Phase:
    start_s: float
    end_s: float
    x_m: float
    vx_m_s: float
    ax_m_s2: float


class LongitudinalReference:
    """Generate position and velocity that are continuous across live commands.

    Motion phases use constant acceleration and analytic integration. Time is
    driven by control ticks, so a phase can end between two samples.
    """

    def __init__(self, x_m=0.0, *, speed_limit=0.15, acceleration_limit=0.12):
        if not all(isfinite(v) for v in (x_m, speed_limit, acceleration_limit)):
            raise ValueError("Reference and limits must be finite")
        if speed_limit <= 0 or acceleration_limit <= 0:
            raise ValueError("Reference limits must be positive")
        self.speed_limit = speed_limit
        self.acceleration_limit = acceleration_limit
        self._tick = 0
        self._start_tick = 0
        self._phases: tuple[_Phase, ...] = ()
        self._duration = 0.0
        self._tail_x = x_m
        self._tail_v = 0.0
        self._hold = x_m

    @property
    def sample(self):
        time_s = self._tick * CONTROL_DT_S
        elapsed = (self._tick - self._start_tick) * CONTROL_DT_S
        for phase in self._phases:
            if elapsed < phase.end_s:
                t = elapsed - phase.start_s
                x = phase.x_m + t * (phase.vx_m_s + 0.5 * t * phase.ax_m_s2)
                v = phase.vx_m_s + t * phase.ax_m_s2
                return Reference(time_s, x, v, phase.ax_m_s2, self._hold, False)
        return Reference(time_s, self._tail_x + (elapsed - self._duration) * self._tail_v,
                         self._tail_v, 0.0, self._hold, self._hold is not None)

    def advance(self):
        self._tick += 1
        return self.sample

    def command_speed(self, speed_m_s):
        """Ramp to signed speed. Zero brakes to a reference-derived hold point."""
        if not isfinite(speed_m_s) or abs(speed_m_s) > self.speed_limit:
            raise ValueError("Command speed is outside the reference limit")
        current = self.sample
        change = speed_m_s - current.vx_m_s
        a = self.acceleration_limit
        phases = [(abs(change) / a, copysign(a, change))]
        hold = None
        if speed_m_s == 0:
            hold = current.x_m + current.vx_m_s * abs(current.vx_m_s) / (2 * a)
        self._set_plan(current, phases, speed_m_s, hold)

    def command_position(self, x_m):
        """Approach the target with bounded braking and a triangular or trapezoidal ramp.

        If current motion cannot stop in time or heads away from the target,
        complete the braking phase before planning the remaining displacement.
        """
        if not isfinite(x_m):
            raise ValueError("Command position must be finite")
        current = self.sample
        x, v = current.x_m, current.vx_m_s
        a = self.acceleration_limit
        distance = x_m - x
        phases = []
        brakes_past_target = distance * v <= 0 or v * v / (2 * a) > abs(distance)
        if v and brakes_past_target:
            phases.append((abs(v) / a, -copysign(a, v)))
            x += v * abs(v) / (2 * a)
            v = 0.0
            distance = x_m - x

        direction = copysign(1.0, distance)
        initial_speed = direction * v
        peak = min(self.speed_limit, sqrt(a * abs(distance) + 0.5 * v * v))
        if peak:
            ramp_distance = (2 * peak * peak - v * v) / (2 * a)
            phases.extend((
                (max(0.0, (peak - initial_speed) / a), direction * a),
                (max(0.0, (abs(distance) - ramp_distance) / peak), 0.0),
                (peak / a, -direction * a),
            ))
        self._set_plan(current, phases, 0.0, x_m)

    def _set_plan(self, current, segments, tail_v, hold_x):
        t, x, v = 0.0, current.x_m, current.vx_m_s
        phases = []
        for duration, accel in segments:
            if duration:
                phases.append(_Phase(t, t + duration, x, v, accel))
                x += duration * (v + 0.5 * duration * accel)
                v += duration * accel
                t += duration
        self._start_tick = self._tick
        self._phases = tuple(phases)
        self._duration = t
        self._tail_x = x if hold_x is None else hold_x
        self._tail_v = tail_v
        self._hold = hold_x


class ReferenceLQR:
    """Reuse the uncluttered legacy policy at zero reference or on shifted observations."""

    def __init__(self, wheel_radius_m):
        if not isfinite(wheel_radius_m) or wheel_radius_m <= 0:
            raise ValueError("Wheel radius must be finite and positive")
        self.wheel_radius_m = wheel_radius_m
        self.stationary = LQRPolicy(BalanceGains())

    def predict(self, observation, reference=None):
        if reference is None:
            return self.stationary.predict(observation)
        error = np.array(observation, dtype=np.float32, copy=True)
        error[2] -= reference.x_m
        error[3] -= reference.vx_m_s
        error[4] -= reference.vx_m_s / self.wheel_radius_m
        if not np.isfinite(error[:5]).all():
            raise ValueError("Tracking feedback errors must be finite")
        return self.stationary.predict(error)
