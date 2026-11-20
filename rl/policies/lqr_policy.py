"""LQR-policy wrapper exposing the validated balance controller as an RL
'policy' that acts on the same observation vector the environment hands to
PPO. This is the fixed baseline that every PPO comparison must beat or
match.

Only the WHEEL torque is produced by this policy. The environment handles
hip/knee posture itself (via its internal BalanceController in posture-only
mode).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from controllers.balance_controller import BalanceGains


@dataclass
class LQRPolicy:
    """Maps observation -> symmetric wheel torque in normalised [-1, +1] space.

    Observation layout expected (matches rl.envs.wheel_legged_balance):

        obs[0] = pitch                     (rad, centered on trim)
        obs[1] = pitch_rate                (rad/s)
        obs[2] = x                         (m, torso forward position)
        obs[3] = x_dot                     (m/s)
        obs[4] = mean wheel velocity       (rad/s)
        obs[5] = hip mean q error          (rad)
        obs[6] = hip mean q_dot            (rad/s)
        obs[7] = knee mean q error         (rad)
        obs[8] = knee mean q_dot           (rad/s)
        obs[9] = previous action           ([-1, +1])

    LQR uses the first four entries exactly in the form
        u_Nm = kp_pitch*pitch + kd_pitch*pitch_dot
             + kp_x*x + kd_x*x_dot
             - kv_wheel*wheel_vel_mean
    and scales to the normalized action by dividing by WHEEL_TORQUE_MAX.
    """

    gains: BalanceGains
    wheel_torque_max: float = 8.0

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Return a numpy action of shape (1,) in [-1, +1]."""
        pitch       = float(obs[0])
        pitch_dot   = float(obs[1])
        x           = float(obs[2])
        x_dot       = float(obs[3])
        wheel_vel   = float(obs[4])
        tau = (
            self.gains.kp_pitch * pitch
            + self.gains.kd_pitch * pitch_dot
            + self.gains.kp_x * x
            + self.gains.kd_x * x_dot
            - self.gains.kv_wheel * wheel_vel
        )
        a = np.clip(tau / self.wheel_torque_max, -1.0, 1.0)
        return np.array([a], dtype=np.float32)

    # SB3-style predict compatibility helper.
    def __call__(self, obs):
        return self.predict(obs), None
