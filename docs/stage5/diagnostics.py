"""Stage 5 restoring feedback and braking measurements."""

import mujoco
import numpy as np

from docs.stage4.evaluate import metrics
from rl.envs.wheel_legged_balance import WHEEL_TORQUE_MAX
from rl.heldout_rollout import run_heldout_episode
from rl.reset_distribution import apply_rolling_state

DRIFT_CAP_M = 0.100
SPEED_TOL_M_S = 0.020
HORIZON_S = 5.0


def motion_metrics(xs, velocities, first_torque, period_s):
    """Use exact physical X and root X-rate samples, including time zero."""
    if len(xs) != len(velocities) or len(xs) < 2 or not np.isfinite(velocities).all():
        raise ValueError("Incomplete longitudinal motion trace")
    final_window = xs[-min(len(xs) - 1, round(2.5 / period_s)):]
    position_bias = float(np.mean(final_window))
    v0 = float(velocities[0])
    direction = np.sign(v0)
    if abs(v0) > SPEED_TOL_M_S:
        braking = float(-direction * (velocities[1] - v0))
        torque_along_v0 = float(direction * first_torque)
        arrival = np.flatnonzero(direction * velocities[1:] <= SPEED_TOL_M_S)
        event = float((arrival[0] + 1) * period_s) if arrival.size else None
    else:
        braking = torque_along_v0 = event = None
    return {
        "initial_vx_m_s": v0, "final_vx_m_s": float(velocities[-1]),
        "additional_peak_m": float(np.max(np.abs(xs)) - abs(xs[0])),
        "final_window_x_bias_m": position_bias, "abs_final_window_x_bias_m": abs(position_bias),
        "outside_envelope_s": float(np.count_nonzero(np.abs(xs[1:]) > DRIFT_CAP_M) * period_s),
        "first_cycle_braking_dv_m_s": braking, "first_torque_along_v0_Nm": torque_along_v0,
        "velocity_recovery_time_s": event,
        "velocity_event_eligible": abs(v0) > SPEED_TOL_M_S,
    }


def evaluate_case(env, state, initial, case, policy):
    velocities = []

    def observe(obs):
        velocities.append(float(env.data.joint("root").qvel[0]))
        return policy(obs)

    rollout = run_heldout_episode(env, state, observe, initial_state=initial)
    velocities.append(float(env.data.joint("root").qvel[0]))
    vx = np.asarray(velocities)
    trace = rollout.trace
    xs = np.r_[rollout.initial_qpos[0], trace.xs_m]
    first_torque = 0.5 * (trace.actuator_force_wheel_L_Nm[0] + trace.actuator_force_wheel_R_Nm[0])
    row = metrics(rollout, case)
    return {**row, **motion_metrics(xs, vx, first_torque, trace.dt_control)}, rollout, vx


def local_feedback(env, policy):
    """Probe command torque along physical X and no-slip rolling directions."""
    def torque(x_m, speed):
        env.reset(options={"init_pitch_rad": 0.0})
        apply_rolling_state(env.model, env.data, x_m, speed, 0.)
        mujoco.mj_forward(env.model, env.data)
        action = float(np.asarray(policy(env._get_obs())).item())
        if not np.isfinite(action):
            raise ValueError("Nonfinite local policy response")
        return float(np.clip(action, -1, 1) * WHEEL_TORQUE_MAX)

    result = {"zero_Nm": torque(0., 0.)}
    for label, sizes in (("position", (.002, .004)), ("rolling_velocity", (.01, .02))):
        readings, slopes = [], []
        for h in sizes:
            minus, plus = (torque(sign*h, 0.) if label == "position" else torque(0., sign*h)
                           for sign in (-1, 1))
            readings.append([minus, plus])
            slopes.append((plus - minus)/(2*h))
        is_saturated = max(abs(v) for pair in readings for v in pair) >= WHEEL_TORQUE_MAX - .001
        stable = not is_saturated and np.isclose(*slopes, rtol=.10, atol=.05)
        result[label] = {"half_steps": sizes, "torque_pairs_Nm": readings, "slopes": slopes,
                         "scale_consistent": bool(stable),
                         "reported_slope": float(np.mean(slopes)) if stable else None}
    return result
