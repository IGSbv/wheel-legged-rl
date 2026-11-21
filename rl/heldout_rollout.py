"""Deterministic held-out evaluation helper.

Single source of truth for how to roll out one held-out state and record
the FULL trace required by the strict Milestone 2.2A.2 grader. Used by:

  * rl.evaluate (public CLI)
  * rl.train_ppo (end-of-training checkpoint selection)

The caller supplies an already-constructed env and a callable
`policy(obs) -> np.ndarray` that is responsible for any observation
preprocessing (fixed-engineering / VecNormalize). The helper records:

  * per-control-step pitch, x, end-of-step fN, substep-min fN,
    torso_touch, leg_touch,
  * per-control-step APPLIED action (after SB3 clip) from info,
  * per-control-step MEASURED actuator_force for each wheel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from rl.envs import WheelLeggedBalanceEnv
from rl.heldout_suite import HeldoutState
from rl.success_criteria import (
    EpisodeTrace, evaluate_episode,
    EXPECTED_HORIZON_STEPS, EXPECTED_DURATION_S,
)


@dataclass
class HeldoutRollout:
    state: HeldoutState
    trace: EpisodeTrace
    n_steps: int
    terminated: bool
    truncated: bool
    termination_reason: str
    total_env_reward: float
    peak_x_m: float
    rms_pitch_window_deg: float
    rms_actuator_force_Nm: float          # MEASURED, not commanded
    initial_qpos: np.ndarray              # debugging / distinctness verification
    initial_qvel: np.ndarray
    peak_substep_pitch_deg: np.ndarray


def _apply_extra_initial_conditions(env: WheelLeggedBalanceEnv, state: HeldoutState):
    """Apply (pitch_rate, x_offset) on top of env's rotate-about-axle reset."""
    if abs(state.init_pitch_rate_rad_s) > 0:
        env.data.qvel[4] = state.init_pitch_rate_rad_s
    if abs(state.init_x_offset_m) > 0:
        env.data.qpos[0] += state.init_x_offset_m


class RolloutDataCorruptError(RuntimeError):
    """Raised when a rollout detects that the env's info dict is missing a
    required field. The scorer catches this and marks the candidate
    INELIGIBLE rather than letting the exception bubble up."""


def run_heldout_episode(env: WheelLeggedBalanceEnv,
                        state: HeldoutState,
                        policy: Callable[[np.ndarray], np.ndarray], *,
                        initial_state: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> HeldoutRollout:
    """Run a single deterministic rollout. Policy is called with the raw
    observation; the caller is responsible for any normalisation.

    Raises RolloutDataCorruptError if the env omits any required info
    field (e.g. substep_events.min_fN_L). The scorer catches this and
    records the candidate as INVALID_EVIDENCE."""
    obs, info_reset = env.reset(seed=state.seed,
                                options={"init_pitch_rad": np.radians(state.init_pitch_deg)})
    if initial_state is None:
        _apply_extra_initial_conditions(env, state)
    else:
        env.data.qpos[:], env.data.qvel[:] = initial_state
    init_qpos = env.data.qpos.copy()
    init_qvel = env.data.qvel.copy()
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    obs = env._get_obs()

    sim_time_start_s = float(env.data.time)

    pitches = []
    peak_substep_pitch = []
    xs = []
    fL_end = []; fR_end = []
    substep_min_fL = []; substep_min_fR = []
    torso_touch = []; leg_touch = []
    actions = []
    act_force_L = []; act_force_R = []
    total_reward = 0.0
    termination_reason = ""

    while True:
        a = policy(obs)
        a = np.asarray(a, dtype=np.float32).reshape(-1)
        obs, r, terminated, truncated, info = env.step(a)
        total_reward += float(r)

        # Required fields (fail closed if missing, don't let KeyError bubble).
        required_top = ("pitch_deg", "fN_L_N", "fN_R_N",
                        "action_normalised", "actuator_force_wheel_L",
                        "actuator_force_wheel_R", "torso_contact", "leg_contact",
                        "substep_events")
        for k in required_top:
            if k not in info:
                raise RolloutDataCorruptError(f"info missing required field {k!r}")
        ev = info["substep_events"]
        for k in ("min_fN_L", "min_fN_R", "torso_contact_ever", "leg_contact_ever"):
            if k not in ev:
                raise RolloutDataCorruptError(f"substep_events missing required field {k!r}")

        pitches.append(float(info["pitch_deg"]))
        peak_substep_pitch.append(np.degrees(ev.get("max_pitch_abs", abs(np.radians(pitches[-1])))))
        xs.append(float(env.data.qpos[0]))
        fL_end.append(float(info["fN_L_N"]))
        fR_end.append(float(info["fN_R_N"]))
        substep_min_fL.append(float(ev["min_fN_L"]))
        substep_min_fR.append(float(ev["min_fN_R"]))
        torso_touch.append(int(bool(info["torso_contact"]) or bool(ev["torso_contact_ever"])))
        leg_touch.append(int(bool(info["leg_contact"]) or bool(ev["leg_contact_ever"])))
        actions.append(float(info["action_normalised"]))
        act_force_L.append(float(info["actuator_force_wheel_L"]))
        act_force_R.append(float(info["actuator_force_wheel_R"]))
        if info.get("termination_reason"):
            termination_reason = info["termination_reason"]
        if terminated or truncated:
            break

    sim_time_end_s = float(env.data.time)

    n = len(pitches)
    dt = 1.0 / env.env_cfg.control_hz
    pitches = np.array(pitches); xs = np.array(xs)
    fL_end = np.array(fL_end); fR_end = np.array(fR_end)
    smL = np.array(substep_min_fL); smR = np.array(substep_min_fR)
    tt = np.array(torso_touch); lt = np.array(leg_touch)
    actions = np.array(actions)
    afL = np.array(act_force_L); afR = np.array(act_force_R)

    w_start = max(0, n - int(round(2.5 / dt)))
    window_pitch = pitches[w_start:] if n else np.array([0.0])
    rms_pitch = float(np.sqrt(np.mean(window_pitch ** 2))) if len(window_pitch) else float("inf")
    tau_rms = float(np.sqrt(np.mean(np.concatenate([afL, afR]) ** 2))) if n else float("inf")

    trace = EpisodeTrace(
        pitches_deg=pitches, xs_m=xs,
        fN_L_N=fL_end, fN_R_N=fR_end,
        torso_touch=tt, leg_touch=lt,
        actions=actions, dt_control=dt,
        terminated=bool(terminated), truncated=bool(truncated),
        substep_min_fN_L_N=smL, substep_min_fN_R_N=smR,
        actuator_force_wheel_L_Nm=afL, actuator_force_wheel_R_Nm=afR,
        sim_time_start_s=sim_time_start_s,
        sim_time_end_s=sim_time_end_s,
    )
    return HeldoutRollout(
        state=state, trace=trace,
        n_steps=n, terminated=bool(terminated), truncated=bool(truncated),
        termination_reason=termination_reason,
        total_env_reward=total_reward,
        peak_x_m=float(np.max(np.abs(xs))) if n else float("inf"),
        rms_pitch_window_deg=rms_pitch,
        rms_actuator_force_Nm=tau_rms,
        initial_qpos=init_qpos, initial_qvel=init_qvel,
        peak_substep_pitch_deg=np.asarray(peak_substep_pitch),
    )
