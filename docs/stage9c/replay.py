"""Causal closed-loop replay, independent of the recovery controller design."""

from dataclasses import asdict
import gzip
import json
from math import isfinite
from time import perf_counter_ns

import numpy as np

from controllers.command_imitation import ReferenceBlend, StudentPolicy, feature_vector
from controllers.hold_position_tracking import HoldPositionLQR
from controllers.reference_tracking import LongitudinalReference
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from rl.stage9b import bc_actor
from scripts import run_stage8 as phys

HISTORICAL_HOLD_GAIN = 2.24
CONTACT_COLUMNS = ("time_s", "left_n", "right_n", "pitch_deg", "tilt_deg", "left_nm",
                   "right_nm", "torso_contact", "leg_contact")


class TappedEnv(WheelLeggedBalanceEnv):
    """Collect actual substep evidence during the original contact readout."""

    def __init__(self, config, detailed):
        self._tap = None
        self._detailed = detailed
        super().__init__(config)

    def _classified_contacts(self):
        left, right, torso, leg = result = super()._classified_contacts()
        if self._tap is not None:
            d = self.data
            row = [float(d.time), left, right, float(np.degrees(self._pitch())),
                   float(np.degrees(self._tilt_from_vertical())),
                   float(d.actuator_force[self._aid["wheel_left_act"]]),
                   float(d.actuator_force[self._aid["wheel_right_act"]]), int(torso), int(leg)]
            if self._detailed:
                row.extend((d.qpos.tolist(), d.qvel.tolist(), d.actuator_force.tolist()))
            self._tap.append(row)
        return result

    def step_with_witness(self, action):
        self._tap = []
        try:
            result = super().step(action)
            substeps = self._tap
        finally:
            self._tap = None
        n = self.sim_steps_per_action
        if len(substeps) != n + 1 or substeps[-1] != substeps[-2]:
            raise ValueError("Missing physics boundary or inconsistent final substep")
        return result, substeps[:n]


class FrozenBC:
    def __init__(self, seed):
        self.actor = StudentPolicy(bc_actor(seed))
        self.clock = ReferenceBlend()

    def predict(self, observation, reference):
        return self.actor.command(feature_vector(observation, reference, self.clock.update(reference)))[0]


def torque_parts(observation, reference, gains, radius):
    err = observation.copy()
    err[2] -= reference.x_m
    err[3] -= reference.vx_m_s
    err[4] -= reference.vx_m_s / radius
    return [float(v) * k for v, k in zip(err[:5], (gains.kp_pitch, gains.kd_pitch, gains.kp_x,
                                                  gains.kd_x, -gains.kv_wheel), strict=True)]


def simulate(record, make_controller, *, detailed=False, prefix=None, capture=True):
    profile, seed, frozen = (record[k] for k in ("profile", "seed", "initial"))
    phys.validate_profile(profile)
    env = TappedEnv(EnvConfig(max_episode_steps=profile["steps"]), detailed)
    initial = phys.initialize(env, profile, seed, frozen=frozen)
    if initial != frozen:
        raise ValueError("Frozen start changed")
    radius = float(env.model.geom("wheel_left_geom").size[0])
    tracker = make_controller(radius)
    original = HoldPositionLQR(radius, HISTORICAL_HOLD_GAIN)
    clock = ReferenceBlend()
    ref = LongitudinalReference(profile["initial_reference_x_m"],
                                speed_limit=phys.SPEED_LIMIT, acceleration_limit=phys.ACCEL_LIMIT)
    commands = {c[0]: c for c in profile["commands"]}
    observation = env._get_obs()
    samples = [phys.reference_state(env, ref.sample)]
    controls = []
    elapsed = []
    terminated = truncated = False
    horizon = profile["steps"] if prefix is None else prefix
    for tick in range(horizon):
        if tick in commands:
            phys.apply_command(ref, commands[tick])
            samples[-1]["reference"] = asdict(ref.sample)
        active = ref.sample
        begin = perf_counter_ns()
        action = tracker.predict(observation, active)
        elapsed.append(perf_counter_ns() - begin)
        if (not isinstance(action, np.ndarray) or action.shape != (1,)
                or not isfinite(float(action[0])) or abs(float(action[0])) > 1.):
            raise ValueError("Invalid normalized wheel torque")
        shadow = original.predict(observation, active)
        features = feature_vector(observation, active, clock.update(active))
        pre = {"observation": observation.tolist(),
               "blend": getattr(tracker, "blend", float(clock.value)),
               "supplement_nm": getattr(tracker, "supplement_nm", 0.),
               "baseline_parts_nm": torque_parts(observation, active, original.stationary.gains, radius),
               "same_state_legacy_nm": float(shadow[0])*8.,
               "reference_mode": ("hold" if active.holding else
                                  "approach" if active.hold_x_m is not None else "travel"),
               "student_features": features.tolist(),
               "recovery": dict(getattr(tracker, "telemetry", {}))}
        if capture:
            (observation, _, terminated, truncated, info), substeps = env.step_with_witness(action)
        else:
            observation, _, terminated, truncated, info = env.step(action)
            substeps = None
        events = info["substep_events"]
        controls.append({
            **pre, "action": float(info["action_normalised"]), "cmd_nm": info["wheel_tau_Nm"],
            "ctrl": env.data.ctrl.tolist(), "force": env.data.actuator_force.tolist(),
            "left_nm": info["actuator_force_wheel_L"], "right_nm": info["actuator_force_wheel_R"],
            "left_n": info["fN_L_N"], "right_n": info["fN_R_N"],
            "min_left_n": events["min_fN_L"], "min_right_n": events["min_fN_R"],
            "max_pitch_deg": float(np.degrees(events["max_pitch_abs"])),
            "max_tilt_deg": float(np.degrees(events["max_tilt_rad"])),
            "torso_contact": info["torso_contact"] or events["torso_contact_ever"],
            "leg_contact": info["leg_contact"] or events["leg_contact_ever"],
            "both_off_substeps": events["wheels_off_substep_count"],
            "termination_reason": info["termination_reason"], "substeps": substeps,
        })
        samples.append(phys.reference_state(env, ref.advance()))
        if terminated or truncated:
            break
    duration = np.asarray(elapsed) / 1000.
    return {**record, "samples": samples, "controls": controls, "terminated": terminated,
            "truncated": truncated, "substep_columns": (*CONTACT_COLUMNS, "qpos", "qvel", "actuator_force")
            if detailed else CONTACT_COLUMNS, "predict_timing_us": {
                "median": float(np.median(duration)), "p99": float(np.percentile(duration, 99)),
                "maximum": float(max(duration)), "above_10ms": int(np.count_nonzero(duration > 10000.))}}


def verify_witness(raw, record):
    if any(raw[key] != record[key] for key in ("profile", "seed", "initial")):
        raise ValueError("Trace differs from frozen record")
    env = WheelLeggedBalanceEnv()
    detail = tuple(raw["substep_columns"]) != CONTACT_COLUMNS
    names = (*CONTACT_COLUMNS, "qpos", "qvel", "actuator_force") if detail else CONTACT_COLUMNS
    if tuple(raw["substep_columns"]) != names:
        raise ValueError("Unrecognized physical substep schema")
    for tick, control in enumerate(raw["controls"]):
        pre, post = raw["samples"][tick:tick + 2]
        env.data.qpos[:] = pre["qpos"]
        env.data.qvel[:] = pre["qvel"]
        if env._get_obs().tolist() != control["observation"]:
            raise ValueError(f"Pre-action observation mismatch at {tick}")
        env._prev_action = control["action"]
        sub = control["substeps"]
        shape = (5, len(names))
        if sub is None or len(sub) != shape[0] or any(len(row) != shape[1] for row in sub):
            raise ValueError("Wrong physics substep count or schema")
        a = np.asarray([r[:len(CONTACT_COLUMNS)] for r in sub])
        time, left, right, pitch, tilt, tl, tr, torso, leg = a.T
        env.data.qpos[:] = pre["qpos"]
        initial_tilt = float(np.degrees(env._tilt_from_vertical()))
        if (not np.isfinite(a).all() or np.any(left < 0.) or np.any(right < 0.)
                or not np.isin(torso, [0., 1.]).all() or not np.isin(leg, [0., 1.]).all()
                or not np.allclose(time, pre["sim_time_s"]+np.arange(1,6)*.002, rtol=0.,atol=1e-10)
                or time[-1] != post["sim_time_s"]
                or (min(left), min(right), left[-1], right[-1]) !=
                   (control["min_left_n"], control["min_right_n"], control["left_n"], control["right_n"])
                or not np.all(tl == control["left_nm"]) or not np.all(tr == control["right_nm"])
                or control["cmd_nm"] != control["action"]*8.
                or control["left_nm"] != control["cmd_nm"] or control["right_nm"] != control["cmd_nm"]
                or max(abs(pre["pitch_deg"]), max(abs(pitch))) != control["max_pitch_deg"]
                or max(initial_tilt, max(tilt)) != control["max_tilt_deg"]
                or bool(torso.any()) != control["torso_contact"] or bool(leg.any()) != control["leg_contact"]
                or int(((left <= .001) & (right <= .001)).sum()) != control["both_off_substeps"]):
            raise ValueError(f"Invalid physical witness at control tick {tick}")
        if detail:
            all_states = [value for row in sub for seq in row[-3:] for value in seq]
            if (not np.isfinite(all_states).all() or any(len(row[-3]) != env.model.nq
                    or len(row[-2]) != env.model.nv or len(row[-1]) != env.model.nu for row in sub)
                    or sub[-1][-3:] != [post["qpos"], post["qvel"], control["force"]]):
                raise ValueError(f"Invalid full-state witness at tick {tick}")
    return phys.tracking_metrics(raw, phys.ACCEPTANCE)


def score(raw, record):
    return add_metrics(raw, verify_witness(raw, record))


def add_metrics(raw, values):
    s, controls = raw["samples"], raw["controls"]
    x_error = np.asarray([q["x_m"]-q["reference"]["x_m"] for q in s])
    v_error = np.asarray([q["vx_m_s"]-q["reference"]["vx_m_s"] for q in s])
    sign = np.sign(x_error[0])
    arrival = raw["profile"]["commands"][0][0] if raw["profile"]["commands"] else len(controls)
    over = np.flatnonzero(abs(x_error) > phys.ACCEPTANCE["peak_x_m"])
    values.update(
        signed_outward_peak_m=float(max(sign*x_error)) if sign else None,
        additional_outward_m=float(max(sign*x_error) - abs(x_error[0])) if sign else None,
        pre_arrival_peak_m=float(max(abs(x_error[:arrival+1]))),
        post_arrival_peak_m=float(max(abs(x_error[arrival:]))) if arrival < len(x_error) else None,
        time_outside_90mm_s=float(np.count_nonzero(abs(x_error[:-1]) > phys.ACCEPTANCE["peak_x_m"])*phys.DT),
        first_outside_90mm_s=float(over[0]*phys.DT) if len(over) else None,
        pitch_rms_deg=phys.rms([q["pitch_deg"] for q in s]),
        final_velocity_error_m_s=float(v_error[-1]),
        v_peak_error_m_s=float(max(abs(v_error))),
        survived=bool(raw["truncated"] and not raw["terminated"]),
        invalid_evidence=0, predict_timing_us=raw["predict_timing_us"])
    return values


def save(path, raw):
    from io import TextIOWrapper
    with path.open("xb") as out, gzip.GzipFile(fileobj=out, mode="wb", compresslevel=3) as compressed:
        stream = TextIOWrapper(compressed)
        json.dump(raw, stream, separators=(",", ":"), allow_nan=False)
        stream.flush()
        stream.detach()
