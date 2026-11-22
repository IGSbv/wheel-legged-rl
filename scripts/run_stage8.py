"""Run deterministic classical tracking profiles using the unchanged MuJoCo environment."""

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from controllers.reference_tracking import CONTROL_DT_S as DT
from controllers.reference_tracking import TRACKING_VERSION, LongitudinalReference, ReferenceLQR
from rl.confirmation_suite import validate_hard_joint_limits
from rl.envs.wheel_legged_balance import MODEL_PATH, EnvConfig, WheelLeggedBalanceEnv, WHEEL_TORQUE_MAX
from rl.provenance import mjcf_hash, source_hash
from rl.reset_distribution import apply_rolling_state, validate_rolling_state
from rl.success_criteria import EpisodeTrace, VERDICT_INVALID, evaluate_episode

SUITE_PATH = Path(__file__).resolve().parents[1] / "docs/stage8/confirmation_v1.json"
SUITE_VERSION = "stage8-command-confirmation-v1"
SPEED_LIMIT = 0.15
ACCEL_LIMIT = 0.12
SETTLE_X_M = 0.010
SETTLE_V_M_S = 0.010
SETTLE_DWELL_S = 0.50
REVERSAL_V_M_S = 0.010
LIMITS = {"speed_m_s": SPEED_LIMIT, "acceleration_m_s2": ACCEL_LIMIT, "control_dt_s": DT}
ACCEPTANCE = {
    "rms_x_m": 0.040, "peak_x_m": 0.090, "rms_v_m_s": 0.025,
    "peak_pitch_deg": 5.0, "min_load_n": 25.0, "saturation_fraction": 0.01,
    "settle_s_after_hold": 7.5, "speed_settle_s_after_hold": 1.0,
    "final_stop_speed_m_s": 0.005, "stop_overshoot_m": 0.050,
    "reversal_lag_s": 0.75, "cruise_error_m_s": 0.020,
    "settle_x_m": SETTLE_X_M, "settle_v_m_s": SETTLE_V_M_S, "settle_dwell_s": SETTLE_DWELL_S,
    "reversal_threshold_m_s": REVERSAL_V_M_S,
}


def scenario(name, steps, commands=(), *, x=0., pitch=0., speed=0., reference_x=None, cruise=None):
    return {"name": name, "steps": steps, "commands": [list(c) for c in commands],
            "start": {"x_m": x, "pitch_deg": pitch, "axle_speed_m_s": speed},
            "initial_reference_x_m": x if reference_x is None else reference_x,
            "cruise": cruise}


DEVELOPMENT = {
    "B": [scenario("gentle_forward", 700, [(0, "speed", .05)], cruise=[550, 700, .05])],
    "C": [
        scenario("upper_forward", 800, [(0, "speed", .15)], cruise=[600, 800, .15]),
        scenario("brake_forward", 1400, [(0, "speed", .13), (500, "speed", 0.)]),
        scenario("reverse", 800, [(0, "speed", -.12)], cruise=[630, 800, -.12]),
        scenario("hold_after_move", 1600, [(50, "speed", .10), (670, "speed", 0.)]),
    ],
    "D": [
        scenario("reversal", 2100, [(0, "speed", .15), (650, "speed", -.15), (1200, "speed", 0.)],
                 cruise=[1075, 1200, -.15]),
        scenario("out_and_back", 2450, [(0, "position", .48), (1100, "position", 0.)]),
        scenario("pitch_perturbed", 950, [(0, "speed", .11)], pitch=3.0, speed=.04, cruise=[800, 950, .11]),
        scenario("velocity_perturbed", 950, [(0, "speed", .12)], pitch=-1.6, speed=-.047,
                 cruise=[800, 950, .12]),
    ],
}


def confirmation_profiles():
    """Distinct commands and starts for the release replay."""
    return [
        scenario("designated_hold", 700, x=.036, pitch=-.65, reference_x=.041),
        scenario("gentle_ramp", 700, [(35, "speed", .055)], x=-.012, pitch=.35, cruise=[555, 700, .055]),
        scenario("forward_cruise", 900, [(0, "speed", .145)], x=.018, pitch=-.55, cruise=[700, 900, .145]),
        scenario("brake_to_stop", 1530, [(0, "speed", .142), (535, "speed", 0.)], x=-.018, pitch=.80),
        scenario("negative_cruise", 910, [(15, "speed", -.15)], x=.023, pitch=.7, cruise=[715, 910, -.15]),
        scenario("direction_reversal", 2120, [(0, "speed", .147), (645, "speed", -.148), (1240, "speed", 0.)],
                 x=-.026, pitch=-.45, cruise=[1070, 1240, -.148]),
        scenario("travel_stop_hold", 1650, [(25, "speed", .102), (655, "speed", 0.)], x=.029, pitch=.90),
        scenario("return_to_origin", 2475, [(10, "position", .465), (1125, "position", 0.)], pitch=-.35),
        scenario("moving_pitch_disturbance", 1000, [(0, "speed", -.125)], x=.015, pitch=-2.8,
                 speed=-.034, cruise=[820, 1000, -.125]),
        scenario("speed_disturbance", 1050, [(0, "speed", -.116)], x=-.027, pitch=1.45, speed=.041,
                 cruise=[845, 1050, -.116]),
    ]


def canonical_digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, item):
    with path.open("x") as stream:
        json.dump(item, stream, indent=2, allow_nan=False)
        stream.write("\n")


def initialize(env, profile, seed, frozen=None):
    start = profile["start"]
    env.reset(seed=seed, options={"init_pitch_rad": np.radians(start["pitch_deg"])})
    if frozen is None:
        apply_rolling_state(env.model, env.data, start["x_m"], start["axle_speed_m_s"], 0.)
    else:
        env.data.qpos[:] = frozen["qpos"]
        env.data.qvel[:] = frozen["qvel"]
    mujoco.mj_forward(env.model, env.data)
    validate_hard_joint_limits(env)
    validate_rolling_state(env, start["x_m"], start["axle_speed_m_s"], 0.)
    np.testing.assert_allclose(env._pitch(), np.radians(start["pitch_deg"]), atol=1e-12)
    return {"qpos": env.data.qpos.tolist(), "qvel": env.data.qvel.tolist(),
            "wheel_load_n": list(env._classified_contacts()[:2])}


def apply_command(reference, command):
    _, kind, value = command
    if kind == "speed":
        reference.command_speed(value)
    elif kind == "position":
        reference.command_position(value)
    else:
        raise ValueError(f"Unknown command type {kind}")


def validate_profile(profile):
    steps = profile["steps"]
    commands = profile["commands"]
    times = [c[0] for c in commands]
    if not isinstance(steps, int) or steps < 250:
        raise ValueError("Tracking profile requires an integer controller horizon of at least 250")
    if any(type(t) is not int or not 0 <= t < steps for t in times) or times != sorted(set(times)):
        raise ValueError("Commands must use distinct in-range controller ticks")
    reference = LongitudinalReference(profile["initial_reference_x_m"])
    for command in commands:
        apply_command(reference, command)
    if profile["cruise"] is not None:
        lo, hi, target = profile["cruise"]
        if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= steps or not 0 < abs(target) <= SPEED_LIMIT:
            raise ValueError("Invalid cruise check")


def reference_state(env, reference):
    root = env.data.joint("root")
    return {"reference": asdict(reference), "sim_time_s": float(env.data.time),
            "x_m": float(root.qpos[0]), "vx_m_s": float(root.qvel[0]),
            "pitch_deg": float(np.degrees(env._pitch())), "qpos": env.data.qpos.tolist(),
            "qvel": env.data.qvel.tolist()}


def simulate(profile, seed, frozen=None):
    validate_profile(profile)
    env = WheelLeggedBalanceEnv(EnvConfig(max_episode_steps=profile["steps"]))
    initial = initialize(env, profile, seed, frozen=frozen)
    if frozen is not None and initial != frozen:
        raise ValueError("Frozen initial state or wheel load changed on replay")
    radius = float(env.model.geom("wheel_left_geom").size[0])
    if radius != float(env.model.geom("wheel_right_geom").size[0]):
        raise ValueError("Tracking assumes equal wheel radii")
    tracker = ReferenceLQR(radius)
    planner = LongitudinalReference(profile["initial_reference_x_m"],
                                   speed_limit=SPEED_LIMIT, acceleration_limit=ACCEL_LIMIT)
    observation = env._get_obs()
    commands = {c[0]: c for c in profile["commands"]}
    samples = [reference_state(env, planner.sample)]
    controls = []
    terminated, truncated = False, False
    for step in range(profile["steps"]):
        if step in commands:
            apply_command(planner, commands[step])
            samples[-1]["reference"] = asdict(planner.sample)
        action = tracker.predict(observation, planner.sample)
        observation, _, terminated, truncated, info = env.step(action)
        sub = info["substep_events"]
        controls.append({
            "action": float(info["action_normalised"]), "cmd_nm": info["wheel_tau_Nm"],
            "ctrl": env.data.ctrl.tolist(), "force": env.data.actuator_force.tolist(),
            "left_nm": info["actuator_force_wheel_L"], "right_nm": info["actuator_force_wheel_R"],
            "left_n": info["fN_L_N"], "right_n": info["fN_R_N"],
            "min_left_n": sub["min_fN_L"], "min_right_n": sub["min_fN_R"],
            "max_pitch_deg": float(np.degrees(sub["max_pitch_abs"])),
            "max_tilt_deg": float(np.degrees(sub["max_tilt_rad"])),
            "torso_contact": info["torso_contact"] or sub["torso_contact_ever"],
            "leg_contact": info["leg_contact"] or sub["leg_contact_ever"],
            "both_off_substeps": sub["wheels_off_substep_count"],
            "termination_reason": info["termination_reason"],
        })
        samples.append(reference_state(env, planner.advance()))
        if terminated or truncated:
            break
    return {"profile": profile, "seed": seed, "initial": initial, "samples": samples,
            "controls": controls, "terminated": terminated, "truncated": truncated}


def rms(series):
    return float(np.sqrt(np.mean(np.square(series))))


def hold_check(x, v, target, direction, onset, first_hold, end, thresholds):
    speed_ok = abs(v[first_hold:end + 1]) <= thresholds["settle_v_m_s"]
    position_ok = abs(x[first_hold:end + 1] - target) <= thresholds["settle_x_m"]

    def sustained_settle(in_band):
        misses = np.flatnonzero(~in_band)
        settle = first_hold + (int(misses[-1] + 1) if misses.size else 0)
        if (end - settle) * DT + 1e-12 < thresholds["settle_dwell_s"]:
            return None
        return settle

    speed_settle = sustained_settle(speed_ok)
    settle = sustained_settle(speed_ok & position_ok)
    overshoot = float(max(0., np.max(direction * (x[onset:end + 1] - target))))
    return {
        "target_m": target, "onset_s": onset * DT, "hold_begin_s": first_hold * DT,
        "end_s": end * DT, "final_speed_error_m_s": float(abs(v[end])),
        "final_position_error_m": float(x[end] - target), "directed_overshoot_m": overshoot,
        "settle_from_command_s": None if settle is None else (settle - onset) * DT,
        "settle_after_hold_s": None if settle is None else (settle - first_hold) * DT,
        "speed_settle_after_hold_s": None if speed_settle is None else (speed_settle - first_hold) * DT,
    }


def tracking_metrics(raw, thresholds=ACCEPTANCE):
    try:
        return _measure_tracking(raw, thresholds)
    except (AssertionError, KeyError, TypeError, IndexError) as error:
        raise ValueError(f"INVALID_EVIDENCE: {error}") from error


def _measure_tracking(raw, thresholds):
    states, controls = raw["samples"], raw["controls"]
    profile = raw["profile"]
    n = len(controls)
    if n == 0 or len(states) != n + 1:
        raise ValueError("INVALID_EVIDENCE: tracking samples and controller steps do not align")

    def values(rows, key):
        result = np.asarray([row[key] for row in rows], dtype=float)
        if not np.isfinite(result).all():
            raise ValueError(f"INVALID_EVIDENCE: nonfinite tracking field {key}")
        return result

    ref = [s["reference"] for s in states]
    time = values(states, "sim_time_s")
    x, v, pitch = (values(states, key) for key in ("x_m", "vx_m_s", "pitch_deg"))
    rx, rv, ra = (values(ref, key) for key in ("x_m", "vx_m_s", "ax_m_s2"))
    ex, ev = x - rx, v - rv
    np.testing.assert_allclose(time, values(ref, "time_s"), atol=1e-8, rtol=0)
    np.testing.assert_allclose(values(ref, "time_s"), DT * np.arange(n + 1), atol=1e-12, rtol=0)
    if np.max(abs(rv)) > SPEED_LIMIT + 1e-12 or np.max(abs(ra)) > ACCEL_LIMIT + 1e-12:
        raise ValueError("INVALID_EVIDENCE: reference limit exceeded")
    planner = LongitudinalReference(profile["initial_reference_x_m"],
                                   speed_limit=SPEED_LIMIT, acceleration_limit=ACCEL_LIMIT)
    commands_by_tick = {row[0]: row for row in profile["commands"]}
    for tick, saved in enumerate(ref):
        if tick < n and tick in commands_by_tick:
            apply_command(planner, commands_by_tick[tick])
        if saved != asdict(planner.sample):
            raise ValueError(f"INVALID_EVIDENCE: reference disagrees with commands at tick {tick}")
        planner.advance()
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    root = model.joint("root")
    wheel_ids = [model.actuator(f"wheel_{side}_act").id for side in ("left", "right")]
    for key, width, address, measured in (("qpos", model.nq, root.qposadr.item(), x),
                                          ("qvel", model.nv, root.dofadr.item(), v)):
        series = values(states, key)
        if series.shape != (n + 1, width):
            raise ValueError(f"INVALID_EVIDENCE: invalid {key} dimensions")
        if states[0][key] != raw["initial"][key]:
            raise ValueError(f"INVALID_EVIDENCE: initial {key} changed")
        np.testing.assert_array_equal(series[:, address], measured)
    left, right = values(controls, "left_nm"), values(controls, "right_nm")
    cmd = values(controls, "cmd_nm")
    for key, expected in (("ctrl", np.column_stack((cmd, cmd))),
                          ("force", np.column_stack((left, right)))):
        series = values(controls, key)
        if series.shape != (n, model.nu):
            raise ValueError(f"INVALID_EVIDENCE: invalid {key} dimensions")
        np.testing.assert_array_equal(series[:, wheel_ids], expected)
    np.testing.assert_allclose(values(controls, "action") * WHEEL_TORQUE_MAX, cmd, atol=1e-10, rtol=0)
    np.testing.assert_allclose(left, cmd, atol=1e-10, rtol=0)
    np.testing.assert_allclose(right, cmd, atol=1e-10, rtol=0)
    torque = np.column_stack((left, right))
    if np.max(abs(torque)) > WHEEL_TORQUE_MAX + 1e-10:
        raise ValueError("INVALID_EVIDENCE: actuator force outside physical limit")
    min_left, min_right = values(controls, "min_left_n"), values(controls, "min_right_n")
    min_load = float(min(min_left.min(), min_right.min()))
    sat = np.any(abs(torque) >= WHEEL_TORQUE_MAX - .001, axis=1)
    sub_pitch = values(controls, "max_pitch_deg")
    # The original grader receives reference error only in this dedicated tracking
    # path. Historical callers and the absolute global position evidence stay intact.
    physical = evaluate_episode(EpisodeTrace(
        pitches_deg=pitch[1:], xs_m=ex[1:], dt_control=DT,
        fN_L_N=values(controls, "left_n"), fN_R_N=values(controls, "right_n"),
        substep_min_fN_L_N=min_left, substep_min_fN_R_N=min_right,
        torso_touch=values(controls, "torso_contact"), leg_touch=values(controls, "leg_contact"),
        actions=values(controls, "action"), actuator_force_wheel_L_Nm=left,
        actuator_force_wheel_R_Nm=right, truncated=raw["truncated"], terminated=raw["terminated"],
        sim_time_start_s=time[0], sim_time_end_s=time[-1],
    ), expected_horizon_steps=profile["steps"], expected_duration_s=profile["steps"] * DT,
        drift_cap_m=thresholds["peak_x_m"])
    if physical.verdict == VERDICT_INVALID:
        raise ValueError(f"INVALID_EVIDENCE: {physical.reasons}")

    accel = np.diff(v) / DT
    holds, reversals = [], []
    commands = profile["commands"]
    for index, (tick, kind, target) in enumerate(commands):
        if tick >= n:
            break
        next_tick = commands[index + 1][0] if index + 1 < len(commands) else n
        end = min(next_tick - int(next_tick < n), n)
        if kind == "position" or target == 0.:
            requested = ref[tick]["hold_x_m"]
            direction = np.sign(target - rx[tick]) if kind == "position" else np.sign(rv[tick])
            first_hold = next((i for i in range(tick, end + 1) if ref[i]["holding"]), None)
            if first_hold is None:
                holds.append({"target_m": requested, "onset_s": tick * DT, "settle_after_hold_s": None})
            else:
                hold = hold_check(x, v, requested, direction, tick, first_hold, end, thresholds)
                stop_accel = accel[tick:first_hold]
                hold["peak_measured_braking_m_s2"] = (
                    float(max(0., np.max(-direction * stop_accel))) if len(stop_accel) else 0.
                )
                holds.append(hold)
        elif kind == "speed" and rv[tick] * target < 0:
            direction = np.sign(target)

            def crossing(series):
                indices = np.flatnonzero(direction * series[tick:end + 1] >= thresholds["reversal_threshold_m_s"])
                return float(indices[0] * DT) if indices.size else None

            actual, commanded = crossing(v), crossing(rv)
            reversals.append({"onset_s": tick * DT, "actual_s": actual, "reference_s": commanded,
                              "initial_actual_v_m_s": float(v[tick]), "initial_direction": int(-direction),
                              "lag_s": None if actual is None or commanded is None else actual - commanded})

    if not commands:
        holds.append(hold_check(x, v, profile["initial_reference_x_m"], 0., 0, 0, n, thresholds))

    cruise = None
    if profile["cruise"] is not None:
        start, end, target = profile["cruise"]
        if end <= n:
            np.testing.assert_allclose(rv[start:end], target, atol=1e-12, rtol=0)
            cruise = {"target_m_s": target, "mean_v_m_s": float(np.mean(v[start:end])),
                      "rms_error_m_s": rms(v[start:end]-target)}

    result = {
        "name": profile["name"], "steps": n, "terminated": raw["terminated"], "truncated": raw["truncated"],
        "termination_reason": controls[-1]["termination_reason"],
        "x_rms_error_m": rms(ex), "x_peak_error_m": float(np.max(abs(ex))), "v_rms_error_m_s": rms(ev),
        "final_x_error_m": float(ex[-1]), "final_v_error_m_s": float(ev[-1]),
        "max_abs_x_m": float(np.max(abs(x))), "x_travel_span_m": float(x.max()-x.min()),
        "path_length_m": float(np.sum(abs(np.diff(x)))), "peak_v_m_s": float(np.max(abs(v))),
        "peak_accel_m_s2": float(np.max(abs(accel))), "pitch_rms_deg": rms(pitch),
        "pitch_peak_deg": float(max(abs(pitch[0]), np.max(sub_pitch))),
        "torque_rms_nm": rms(torque), "torque_peak_nm": float(np.max(abs(torque))),
        "wheel_headroom_nm": float(WHEEL_TORQUE_MAX - np.max(abs(torque))),
        "saturation_steps": int(sat.sum()), "min_left_n": float(min_left.min()),
        "min_right_n": float(min_right.min()), "unload_cycles": int(((min_left <= .001) | (min_right <= .001)).sum()),
        "torso_contact": physical.torso_touch_ever, "leg_contact": physical.leg_touch_ever,
        "holds": holds, "reversals": reversals, "cruise": cruise, "reasons": list(physical.reasons),
    }
    for value, key in ((result["x_rms_error_m"], "rms_x_m"), (result["x_peak_error_m"], "peak_x_m"),
                       (result["v_rms_error_m_s"], "rms_v_m_s"), (result["pitch_peak_deg"], "peak_pitch_deg"),
                       (sat.mean(), "saturation_fraction")):
        if value > thresholds[key]:
            result["reasons"].append(key)
    if min_load < thresholds["min_load_n"]:
        result["reasons"].append("min_load_n")
    for hold in holds:
        settle = hold["settle_after_hold_s"]
        if settle is None or settle > thresholds["settle_s_after_hold"]:
            result["reasons"].append("hold_settle")
        speed_settle = hold.get("speed_settle_after_hold_s")
        if (speed_settle is None or speed_settle > thresholds["speed_settle_s_after_hold"]
                or hold.get("final_speed_error_m_s", float("inf")) > thresholds["final_stop_speed_m_s"]):
            result["reasons"].append("stop_speed")
        if hold.get("directed_overshoot_m", 0.) > thresholds["stop_overshoot_m"]:
            result["reasons"].append("braking_overshoot")
    for reversal in reversals:
        if (reversal["lag_s"] is None or reversal["lag_s"] > thresholds["reversal_lag_s"]
                or reversal["initial_actual_v_m_s"] * reversal["initial_direction"] <= thresholds["reversal_threshold_m_s"]):
            result["reasons"].append("reversal")
    if profile["cruise"] is not None and (not cruise or cruise["rms_error_m_s"] > thresholds["cruise_error_m_s"]):
        result["reasons"].append("cruise")
    result["passed"] = not result["reasons"]
    return result


def freeze(path):
    env = WheelLeggedBalanceEnv()
    records = []
    for index, profile in enumerate(confirmation_profiles()):
        validate_profile(profile)
        seed = 810_800 + index
        records.append({"profile": profile, "seed": seed, "initial": initialize(env, profile, seed)})
    payload = {"version": SUITE_VERSION, "controller": TRACKING_VERSION, "model_sha1": mjcf_hash(),
               "source_sha1": source_hash(), "limits": LIMITS, "acceptance": ACCEPTANCE, "scenarios": records}
    write_json(path, {"payload": payload, "sha256": canonical_digest(payload)})
    print(canonical_digest(payload), flush=True)


def load_confirmation(path=SUITE_PATH):
    bundle = json.loads(path.read_text())
    payload = bundle["payload"]
    if (canonical_digest(payload) != bundle["sha256"] or payload["version"] != SUITE_VERSION
            or payload["controller"] != TRACKING_VERSION or payload["model_sha1"] != mjcf_hash()
            or payload["source_sha1"] != source_hash() or payload["limits"] != LIMITS
            or payload["acceptance"] != ACCEPTANCE):
        raise ValueError("Stage 8 confirmation configuration, controller, source or model mismatch")
    records = payload["scenarios"]
    unique_starts = {tuple(r["initial"]["qpos"] + r["initial"]["qvel"]) for r in records}
    if len(records) != 10 or len({r["profile"]["name"] for r in records}) != 10 or len(unique_starts) != 10:
        raise ValueError("Stage 8 confirmation profile inventory mismatch")
    return bundle


def evaluate(records, out, *, suite_sha256=None):
    out.mkdir()
    results = []
    for record in records:
        profile = record["profile"]
        try:
            raw = simulate(profile, record["seed"], frozen=record.get("initial"))
            with gzip.open(out / f'{profile["name"]}.json.gz', "xt", compresslevel=3) as stream:
                json.dump(raw, stream, allow_nan=False, separators=(",", ":"))
            metrics = tracking_metrics(raw)
        except (ValueError, AssertionError, KeyError, RuntimeError) as error:
            write_json(out/"invalid_evidence.json", {"profile": profile["name"], "error": str(error)})
            raise
        results.append(metrics)
        print(profile["name"], "PASS" if metrics["passed"] else "FAIL",
              f'peak X error {metrics["x_peak_error_m"]*1000:.1f} mm', metrics["reasons"], flush=True)
    write_json(out/"results.json", {"source_sha1": source_hash(), "model_sha1": mjcf_hash(),
                                   "suite_sha256": suite_sha256, "results": results})
    return all(row["passed"] for row in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("develop", "freeze", "confirm"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", choices=tuple(DEVELOPMENT))
    parser.add_argument("--release", type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.output)
    elif args.mode == "develop":
        if args.checkpoint is None:
            parser.error("development requires --checkpoint")
        cases = DEVELOPMENT[args.checkpoint]
        records = [{"profile": profile, "seed": 810_000 + ord(args.checkpoint)*10 + index}
                   for index, profile in enumerate(cases)]
        if not evaluate(records, args.output):
            raise SystemExit(1)
    else:
        if not args.release:
            parser.error("confirmation requires --release")
        bundle = load_confirmation()
        proof = json.loads(args.release.read_text())
        if (proof["decision"] != "GO" or proof["source_sha1"] != source_hash()
                or proof["confirmation_sha256"] != bundle["sha256"]
                or set(proof["checks"]) != {"physics", "rl", "parity", "development"}):
            raise ValueError("Stage 8 release proof does not match confirmation")
        for evidence in proof["checks"].values():
            if (evidence["status"] != "PASS"
                    or sha256_file(Path(evidence["path"])) != evidence["sha256"]):
                raise ValueError("Stage 8 release evidence changed")
        from docs.stage8.parity import EXPECTED, stationary_fingerprint

        parity = json.loads(Path(proof["checks"]["parity"]["path"]).read_text())
        counts = {name: (row["states"], row["passes"]) for name, row in parity["groups"].items()}
        if (parity["status"] != "PASS" or parity["max_difference"] != 0 or counts != EXPECTED
                or parity["stationary_sha256"] != stationary_fingerprint()):
            raise ValueError("Stage 8 requires exact stationary parity on the current implementation")
        development = json.loads(Path(proof["checks"]["development"]["path"]).read_text())
        if set(development) != set(DEVELOPMENT):
            raise ValueError("Missing Stage 8 development checkpoints")
        for phase, expected in DEVELOPMENT.items():
            path = Path(development[phase]["path"])
            if sha256_file(path) != development[phase]["sha256"]:
                raise ValueError(f"Stage 8 development evidence changed at {phase}")
            result = json.loads(path.read_text())
            observed = [(row["name"], row["steps"], row["passed"]) for row in result["results"]]
            if (result["source_sha1"] != source_hash() or result["model_sha1"] != mjcf_hash()
                    or result["suite_sha256"] is not None
                    or observed != [(row["name"], row["steps"], True) for row in expected]):
                raise ValueError(f"Missing passing development cases at {phase} on the current source")
        if not evaluate(bundle["payload"]["scenarios"], args.output, suite_sha256=bundle["sha256"]):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
