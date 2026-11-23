"""Bounded noncausal feasibility search and exact open-loop witness replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from controllers.hold_position_tracking import HoldPositionLQR
from controllers.reference_tracking import LongitudinalReference
from docs.stage9c import protocol, replay
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from scripts import run_stage8 as phys

BIN_TICKS = 4
BINS = 15
OUTWARD_CAP = 360
OUTWARD_ITERATIONS = 18
HOLD_CAPS = (.147, .157, .165, .171)
HOLD_POSITION_GAINS = (12., 14., 18.)


class ShootingBudget(Exception):
    """The bounded number of distinct MuJoCo simulations was reached."""


def normalized(torque):
    return np.asarray([np.clip(torque/8., -1., 1.)], dtype=np.float32)


class PulseSchedule:
    def __init__(self, radius, pulse, sign):
        self.base = HoldPositionLQR(radius, 2.24)
        self.pulse = pulse
        self.sign = sign

    def predict(self, observation, reference):
        action = self.base.predict(observation, reference)
        index = round(reference.time_s / phys.DT) // BIN_TICKS
        correction = self.sign * self.pulse[index] if index < len(self.pulse) else 0.
        return normalized(float(action[0])*8. + correction)


class HoldSearchSchedule:
    """Guide only the search. The saved witness uses a fixed action tape."""

    def __init__(self, radius, cap, gain):
        self.base = HoldPositionLQR(radius, 2.24)
        self.cap = cap
        self.gain = gain

    def predict(self, observation, reference):
        action = self.base.predict(observation, reference)
        x = float(observation[2]) - reference.x_m
        v = float(observation[3])
        p = np.clip(self.gain*x, -self.cap, self.cap)
        target_velocity = -.055*p
        torque = np.clip(p - 2.24*x + 24.*(v-target_velocity), -.36, .36)
        return normalized(float(action[0])*8. + min(1., reference.time_s/.4)*torque)


class OpenLoop:
    def __init__(self, actions):
        self.actions = actions

    def predict(self, _observation, reference):
        return np.asarray([self.actions[round(reference.time_s/phys.DT)]], dtype=np.float32)


def quick_outward(record, pulse):
    profile = record["profile"]
    n = profile["commands"][0][0]  # offline use of the full known schedule
    env = WheelLeggedBalanceEnv(EnvConfig(max_episode_steps=profile["steps"]))
    phys.initialize(env, profile, record["seed"], frozen=record["initial"])
    ref = LongitudinalReference(profile["initial_reference_x_m"])
    x0 = float(env.data.qpos[0])-ref.sample.x_m
    control = PulseSchedule(.09, pulse, np.sign(x0))
    obs = env._get_obs()
    errors, pitches, loads, torques, touched = [abs(x0)], [], [], [], False
    for _ in range(n):
        obs, _, term, _, info = env.step(control.predict(obs, ref.sample))
        errors.append(abs(float(env.data.qpos[0])-ref.advance().x_m))
        ev = info["substep_events"]
        pitches.append(float(np.degrees(ev["max_pitch_abs"])))
        loads.append(min(ev["min_fN_L"], ev["min_fN_R"]))
        torques.append(abs(info["actuator_force_wheel_L"]))
        touched |= ev["torso_contact_ever"] or ev["leg_contact_ever"]
        if term:
            break
    return {"prefix_peak_m": max(errors), "prefix_rms_m": phys.rms(errors),
            "prefix_at_arrival_m": errors[-1], "max_pitch_deg": max(pitches),
            "min_load_n": min(loads), "torque_peak_nm": max(torques),
            "complete_prefix": len(pitches) == n and not term, "support": bool(touched)}


def outward(record):
    evaluations = {}

    def probe(pulse):
        key = tuple(float(x) for x in pulse)
        if key not in evaluations:
            if len(evaluations) >= OUTWARD_CAP:
                raise ShootingBudget
            values = quick_outward(record, key)
            values["parameters_nm"] = list(key)
            values["objective"] = 1000.*(values["prefix_peak_m"] + .1*values["prefix_at_arrival_m"])
            evaluations[key] = values
        return evaluations[key]

    def limits(pulse):
        v = probe(pulse)
        if v["support"] or not v["complete_prefix"]:
            return np.full(3,-1.)
        return np.asarray([4.99-v["max_pitch_deg"], (v["min_load_n"]-25.01)/8.,
                           7.99-v["torque_peak_nm"]])

    try:
        result = minimize(lambda p: probe(p)["objective"], np.zeros(BINS), method="SLSQP",
                          bounds=[(-3.,3.)]*BINS, constraints=[{"type":"ineq", "fun":limits}],
                          options={"maxiter": OUTWARD_ITERATIONS, "eps": .002, "ftol": 1e-6})
        state = {"solver": "SLSQP", "solver_status": int(result.status), "solver_success": bool(result.success),
                 "message": str(result.message), "iterations": int(result.nit)}
    except ShootingBudget:
        state = {"solver": "SLSQP", "solver_success": False, "message": "Evaluation budget exhausted"}
    feasible = [r for r in evaluations.values()
                if r["complete_prefix"] and not r["support"] and r["min_load_n"] >= 25.
                and r["max_pitch_deg"] <= 5. and r["torque_peak_nm"] <= 8.]
    finalists = sorted(feasible, key=lambda v:v["objective"])[:3]
    if not finalists:
        raise ValueError("No physically admissible prefix, including original control")
    sign = np.sign(record["profile"]["start"]["x_m"])
    return state, list(evaluations.values()), [
        (lambda r, p=item["parameters_nm"]: PulseSchedule(r, p, sign), item)
        for item in finalists]


def choose_hold(record):
    return ({"solver":"bounded Cartesian grid", "solver_success":True,
             "message":"Completed declared grid", "simulation_budget":len(HOLD_CAPS)*len(HOLD_POSITION_GAINS)},
            [], [(lambda r, c=cap, g=gain: HoldSearchSchedule(r,c,g),
                   {"cap_nm":cap, "gain_nm_per_m":gain})
                  for cap in HOLD_CAPS for gain in HOLD_POSITION_GAINS])


def full_rank(metrics):
    physical = (metrics["survived"] and metrics["pitch_peak_deg"] <= 5.
                and min(metrics["min_left_n"], metrics["min_right_n"]) >= 25.
                and not (metrics["torso_contact"] or metrics["leg_contact"]))
    settling_times = [h["settle_after_hold_s"] for h in metrics["holds"]]
    joint = max((1e4 if elapsed is None else elapsed for elapsed in settling_times), default=1e4)
    return (not metrics["passed"], not physical, len(metrics["reasons"]),
            max(0.,metrics["x_peak_error_m"]-.09)+max(0.,metrics["x_rms_error_m"]-.04),
            joint, metrics["x_rms_error_m"])


def run(task):
    record, out = task
    name = record["profile"]["name"]
    began = perf_counter()
    is_outward = "outward" in name
    state, trials, candidates = outward(record) if is_outward else choose_hold(record)
    tested = []
    best = None
    for factory, params in candidates:
        raw = replay.simulate(record, factory, capture=False)
        m = phys.tracking_metrics(raw)
        m["survived"] = bool(raw["truncated"] and not raw["terminated"])
        rank = full_rank(m)
        tested.append({"parameters":params, "metrics":m, "rank":rank})
        if best is None or rank < best[0]:
            best = rank, raw, params
    _, selected, params = best
    tape = [c["action"] for c in selected["controls"]]
    witness = replay.simulate(record, lambda _: OpenLoop(tape), detailed=True)
    check = ("samples", "terminated", "truncated")
    if any(witness[k] != selected[k] for k in check) or tape != [c["action"] for c in witness["controls"]]:
        raise ValueError("Offline action tape did not reproduce its exact terminal result")
    metrics = replay.score(witness, record)
    trace = out / f"{name}.json.gz"
    replay.save(trace, witness)
    summary = {"name":name, "noncausal_open_loop":True, "exact_action_tape_replay":True,
               "parameters":params, "metrics":metrics, "optimization":state,
               "prefix_rollout_evaluations":len(trials), "prefix_rollout_budget":OUTWARD_CAP if is_outward else 0,
               "full_rollout_budget":len(candidates), "full_rollout_evaluations":len(tested),
               "trace":str(trace), "trace_sha256":phys.sha256_file(trace),
               "wall_seconds":perf_counter()-began}
    phys.write_json(out/f"{name}_optimizer.json", {**summary, "prefix_trials":trials, "full_trials":tested})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    with ProcessPoolExecutor(4) as pool:
        summary = list(pool.map(run, [(r,args.output) for r in protocol.diagnostics()]))
    phys.write_json(args.output/"summary.json", summary)
    for row in summary:
        print(row["name"], row["metrics"]["passed"], row["metrics"]["x_peak_error_m"],
              row["metrics"]["reasons"], row["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
