"""Exact Stage 9B archive reconstruction and local physical diagnostics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from controllers.hold_position_tracking import HoldPositionLQR
from docs.stage8_1.diagnose import sampled_linearization
from docs.stage9c import protocol, replay
from scripts import run_stage8 as phys
from scripts.stage9a_data import archive


def first(mask, scale=phys.DT):
    ticks = np.flatnonzero(mask)
    return None if not len(ticks) else float(ticks[0]*scale)


def case(task):
    record, out = task
    profile = record["profile"]
    name = profile["name"]
    path = protocol.STAGE9B / "evaluation" / "teacher" / "stage9b" / f"{name}.json.gz"
    historic = archive(path)
    raw = replay.simulate(record, lambda r: HoldPositionLQR(r, 2.24), detailed=True)
    for key in ("initial", "samples", "terminated", "truncated"):
        if raw[key] != historic[key]:
            raise ValueError(f"Stage 9B archive parity drift in {key}")
    for i, (old, new) in enumerate(zip(historic["controls"], raw["controls"], strict=True)):
        if any(new[k] != v for k, v in old.items()):
            raise ValueError(f"Stage 9B archived command/substep aggregate drift at {i}")
    metrics = replay.score(raw, record)
    x, v = (np.array([q[key] - q["reference"][key] for q in raw["samples"]])
            for key in ("x_m", "vx_m_s"))
    controls = raw["controls"]
    arrival = profile["commands"][0][0]
    sub = [(row[0], row[-3][0] - profile["initial_reference_x_m"]) for c in controls[:arrival]
           for row in c["substeps"]]
    first_sub = next(((t, sx) for t, sx in sub if abs(sx) > phys.ACCEPTANCE["peak_x_m"]), None)
    hold = metrics["holds"][-1]
    hold_tick = round(hold["hold_begin_s"]/phys.DT)
    sign = np.sign(x[0])
    from_hold = np.arange(hold_tick, len(x))
    speeds = abs(v[from_hold]) <= phys.ACCEPTANCE["settle_v_m_s"]
    pos = abs(x[from_hold]) <= phys.ACCEPTANCE["settle_x_m"]
    tau_max = max(abs(c["left_nm"]) for c in controls)
    status = {
        "name": name, "archive_sha256": phys.sha256_file(path), "exact_archive_parity": True,
        "pre_arrival": {"time_s": arrival*phys.DT, "arrival_error_m": float(x[arrival]),
                        "arrival_velocity_error_m_s": float(v[arrival]),
                        "peak_state_m": float(max(sign*x[:arrival+1])),
                        "peak_substep": max(sub, key=lambda pair: abs(pair[1])),
                        "first_outside_substep": first_sub},
        "first_entries_after_final_hold_s": {
            "speed": first(speeds), "position": first(pos), "joint": first(speeds & pos)},
        "first_90mm_sample_s": first(abs(x) > .09),
        "hold_deadline_s": hold["hold_begin_s"] + phys.ACCEPTANCE["settle_s_after_hold"],
        "hold_deadline_x_m": float(x[min(hold_tick + 750, len(x)-1)]),
        "peak_cycle_s": int(np.argmax(abs(x)))*phys.DT,
        "base_torque_nm_at_t0": controls[0]["baseline_parts_nm"],
        "first_action_nm": controls[0]["cmd_nm"],
        "max_abs_supplement_nm": max(abs(c["supplement_nm"]) for c in controls),
        "max_blend": max(c["blend"] for c in controls),
        "always_holding": all(q["reference"]["holding"] for q in raw["samples"]),
        "torque_headroom_nm": 8. - tau_max, "initial": raw["initial"], "metrics": metrics,
    }
    if status["always_holding"]:
        start, end = 110, 710
        t = np.arange(start, end)*phys.DT
        decay, intercept = np.polyfit(t, np.log(abs(x[start:end])), 1)
        status.update(early_hold_decay_per_s=float(decay),
                      early_hold_fit_log_rms=float(phys.rms(np.log(abs(x[start:end]))-decay*t-intercept)),
                      torque_at_3s_nm=controls[300]["baseline_parts_nm"])
    output = out / f"{name}.json.gz"
    replay.save(output, raw)
    return {**status, "trace": str(output), "trace_sha256": phys.sha256_file(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(case, [(r, args.output) for r in protocol.diagnostics()]))
    modes = [sampled_linearization(g, e) for g in (0., 2.24, 4.48, 6.72) for e in (1e-5, 1e-6)]
    phys.write_json(args.output / "summary.json", {"cases": results, "local_modes": modes})
    for r in results:
        print(r["name"], r["first_90mm_sample_s"], r["metrics"]["reasons"], r["torque_headroom_nm"], flush=True)


if __name__ == "__main__":
    main()
