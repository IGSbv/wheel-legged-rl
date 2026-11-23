"""Development-only recovery comparison and deterministic candidate selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from controllers.hold_position_tracking import HoldPositionLQR
from docs.stage9c.controller import RecoveryLQR, RecoverySettings
from docs.stage9c import protocol, replay
from scripts import run_stage8 as phys

CANDIDATES = {
    "teacher": RecoverySettings(),
    "hold_proportional": RecoverySettings(hold_proportional_gain=4.48),
    "hold_rate147": RecoverySettings(hold_cap_nm=.147),
    "hold_rate157": RecoverySettings(hold_cap_nm=.157),
    "hold_rate165": RecoverySettings(hold_cap_nm=.165),
    "hold_rate170": RecoverySettings(hold_cap_nm=.170),
    "outward_damping": RecoverySettings(outward_speed_gain=2.),
    "outward_braking": RecoverySettings(outward_speed_gain=4.,outward_position_gain=8.),
    "outward_stiff4": RecoverySettings(outward_speed_gain=4.,outward_position_gain=8.,outward_latched_gain=4.),
    "outward_stiff7": RecoverySettings(outward_speed_gain=4.,outward_position_gain=8.,outward_latched_gain=7.),
}


def make(label, radius):
    if label == "teacher":
        return HoldPositionLQR(radius, 2.24)
    return RecoveryLQR(radius, CANDIDATES[label])


def job(task):
    label, record, out = task
    name = record["profile"]["name"]
    raw = replay.simulate(record, lambda r: make(label,r))
    verdict = replay.score(raw, record)
    path = out/label/f"{name}.json.gz"
    replay.save(path, raw)
    return {"label":label, "name":name, "group":record["profile"]["stratum"], "metrics":verdict,
            "trace":str(path), "sha256":phys.sha256_file(path)}


def choose(rows):
    teachers = {r["name"]:r["metrics"] for r in rows if r["label"]=="teacher"}
    result, scores = {}, {}
    for target in ("hold", "outward"):
        eligible = []
        for label in CANDIDATES:
            if not label.startswith(target+"_"):
                continue
            selected = [r for r in rows if r["label"]==label]
            focuses = [r for r in selected if r["group"]==target]
            guard = [r for r in selected if r["group"]=="preservation"]
            assert len(focuses)==len(guard)==6
            a = [row["metrics"] for row in focuses]
            loses = [r["name"] for r in selected
                     if teachers[r["name"]]["passed"] and not r["metrics"]["passed"]]
            physically_valid = all(r["metrics"]["survived"] and r["metrics"]["pitch_peak_deg"]<=5.
                                   and min(r["metrics"]["min_left_n"],r["metrics"]["min_right_n"])>=25.
                                   and not (r["metrics"]["torso_contact"] or r["metrics"]["leg_contact"])
                                   for r in selected)
            scores[label] = {
                "target":target, "target_passes":sum(r["passed"] for r in a),
                "unacceptable_baseline_losses":loses, "target_mean_x_rms_m":float(np.mean([r["x_rms_error_m"] for r in a])),
                "target_mean_peak_x_m":float(np.mean([r["x_peak_error_m"] for r in a])),
                "physically_valid":physically_valid,
            }
            if not loses and physically_valid:
                r = scores[label]
                eligible.append((-r["target_passes"],r["target_mean_x_rms_m"],r["target_mean_peak_x_m"],label))
        result[target] = min(eligible)[-1] if eligible else None
    return result, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bundle = protocol.load()
    dev = bundle["payload"]["development"]
    args.output.mkdir()
    for label in CANDIDATES:
        (args.output/label).mkdir()
    cases = [(label,record,args.output) for label in CANDIDATES for record in dev
             if label=="teacher" or record["profile"]["stratum"] in ("preservation",label.split("_")[0])]
    with ProcessPoolExecutor(4) as pool:
        rows = []
        for r in pool.map(job, cases):
            rows.append(r)
            print(r["label"],r["name"],r["metrics"]["passed"],flush=True)
    result, scores = choose(rows)
    phys.write_json(args.output/"summary.json", {"suite_sha256":bundle["sha256"], "settings":
                    {name:asdict(value) for name,value in CANDIDATES.items()}, "selection":result,
                    "selection_scores":scores, "results":rows})
    print(result,flush=True)


if __name__ == "__main__":
    main()
