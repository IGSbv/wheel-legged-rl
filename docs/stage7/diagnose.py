"""Quantify the Stage 7 intervention using archived Stage 6 evidence only."""

import argparse
import gzip
import json
from pathlib import Path
import re

import numpy as np

from rl.opposition import SPEC, SPEC_SHA256, opposition
from rl.stage4 import ROOT
from scripts.run_stage4 import read

ARCHIVE = ROOT / "runs/stage6_execution.qdbo463m"


def median_range(values):
    return {"min": float(np.min(values)), "median": float(np.median(values)), "max": float(np.max(values))}


def counterfactual(seed):
    costs, effort, slew, position, pitch_cost = [], [], [], [], []
    total = final_n = final_active = 0
    late_base, late_resid, late_applied = [], [], []
    with gzip.open(ARCHIVE/"evaluation"/f"R2_s{seed}_traces.jsonl.gz", "rt") as stream:
        for line in stream:
            trace = json.loads(line)
            # Stage 6 logged end-cycle pitch but no cycle pitch rates. Reconstruct
            # pre-command pitch and approximate pitch rate from the sampled angles.
            pitch = np.r_[np.degrees(2*np.arctan2(trace["initial_qpos"][5], trace["initial_qpos"][3])),
                          trace["pitch_deg"][:-1]]
            rad = np.radians(pitch)
            rates = np.r_[trace["initial_qvel"][4], np.diff(rad)/trace["dt_s"]]
            previous = 0.
            horizon = len(trace["controls"])
            for i, row in enumerate(trace["controls"]):
                base, delta, command = (row[k] for k in ("lqr_nm","residual_nm","command_nm"))
                _, cost = opposition(row["x_m"], row["vx_m_s"], rad[i], rates[i], base, delta)
                if cost > 0:
                    effort.append(.01 * ((base/8)**2 - (command/8)**2))
                    slew.append(.05 * (((base-previous)/8)**2 - ((command-previous)/8)**2))
                    position.append(2*trace["x_m"][i+1]**2)
                    pitch_cost.append(20*np.radians(trace["pitch_deg"][i])**2)
                    costs.append(cost)
                previous = command
                total += 1
                if i >= horizon-250:
                    final_n += 1
                    final_active += int(cost > 0)
                    late_base.append(base); late_resid.append(delta); late_applied.append(row["left_nm"])
    old_advantage = np.asarray(effort)+np.asarray(slew)
    late_dot = float(np.dot(late_base, late_resid)/(np.linalg.norm(late_base)*np.linalg.norm(late_resid)))
    return {"samples": total, "activation": len(costs)/total, "late_activation": final_active/final_n,
            "explicit_effort_saving": median_range(effort), "explicit_slew_saving": median_range(slew),
            "explicit_total_saving": median_range(old_advantage), "proposed_cost": median_range(costs),
            "fraction_cost_exceeds_saving": float(np.mean(np.asarray(costs)>old_advantage)),
            "position_cost": median_range(position), "pitch_cost": median_range(pitch_cost),
            "late_cosine": late_dot, "late_applied_rms_nm": float(np.sqrt(np.mean(np.square(late_applied))))}


def optimizer(seed):
    data=read(ARCHIVE/"evaluation"/f"R2_s{seed}.json")
    diag=data["optimizer"]
    manifest=data["manifest"]
    report=read(Path(manifest["run_dir"])/"selection_report.json")
    scores={}
    for item in report["scores_ordered"]:
        name=Path(item["checkpoint_path"]).name
        if match:=re.fullmatch(r"post_update_(\d+)\.zip",name):
            scores[int(match[1])]={"passed":round(15*item["pass_rate"]),
                                  "peak_mm":1000*item["peak_x_m"]}
    fields=("rollout/ep_len_mean","policy/gaussian_clip_frac","policy/std_mean",
            "reward/position_mean","reward/pitch_mean","reward/pitch_rate_mean",
            "reward/wheel_speed_mean","reward/action_mean","reward/action_osc_mean")
    return {"selection_updates":dict(sorted(scores.items())), "diagnostics":{key:diag[key] for key in fields}}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    rows={}
    for seed in (60,61,62):
        rows[seed]={**counterfactual(seed), **optimizer(seed)}
    evidence={"status":"PASS","spec":SPEC,"spec_sha256":SPEC_SHA256,"R2":rows}
    with args.output.open("x") as stream:
        json.dump(evidence,stream,indent=2,allow_nan=False)
    for seed, row in rows.items():
        print(seed,{k:v for k,v in row.items() if k!="diagnostics"})


if __name__=="__main__":
    main()
