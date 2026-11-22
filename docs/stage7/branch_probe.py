"""Exact one-cycle branches from archival Stage 6 traces."""

import argparse
import copy
import gzip
import json
from pathlib import Path

import mujoco
import numpy as np

from docs.stage7.diagnose import ARCHIVE
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from rl.opposition import opposition
from rl.stage6_suite import load_suite

CYCLES = (250, 375, 499)
CARRY = ("_step_idx", "_last_applied_action", "_prev_action", "_both_wheels_off_counter")


def measure(seed, states):
    base=WheelLeggedBalanceEnv(EnvConfig(residual_limit_nm=2.))
    zero=WheelLeggedBalanceEnv(EnvConfig(residual_limit_nm=2.))
    measurements=[]
    with gzip.open(ARCHIVE/"evaluation"/f"R2_s{seed}_traces.jsonl.gz","rt") as stream:
        for index,line in enumerate(stream):
            if index%8:
                continue
            saved=json.loads(line)
            condition=states[saved["state"]]["condition"]
            base.reset(seed=condition["seed"],options={"init_pitch_rad":np.radians(condition["init_pitch_deg"])})
            base.data.qpos[:],base.data.qvel[:]=saved["initial_qpos"],saved["initial_qvel"]
            mujoco.mj_forward(base.model,base.data)
            for i,row in enumerate(saved["controls"]):
                alternative=None
                if i in CYCLES:
                    pitch,rate,x,vx=map(float,base._get_obs()[:4])
                    _,penalty=opposition(x,vx,pitch,rate,row["lqr_nm"],row["residual_nm"])
                    if penalty>0:
                        mujoco.mj_copyData(zero.data,base.model,base.data)
                        zero.posture=copy.copy(base.posture)
                        for field in CARRY:
                            setattr(zero,field,getattr(base,field))
                        alternative=zero.step([0.])
                step=base.step([row["raw_policy_action"]])
                if (step[-1]["wheel_tau_Nm"]!=row["command_nm"]
                        or base.data.joint("root").qpos[0]!=saved["x_m"][i+1]):
                    raise ValueError(f"Archived trajectory changed at {seed}/{saved['state']}/{i}")
                if alternative is not None:
                    chosen,reference=step[-1]["reward_components"],alternative[-1]["reward_components"]
                    explicit=sum(chosen[k]-reference[k] for k in ("action","action_osc"))
                    total=step[1]-alternative[1]
                    measurements.append({"state":saved["state"],"cycle":i,"total_advantage":total,
                                         "explicit_advantage":explicit,"state_remainder":total-explicit,"cost":penalty})
    return {"n":len(measurements),
            "median":{key:float(np.median([r[key] for r in measurements]))
                      for key in ("total_advantage","explicit_advantage","state_remainder","cost")},
            "reversed":sum(r["cost"]>r["total_advantage"] for r in measurements),"rows":measurements}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    states={row["condition"]["name"]:row for row in load_suite()["states"]}
    result={seed:measure(seed,states) for seed in (60,61,62)}
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print({seed:{k:v for k,v in row.items() if k!="rows"} for seed,row in result.items()})


if __name__=="__main__":
    main()
