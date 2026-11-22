"""Single fixed-budget confirmation replay for each of the six Stage 7 policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
import yaml

from controllers.balance_controller import BalanceGains
from docs.stage4.evaluate import diagnostics_for, explicit_cases
from docs.stage6 import evaluate as stage6_eval
from rl.evaluate import _build_env_from_resolved
from rl.heldout_suite import heldout_v2_states
from rl.policies import LQRPolicy
from rl.provenance import source_hash
from rl.stage6_suite import load_suite as load_stage6
from rl.stage7 import CONFIG, JOBS, UPDATES, reward_fields
from rl.stage7_suite import load_suite
from scripts.evaluate_stage2 import optimizer_equal, replay_config
from scripts.run_stage4 import read
from scripts.run_stage7 import inventory, preflight

PRIMARY="stage7_confirmation"
SIZES={PRIMARY:80,"stage6_recovery":80,"selection_reference":15}
COMPONENTS=("alive","pitch","pitch_rate","position","wheel_speed","action","action_osc","opposition","total")


class RewardEnv(stage6_eval.ControlRecorder):
    def step(self, action):
        pre=self._get_obs()
        result=super().step(action)
        row=self.controls[-1]
        row.update(reward_fields(pre,row["lqr_nm"],row["residual_nm"], result[-1],self.env_cfg.opposition_mode))
        return result


def cases():
    return {PRIMARY:explicit_cases(load_suite()),"stage6_recovery":explicit_cases(load_stage6()),
            "selection_reference":[(state,None,{}) for state in heldout_v2_states()]}


def torque_stats(rows):
    base=np.array([r["lqr_nm"] for r in rows])
    correction=np.array([r["residual_nm"] for r in rows])
    realized=np.array([.5*(r["left_nm"]+r["right_nm"])-r["lqr_nm"] for r in rows])
    gate=np.array([r["opposition_gate"] for r in rows],dtype=bool)
    active=np.array([r["shadow_penalty"]>0 for r in rows])
    b=np.abs(base[gate])
    canceled=np.clip(-np.sign(base[gate])*realized[gate],0.,b)
    return {"samples":len(rows),"gate_samples":int(gate.sum()),"opposing_samples":int(active.sum()),
            "applied_samples":sum(r["opposition_penalty"]>0 for r in rows),
            "dot":float(base@correction),"lqr_square":float(base@base),"residual_square":float(correction@correction),
            "gate_baseline_abs_sum_nm":float(b.sum()),"gate_canceled_abs_sum_nm":float(canceled.sum()),
            "shadow_sum":sum(r["shadow_penalty"] for r in rows),
            "deduction_sum":sum(r["opposition_penalty"] for r in rows)}


def measure(env,policy,suites,stream=None):
    result={}
    for group,records in suites.items():
        rows=[]
        for case in records:
            filesink=stream if group==PRIMARY else None
            key=stage6_eval.PRIMARY
            row,=stage6_eval.replay(env,policy,{key:[case]},filesink)[key]
            controls=env.controls
            row.update(behavior=torque_stats(controls),late_behavior=torque_stats(controls[-250:]),
                       reward_means={k:float(np.mean([r["reward_components"].get(k,0.) for r in controls]))
                                     for k in COMPONENTS})
            rows.append(row)
        result[group]=rows
    return result


def evaluate_job(item):
    row,mf,output=item
    label=f'{row["arm"]}_s{row["seed"]}'
    torch.set_num_threads(1)
    try:
        base=yaml.safe_load(CONFIG.read_text())
        path=Path(row["run_dir"])
        checkpoint=path/f"checkpoints/post_update_{UPDATES:05d}.zip"
        model,md=stage6_eval.load_model(checkpoint,UPDATES)
        alias,_=stage6_eval.load_model(path/"model_final.zip",UPDATES)
        if (any(not torch.equal(v,alias.policy.state_dict()[k]) for k,v in model.policy.state_dict().items())
                or not optimizer_equal(model.policy.optimizer.state_dict(),alias.policy.optimizer.state_dict())):
            raise ValueError("Final archive alias disagrees with policy or optimizer")
        env=RewardEnv(_build_env_from_resolved(replay_config(base,checkpoint)))
        policy=stage6_eval.raw_policy(model)
        obs,_=env.reset(seed=123)
        np.testing.assert_array_equal(np.clip(policy(obs),-1,1),model.predict(obs,deterministic=True)[0])
        with gzip.open(output/f"{label}_traces.jsonl.gz","xt",compresslevel=3) as stream:
            final=measure(env,policy,cases(),stream)
        diagnostics,logs,count=diagnostics_for(path)
        target=output/f"{label}.json"
        stage6_eval.write_json(target,{"runner":row,"manifest":mf,"final":final,"checkpoint_metadata":md,
                                       "optimizer":diagnostics,"episode_count":count,"episode_logs":logs})
        return target
    except Exception as error:
        stage6_eval.write_json(output/f"{label}_failure.json",{"job":label,"error":repr(error)})
        raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("runner_summary",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    ledger=read(args.runner_summary)
    rows,proof=ledger["results"],ledger["preflight"]
    expected=proof["provenance"]["source_hash"]
    if (ledger["stage"]!=7 or source_hash()!=expected
            or [(r["arm"],r["seed"]) for r in rows]!=list(JOBS)
            or any(r["status"]!="COMPLETED" for r in rows)):
        raise ValueError("Stage 7 confirmation requires the verified six-job matrix")
    current=preflight()
    for key in ("confirmation_sha256","pilot_suite_sha256","stage7_configs","opposition_spec_sha256","selection_sha1"):
        if current[key]!=proof[key]:
            raise ValueError(f"Stage 7 frozen replay input changed: {key}")
    complete=inventory(expected)
    args.output.mkdir()
    items=[]
    for row in rows:
        mf=complete[row["arm"],row["seed"]]
        if row["run_dir"]!=mf["run_dir"]:
            raise ValueError("Runner and manifest disagree")
        items.append((row,mf,args.output))
    results=[]
    with ProcessPoolExecutor(3,mp_context=mp.get_context("spawn")) as pool:
        for start in range(0,len(items),3):
            for record in pool.map(evaluate_job,items[start:start+3]):
                results.append(read(record))
                print(f"Verified {record.stem}",flush=True)
    base=yaml.safe_load(CONFIG.read_text())
    env=RewardEnv(_build_env_from_resolved(replay_config(base)))
    with gzip.open(args.output/"LQR_traces.jsonl.gz","xt",compresslevel=3) as stream:
        lqr=measure(env,LQRPolicy(BalanceGains()).predict,cases(),stream)
    parity=read(Path(proof["release_gate"]["checks"]["parity"]["path"]))["groups"]
    for key,group in ((PRIMARY,"stage7_80"),("stage6_recovery","stage6_80"),("selection_reference","selection15")):
        rows=[[row["state"],row["pass"],row["steps"]] for row in lqr[key]]
        if rows!=parity[group]["outcomes"]:
            raise ValueError(f"Stage 7 LQR outcomes changed after parity: {key}")
    stage6_eval.write_json(args.output/"evaluation.json",{"ledger":str(args.runner_summary),"preflight":proof,
                                                         "runs":results,"lqr":lqr})
    print("Stage 7 confirmation replay complete.",flush=True)


if __name__=="__main__":
    main()
