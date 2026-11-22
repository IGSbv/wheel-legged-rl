"""Physical control parity and archived Stage 6 baseline replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import torch
import yaml

from controllers.balance_controller import BalanceGains
from docs.stage4.evaluate import explicit_cases
from docs.stage6.evaluate import ControlRecorder, load_model, raw_policy, replay
from docs.stage6.validation import ParityEnv
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from rl.evaluate import _build_env_from_resolved
from rl.heldout_rollout import run_heldout_episode
from rl.heldout_suite import heldout_v2_states
from rl.opposition import ORIGINAL, REGULARIZED, SPEC_SHA256
from rl.policies import LQRPolicy
from rl.provenance import source_hash
from rl.stage6 import forced_zero
from rl.stage6_suite import load_suite as load_stage6
from rl.stage7 import CONFIG, RESET_PROFILE, ROOT
from rl.stage7_suite import FINGERPRINT, load_suite
from rl.success_criteria import VERDICT_INVALID, evaluate_episode
from scripts.evaluate_stage2 import replay_config
from scripts.run_stage4 import read

SNAPSHOT = "02ab35f6bd488bc9c38457e7d15a7086652ac5d3"
ARCHIVE = ROOT / "runs/stage6_execution.qdbo463m"
HISTORICAL_INDICES = (0, 17, 26, 50, 74)


class RecordingEnv(ParityEnv):
    def __init__(self, mode):
        cfg = EnvConfig(residual_limit_nm=None if mode is None else 2., opposition_mode=mode or ORIGINAL)
        WheelLeggedBalanceEnv.__init__(self, cfg)
        self.cycles, self.evidence = [], []


def check_case(case):
    state, initial, _ = case
    direct = RecordingEnv(None)
    lqr = LQRPolicy(BalanceGains()).predict
    baseline = run_heldout_episode(direct, state, lqr, initial_state=initial)
    grade = evaluate_episode(baseline.trace)
    if grade.verdict == VERDICT_INVALID:
        raise ValueError(f"Invalid baseline trace for {state.name}")
    for mode in (ORIGINAL, REGULARIZED):
        env = RecordingEnv(mode)
        rollout = run_heldout_episode(env, state, forced_zero, initial_state=initial)
        result = evaluate_episode(rollout.trace)
        np.testing.assert_array_equal(rollout.initial_qpos, baseline.initial_qpos)
        np.testing.assert_array_equal(rollout.initial_qvel, baseline.initial_qvel)
        np.testing.assert_array_equal(env.cycles, direct.cycles)
        if env.evidence != direct.evidence or (grade.verdict,grade.reasons)!=(result.verdict,result.reasons):
            raise ValueError(f"Stage 7 zero-parity failed for {state.name}, {mode}")
    return (state.name, bool(grade.passed), baseline.n_steps)


def source_parity():
    module = types.ModuleType("archived_stage6_env")
    module.__file__ = str(ROOT/"rl/envs/wheel_legged_balance.py")
    sys.modules[module.__name__] = module
    code = subprocess.check_output(["git","show",f"{SNAPSHOT}:rl/envs/wheel_legged_balance.py"],text=True,cwd=ROOT)
    exec(compile(code,module.__file__,"exec"),module.__dict__)
    old=module.WheelLeggedBalanceEnv(module.EnvConfig(residual_limit_nm=2.,reset_distribution=RESET_PROFILE))
    new=WheelLeggedBalanceEnv(EnvConfig(residual_limit_nm=2.,reset_distribution=RESET_PROFILE))
    cycles=0
    for seed in (63,64,65):
        for i in range(20):
            kwargs={"seed":seed} if i==0 else {}
            a,b=old.reset(**kwargs),new.reset(**kwargs)
            np.testing.assert_array_equal(a[0],b[0])
            np.testing.assert_array_equal(old.data.qpos,new.data.qpos)
            np.testing.assert_array_equal(old.data.qvel,new.data.qvel)
            assert a[1]==b[1]
            for j in range(35):
                u=[.3*np.sin(i+j/5.)]
                a,b=old.step(u),new.step(u)
                np.testing.assert_array_equal(a[0],b[0])
                np.testing.assert_array_equal(old.data.qpos,new.data.qpos)
                np.testing.assert_array_equal(old.data.qvel,new.data.qvel)
                assert a[1:]==b[1:]
                cycles+=1
                if a[2] or a[3]:
                    break
    return {"resets":60,"exact_cycles":cycles}


def persisted_trace_parity():
    torch.set_num_threads(1)
    base=yaml.safe_load(CONFIG.read_text())
    cases=explicit_cases(load_stage6())
    targets={cases[i][0].name:cases[i] for i in HISTORICAL_INDICES}
    runs=[r for r in read(ARCHIVE/"summary.json")["results"] if r["arm"]=="R2"]
    output={}
    for r in runs:
        seed=r["seed"]
        checkpoint=Path(r["run_dir"])/"checkpoints/post_update_00013.zip"
        model,_=load_model(checkpoint,13)
        env=ControlRecorder(_build_env_from_resolved(replay_config(base,checkpoint)))
        policy=raw_policy(model)
        count=cycles=0
        with gzip.open(ARCHIVE/"evaluation"/f"R2_s{seed}_traces.jsonl.gz","rt") as stream:
            for line in stream:
                old=json.loads(line)
                if old["state"] not in targets:
                    continue
                from io import StringIO
                buffer=StringIO()
                replay(env,policy,{"stage6_recovery":[targets[old["state"]]]},buffer)
                new=json.loads(buffer.getvalue())
                if old!=new:
                    raise ValueError(f"Archived Stage 6 R2 trace changed: {seed}/{old['state']}")
                count+=1
                cycles+=len(new["controls"])
        if count!=len(targets):
            raise ValueError("Missing archived Stage 6 comparison")
        output[seed]={"episodes":count,"cycles":cycles}
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    before=source_hash()
    groups={"selection15":[(s,None,{}) for s in heldout_v2_states()],
            "stage6_80":explicit_cases(load_stage6()),"stage7_80":explicit_cases(load_suite())}
    results={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group,cases in groups.items():
            rows=list(pool.map(check_case,cases,chunksize=2))
            results[group]={"states":len(rows),"passes":sum(row[1] for row in rows),
                            "cycles":sum(row[2] for row in rows),"outcomes":rows}
    if (results["selection15"]["passes"],results["stage6_80"]["passes"])!=(15,60):
        raise ValueError("Historical LQR baseline changed")
    payload={"status":"PASS","source_sha1":before,"confirmation_sha256":FINGERPRINT,
             "spec_sha256":SPEC_SHA256,"max_difference":0.,"groups":results,
             "historical_source_parity":source_parity(),"archived_checkpoint_traces":persisted_trace_parity()}
    if source_hash()!=before:
        raise ValueError("Source changed during Stage 7 parity")
    with args.output.open("x") as stream:
        json.dump(payload,stream,indent=2,allow_nan=False)
    print({group:(r["states"],r["passes"],r["cycles"]) for group,r in results.items()})
    print(payload["historical_source_parity"],payload["archived_checkpoint_traces"])


if __name__=="__main__":
    main()
