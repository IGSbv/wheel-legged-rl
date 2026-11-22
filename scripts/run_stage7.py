"""Release checks and sequential execution for Stage 7."""

import argparse
import fcntl
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

from rl.envs import WheelLeggedBalanceEnv
from rl.opposition import REGULARIZED, SPEC_SHA256, opposition
from rl.stage7 import (
    ACTUAL, ARMS, CHECKPOINT_BASE, CONFIG, JOBS, LIMIT, PROTOCOL, REQUESTED,
    RESET_PROFILE, ROLLOUT_SIZE, ROOT, SMOKE_BASE, SMOKE_JOB, SMOKE_PROTOCOL, UPDATES,
    config_hash, frozen_training_config, verify_training_config,
)
from rl.stage7_suite import load_suite, validate_confirmation
from scripts import run_stage4, run_stage5, run_stage6

RUNS = ROOT/"runs"
CHECKS = {"physics","rl","parity","smoke","diagnosis","stage6_audit"}


def command(arm,seed,protocol=PROTOCOL,evidence=None):
    budget = ROLLOUT_SIZE if protocol==SMOKE_PROTOCOL else REQUESTED
    args = [sys.executable,"-u","-m","rl.train_ppo","--config",str(CONFIG),"--arm",arm,
            "--seed",str(seed),"--total-timesteps",str(budget),"--reset-distribution",RESET_PROFILE,
            "--reset-protocol",protocol,"--residual-limit-nm",str(LIMIT),"--opposition-mode",ARMS[arm],
            "--require-valid-evidence"]
    if evidence is not None:
        args.extend(("--stage7-evidence",str(evidence.resolve())))
    return args


def verify_reward_log(path, mode, actual):
    count=0
    with gzip.open(path/"residual_actions.jsonl.gz","rt") as stream:
        for line in stream:
            row=json.loads(line)
            count+=1
            gate,cost=opposition(row["pre_x_m"],row["pre_vx_m_s"],row["pre_pitch_rad"],
                                row["pre_pitch_rate"],row["lqr_nm"],row["residual_nm"])
            components=row["reward_components"]
            applied=cost if mode==REGULARIZED else 0.
            total=sum(components[k] for k in ("alive","pitch","pitch_rate","position","wheel_speed","action","action_osc"))-applied
            if (row["opposition_gate"]!=gate or row["shadow_penalty"]!=cost or row["opposition_penalty"]!=applied
                    or components.get("opposition",0.)!=-applied or not math.isclose(components["total"],total,abs_tol=1e-12)):
                raise ValueError(f"Bad Stage 7 reward at {path}, transition {count}")
    if count!=actual:
        raise ValueError(f"Incomplete Stage 7 reward evidence in {path}")


def verify_completed(path,arm,seed,source,protocol=PROTOCOL):
    smoke=protocol==SMOKE_PROTOCOL
    budget, updates=(ROLLOUT_SIZE,1) if smoke else (REQUESTED,UPDATES)
    cfg=frozen_training_config(arm)
    extra=verify_training_config(arm,seed,budget,cfg,protocol)
    manifest=run_stage4.verify_completed(path,arm,seed,source,cfg=cfg,required_extra=extra,requested=budget,
                                          updates_expected=updates,required_checkpoints=(updates,))
    run_stage5.verify_reset_logs(path,"position_velocity_reset",seed,manifest["n_envs"])
    run_stage6.verify_telemetry(path,LIMIT,manifest["actual_timesteps"])
    verify_reward_log(path,ARMS[arm],manifest["actual_timesteps"])
    return manifest


def inventory(source):
    found={}
    for path in sorted(CHECKPOINT_BASE.glob("*")):
        manifest=run_stage4.read(path/"manifest.json")
        key=(manifest["arm"],manifest["seed"])
        if key not in JOBS or key in found or manifest["status"]!="COMPLETED":
            raise ValueError(f"Unexpected, duplicate or incomplete Stage 7 artifact preserved: {path}")
        found[key]=verify_completed(path,*key,source)
    return found


def preflight():
    parent=run_stage6.preflight()
    common, hashes=None,{}
    for arm,seed in JOBS:
        cfg=frozen_training_config(arm)
        verify_training_config(arm,seed,REQUESTED,cfg,PROTOCOL)
        hashes[arm]=config_hash(cfg)
        del cfg["reward"]["opposition_mode"]
        if common is not None and cfg!=common:
            raise ValueError("Stage 7 configuration differs beyond reward mode")
        common=cfg
    if len(set(JOBS))!=6 or ACTUAL*len(JOBS)!=319_488:
        raise ValueError("Stage 7 matrix changed")
    suite=load_suite()
    return {
        **parent, "confirmation_sha256":suite["sha256"], "stage7_support":validate_confirmation(WheelLeggedBalanceEnv(),suite),
        "stage7_configs":hashes,"stage7_jobs":len(JOBS),"stage7_budget":[REQUESTED,ACTUAL,UPDATES],
        "opposition_spec_sha256":SPEC_SHA256,
    }


def check_parity(path,preflight_result):
    evidence=run_stage4.read(path)
    if (evidence["status"]!="PASS" or evidence["max_difference"]!=0
            or evidence["source_sha1"]!=preflight_result["provenance"]["source_hash"]
            or evidence["confirmation_sha256"]!=preflight_result["confirmation_sha256"]
            or evidence["spec_sha256"]!=SPEC_SHA256
            or {k:v["states"] for k,v in evidence["groups"].items()}!={"selection15":15,"stage6_80":80,"stage7_80":80}
            or any(row["episodes"]!=5 for row in evidence["archived_checkpoint_traces"].values())
            or set(evidence["archived_checkpoint_traces"])!={"60","61","62"}):
        raise ValueError("Stage 7 parity proof is missing or stale")


def require_release(path,preflight_result):
    release=run_stage4.read(path)
    if (release["decision"]!="GO" or release["source_sha1"]!=preflight_result["provenance"]["source_hash"]
            or release["confirmation_sha256"]!=preflight_result["confirmation_sha256"]
            or set(release["checks"])!=CHECKS):
        raise ValueError("Stage 7 release evidence is missing or stale")
    for row in release["checks"].values():
        if row["status"]!="PASS" or hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest()!=row["sha256"]:
            raise ValueError("A Stage 7 release check changed")
    check_parity(Path(release["checks"]["parity"]["path"]),preflight_result)
    diagnosis=run_stage4.read(Path(release["checks"]["diagnosis"]["path"]))
    if diagnosis["status"]!="PASS" or diagnosis["spec_sha256"]!=SPEC_SHA256:
        raise ValueError("Stage 7 diagnosis does not support this frozen coefficient")
    return release


def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--execute",type=Path,metavar="RELEASE_JSON")
    modes.add_argument("--smoke",type=Path,metavar="PARITY_JSON")
    args=parser.parse_args()
    with (RUNS/".stage7.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        proof=preflight()
        source=proof["provenance"]["source_hash"]
        print(json.dumps(proof,indent=2),flush=True)
        if args.smoke:
            check_parity(args.smoke,proof)
            if any((SMOKE_BASE/source).glob("*")):
                raise RuntimeError("Stage 7 smoke artifacts already exist at this fingerprint")
            folder=Path(tempfile.mkdtemp(dir=RUNS,prefix="stage7_smoke."))
            print(f"Stage 7 smoke record: {folder}",flush=True)
            run_stage4.run(folder,proof,{},stage="7-smoke",jobs=(SMOKE_JOB,),
                           command=lambda *job:command(*job,protocol=SMOKE_PROTOCOL,evidence=args.smoke),
                           verify=lambda *job:verify_completed(*job,protocol=SMOKE_PROTOCOL))
            return
        complete=inventory(source)
        for arm,seed in JOBS:
            print("Verified, will reuse:" if (arm,seed) in complete else "Missing:",
                  " ".join(command(arm,seed,evidence=args.execute)),flush=True)
        if args.execute:
            proof["release_gate"]=require_release(args.execute,proof)
            folder=Path(tempfile.mkdtemp(dir=RUNS,prefix="stage7_execution."))
            print(f"Stage 7 record: {folder}",flush=True)
            run_stage4.run(folder,proof,complete,stage=7,jobs=JOBS,
                           command=lambda *job:command(*job,evidence=args.execute),verify=verify_completed)


if __name__=="__main__":
    main()
