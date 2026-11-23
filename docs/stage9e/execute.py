"""Stage 9E preflight, exact parity, clean trials and frozen stress trials."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from docs.stage9c import replay
from docs.stage9d import evaluate as stage9d_eval
from docs.stage9e import protocol, simulation
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive

META=("stage9d_checkpoint_audit.json","historical_audit.log","physics.log","rl.log","independent_preflight_review.txt")


def source_hashes():
    paths=("docs/stage9e/protocol.py","docs/stage9e/simulation.py","docs/stage9e/execute.py",
           "docs/stage9e/timing.py","tests/test_stage9e.py")
    return {name:phys.sha256_file(protocol.ROOT/name) for name in paths}


def prior_checks(out):
    data=stage9d_eval.protocol.load()
    checks=stage9d_eval.checks_train(protocol.D_RUN,data)
    release=legacy.read(protocol.D_RUN/"release.json")
    if (release["suite_sha256"]!=data["sha256"] or release["checkpoint_sha256"]!=
            {str(s):item["sha256"] for s,item in checks.items()} or
            any(phys.sha256_file(protocol.D_RUN/k)!=v for k,v in release["files"].items())):
        raise ValueError("Stage 9D frozen checkpoint or archived release mismatch")
    if out:
        from docs.stage9d.protocol import BASE
        evidence={"stage9d_release":phys.sha256_file(protocol.D_RUN/"release.json"),
                  "models":{str(s):{"stage9d":d["sha256"],"stage9a_seed":BASE[s],
                                   "stage9a":d["identity"]["base_sha256"],"epoch":d["epoch"]}
                            for s,d in checks.items()}}
        phys.write_json(out/"stage9d_checkpoint_audit.json",evidence)
    return checks


def expected(kind,bundle,scope=None):
    cases=bundle["payload"]["cases"]
    if kind=="clean":
        return [("clean",r,l,protocol.CLEAN,0) for r in cases for l in protocol.ALL]+[
                ("negative",r,l,protocol.CLEAN,0) for r in protocol.negative_controls() for l in protocol.ALL]
    groups=bundle["payload"]["contract"]
    pairs=set(groups["paired"]); singles=set(groups["single"])
    studies=[]
    if scope in (None,"single"):
        studies.extend(("single",r,l,rule,s) for r in cases if r["profile"]["name"] in singles
                    for rule in protocol.SINGLE for s in rule["seeds"] for l in protocol.CORE)
    if scope in (None,"paired"):
        studies.extend(("paired",r,l,rule,s) for r in cases if r["profile"]["name"] in pairs
                    for rule in protocol.PERTURBATIONS for s in rule["seeds"] for l in protocol.CORE)
    return studies


def key(scope, label, name, setting, seed):
    return scope,label,name,setting,seed


def task_key(job):
    scope,r,label,setting,s=job
    return key(scope,label,r["profile"]["name"],setting["name"],s)


def row_key(row):
    return key(row["scope"],row["controller"],row["case"],row["setting"],row["noise_seed"])


def episode(job):
    desc,root,checks=job
    scope,record,label,setting,seed=desc
    name=record["profile"]["name"]
    short={"scope":scope,"case":name,"controller":label,"setting":setting["name"],"noise_seed":seed,
           "stratum":record["profile"].get("stratum","negative"),"side":record["profile"].get("side")}
    folder=root/scope/setting["name"]/f"s{seed}"/label
    folder.mkdir(parents=True,exist_ok=True)
    try:
        raw=simulation.simulator(record,label,simulation.factory(label,checks),setting,seed)
    except simulation.InvalidStart as error:
        failure={**short,"status":"INVALID_INITIALIZATION","error":str(error),"expected_initial":record["initial"]}
        phys.write_json(folder/f"{name}_invalid_initialization.json",failure)
        if setting["torso_factor"]==1.:
            raise
        return failure
    path=folder/f"{name}.json.gz"
    replay.save(path,raw)
    m=simulation.assess(raw,record)
    if m["reactivated"] or (m["first_armed"] is False and m["active_cycles"]):
        raise ValueError("Recovery state machine unexpectedly retriggered")
    if m["correction_peak_nm"]>.40:
        raise ValueError("Frozen residual exceeded its authorized envelope")
    return {**short,"status":"COMPLETE","metrics":m,"trace":str(path),"sha256":phys.sha256_file(path),
            "tape_sha256":raw["stage9e"]["noise_tape_sha256"],"model":raw["stage9e"]["model"]}


def compound_cases():
    old=stage9d_eval.cases(stage9d_eval.protocol.load())
    groups={g:old[g] for g in (*stage9d_eval.OLD_GROUPS,"independent")}
    ledger=legacy.read(protocol.D_RUN/"evaluation/summary.json")
    ix={(r["label"],r["group"],r["name"]):r for r in ledger["rows"]}
    return [(label,g,r,ix[label,g,r["profile"]["name"]])
            for label in stage9d_eval.MODELS for g,records in groups.items() for r in records]


def parity(job):
    task,root,checks=job
    label,group,record,prior=task
    desc=("parity",record,label,protocol.CLEAN,0)
    row=episode((desc,root,checks))
    p=Path(prior["trace"])
    if phys.sha256_file(p)!=prior["sha256"]:
        raise ValueError("Archived Stage 9D replay changed")
    archived=archive(p)
    raw=archive(Path(row["trace"]))
    for k in ("samples","initial","terminated","truncated","substep_columns"):
        if raw[k]!=archived[k]:
            raise ValueError(f"Zero-change state, clocks or physical completion diverged at {row['case']}/{k}")
    for a,b in zip(raw["controls"],archived["controls"],strict=True):
        if any(a[k]!=v for k,v in b.items()) or a["observation"]!=a["measurement"]:
            raise ValueError(f"Zero-change observation, action or physical witness diverged at {row['case']}")
    if row["metrics"]["passed"]!=prior["passed"] or not row["metrics"]["passed"]:
        raise ValueError("Established nominal grade changed")
    if group in stage9d_eval.OLD_GROUPS and (row["metrics"]["active_cycles"] or row["metrics"]["first_armed"]):
        raise ValueError("Historical inactive case latched")
    return {**row,"archive_sha256":prior["sha256"],"original_group":group,
            "cycles":len(raw["controls"]),"exact":True}


def run_jobs(desc,folder,checks,fn):
    folder.mkdir()
    rows=[]
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(fn,[(value,folder,checks) for value in desc],chunksize=1):
            rows.append(r)
            print(r["scope"],r["setting"],r["noise_seed"],r["controller"],r["case"],
                  r.get("metrics",{}).get("passed",r["status"]),flush=True)
    return rows


def proof(run,bundle):
    for key,phrase in (("physics","71 passed"),("rl","248 passed")):
        if (run/f"{key}.exit").read_text().strip()!="0" or phrase not in (run/f"{key}.log").read_text():
            raise ValueError("Full regressions not authenticated")
    if not (run/"historical_audit.log").read_text().endswith("PASS\n"):
        raise ValueError("Historical audit missing")
    if not (run/"independent_preflight_review.txt").read_text().startswith("PASS"):
        raise ValueError("Independent preflight review missing")
    parity_file=run/"parity/summary.json"
    old=legacy.read(parity_file)
    if (old["source_sha256"]!=source_hashes() or old["protocol_sha256"]!=bundle["sha256"]
            or len(old["rows"])!=258 or not all(r["exact"] for r in old["rows"])):
        raise ValueError("Exact nominal evidence missing")
    for r in old["rows"]:
        if phys.sha256_file(Path(r["trace"]))!=r["sha256"]:
            raise ValueError("Nominal parity trace bytes changed")
    return {"status":"GO","source_sha256":source_hashes(),"frozen_protocol_sha256":bundle["sha256"],
            "tests_and_prior_sha256":{f:phys.sha256_file(run/f) for f in (*META,"parity/summary.json")}}


def summarize_jobs(kind, bundle, rows, scope=None):
    tasks=expected(kind,bundle,scope)
    actual=list(map(row_key,rows))
    if actual!=list(map(task_key,tasks)) or len(set(actual))!=len(tasks):
        raise ValueError("Missing, duplicated, reordered or mismatched result rows")
    tapes={}
    for r in rows:
        if r["status"]!="COMPLETE":
            continue
        k=(r["case"],r["setting"],r["noise_seed"])
        if k in tapes and tapes[k]!=r["tape_sha256"]:
            raise ValueError("Paired observation noise realization changed")
        tapes[k]=r["tape_sha256"]
    return {"status":"COMPLETE","protocol_sha256":bundle["sha256"],"rows":rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("parity","release","clean","single","paired"))
    parser.add_argument("run",type=Path)
    a=parser.parse_args()
    bundle=protocol.load()
    checks=prior_checks(a.run if a.mode=="parity" else None)
    if a.mode=="parity":
        folder=a.run/"parity"
        rows=run_jobs(compound_cases(),folder,checks,parity)
        phys.write_json(folder/"summary.json",{"protocol_sha256":bundle["sha256"],
                         "source_sha256":source_hashes(),"rows":rows})
    elif a.mode=="release":
        phys.write_json(a.run/"release.json",proof(a.run,bundle))
    else:
        stored=legacy.read(a.run/"release.json")
        if stored!=proof(a.run,bundle):
            raise ValueError("Preflight release changed")
        phase=a.mode
        if phase!="clean":
            old=legacy.read(a.run/"clean/summary.json")
            if old!=summarize_jobs("clean",bundle,old["rows"]):
                raise ValueError("Clean independent evaluation must precede perturbations")
        if phase=="paired":
            old=legacy.read(a.run/"single/summary.json")
            if old!=summarize_jobs("single",bundle,old["rows"],"single"):
                raise ValueError("Single-axis noise experiment must precede combined perturbations")
        folder=a.run/phase
        rows=run_jobs(expected(phase,bundle,None if phase=="clean" else phase),folder,checks,episode)
        proof_=summarize_jobs(phase,bundle,rows,None if phase=="clean" else phase)
        phys.write_json(folder/"summary.json",proof_)
        print("Completed",phase,len(rows),flush=True)


if __name__=="__main__":
    main()
