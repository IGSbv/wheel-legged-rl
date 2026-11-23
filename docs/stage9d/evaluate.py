"""Separate preservation preflight from final autonomous recovery evaluation."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from controllers.reference_tracking import Reference
from docs.stage9c import protocol as stage9c
from docs.stage9c import replay
from docs.stage9d import collect, protocol, train
from docs.stage9d.controller import BOUND_NM, RecoveryStudent
from rl import stage9b
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive

OLD_GROUPS=("validation","historical_regression","historical_confirmation","confirmation")
PRESERVATION=(*OLD_GROUPS,"stage9b_preserved","stage9c_nominal")
MODELS=tuple(f"student_{s}" for s in protocol.SEEDS)
ALL=("lqr","expert","bc_66","bc_67","bc_68",*MODELS)
C_KEY={**{group:group for group in OLD_GROUPS},"stage9b_preserved":"stage9b_other",
       "known_holds":"diagnostics","stage9c_holds":"independent","stage9c_nominal":"independent"}


def sources():
    files=("audit.py","evaluate.py","protocol.py","collect.py","controller.py","train.py")
    return {f"docs/stage9d/{f}":phys.sha256_file(Path(__file__).with_name(f)) for f in files} | {
            "tests/test_stage9d.py":phys.sha256_file(protocol.ROOT/"tests/test_stage9d.py")}


def checks_train(run,bundle):
    train.verified_dataset(run,bundle)
    summary=legacy.read(run/"training/summary.json")
    budget=legacy.read(run/"budget.json")["epochs"]
    if (summary["status"]!="COMPLETED" or summary["protocol_sha256"]!=bundle["sha256"]
            or summary["budget_sha256"]!=phys.sha256_file(run/"budget.json")
            or [row["seed"] for row in summary["rows"]]!=list(protocol.SEEDS)):
        raise ValueError("Training summary does not contain all three supervised jobs")
    checkpoints={}
    for row in summary["rows"]:
        path=Path(row["manifest"])
        seed=row["seed"]
        manifest=legacy.read(path)
        ident=train.identity(bundle,run,seed,protocol.BASE[seed],budget)
        if (phys.sha256_file(path)!=row["sha256"] or manifest["identity"]!=ident
                or manifest["status"]!="COMPLETED" or manifest["selected"]!=row["selected"]
                or manifest["initial"]!=0 or row["final"]!=manifest["final"] or row["final"]!=budget
                or [r["epoch"] for r in manifest["checkpoints"]]!=[n for n in train.SCHEDULE if n<=budget]):
            raise ValueError("Training records mismatch")
        for check in manifest["checkpoints"]:
            train.reload(Path(check["path"]),check["sha256"],ident,check["epoch"])
        pick=min(manifest["checkpoints"],key=lambda r:(r["validation"]["loss_nm2"],
                       r["validation"]["before_movement"]["rmse_nm"],r["epoch"]))
        if pick["epoch"]!=row["selected"]:
            raise ValueError("Validation checkpoint selection changed")
        checkpoints[seed]={k:pick[k] for k in ("path","sha256","epoch")}|{"identity":ident}
    return checkpoints


@lru_cache(maxsize=20)
def load_network(path,sha,seed,epoch,run):
    stage9b.configure(0)
    bundle=protocol.load()
    budget=legacy.read(Path(run)/"budget.json")["epochs"]
    ident=train.identity(bundle,Path(run),seed,protocol.BASE[seed],budget)
    return train.reload(Path(path),sha,ident,epoch)


@lru_cache(maxsize=1)
def archives9c():
    root=protocol.C_ROOT
    index=legacy.read(root/"evaluation/summary.json")
    if (index["release_sha256"]!=phys.sha256_file(root/"release.json")
            or index["suite_sha256"]!=stage9c.load()["sha256"]):
        raise ValueError("Stage 9C historical evidence removed or altered")
    return {(r["label"],r["group"],r["name"]):r for r in index["rows"]}


@lru_cache(maxsize=5)
def archives9b(label):
    src=legacy.read(stage9c.STAGE9B/"evaluation"/label/"results.json")
    return {(group,r["name"]):r for group,rows in src["groups"].items() for r in rows}


def archived_case(label,group,name):
    if group not in C_KEY:
        return None
    index=archives9c()
    key=("teacher" if label=="lqr" else "hold" if label=="expert" else label,C_KEY[group],name)
    if key in index:
        return index[key]
    if label.startswith("bc_") and group in (*OLD_GROUPS,"stage9b_preserved","known_holds"):
        return archives9b(label)[("stage9b" if group in ("stage9b_preserved","known_holds") else group,name)]
    return None


def factory(label,check,run):
    if label=="lqr":
        from controllers.hold_position_tracking import HoldPositionLQR
        return lambda radius:HoldPositionLQR(radius,2.24)
    if label=="expert":
        return collect.teacher
    if label.startswith("bc_"):
        stage9b.configure(0)
        return lambda _:replay.FrozenBC(int(label[-2:]))
    seed=int(label[-2:])
    net=load_network(check["path"],check["sha256"],seed,check["epoch"],str(run))
    return lambda _:RecoveryStudent(seed,net)


def augment(raw, metrics, label, make):
    rows,samples=raw["controls"],raw["samples"]
    rates=np.array([float(r["observation"][1]) for r in rows])
    metrics.update(pitch_rate_peak_rad_s=float(max(abs(rates))),pitch_rate_rms_rad_s=phys.rms(rates))
    if label.startswith("student_"):
        student,teacher=make(.09),collect.teacher(.09)
        differences, residual, clipped, demand_clip = [],[],0,0
        for tick,(row,state) in enumerate(zip(rows,samples[:-1],strict=True)):
            obs=np.asarray(row["observation"],dtype=np.float32)
            ref=Reference(**state["reference"])
            b=student.predict(obs,ref)
            if (8.*float(b[0])!=row["left_nm"] or student.telemetry!=row["recovery"]):
                raise ValueError(f"Student action mismatch at {tick}")
            action,ctx=row["left_nm"],row["recovery"]
            target=8.*float(teacher.predict(obs,ref)[0])
            if teacher.telemetry["hold_blend"]!=ctx["hold_blend"]:
                raise ValueError("Student startup blend differs from same-state H")
            if ctx["hold_blend"]:
                differences.append(action-target)
            elif ctx["residual_nm"]!=0. or action!=ctx["base_nm"]:
                raise ValueError("Inactive correction changed BC")
            residual.append(ctx["residual_nm"])
            clipped+=int(ctx["residual_clipped"])
            demand_clip+=int(ctx["wheel_clipped"])
        metrics.update(active_cycles=len(differences),correction_rms_nm=phys.rms(residual),
                       correction_peak_nm=float(max(abs(np.asarray(residual)))),
                       correction_clipped_cycles=clipped,wheel_request_clipped_cycles=demand_clip,
                       active_shadow_H_rmse_nm=phys.rms(differences) if differences else None,
                       active_shadow_H_max_nm=float(max(abs(np.asarray(differences)))) if differences else None)
    else:
        metrics.update(active_cycles=0,correction_rms_nm=0.,correction_peak_nm=0.,
                       correction_clipped_cycles=0,wheel_request_clipped_cycles=0,
                       active_shadow_H_rmse_nm=None,active_shadow_H_max_nm=None)
    return metrics


def save_record(task):
    label,group,record,root,run,check=task
    name=record["profile"]["name"]
    prior=archived_case(label,group,name)
    make=None
    if prior:
        path=Path(prior["trace"] if "trace" in prior else prior["path"])
        digest=prior["sha256"]
        if phys.sha256_file(path)!=digest:
            raise ValueError("Archived baseline digest changed")
        raw=archive(path)
        if any(raw[k]!=record[k] for k in ("initial","seed","profile")):
            raise ValueError("Historical baseline subject differs")
        raw.setdefault("predict_timing_us",None)
        metrics=replay.add_metrics(raw,phys.tracking_metrics(raw))
        if any(metrics[k]!=v for k,v in prior["metrics"].items() if k in metrics and k!="predict_timing_us"):
            raise ValueError("Historical physical grade changed")
    else:
        make=factory(label,check,run)
        raw=replay.simulate(record,make)
        raw["stage9d"]={"label":label,"group":group,"name":name,"checkpoint_sha256":check["sha256"] if check else None}
        path=root/label/group/f"{name}.json.gz"
        replay.save(path,raw)
        digest=phys.sha256_file(path)
        metrics=replay.score(raw,record)
    metrics=augment(raw,metrics,label,make)
    return {"label":label,"group":group,"name":name,"sha256":digest,"trace":str(path),
            "archived":bool(prior),"metrics":metrics,"passed":metrics["passed"]}


def cases(bundle):
    return {**protocol.historical(),"dev":bundle["payload"]["splits"]["validation"],
            "independent":bundle["payload"]["splits"]["independent"]}


def jobs(root,run,check,groups,labels,skip=None):
    tasks=[]
    for label in labels:
        for group,records in groups.items():
            if skip and skip(label,group):
                continue
            (root/label/group).mkdir(parents=True)
            tasks.extend((label,group,r,root,run,check.get(int(label[-2:])) if label in MODELS else None) for r in records)
    rows=[]
    with ProcessPoolExecutor(6) as pool:
        for row in pool.map(save_record,tasks):
            rows.append(row)
            print(row["label"],row["group"],row["name"],row["passed"],flush=True)
    return rows


def parity_one(row):
    label,group,name=(row[key] for key in ("label","group","name"))
    path=Path(row["trace"])
    if phys.sha256_file(path)!=row["sha256"]:
        raise ValueError("Preservation trajectory hash changed")
    raw=archive(path)
    base=f"bc_{protocol.BASE[int(label[-2:])]}"
    prior=archived_case(base,group,name)
    p=Path(prior.get("trace",prior.get("path"))) if prior else None
    if p is not None and phys.sha256_file(p)!=prior["sha256"]:
        raise ValueError("Archived baseline parity source changed")
    old=archive(p) if p is not None else replay.simulate(
        {key:raw[key] for key in ("initial","profile","seed")},lambda _:replay.FrozenBC(int(base[-2:])))
    n=next((i for i,c in enumerate(raw["controls"]) if c["recovery"]["hold_blend"]>0.),len(raw["controls"]))
    if raw["samples"][:n+1]!=old["samples"][:n+1]:
        raise ValueError(f"Inactive generalized coordinates or planner drift {name}")
    kset=set(old["controls"][0]) & set(raw["controls"][0])
    kset -= {"supplement_nm","same_state_legacy_nm","recovery","substeps"}
    for new, previous in zip(raw["controls"][:n],old["controls"][:n],strict=True):
        if any(new[k]!=previous[k] for k in kset):
            raise ValueError(f"Inactive action, feature or physical evidence mismatch {name}")
    full=n==len(raw["controls"])
    if full and (n!=len(old["controls"]) or raw["truncated"]!=old["truncated"]
                 or raw["terminated"]!=old["terminated"]):
        raise ValueError("Unchanged episode completion drift")
    if group in OLD_GROUPS and not full:
        raise ValueError("Unexpected latch in historical BC tracking")
    if not row["passed"]:
        raise ValueError("Preservation trace failed strict tracking")
    return {"label":label,"group":group,"name":name,"full":full,"prefix_cycles":n,
            "passed":row["passed"],"baseline_passed":phys.tracking_metrics(old)["passed"]}


def preflight(run,bundle,check):
    for key,count in (("physics","71 passed"),("rl","238 passed"),("feature","2.9802322387695312e-08")):
        log="feature_audit" if key=="feature" else key
        if (run/f"{key}.exit").read_text().strip()!="0" or count not in (run/f"{log}.log").read_text():
            raise ValueError(f"Preflight test failed {key}")
    if not (run/"independent_dataset_review.txt").read_text().startswith("PASS"):
        raise ValueError("Independent collection review is required")
    if not (run/"historical_audit.txt").read_text().endswith("PASS\n"):
        raise ValueError("Historical hash audit missing")
    groups=cases(bundle)
    out=run/"preservation"
    out.mkdir()
    record=next(r for r in groups["dev"] if r["profile"]["family"]=="then_move")
    profile=record["profile"]
    limit=250
    smoke={**record,"profile":{**profile,"steps":limit,
                   "commands":[c for c in profile["commands"] if c[0]<limit]}}
    smoke_evidence=[]
    for label in MODELS:
        net=factory(label,check[int(label[-2:])],run)
        raw=replay.simulate(smoke,net)
        metrics=augment(raw,replay.score(raw,smoke),label,net)
        if (raw["terminated"] or not raw["truncated"] or metrics["active_cycles"]!=limit-1 or metrics["saturation_steps"]
                or metrics["invalid_evidence"] or metrics["torso_contact"] or metrics["leg_contact"]
                or min(metrics["min_left_n"],metrics["min_right_n"])<25. or metrics["pitch_peak_deg"]>5.):
            raise ValueError("Short autonomous physical smoke failed")
        p=out/f"{label}_smoke.json.gz"
        replay.save(p,raw)
        smoke_evidence.append({"label":label,"path":str(p),"sha256":phys.sha256_file(p),"metrics":metrics})
    rows=jobs(out,run,check,{g:groups[g] for g in PRESERVATION},MODELS)
    with ProcessPoolExecutor(6) as pool:
        parity=list(pool.map(parity_one,rows,chunksize=2))
    phys.write_json(out/"summary.json",{"state":"PASS","suite_sha256":bundle["sha256"],
                    "rows":rows,"parity":parity,"smoke":smoke_evidence})
    print("Verified",len(rows),"preservation trajectories",flush=True)


def seal(run,bundle,check):
    prior=legacy.read(run/"preservation/summary.json")
    expected=sum(len(cases(bundle)[g]) for g in PRESERVATION)*len(MODELS)
    if (prior["state"]!="PASS" or prior["suite_sha256"]!=bundle["sha256"]
            or len(prior["rows"])!=expected or len(prior["parity"])!=expected
            or any(not r["full"] for r in prior["parity"] if r["group"] in OLD_GROUPS)
            or not all(r["passed"] and r["baseline_passed"] for r in prior["parity"])):
        raise ValueError("Historical trajectory parity gate incomplete")
    for r in prior["rows"]+prior["smoke"]:
        if phys.sha256_file(Path(r["trace"] if "trace" in r else r["path"]))!=r["sha256"]:
            raise ValueError("Preservation evidence digest mismatch")
    files=("feature_audit.json","physics.log","rl.log","historical_audit.txt","independent_dataset_review.txt",
           "preservation/summary.json","training/summary.json","dataset/manifest.json","budget.json")
    return {"status":"GO","source_sha256":sources(),"suite_sha256":bundle["sha256"],
            "checkpoint_sha256":{str(seed):r["sha256"] for seed,r in check.items()},
            "files":{p:phys.sha256_file(run/p) for p in files}}


def decide(rows,groups):
    by={(r["label"],r["group"],r["name"]):r for r in rows}
    expected={(l,g,r["profile"]["name"]) for l in ALL for g,rr in groups.items() for r in rr}
    if set(by)!=expected or len(by)!=len(rows):
        raise ValueError("Missing or duplicated policy/profile")
    independent={r["profile"]["name"]:r["profile"] for r in groups["independent"]}
    result={}
    for label in ALL:
        counts=Counter(); baseline_losses=[]; expert_losses=[]; gains=[]; sides=set()
        physical_faults=[]
        all_m=[]
        for row in rows:
            if row["label"]!=label:
                continue
            g,n=row["group"],row["name"]
            counts[g]+=int(row["passed"])
            m=row["metrics"]; all_m.append(m)
            if (m["invalid_evidence"] or m["saturation_steps"] or m["unload_cycles"] or m["torso_contact"]
                    or m["leg_contact"] or not m["survived"] or m["pitch_peak_deg"]>5.
                    or min(m["min_left_n"],m["min_right_n"])<25.):
                physical_faults.append({"group":g,"name":n,"reasons":m["reasons"]})
            if label.startswith("student_"):
                base=f"bc_{protocol.BASE[int(label[-2:])]}"
                if by[base,g,n]["passed"] and not row["passed"]:
                    baseline_losses.append({"group":g,"name":n,"reasons":m["reasons"]})
                if g=="independent" and by["expert",g,n]["passed"] and not row["passed"]:
                    expert_losses.append(n)
                if g=="independent" and row["passed"] and not by[base,g,n]["passed"]:
                    gains.append(n)
                    if independent[n]["stratum"]=="hold":
                        sides.add(independent[n]["side"])
        timing=[m["predict_timing_us"] for m in all_m if m["predict_timing_us"] is not None]
        subset={}
        for category in ("hold","preserve"):
            names=[n for n,prof in independent.items() if prof["stratum"]==category]
            subset[category]=sum(by[label,"independent",n]["passed"] for n in names)
        expert_successes=sum(by["expert","independent",n]["passed"] for n in independent)
        retained=sum(by[label,"independent",n]["passed"] and by["expert","independent",n]["passed"] for n in independent)
        result[label]={"group_passes":dict(counts),"independent_strata":subset,"expert_successes":expert_successes,
                       "expert_successes_retained":retained,"baseline_losses":baseline_losses,
                       "expert_losses":expert_losses,"new_independent_gains":gains,"signs":sorted(sides),
                       "physical_faults":physical_faults,"timing":{"max_p99_us":max(t["p99"] for t in timing),
                       "slowest_us":max(t["maximum"] for t in timing),"cycles_above_10ms":sum(t["above_10ms"] for t in timing)}}
        if label in MODELS:
            result[label]["go"]=(not baseline_losses and not expert_losses and not physical_faults and len(sides)==2
                                 and counts["known_holds"]==2 and sum(counts[g] for g in OLD_GROUPS)==54
                                 and counts["stage9c_holds"]==12 and result[label]["timing"]["max_p99_us"]<10000.)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("preflight","release","evaluate"))
    ap.add_argument("run",type=Path)
    a=ap.parse_args()
    bundle=protocol.load()
    check=checks_train(a.run,bundle)
    if a.mode=="preflight":
        preflight(a.run,bundle,check)
        return
    release=seal(a.run,bundle,check)
    if a.mode=="release":
        if not (a.run/"independent_preflight_review.txt").read_text().startswith("PASS"):
            raise ValueError("Independent preflight review is required")
        release["review_sha256"]=phys.sha256_file(a.run/"independent_preflight_review.txt")
        phys.write_json(a.run/"release.json",release)
        return
    stored=legacy.read(a.run/"release.json")
    release["review_sha256"]=phys.sha256_file(a.run/"independent_preflight_review.txt")
    if stored!=release:
        raise ValueError("Frozen release proof changed")
    folder=a.run/"evaluation"
    folder.mkdir()
    groups=cases(bundle)
    rows=legacy.read(a.run/"preservation/summary.json")["rows"]
    rows+=jobs(folder,a.run,check,groups,ALL,lambda l,g:l in MODELS and g in PRESERVATION)
    outcomes=decide(rows,groups)
    phys.write_json(folder/"summary.json",{"release_sha256":phys.sha256_file(a.run/"release.json"),
                    "suite_sha256":bundle["sha256"],"all_go":all(outcomes[l]["go"] for l in MODELS),
                    "outcomes":outcomes,"rows":rows})
    print(outcomes,flush=True)


if __name__=="__main__":
    main()
