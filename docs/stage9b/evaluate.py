"""Fixed-budget deterministic evaluation on shared frozen tracking profiles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from controllers.command_imitation import StudentPolicy
from docs.stage9a.evaluate import assess, autonomous
from docs.stage9b.preflight import verify_release
from rl import stage9b as s
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts import stage9a_data as data
from scripts.run_stage9b import PHYSICAL_FIELDS, load_bundle

BASELINES=("teacher","bc_66","bc_67","bc_68")


def label_for(arm,seed):
    return f"{arm}_s{seed}"


def verify_training(path,release):
    ledger=legacy.read(path/"summary.json")
    rows=ledger["results"]
    if (ledger["mode"]!="production" or ledger["recipe"]!=release
            or [(r["arm"],r["seed"]) for r in rows]!=list(s.JOBS)
            or sum(r["actual_transitions"] for r in rows)!=479232 or sum(r["updates"] for r in rows)!=117):
        raise ValueError("Production ledger does not contain the frozen nine-job matrix")
    for item in rows:
        root=Path(item["manifest"]).parent
        ident=s.actor_identity(item["arm"],item["seed"],release)
        manifest=legacy.read(root/"manifest.json")
        if (manifest["status"]!="COMPLETED" or manifest["identity"]!=ident
                or (manifest["actual_transitions"],manifest["updates"])!=(s.ACTUAL,s.UPDATES)
                or phys.canonical_digest(manifest["config"])!=phys.canonical_digest(s.CONFIG)
                or phys.sha256_file(root/"update_00.pt")!=manifest["initial_checkpoint_sha256"]
                or phys.sha256_file(root/"model_final.pt")!=manifest["final_checkpoint_sha256"]
                or phys.sha256_file(root/"model_best.pt")!=manifest["best_checkpoint_sha256"]):
            raise ValueError("Training artifact pairing changed")
        diagnostics=manifest["rows"]
        if ([r["update"] for r in diagnostics]!=list(range(1,14))
                or tuple(r["update"] for r in diagnostics if "selection" in r)!=s.SELECTION_UPDATES
                or np.asarray([r["category_counts"] for r in diagnostics]).sum(axis=0).tolist()!=[6656]*8):
            raise ValueError("Update, selection or task exposure accounting changed")
        for update,r in enumerate(diagnostics,1):
            tape=root/f"rollout_{update:02}.npz"
            if (r["optimizer_steps"]!=64 or r["transitions"]!=4096*update
                    or phys.sha256_file(root/r["checkpoint"])!=r["checkpoint_sha256"]
                    or phys.sha256_file(tape)!=r["rollout_sha256"]
                    or phys.sha256_file(root/f"update_{update:02}.pt")!=r["checkpoint_sha256"]):
                raise ValueError("Transition archives do not pair")
            with np.load(tape,allow_pickle=False) as b:
                z,mu=map(torch.from_numpy,(b["latent"],b["mean"]))
                np.testing.assert_array_equal(s.latent_logp(z,mu,release["exploration_sd_nm"]/8.).numpy(),b["logp"])
                np.testing.assert_array_equal(np.clip(b["latent"],-1,1).astype(np.float32),b["action"])
                np.testing.assert_array_equal(b["action"]*8.,b["physics"][:,:,PHYSICAL_FIELDS.index("force_nm")])
                if b["x"].shape!=(1024,4,6) or not all(np.isfinite(b[key]).all() for key in b.files):
                    raise ValueError("Invalid rollout array")
        s.verify_checkpoint(root/"model_final.pt",ident,s.UPDATES)
        s.verify_checkpoint(root/"model_best.pt",ident,manifest["best_update"])
    return rows


def extra_metrics(raw,base):
    state=raw["samples"]
    cmd=np.asarray([c["left_nm"] for c in raw["controls"]])
    vel=[q["vx_m_s"]-q["reference"]["vx_m_s"] for q in state]
    base.update(v_peak_error_m_s=float(max(abs(v) for v in vel)),
                pitch_final_rms_deg=float(np.sqrt(np.mean([q["pitch_deg"]**2 for q in state[-250:]]))),
                torque_rate_rms_nm=float(np.sqrt(np.mean(np.diff(cmd,prepend=0)**2))),
                survived=bool(raw["truncated"] and not raw["terminated"] and len(cmd)==raw["profile"]["steps"]),
                invalid_evidence=0)
    return base


@torch.inference_mode()
def bc_drift(raw,expert):
    obs=torch.tensor([x["student_features"] for x in raw["controls"]],dtype=torch.float32)
    target=expert(obs).clamp(-1,1).numpy()*8.
    actual=np.asarray([r["left_nm"] for r in raw["controls"]])
    delta=actual-target
    return {"rms_nm":float(np.sqrt(np.mean(delta**2))),"peak_nm":float(max(abs(delta)))}


def controller(task):
    label,item,release,records,out=task
    s.configure(0)
    actor=None
    anchor=None
    digest=None
    if label.startswith("bc_"):
        seed=int(label[-2:])
        actor=s.bc_actor(seed)
        digest=s.BC_HASHES[seed]
    elif item:
        root=Path(item["manifest"]).parent
        ident=s.actor_identity(item["arm"],item["seed"],release)
        actor,_,_,_=s.verify_checkpoint(root/"model_final.pt",ident,s.UPDATES)
        digest=phys.sha256_file(root/"model_final.pt")
        anchor=s.bc_actor(s.MAP[item["seed"]])
    policy=None if actor is None else StudentPolicy(actor)
    folder=out/label
    folder.mkdir()
    result={}
    for group,cases in records.items():
        (folder/group).mkdir()
        rows=[]
        for record in cases:
            name=record["profile"]["name"]
            if label in BASELINES and group!="stage9b":
                old_label="teacher" if policy is None else "seed_"+label[-2:]
                archive=s.STAGE9A/"evaluation"/old_label/group/f"{name}.json.gz"
                raw=data.archive(archive)
                if any(raw[k]!=record[k] for k in ("initial","profile","seed")) or raw["evaluation_controller"]!=old_label:
                    raise ValueError("Historical baseline trace pairing changed")
                metric=extra_metrics(raw,phys.tracking_metrics(raw,phys.ACCEPTANCE))
                tape=archive
                previous=True
            else:
                raw=legacy.simulate(record,2.24) if policy is None else autonomous(record,policy)
                # Score the stored applied action after the complete trajectory. Teacher
                # calls in assess are shadow diagnostics and never reach env.step().
                try:
                    metrics,_,_=assess(raw,record,policy)
                    metric=extra_metrics(raw,metrics)
                except ValueError:
                    data.save_trace(folder/group/f"{name}_invalid.json.gz",raw)
                    raise
                raw["stage9b"]={"controller":label,"checkpoint_sha256":digest,"group":group}
                tape=folder/group/f"{name}.json.gz"
                data.save_trace(tape,raw)
                previous=False
            rows.append({"name":name,"stratum":record["profile"].get("stratum","historical"),
                         "metrics":metric,"path":str(tape.resolve()),
                         "sha256":phys.sha256_file(tape),"archived_baseline":previous,
                         "bc_drift":None if anchor is None else bc_drift(raw,anchor)})
        result[group]=rows
        print(label,group,sum(r["metrics"]["passed"] for r in rows),"/",len(rows),flush=True)
    phys.write_json(folder/"results.json",{"label":label,"checkpoint_sha256":digest,"groups":result})
    return label


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    release=legacy.read(args.experiment/"release.json")
    bundle=load_bundle()
    verify_release(release,args.experiment/"zero",bundle)
    training=verify_training(args.experiment/"production",release)
    records={**s.historical_records(),"stage9b":bundle["payload"]["independent"]}
    args.output.mkdir()
    labels=[*BASELINES,*[label_for(r["arm"],r["seed"]) for r in training]]
    specs=[None]*4+training
    tasks=[(label,item,release,records,args.output) for label,item in zip(labels,specs,strict=True)]
    with ProcessPoolExecutor(4) as pool:
        done=list(pool.map(controller,tasks,chunksize=1))
    meta={"controllers":done,"protocol_sha256":bundle["sha256"],"source_sha1":s.source_hash(),
          "evaluator_sha256":phys.sha256_file(Path(__file__)),"release_sha256":phys.sha256_file(args.experiment/"release.json"),
          "groups":{group:[r["profile"]["name"] for r in rows] for group,rows in records.items()}}
    phys.write_json(args.output/"summary.json",meta)


if __name__=="__main__":
    main()
