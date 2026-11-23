"""CPU supervised pilot for the separate Stage 9D correction network."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from docs.stage9d import collect, protocol
from docs.stage9d.controller import ARCHITECTURE, BOUND_NM, FEATURE_SCALES, FEATURE_VERSION, CorrectionNet
from rl import stage9b
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy

SCHEDULE = (0,5,10,15,20,30,45,60)
PROBE_SEED = 945820
BATCH = 2048
LR = .002
MILESTONES = (30,45,60)
PHASE_MASS = (0.,.25,.19,.15,.24,.17)
CONFIG = {"optimizer":"Adam","batch":BATCH,"lr":LR,"schedule":list(SCHEDULE),
          "validation_phase_weights":list(PHASE_MASS),"probe_seed":PROBE_SEED,
          "selection":"minimum validation phase-weighted NM MSE, ties by transition RMSE and epoch"}


def provenance():
    names = ("protocol.py","controller.py","collect.py","train.py")
    return {f"docs/stage9d/{name}":phys.sha256_file(Path(__file__).with_name(name)) for name in names}


def verified_dataset(run, bundle):
    path=run/"dataset"
    docs=collect.verify_data(path,bundle)
    expected={name:value for name,value in provenance().items()
              if name in ("docs/stage9d/collect.py","docs/stage9d/controller.py")}
    if docs["source_sha256"]!=expected or docs["phases"]!=list(collect.PHASES):
        raise ValueError("Collection code or phase definition changed")
    return docs


def tensors(manifest, split, key):
    blocks = {"x":[],"phase":[],"target_nm":[]}
    for row in manifest["rows"]:
        if row["split"]==split:
            with np.load(row["file"],allow_pickle=False) as a:
                for col in blocks:
                    blocks[col].append(a[col] if col!="target_nm" else a[col][:,key])
    x, p, y = (torch.from_numpy(np.concatenate(blocks[k])) for k in ("x","phase","target_nm"))
    p = p.long()
    count = torch.bincount(p,minlength=len(PHASE_MASS))
    if torch.any(count[1:]==0):
        raise ValueError("Active training categories are missing")
    w = torch.tensor(PHASE_MASS)*(len(p)/count.float())
    return x,y.float(),p,w[p]


@torch.inference_mode()
def offline(model, data):
    x,y,p,w=data
    request=model.requested(x)
    pred=request.clamp(-BOUND_NM,BOUND_NM)
    err=pred-y
    result={}
    subsets=[("all",torch.ones_like(p,dtype=torch.bool)),("active",x[:,6]>0.)]
    subsets+= [(name,p==i) for i,name in enumerate(collect.PHASES)]
    for name,mask in subsets:
        diff=err[mask]; target=y[mask]; estimate=pred[mask]
        signed=target.abs()>=.0005
        result[name]={"samples":int(mask.sum()),"mae_nm":float(diff.abs().mean()),
                      "rmse_nm":float(diff.square().mean().sqrt()),
                      "p95_abs_nm":float(torch.quantile(diff.abs(),.95)),
                      "max_abs_nm":float(diff.abs().max()),
                      "signed":int(signed.sum()),
                      "sign_agreement":float((estimate[signed].sign()==target[signed].sign()).float().mean()) if signed.any() else None,
                      "clipped":int((request[mask].abs()>BOUND_NM).sum())}
    result["loss_nm2"]=float((err.square()*w).mean())
    result["model_max_nm"]=float(pred.abs().max())
    return result


def snapshot(path,model,optimizer,epoch,identity):
    with path.open("xb") as stream:
        torch.save({"identity":identity,"epoch":epoch,"model":model.state_dict(),
                    "optimizer":optimizer.state_dict()},stream)
    return phys.sha256_file(path)


def identity(bundle, run, seed, seed_bc, budget):
    return {"architecture":ARCHITECTURE,"feature_version":FEATURE_VERSION,"feature_scales":list(FEATURE_SCALES),
            "residual_bound_nm":BOUND_NM,"seed":seed,"base_seed":seed_bc,"base_sha256":stage9b.BC_HASHES[seed_bc],
            "suite_sha256":bundle["sha256"],"dataset_sha256":phys.sha256_file(run/"dataset/manifest.json"),
            "source_sha256":provenance(),"model_sha1":stage9b.mjcf_hash(),"optimizer":CONFIG,"epochs":budget}


def reload(path, hash_, id_, epoch):
    if phys.sha256_file(path)!=hash_:
        raise ValueError("Stage 9D checkpoint bytes changed")
    saved=torch.load(path,map_location="cpu",weights_only=True)
    if (set(saved)!={"identity","epoch","model","optimizer"} or saved["identity"]!=id_ or saved["epoch"]!=epoch):
        raise ValueError("Checkpoint setting or dataset mismatch")
    network=CorrectionNet()
    network.load_state_dict(saved["model"],strict=True)
    if (not all(t.isfinite().all() for t in network.state_dict().values())
            or network.scales.tolist()!=CorrectionNet().scales.tolist()
            or not torch.equal(network.reflection,CorrectionNet().reflection)):
        raise ValueError("Nonfinite or invalid model state")
    opt=torch.optim.Adam(network.parameters(),lr=LR)
    opt.load_state_dict(saved["optimizer"])
    if (epoch==0 and opt.state) or (epoch>0 and not opt.state):
        raise ValueError("Optimizer epoch state missing or mislabeled")
    if any(not value.isfinite().all() for state in opt.state.values()
           for value in state.values() if isinstance(value,torch.Tensor)):
        raise ValueError("Optimizer contains nonfinite metadata")
    return network.eval()


def fit(out, run, bundle, docs, seed, base_seed, budget):
    stage9b.configure(seed)
    out.mkdir()
    idx=base_seed-66
    train,valid=(tensors(docs,s,idx) for s in ("train","validation"))
    x,y,_,w=train
    nonzero = torch.flatnonzero(x[:,6]>0.) if hasattr(torch,"flatnonzero") else torch.nonzero(x[:,6]>0.).flatten()
    model=CorrectionNet()
    optim=torch.optim.Adam(model.parameters(),lr=LR)
    generator=torch.Generator().manual_seed(seed+108)
    ident=identity(bundle,run,seed,base_seed,budget)
    checkpoints, losses=[],[]
    start=perf_counter()
    for epoch in range(budget+1):
        if epoch:
            lr=LR*(.18+.82*(1.+math.cos(math.pi*(epoch-1)/max(1,budget-1)))/2.)
            for g in optim.param_groups:
                g["lr"]=lr
            ids=nonzero[torch.randperm(len(nonzero),generator=generator)]
            total=0.
            for batch in ids.split(BATCH):
                optim.zero_grad(set_to_none=True)
                loss=((model(x[batch])-y[batch]).square()*w[batch]).mean()
                loss.backward()
                optim.step()
                total+=float(loss.detach())*len(batch)
            losses.append({"epoch":epoch,"train_batch_loss_nm2":total/len(ids),"lr":lr})
        if epoch not in SCHEDULE and epoch!=budget:
            continue
        validation=offline(model,valid)
        checkpoint=out/f"epoch_{epoch:02}.pt"
        sha=snapshot(checkpoint,model,optim,epoch,ident)
        check=reload(checkpoint,sha,ident,epoch)
        with torch.inference_mode():
            if not torch.equal(model(valid[0][:256]),check(valid[0][:256])):
                raise ValueError("Reloaded inference differs")
        checkpoints.append({"epoch":epoch,"path":str(checkpoint),"sha256":sha,
                            "validation":validation,"train":offline(model,train)})
        print(seed,epoch,validation["loss_nm2"],validation["ramp"]["rmse_nm"],
              validation["near_target"]["rmse_nm"],flush=True)
    selected=min(checkpoints,key=lambda r:(r["validation"]["loss_nm2"],
                       r["validation"]["before_movement"]["rmse_nm"],r["epoch"]))
    manifest={"status":"COMPLETED","identity":ident,"wall_seconds":perf_counter()-start,
              "initial":checkpoints[0]["epoch"],"selected":selected["epoch"],"final":budget,
              "checkpoints":checkpoints,"losses":losses}
    phys.write_json(out/"manifest.json",manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("probe","production"))
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    run=args.run
    bundle=protocol.load()
    docs=verified_dataset(run,bundle)
    if args.mode=="probe":
        result=fit(run/"convergence_probe",run,bundle,docs,PROBE_SEED,67,60)
        late={r["epoch"]:r["validation"]["loss_nm2"] for r in result["checkpoints"] if r["epoch"] in MILESTONES}
        bound=1.05*min(late.values())
        budget=min(k for k,v in late.items() if v<=bound)
        phys.write_json(run/"budget.json",{"epochs":budget,"method":"earliest late milestone within 5% of best validation MSE",
                        "milestone_validation_mse":{str(k):v for k,v in late.items()},
                        "probe_manifest_sha256":phys.sha256_file(run/"convergence_probe/manifest.json")})
        print("Selected production budget",budget,flush=True)
    else:
        proof=legacy.read(run/"budget.json")
        if (proof["epochs"] not in MILESTONES
                or proof["probe_manifest_sha256"]!=phys.sha256_file(run/"convergence_probe/manifest.json")
                or legacy.read(run/"convergence_probe/manifest.json")["identity"]!=identity(bundle,run,PROBE_SEED,67,60)):
            raise ValueError("Development convergence proof changed")
        root=run/"training"
        root.mkdir()
        rows=[]
        for seed in protocol.SEEDS:
            d=root/f"seed_{seed}"
            result=fit(d,run,bundle,docs,seed,protocol.BASE[seed],proof["epochs"])
            rows.append({"seed":seed,"selected":result["selected"],"final":result["final"],
                         "manifest":str(d/"manifest.json"),"sha256":phys.sha256_file(d/"manifest.json")})
        phys.write_json(root/"summary.json",{"status":"COMPLETED","protocol_sha256":bundle["sha256"],
                       "budget_sha256":phys.sha256_file(run/"budget.json"),"rows":rows})


if __name__=="__main__":
    main()
