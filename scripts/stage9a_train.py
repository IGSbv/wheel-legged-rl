"""Supervised CPU training and offline gates on complete held-out trajectories."""

import argparse
from pathlib import Path
import platform

import numpy as np
import torch

from controllers.command_imitation import (
    ACTION_SCALE_NM, FEATURE_VERSION, MODEL_VERSION, SCALE, CommandMLP, StudentPolicy,
)
from rl.provenance import source_hash
from scripts import run_stage8 as phys
from scripts import stage9a_data as data

SEEDS = (66,67,68)
PROBE_SEED = 65
MAX_EPOCHS = 64
BUDGET_CANDIDATES = (24,40,64)
CONFIG = {"device":"cpu","optimizer":"Adam","lr":.003,"minimum_lr":.000015,"scheduler_epochs":64,
          "batch_size":2048,"loss":"phase-balanced normalized command MSE",
          "selection":"lowest phase macro RMSE on validation; earliest exact tie"}
OFFLINE = {"rmse_nm":.020,"p95_nm":.033,"min_sign_agreement":.985,"near_zero_rmse_nm":.015,
           "max_transition_rmse_nm":.040,"max_clip_fraction":.001,"sign_threshold_nm":.05}
TRANSITIONS = ("ramp","braking","reversal","hold_entry")


def configure(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


def phase_weights(phase):
    counts = np.bincount(phase,minlength=len(data.PHASES))
    if np.any(counts == 0):
        raise ValueError("Every frozen command phase requires training observations")
    return np.asarray(len(phase)/(len(counts)*counts[phase]),dtype=np.float32)


@torch.inference_mode()
def predictions(model,x):
    return torch.cat([model(b).cpu() for b in torch.from_numpy(x).split(4096)]).numpy()


def summarize(raw, arrays):
    labels = arrays["y"]*ACTION_SCALE_NM
    pred = np.clip(raw,-1.,1.)*ACTION_SCALE_NM
    error = pred-labels
    absolute = np.abs(error)

    def moments(mask):
        value = error[mask]
        return {"count":len(value),"mae_nm":float(np.mean(np.abs(value))),
                "rmse_nm":float(np.sqrt(np.mean(value*value))),
                "mean_signed_error_nm":float(np.mean(value)),
                "p95_nm":float(np.quantile(np.abs(value),.95))}

    summary = moments(np.ones(len(error),dtype=bool))
    phase = {name:moments(arrays["phase"]==j) for j,name in enumerate(data.PHASES)}
    near = np.abs(labels) < OFFLINE["sign_threshold_nm"]
    summary.update(
        phase=phase, macro_rmse_nm=float(np.sqrt(np.mean([p["rmse_nm"]**2 for p in phase.values()]))),
        near_zero=moments(near),
        sign_agreement=float(np.mean(np.sign(pred[~near]) == np.sign(labels[~near]))),
        clip_fraction=float(np.mean(np.abs(raw)>1.)),
        predicted_nm_quantiles=[float(x) for x in np.quantile(pred,[0.,.05,.50,.95,1.])],
        teacher_nm_quantiles=[float(x) for x in np.quantile(labels,[0.,.05,.50,.95,1.])],
        negative_resolved=int(np.count_nonzero((labels <= -.05) & (pred < 0))),
        positive_resolved=int(np.count_nonzero((labels >= .05) & (pred > 0))),
    )
    assert np.isfinite(absolute).all()
    return summary


def offline_failures(metrics):
    checks = {
        "rmse":metrics["rmse_nm"]<=OFFLINE["rmse_nm"],
        "p95":metrics["p95_nm"]<=OFFLINE["p95_nm"],
        "meaningful_sign":metrics["sign_agreement"]>=OFFLINE["min_sign_agreement"],
        "both_signs":min(metrics["negative_resolved"],metrics["positive_resolved"])>0,
        "near_zero":metrics["near_zero"]["rmse_nm"]<=OFFLINE["near_zero_rmse_nm"],
        "transitions":max(metrics["phase"][p]["rmse_nm"] for p in TRANSITIONS)<=OFFLINE["max_transition_rmse_nm"],
        "clipping":metrics["clip_fraction"]<=OFFLINE["max_clip_fraction"],
    }
    return [name for name,passed in checks.items() if not passed]


def binding(dataset):
    return {"dataset_sha256":dataset["sha256"],"protocol_sha256":dataset["payload"]["protocol_sha256"],
            "model_sha1":dataset["payload"]["model_sha1"],"data_source_sha256":data.source(),
            "source_sha1":source_hash(),"features":FEATURE_VERSION,"feature_scales":list(SCALE),
            "architecture":MODEL_VERSION,"action_nm_per_unit":ACTION_SCALE_NM,"optimizer_config":CONFIG}


def save_epoch(path, model, optimizer, provenance, epoch, seed):
    with path.open("xb") as file:
        torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"epoch":epoch,
                    "seed":seed,"provenance":provenance},file)
    return phys.sha256_file(path)


def verify_audit(dataset, path):
    evidence = data.teacher.read(path)
    total = sum(row["samples"] for row in dataset["payload"]["inventory"].values())
    if (evidence["status"]!="PASS" or evidence["dataset_sha256"]!=dataset["sha256"]
            or evidence["source_sha256"]!=data.source() or evidence["full_label_verification"]!=total
            or evidence["representative_regenerations"]!=16):
        raise ValueError("Deep label audit and exact teacher replay are required")


def train(out, dataset, arrays, epochs, seed):
    out.mkdir()
    configure(seed)
    provenance = binding(dataset)
    model = CommandMLP()
    optimizer = torch.optim.Adam(model.parameters(),lr=CONFIG["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,T_max=CONFIG["scheduler_epochs"],eta_min=CONFIG["minimum_lr"])
    training = arrays["train"]
    validation = arrays["validation"]
    x,y = torch.from_numpy(training["x"]),torch.from_numpy(training["y"])
    weights = torch.from_numpy(phase_weights(training["phase"]))
    order_rng = torch.Generator().manual_seed(seed+2_000)
    history = []
    first_hash = save_epoch(out/"epoch_000.pt",model,optimizer,provenance,0,seed)
    for epoch in range(1,epochs+1):
        model.train()
        total = 0.
        for batch in torch.randperm(len(y),generator=order_rng).split(CONFIG["batch_size"]):
            optimizer.zero_grad()
            residual = model(x[batch])-y[batch]
            loss = (weights[batch]*residual.square()).mean()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())*len(batch)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        model.eval()
        v = summarize(predictions(model,validation["x"]),validation)
        path = out/f"epoch_{epoch:03}.pt"
        sha = save_epoch(path,model,optimizer,provenance,epoch,seed)
        record = {"epoch":epoch,"checkpoint":path.name,"checkpoint_sha256":sha,
                  "learning_rate":lr,"training_loss":total/len(y),
                  "validation_loss":(v["rmse_nm"]/ACTION_SCALE_NM)**2,"validation":v}
        history.append(record)
        if epoch == 1 or epoch%8 == 0 or epoch == epochs:
            print(seed,epoch,f'validation RMSE {v["rmse_nm"]:.6f} N·m',flush=True)
    chosen = min(history,key=lambda r:(r["validation"]["macro_rmse_nm"],r["epoch"]))
    manifest = {"seed":seed,"provenance":provenance,"epochs":epochs,"initial_checkpoint_sha256":first_hash,
                "torch_version":str(torch.__version__),"python_version":platform.python_version(),
                "selected_epoch":chosen["epoch"],"history":history}
    phys.write_json(out/"manifest.json",manifest)
    return manifest


def selected_model(path, dataset, *, expected_seed):
    manifest = data.teacher.read(path/"manifest.json")
    expected = binding(dataset)
    if manifest["seed"] != expected_seed or manifest["provenance"] != expected:
        raise ValueError("Model and demonstration metadata mismatch")
    history = manifest["history"]
    if ([r["epoch"] for r in history]!=list(range(1,manifest["epochs"]+1))
            or phys.sha256_file(path/"epoch_000.pt")!=manifest["initial_checkpoint_sha256"]):
        raise ValueError("Training archive update accounting mismatches")
    for r in history:
        if phys.sha256_file(path/r["checkpoint"])!=r["checkpoint_sha256"]:
            raise ValueError("Checkpoint SHA-256 mismatch")
    chosen = min(history,key=lambda r:(r["validation"]["macro_rmse_nm"],r["epoch"]))
    if chosen["epoch"] != manifest["selected_epoch"]:
        raise ValueError("Checkpoint selection disagrees with frozen validation rule")
    saved = torch.load(path/chosen["checkpoint"],map_location="cpu",weights_only=True)
    if saved["provenance"]!=expected or saved["seed"]!=expected_seed or saved["epoch"]!=chosen["epoch"]:
        raise ValueError("Checkpoint metadata mismatch")
    model=CommandMLP()
    model.load_state_dict(saved["model"],strict=True)
    if tuple(model.scales.tolist())!=tuple(torch.tensor(SCALE,dtype=torch.float32).tolist()):
        raise ValueError("Checkpoint preprocessing scales changed")
    return model.eval(),chosen


def probe_budget(path, dataset):
    manifest = data.teacher.read(path/"manifest.json")
    if manifest["seed"]!=PROBE_SEED or manifest["epochs"]!=MAX_EPOCHS or manifest["provenance"]!=binding(dataset):
        raise ValueError("Missing independent development optimizer run")
    for epochs in BUDGET_CANDIDATES:
        best = min(manifest["history"][:epochs],key=lambda row:(row["validation"]["macro_rmse_nm"],row["epoch"]))
        stats=best["validation"]
        if (not offline_failures(stats) and stats["rmse_nm"]<=.008 and stats["near_zero"]["rmse_nm"]<=.008
                and max(stats["phase"][p]["rmse_nm"] for p in TRANSITIONS)<=.020):
            return epochs
    best = min(manifest["history"],key=lambda row:(row["validation"]["macro_rmse_nm"],row["epoch"]))
    if offline_failures(best["validation"]):
        raise ValueError("Development neural action error failed the declared offline gate")
    return MAX_EPOCHS


def offline(out, dataset, arrays, run, epochs):
    rows = []
    for seed in SEEDS:
        path=run/f"seed_{seed}"
        model,chosen=selected_model(path,dataset,expected_seed=seed)
        if data.teacher.read(path/"manifest.json")["epochs"]!=epochs:
            raise ValueError("Production budgets differ")
        stats = summarize(predictions(model,arrays["validation"]["x"]),arrays["validation"])
        if stats != chosen["validation"]:
            raise ValueError("Reloaded predictions differ from saved validation metrics")
        actor = StudentPolicy(model)
        zero,raw=actor.command(np.zeros(len(SCALE),dtype=np.float32))
        if float(zero[0])!=0. or raw!=0.:
            raise ValueError("Student equilibrium action is nonzero")
        for feature in arrays["validation"]["x"][::317]:
            a,raw_a=actor.command(feature)
            b,raw_b=actor.command(feature)
            if raw_a!=raw_b or not np.array_equal(a,b) or abs(float(a[0]))>1.:
                raise ValueError("Nondeterministic or clipped action contract failure")
        inv=dataset["payload"]["inventory"]["validation"]["rows"]
        cat={}
        all_raw=predictions(model,arrays["validation"]["x"])
        for k in data.CATEGORIES:
            ids=[index for index,r in enumerate(inv) if r["category"]==k]
            mask=np.isin(arrays["validation"]["trajectory"],ids)
            error=(np.clip(all_raw[mask],-1.,1.)-arrays["validation"]["y"][mask])*ACTION_SCALE_NM
            cat[k]={"samples":len(error),"mae_nm":float(np.mean(np.abs(error))),
                    "rmse_nm":float(np.sqrt(np.mean(error**2))),"p95_nm":float(np.quantile(np.abs(error),.95))}
        row={"seed":seed,"epoch":chosen["epoch"],"checkpoint_sha256":chosen["checkpoint_sha256"],
             "validation":stats,"category":cat,"failures":offline_failures(stats)}
        rows.append(row)
    evidence={"status":"PASS" if not any(r["failures"] for r in rows) else "NO-GO",
              "provenance":binding(dataset),"offline_acceptance":OFFLINE,"epochs":epochs,"rows":rows}
    phys.write_json(out,evidence)
    if evidence["status"]!="PASS":
        raise ValueError("At least one seed failed the mandatory offline gate")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("develop","pilot"))
    parser.add_argument("dataset",type=Path)
    parser.add_argument("audit",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--development",type=Path)
    args=parser.parse_args()
    manifest,arrays=data.verify_dataset(args.dataset)
    verify_audit(manifest,args.audit)
    if args.mode=="develop":
        train(args.output,manifest,arrays,MAX_EPOCHS,PROBE_SEED)
        epochs=probe_budget(args.output,manifest)
        phys.write_json(args.output/"budget.json",{"epochs":epochs,"seed":PROBE_SEED,"provenance":binding(manifest),
                        "development_manifest_sha256":phys.sha256_file(args.output/"manifest.json")})
        print("Selected supervised budget:",epochs,flush=True)
    else:
        if args.development is None:
            parser.error("pilot requires --development")
        epochs=probe_budget(args.development,manifest)
        budget=data.teacher.read(args.development/"budget.json")
        if (budget["epochs"]!=epochs or budget["provenance"]!=binding(manifest)
                or budget["development_manifest_sha256"]!=phys.sha256_file(args.development/"manifest.json")):
            raise ValueError("Development budget evidence changed")
        args.output.mkdir()
        for seed in SEEDS:
            train(args.output/f"seed_{seed}",manifest,arrays,epochs,seed)
        offline(args.output/"offline.json",manifest,arrays,args.output,epochs)


if __name__=="__main__":
    main()
