"""Independently verify Stage 9B release evidence against historical tracks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

from controllers.command_imitation import StudentPolicy
from controllers.reference_tracking import Reference
from docs.stage9a.evaluate import autonomous
from rl import stage9b as s
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts import stage9a_data as data
from scripts.run_stage9b import PHYSICAL_FIELDS, load_bundle


def check_zero(entry,root):
    path=root/entry["file"]
    if phys.sha256_file(path)!=entry["sha256"]:
        raise ValueError("Update-zero digest changed")
    actor,critic,_,_=s.verify_checkpoint(path,entry["identity"],0)
    seed=entry["seed"]
    s.configure(seed+1000)
    fresh=s.Critic()
    if not all(torch.equal(value,fresh.state_dict()[k]) for k,value in critic.state_dict().items()):
        raise ValueError("The critic is not fresh and matched")
    if entry["arm"]==s.ARMS[2]:
        initial,_,_,_=s.initialize(s.ARMS[2],seed)
        if not all(torch.equal(t,initial.state_dict()[k]) for k,t in actor.state_dict().items()):
            raise ValueError("Scratch weights are not the configured fresh initialization")
        return {"arm":entry["arm"],"seed":seed,"scratch":True,"cases":0}
    bc=s.bc_actor(s.MAP[seed])
    if not all(torch.equal(t,bc.state_dict()[k]) for k,t in actor.state_dict().items()):
        raise ValueError("Actor is not exactly transferred")
    outcome={}
    for group,records in s.historical_records().items():
        rows=[]
        for case in records:
            name=case["profile"]["name"]
            archive=s.STAGE9A/"evaluation"/f"seed_{s.MAP[seed]}"/group/f"{name}.json.gz"
            prior=data.archive(archive)
            raw=autonomous(case,StudentPolicy(actor))
            if any(prior[k]!=v for k,v in raw.items()):
                raise ValueError(f"Update zero differs from Stage 9A at {entry['arm']}/{seed}/{group}/{name}")
            result=phys.tracking_metrics(raw,phys.ACCEPTANCE)
            if not result["passed"]:
                raise ValueError("The archived strict outcome changed")
            rows.append({"name":name,"cycles":result["steps"],"strict":True,"archive_sha256":phys.sha256_file(archive)})
        outcome[group]=rows
    count=sum(map(len,outcome.values()))
    if count!=54 or sum(row["cycles"] for rows in outcome.values() for row in rows)!=87756:
        raise ValueError("Insufficient update-zero coverage")
    return {"arm":entry["arm"],"seed":seed,"scratch":False,"cases":count,"groups":outcome,"max_difference":0.}


def check_smoke(path,zero,recipe,out):
    ledger=legacy.read(path/"summary.json")
    inventory=legacy.read(zero/"inventory.json")
    rows=[]
    if [(r["arm"],r["seed"]) for r in ledger["results"]]!=list(s.JOBS[:3]):
        raise ValueError("Smoke did not cover all distinct arm paths")
    sigma=recipe["exploration_sd_nm"]/8.
    for item in ledger["results"]:
        arm,seed=item["arm"],item["seed"]
        run=Path(item["manifest"]).parent
        manifest=legacy.read(run/"manifest.json")
        info=manifest["rows"][0]
        ident=s.actor_identity(arm,seed,recipe)
        initial=next(row for row in inventory if (row["arm"],row["seed"])==(arm,seed))
        if (manifest["identity"]!=ident or manifest["actual_transitions"]!=4096 or manifest["updates"]!=1
                or manifest["initial_checkpoint_sha256"]!=initial["sha256"]
                or info["optimizer_steps"]!=64
                or phys.sha256_file(run/"model_final.pt")!=manifest["final_checkpoint_sha256"]
                or phys.sha256_file(run/"rollout_01.npz")!=info["rollout_sha256"]):
            raise ValueError("Missing smoke transition or archive evidence")
        model,_,optimizer,_=s.verify_checkpoint(run/"model_final.pt",ident,1)
        with np.load(run/"rollout_01.npz",allow_pickle=False) as tape:
            if tape["x"].shape!=(1024,4,6):
                raise ValueError("Smoke buffer shape mismatch")
            calc=norm.logpdf(tape["latent"],loc=tape["mean"],scale=sigma)
            np.testing.assert_allclose(calc,tape["logp"],atol=1e-12,rtol=0.)
            np.testing.assert_array_equal(np.clip(tape["latent"],-1.,1.).astype(np.float32),tape["action"])
            np.testing.assert_array_equal(tape["action"]*8.,tape["physics"][:,:,PHYSICAL_FIELDS.index("force_nm")])
            if not np.isfinite(tape["physics"]).all() or not np.isfinite(tape["reward_components"]).all():
                raise ValueError("Invalid smoke evidence")
        rows.append({"arm":arm,"seed":seed,"kl":info["latent_kl_old_to_new"],
                     "optimizer_steps":info["optimizer_steps"],"actor_parameter_state":len(optimizer.state),
                     "checkpoint_sha256":manifest["final_checkpoint_sha256"],"failures":info["failures"]})
    phys.write_json(out,{"status":"PASS","source_sha1":s.source_hash(),"protocol_sha256":load_bundle()["sha256"],
                        "all_three_rollouts_verified":rows,"recipe_sha256":phys.canonical_digest(recipe),
                        "zero_inventory_sha256":phys.sha256_file(zero/"inventory.json")})


class ZeroAction:
    def command(self,features):
        return np.array([0.],dtype=np.float32),0.


def reward_review(out):
    reference=Reference(0.,0.,.12,0.,None,False)
    hold=Reference(0.,0.,0.,0.,0.,True)

    def score(ref=reference,x=0.,v=.12,pitch=0.,failed=False):
        return s.score_reward(x=x,v=v,pitch=pitch,rate=0.,ref=ref,torque=.06,previous=.04,
                              min_load=39.,contact=failed,failed=failed)

    examples={
        "tracking_vs_stall":(score(),score(v=0.)),
        "braking_vs_coasting":(score(ref=hold,v=.005,x=.008),score(ref=hold,v=.12,x=.055)),
        "upright_vs_fall":(score(),score(pitch=.38,failed=True)),
        "reversal_vs_old_motion":(score(ref=Reference(0.,0.,-.12,0.,None,False),v=-.12),
                                  score(ref=Reference(0.,0.,-.12,0.,None,False),v=.12)),
        "settled_vs_offset":(score(ref=hold,v=0.),score(ref=hold,v=0.,x=.065)),
    }
    if any(sum(a.values())<=sum(b.values()) for a,b in examples.values()):
        raise ValueError("Tracking reward counterexample")
    case=next(r for r in s.development_records() if r["profile"]["category"]=="pitch_disturbance")
    traces=[autonomous(case,actor) for actor in (StudentPolicy(s.bc_actor(66)),ZeroAction())]
    n=min(len(t["controls"]) for t in traces)
    sums=[]
    for trace in traces:
        score_sum=0.
        previous=0.
        for k,step in enumerate(trace["controls"][:n]):
            state=trace["samples"][k+1]
            ref=Reference(**state["reference"])
            torque=step["left_nm"]
            components=s.score_reward(x=state["x_m"],v=state["vx_m_s"],pitch=np.radians(state["pitch_deg"]),
                                     rate=state["qvel"][4],ref=ref,torque=torque,previous=previous,
                                     min_load=min(step["min_left_n"],step["min_right_n"]),
                                     contact=step["torso_contact"] or step["leg_contact"],
                                     failed=bool(step["termination_reason"]))
            score_sum+=sum(components.values())
            previous=torque
        sums.append(score_sum)
    if sums[0]<=sums[1]:
        raise ValueError("Corrective action does not outrank zero action on the matched physical prefix")
    phys.write_json(out,{"status":"PASS","source_sha1":s.source_hash(),"matched_states":examples,
                        "corrective_vs_zero":{"episode":case["profile"]["name"],"matched_cycles":n,"rewards":sums}})


def verify_release(release,zero,bundle):
    checks=release["checks"]
    if (release["status"]!="GO" or release["source_sha1"]!=s.source_hash()
            or release["protocol_sha256"]!=bundle["sha256"]
            or set(checks)!={"physics","rl","parity","smoke","probe","reward","sources"}):
        raise ValueError("Production requires complete verified preflight GO")
    zero_hash=phys.sha256_file(zero/"inventory.json")
    if release["zero_inventory_sha256"]!=zero_hash:
        raise ValueError("Release was not issued for this update-zero inventory")
    for row in checks.values():
        if row["status"]!="PASS" or phys.sha256_file(Path(row["path"]))!=row["sha256"]:
            raise ValueError("Preflight evidence bytes changed")
    probe=legacy.read(Path(checks["probe"]["path"]))
    for key in ("source_sha1","protocol_sha256","exploration_sd_nm","anchor_coefficient"):
        if release[key]!=probe[key]:
            raise ValueError("Production exploration or anchor recipe differs from probe")
    parity=legacy.read(Path(checks["parity"]["path"]))
    if (parity["status"]!="PASS" or parity["source_sha1"]!=s.source_hash()
            or [(row["arm"],row["seed"]) for row in parity["rows"]]!=list(s.JOBS)
            or parity["zero_inventory_sha256"]!=zero_hash
            or any(not row["scratch"] and (row["cases"]!=54 or row["max_difference"]!=0.)
                   for row in parity["rows"])):
        raise ValueError("Update-zero parity did not cover all frozen checkpoints")
    smoke=legacy.read(Path(checks["smoke"]["path"]))
    if (smoke["status"]!="PASS" or smoke["source_sha1"]!=s.source_hash()
            or smoke["protocol_sha256"]!=bundle["sha256"] or smoke["zero_inventory_sha256"]!=zero_hash
            or smoke["recipe_sha256"]!=phys.canonical_digest(probe)
            or len(smoke["all_three_rollouts_verified"])!=3):
        raise ValueError("Smoke does not match the production rollout recipe")
    reward=legacy.read(Path(checks["reward"]["path"]))
    if reward["status"]!="PASS" or reward["source_sha1"]!=s.source_hash():
        raise ValueError("Current reward review missing")
    dependencies=legacy.read(Path(checks["sources"]["path"]))
    previous="docs/stage9a/evaluate.py"
    if (dependencies[previous]!="1cfb5e655c0775c102498949c8deb0947df5f5c1d96d9149e3c8f8530693ab8e"
            or not {"docs/stage9b/preflight.py","docs/stage9b/evaluate.py"}<=set(dependencies)
            or any(phys.sha256_file(s.ROOT/name)!=sha for name,sha in dependencies.items())):
        raise ValueError("Historical autonomy or preflight/replay source changed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("parity","smoke","reward"))
    parser.add_argument("experiment",type=Path)
    args=parser.parse_args()
    p=args.experiment
    if args.mode=="reward":
        reward_review(p/"reward.json")
    elif args.mode=="smoke":
        check_smoke(p/"smoke",p/"zero",legacy.read(p/"probe/recipe.json"),p/"smoke_audit.json")
    else:
        root=p/"zero"
        inventory=legacy.read(root/"inventory.json")
        if [(r["arm"],r["seed"]) for r in inventory]!=list(s.JOBS):
            raise ValueError("Update-zero job inventory changed")
        with ProcessPoolExecutor(4) as pool:
            rows=list(pool.map(check_zero,inventory,[root]*len(inventory)))
        phys.write_json(p/"parity.json",{"status":"PASS","rows":rows,"source_sha1":s.source_hash(),
                            "zero_inventory_sha256":phys.sha256_file(root/"inventory.json"),
                            "actuated_cycles_each":87756,"historical_states_each":54})
        print("All six pretrained checkpoints matched all 54 archived cases exactly.",flush=True)


if __name__=="__main__":
    main()
