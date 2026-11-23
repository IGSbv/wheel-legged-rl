"""Gated nine-job PPO pilot with latent actions and fixed physical exposure."""

import argparse
from copy import deepcopy
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from controllers.command_imitation import StudentPolicy
from docs.stage9a.evaluate import autonomous
from rl import stage9b as s
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy

PHYSICAL_FIELDS=("x_error_m","v_error_m_s","pitch_rad","pitch_rate_rad_s","force_nm",
                 "min_left_n","min_right_n","torso","leg","failed","timeout","category")


def independent_profiles():
    profiles=[]
    def scenario(name,steps,commands=(),**kw):
        return phys.scenario(name,steps,commands,**kw)
    for sign,direction in ((1,"positive"),(-1,"negative")):
        x=sign*.0315
        preservation=(
            scenario(f"preserve_hold_{direction}",840,[(27+int(sign<0),"speed",0.)],x=x,pitch=sign*.61,reference_x=x-sign*.006),
            scenario(f"preserve_cruise_{direction}",1055,[(23,"speed",sign*.119)],x=x,pitch=-sign*.41,
                     cruise=[875,1055,sign*.119]),
            scenario(f"preserve_stop_{direction}",1675,[(14,"speed",sign*.128),(563,"speed",0.)],
                     x=x,pitch=sign*.84),
            scenario(f"preserve_reverse_{direction}",2215,[(22,"speed",sign*.127),(653,"speed",-sign*.143),
                                                             (1256,"speed",0.)],x=x,pitch=-sign*.27),
            scenario(f"preserve_return_{direction}",2615,[(21,"position",sign*.397),(1139,"position",0.)],
                     x=x,pitch=sign*.53),
        )
        recovery=(
            scenario(f"recovery_inward_command_{direction}",1740,[(18,"speed",-sign*.124),(644,"speed",0.)],
                     x=sign*.0425,pitch=-sign*2.08,speed=sign*.119,reference_x=0.),
            scenario(f"recovery_outward_drift_{direction}",1890,[(74,"speed",-sign*.083),(691,"speed",0.)],
                     x=sign*.074,pitch=sign*2.82,speed=sign*.169,reference_x=0.),
            scenario(f"recovery_brake_{direction}",2005,[(13,"speed",sign*.148),(428,"speed",0.)],
                     x=-x,pitch=-sign*2.43,speed=-sign*.104),
            scenario(f"recovery_disturbed_reverse_{direction}",2290,[(17,"speed",sign*.145),
                       (436,"speed",-sign*.146),(1091,"speed",0.)],x=x,pitch=sign*3.52,speed=sign*.056),
            scenario(f"recovery_long_offtarget_hold_{direction}",2245,[(48+int(sign<0),"speed",0.)],
                     x=sign*.0635,pitch=-sign*1.03,speed=sign*.082,reference_x=sign*.006),
        )
        profiles += [{**case,"stratum":"preservation"} for case in preservation]
        profiles += [{**case,"stratum":"recovery"} for case in recovery]
    return profiles


def freeze(path):
    records=legacy.freeze_records(independent_profiles(),930_000)
    all_prior=[r for rows in s.historical_records().values() for r in rows]
    all_prior+=s.runs9a()["payload"]["splits"]["train"]
    states={tuple(r["initial"]["qpos"]+r["initial"]["qvel"]) for r in all_prior}
    commands={phys.canonical_digest(r["profile"]["commands"]) for r in all_prior}
    for row in records:
        signature=tuple(row["initial"]["qpos"]+row["initial"]["qvel"])
        plan=phys.canonical_digest(row["profile"]["commands"])
        if signature in states or plan in commands:
            raise ValueError("Independent reuse of an earlier state or command schedule")
        states.add(signature)
        commands.add(plan)
    payload={"protocol":s.PROTOCOL,"source_sha1":s.source_hash(),"model_sha1":s.mjcf_hash(),
             "config":s.CONFIG,"reward":s.REWARD,"stage9a_sha256":s.runs9a()["sha256"],
             "training_slots":s.training_slots(),"acceptance":phys.ACCEPTANCE,"limits":phys.LIMITS,
             "independent":records}
    bundle={"payload":payload,"sha256":phys.canonical_digest(payload)}
    phys.write_json(path,bundle)
    print(bundle["sha256"],flush=True)


def load_bundle():
    package=legacy.read(s.CONFIRMATION)
    p=package["payload"]
    if (package["sha256"]!=phys.canonical_digest(p) or p["protocol"]!=s.PROTOCOL
            or p["model_sha1"]!=s.mjcf_hash() or p["stage9a_sha256"]!=s.runs9a()["sha256"]
            or p["source_sha1"]!=s.source_hash() or p["reward"]!=s.REWARD
            or phys.canonical_digest(p["config"])!=phys.canonical_digest(s.CONFIG)
            or p["training_slots"]!=s.training_slots() or p["acceptance"]!=phys.ACCEPTANCE
            or p["limits"]!=phys.LIMITS
            or [r["profile"] for r in p["independent"]]!=independent_profiles()):
        raise ValueError("Stage 9B frozen protocol mismatch")
    return package


def snapshot(path,identity,update,actor,critic,optimizer):
    with path.open("xb") as stream:
        torch.save({"identity":identity,"update":update,"actor":actor.state_dict(),
                    "critic":critic.state_dict(),"optimizer":optimizer.state_dict()},stream)
    return phys.sha256_file(path)


def prepare_zero(out,release):
    out.mkdir()
    rows=[]
    for arm,seed in s.JOBS:
        actor,critic,_,optimizer=s.initialize(arm,seed)
        identity=s.actor_identity(arm,seed,release)
        path=out/f"{arm}_s{seed}.pt"
        rows.append({"arm":arm,"seed":seed,"file":path.name,"identity":identity,
                     "sha256":snapshot(path,identity,0,actor,critic,optimizer)})
    phys.write_json(out/"inventory.json",rows)


@torch.no_grad()
def collect(actor,critic,streams,rng,sigma,destination):
    reward_keys=tuple(s.REWARD)  # actual components are saved separately below
    observations,means,latents,logps,actions,values,following=[],[],[],[],[],[],[]
    rewards,terms,dones,metrics,components=[],[],[],[],[]
    for _ in range(s.STEPS):
        state=np.stack([env.features for env in streams])
        tensor=torch.from_numpy(state)
        mean=actor(tensor).double().numpy()
        value=critic(tensor).numpy()
        latent=mean+sigma*rng.standard_normal(s.ENVS)
        a=np.clip(latent,-1.,1.).astype(np.float32)
        lp=s.latent_logp(torch.from_numpy(latent),torch.from_numpy(mean),sigma).numpy()
        frames=[env.step(action) for env,action in zip(streams,a,strict=True)]
        terminal,t,timeout,reward,physical=zip(*frames,strict=True)
        next_value=critic(torch.from_numpy(np.stack(terminal))).numpy()
        if not np.isfinite(np.r_[mean,latent,lp,value,next_value]).all():
            raise ValueError("Invalid rollout policy evidence")
        observations.append(state)
        means.append(mean)
        latents.append(latent)
        logps.append(lp)
        actions.append(a)
        values.append(value)
        following.append(next_value)
        terms.append(t)
        dones.append([u or v for u,v in zip(t,timeout,strict=True)])
        rewards.append([sum(r.values()) for r in reward])
        metrics.append([[p[key] for key in PHYSICAL_FIELDS] for p in physical])
        components.append([list(r.values()) for r in reward])
        reward_keys=tuple(reward[0])
    rollout={key:np.asarray(arr) for key,arr in
             zip(("x","mean","latent","logp","action","value","following","reward","terminated","done","physics","reward_components"),
                 (observations,means,latents,logps,actions,values,following,rewards,terms,dones,metrics,components),strict=True)}
    z,mu=map(torch.from_numpy,(rollout["latent"],rollout["mean"]))
    np.testing.assert_array_equal(s.latent_logp(z,mu,sigma).numpy(),rollout["logp"])
    np.testing.assert_array_equal(np.clip(rollout["latent"],-1.,1.).astype(np.float32),rollout["action"])
    np.testing.assert_array_equal(rollout["action"]*8.,rollout["physics"][:,:,PHYSICAL_FIELDS.index("force_nm")])
    np.savez_compressed(destination,**rollout)
    return rollout,reward_keys


def gradient_size(term,model):
    grads=torch.autograd.grad(term,model.parameters(),allow_unused=False)
    return float(torch.sqrt(sum(g.square().sum() for g in grads)))


def optimize(rollout,actor,critic,reference,optimizer,sigma,coefficient,update,rng):
    advantage,returns=s.gae(rollout["reward"],rollout["value"],rollout["following"],
                           rollout["terminated"],rollout["done"])
    size=s.STEPS*s.ENVS
    x=torch.from_numpy(rollout["x"].reshape(size,-1))
    z,old,adv,target=[torch.from_numpy(v.reshape(size)) for v in
                      (rollout["latent"],rollout["mean"],advantage,returns)]
    with torch.no_grad():
        bc=reference(x)
    factor=1-(1-s.CONFIG["lr_floor_ratio"])*(update-1)/(s.UPDATES-1)
    rates=(s.CONFIG["actor_lr"]*factor,s.CONFIG["critic_lr"]*factor)
    for group,lr in zip(optimizer.param_groups,rates,strict=True):
        group["lr"]=lr
    rows=[]
    for _ in range(s.CONFIG["optimizer_epochs"]):
        for batch in rng.permutation(size).reshape(-1,s.CONFIG["minibatch"]):
            a=adv[batch]
            a=(a-a.mean())/(a.std(unbiased=False)+1e-8)
            mu=actor(x[batch])
            policy,ratio=s.policy_loss(mu,z[batch],old[batch],a,sigma)
            value=F.mse_loss(critic(x[batch]),target[batch].float())
            anchor=s.anchor_loss(mu,bc[batch])
            loss=policy+s.CONFIG["value_weight"]*value+coefficient*anchor
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite PPO, value or anchor loss")
            optimizer.zero_grad()
            loss.backward()
            nnorm=torch.nn.utils.clip_grad_norm_(
                list(actor.parameters())+list(critic.parameters()),s.CONFIG["grad_norm_clip"],error_if_nonfinite=True)
            optimizer.step()
            rows.append((float(policy.detach()),float(value.detach()),float(anchor.detach()),
                         float((abs(ratio-1.)>s.CONFIG["ppo_clip"]).double().mean()),float(nnorm)))
    with torch.no_grad():
        mu=actor(x).double()
        kl=float(.5*(((mu-old)/sigma).square().mean()))
        to_bc=float(.5*(((mu-bc)/sigma).square().mean()))
        drift_raw=float(((mu-bc).square().mean()).sqrt()*8.)
        drift_clipped=float(((mu.clamp(-1,1)-bc.clamp(-1,1)).square().mean()).sqrt()*8.)
        value=critic(x).double()
        var=float(target.var(unbiased=False))
        explained=None if var==0. else float(1.-(target-value).var(unbiased=False)/var)
    sample=slice(0,s.CONFIG["minibatch"])
    a=adv[sample]
    a=(a-a.mean())/(a.std(unbiased=False)+1e-8)
    policy,_=s.policy_loss(actor(x[sample]),z[sample],old[sample],a,sigma)
    pnorm=gradient_size(policy,actor)
    anorm=gradient_size(s.anchor_loss(actor(x[sample]),bc[sample]),actor)
    if any(p.grad is not None for p in reference.parameters()):
        raise ValueError("Frozen BC anchor received gradients")
    if not np.isfinite([kl,to_bc,drift_raw,drift_clipped,pnorm,anorm]).all():
        raise ValueError("Nonfinite PPO drift or gradient diagnostics")
    values=dict(zip(("ppo_loss","value_loss","bc_anchor_mse_nm2","ppo_clip_fraction","gradient_norm"),
                    np.asarray(rows).mean(axis=0).tolist(),strict=True))
    return {**values,"optimizer_steps":len(rows),"latent_kl_old_to_new":kl,"latent_kl_bc_to_actor":to_bc,
            "raw_drift_nm":drift_raw,"physical_drift_nm":drift_clipped,"explained_variance":explained,
            "ppo_gradient_norm_probe":pnorm,"unweighted_anchor_gradient_norm_probe":anorm,
            "actor_lr":rates[0],"critic_lr":rates[1],"latent_entropy":s.gaussian_entropy(sigma)}


def selection(actor):
    policy=StudentPolicy(actor)
    rows=[]
    for record in s.development_records():
        raw=autonomous(record,policy)
        row=phys.tracking_metrics(raw,phys.ACCEPTANCE)
        rows.append(row)
    return {"groups":rows,"passes":sum(r["passed"] for r in rows),
            "survived":sum(r["truncated"] and not r["terminated"] for r in rows),
            "mean_rms_x":float(np.mean([r["x_rms_error_m"] for r in rows])),
            "mean_rms_v":float(np.mean([r["v_rms_error_m_s"] for r in rows]))}


def train_job(out,arm,seed,recipe,iterations,zero_path=None):
    out.mkdir()
    identity=s.actor_identity(arm,seed,recipe)
    phys.write_json(out/"identity.json",identity)
    if zero_path is None:
        actor,critic,reference,optimizer=s.initialize(arm,seed)
        initial_hash=snapshot(out/"update_00.pt",identity,0,actor,critic,optimizer)
    else:
        shutil.copyfile(zero_path,out/"update_00.pt")
        actor,critic,optimizer,_=s.verify_checkpoint(out/"update_00.pt",identity,0)
        reference=s.bc_actor(s.MAP[seed]).requires_grad_(False)
        initial_hash=phys.sha256_file(out/"update_00.pt")
    streams=[s.TaskStream(rows) for rows in s.training_slots()]
    noise=np.random.default_rng(seed+401)
    optimizer_rng=np.random.default_rng(seed+1701)
    sigma=recipe["exploration_sd_nm"]/8.
    coefficient=identity["anchor_coefficient_nm_inv2"]
    rows=[]
    for update in range(1,iterations+1):
        roll,keys=collect(actor,critic,streams,noise,sigma,out/f"rollout_{update:02}.npz")
        opt=optimize(roll,actor,critic,reference,optimizer,sigma,coefficient,update,optimizer_rng)
        archive=out/f"update_{update:02}.pt"
        checkpoint=snapshot(archive,identity,update,actor,critic,optimizer)
        state={key:roll["physics"][:,:,i] for i,key in enumerate(PHYSICAL_FIELDS)}
        diagnostics={
            "update":update,"transitions":update*s.STEPS*s.ENVS,"checkpoint":archive.name,
            "checkpoint_sha256":checkpoint,"rollout_sha256":phys.sha256_file(out/f"rollout_{update:02}.npz"),
            "reward":float(roll["reward"].mean()),"reward_components":dict(zip(keys,roll["reward_components"].mean(axis=(0,1)).tolist(),strict=True)),
            "features_and_physics":{k:float(np.sqrt(np.mean(v**2))) for k,v in state.items() if k in PHYSICAL_FIELDS[:7]},
            "failures":int(state["failed"].sum()),"timeouts":int(state["timeout"].sum()),
            "torso_contacts":int(state["torso"].sum()),"leg_contacts":int(state["leg"].sum()),
            "unload_cycles":int((np.minimum(state["min_left_n"],state["min_right_n"])<=.001).sum()),
            "physical_saturation":int((np.abs(state["force_nm"])>=7.999).sum()),
            "latent_clipping":int((np.abs(roll["latent"])>1.).sum()),
            "realized_noise_rms_nm":float(np.sqrt(np.mean((roll["action"]-roll["mean"].clip(-1,1))**2))*8.),
            "exploration_std_nm":recipe["exploration_sd_nm"],
            "category_counts":np.bincount(state["category"].astype(int).ravel(),minlength=8).tolist(),
            **opt,
        }
        if iterations==s.UPDATES and update in s.SELECTION_UPDATES:
            selected=selection(actor)
            phys.write_json(out/f"selection_{update:02}.json",selected)
            diagnostics["selection"]=selected
        phys.write_json(out/f"update_{update:02}.json",diagnostics)
        rows.append(diagnostics)
        print(arm,seed,update,round(diagnostics["reward"],4),round(opt["physical_drift_nm"],5),
              round(opt["latent_kl_old_to_new"],5),flush=True)
    phys.write_json(out/"episodes.json",[env.episode_rows for env in streams])
    selected=[r for r in rows if "selection" in r]
    best=min(selected,key=lambda r:(-r["selection"]["passes"],-r["selection"]["survived"],
                                   r["selection"]["mean_rms_x"],r["selection"]["mean_rms_v"],r["update"])) if selected else rows[-1]
    shutil.copyfile(out/best["checkpoint"],out/"model_best.pt")
    shutil.copyfile(out/rows[-1]["checkpoint"],out/"model_final.pt")
    s.verify_checkpoint(out/"model_final.pt",identity,iterations)
    manifest={"status":"COMPLETED","identity":identity,"config":s.CONFIG,"initial_checkpoint_sha256":initial_hash,
              "actual_transitions":iterations*s.STEPS*s.ENVS,"updates":iterations,
              "final_checkpoint_sha256":rows[-1]["checkpoint_sha256"],"best_update":best["update"],
              "best_checkpoint_sha256":best["checkpoint_sha256"],"rows":rows}
    phys.write_json(out/"manifest.json",manifest)
    return manifest


class NoiseProbe:
    def __init__(self,actor,sd,seed):
        self.actor=StudentPolicy(actor)
        self.sd=sd/8.
        self.rng=np.random.default_rng(seed)
        self.trial=[]

    def command(self,features):
        _,mean=self.actor.command(features)
        latent=mean+self.rng.normal(0.,self.sd)
        action=np.float32(np.clip(latent,-1.,1.))
        self.trial.append((float(action)*8.-float(np.float32(np.clip(mean,-1,1)))*8.)**2)
        return np.array([action],dtype=np.float32),latent


def probe(out,bundle):
    out.mkdir()
    s.configure(69)
    dev=s.development_records(both_signs=True)
    bc=s.bc_actor(66)
    actor=StudentPolicy(bc)
    base=[phys.tracking_metrics(autonomous(r,actor),phys.ACCEPTANCE) for r in dev]
    if not all(r["passed"] for r in base):
        raise ValueError("BC development reference changed")
    trials=[]
    for magnitude in s.NOISES:
        rows,changes,noise=[],[],[]
        for i,(record,initial) in enumerate(zip(dev,base,strict=True)):
            policy=NoiseProbe(bc,magnitude,960+i)
            new=phys.tracking_metrics(autonomous(record,policy),phys.ACCEPTANCE)
            noise.extend(policy.trial)
            changes.append(new["x_peak_error_m"]-initial["x_peak_error_m"])
            rows.append(new)
        measured=float(np.sqrt(np.mean(noise)))
        trials.append({"sd_nm":magnitude,"realized_rms_nm":measured,"peak_x_increase_m":max(changes),"rows":rows})
    eligible=[r["sd_nm"] for r in trials if r["realized_rms_nm"]>=.020 and r["peak_x_increase_m"]<=.005
              and all(p["passed"] and not p["saturation_steps"] for p in r["rows"])]
    phys.write_json(out/"noise.json",{"baseline torque_nm":[r["torque_rms_nm"] for r in base],
                                    "trials":trials,"eligible_sd_nm":eligible})
    if not eligible:
        raise ValueError("No exploration magnitude met the development constraints")
    recipe={"status":"PROVISIONAL","protocol_sha256":bundle["sha256"],"source_sha1":s.source_hash(),
            "exploration_sd_nm":min(eligible),"anchor_coefficient":0.}
    diagnostic=train_job(out/"anchor_scale_probe",s.ARMS[1],69,recipe,1)["rows"][0]
    a,p=diagnostic["unweighted_anchor_gradient_norm_probe"],diagnostic["ppo_gradient_norm_probe"]
    if a<=0 or p<=0:
        raise ValueError("Degenerate anchor gradient calibration")
    request=.5*p/a
    recipe.update(anchor_coefficient=min(s.ANCHOR_CANDIDATES,key=lambda x:abs(np.log(x/request))),
                  gradient_ratio_target=.5,computed_coefficient=request)
    phys.write_json(out/"recipe.json",recipe)
    print("Frozen noise and anchor:",recipe["exploration_sd_nm"],recipe["anchor_coefficient"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","probe","zero","smoke","production"))
    parser.add_argument("out",type=Path)
    parser.add_argument("--recipe",type=Path)
    parser.add_argument("--zero",type=Path)
    args=parser.parse_args()
    if args.mode=="freeze":
        freeze(args.out)
        return
    bundle=load_bundle()
    if args.mode=="probe":
        probe(args.out,bundle)
        return
    if args.recipe is None:
        parser.error("--recipe is required")
    recipe=legacy.read(args.recipe)
    if (recipe["source_sha1"]!=s.source_hash() or recipe["protocol_sha256"]!=bundle["sha256"]
            or recipe["exploration_sd_nm"] not in s.NOISES or recipe["anchor_coefficient"] not in s.ANCHOR_CANDIDATES):
        raise ValueError("Recipe does not match frozen source and protocol")
    if args.mode=="zero":
        prepare_zero(args.out,recipe)
        return
    if args.zero is None:
        parser.error("--zero is required")
    inventory=legacy.read(args.zero/"inventory.json")
    if [(r["arm"],r["seed"]) for r in inventory]!=list(s.JOBS):
        raise ValueError("Update-zero job inventory changed")
    for row in inventory:
        if phys.sha256_file(args.zero/row["file"])!=row["sha256"] or row["identity"]!=s.actor_identity(row["arm"],row["seed"],recipe):
            raise ValueError("Update-zero checkpoint pairing mismatch")
    if args.mode=="production":
        from docs.stage9b.preflight import verify_release
        verify_release(recipe,args.zero,bundle)
        jobs=s.JOBS
    else:
        jobs=s.JOBS[:3]
    args.out.mkdir()
    results=[]
    for arm,seed in jobs:
        initial=next(r for r in inventory if r["arm"]==arm and r["seed"]==seed)
        name=f"{arm}_s{seed}"
        try:
            m=train_job(args.out/name,arm,seed,recipe,s.UPDATES if args.mode=="production" else 1,
                        args.zero/initial["file"])
        except Exception as error:
            phys.write_json(args.out/"failed.json",{"run":name,"error":repr(error)})
            raise
        results.append({"arm":arm,"seed":seed,"actual_transitions":m["actual_transitions"],"updates":m["updates"],
                        "manifest":str(args.out/name/"manifest.json")})
    phys.write_json(args.out/"summary.json",{"mode":args.mode,"recipe":recipe,"results":results})


if __name__=="__main__":
    main()
