"""Mechanics and experiment definitions for the matched Stage 9B pilot."""

from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from controllers.command_imitation import (
    ACTION_SCALE_NM, CommandMLP, MODEL_VERSION, ReferenceBlend, SCALE, StudentPolicy, feature_vector,
)
from controllers.reference_tracking import LongitudinalReference
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from rl.provenance import mjcf_hash, source_hash
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts import stage9a_data as bc_data

ROOT = Path(__file__).resolve().parents[1]
STAGE9A = ROOT/"runs/stage9a_pilot.1cXS4pvZ"
CONFIRMATION = ROOT/"docs/stage9b/confirmation_v1.json"
SEEDS = (69,70,71)
ARMS = ("BC_ANCHORED_PPO","BC_STANDARD_PPO","SCRATCH_PPO")
JOBS = tuple((arm,seed) for seed in SEEDS for arm in ARMS)
MAP = dict(zip(SEEDS,(66,67,68),strict=True))
BC_HASHES = {
    66:"3704818bc07857e444a48345976828c7d4dce931b38080a477f45479eb8807bd",
    67:"aaed6eabf38522924be63d7389ac5c28830d05b0a2f90430ae59ed08d2e88367",
    68:"d15ad4f69b01f426a2988f93d3dce5b7027a233abf84d623979941eeed45020e",
}
STEPS, ENVS, UPDATES, REQUESTED = 1024,4,13,50_000
SLOT = 1664
ACTUAL = STEPS*ENVS*UPDATES
SELECTION_UPDATES = (1,5,9,13)
NOISES = (.0125,.025,.050)
ANCHOR_CANDIDATES = (3.,10.,30.,100.,300.)
CONFIG = {"requested_transitions":REQUESTED,"rollout_steps_per_environment":STEPS,"environments":ENVS,
          "actual_transitions":ACTUAL,"updates":UPDATES,"minibatch":256,"optimizer_epochs":4,"actor_lr":2e-6,
          "critic_lr":3e-4,"lr_floor_ratio":.5,"gamma":.99,"gae_lambda":.95,"ppo_clip":.2,
          "value_weight":.5,"entropy_weight":0.,"grad_norm_clip":.5,"slot_ticks":SLOT,
          "secondary_selection_updates":SELECTION_UPDATES}
REWARD = {"position_weight":.60,"position_m":.055,"velocity_weight":.60,"velocity_m_s":.065,
          "pitch_weight":.35,"pitch_rad":math.radians(3.),"rate_weight":.05,"rate_rad_s":.50,
          "torque_weight":.002,"torque_nm":1.,"slew_weight":.003,"slew_nm":.25,
          "support_weight":.25,"support_n":25.,"body_contact_penalty":1.,"failure_penalty":8.}
PROTOCOL = "stage9b-fixed-commands-latent-ppo-v1"


def bc_actor(seed):
    root=STAGE9A/"students"/f"seed_{seed}"
    index=legacy.read(STAGE9A/"students/offline.json")
    archived=next(row for row in index["rows"] if row["seed"]==seed)
    manifest=legacy.read(root/"manifest.json")
    chosen=next(r for r in manifest["history"] if r["epoch"]==manifest["selected_epoch"])
    file=root/chosen["checkpoint"]
    evidence=BC_HASHES[seed]
    if (manifest["provenance"]!=index["provenance"]
            or archived["checkpoint_sha256"]!=evidence or chosen["checkpoint_sha256"]!=evidence
            or phys.sha256_file(file)!=evidence or archived["epoch"]!=manifest["selected_epoch"]):
        raise ValueError("Pinned Stage 9A actor pairing changed")
    stored=torch.load(file,map_location="cpu",weights_only=True)
    if (stored["provenance"]!=manifest["provenance"] or stored["seed"]!=seed
            or stored["epoch"]!=chosen["epoch"]):
        raise ValueError("Pinned BC actor metadata changed")
    model=CommandMLP()
    model.load_state_dict(stored["model"],strict=True)
    if not torch.equal(model.scales,torch.tensor(SCALE,dtype=torch.float32)):
        raise ValueError("BC feature normalization changed")
    return model.eval()


def configure(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(6,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
        self.register_buffer("scales",torch.tensor(SCALE,dtype=torch.float32))

    def forward(self,x):
        return self.layers(x/self.scales).squeeze(-1)


def initialize(arm,seed):
    if (arm,seed) not in JOBS:
        raise ValueError("Unapproved Stage 9B job")
    configure(seed+1000)
    critic=Critic()
    configure(seed)
    actor=CommandMLP() if arm==ARMS[2] else bc_actor(MAP[seed])
    base=bc_actor(MAP[seed]).requires_grad_(False)
    optimizer=torch.optim.Adam([{"params":actor.parameters(),"lr":CONFIG["actor_lr"]},
                                {"params":critic.parameters(),"lr":CONFIG["critic_lr"]}],eps=1e-5)
    return actor,critic,base,optimizer


def latent_logp(z,mean,sigma):
    return -.5*((z-mean)/sigma).square()-math.log(sigma)-.5*math.log(2.*math.pi)


def gaussian_entropy(sigma):
    return .5*math.log(2.*math.pi*math.e*sigma**2)


def policy_loss(mean,latent,old_mean,advantage,sigma):
    d=(mean.double()-old_mean)/sigma
    diff=d*((latent-old_mean)/sigma)-.5*d.square()
    ratio=diff.exp()
    if not torch.isfinite(ratio).all():
        raise ValueError("Nonfinite latent importance ratio")
    clipped=ratio.clamp(1-CONFIG["ppo_clip"],1+CONFIG["ppo_clip"])
    return -torch.minimum(ratio*advantage,clipped*advantage).mean(), ratio


def anchor_loss(mean,reference):
    return ((mean-reference.detach())*ACTION_SCALE_NM).square().mean()


def score_reward(*,x,v,pitch,rate,ref,torque,previous,min_load,contact,failed):
    s=REWARD

    def bounded_sq(value,scale):
        z=(value/scale)**2
        return z/(1+z)

    return {
        "position":s["position_weight"]*math.exp(-((x-ref.x_m)/s["position_m"])**2),
        "velocity":s["velocity_weight"]*math.exp(-((v-ref.vx_m_s)/s["velocity_m_s"])**2),
        "pitch":-s["pitch_weight"]*bounded_sq(pitch,s["pitch_rad"]),
        "pitch_rate":-s["rate_weight"]*bounded_sq(rate,s["rate_rad_s"]),
        "effort":-s["torque_weight"]*bounded_sq(torque,s["torque_nm"]),
        "slew":-s["slew_weight"]*bounded_sq(torque-previous,s["slew_nm"]),
        "support":-s["support_weight"]*max(0.,min(1.,1.-min_load/s["support_n"])),
        "contact":-s["body_contact_penalty"]*int(contact),
        "terminal":-s["failure_penalty"]*int(failed),
    }


def runs9a():
    return bc_data.load_protocol()


def development_records(*, both_signs=False):
    records=runs9a()["payload"]["splits"]["validation"]
    if both_signs:
        return records
    groups={c:[r for r in records if r["profile"]["category"]==c] for c in bc_data.CATEGORIES}
    return [groups[c][i%2] for i,c in enumerate(bc_data.CATEGORIES)]


def historical_records():
    return {name:[r for r in records] for name,records in
            __import__("docs.stage9a.evaluate",fromlist=["suites"]).suites(runs9a()).items()}


def training_slots():
    cases=runs9a()["payload"]["splits"]["train"]
    labels=bc_data.CATEGORIES
    by={c:[r for r in cases if r["profile"]["category"]==c] for c in labels}
    workers=[]
    for worker in range(ENVS):
        rows=[]
        for slot in range(ACTUAL//ENVS//SLOT):
            category=labels[(slot+2*worker)%len(labels)]
            rec=deepcopy(by[category][(2*slot+worker)%len(by[category])])
            rec["profile"]["steps"]=SLOT
            rec["profile"]["cruise"]=None
            phys.validate_profile(rec["profile"])
            rows.append(rec)
        workers.append(rows)
    return workers


class TaskStream:
    """Fixed exogenous slot clock. Recovery resets cannot change the task mix."""

    def __init__(self, slots):
        self.slots=slots
        self.global_tick=0
        self.env=WheelLeggedBalanceEnv(EnvConfig(max_episode_steps=SLOT))
        self.episode_rows=[]
        self.start()

    def start(self):
        index=min(self.global_tick//SLOT,len(self.slots)-1)
        self.record=self.slots[index]
        self.profile=self.record["profile"]
        self.category=bc_data.CATEGORIES.index(self.profile["category"])
        start=phys.initialize(self.env,self.profile,self.record["seed"],frozen=self.record["initial"])
        if start!=self.record["initial"]:
            raise ValueError("Frozen training reset changed")
        self.ref=LongitudinalReference(self.profile["initial_reference_x_m"],
                                       speed_limit=phys.SPEED_LIMIT,acceleration_limit=phys.ACCEL_LIMIT)
        self.commands={c[0]:c for c in self.profile["commands"]}
        self.clock=ReferenceBlend()
        self.tick=0
        self.episode_return=0.
        self.previous=0.
        self.collect_features()

    def collect_features(self):
        if self.tick in self.commands:
            phys.apply_command(self.ref,self.commands[self.tick])
        ref=self.ref.sample
        self.features=feature_vector(self.env._get_obs(),ref,self.clock.update(ref))
        return self.features

    def step(self,action):
        _,_,terminated,_,info=self.env.step(np.array([action],dtype=np.float32))
        self.global_tick+=1
        self.tick+=1
        ref=self.ref.advance()
        events=info["substep_events"]
        force=float(info["actuator_force_wheel_L"])
        right=float(info["actuator_force_wheel_R"])
        left_load,right_load=events["min_fN_L"],events["min_fN_R"]
        root=self.env.data.joint("root")
        x,v=float(root.qpos[0]),float(root.qvel[0])
        pitch,rate=float(self.env._pitch()),float(self.env._pitch_rate())
        if (not np.isfinite(self.env.data.qpos).all() or not np.isfinite(self.env.data.qvel).all()
                or not np.isfinite([x,v,pitch,rate,force,right,left_load,right_load]).all()
                or min(left_load,right_load)<0. or force!=right or force!=float(action)*ACTION_SCALE_NM
                or abs(force)>ACTION_SCALE_NM
                or abs(self.env.data.time-ref.time_s)>1e-8):
            raise ValueError("Invalid training physics, control or clock")
        torso=bool(info["torso_contact"] or events["torso_contact_ever"])
        leg=bool(info["leg_contact"] or events["leg_contact_ever"])
        parts=score_reward(x=x,v=v,pitch=pitch,rate=rate,ref=ref,torque=force,previous=self.previous,
                           min_load=min(left_load,right_load),contact=torso or leg,failed=terminated)
        self.previous=force
        self.episode_return+=sum(parts.values())
        timeout=self.global_tick%SLOT==0
        category=self.category
        row={"x_error_m":x-ref.x_m,"v_error_m_s":v-ref.vx_m_s,"pitch_rad":pitch,"pitch_rate_rad_s":rate,
             "force_nm":force,"min_left_n":left_load,"min_right_n":right_load,"torso":torso,"leg":leg,
             "failed":bool(terminated),"timeout":timeout,"category":category}
        terminal=self.collect_features()
        if terminated or timeout:
            self.episode_rows.append({"global_tick":self.global_tick,"steps":self.tick,"seed":self.record["seed"],
                                      "profile":self.profile["name"],"reward":self.episode_return,
                                      "terminated":bool(terminated),"timeout":timeout,"reason":info["termination_reason"],
                                      "min_left_n":left_load,"min_right_n":right_load,"torso":torso,"leg":leg})
            self.start()
        return terminal,bool(terminated),timeout,parts,row


def gae(rewards,values,following,terminated,done):
    advantage=np.empty_like(rewards)
    future=np.zeros(rewards.shape[1])
    for t in reversed(range(len(rewards))):
        delta=rewards[t]+CONFIG["gamma"]*following[t]*(1-terminated[t])-values[t]
        future=delta+CONFIG["gamma"]*CONFIG["gae_lambda"]*(1-done[t])*future
        advantage[t]=future
    return advantage, advantage+values


def verify_checkpoint(path, expected,update):
    stored=torch.load(path,map_location="cpu",weights_only=True)
    if stored["identity"]!=expected or stored["update"]!=update:
        raise ValueError(f"PPO saved identity mismatch at {path}")
    actor,critic,bc,optimizer=initialize(expected["arm"],expected["seed"])
    actor.load_state_dict(stored["actor"],strict=True)
    critic.load_state_dict(stored["critic"],strict=True)
    if not torch.equal(actor.scales,bc.scales) or not torch.equal(critic.scales,bc.scales):
        raise ValueError("Fixed engineering scaling changed")
    if any(not torch.isfinite(t).all() for t in (*actor.state_dict().values(),*critic.state_dict().values())):
        raise ValueError("Nonfinite actor or critic checkpoint")
    optimizer.load_state_dict(stored["optimizer"])
    expected_steps=update*CONFIG["optimizer_epochs"]*(STEPS*ENVS//CONFIG["minibatch"])
    if (bool(optimizer.state)!=bool(update) or
            any(int(row["step"])!=expected_steps or
                not all(torch.isfinite(v).all() for v in row.values()) for row in optimizer.state.values())):
        raise ValueError("Invalid or mismatched PPO optimizer state")
    return actor.eval(),critic.eval(),optimizer,stored


def actor_identity(arm,seed,release):
    return {"protocol":PROTOCOL,"actor":MODEL_VERSION,"arm":arm,"seed":seed,
            "bc_seed":None if arm==ARMS[2] else MAP[seed],
            "bc_sha256":None if arm==ARMS[2] else BC_HASHES[MAP[seed]],
            "source_sha1":source_hash(),"model_sha1":mjcf_hash(),"protocol_sha256":release["protocol_sha256"],
            "exploration_sd_nm":release["exploration_sd_nm"],
            "anchor_coefficient_nm_inv2":release["anchor_coefficient"] if arm==ARMS[0] else 0.}
