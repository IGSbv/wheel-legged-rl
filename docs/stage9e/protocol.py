"""Freeze cases, simulator/actuator contracts and the Stage 9E test matrix."""

from pathlib import Path

import mujoco
import numpy as np

from docs.stage9c import protocol as stage9c
from docs.stage9d import evaluate as stage9d_eval
from docs.stage9d import protocol as stage9d
from rl import stage9b
from rl.confirmation_suite import validate_hard_joint_limits
from rl.envs.wheel_legged_balance import WheelLeggedBalanceEnv
from rl.reset_distribution import apply_rolling_state, validate_rolling_state
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.run_stage9b import load_bundle

ROOT = stage9d.ROOT
D_RUN = ROOT/"runs/stage9d_hold.3Uh2sAfS"
BUNDLE = ROOT/"docs/stage9e/protocol_v1.json"
STRATA = ("hold","departure","threshold","tracking","disturbance")
ALL = stage9d_eval.ALL
CORE = ("expert",*stage9d_eval.MODELS)
NOISE_SEEDS = (951341,951349)
MILD = (float(np.radians(.05)), .005, .001, .002, .02)
HIGH = (float(np.radians(.15)), .015, .003, .005, .06)
SIGNALS = ("pitch","rate","position","velocity","wheel")


def setting(name, *, noise=(0.,)*5, delay=0, scale=1., seeds=(0,)):
    return {"name":name,"noise_sd":list(noise),"delay":delay,"torso_factor":scale,"seeds":list(seeds)}


CLEAN = setting("clean")
PERTURBATIONS = (setting("combined_mild",noise=MILD,seeds=NOISE_SEEDS),
                 setting("combined_high",noise=HIGH,seeds=NOISE_SEEDS),
                 setting("delay_10ms",delay=1), setting("delay_20ms",delay=2),
                 setting("torso_minus_5pct",scale=.95), setting("torso_plus_5pct",scale=1.05))
SINGLE = tuple(setting(f"noise_{name}",noise=tuple(MILD[k] if k==i else 0. for k in range(5)),
                       seeds=(NOISE_SEEDS[0],)) for i,name in enumerate(SIGNALS))


def prior_identity():
    names=("docs/stage9e/protocol.py","docs/stage9d/controller.py","docs/stage9d/evaluate.py",
           "docs/stage9d/train.py","docs/stage9c/controller.py","docs/stage9c/replay.py",
           "controllers/command_imitation.py","controllers/reference_tracking.py",
           "scripts/run_stage8.py","rl/envs/wheel_legged_balance.py","rl/reset_distribution.py")
    return {name:phys.sha256_file(ROOT/name) for name in names}


def prior_cases():
    return stage9d.prior_cases()+[r for group in stage9d.load()["payload"]["splits"].values() for r in group]


def profiles():
    records=[]
    for side, sign in (("positive",1.),("negative",-1.)):
        mirror=int(sign<0)
        def add(stratum,i,steps,commands,x_err,speed,pitch,rate,reference=.00625):
            case=phys.scenario(f"stage9e_{stratum}_{side}_{i+1:02}",steps,commands,
                               x=sign*(reference+x_err),pitch=sign*pitch,speed=sign*speed,
                               reference_x=sign*reference)
            case["start"]["pitch_rate_rad_s"]=sign*rate
            records.append({**case,"stratum":stratum,"side":side,"index":i})
        for i in range(8):
            u=i/7.
            speed=(0.,.068,-.014,.046,.078,-.020,.062,.083)[i]
            add("hold",i,1513+41*i,[(83+13*i+mirror*3,"speed",0.)],
                .0374+.0231*u,speed,-.49-1.0*u,(-1)**i*.028*u)
        for i in range(4):
            u=i/3.
            go=920+53*i+mirror*5
            speed=sign*(.074+.026*u)
            add("departure",i,2141+42*i,[(77+11*i+mirror*5,"speed",0.),(go,"speed",speed),
                                       (go+302+17*i,"speed",0.)],
                .0406+.017*u,.021+.044*u,-.62-.51*u,(-1)**i*.025)
        for i,error in enumerate((.0336,.034,.0344,.0344)):
            # x is exactly representable in the controller's float32
            # measurement. Reference uses this same x and computed offset.
            reference=(.05859375,.0625,.06640625,.046875)[i]-error
            commands=[(114+7*i+mirror*4,"speed",0.)] if i<3 else [
                       (23+mirror*2,"speed",sign*.073),(416+mirror*5,"speed",0.)]
            add("threshold",i,1739 if i<3 else 1798,commands,error,.020,
                -.743,.012,reference)
        for i in range(4):
            cmd=sign*(.071+.016*i)
            arrival=19+8*i+mirror*3
            commands=[(arrival,"speed",0.)] if i==0 else [
                       (arrival,"speed",cmd),(495+i*37+mirror*2,"speed",0.)]
            add("tracking",i,1431+87*i,commands,.007+.002*i,-.009+.005*i,
                -.48+.3*i, .016*(-1)**i)
        for i in range(4):
            arrival=27+9*i+mirror*3
            cmd=sign*(.082+.015*i)
            commands=([(arrival,"position",sign*.293),(1004+mirror*11,"position",0.)] if i==1 else
                      [(arrival,"speed",cmd),(611+23*i,"speed",-cmd),(1038+31*i,"speed",0.)])
            add("disturbance",i,2265+52*i,commands,.006+.003*i,.014+.009*i,
                (1.22,.46,2.15,-1.3)[i],(-1)**i*(.022+.005*i))
    return records


def initialize(env, profile, seed, initial=None):
    p=profile["start"]
    pitch_rate=p.get("pitch_rate_rad_s",0.)
    env.reset(seed=seed,options={"init_pitch_rad":np.radians(p["pitch_deg"])})
    if initial is None:
        apply_rolling_state(env.model,env.data,p["x_m"],p["axle_speed_m_s"],pitch_rate)
    else:
        env.data.qpos[:]=initial["qpos"]
        env.data.qvel[:]=initial["qvel"]
    mujoco.mj_forward(env.model,env.data)
    validate_hard_joint_limits(env)
    validate_rolling_state(env,p["x_m"],p["axle_speed_m_s"],pitch_rate)
    np.testing.assert_allclose(env._pitch(),np.radians(p["pitch_deg"]),atol=1e-12)
    return {"qpos":env.data.qpos.tolist(),"qvel":env.data.qvel.tolist(),
            "wheel_load_n":list(env._classified_contacts()[:2])}


def pairs(records):
    starts, schedules = set(), set()
    for record in records:
        a,b=stage9d.pair(record)
        starts.add(a)
        schedules.add(b)
    return starts,schedules


def read_cases(p):
    cases = p["cases"]
    if len(cases)!=48 or len({r["profile"]["name"] for r in cases})!=48:
        raise ValueError("Unexpected independent case inventory")
    a,b=pairs(cases)
    c,d=pairs(prior_cases())
    if len(a)!=len(b) or len(a)!=48 or (a&c) or (b&d):
        raise ValueError("Repeated historical or new state/schedule")
    for key,n in (("hold",16),("departure",8),("threshold",8),("tracking",8),("disturbance",8)):
        rows=[r for r in cases if r["profile"]["stratum"]==key]
        if len(rows)!=n or sum(r["profile"]["side"]=="positive" for r in rows)!=n/2:
            raise ValueError("Independent cases lost signed balance")
    return cases


def membership(cases):
    compact={"hold":(0,1,3,5),"departure":(1,3),"threshold":(0,1,2,3),
             "tracking":(1,),"disturbance":(2,)}
    singled={"hold":(1,),"threshold":(2,),"disturbance":(2,)}
    def names(spec):
        return [r["profile"]["name"] for r in cases
                if r["profile"]["index"] in spec.get(r["profile"]["stratum"],())]
    return {"paired":names(compact),"single":names(singled)}


def negative_controls():
    return [r for r in load_bundle()["payload"]["independent"] if "outward_drift" in r["profile"]["name"]]


def contract(cases):
    members=membership(cases)
    return {**members,"controllers":list(ALL),"perturbed_controllers":list(CORE),
            "clean":CLEAN,"perturbations":list(PERTURBATIONS),"single_noise":list(SINGLE),
            "negative_cases":[r["profile"]["name"] for r in negative_controls()],
            "clean_evaluations":len(cases)*len(ALL),
            "perturbation_evaluations":len(CORE)*(len(members["paired"])*sum(len(c["seeds"]) for c in PERTURBATIONS)
                                        +len(members["single"])*len(SINGLE)),
            "negative_evaluations":len(negative_controls())*len(ALL),
            "parity_evaluations":3*(54+32),
            "timing":{"measured_calls":6000,"warmup_calls":600,"cold_instances":32,
                      "load_workers":2,"affinity":"same logical CPU when available","torch_threads":1}}


def freeze():
    env=WheelLeggedBalanceEnv()
    _,used=pairs(prior_cases())
    cases=[]
    for i,p in enumerate(profiles()):
        commands=p["commands"]
        while phys.canonical_digest(commands) in used:
            commands[0][0]+=1
        used.add(phys.canonical_digest(commands))
        phys.validate_profile(p)
        seed=956200+i
        ini=initialize(env,p,seed)
        obs=env._get_obs()
        delta=float(obs[2])-p["initial_reference_x_m"]
        if p["stratum"]=="threshold":
            j=p["index"]
            if (j==0 and not abs(delta)<.034 or j==1 and not abs(delta)==.034
                    or j>=2 and not abs(delta)>.034):
                raise ValueError(f"Runtime threshold encoding diverges: {p['name']} {delta!r}")
        cases.append({"profile":p,"seed":seed,"initial":ini,"first_observed_x_error_m":delta})
    p={"version":"stage9e-independent-v1","cases":cases,"suite_sha256":phys.canonical_digest(cases),
       "contract":contract(cases),"mjcf_sha1":stage9b.mjcf_hash(),"stage9d_sha256":stage9d.load()["sha256"],
       "stage9d_release_sha256":phys.sha256_file(D_RUN/"release.json"),
       "acceptance":phys.ACCEPTANCE,"limits":phys.LIMITS,"dependencies":prior_identity()}
    read_cases(p)
    phys.write_json(BUNDLE,{"payload":p,"sha256":phys.canonical_digest(p)})


def load():
    d=legacy.read(BUNDLE)
    p=d["payload"]
    cases=read_cases(p)
    if (d["sha256"]!=phys.canonical_digest(p) or p["version"]!="stage9e-independent-v1"
            or p["suite_sha256"]!=phys.canonical_digest(cases) or p["contract"]!=contract(cases)
            or p["dependencies"]!=prior_identity() or p["mjcf_sha1"]!=stage9b.mjcf_hash()
            or p["stage9d_sha256"]!=stage9d.load()["sha256"]
            or p["stage9d_release_sha256"]!=phys.sha256_file(D_RUN/"release.json")
            or p["acceptance"]!=phys.ACCEPTANCE or p["limits"]!=phys.LIMITS):
        raise ValueError("Stage 9E frozen protocol changed")
    return d
