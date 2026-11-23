"""Prospective signed Stage 9F development and independent confirmation design."""

from pathlib import Path

from docs.stage9e import protocol as prior
from docs.stage9f import diagnosis, estimator
from rl.envs.wheel_legged_balance import WheelLeggedBalanceEnv
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy

ROOT=prior.ROOT
BUNDLE=ROOT/"docs/stage9f/protocol_v1.json"
D_RUN=prior.D_RUN
CORE=prior.CORE
DEV_TAPE=966301
CONF_TAPES=(966401,966419)
RULES=(
    prior.setting("clean"),
    prior.setting("velocity_2mm_s",noise=(0.,0.,0.,.002,0.),seeds=CONF_TAPES),
    prior.setting("velocity_5mm_s",noise=(0.,0.,0.,.005,0.),seeds=CONF_TAPES),
    prior.setting("delay_10ms",delay=1),
)
RULE={p["name"]:p for p in RULES}
OLD_DELAY=prior.PERTURBATIONS[2]
# Development can nominate an instantaneous-use candidate despite a delay
# loss. Such a candidate never qualifies for operation at that delay.
SELECTION={"dev_min_net_gains":1,"dev_min_neural_seeds":2,
           "confirmation_min_net_gain_per_seed":3,"confirmation_min_neural_seeds":2,
           "third_seed_min_net_gain":0,"require_gain_each_sign":True,
           "reject_new_clean_or_nominal_losses":True,"reject_physical_regressions":True,
           "require_all_published_10ms_passes_for_unconditional_GO":True,
           "min_improvement_scope":"64 independent noise pairs per seed across both levels and tapes",
           "tie_order":["no delay losses","less strict delay losses","more new-development noise passes",
                        "more passing first persistent speed","equivalent torque oscillation then smaller time constant"],
           "torque_tie_bucket_nm":.005,"cpu_samples":4000,"cpu_warmup":400}


def identities():
    names=("docs/stage9f/protocol.py","docs/stage9f/estimator.py","docs/stage9f/execute.py",
           "docs/stage9f/diagnosis.py","docs/stage9e/protocol_v1.json","docs/stage9e/simulation.py",
           "docs/stage9d/controller.py","docs/stage9c/controller.py","controllers/command_imitation.py",
           "controllers/reference_tracking.py","controllers/hold_position_tracking.py","controllers/balance_controller.py",
           "docs/stage9c/replay.py","docs/stage9d/evaluate.py","rl/stage9b.py","rl/success_criteria.py",
           "scripts/run_stage8.py","rl/envs/wheel_legged_balance.py","rl/reset_distribution.py")
    return {name:phys.sha256_file(ROOT/name) for name in names}


def profiles(split):
    cases=[]
    confirm=split=="confirmation"
    for sign,side in ((1.,"positive"),(-1.,"negative")):
        def add(family,i,x,v,pitch,rate,ticks,cmds,noise,delay):
            ref=sign*(.0068+0.00013*i+(.00031 if confirm else .0))
            name=f"stage9f_{split}_{family}_{side}_{i+1:02}"
            p=phys.scenario(name,ticks,cmds,x=ref+sign*x,pitch=sign*pitch,speed=sign*v,reference_x=ref)
            p["start"]["pitch_rate_rad_s"]=sign*rate
            cases.append({**p,"stratum":family,"side":side,"noise_member":noise,"delay_member":delay})
        if confirm:
            for i,(x,v,pitch) in enumerate(((.039,.026,-.62),(.043,.067,-.86),(.048,-.009,-.92),
                                           (.053,.037,-.99),(.056,.074,-1.15),(.060,-.018,-1.30))):
                add("hold",i,x,v,pitch,(-1)**i*.019,1569+37*i,
                    [(89+13*i+int(sign<0)*4,"speed",0.)],i in (0,1,4),i in (0,1,4))
            for i in range(4):
                t=947+39*i+int(sign<0)*5
                add("departure",i,.042+.0048*i,.042+.007*i,-.77-.10*i,.018*(-1)**i,2185+34*i,
                    [(96+9*i,"speed",0.),(t,"speed",sign*(.079+.008*i)),(t+294+9*i,"speed",0.)],
                    i in (1,3),i in (1,3))
            for i in range(3):
                add("braking",i,.008+.003*i,.006+.011*i,.48+.22*i,-.011,1708+61*i,
                    [(22+10*i,"speed",sign*(.077+.019*i)),(455+63*i,"speed",0.)],i==1,i==1)
            for i in range(3):
                on=24+7*i
                commands=([(on,"position",sign*.286),(1101,"position",0.)] if i==1 else [
                    (on,"speed",sign*(.083+.011*i)),(639+i*17,"speed",-sign*(.077+.013*i)),
                    (1207+i*13,"speed",0.)])
                add("disturbance",i,.0078+.002*i,.022+.010*i,1.33+.25*i,.029*(-1)**i,2307+49*i,
                    commands,i!=1,i!=1)
        else:
            add("hold",0,.0582,.067,-1.17,.022,1663,[(119+int(sign<0)*5,"speed",0.)],True,True)
            add("threshold",0,.0347,-.016,-.57,-.019,1663,[(136+int(sign<0)*5,"speed",0.)],True,False)
            add("departure",0,.0516,.062,-1.24,.030,2106,
                [(105,"speed",0.),(972,"speed",sign*.086),(1297,"speed",0.)],True,True)
            add("braking",0,.0102,.018,.92,-.016,1733,
                [(25,"speed",sign*.096),(529,"speed",0.)],True,False)
            add("disturbance",0,.0136,.027,1.94,.026,2231,
                [(32,"speed",sign*.095),(645,"speed",-sign*.089),(1216,"speed",0.)],True,True)
    return cases


def old_cases():
    return prior.prior_cases()+prior.load()["payload"]["cases"]


def build_cases():
    source=old_cases()
    old_q,used=prior.pairs(source)
    env=WheelLeggedBalanceEnv()
    out={}
    for group in ("development","confirmation"):
        cases=[]
        for i,p in enumerate(profiles(group)):
            while phys.canonical_digest(p["commands"]) in used:
                p["commands"][0][0]+=1
            used.add(phys.canonical_digest(p["commands"]))
            phys.validate_profile(p)
            seed=(967000 if group=="development" else 968000)+i
            ini=prior.initialize(env,p,seed)
            k=tuple(ini["qpos"]+ini["qvel"])
            if k in old_q:
                raise ValueError("New start overlaps a prior or other split")
            old_q.add(k)
            cases.append({"profile":p,"seed":seed,"initial":ini})
        out[group]=cases
    return out


def structure(doc):
    dev,conf=(doc[k] for k in ("development","confirmation"))
    old_states,old_commands=prior.pairs(old_cases())
    a,b=prior.pairs(dev+conf)
    if (len(dev)!=10 or len(conf)!=32 or len(a)!=42 or len(b)!=42
            or a&old_states or b&old_commands):
        raise ValueError("Frozen split is invalid or overlaps")
    def members(rows,key):
        return [r["profile"]["name"] for r in rows if r["profile"][key]]
    return {"dev_delay":members(dev,"delay_member"),"conf_noise":members(conf,"noise_member"),
            "conf_delay":members(conf,"delay_member"),"dev_attempts":608,
            "conf_attempts_two_arms":896,"enabled_preservation_attempts":370,"r_parity_attempts":258}


def freeze():
    old=prior.load()
    doc={**build_cases(),"version":"stage9f-estimation-v1","methods_ms":estimator.CANDIDATES,
         "noise":{"dev":DEV_TAPE,"confirmation":list(CONF_TAPES),"rules":list(RULES)},
         "diagnostic_cases":list(diagnosis.CASES),"diagnostic_tape":prior.NOISE_SEEDS[0],
         "stage9e_sha256":old["sha256"],"stage9e_release_sha256":phys.sha256_file(diagnosis.E_RUN/"release.json"),
         "mjcf_sha1":prior.stage9b.mjcf_hash(),"acceptance":phys.ACCEPTANCE,"limits":phys.LIMITS,
         "sources":identities(),"selection":SELECTION}
    doc["matrix"]=structure(doc)
    phys.write_json(BUNDLE,{"payload":doc,"sha256":phys.canonical_digest(doc)})


def load():
    obj=legacy.read(BUNDLE)
    p=obj["payload"]
    if (obj["sha256"]!=phys.canonical_digest(p) or p["version"]!="stage9f-estimation-v1"
            or p["stage9e_sha256"]!=prior.load()["sha256"] or p["stage9e_release_sha256"]!=
            phys.sha256_file(diagnosis.E_RUN/"release.json")
            or p["methods_ms"]!=estimator.CANDIDATES or p["selection"]!=SELECTION
            or p["sources"]!=identities() or p["mjcf_sha1"]!=prior.stage9b.mjcf_hash()
            or p["limits"]!=phys.LIMITS or p["acceptance"]!=phys.ACCEPTANCE
            or p["noise"]!={"dev":DEV_TAPE,"confirmation":list(CONF_TAPES),"rules":list(RULES)}
            or p["matrix"]!=structure(p)):
        raise ValueError("Frozen estimation experiment changed")
    return obj
