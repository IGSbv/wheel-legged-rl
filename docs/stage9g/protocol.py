"""Prospective Stage 9G profiles, frozen treatment rules and stop gates."""

from pathlib import Path

from docs.stage9g import controller
from docs.stage9f import protocol as stage9f
from docs.stage9e import protocol as prior
from docs.stage9e import simulation
from rl.envs.wheel_legged_balance import WheelLeggedBalanceEnv
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy

ROOT = prior.ROOT
BUNDLE = ROOT/"docs/stage9g/protocol_v1.json"
RUN_F = Path("runs/stage9f_estimation.4YngIktc")
RUN_E = Path("runs/stage9e_robustness.Qocg9IeB")
RUN_D = prior.D_RUN
DEV_TAPE = 977121
CONF_TAPES = (977321,977359)
NOISE = ("noise_2mm_s","noise_5mm_s")
PRESERVATION_ARMS = ("R","candidate")
RULES = {"clean":prior.CLEAN,
         NOISE[0]:prior.setting(NOISE[0],noise=(0.,0.,0.,.002,0.),seeds=CONF_TAPES),
         NOISE[1]:prior.setting(NOISE[1],noise=(0.,0.,0.,.005,0.),seeds=CONF_TAPES),
         "delay_10ms":prior.setting("delay_10ms",delay=1)}
SELECTION = {"min_development_net_gains":4,"require_gains_both_signs":True,
             "require_all_clean_delay_and_noisy_baseline_passes":True,
             "require_joint_hold_settle_on_recovery_cases":True,
             "pitch_delta_cap_deg":.30,"torque_peak_delta_cap_nm":.40,"load_drop_cap_n":3.,
             "tie":"strict net gains, worse-sign gains, late-speed excursion reduction, smaller target change",
             "confirmation_min_net_gains":4,"partial_requires_positive_gain_and_no_losses":True,
             "analysis_methods":["R","V65","V75","V85"],
             "governor_trigger":"no eligible fixed cap, with conflicting speed and joint-position gates observed in recovery",
             "confirmation_comparison":"64 matched noisy trials, no baseline loss, gain each sign, no clean or delay losses",
             "control_hz":100,"physics_hz":500,
             "timing_warmup":400,"timing_calls_per_method":4000}


def profiles(split):
    result = []
    for sign,side in ((1.,"positive"),(-1.,"negative")):
        reverse = int(sign < 0)

        def add(family,i,hold,offset,vx,pitch,rate,steps,commands,perturbed):
            ref = sign*((.00841 if split=="development" else .00963)+.00017*i)
            name = f"stage9g_{split}_{family}_{side}_{i+1:02}"
            if family=="hold":
                commands = [(commands[0][0],"position",ref)]
            p = phys.scenario(name,steps,commands,x=ref+sign*offset,pitch=sign*pitch,speed=sign*vx,reference_x=ref)
            p["start"]["pitch_rate_rad_s"] = sign*rate
            result.append({**p,"stratum":family,"side":side,"scored_startup":hold,
                           "noise_member":perturbed,"delay_member":perturbed})

        if split=="development":
            holds = ((.0354,-.021,-.51),(.0438,.039,-.74),(.0547,.070,-1.13),(.0624,-.013,-1.25))
            for i,(x,v,p) in enumerate(holds):
                add("hold",i,True,x,v,p,.012*(-1)**i,1631+63*i,
                    [(132+17*i+7*reverse,"speed",0.)],True)
            for i,(x,v,p) in enumerate(((.0466,.051,-.88),(.0591,.062,-1.20))):
                depart = 1044+i*52+reverse*11
                add("departure",i,True,x,v,p,-.024,2337+67*i,
                    [(144+12*i+reverse,"speed",0.),(depart,"speed",sign*(.083+.012*i)),(depart+325,"speed",0.)],True)
            add("braking",0,False,.0118,.029,.97,-.016,1787,
                [(34,"speed",sign*.093),(542+reverse*13,"speed",0.)],True)
            add("reversal",0,False,.0143,.034,1.81,.028,2273,
                [(29,"speed",sign*.101),(681+reverse*8,"speed",-sign*.082),(1227,"speed",0.)],True)
        else:
            holds = ((.0361,-.015,-.43),(.0408,.033,-.69),(.0459,.059,-.84),
                     (.0491,-.023,-1.01),(.0554,.063,-1.12),(.0609,.061,-1.23))
            for i,(x,v,p) in enumerate(holds):
                add("hold",i,True,x,v,p,(-1)**i*.021,1657+i*39,
                    [(121+i*15+7*reverse,"speed",0.)],i in (0,2,5))
            for i in range(4):
                depart = 1031+44*i+reverse*9
                add("departure",i,True,.0418+.0049*i,.036+.009*i,-.70-.13*i,.019*(-1)**i,2280+43*i,
                    [(128+11*i+reverse,"speed",0.),(depart,"speed",sign*(.078+.009*i)),
                     (depart+312+7*i,"speed",0.)],i in (1,3))
            for i in range(3):
                add("braking",i,False,.0079+.0026*i,.009+.009*i,.43+.24*i,-.018,1725+73*i,
                    [(38+9*i,"speed",sign*(.074+.019*i)),(471+53*i+reverse,"speed",0.)],i==1)
            for i in range(3):
                tick=37+8*i
                cmds = ([(tick,"position",sign*.293),(1137+reverse,"position",0.)] if i==1 else
                        [(tick,"speed",sign*(.086+.010*i)),(675+16*i,"speed",-sign*(.074+.013*i)),
                         (1232+13*i+reverse,"speed",0.)])
                add("disturbance",i,False,.0074+.0027*i,.018+.012*i,1.27+.27*i,
                    .026*(-1)**i,2359+41*i,cmds,i!=1)
    return result


def older():
    f = stage9f.load()["payload"]
    return stage9f.old_cases()+f["development"]+f["confirmation"]


def validate(payload):
    development,confirmation = (payload[k] for k in ("development","confirmation"))
    old_states,old_schedules = prior.pairs(older())
    states,schedules = prior.pairs(development+confirmation)
    if (len(development)!=16 or len(confirmation)!=32 or len(states)!=48 or len(schedules)!=48
            or states&old_states or schedules&old_schedules):
        raise ValueError("Stage 9G cases overlap a prior suite or each other")
    for r in development+confirmation:
        p = r["profile"]
        end = next((c[0]-1 for c in p["commands"][1:] if c[2]!=0.),p["steps"])
        explicit_hold = p["commands"][0][1:] in (["speed",0.],["position",p["initial_reference_x_m"]])
        if p["scored_startup"] and (not explicit_hold or end-p["commands"][0][0]<800):
            raise ValueError("Startup scoring window is absent or too short")
    for kind,total in (("hold",12),("departure",8),("braking",6),("disturbance",6)):
        rows = [r["profile"] for r in confirmation if r["profile"]["stratum"]==kind]
        if len(rows)!=total or sum(r["side"]=="positive" for r in rows)!=total//2:
            raise ValueError("Confirmation coverage differs")
    ids = {kind:[r["profile"]["name"] for r in confirmation if r["profile"][kind]]
           for kind in ("noise_member","delay_member")}
    if any(len(items)!=16 for items in ids.values()):
        raise ValueError("Confirmation perturbation inventory differs")
    return ids


def identities():
    paths = ("docs/stage9g/controller.py","docs/stage9g/diagnostics.py","docs/stage9g/protocol.py",
             "docs/stage9g/execute.py","docs/stage9g/historical.py","tests/test_stage9g.py",
             "docs/stage9e/simulation.py","docs/stage9c/controller.py","docs/stage9d/controller.py",
             "docs/stage9c/replay.py","controllers/reference_tracking.py","controllers/hold_position_tracking.py",
             "controllers/balance_controller.py","scripts/run_stage8.py","rl/envs/wheel_legged_balance.py",
             "rl/success_criteria.py","docs/stage9f/protocol_v1.json")
    return {p:phys.sha256_file(ROOT/p) for p in paths}


def sidecars():
    archives = (RUN_F/"evidence.sha256", RUN_F/"reconciled_v2"/"confirmation"/"summary.json",
                RUN_D/"release.json",RUN_D/"evaluation"/"summary.json",
                RUN_E/"evidence.sha256",RUN_E/"clean"/"summary.json",RUN_E/"paired"/"summary.json")
    return {str(p):phys.sha256_file(p) for p in archives}


def freeze():
    records = {}
    _,taken = prior.pairs(older())
    env = WheelLeggedBalanceEnv()
    for phase,offset in (("development",979000),("confirmation",979100)):
        rows = []
        for i,p in enumerate(profiles(phase)):
            while (schedule := phys.canonical_digest(p["commands"])) in taken:
                p["commands"][0][0] += 1
            taken.add(schedule)
            phys.validate_profile(p)
            seed = offset+i
            rows.append({"profile":p,"seed":seed,"initial":prior.initialize(env,p,seed)})
        records[phase] = rows
    payload = {**records,"version":"stage9g-control-v1","methods":controller.METHODS,"governor":controller.GOVERNOR,
               "rules":RULES,"dev_tape":DEV_TAPE,"confirmation_tapes":list(CONF_TAPES),"selection":SELECTION,
               "source_sha256":identities(),"archive_sha256":sidecars(),"acceptance":phys.ACCEPTANCE,
               "limits":phys.LIMITS,"model":simulation.set_plant(env,1.)}
    payload["subsets"] = validate(payload)
    phys.write_json(BUNDLE,{"sha256":phys.canonical_digest(payload),"payload":payload})


def load():
    doc = legacy.read(BUNDLE)
    p = doc["payload"]
    if (phys.canonical_digest(p)!=doc["sha256"] or p["version"]!="stage9g-control-v1"
            or p["methods"]!=controller.METHODS or p["governor"]!=controller.GOVERNOR
            or p["rules"]!=RULES or p["dev_tape"]!=DEV_TAPE or p["confirmation_tapes"]!=list(CONF_TAPES)
            or p["selection"]!=SELECTION or p["source_sha256"]!=identities() or p["archive_sha256"]!=sidecars()
            or p["acceptance"]!=phys.ACCEPTANCE or p["limits"]!=phys.LIMITS or p["subsets"]!=validate(p)
            or p["model"]!=simulation.set_plant(WheelLeggedBalanceEnv(),1.)):
        raise ValueError("Frozen Stage 9G protocol changed")
    return doc
