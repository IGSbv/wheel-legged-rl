"""Run frozen Stage 9F phases using the unchanged Stage 9E simulator and grader."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from controllers.command_imitation import ReferenceBlend, feature_vector
from controllers.reference_tracking import Reference
from docs.stage9c import replay
from docs.stage9e import execute as previous
from docs.stage9e import protocol as prior
from docs.stage9e import simulation
from docs.stage9f import diagnosis, estimator, protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive

BASELINE="R"
MODELS=tuple(c for c in protocol.CORE if c.startswith("student_"))
DEV_PHASES=("development","known_noise")
NOISE=("velocity_2mm_s","velocity_5mm_s")


def expected(phase,bundle,method=None):
    p=bundle["payload"]
    jobs=[]
    if phase=="development":
        for row in p["development"]:
            for setting,seed in [(protocol.RULE["clean"],0),*[({**protocol.RULE[n],"seeds":[protocol.DEV_TAPE]},protocol.DEV_TAPE) for n in NOISE],
                                 *([(protocol.RULE["delay_10ms"],0)] if row["profile"]["delay_member"] else [])]:
                jobs.extend(("development",row,c,m,setting,seed,None) for c in protocol.CORE
                            for m in estimator.CANDIDATES)
        known=[r for r in prior.load()["payload"]["cases"] if r["profile"]["name"] in diagnosis.CASES]
        jobs.extend(("known_noise",r,c,m,diagnosis.VELOCITY,prior.NOISE_SEEDS[0],None)
                    for r in known for c in protocol.CORE for m in estimator.CANDIDATES)
    elif phase=="confirmation":
        methods=("R",method) if method is not None else ("R",)
        for row in p["confirmation"]:
            settings=[(protocol.RULE["clean"],0)]
            if row["profile"]["noise_member"]:
                settings.extend((protocol.RULE[n],seed) for n in NOISE for seed in protocol.CONF_TAPES)
            if row["profile"]["delay_member"]:
                settings.append((protocol.RULE["delay_10ms"],0))
            jobs.extend(("confirmation",row,c,m,s,seed,None) for s,seed in settings
                        for c in protocol.CORE for m in methods)
    return jobs


def historical(phase,method):
    parity=legacy.read(diagnosis.E_RUN/"parity/summary.json")["rows"]
    by={(q["controller"],q["case"]):q for q in parity}
    base=previous.compound_cases()
    if phase=="parity":
        return [("bypass",r,l,"R",prior.CLEAN,0,by[l,r["profile"]["name"]])
                for l,_,r,_ in base]
    if method is None:
        return []
    rows=[]
    for l,group,r,_ in base:
        name=r["profile"]["name"]
        if group!="independent" or r["profile"]["stratum"]=="hold":
            scope="stage9a" if group!="independent" else "stage9d_hold"
            rows.append((scope,r,l,method,prior.CLEAN,0,by[l,name]))
    conf={x["profile"]["name"]:x for x in prior.load()["payload"]["cases"]}
    old=legacy.read(diagnosis.E_RUN/"clean/summary.json")["rows"]
    rows.extend(("stage9e_nominal",conf[row["case"]],row["controller"],method,prior.CLEAN,0,row)
                for row in old if row["controller"] in protocol.CORE and row["stratum"] in ("tracking","disturbance"))
    delayed=legacy.read(diagnosis.E_RUN/"paired/summary.json")["rows"]
    rows.extend(("stage9e_delay",conf[row["case"]],row["controller"],method,protocol.OLD_DELAY,0,row)
                for row in delayed if row["setting"]=="delay_10ms")
    return rows


def task_key(job):
    group,r,c,m,setting,seed,_=job
    return group,r["profile"]["name"],c,m,setting["name"],seed


def row_key(row):
    return tuple(row[k] for k in ("scope","case","controller","method","setting","noise_seed"))


def series(raw):
    n=len(raw["controls"])
    measured=np.array([q["measurement"][3] for q in raw["controls"]])
    true=np.array([q["observation"][3] for q in raw["controls"]])
    at_source=true[[q["source_tick"] for q in raw["controls"]]]
    estimated=np.array([q["recovery"].get("velocity_estimation",{}).get("input_velocity_m_s",q["measurement"][3])
                       for q in raw["controls"]])
    if not (len(estimated)==len(measured)==n):
        raise ValueError("Missing estimation ticks")
    return true,at_source,measured,estimated


def check_estimate(raw,method):
    a=estimator.VelocityEstimate(estimator.CANDIDATES[method]).alpha
    accumulator=None
    clock=ReferenceBlend()
    for k,(command,state) in enumerate(zip(raw["controls"],raw["samples"][:-1],strict=True)):
        trace=command["recovery"].get("velocity_estimation")
        ref=Reference(**state["reference"])
        blend=clock.update(ref)
        if method=="R":
            if trace is not None:
                raise ValueError("Raw bypass no longer exactly passes the original observation")
            continue
        obs=np.asarray(command["measurement"],dtype=np.float32)
        v=float(obs[3])
        accumulator=v if accumulator is None else a*v+(1.-a)*accumulator
        obs[3]=accumulator
        feat=feature_vector(obs,ref,blend)
        if (trace is None or trace["state_m_s"]!=accumulator
                or trace["input_velocity_m_s"]!=float(obs[3])
                or trace["actual_observation"]!=obs.tolist()
                or trace["feature_projection"]!=feat.tolist()):
            raise ValueError(f"Corrupted or inconsistent estimator state at tick {k}")


def reversal_delays(raw,true,meas,estimated):
    def crossing(v,k,sign):
        active=sign*v[k:]>=.005
        contiguous=np.flatnonzero(active[:-2]&active[1:-1]&active[2:])
        return k+int(contiguous[0]) if len(contiguous) else None
    result=[]
    for tick,kind,target in raw["profile"]["commands"]:
        if tick>=len(true) or kind!="speed":
            continue
        ref=raw["samples"][tick]["reference"]
        if ref["vx_m_s"]*target>=0.:
            continue
        sign=np.sign(target)
        points=[crossing(v,tick,sign) for v in (true,meas,estimated)]
        t,y,z=points
        result.append({"command_tick":tick,"true_tick":t,"measured_tick":y,"estimated_tick":z,
                       "estimated_minus_true_ms":10.*(z-t) if t is not None and z is not None else None,
                       "estimated_minus_measured_ms":10.*(z-y) if y is not None and z is not None else None})
    return result


def estimate_metrics(raw,method):
    true,source,measured,est=series(raw)
    noise=measured-source
    alpha=estimator.VelocityEstimate(estimator.CANDIDATES[method]).alpha
    smoother=float(noise[0])
    replayed=[]
    for v in noise:
        smoother=alpha*v+(1.-alpha)*smoother
        replayed.append(smoother)
    d=est-true
    torque=np.asarray([c["left_nm"] for c in raw["controls"]])
    if len(torque)>1:
        torque_step=np.diff(torque)
        f=np.fft.rfftfreq(len(torque_step),d=.01)
        hf=np.fft.rfft(torque_step-np.mean(torque_step))
        weight=np.full(len(hf),2.)
        weight[0]=1.
        if len(torque_step)%2==0:
            weight[-1]=1.
        high=float(np.sqrt(sum(weight[f>=10.]*abs(hf[f>=10.])**2))/len(torque_step))
    else:
        high=0.
    states=raw["samples"][:-1]
    ramp=np.asarray([s["reference"]["ax_m_s2"]!=0. for s in states])
    brake=np.asarray([s["reference"]["vx_m_s"]*s["reference"]["ax_m_s2"]<0. for s in states])
    return {"measurement_error_to_live_rms_mm_s":1000.*phys.rms(measured-true),
            "noise_to_source_truth_rms_mm_s":1000.*phys.rms(noise),
            "filtered_noise_only_rms_mm_s":1000.*phys.rms(replayed),
            "estimated_live_rms_mm_s":1000.*phys.rms(d),
            "estimated_source_rms_mm_s":1000.*phys.rms(est-source),
            "estimated_live_mae_mm_s":1000.*float(np.mean(abs(d))),
            "estimated_live_bias_mm_s":1000.*float(np.mean(d)),
            "max_estimation_error_mm_s":1000.*float(max(abs(d))),
            "motion_ramp_rmse_mm_s":1000.*phys.rms(d[ramp]) if ramp.any() else None,
            "brake_ramp_rmse_mm_s":1000.*phys.rms(d[brake]) if brake.any() else None,
            "motion_ramp_error_peak_mm_s":1000.*float(max(abs(d[ramp]))) if ramp.any() else None,
            "first_error_mm_s":1000.*float(d[0]),
            "estimator_reversal_delays":reversal_delays(raw,true,measured,est),
            "high_freq_torque_step_rms_nm":high,
            "pitch_rms_deg":phys.rms([s["pitch_deg"] for s in raw["samples"]])}


def trial(args):
    spec,out,checks=args
    phase,record,label,method,setting,seed,old=spec
    name=record["profile"]["name"]
    folder=out/phase/method/setting["name"]/str(seed)/label
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{name}.json.gz"
    make=estimator.wrap(simulation.factory(label,checks),method)
    raw=simulation.simulator(record,label,make,setting,seed)
    raw["stage9f"]={"scope":phase,"method":method,"tau_ms":estimator.CANDIDATES[method]}
    replay.save(path,raw)
    score=simulation.assess(raw,record)
    check_estimate(raw,method)
    if score["reactivated"] or score["correction_peak_nm"]>.40:
        raise ValueError("Original recovery state or correction bound changed")
    score.update(estimate_metrics(raw,method))
    exact=None
    previous_metrics=None
    if old is not None:
        old_trace=Path(old["trace"])
        if phys.sha256_file(old_trace)!=old["sha256"]:
            raise ValueError("Preservation source trace hash changed")
        original=archive(old_trace)
        if raw["stage9e"]!=original["stage9e"]:
            raise ValueError("Historical perturbation or model identity changed")
        previous_metrics=old["metrics"]
        if method=="R":
            exact=diagnosis.exact(original,raw)
            if not exact or previous_metrics["passed"]!=score["passed"]:
                raise ValueError("Raw bypass failed exact Stage 9E parity")
    return {"scope":phase,"case":name,"controller":label,"method":method,"setting":setting["name"],
            "noise_seed":seed,"side":record["profile"].get("side"),
            "stratum":record["profile"].get("stratum","historical"),"metrics":score,
            "trace":str(path),"sha256":phys.sha256_file(path),"tape":raw["stage9e"]["noise_tape_sha256"],
            "archived_sha256":old["sha256"] if old else None,"archived_metrics":previous_metrics,"exact":exact}


def new_fault(r,b):
    return (r["invalid_evidence"]>0 or not r["survived"] and b["survived"]
            or r["saturation_steps"]>b["saturation_steps"]
            or r["unload_cycles"]>b["unload_cycles"]
            or r["torso_contact"] and not b["torso_contact"] or r["leg_contact"] and not b["leg_contact"]
            or r["pitch_peak_deg"]>5.>=b["pitch_peak_deg"]
            or min(r["min_left_n"],r["min_right_n"])<25.<=min(b["min_left_n"],b["min_right_n"]))


def matches(rows):
    raw={row_key(r)[:3]+row_key(r)[4:]:r for r in rows if r["method"]=="R"}
    return [(r,raw[row_key(r)[:3]+row_key(r)[4:]]) for r in rows if r["method"]!="R"]


def difference(r,b):
    return int(r["metrics"]["passed"])-int(b["metrics"]["passed"])


def falling_pairs(pairs):
    return [(r,b) for r,b in pairs if difference(r,b)<0 or new_fault(r["metrics"],b["metrics"])]


def new_speed_pass(m):
    return bool(m["holds"] and m["holds"][0].get("speed_settle_after_hold_s") is not None
                and m["holds"][0]["speed_settle_after_hold_s"]<=phys.ACCEPTANCE["speed_settle_s_after_hold"])


def select(rows):
    reports={}
    rank=[]
    for name in ("E5","E10","E20"):
        pairs=[(r,b) for r,b in matches(rows) if r["method"]==name]
        noise=[(r,b) for r,b in pairs if r["scope"]=="development" and r["setting"] in NOISE]
        delay=[(r,b) for r,b in pairs if r["setting"]=="delay_10ms"]
        clean=[(r,b) for r,b in pairs if r["setting"]=="clean"]
        instant=[(r,b) for r,b in pairs if r["setting"]!="delay_10ms"]
        diffs={l:sum(difference(r,b) for r,b in noise if r["controller"]==l) for l in protocol.CORE}
        old_gains=sum(difference(r,b) for r,b in pairs if r["scope"]=="known_noise")
        sides=sorted({r["side"] for r,b in noise if r["controller"] in MODELS and difference(r,b)>0
                      and r["stratum"] in ("hold","threshold","departure")})
        clean_losses=len(falling_pairs(clean))
        delay_losses=len(falling_pairs(delay))
        faults=sum(new_fault(r["metrics"],b["metrics"]) for r,b in instant)
        speed_gains=sum(int(new_speed_pass(r["metrics"]))-int(new_speed_pass(b["metrics"])) for r,b in noise)
        rms=float(np.mean([r["metrics"]["rms_torque_step_nm"] for r,_ in noise]))
        qualified=(not faults and not clean_losses and len(sides)==2 and
                   sum(diffs[l]>=protocol.SELECTION["dev_min_net_gains"] for l in MODELS)>=protocol.SELECTION["dev_min_neural_seeds"])
        reports[name]={"per_controller_noise_net_gains":diffs,"known_noise_net_gains":old_gains,"recovered_signs":sides,
                       "clean_losses":clean_losses,"delay_losses":delay_losses,"instantaneous_new_faults":faults,
                       "first_speed_band_improvements":speed_gains,"mean_torque_step_rms_nm":rms,"eligible":qualified}
        if qualified:
            bucket=round(rms/protocol.SELECTION["torque_tie_bucket_nm"])
            rank.append((delay_losses,-sum(diffs.values()),-speed_gains,bucket,estimator.CANDIDATES[name],name))
    return {"selected":min(rank)[-1] if rank else None,"development":reports}


def check_rows(jobs,rows):
    if list(map(task_key,jobs))!=list(map(row_key,rows)) or len({row_key(r) for r in rows})!=len(rows):
        raise ValueError("Frozen experiment inventory diverged")
    shared={}
    for r in rows:
        k=(r["case"],r["setting"],r["noise_seed"])
        if shared.setdefault(k,r["tape"])!=r["tape"]:
            raise ValueError("Unpaired noise tape")


def run_jobs(jobs,folder,checks):
    folder.mkdir()
    with ProcessPoolExecutor(6) as pool:
        rows=[]
        for r in pool.map(trial,[(job,folder,checks) for job in jobs],chunksize=1):
            rows.append(r)
            print(*row_key(r),r["metrics"]["passed"],flush=True)
    check_rows(jobs,rows)
    print("Verified",len(rows),"rows",flush=True)
    return rows


def verify_tests(run):
    items={"physics":"71 passed","rl":"258 passed"}
    for key,mark in items.items():
        if (run/f"{key}.exit").read_text().strip()!="0" or mark not in (run/f"{key}.log").read_text():
            raise ValueError("Regression proof is incomplete")
    if not (run/"independent_preflight_review.txt").read_text().startswith("PASS"):
        raise ValueError("Independent source review is missing")
    if not (run/"historical_audit.log").read_text().endswith("PASS\n"):
        raise ValueError("Historical evidence checksum is missing")
    d=legacy.read(run/"diagnosis/summary.json")
    if len(d["rows"])!=16 or any(not r["archive_exact"] for r in d["rows"]):
        raise ValueError("Exact root cause reconstruction is incomplete")


def seal_preflight(run,bundle):
    verify_tests(run)
    proof=legacy.read(run/"parity/summary.json")
    check_rows(historical("parity",None),proof["rows"])
    if proof["bundle"]!=bundle["sha256"] or not all(r["exact"] for r in proof["rows"]):
        raise ValueError("Exact true-state nominal gate failed")
    files=("parity/summary.json","diagnosis/summary.json","historical_audit.log","physics.log",
           "rl.log","independent_preflight_review.txt","stage9d_checkpoint_audit.json")
    return {"status":"GO","bundle":bundle["sha256"],"hashes":{p:phys.sha256_file(run/p) for p in files}}


def seal_selection(run,bundle):
    if legacy.read(run/"preflight.json")!=seal_preflight(run,bundle):
        raise ValueError("Released preflight changed")
    doc=legacy.read(run/"development/summary.json")
    check_rows(expected("development",bundle),doc["rows"])
    if doc["bundle"]!=bundle["sha256"]:
        raise ValueError("Development suite changed")
    result=select(doc["rows"])
    return {"preflight_sha256":phys.sha256_file(run/"preflight.json"),
            "development_sha256":phys.sha256_file(run/"development/summary.json"),
            "bundle":bundle["sha256"],**result}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("parity","release","development","selection","confirmation","preservation"))
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    phase,run=args.phase,args.run
    bundle=protocol.load()
    checks=previous.prior_checks(run if phase=="parity" else None)
    if phase=="release":
        phys.write_json(run/"preflight.json",seal_preflight(run,bundle))
        return
    if phase=="selection":
        choice=seal_selection(run,bundle)
        phys.write_json(run/"selection.json",choice)
        print(choice,flush=True)
        return
    if phase=="parity":
        jobs=historical("parity",None)
    elif phase=="development":
        if legacy.read(run/"preflight.json")!=seal_preflight(run,bundle):
            raise ValueError("Released preflight changed")
        jobs=expected(phase,bundle)
    else:
        choice=legacy.read(run/"selection.json")
        if choice!=seal_selection(run,bundle):
            raise ValueError("Frozen development choice changed")
        jobs=expected(phase,bundle,choice["selected"]) if phase=="confirmation" else historical(phase,choice["selected"])
    output=run/phase
    rows=run_jobs(jobs,output,checks)
    phys.write_json(output/"summary.json",{"bundle":bundle["sha256"],"rows":rows})


if __name__=="__main__":
    main()
