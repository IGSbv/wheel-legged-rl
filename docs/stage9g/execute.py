"""Execute frozen Stage 9G trials using the historical measurement and truth graders."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from controllers.reference_tracking import Reference
from docs.stage9c import replay
from docs.stage9d import evaluate
from docs.stage9e import execute as stage9e
from docs.stage9e import protocol as old_e
from docs.stage9e import simulation
from docs.stage9f import audit as previous_audit
from docs.stage9f import diagnosis
from docs.stage9f import protocol as old_f
from docs.stage9g import controller,historical,protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive

STUDENTS = tuple(c for c in old_e.CORE if c!="expert")


def diagnostic_jobs():
    known = [r for r in old_e.load()["payload"]["cases"] if r["profile"]["name"] in diagnosis.CASES]
    old = [r for r in old_f.load()["payload"]["confirmation"] if r["profile"]["name"].endswith("_02")
           and r["profile"]["stratum"] in ("hold","departure")]
    return [(r,diagnosis.VELOCITY,old_e.NOISE_SEEDS[0]) for r in known]+[
        (r,old_f.RULE[level],old_f.CONF_TAPES[0]) for r in old for level in old_f.RULE if level.startswith("velocity")]


def new_jobs(phase,bundle,methods):
    p = bundle["payload"]
    stage = "development" if phase=="governor" else phase
    jobs = []
    for r in p[stage]:
        steps = [(protocol.RULES["clean"],0)]
        if r["profile"]["noise_member"]:
            tapes = (protocol.DEV_TAPE,) if stage=="development" else protocol.CONF_TAPES
            steps += [({**protocol.RULES[level],"seeds":list(tapes)},seed)
                      for level in protocol.NOISE for seed in tapes]
        if r["profile"]["delay_member"]:
            steps.append((protocol.RULES["delay_10ms"],0))
        for rule,seed in steps:
            jobs.extend((phase,r,"expert",m,rule,seed,None,"measurement") for m in methods)
            if phase=="confirmation":
                jobs.extend((phase,r,label,"R",rule,seed,None,"measurement") for label in STUDENTS)
    if stage=="development":
        jobs.extend(("known",r,"expert",m,rule,seed,None,"measurement")
                    for r,rule,seed in diagnostic_jobs() for m in methods)
    return jobs


def old_jobs(phase,method):
    jobs = historical.inventories()
    return [(scope,r,label,method,rule,seed,row,native) for scope,r,label,rule,seed,row,native in jobs
            if phase=="historical" or label=="expert"]


def key(job):
    scope,r,label,m,rule,seed,_,_ = job
    return scope,r["profile"]["name"],label,m,rule["name"],seed


def row_key(row):
    return tuple(row[key] for key in ("scope","name","controller","method","setting","tape_seed"))


def measures(raw,metrics):
    controls = raw["controls"]
    samples = raw["samples"]
    x = np.array([s["x_m"]-s["reference"]["x_m"] for s in samples])
    v = np.array([s["vx_m_s"] for s in samples])
    target = np.array([c["recovery"].get("inward_speed_target_m_s",0.) for c in controls])
    shaft = np.array([c["left_nm"] for c in controls])
    speed_windows = []
    for hold in metrics["holds"]:
        if "hold_begin_s" not in hold:
            continue
        first,end = (round(hold[k]/phys.DT) for k in ("hold_begin_s","end_s"))
        score_tick = min(end,first+round(phys.ACCEPTANCE["speed_settle_s_after_hold"]/phys.DT))
        direction = np.sign(x[first])
        band = phys.ACCEPTANCE["settle_v_m_s"]
        actual = -direction*v[first:end+1]
        late = band-abs(v[score_tick:end+1])
        means = -direction*target[first:end]
        distance = abs(x[first])-phys.ACCEPTANCE["settle_x_m"]
        speed_windows.append({"scored_start_s":hold["hold_begin_s"],"end_s":hold["end_s"],
                              "initial_x_error_mm":1000.*x[first],
                              "required_distance_mm":1000.*max(0.,distance),
                              "distance_corrected_mm":1000.*direction*(x[first]-x[end]),
                              "mean_actual_inward_first_s_mm_s":1000.*float(np.mean(actual[:101])),
                              "max_actual_inward_mm_s":1000.*float(max(actual)),
                              "max_target_inward_mm_s":1000.*float(max(means,default=0.)),
                              "min_true_speed_margin_after_deadline_mm_s":1000.*float(min(late)),
                              "late_speed_excursions":int(np.count_nonzero(late<0.)),
                              "late_speed_violation_time_s":float(np.count_nonzero(late<0.))*phys.DT,
                              "speed_settle_s":hold["speed_settle_after_hold_s"],
                              "joint_settle_s":hold["settle_after_hold_s"]})
    return {"speed_windows":speed_windows,
            "rms_torque_step_nm":phys.rms(np.diff(shaft)),
            "peak_torque_step_nm":float(max(abs(np.diff(shaft)),default=0.)),
            "net_startup_recovery_mm":1000.*(abs(x[0])-abs(x[-1])),
            "total_x_path_mm":1000.*float(np.sum(abs(np.diff([s["x_m"] for s in samples])))),
            "pitch_rate_peak_rad_s":max(abs(c["observation"][1]) for c in controls)}


def verify_action(raw,label,method,make):
    if label!="expert":
        return
    actor = make(.09)
    for tick,(command,state) in enumerate(zip(raw["controls"],raw["samples"][:-1],strict=True)):
        source = command.get("measurement",command["observation"])
        result = actor.predict(np.asarray(source,dtype=np.float32),Reference(**state["reference"]))
        if (float(result[0])*8.!=command["left_nm"] or command["left_nm"]!=command["right_nm"]
                or abs(command["left_nm"])>8. or actor.telemetry!=command["recovery"]):
            raise ValueError(f"Action does not replay from causal measurements at {tick}")


def trial(args):
    job,folder,checks,model = args
    scope,record,label,method,rule,seed,prior,engine = job
    name = record["profile"]["name"]
    target = folder/scope/method/label/rule["name"]/str(seed)/f"{name}.json.gz"
    target.parent.mkdir(parents=True,exist_ok=True)
    make = controller.factory(method) if label=="expert" else simulation.factory(label,checks)
    native = engine=="native"
    raw = replay.simulate(record,make) if native else simulation.simulator(record,label,make,rule,seed)
    raw["stage9g"] = {"method":method,"label":label,"scope":scope}
    replay.save(target,raw)
    if not native and raw["stage9e"]["model"]!=model:
        raise ValueError(f"Compiled plant differs from frozen model: {target}")
    metrics = replay.score(raw,record) if native else simulation.assess(raw,record)
    previous_audit.replay_witness(raw)
    verify_action(raw,label,method,make)
    metrics.update(measures(raw,metrics))
    replay_exact = delta = None
    if prior is not None:
        archive_raw = historical.archived_trace(prior)
        baseline = prior["metrics"]
        if method=="R":
            replay_exact = historical.exact(raw,archive_raw,native)
            if not replay_exact or metrics["passed"]!=baseline["passed"]:
                raise ValueError(f"Historical exact replay or grade failed: {label} {name}")
        changed_actions = [a["left_nm"]!=b["left_nm"] for a,b in zip(raw["controls"],archive_raw["controls"],strict=True)]
        differences = [k["x_m"]-p["x_m"] for k,p in zip(raw["samples"],archive_raw["samples"],strict=True)]
        delta = {"changed_action_ticks":sum(changed_actions),"max_abs_x_trajectory_difference_m":max(map(abs,differences)),
                 "max_abs_torque_difference_nm":max(abs(a["left_nm"]-b["left_nm"]) for a,b in
                                                   zip(raw["controls"],archive_raw["controls"],strict=True)),
                 "baseline_passed":baseline["passed"],"baseline_reasons":baseline["reasons"]}
    if fault(metrics):
        raise ValueError(f"Unexpected physical fault. Preserved {target}")
    return {"scope":scope,"name":name,"controller":label,"method":method,"setting":rule["name"],"tape_seed":seed,
            "side":record["profile"].get("side"),"stratum":record["profile"].get("stratum"),
            "scored_startup":record["profile"].get("scored_startup",False),"metrics":metrics,
            "trace":str(target),"sha256":phys.sha256_file(target),"prior_sha256":prior["sha256"] if prior else None,
            "tape_sha256":raw.get("stage9e",{}).get("noise_tape_sha256"),"exact":replay_exact,"archive_delta":delta}


def fault(m):
    return (not m["survived"] or m["invalid_evidence"] or m["saturation_steps"] or m["unload_cycles"]
            or m["torso_contact"] or m["leg_contact"])


def check_rows(jobs,rows):
    if list(map(key,jobs))!=list(map(row_key,rows)) or len({row_key(r) for r in rows})!=len(rows):
        raise ValueError("Frozen trial inventory differs")
    hashes = {}
    for r in rows:
        key_ = (r["name"],r["setting"],r["tape_seed"])
        if r["tape_sha256"] is not None and hashes.setdefault(key_,r["tape_sha256"])!=r["tape_sha256"]:
            raise ValueError("Noise tape is unpaired")


def run(jobs,out,checks,model):
    out.mkdir()
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for start in range(0,len(jobs),24):
            batch = [(j,out,checks,model) for j in jobs[start:start+24]]
            for r in pool.map(trial,batch,chunksize=1):
                rows.append(r)
                print(*row_key(r),r["metrics"]["passed"],flush=True)
    check_rows(jobs,rows)
    return rows


def pairs(base,treat,phase):
    index = {row_key(r)[:3]+row_key(r)[4:]:r for r in base if r["method"]=="R" and r["controller"]=="expert"}
    return [(r,index[row_key(r)[:3]+row_key(r)[4:]]) for r in treat if r["controller"]=="expert" and r["scope"]==phase]


def compare(matched, phase):
    rule = protocol.SELECTION
    no_loss = all(r["metrics"]["passed"] or not b["metrics"]["passed"] for r,b in matched)
    recovery = [(r,b) for r,b in matched if r["scored_startup"]]
    noisy = [(r,b) for r,b in recovery if r["setting"] in protocol.NOISE]
    gains = Counter(r["side"] for r,b in noisy if r["metrics"]["passed"] and not b["metrics"]["passed"])
    losses = sum(not r["metrics"]["passed"] and b["metrics"]["passed"] for r,b in matched)
    late_delta = sum(sum(h["late_speed_excursions"] for h in b["metrics"]["speed_windows"])
                     -sum(h["late_speed_excursions"] for h in r["metrics"]["speed_windows"]) for r,b in noisy)
    position_misses = sum("hold_settle" in r["metrics"]["reasons"] for r,_ in recovery)
    margins = max_margins(matched)
    physical = (margins["pitch_peak_increase_deg"]<=rule["pitch_delta_cap_deg"]
                and margins["torque_peak_increase_nm"]<=rule["torque_peak_delta_cap_nm"]
                and margins["minimum_load_drop_n"]<=rule["load_drop_cap_n"])
    threshold = rule["min_development_net_gains" if phase in ("development","governor") else "confirmation_min_net_gains"]
    valid = bool(no_loss and physical and len(gains)==2 and not position_misses)
    total = sum(gains.values())
    return {"matched":len(matched),"noisy_recovery_pairs":len(noisy),"strict_gains_by_sign":dict(gains),
            "strict_losses":losses,"net_strict_gains":total-losses,"late_speed_excursions_saved":late_delta,
            "joint_settle_misses":position_misses,"physical_margin_limits_pass":physical,"margin_deltas":margins,
            "eligible":valid and total>=threshold,"partial":valid and 0<total<threshold}


def max_margins(p):
    diffs = [
        (r["metrics"]["pitch_peak_deg"]-b["metrics"]["pitch_peak_deg"],
         r["metrics"]["torque_peak_nm"]-b["metrics"]["torque_peak_nm"],
         min(b["metrics"]["min_left_n"],b["metrics"]["min_right_n"])-
         min(r["metrics"]["min_left_n"],r["metrics"]["min_right_n"])) for r,b in p]
    return {label:max(0.,max((x[i] for x in diffs),default=0.)) for i,label in
            enumerate(("pitch_peak_increase_deg","torque_peak_increase_nm","minimum_load_drop_n"))}


def save_phase(root,phase,bundle,rows):
    path = root/phase/"summary.json"
    phys.write_json(path,{"protocol_sha256":bundle["sha256"],"rows":rows})
    with (path.parent/"summary.sha256").open("x") as out:
        out.write(phys.sha256_file(path)+"\n")


def read_phase(run,phase,bundle,jobs):
    path = run/phase/"summary.json"
    if (path.parent/"summary.sha256").read_text().strip()!=phys.sha256_file(path):
        raise ValueError("Prior phase ledger digest differs")
    obj = legacy.read(path)
    if obj["protocol_sha256"]!=bundle["sha256"]:
        raise ValueError("Prior phase fingerprint differs")
    check_rows(jobs,obj["rows"])
    return obj["rows"]


def screen(run,bundle,phase):
    base = read_phase(run,"development",bundle,new_jobs("development",bundle,protocol.SELECTION["analysis_methods"]))
    rows = base if phase=="development" else read_phase(run,phase,bundle,new_jobs(phase,bundle,("G",)))
    arms = ("V65","V75","V85") if phase=="development" else ("G",)
    if phase=="governor":
        base = [dict(r,scope="governor") if r["scope"]=="development" else r for r in base]
    results = {m:compare(pairs(base,[r for r in rows if r["method"]==m],phase),phase) for m in arms}
    eligible = [m for m,x in results.items() if x["eligible"]]
    def rank(m):
        x = results[m]
        return (x["net_strict_gains"],min(x["strict_gains_by_sign"].values()),
                x["late_speed_excursions_saved"],controller.METHODS[m] or 0.)
    return {"arms":results,"selected":max(eligible,key=rank,default=None),
            "run_governor":phase=="development" and not eligible
                and any(x["joint_settle_misses"] for x in results.values())
                and any(x["net_strict_gains"]>0 for x in results.values()),
            "protocol_sha256":bundle["sha256"],
            "development_sha256":phys.sha256_file(run/"development"/"summary.json")}


def check_preflight(root,bundle):
    checks = {}
    for name in ("physics","rl"):
        data = (root/f"{name}.log").read_text()
        if (root/f"{name}.exit").read_text().strip()!="0" or " failed" in data or " passed" not in data:
            raise ValueError(f"{name} preflight suite incomplete")
        checks[name] = phys.sha256_file(root/f"{name}.log")
    for filename in ("stage9f_audit.log","root_cause.json","preflight_review.md","stage9d_checkpoint_audit.json"):
        checks[filename] = phys.sha256_file(root/filename)
    if not (root/"preflight_review.md").read_text().startswith("PASS"):
        raise ValueError("Independent controller and protocol preflight is incomplete")
    return {"protocol_sha256":bundle["sha256"],"preflight_sha256":checks}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("historical","development","pick","governor","preservation","confirmation"))
    p.add_argument("run",type=Path)
    a = p.parse_args()
    phase,root = a.phase,a.run
    b = protocol.load()
    if phase=="historical":
        checks = stage9e.prior_checks(root)
        jobs = old_jobs(phase,"R")
    else:
        preflight = check_preflight(root,b)
        checks = stage9e.prior_checks(None)
        if phase=="development":
            phys.write_json(root/"preflight.json",preflight)
            jobs = new_jobs(phase,b,protocol.SELECTION["analysis_methods"])
        else:
            if legacy.read(root/"preflight.json")!=preflight:
                raise ValueError("Released preflight changed")
            first = screen(root,b,"development")
            if phase=="governor":
                if not first["run_governor"]:
                    raise ValueError("No warrant for governor trials")
                jobs = new_jobs(phase,b,("G",))
            elif phase=="pick":
                second = screen(root,b,"governor") if first["run_governor"] else None
                spec = {"fixed":first,"governor":second,"selected":(second or first)["selected"]}
                phys.write_json(root/"nomination.json",spec)
                print(spec,flush=True)
                return
            else:
                spec = legacy.read(root/"nomination.json")
                second = screen(root,b,"governor") if first["run_governor"] else None
                if spec!={"fixed":first,"governor":second,"selected":(second or first)["selected"]}:
                    raise ValueError("Candidate nomination no longer matches development evidence")
                candidate = spec["selected"]
                if phase=="preservation":
                    jobs = old_jobs(phase,candidate) if candidate is not None else []
                else:
                    old = read_phase(root,"historical",b,old_jobs("historical","R"))
                    if not all(r["exact"] for r in old):
                        raise ValueError("Historical parity gate not met")
                    retained_jobs = old_jobs("preservation",candidate) if candidate is not None else []
                    retained = read_phase(root,"preservation",b,retained_jobs)
                    if any(r["archive_delta"]["baseline_passed"] and not r["metrics"]["passed"] for r in retained):
                        raise ValueError("Candidate historical preservation gate not met")
                    jobs = new_jobs(phase,b,("R",candidate) if candidate is not None else ("R",))
    rows = run(jobs,root/phase,checks,b["payload"]["model"])
    save_phase(root,phase,b,rows)
    print(phase,len(rows),"authenticated trials",flush=True)


if __name__=="__main__":
    main()
