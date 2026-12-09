"""Regrade the saved Stage 9G truth traces and authenticate the release comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from docs.stage9c import replay
from docs.stage9e import simulation
from docs.stage9f.audit import replay_witness
from docs.stage9g import controller, execute, historical, long_hold_preservation, protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive


def regrade(pair):
    row,job,model = pair
    scope,record,label,method,rule,seed,prior,engine = job
    path = Path(row["trace"])
    if phys.sha256_file(path)!=row["sha256"]:
        raise ValueError(f"Trace hash changed: {path}")
    raw = archive(path)
    if raw["stage9g"]!={"scope":scope,"label":label,"method":method}:
        raise ValueError("Archived experimental method differs")
    if engine=="measurement":
        if raw["stage9e"]!={"controller":label,"rule":rule,"noise_seed":seed,
                            "noise_tape_sha256":row["tape_sha256"],"model":model}:
            raise ValueError("Archived perturbation or plant differs")
        actual = simulation.assess(raw,record)
    else:
        actual = replay.score(raw,record)
    actual.update(execute.measures(raw,actual))
    if actual!=row["metrics"] or execute.fault(actual):
        raise ValueError(f"Archived physical grade differs: {path}")
    replay_witness(raw)
    execute.verify_action(raw,label,method,controller.factory(method) if label=="expert" else None)
    if prior:
        former = historical.archived_trace(prior)
        scope_exact = True
        if method=="R" and row.get("detailed_parity"):
            detailed = row["detailed_parity"]
            raw_path = Path(detailed["path"])
            if phys.sha256_file(raw_path)!=detailed["sha256"]:
                raise ValueError("Detailed archive replay hash differs")
            full = archive(raw_path)
            shared = {**full,"controls":[{**c,"substeps":[s[:9] for s in c["substeps"]]}
                                          for c in full["controls"]]}
            scope_exact = (all(full[k]==former[k] for k in ("initial","samples","controls","terminated","truncated","substep_columns"))
                           and historical.exact(raw,shared,True))
        elif method=="R":
            scope_exact = historical.exact(raw,former,engine=="native")
        if row["prior_sha256"]!=prior["sha256"] or not scope_exact:
            raise ValueError("Historical identity pairing differs")
    first = actual["speed_windows"][0] if actual["speed_windows"] else None
    x_position_settle = None
    if first:
        a,z = (round(first[k]/phys.DT) for k in ("scored_start_s","end_s"))
        e = [s["x_m"]-s["reference"]["x_m"] for s in raw["samples"][a:z+1]]
        outside = np.flatnonzero(abs(np.asarray(e))>phys.ACCEPTANCE["settle_x_m"])
        idx = int(outside[-1]+1) if len(outside) else 0
        if (z-a-idx)*phys.DT+1e-12>=phys.ACCEPTANCE["settle_dwell_s"]:
            x_position_settle = idx*phys.DT
    return len(raw["controls"]),{"trace":str(path),"position_only_settle_s":x_position_settle}


def jobs(phase,bundle,choice):
    if phase=="historical":
        return execute.old_jobs(phase,"R")
    if phase=="preservation":
        return [] if choice is None else execute.old_jobs(phase,choice)
    if phase=="development":
        return execute.new_jobs(phase,bundle,protocol.SELECTION["analysis_methods"])
    if phase=="long_hold":
        return [("stage9c_long_hold",r,"expert",m,protocol.RULES["clean"],0,p,"native")
                for r,p in long_hold_preservation.cases() for m in ("R",choice)]
    if phase=="baseline_confirmation":
        return execute.new_jobs("confirmation",bundle,("R",))
    if phase=="governor":
        return execute.new_jobs(phase,bundle,("G",))
    return execute.new_jobs(phase,bundle,("R",choice) if choice else ("R",))


def run(root,phases):
    bundle = protocol.load()
    nomination = legacy.read(root/"nomination.json")
    choice = nomination["selected"]
    checks = {}
    positions = []
    for phase in phases:
        tasks = jobs(phase,bundle,choice)
        rows = execute.read_phase(root,phase,bundle,tasks)
        with ProcessPoolExecutor(6) as pool:
            pairs = [(r,j,bundle["payload"]["model"]) for r,j in zip(rows,tasks,strict=True)]
            results = list(pool.map(regrade,pairs,chunksize=2))
        ticks = sum(n for n,_ in results)
        positions.extend(p for _,p in results)
        checks[phase] = {"trials":len(rows),"ticks":ticks,"substeps":5*ticks,
                         "ledger_sha256":phys.sha256_file(root/phase/"summary.json")}
        print(phase, checks[phase],flush=True)
    phys.write_json(root/"truth_regrade.json",{"phases":checks,"position_only_first_hold":positions,
                                             "protocol_sha256":bundle["sha256"]})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("phases",nargs="+")
    a = p.parse_args()
    run(a.run,a.phases)


if __name__=="__main__":
    main()
