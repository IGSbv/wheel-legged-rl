"""Time causal estimation separately from the full unchanged policy path."""

import argparse
from multiprocessing import Event, Process, Queue
import os
from pathlib import Path

import numpy as np

from controllers.reference_tracking import Reference
from docs.stage9e import execute as previous
from docs.stage9e import simulation, timing as bench
from docs.stage9f import execute, estimator, protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive


def inputs(run,label):
    doc=legacy.read(run/"diagnosis/summary.json")
    records=[]
    for row in doc["rows"]:
        if row["controller"]!=label or row["condition"]!="noise_velocity":
            continue
        p=Path(row["trace"])
        if phys.sha256_file(p)!=row["sha256"]:
            raise ValueError("Archived timing input changed")
        raw=archive(p)
        corpus=[(np.asarray(c["measurement"],dtype=np.float32),Reference(**s["reference"]),c["left_nm"])
                for c,s in zip(raw["controls"],raw["samples"][:-1],strict=True)]
        records.append((corpus,row["sha256"]))
    if len(records)!=2:
        raise ValueError("Signed timing inputs are incomplete")
    return records


def time_policy(make,method,corpus,n,warm):
    selected=np.empty((n,2),dtype=np.int64)
    reference_maker=estimator.wrap(make,method)
    prepared=[]
    for rows,_ in corpus:
        shadow=reference_maker(.09)
        trial=[]
        for o,r,nm in rows:
            v=shadow.predict(o,r)
            if method=="R" and float(v[0])*8.!=nm:
                raise ValueError("Raw timing does not reproduce archived action")
            trial.append(float(v[0]))
        prepared.append(trial)
    i=0
    while i<n+warm:
        for (rows,_),expected in zip(corpus,prepared,strict=True):
            actor=reference_maker(.09)
            for (o,r,_),wanted in zip(rows,expected,strict=True):
                action,wall,cpu=bench.measure(lambda:actor.predict(o,r))
                if float(action[0])!=wanted:
                    raise ValueError("Timed estimator produced a different action")
                if i>=warm:
                    selected[i-warm]=wall,cpu
                i+=1
                if i==n+warm:
                    return selected


def time_estimator(method,corpus,n,warm):
    result=np.empty((n,2),dtype=np.int64)
    i=0
    while i<n+warm:
        for rows,_ in corpus:
            filt=estimator.VelocityEstimate(estimator.CANDIDATES[method])
            for o,_,_ in rows:
                _,wall,cpu=bench.measure(lambda:filt.update(o[3]))
                if i>=warm:
                    result[i-warm]=wall,cpu
                i+=1
                if i==n+warm:
                    return result


def run(work,mode):
    bundle=protocol.load()
    choice=legacy.read(work/"selection.json")
    if choice!=execute.seal_selection(work,bundle):
        raise ValueError("Timing cannot use a changed selection")
    checks=previous.prior_checks(None)
    primary=choice["selected"]
    tested=primary or "E5"
    p=work/f"timing_{mode}"
    p.mkdir()
    source_cpus=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else []
    pin=source_cpus[0] if source_cpus else None
    if pin is not None:
        os.sched_setaffinity(0,{pin})
    protocol.prior.stage9b.configure(0)
    context=bench.resources()
    stop,ready=Event(),Queue()
    jobs=[]
    n,warm=(protocol.SELECTION[k] for k in ("cpu_samples","cpu_warmup"))
    try:
        if mode=="load":
            for _ in range(2):
                worker=Process(target=bench.cpu_load,args=(stop,ready,pin))
                worker.start()
                jobs.append(worker)
        workers=[ready.get(timeout=10.) for _ in jobs]
        rows=[]
        for label in protocol.CORE:
            corpus=inputs(work,label)
            make=simulation.factory(label,checks)
            arrays={f"{m}_full_ns":time_policy(make,m,corpus,n,warm) for m in ("R",tested)}
            if label=="expert":
                arrays.update({f"{m}_estimator_ns":time_estimator(m,corpus,n,warm)
                               for m in ("E5","E10","E20")})
            path=p/f"{label}.npz"
            with path.open("xb") as target:
                np.savez_compressed(target,**arrays)
            row={"controller":label,"source_trace_sha256":[d for _,d in corpus],"path":str(path),
                 "sha256":phys.sha256_file(path),
                 "metrics_us":{name:bench.series(values) for name,values in arrays.items()}}
            rows.append(row)
            print(mode,label,"full wall",row["metrics_us"][f"{tested}_full_ns"]["wall"],flush=True)
        report={"mode":mode,"pinned_logical_cpu":pin,"cpu_competitors":workers,"before":context,
                "after":bench.resources(),"measured_samples":n,"warmup_samples":warm,
                "selected":primary,"timed_filter":tested,"evidence_only_if_unselected":primary is None,
                "selection_sha256":phys.sha256_file(work/"selection.json"),"rows":rows}
    finally:
        stop.set()
        for worker in jobs:
            worker.join(timeout=5.)
            if worker.is_alive():
                worker.terminate()
                worker.join()
    phys.write_json(p/"summary.json",report)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("serial","load"))
    ap.add_argument("run",type=Path)
    a=ap.parse_args()
    run(a.run,a.mode)
