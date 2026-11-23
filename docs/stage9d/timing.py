"""Measure archived baseline inference on saved causal observations without physics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np

from controllers.reference_tracking import Reference
from docs.stage9d import evaluate
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive


def benchmark(task):
    row, run, check = task
    p=Path(row["trace"])
    if phys.sha256_file(p)!=row["sha256"]:
        raise ValueError("Expected authenticated recorded controller")
    raw=archive(p)
    predictor=evaluate.factory(row["label"],check,run)(.09)
    elapsed, cpu = [], []
    for state,step in zip(raw["samples"][:-1],raw["controls"],strict=True):
        obs=np.asarray(step["observation"],dtype=np.float32)
        ref=Reference(**state["reference"])
        cpu_start=process_time_ns()
        start=perf_counter_ns()
        action=predictor.predict(obs,ref)
        elapsed.append(perf_counter_ns()-start)
        cpu.append(process_time_ns()-cpu_start)
        if float(action[0])*8. != step["left_nm"]:
            raise ValueError("Archived action differs during timing replay")
    def record(timing):
        times=np.asarray(timing)/1000.
        return {"median":float(np.median(times)),"p99":float(np.percentile(times,99)),
                "maximum":float(max(times)),"above_10ms":int(np.count_nonzero(times>10000.))}
    return {**{k:row[k] for k in ("label","group","name","sha256")},"cycles":len(elapsed),
            "inference_us":record(elapsed),"process_cpu_us":record(cpu)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    index=args.run/"evaluation/summary.json"
    doc=legacy.read(index)
    targeted=[row for row in doc["rows"] if row["metrics"]["predict_timing_us"] is None]
    with ProcessPoolExecutor(6) as pool:
        measured=list(pool.map(benchmark,[(row,args.run,None) for row in targeted],chunksize=2))
    phys.write_json(args.run/"archived_baseline_timing.json",
                    {"mode":"post-hoc predictor only, current-host wall time and no physics",
                     "summary_sha256":phys.sha256_file(index),"rows":measured})
    check=evaluate.checks_train(args.run,evaluate.protocol.load())
    sample=[row for row in doc["rows"] if row["label"] in evaluate.MODELS and row["group"]=="known_holds"]
    serial=[benchmark((row,args.run,check[int(row["label"][-2:])])) for row in sample]
    phys.write_json(args.run/"serial_student_timing.json",
                   {"mode":"one serial predictor on saved causal inputs, no physics",
                    "summary_sha256":phys.sha256_file(index),"rows":serial})
    print("Supplemented",len(measured),"archived per-case runtimes and",len(serial),"serial student timings",flush=True)


if __name__=="__main__":
    main()
