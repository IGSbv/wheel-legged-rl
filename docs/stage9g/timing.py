"""Measure same-input classical controller timings with the Stage 9E clock."""

import argparse
from multiprocessing import Event, Process, Queue
import os
from pathlib import Path

import numpy as np

from controllers.reference_tracking import Reference
from docs.stage9e import timing as bench
from docs.stage9g import controller,execute,protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive


def time_one(method, corpus, samples, warm):
    factory = controller.factory(method)
    expected = []
    for inputs in corpus:
        reference = factory(.09)
        expected.append([float(reference.predict(o,r)[0]) for o,r,_ in inputs])
    if method=="R" and any(y*8.!=tau for inputs,array in zip(corpus,expected,strict=True)
                          for (_,_,tau),y in zip(inputs,array,strict=True)):
        raise ValueError("Timing inputs do not exactly reproduce archived original actions")
    arr = np.empty((samples,2),dtype=np.int64)
    i = 0
    while i<samples+warm:
        for seq,actions in zip(corpus,expected,strict=True):
            actor = factory(.09)
            for (observation,reference,_),expected_action in zip(seq,actions,strict=True):
                result,wall,process = bench.measure(lambda:actor.predict(observation,reference))
                if float(result[0])!=expected_action:
                    raise ValueError("Timed action changed from deterministic replay")
                if i>=warm:
                    arr[i-warm] = wall,process
                i+=1
                if i==samples+warm:
                    return arr


def run(root,mode):
    bundle = protocol.load()
    selected = legacy.read(root/"nomination.json")["selected"]
    development = execute.read_phase(root,"development",bundle,
                                     execute.new_jobs("development",bundle,protocol.SELECTION["analysis_methods"]))
    source = [row for row in development if row["scope"]=="known" and row["method"]=="R"
              and row["setting"]=="noise_velocity"]
    corpus = []
    for row in source:
        path = Path(row["trace"])
        if phys.sha256_file(path)!=row["sha256"]:
            raise ValueError("Timing corpus changed")
        raw = archive(path)
        corpus.append([(np.asarray(c["measurement"],dtype=np.float32),Reference(**s["reference"]),c["left_nm"])
                       for c,s in zip(raw["controls"],raw["samples"][:-1],strict=True)])
    if len(corpus)!=2:
        raise ValueError("Both signed known trials are necessary")
    aff = sorted(os.sched_getaffinity(0))
    pin = aff[0]
    os.sched_setaffinity(0,{pin})
    protocol.prior.stage9b.configure(0)
    before = bench.resources()
    stop,ready = Event(),Queue()
    workers = []
    result = {}
    folder = root/f"timing_{mode}"
    folder.mkdir()
    try:
        for _ in range(2 if mode=="load" else 0):
            proc = Process(target=bench.cpu_load,args=(stop,ready,pin))
            proc.start()
            workers.append(proc)
        competitors = [ready.get(timeout=10) for _ in workers]
        n,w = (protocol.SELECTION[k] for k in ("timing_calls_per_method","timing_warmup"))
        for method in ("R",selected or "V65"):
            arr = time_one(method,corpus,n,w)
            file = folder/f"{method}.npz"
            with file.open("xb") as f:
                np.savez_compressed(f,call_ns=arr)
            result[method] = {"path":str(file),"sha256":phys.sha256_file(file),"summary_us":bench.series(arr)}
        after = bench.resources()
    finally:
        stop.set()
        for worker in workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()
                worker.join()
    phys.write_json(folder/"summary.json",
                    {"selected":selected,"cpu":pin,"before":before,"after":after,"mode":mode,"warmup":w,
                     "workers":competitors,"results":result,"corpus_sha256":[row["sha256"] for row in source]})
    print(mode,{m:r["summary_us"]["wall"] for m,r in result.items()},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("serial","load"))
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    run(args.run,args.mode)
