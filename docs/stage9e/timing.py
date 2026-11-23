"""Sample exact scalar inference and simulation timing under serial and CPU load."""

import argparse
from multiprocessing import Process, Event, Queue
import os
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import torch

from controllers.reference_tracking import LongitudinalReference, Reference
from docs.stage9d import evaluate as stage9d_eval
from docs.stage9e import execute, protocol, simulation
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive

PHASES=("network","full","simulation")
STATS=("wall","cpu")


def cpu_load(stop,ready,target):
    if target is not None:
        os.sched_setaffinity(0,{target})
    mask=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else []
    ready.put({"pid":os.getpid(),"affinity":mask})
    value=23477
    while not stop.is_set():
        for _ in range(100000):
            value=(1664525*value+1013904223)&0xffffffff


def resources():
    stat=Path("/proc/self/status").read_text().splitlines()
    hard=Path("/sys/fs/cgroup/cpu.max")
    model=next((r.split(":",1)[1].strip() for r in Path("/proc/cpuinfo").read_text().splitlines()
                if r.startswith("model name")),"unknown")
    return {"loadavg":Path("/proc/loadavg").read_text().strip(),"cpu":model,"cpu_quota":hard.read_text().strip()
            if hard.exists() else None,
            "memory":[r for r in stat if r.startswith(("VmRSS:","VmHWM:"))],
            "affinity":sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else [],
            "torch_threads":torch.get_num_threads(),"torch_interop_threads":torch.get_num_interop_threads(),
            "blas":{k:os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}}


def measure(func):
    cpu=process_time_ns()
    start=perf_counter_ns()
    value=func()
    return value,perf_counter_ns()-start,process_time_ns()-cpu


def prepare(label):
    doc=legacy.read(protocol.D_RUN/"evaluation/summary.json")
    rows=[r for r in doc["rows"] if r["label"]==label and r["group"]=="known_holds"]
    if len(rows)!=2:
        raise ValueError("Timing corpus lacks both diagnostic signs")
    corpus=[]
    for row in rows:
        p=Path(row["trace"])
        if phys.sha256_file(p)!=row["sha256"]:
            raise ValueError("Timing observation trace digest changed")
        raw=archive(p)
        ready=[]
        for sample,c in zip(raw["samples"][:-1],raw["controls"],strict=True):
            obs=np.asarray(c["observation"],dtype=np.float32)
            ref=Reference(**sample["reference"])
            six=np.asarray(c["student_features"],dtype=np.float32)
            b=c["recovery"]["hold_blend"]
            x=torch.from_numpy(np.r_[six,np.float32(b)])
            ready.append((obs,ref,six,b,x,c["action"]))
        corpus.append((raw,ready,row["sha256"]))
    return corpus


@torch.inference_mode()
def network_call(learner,six,b,x):
    base,_=learner.backbone.command(six)
    if b>0.:
        d=float(np.clip(float(learner.model.requested(x)),-.40,.40))
        return np.asarray([np.clip((float(base[0])*8.+d)/8.,-1.,1.)],dtype=np.float32)
    return base


def rolled_calls(label,check,corpus,mode,n,warm):
    out=np.empty((n,2),dtype=np.int64)
    active=np.zeros(n,dtype=np.bool_)
    index=0
    began=perf_counter_ns()
    warm_ns=None
    while index<n+warm:
        for raw,ready,_ in corpus:
            predictor=simulation.factory(label,check)(.09)
            if mode=="simulation":
                p=raw["profile"]
                env=WheelLeggedBalanceEnv(EnvConfig(max_episode_steps=p["steps"]))
                protocol.initialize(env,p,raw["seed"],raw["initial"])
                plan=LongitudinalReference(p["initial_reference_x_m"])
                commands={c[0]:c for c in p["commands"]}
            for tick,(obs,ref,six,b,x,action) in enumerate(ready):
                if index==warm:
                    warm_ns=perf_counter_ns()-began
                if mode=="network":
                    fn=lambda:network_call(predictor,six,b,x)
                elif mode=="full":
                    fn=lambda:predictor.predict(obs,ref)
                else:
                    def fn():
                        if tick in commands:
                            phys.apply_command(plan,commands[tick])
                        result=predictor.predict(env._get_obs(),plan.sample)
                        env.step(result)
                        plan.advance()
                        return result
                result,wall,cpu=measure(fn)
                if float(result[0])!=action:
                    raise ValueError(f"Timing changed exact scalar action: {label}/{mode}/{tick}")
                if index>=warm:
                    out[index-warm]=wall,cpu
                    active[index-warm]=b>0.
                index+=1
                if index==n+warm:
                    return out,active,warm_ns


def cold(label,checks,corpus,n):
    local=np.empty((n,4,2),dtype=np.int64)
    for i in range(n):
        _,ready,_=corpus[i%len(corpus)]
        net,wall,cpu=measure(lambda:simulation.factory(label,checks)(.09))
        local[i,0]=wall,cpu
        for j,(obs,ref,_,_,_,action) in enumerate(ready[:3]):
            actual,wall,cpu=measure(lambda:net.predict(obs,ref))
            if float(actual[0])!=action:
                raise ValueError("Cold construction did not reproduce archived action")
            local[i,j+1]=wall,cpu
    return local


def series(values):
    return {key:simulation.timing_stats(values[:,i]/1000.) for i,key in enumerate(STATS)}


def benchmark(out,mode,bundle,checks):
    cfg=bundle["payload"]["contract"]["timing"]
    out.mkdir()
    available=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else []
    target=available[0] if available else None
    if target is not None:
        os.sched_setaffinity(0,{target})
    protocol.stage9b.configure(0)
    start=resources()
    stop, ready=Event(),Queue()
    workers=[]
    try:
        if mode=="load":
            for _ in range(cfg["load_workers"]):
                proc=Process(target=cpu_load,args=(stop,ready,target))
                proc.start()
                workers.append(proc)
        bound=[ready.get(timeout=10.) for _ in workers]
        during=resources()
        rows=[]
        for seed in stage9d_eval.protocol.SEEDS:
            label=f"student_{seed}"
            corpus=prepare(label)
            # Publish the first use of the actor separately from repeated
            # constructed instances. Array column 0 is setup, not inference.
            first=cold(label,checks,corpus,1)
            cold_values=cold(label,checks,corpus,cfg["cold_instances"])
            stats={}
            arrays={"first_ns":first,"cold_ns":cold_values}
            for phase in PHASES:
                values,active,warmup=rolled_calls(label,checks,corpus,phase,cfg["measured_calls"],cfg["warmup_calls"])
                arrays[f"{phase}_ns"]=values
                arrays[f"{phase}_active"]=active
                stats[phase]={"summary_us":series(values),"active_measured":int(active.sum()),
                              "warmup_elapsed_ms":warmup/1e6}
            path=out/f"{label}.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream,**arrays)
            rows.append({"label":label,"trace_sha256":[c[2] for c in corpus],"mode":mode,
                         "first_process_actor_ns":first[0].tolist(),
                         "cold_us":{key:series(cold_values[:,i,:]) for i,key in
                                    enumerate(("construct","first_inactive","first_active","next_active"))},
                         "warm":stats,"path":str(path),"sha256":phys.sha256_file(path)})
            print(mode,label,stats["full"]["summary_us"]["wall"],flush=True)
        result={"mode":mode,"target_logical_cpu":target,"unrestricted_affinity":available,
                "before":start,"during":during,"after":resources(),"cpu_competitors":bound,
                "timing_protocol":cfg,"suite_sha256":bundle["sha256"],"rows":rows}
    finally:
        stop.set()
        for proc in workers:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
                proc.join()
    phys.write_json(out/"summary.json",result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("serial","load"))
    parser.add_argument("run",type=Path)
    a=parser.parse_args()
    bundle=protocol.load()
    if legacy.read(a.run/"release.json")!=execute.proof(a.run,bundle):
        raise ValueError("Timing release proof changed")
    benchmark(a.run/f"timing_{a.mode}",a.mode,bundle,execute.prior_checks(None))


if __name__=="__main__":
    main()
