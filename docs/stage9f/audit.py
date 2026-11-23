"""Read-only regrade for all frozen Stage 9F trajectory ledgers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from math import exp
from pathlib import Path

import numpy as np

from controllers.command_imitation import ReferenceBlend, feature_vector
from controllers.reference_tracking import Reference
from docs.stage9e import simulation
from rl.envs.wheel_legged_balance import WheelLeggedBalanceEnv
from docs.stage9f import execute,protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive


def replay_witness(raw):
    controls=raw["controls"]; samples=raw["samples"]
    sub=np.array([c["substeps"] for c in controls])
    assert sub.shape==(len(controls),5,9) and np.isfinite(sub).all()
    clock=sub[:,:,0]
    timestamps=np.array([s["sim_time_s"] for s in samples])
    np.testing.assert_array_equal(clock[:,-1],timestamps[1:])
    np.testing.assert_allclose(clock,timestamps[:-1,None]+.002*np.arange(1,6),rtol=0.,atol=1e-10)
    for a,s in ((1,"left"),(2,"right")):
        assert np.min(sub[:,:,a])>=0.
        np.testing.assert_array_equal(sub[:,:,a].min(axis=1),[c[f"min_{s}_n"] for c in controls])
        np.testing.assert_array_equal(sub[:,-1,a],[c[f"{s}_n"] for c in controls])
    for a,s in ((5,"left"),(6,"right")):
        np.testing.assert_array_equal(sub[:,:,a],np.repeat(np.array([c[f"{s}_nm"] for c in controls])[:,None],5,axis=1))
    for a,s in ((7,"torso_contact"),(8,"leg_contact")):
        np.testing.assert_array_equal(sub[:,:,a].any(axis=1),[c[s] for c in controls])
    pitch=np.maximum(abs(sub[:,:,3]).max(axis=1),abs(np.asarray([s["pitch_deg"] for s in samples[:-1]])))
    np.testing.assert_array_equal(pitch,[c["max_pitch_deg"] for c in controls])
    both=((sub[:,:,1]<=.001)&(sub[:,:,2]<=.001)).sum(axis=1)
    np.testing.assert_array_equal(both,[c["both_off_substeps"] for c in controls])


def audit_one(args, reconcile_reversal_field=False):
    row,task=args
    group,record,label,method,rule,seed,prior=task
    f=Path(row["trace"])
    if phys.sha256_file(f)!=row["sha256"]:
        raise ValueError("Trace artifact bytes changed")
    raw=archive(f)
    original=raw["stage9e"]
    if (any(raw[k]!=record[k] for k in ("initial","seed","profile")) or raw["frozen_initial"]!=record["initial"]
            or original["rule"]!=rule or original["noise_seed"]!=seed or original["controller"]!=label
            or raw["stage9f"]!={"scope":group,"method":method,"tau_ms":{"R":0,"E5":5,"E10":10,"E20":20}[method]}):
        raise ValueError("Wrong case, controller or estimator identity")
    if prior and row["archived_sha256"]!=prior["sha256"]:
        raise ValueError("Historical pairing differs")
    metrics=phys.tracking_metrics(raw)
    if reconcile_reversal_field:
        old=row["metrics"]
        estimates=execute.reversal_delays(raw,*[execute.series(raw)[i] for i in (0,2,3)])
        if old["reversals"]!=estimates or "estimator_reversal_delays" in old:
            raise ValueError("Archive does not contain the documented summary collision")
        row={**row,"metrics":{**old,"reversals":metrics["reversals"],"estimator_reversal_delays":estimates}}
    for k,val in metrics.items():
        if row["metrics"][k]!=val:
            raise ValueError(f"Saved grade does not reconcile: {k}")
    replay_witness(raw)
    controls=raw["controls"]
    n=len(controls)
    echo=[c["observation"] for c in controls]
    generator=np.random.Generator(np.random.PCG64(np.random.SeedSequence([record["seed"],seed])))
    noise=np.asarray(generator.standard_normal((record["profile"]["steps"],5))*np.asarray(rule["noise_sd"]),dtype="<f8")
    if simulation.fingerprint(noise)!=row["tape"] or original["noise_tape_sha256"]!=row["tape"]:
        raise ValueError("Wrong deterministic tape")
    tau=raw["stage9f"]["tau_ms"]
    alpha=1.-exp(-10./tau) if tau else 1.
    x=None
    reference_clock=ReferenceBlend()
    o=WheelLeggedBalanceEnv().observation_space
    armed=False
    first_time=0.
    for tick,(c,s) in enumerate(zip(controls,raw["samples"][:-1],strict=True)):
        source=max(0,tick-rule["delay"])
        wanted=np.array(echo[source],dtype=np.float32)
        wanted[:5]=np.clip(wanted[:5].astype(np.float64)+noise[tick],o.low[:5],o.high[:5])
        wanted[9]=echo[tick][9]
        ref=Reference(**s["reference"])
        if tick==0:
            armed=ref.holding and abs(float(wanted[2])-ref.x_m)>.034
            first_time=ref.time_s
        armed=armed and ref.holding
        b=min(1.,(ref.time_s-first_time)/.4) if armed else 0.
        if (c["source_tick"]!=source or c["measurement"]!=wanted.tolist()
                or c["startup_armed"]!=armed or c["recovery"]["hold_blend"]!=b):
            raise ValueError("Observation, delay or causal latch differs")
        v=float(wanted[3])
        x=v if x is None else alpha*v+(1.-alpha)*x
        bt=reference_clock.update(ref)
        trace=c["recovery"].get("velocity_estimation")
        if tau:
            wanted[3]=x
            if (trace is None or abs(trace["state_m_s"]-x)>5e-16 or trace["actual_observation"]!=wanted.tolist()
                    or trace["input_velocity_m_s"]!=float(wanted[3]) or
                    trace["feature_projection"]!=feature_vector(wanted,ref,bt).tolist()):
                raise ValueError("Reconstructed causal estimator differs")
        elif trace is not None:
            raise ValueError("Unexpected state attached to R")
        if label.startswith("student"):
            t=c["recovery"]
            final=np.float32(np.clip((t["base_nm"]+t["residual_nm"])/8.,-1.,1.))
            if 8.*float(final)!=c["left_nm"] or abs(t["residual_nm"])>.40:
                raise ValueError("Neural actuator command differs")
    return (n,row) if reconcile_reversal_field else n


def run(out,phases):
    bundle=protocol.load()
    choice=legacy.read(out/"selection.json")["selected"] if (out/"selection.json").exists() else None
    for group in phases:
        data=legacy.read(out/group/"summary.json")
        jobs=execute.historical(group,choice) if group in ("parity","preservation") else execute.expected(group,bundle,choice)
        execute.check_rows(jobs,data["rows"])
        if data["bundle"]!=bundle["sha256"]:
            raise ValueError("Wrong bundle")
        with ProcessPoolExecutor(6) as pool:
            counts=list(pool.map(audit_one,zip(data["rows"],jobs,strict=True),chunksize=2))
        print(group,len(counts),sum(counts),5*sum(counts),"truth regraded and causal state independently reconstructed",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("phases",nargs="+")
    a=p.parse_args()
    run(a.run,a.phases)
