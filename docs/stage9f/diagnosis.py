"""Reproduce the Stage 9E velocity-only observations and distinguish physical and controller effects."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import welch

from controllers.reference_tracking import Reference
from docs.stage9c import replay
from docs.stage9e import execute, protocol, simulation
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive

E_RUN = protocol.ROOT/"runs/stage9e_robustness.Qocg9IeB"
CASES = tuple(f"stage9e_hold_{sign}_02" for sign in ("positive","negative"))
VELOCITY = next(c for c in protocol.SINGLE if c["name"]=="noise_velocity")


def old_rows():
    a=legacy.read(E_RUN/"clean/summary.json")["rows"]
    b=legacy.read(E_RUN/"single/summary.json")["rows"]
    return [r for r in a+b if r["case"] in CASES and r["controller"] in protocol.CORE
            and r["setting"] in ("clean","noise_velocity")]


def exact(old, current):
    return all(current[k]==old[k] for k in ("initial","samples","controls","terminated","truncated","stage9e"))


def diagnostic(task):
    row,record,checks,out=task
    l,n,cond=(row[k] for k in ("controller","case","setting"))
    rule=protocol.CLEAN if cond=="clean" else VELOCITY
    original_path=Path(row["trace"])
    if phys.sha256_file(original_path)!=row["sha256"]:
        raise ValueError("Stage 9E diagnostic archive changed")
    old=archive(original_path)
    make=simulation.factory(l,checks)
    raw=simulation.simulator(record,l,make,rule,row["noise_seed"])
    path=out/f"{l}_{cond}_{n}.json.gz"
    replay.save(path,raw)
    if not exact(old,raw):
        raise ValueError("Diagnostic replay differs from Stage 9E")
    score=simulation.assess(raw,record)
    if (score["passed"]!=row["metrics"]["passed"]
            or (cond=="noise_velocity" and score["reasons"]!=["stop_speed"])):
        raise ValueError("Known isolated velocity-noise outcome drifted")
    a,b=make(.09),make(.09)
    detail=[]
    for c,s in zip(raw["controls"],raw["samples"][:-1],strict=True):
        obs=np.asarray(c["observation"],dtype=np.float32)
        measured=np.asarray(c["measurement"],dtype=np.float32)
        ref=Reference(**s["reference"])
        noisy_tau=float(a.predict(measured,ref)[0])*8.
        true_tau=float(b.predict(obs,ref)[0])*8.
        if noisy_tau!=c["left_nm"]:
            raise ValueError("Same-state reconstruction is not exact")
        v=float(obs[3]); w=float(obs[4]); noise=float(measured[3])-v
        ac=getattr(a,"telemetry",{}); bc=getattr(b,"telemetry",{})
        restore="hold_correction_nm" if l=="expert" else "residual_nm"
        detail.append((v,float(measured[3]),s["x_m"]-ref.x_m,ref.vx_m_s,w,float(obs[0]),float(obs[1]),
                       noisy_tau,true_tau,26.16*noise,ac.get(restore,0.),bc.get(restore,0.),
                       ac.get("base_nm",noisy_tau-ac.get(restore,0.)),
                       bc.get("base_nm",true_tau-bc.get(restore,0.)),
                       ac["hold_blend"],c["min_left_n"],c["min_right_n"]))
    z=np.asarray(detail)
    dv=z[:,1]-z[:,0]
    dtau=z[:,7]-z[:,8]
    f,pvv=welch(dv,fs=100.,nperseg=256)
    _,pstep=welch(np.diff(z[:,7]),fs=100.,nperseg=256)
    _,pv=welch(z[:,0],fs=100.,nperseg=256)
    _,pp=welch(z[:,5],fs=100.,nperseg=256)
    extra=out/f"{l}_{cond}_{n}_analysis.npz"
    with extra.open("xb") as fd:
        np.savez_compressed(fd, data=z,frequency_hz=f,velocity_noise_psd=pvv,
                           true_velocity_psd=pv,torque_step_psd=pstep,pitch_psd=pp,
                           columns=("true_velocity","measured_velocity","x_error","ref_velocity","wheel_rate",
                                    "pitch","pitch_rate","applied","same_state_truth_tau","original_v_term_delta",
                                    "H_or_neural_correction","same_state_truth_correction","base_tau",
                                    "same_state_truth_base_tau","blend","left_load_min","right_load_min"))
    hi=f>=10.
    gain=float(dv@dtau/(dv@dv)) if np.any(dv) else None
    return {"controller":l,"case":n,"condition":cond,"trace":str(path),"sha256":phys.sha256_file(path),
            "replay_sha256":row["sha256"],"archive_exact":True,"same_state_torque_exact":True,
            "analysis":str(extra),"analysis_sha256":phys.sha256_file(extra),"metrics":score,
            "measurement_error_rms_mm_s":1000.*phys.rms(dv),
            "measurement_lag1_autocorrelation":float(np.corrcoef(dv[1:],dv[:-1])[0,1]) if np.any(dv) else None,
            "same_state_velocity_gain_Nm_per_m_s":gain,
            "same_state_torque_difference_rms_nm":phys.rms(dtau),
            "high_freq_torque_step_power_nm2":float(np.trapezoid(pstep[hi],f[hi])),
            "high_freq_true_pitch_power_rad2":float(np.trapezoid(pp[hi],f[hi]))}


def generate(out):
    data=protocol.load()
    chosen={r["profile"]["name"]:r for r in data["payload"]["cases"] if r["profile"]["name"] in CASES}
    checks=execute.prior_checks(None)
    out.mkdir()
    with ProcessPoolExecutor(6) as pool:
        results=list(pool.map(diagnostic,[(r,chosen[r["case"]],checks,out) for r in old_rows()]))
    if len(results)!=16:
        raise ValueError("Both signs and all four controllers must be reproduced")
    phys.write_json(out/"summary.json",{"stage9e_protocol_sha256":data["sha256"],"rows":results})
    for r in results:
        print(r["controller"],r["condition"],r["case"],r["metrics"]["passed"],
              r["same_state_velocity_gain_Nm_per_m_s"],r["metrics"]["rms_torque_step_nm"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    generate(ap.parse_args().output)
