"""Measure the archived true-speed margin and the warmed 100 Hz H feedback dynamics."""

import argparse
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from controllers.reference_tracking import Reference, ReferenceLQR
from docs.stage9c.controller import hold_terms
from docs.stage9f import diagnosis
from rl.envs.wheel_legged_balance import WheelLeggedBalanceEnv
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive

F_RUN = Path("runs/stage9f_estimation.4YngIktc")
BAND = phys.ACCEPTANCE["settle_v_m_s"]
CAP = .170


def trace_summary(row):
    p = Path(row["trace"])
    if phys.sha256_file(p) != row["sha256"]:
        raise ValueError(f"Historical probe bytes changed: {p}")
    raw = archive(p)
    score = row["metrics"]
    hold = score["holds"][0]
    start = round(hold["hold_begin_s"] / phys.DT)
    end = round(hold["end_s"] / phys.DT)
    deadline = start + round(phys.ACCEPTANCE["speed_settle_s_after_hold"] / phys.DT)
    states = raw["samples"]
    controls = raw["controls"]
    x = np.array([s["x_m"] - s["reference"]["x_m"] for s in states])
    v = np.array([s["vx_m_s"] for s in states])
    d = np.sign(x[0])
    target = np.array([c["recovery"]["inward_speed_target_m_s"] for c in controls])
    tau = np.array([c["left_nm"] for c in controls])
    parts = np.asarray([c["baseline_parts_nm"] for c in controls])
    corr = np.array([c["recovery"]["hold_correction_nm"] for c in controls])
    pitch_rate = np.array([c["observation"][1] for c in controls])
    miss = abs(v[deadline:end + 1]) > BAND
    within = np.flatnonzero(abs(x[start:end + 1]) <= phys.ACCEPTANCE["settle_x_m"])
    first_position = start + int(within[0]) if len(within) else None
    last = min(end, start + round(phys.ACCEPTANCE["settle_s_after_hold"] / phys.DT))
    distance = max(0., abs(x[start]) - phys.ACCEPTANCE["settle_x_m"])
    return {"name":row["case"],"setting":row["setting"],"noise_seed":row["noise_seed"],
            "trace":str(p),"trace_sha256":row["sha256"],"scored_start_s":start*phys.DT,
            "initial_position_error_mm":x[0]*1000.,"position_at_hold_mm":x[start]*1000.,
            "inward_displacement_mm":(x[start]-x[end])*d*1000.,
            "required_inward_displacement_mm":distance*1000.,
            "required_mean_inward_mm_s":distance/((last-start)*phys.DT)*1000.,
            "peak_inward_speed_in_scored_hold_mm_s":max(-d*v[start:end+1])*1000.,
            "peak_target_inward_speed_mm_s":max(-d*target[start:end])*1000.,
            "minimum_speed_margin_after_deadline_mm_s":(BAND-max(abs(v[deadline:end+1])))*1000.,
            "late_speed_misses":int(miss.sum()),"late_speed_miss_times_s":((deadline+np.flatnonzero(miss))*phys.DT).tolist(),
            "late_speed_misses_after_first_position_entry":int(np.sum(miss & (deadline+np.arange(len(miss))>=first_position)))
                  if first_position is not None else None,
            "first_position_entry_after_hold_s":None if first_position is None else (first_position-start)*phys.DT,
            "persistent_speed_s":hold["speed_settle_after_hold_s"],"joint_settle_s":hold["settle_after_hold_s"],
            "wheel_torque_step_rms_nm":phys.rms(np.diff(tau)),
            "baseline_components_rms_nm":[phys.rms(p) for p in parts.T],
            "hold_correction_rms_nm":phys.rms(corr),"pitch_peak_deg":score["pitch_peak_deg"],
            "pitch_rate_rms_rad_s":phys.rms(pitch_rate),
            "min_wheel_load_n":min(score["min_left_n"],score["min_right_n"]),
            "verdict":score["passed"],"reasons":score["reasons"]}


def historical():
    archived = diagnosis.old_rows()
    related = [r for r in archived if r["controller"] == "expert"]
    confirmation = legacy.read(F_RUN/"reconciled_v2"/"confirmation"/"summary.json")["rows"]
    related += [r for r in confirmation if r["controller"] == "expert"
                and r["stratum"] in ("hold","departure") and r["setting"] in (
                    "clean","velocity_2mm_s","velocity_5mm_s")]
    return [trace_summary(r) for r in related]


def model_probe(epsilon, offset, frequencies):
    env = WheelLeggedBalanceEnv()
    controller = ReferenceLQR(.09)
    ref = Reference(0.,0.,0.,0.,0.,True)
    reset = {"seed":934310,"options":{"init_pitch_rad":0.}}
    env.reset(**reset)
    for _ in range(200):
        env.step(controller.predict(env._get_obs(),ref))
    model,data = env.model,env.data
    q0,v0 = data.qpos.copy(),data.qvel.copy()
    n = model.nv
    ref = replace(ref,x_m=-offset,hold_x_m=-offset)
    zero = np.zeros(2*n)
    torque_epsilon = 1e-4

    def measure(z,u_offset=0.,noise=0.,frozen_tau=None):
        env.reset(**reset)
        q = q0.copy()
        mujoco.mj_integratePos(model,q,z[:n],1.)
        data.qpos[:],data.qvel[:] = q,v0+z[n:]
        mujoco.mj_forward(model,data)
        obs = env._get_obs()
        live = np.asarray(obs[:5],dtype=np.float64)
        obs[3] = float(obs[3])+noise
        correction,_ = hold_terms(float(obs[2])-ref.x_m,float(obs[3]),CAP,1.)
        correction_ref = replace(ref,x_m=ref.x_m-correction/controller.stationary.gains.kp_x)
        tau = 8.*float(controller.predict(obs,correction_ref)[0]) if frozen_tau is None else frozen_tau
        env.step(np.asarray([(tau+u_offset)/8.],dtype=np.float32))
        tangent = np.empty(n)
        mujoco.mj_differentiatePos(model,tangent,1.,q0,data.qpos)
        return np.r_[tangent,data.qvel-v0],live,tau

    anchor, _, tau0 = measure(zero)
    plus,minus = zip(*[(measure(e),measure(-e)) for e in epsilon*np.eye(2*n)],strict=True)
    ac = np.column_stack([(p[0]-m[0])/(2.*epsilon) for p,m in zip(plus,minus,strict=True)])
    c = np.column_stack([(p[1]-m[1])/(2.*epsilon) for p,m in zip(plus,minus,strict=True)])
    k = np.array([(p[2]-m[2])/(2.*epsilon) for p,m in zip(plus,minus,strict=True)])
    b = (measure(zero,torque_epsilon,frozen_tau=tau0)[0]
         -measure(zero,-torque_epsilon,frozen_tau=tau0)[0])/(2.*torque_epsilon)
    d = (measure(zero,noise=epsilon)[2]-measure(zero,noise=-epsilon)[2])/(2.*epsilon)
    eig,vectors = np.linalg.eig(ac)
    order = np.argsort(abs(eig))[::-1]
    modes = []
    for i in order:
        r = abs(eig[i])
        pitch,vx,x = abs((c@vectors[:,i])[[0,3,2]])
        modes.append({"lambda":[eig[i].real,eig[i].imag],"decay_per_s":float(np.log(max(r,1e-307))/phys.DT),
                      "frequency_hz":float(np.angle(eig[i])/(2.*np.pi*phys.DT)),
                      "pitch_participation":pitch,"vx_participation":vx,"x_participation":x})
    transfers = []
    for hz in frequencies:
        state = np.linalg.solve(np.exp(2j*np.pi*hz*phys.DT)*np.eye(2*n)-ac,b)
        transfers.append({"frequency_hz":hz,"true_velocity_per_measurement_noise":abs(c[3]@state*d),
                          "applied_torque_nm_per_noisy_m_s":abs(d+(k@state)*d),
                          "pitch_rad_per_torque_disturbance_nm":abs(c[0]@state)})
    return {"epsilon":epsilon,"offset_m":offset,"warm_torque_nm":tau0,
            "max_one_step_warm_state_drift":float(max(abs(anchor))),"plant_step_per_nm":(c@b).tolist(),
            "state_matrix":ac.tolist(),"torque_input_matrix":b.tolist(),"output_matrix":c.tolist(),
            "torque_derivative":k.tolist(),"immediate_noise_to_torque":d,
            "modes":modes,"frequency_response":transfers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    data = {"from_archives":historical(),
            "local_models":[model_probe(e,x,(1.,5.,10.,20.,30.,40.,49.))
                            for e in (1e-5,1e-6) for x in (0.,.050)]}
    phys.write_json(args.run/"root_cause.json",data)
    print(len(data["from_archives"]),"signed archived H trace reconstructions",
          len(data["local_models"]),"warmed finite-difference probes",flush=True)


if __name__ == "__main__":
    main()
