"""Paired sensor and plant perturbations around unchanged controller/physical paths."""

from collections import deque
from dataclasses import asdict
from hashlib import sha256
from time import perf_counter_ns

import mujoco
import numpy as np

from controllers.command_imitation import ReferenceBlend, feature_vector
from controllers.hold_position_tracking import HoldPositionLQR
from controllers.reference_tracking import LongitudinalReference, Reference
from docs.stage9c import replay
from docs.stage9d import evaluate as stage9d_eval
from docs.stage9d.controller import StartupBlend
from docs.stage9e import protocol
from rl.envs.wheel_legged_balance import EnvConfig
from scripts import run_stage8 as phys


class InvalidStart(ValueError):
    """A plant variant cannot initialize at the frozen physical state."""


def tape(steps, seed, noise_seed, scales):
    generator=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,noise_seed])))
    standard = generator.standard_normal((steps,5))
    return np.asarray(standard*np.asarray(scales),dtype="<f8")


def fingerprint(values):
    return sha256(values.tobytes(order="C")).hexdigest()


class Measurements:
    def __init__(self, env, rule, steps, seed, noise_seed):
        self.delay=rule["delay"]
        self.history=deque(maxlen=self.delay+1)
        self.noise=tape(steps,seed,noise_seed,rule["noise_sd"])
        self.active_noise=any(rule["noise_sd"])
        self.low=env.observation_space.low
        self.high=env.observation_space.high
        self.tick=0

    def get(self, truth):
        self.history.append(truth.copy())
        if not self.delay and not self.active_noise:
            result=truth
        else:
            result=self.history[0].copy()
            if self.active_noise:
                noisy=result[:5].astype(np.float64)+self.noise[self.tick]
                result[:5]=np.clip(noisy,self.low[:5],self.high[:5])
            result[9]=truth[9]  # the live last applied action, not a delayed sensor
        index=max(0,self.tick-self.delay)
        self.tick+=1
        return result,index


def model_snapshot(model):
    names=("body_mass","body_inertia","body_ipos","body_iquat","geom_size","geom_friction",
           "geom_pos","geom_quat","actuator_gear","actuator_ctrlrange","actuator_forcerange",
           "jnt_range","qpos0","dof_damping","dof_armature")
    return {"timestep":float(model.opt.timestep),"gravity":model.opt.gravity.tolist(),
            **{name:getattr(model,name).tolist() for name in names}}


def compiled_hash(model):
    buffer=np.empty(mujoco.mj_sizeModel(model),dtype=np.uint8)
    mujoco.mj_saveModel(model,buffer=buffer)
    return fingerprint(buffer)


def set_plant(env,factor):
    if factor not in (.95,1.,1.05):
        raise ValueError("Unfrozen torso mass variation")
    original=model_snapshot(env.model)
    canonical=compiled_hash(env.model)
    torso=env.model.body("torso").id
    if factor!=1.:
        env.model.body_mass[torso] *= factor
        env.model.body_inertia[torso] *= factor
        mujoco.mj_setConst(env.model,env.data)
    current=model_snapshot(env.model)
    expected={**original,"body_mass":original["body_mass"].copy(),
              "body_inertia":original["body_inertia"].copy()}
    expected["body_mass"][torso] *= factor
    expected["body_inertia"][torso] = [x*factor for x in original["body_inertia"][torso]]
    if current!=expected:
        raise ValueError("Plant changed outside the frozen torso density factor")
    moment=current["body_inertia"][torso]
    if min(moment)<=0. or 2.*max(moment)>sum(moment):
        raise ValueError("Nonphysical torso inertia")
    return {"torso_factor":factor,"canonical_sha256":canonical,
            "variant_sha256":compiled_hash(env.model),"primary_parameters_sha256":phys.canonical_digest(current),"torso_mass_kg":current["body_mass"][torso],
            "torso_inertia_kg_m2":moment,"timestep_s":current["timestep"],
            "canonical_mjcf_sha1":protocol.stage9b.mjcf_hash()}


def armed(predictor):
    if hasattr(predictor,"startup"):
        return predictor.startup.started is not None
    if hasattr(predictor,"hold_started_s"):
        return predictor.hold_started_s is not None
    return None


def simulator(record, label, make, rule, noise_seed):
    p, seed, frozen = (record[k] for k in ("profile","seed","initial"))
    env=replay.TappedEnv(EnvConfig(max_episode_steps=p["steps"]),False)
    plant=set_plant(env,rule["torso_factor"])
    try:
        start=protocol.initialize(env,p,seed,frozen)
    except (AssertionError,ValueError) as problem:
        raise InvalidStart(str(problem)) from problem
    if any(start[k]!=frozen[k] for k in ("qpos","qvel")):
        raise ValueError("Variant changed the frozen initial state")
    if rule["torso_factor"]==1. and start!=frozen:
        raise ValueError("Nominal initial load differs from reference")
    tracker=make(.09)
    legacy=HoldPositionLQR(.09,2.24)
    clock=ReferenceBlend()
    sched=LongitudinalReference(p["initial_reference_x_m"],speed_limit=phys.SPEED_LIMIT,
                                acceleration_limit=phys.ACCEL_LIMIT)
    commands={c[0]:c for c in p["commands"]}
    adapter=Measurements(env,rule,p["steps"],seed,noise_seed)
    obs=env._get_obs()
    samples=[phys.reference_state(env,sched.sample)]
    rows=[]
    timing=[]
    for tick in range(p["steps"]):
        if tick in commands:
            phys.apply_command(sched,commands[tick])
            samples[-1]["reference"]=asdict(sched.sample)
        ref=sched.sample
        measured, source_tick=adapter.get(obs)
        begun=perf_counter_ns()
        action=tracker.predict(measured,ref)
        timing.append(perf_counter_ns()-begun)
        if action.shape != (1,) or not np.isfinite(action).all() or abs(float(action[0]))>1.:
            raise ValueError("Controller action violates the physical scalar interface")
        baseline=legacy.predict(obs,ref)
        x=feature_vector(measured,ref,clock.update(ref))
        extra=dict(getattr(tracker,"telemetry",{}))
        pre={"observation":obs.tolist(),"measurement":measured.tolist(),"source_tick":source_tick,
             "startup_armed":armed(tracker),"student_features":x.tolist(),"recovery":extra,
             "blend":getattr(tracker,"blend",float(clock.value)),
             "supplement_nm":getattr(tracker,"supplement_nm",0.),
             "baseline_parts_nm":replay.torque_parts(obs,ref,legacy.stationary.gains,.09),
             "same_state_legacy_nm":float(baseline[0])*8.,
             "reference_mode":"hold" if ref.holding else "approach" if ref.hold_x_m is not None else "travel"}
        (obs,_,terminated,truncated,info), substeps=env.step_with_witness(action)
        ev=info["substep_events"]
        rows.append({**pre,"action":float(info["action_normalised"]),"cmd_nm":info["wheel_tau_Nm"],
                     "ctrl":env.data.ctrl.tolist(),"force":env.data.actuator_force.tolist(),
                     "left_nm":info["actuator_force_wheel_L"],"right_nm":info["actuator_force_wheel_R"],
                     "left_n":info["fN_L_N"],"right_n":info["fN_R_N"],
                     "min_left_n":ev["min_fN_L"],"min_right_n":ev["min_fN_R"],
                     "max_pitch_deg":float(np.degrees(ev["max_pitch_abs"])),
                     "max_tilt_deg":float(np.degrees(ev["max_tilt_rad"])),
                     "torso_contact":ev["torso_contact_ever"] or info["torso_contact"],
                     "leg_contact":ev["leg_contact_ever"] or info["leg_contact"],
                     "both_off_substeps":ev["wheels_off_substep_count"],"termination_reason":info["termination_reason"],
                     "substeps":substeps})
        samples.append(phys.reference_state(env,sched.advance()))
        if terminated or truncated:
            break
    return {**record,"initial":start,"frozen_initial":frozen,"samples":samples,"controls":rows,
            "terminated":terminated,"truncated":truncated,"substep_columns":replay.CONTACT_COLUMNS,
            "predict_timing_us":timing_stats(np.asarray(timing)/1000.),
            "stage9e":{"controller":label,"rule":rule,"noise_seed":noise_seed,
                       "noise_tape_sha256":fingerprint(adapter.noise),"model":plant}}


def timing_stats(time_us):
    return {**{name:float(np.percentile(time_us,q)) for name,q in
               (("median",50),("p90",90),("p99",99),("p99_9",99.9))},
            "maximum":float(np.max(time_us)),"above_10ms":int(np.count_nonzero(time_us>10000.)),
            "above_5ms":int(np.count_nonzero(time_us>5000.)),"samples":len(time_us)}


def assess(raw,record):
    if raw["frozen_initial"]!=record["initial"] or any(raw[k]!=record[k] for k in ("seed","profile")):
        raise ValueError("Frozen physical state identity changed")
    rule=raw["stage9e"]["rule"]
    seed=raw["stage9e"]["noise_seed"]
    env=replay.TappedEnv(EnvConfig(max_episode_steps=record["profile"]["steps"]),False)
    adapter=Measurements(env,rule,record["profile"]["steps"],record["seed"],seed)
    if (fingerprint(adapter.noise)!=raw["stage9e"]["noise_tape_sha256"]
            or set_plant(env,rule["torso_factor"])!=raw["stage9e"]["model"]):
        raise ValueError("Runtime perturbation fingerprint changed")
    actual_initial=protocol.initialize(env,record["profile"],record["seed"],record["initial"])
    if raw["initial"]!=actual_initial:
        raise ValueError("True variant initial state or load witness changed")
    metrics=replay.score(raw,{**record,"initial":actual_initial})
    clock=ReferenceBlend()
    gate=StartupBlend() if raw["stage9e"]["controller"] in protocol.CORE else None
    for tick,(row,state) in enumerate(zip(raw["controls"],raw["samples"][:-1],strict=True)):
        observed,source=adapter.get(np.asarray(row["observation"],dtype=np.float32))
        ref=Reference(**state["reference"])
        features=feature_vector(observed,ref,clock.update(ref))
        if (source!=row["source_tick"] or observed.tolist()!=row["measurement"]
                or features.tolist()!=row["student_features"] or source>tick):
            raise ValueError("Corrupt or noncausal measurement trace")
        if gate is not None:
            b=gate.update(observed,ref)
            if row["startup_armed"]!=(gate.started is not None) or row["recovery"]["hold_blend"]!=b:
                raise ValueError("Corrupt startup latch or ramp witness")
    c=raw["controls"]
    blend=np.array([r["recovery"].get("hold_blend",0.) for r in c])
    torque=np.asarray([r["left_nm"] for r in c])
    correction=np.asarray([r["recovery"].get("residual_nm",r["recovery"].get("hold_correction_nm",0.)) for r in c])
    onset=np.flatnonzero(blend>0.)
    off=np.flatnonzero((blend[:-1]>0.)&(blend[1:]==0.))+1
    metrics.update(first_armed=c[0]["startup_armed"],
        first_measured_x_error_m=c[0]["measurement"][2]-raw["samples"][0]["reference"]["x_m"],
        active_cycles=int(len(onset)),first_active_s=float(onset[0]*phys.DT) if len(onset) else None,
        first_exit_s=float(off[0]*phys.DT) if len(off) else None,
        reactivated=bool(len(off) and np.any(blend[off[0]:]>0.)),
        max_hold_blend=float(max(blend)),correction_peak_nm=float(max(abs(correction))),
        correction_rms_nm=phys.rms(correction),
        correction_clips=sum(r["recovery"].get("residual_clipped",False) for r in c),
        peak_torque_step_nm=float(max(abs(np.diff(torque)),default=0.)),
        rms_torque_step_nm=phys.rms(np.diff(torque)) if len(torque)>1 else 0.,
        initial_load_n=raw["initial"]["wheel_load_n"])
    return metrics


def factory(label, checks):
    check=checks[int(label[-2:])] if label in stage9d_eval.MODELS else None
    return stage9d_eval.factory(label,check,protocol.D_RUN)
