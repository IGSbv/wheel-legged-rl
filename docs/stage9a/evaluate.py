"""Evaluate teacher and autonomous students without sharing their actuation paths."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from controllers.command_imitation import ACTION_SCALE_NM, HOLD_GAIN_NM_M, ReferenceBlend, StudentPolicy, feature_vector
from controllers.hold_position_tracking import HoldPositionLQR
from controllers.reference_tracking import LongitudinalReference, Reference
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as teacher
from scripts import stage9a_data as data
from scripts import stage9a_train as train

GROUPS = ("validation","historical_regression","historical_confirmation","confirmation")
LABELS = ("teacher","seed_66","seed_67","seed_68")


def suites(protocol):
    original, prior = data.historical()
    p = protocol["payload"]
    return {"validation":p["splits"]["validation"],"historical_regression":original["payload"]["scenarios"],
            "historical_confirmation":prior["payload"]["scenarios"],"confirmation":p["splits"]["confirmation"]}


def autonomous(record, actor):
    """Only the neural actor determines the physical wheel command."""
    profile, seed = record["profile"], record["seed"]
    phys.validate_profile(profile)
    env = WheelLeggedBalanceEnv(EnvConfig(max_episode_steps=profile["steps"]))
    initial = phys.initialize(env,profile,seed,frozen=record["initial"])
    if initial!=record["initial"]:
        raise ValueError("Student start differs from frozen generalized coordinates")
    ref = LongitudinalReference(profile["initial_reference_x_m"],
                                speed_limit=phys.SPEED_LIMIT,acceleration_limit=phys.ACCEL_LIMIT)
    commands = {c[0]:c for c in profile["commands"]}
    clock = ReferenceBlend()
    obs = env._get_obs()
    samples = [phys.reference_state(env,ref.sample)]
    controls = []
    for tick in range(profile["steps"]):
        if tick in commands:
            phys.apply_command(ref,commands[tick])
            samples[-1]["reference"] = asdict(ref.sample)
        blend = clock.update(ref.sample)
        features = feature_vector(obs,ref.sample,blend)
        action, raw_action = actor.command(features)
        prior_obs = obs.tolist()
        obs,_,terminated,truncated,info = env.step(action)
        events = info["substep_events"]
        controls.append({
            "observation":prior_obs,"blend":blend,"student_features":features.tolist(),"student_raw_action":raw_action,
            "action":float(info["action_normalised"]),"cmd_nm":info["wheel_tau_Nm"],
            "ctrl":env.data.ctrl.tolist(),"force":env.data.actuator_force.tolist(),
            "left_nm":info["actuator_force_wheel_L"],"right_nm":info["actuator_force_wheel_R"],
            "left_n":info["fN_L_N"],"right_n":info["fN_R_N"],
            "min_left_n":events["min_fN_L"],"min_right_n":events["min_fN_R"],
            "max_pitch_deg":float(np.degrees(events["max_pitch_abs"])),
            "max_tilt_deg":float(np.degrees(events["max_tilt_rad"])),
            "torso_contact":info["torso_contact"] or events["torso_contact_ever"],
            "leg_contact":info["leg_contact"] or events["leg_contact_ever"],
            "both_off_substeps":events["wheels_off_substep_count"],"termination_reason":info["termination_reason"],
        })
        samples.append(phys.reference_state(env,ref.advance()))
        if terminated or truncated:
            break
    return {**record,"samples":samples,"controls":controls,"terminated":terminated,"truncated":truncated}


def rms(vector):
    return float(np.sqrt(np.mean(np.square(vector))))


def assess(raw, record, actor=None):
    try:
        for key in ("profile","seed","initial"):
            if raw[key]!=record[key]:
                raise ValueError("Start, seed or command schedule differs from frozen protocol")
        x,y,phase,audit = data.annotations(raw,teacher_commands=actor is None)
        if actor is None:
            metrics = teacher.metrics(raw,record,HOLD_GAIN_NM_M,phys.ACCEPTANCE)
        else:
            metrics = phys.tracking_metrics(raw,phys.ACCEPTANCE)
        samples, control = raw["samples"], raw["controls"]
        env = WheelLeggedBalanceEnv()
        counterpart = HoldPositionLQR(.09,HOLD_GAIN_NM_M) if actor is not None else None
        shadow = []
        for tick, state in enumerate(samples):
            env.data.qpos[:] = state["qpos"]
            env.data.qvel[:] = state["qvel"]
            if state["pitch_deg"]!=float(np.degrees(env._pitch())):
                raise ValueError(f"Pitch differs from generalized coordinates at tick {tick}")
            if tick==len(control):
                break
            step=control[tick]
            obs=env._get_obs()
            if obs.tolist()!=step["observation"]:
                raise ValueError(f"Recorded observation is misaligned at tick {tick}")
            if (not 0<=step["both_off_substeps"]<=env.sim_steps_per_action
                    or step["max_pitch_deg"]+1e-12<max(abs(state["pitch_deg"]),abs(samples[tick+1]["pitch_deg"]))
                    or any(not 0<=step[f"min_{s}_n"]<=step[f"{s}_n"]+1e-9 for s in ("left","right"))):
                raise ValueError(f"Substep evidence inconsistent at tick {tick}")
            if actor is not None:
                action, unbounded=actor.command(x[tick])
                if (x[tick].tolist()!=step["student_features"] or float(action[0])!=float(y[tick])
                        or unbounded!=step["student_raw_action"]):
                    raise ValueError(f"Student checkpoint did not produce recorded actuator command at tick {tick}")
                target=counterpart.predict(obs,Reference(**state["reference"]))
                if counterpart.blend!=step["blend"]:
                    raise ValueError("Shadow teacher command context differs on student trajectory")
                shadow.append(float(target[0])*ACTION_SCALE_NM)
            env._prev_action=float(step["action"])
        v_error=np.array([s["vx_m_s"]-s["reference"]["vx_m_s"] for s in samples])
        metrics.update(v_peak_error_m_s=float(max(abs(v_error))),
                       pitch_final_rms_deg=rms([s["pitch_deg"] for s in samples[-250:]]),
                       invalid_evidence=0,scenario_category=record["profile"].get("category","historical"))
        if actor is None:
            return metrics, audit, None
        return metrics, audit, shadow_error(raw,y,phase,shadow)
    except (ValueError, KeyError, TypeError, AssertionError, IndexError) as error:
        raise ValueError(f"INVALID_EVIDENCE: {error}") from error


def shadow_error(raw, action, phase, target):
    """Compare same-state targets after the trajectory has already ended."""
    command=action*ACTION_SCALE_NM
    target=np.asarray(target,dtype=float)
    error=command-target
    metrics={"samples":len(error),"sum_squared_nm2":float(error@error),
             "mean_absolute_nm":float(np.mean(abs(error))),"rmse_nm":rms(error),
             "peak_nm":float(max(abs(error))),"phase":{},
             "student_raw_clip_ticks":sum(abs(c["student_raw_action"])>1. for c in raw["controls"])}
    for i,name in enumerate(data.PHASES):
        current=error[phase==i]
        metrics["phase"][name]={"samples":len(current),"sum_squared_nm2":float(current@current)}
    held=np.isin(phase,[data.PHASES.index(v) for v in ("hold","hold_entry")])
    low=held & (abs(target)>=.005) & (abs(target)<=.05)
    projection=error[low]*np.sign(target[low])
    metrics["hold_low_torque_samples"]=len(projection)
    metrics["hold_low_torque_signed_projection_sum_nm"]=float(projection.sum())
    start=np.isin(phase,[data.PHASES.index(v) for v in train.TRANSITIONS])
    for lag in range(-10,11):
        base_idx=np.flatnonzero(start)
        valid=base_idx[(base_idx+lag>=0)&(base_idx+lag<len(command))]
        residual=command[valid+lag]-target[valid]
        metrics.setdefault("lag_sums",{})[str(lag)]=[len(valid),float(residual@residual)]
    metrics["shadow_teacher_nm"]=target.tolist()
    return metrics


def validate_gate(dataset, pilot):
    evidence=data.teacher.read(pilot/"offline.json")
    if (evidence["status"]!="PASS" or evidence["provenance"]!=train.binding(dataset)
            or [r["seed"] for r in evidence["rows"]]!=list(train.SEEDS)
            or evidence["offline_acceptance"]!=train.OFFLINE
            or any(r["failures"] or train.offline_failures(r["validation"]) for r in evidence["rows"])):
        raise ValueError("All three saved policies must meet the mandatory offline gate")
    return evidence


def run_controller(task):
    label,dataset_path,pilot,records,out = task
    train.configure(0)
    actor=None
    binding=None
    if label!="teacher":
        descriptor,_=data.verify_dataset(dataset_path)
        offline=validate_gate(descriptor,pilot)
        seed=int(label.removeprefix("seed_"))
        model,row=train.selected_model(pilot/label,descriptor,expected_seed=seed)
        claimed=next(i for i in offline["rows"] if i["seed"]==seed)
        if (claimed["epoch"],claimed["checkpoint_sha256"])!=(row["epoch"],row["checkpoint_sha256"]):
            raise ValueError("Autonomous checkpoint differs from the gated policy")
        actor=StudentPolicy(model)
        binding={"seed":seed,"epoch":row["epoch"],"checkpoint_sha256":row["checkpoint_sha256"]}
    path=out/label
    path.mkdir()
    output={}
    for group,cases in records.items():
        (path/group).mkdir()
        results=[]
        for case in cases:
            name=case["profile"]["name"]
            raw=(teacher.simulate(case,HOLD_GAIN_NM_M) if actor is None else autonomous(case,actor))
            try:
                metrics,audit,analysis=assess(raw,case,actor)
            except ValueError as error:
                data.save_trace(path/group/f"{name}_invalid.json.gz",raw)
                phys.write_json(path/"invalid.json",{"group":group,"name":name,"error":str(error)})
                raise
            raw.update(evaluation_controller=label,checkpoint=binding,imitation_samples=audit)
            if analysis is not None:
                raw["shadow_teacher_nm"]=analysis.pop("shadow_teacher_nm")
            tape=path/group/f"{name}.json.gz"
            data.save_trace(tape,raw)
            if actor is None and group.startswith("historical"):
                prior=data.OLDER/("regression" if group=="historical_regression" else "confirmation")
                archived=data.archive(prior/f"{name}.json.gz")
                if not all(raw[key]==value for key,value in archived.items()):
                    raise ValueError(f"Stage 8.1 published trajectory changed: {name}")
            if actor is None and group=="validation":
                archived=data.archive(dataset_path/group/f"{name}.json.gz")
                if not all(raw[key]==value for key,value in archived.items()):
                    raise ValueError(f"Teacher validation demonstration changed: {name}")
            results.append({"metrics":metrics,"shadow":analysis,"trace_sha256":phys.sha256_file(tape),
                            "path":str(tape.relative_to(out))})
        output[group]=results
        print(label,group,sum(row["metrics"]["passed"] for row in results),"/",len(results),flush=True)
    phys.write_json(path/"results.json",{"label":label,"checkpoint":binding,"groups":output})
    return label


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("pilot",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--release",type=Path,required=True)
    args=parser.parse_args()
    dataset,_=data.verify_dataset(args.dataset)
    gate=validate_gate(dataset,args.pilot)
    release=data.teacher.read(args.release)
    if (release["status"]!="GO" or release["provenance"]!=gate["provenance"]
            or set(release["checks"])!={"physics","rl","parity","offline","dataset"}):
        raise ValueError("Stage 9A closed-loop preflight must bind reviewed evidence and checkpoints")
    for row in release["checks"].values():
        if row["status"]!="PASS" or phys.sha256_file(Path(row["path"]))!=row["sha256"]:
            raise ValueError("Closed-loop preflight evidence changed")
    if release["checks"]["offline"]["sha256"] != phys.sha256_file(args.pilot/"offline.json"):
        raise ValueError("Passed offline evaluation does not match the requested pilot")
    protocol=data.load_protocol()
    args.output.mkdir()
    records=suites(protocol)
    with ProcessPoolExecutor(4) as executor:
        finished=list(executor.map(run_controller,
            [(label,args.dataset,args.pilot,records,args.output) for label in LABELS]))
    payload={"provenance":gate["provenance"],"evaluator_sha256":phys.sha256_file(Path(__file__)),
             "protocol_sha256":protocol["sha256"],"controllers":finished,
             "groups":{name:[item["profile"]["name"] for item in rows] for name,rows in records.items()},
             "release_sha256":phys.sha256_file(args.release)}
    phys.write_json(args.output/"summary.json",payload)


if __name__=="__main__":
    main()
