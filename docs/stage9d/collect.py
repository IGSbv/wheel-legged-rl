"""Collect and validate whole-trajectory H-teacher samples with exact scalar BC labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from controllers.command_imitation import ReferenceBlend, StudentPolicy, feature_vector
from controllers.reference_tracking import Reference
from docs.stage9c import replay
from docs.stage9c.controller import RecoveryLQR, RecoverySettings
from docs.stage9d import protocol
from docs.stage9d.controller import BOUND_NM, StartupBlend
from rl import stage9b
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy

PHASES = ("inactive","ramp","engaged_large","engaged_mid","near_target","before_movement")


@lru_cache(maxsize=1)
def actors():
    stage9b.configure(0)
    return [StudentPolicy(stage9b.bc_actor(protocol.BASE[s]).requires_grad_(False)) for s in protocol.SEEDS]


def teacher(radius):
    return RecoveryLQR(radius,RecoverySettings(**protocol.H_CFG))


@torch.inference_mode()
def label_trace(raw):
    nominal_clock, startup = ReferenceBlend(), StartupBlend()
    model = teacher(.09)
    vectors, forces, base, phases, teacher_terms = [],[],[],[],[]
    for k, (state,control) in enumerate(zip(raw["samples"][:-1],raw["controls"],strict=True)):
        ref = Reference(**state["reference"])
        obs = np.asarray(control["observation"],dtype=np.float32)
        six = feature_vector(obs,ref,nominal_clock.update(ref))
        b = startup.update(obs,ref)
        if (six.tolist() != control["student_features"] or b != control["recovery"]["hold_blend"]):
            raise ValueError(f"Causal features differ from collector at {k}")
        action = model.predict(obs,ref)
        force = control["left_nm"]
        if (float(action[0])*8. != force or force != control["right_nm"]
                or control["recovery"] != model.telemetry):
            raise ValueError(f"H action not paired to its pre-action state at {k}")
        vectors.append(np.r_[six,np.float32(b)])
        forces.append(force)
        base.append([8.*float(a.command(six)[0][0]) for a in actors()])
        teacher_terms.append(model.telemetry["hold_correction_nm"])
        x_error = abs(float(six[2]))
        phases.append(0 if b==0. else 1 if b<1. else 4 if x_error<=.012 else 2 if x_error>=.034 else 3)
    x = np.asarray(vectors,dtype=np.float32)
    phase = np.asarray(phases,dtype=np.uint8)
    activated = np.flatnonzero((x[:-1,6]>0.) & (x[1:,6]==0.))
    for k in activated:
        i = np.arange(max(0,k-39),k+1)
        phase[i[x[i,6]>0.]] = 5
    ex = np.asarray(forces,dtype=np.float64)
    bc = np.asarray(base,dtype=np.float64)
    delta = np.where(x[:,6,None]>0.,ex[:,None]-bc,0.)
    return {"x":x,"expert_applied_nm":ex,"bc_applied_nm":bc,"target_nm":delta,
            "phase":phase,"expert_supplement_nm":np.asarray(teacher_terms,dtype=np.float64)}


def generate(task):
    split,record,root=task
    name=record["profile"]["name"]
    raw=replay.simulate(record,teacher)
    path=root/split/f"{name}.json.gz"
    replay.save(path,raw)
    score=replay.score(raw,record)
    row={"split":split,"name":name,"family":record["profile"]["family"],"side":record["profile"]["side"],
         "metrics":score,"trace":str(path),"sha256":phys.sha256_file(path)}
    if score["passed"]:
        data=label_trace(raw)
        target=root/split/f"{name}.npz"
        with target.open("xb") as file:
            np.savez_compressed(file,**data)
        active=data["x"][:,6]>0.
        row.update(file=str(target),file_sha256=phys.sha256_file(target),samples=len(active),
                   active=int(active.sum()),peak_residual_nm=np.max(abs(data["target_nm"]),axis=0).tolist(),
                   phase_counts=np.bincount(data["phase"],minlength=len(PHASES)).tolist(),
                   expert_peak_add_nm=float(max(abs(data["expert_supplement_nm"]))))
    return row


def verify_data(root, bundle):
    doc=legacy.read(root/"manifest.json")
    if doc["protocol_sha256"]!=bundle["sha256"] or doc["partition_hashes"]!={s:bundle["payload"]["partition_hashes"][s]
                                                                          for s in ("train","validation")}:
        raise ValueError("Dataset or split metadata changed")
    records={r["profile"]["name"]:(s,r) for s in ("train","validation") for r in bundle["payload"]["splits"][s]}
    if len(doc["rows"])!=120 or {r["name"] for r in doc["rows"]}!=set(records):
        raise ValueError("Unexpected dataset case inventory")
    for r in doc["rows"]:
        if (records[r["name"]][0] != r["split"] or not r["metrics"]["passed"]
                or phys.sha256_file(Path(r["trace"]))!=r["sha256"]
                or phys.sha256_file(Path(r["file"]))!=r["file_sha256"]):
            raise ValueError(f"Invalid demonstration {r['name']}")
        with np.load(r["file"],allow_pickle=False) as a:
            x, delta, expert, base, phase = [a[k] for k in ("x","target_nm","expert_applied_nm","bc_applied_nm","phase")]
            if (x.shape!=(r["samples"],7) or delta.shape!=(r["samples"],3)
                    or not all(np.isfinite(a[k]).all() for k in a.files)
                    or np.any((x[:,6]<0.)|(x[:,6]>1.)) or np.any(phase>=len(PHASES))
                    or np.any(abs(expert)>8.) or np.any(abs(base)>8.)
                    or not np.array_equal(delta,np.where(x[:,6,None]>0.,expert[:,None]-base,0.))
                    or np.any(abs(delta)>BOUND_NM)):
                raise ValueError(f"Malformed or unachievable supervision label {r['name']}")
    return doc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    doc=protocol.load()
    root=args.output
    root.mkdir()
    tasks=[]
    for s in ("train","validation"):
        (root/s).mkdir()
        tasks.extend((s,r,root) for r in doc["payload"]["splits"][s])
    rows=[]
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(generate,tasks):
            rows.append(r)
            print(r["split"],r["name"],r["metrics"]["passed"],r.get("active"),r["metrics"]["reasons"],flush=True)
    manifest={"protocol_sha256":doc["sha256"],"partition_hashes":{s:doc["payload"]["partition_hashes"][s]
               for s in ("train","validation")},"label":"same-state physical H minus corresponding frozen BC",
              "source_sha256":{str(path.relative_to(protocol.ROOT)):phys.sha256_file(path)
                               for path in (Path(__file__),Path(__file__).with_name("controller.py"))},
              "phases":list(PHASES),"rows":rows}
    phys.write_json(root/"manifest.json",manifest)
    verify_data(root,doc)
    print("Verified 96 training and 24 validation trajectories",flush=True)


if __name__=="__main__":
    main()
