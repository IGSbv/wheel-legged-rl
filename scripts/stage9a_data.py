"""Freeze and collect auditable Stage 9A trajectories with the Stage 8.1 teacher."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from controllers.command_imitation import (
    ACTION_SCALE_NM, FEATURES, FEATURE_VERSION, HOLD_GAIN_NM_M, SCALE, ReferenceBlend, feature_vector,
)
from controllers.reference_tracking import Reference
from rl.provenance import mjcf_hash
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as teacher

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/"docs/stage9a/protocol_v1.json"
VERSION = "stage9a-tracking-imitation-v1"
OLDER = ROOT/"runs/stage8_1_release.uhYHORhB"
OLD_SUITE = "87d146ae488a70d68be85559a6cbd85f87b8986a4bf48e729ef2576678c223d3"
SPLIT_COUNTS = {"train":6,"validation":2,"confirmation":2}
CATEGORIES = ("stationary","cruise","stop","reversal","position_hold","return_origin",
              "pitch_disturbance","velocity_disturbance")
PHASES = ("stationary","ramp","cruise","braking","reversal","hold_entry","hold")
SOURCE_PATHS = (
    "scripts/stage9a_data.py", "controllers/command_imitation.py",
    "scripts/run_stage8.py", "scripts/run_stage8_1.py", "controllers/reference_tracking.py",
    "controllers/hold_position_tracking.py", "controllers/balance_controller.py",
    "rl/policies/lqr_policy.py", "rl/envs/wheel_legged_balance.py", "rl/reset_distribution.py",
    "rl/success_criteria.py",
)


def source():
    return phys.canonical_digest({p:phys.sha256_file(ROOT/p) for p in SOURCE_PATHS})


def profile(part, category, variant, identity):
    rng = np.random.default_rng(900_000 + identity)
    name = f"{part}_{category}_{variant:02}"
    sign = 1 if variant % 2 == 0 else -1
    x = float(rng.uniform(-.039,.039))
    pitch = float(rng.uniform(-1.05,1.05))
    speed = sign*float(rng.uniform(.085,.142))
    reverse = -sign*float(rng.uniform(.087,.142))
    initial_speed = 0.
    ref_x = None
    start = 12 + identity
    switch = start + int(rng.integers(438,536))
    distance = sign*float(rng.uniform(.35,.50))
    cruise = None
    if category == "stationary":
        steps, commands = 730+identity, [(start,"speed",0.)]
        ref_x = x + float(rng.uniform(-.007,.007))
    elif category == "cruise":
        steps, commands = 1050+identity, [(start,"speed",speed)]
        cruise = [steps-175,steps,speed]
    elif category == "stop":
        steps, commands = switch+1050, [(start,"speed",speed),(switch,"speed",0.)]
    elif category == "reversal":
        end = switch + 595 + identity//4
        steps, commands = end+1010, [(start,"speed",speed),(switch,"speed",reverse),(end,"speed",0.)]
        cruise = [end-140,end,reverse]
    elif category == "position_hold":
        distance = distance if (variant//2+identity//8)%2 else .12*sign
        target = x+distance+sign*identity*.00001
        steps, commands = start+1550, [(start,"position",target)]
    elif category == "return_origin":
        end = start+1160+identity
        steps, commands = end+1390, [(start,"position",distance),(end,"position",0.)]
    else:
        if category == "pitch_disturbance":
            pitch = sign*float(rng.uniform(1.65,2.66))
            initial_speed = sign*float(rng.uniform(.008,.032))
        elif category == "velocity_disturbance":
            initial_speed = -sign*float(rng.uniform(.023,.047))
        else:
            raise ValueError(f"Unknown Stage 9A scenario {category}")
        steps, commands = switch+1080, [(start,"speed",speed),(switch,"speed",0.)]
    return {**phys.scenario(name,steps,commands,x=x,pitch=pitch,speed=initial_speed,
                            reference_x=ref_x,cruise=cruise),"category":category}


def historical():
    older = teacher.original_suite()
    newer = teacher.read(ROOT/"docs/stage8_1/confirmation_v1.json")
    if (newer["sha256"] != OLD_SUITE or phys.canonical_digest(newer["payload"]) != OLD_SUITE
            or newer["payload"]["model_sha1"] != mjcf_hash() or newer["payload"]["settings"] != teacher.setting(HOLD_GAIN_NM_M)
            or newer["payload"]["acceptance"] != older["payload"]["acceptance"]):
        raise ValueError("Stage 8.1 historical settings or suite fingerprint changed")
    return older,newer


def validate_splits(splits):
    if set(splits) != set(SPLIT_COUNTS):
        raise ValueError("Incorrect named partitions")
    all_names, all_starts, all_commands, all_seeds = set(),set(),set(),set()
    for bundle in historical():
        for row in bundle["payload"]["scenarios"]:
            all_starts.add(tuple(row["initial"]["qpos"]+row["initial"]["qvel"]))
            all_commands.add(phys.canonical_digest(row["profile"]["commands"]))
    for part, count in SPLIT_COUNTS.items():
        records = splits[part]
        if len(records) != count*len(CATEGORIES):
            raise ValueError(f"Incorrect trajectory count for {part}")
        for row in records:
            p = row["profile"]
            key = tuple(row["initial"]["qpos"]+row["initial"]["qvel"])
            command_sig = phys.canonical_digest(p["commands"])
            if (p["name"] in all_names or key in all_starts or command_sig in all_commands
                    or row["seed"] in all_seeds or not np.isfinite(key).all()):
                raise ValueError(f"Shared or invalid split start or schedule at {p['name']}")
            all_names.add(p["name"])
            all_starts.add(key)
            all_commands.add(command_sig)
            all_seeds.add(row["seed"])
        counts = {category:sum(row["profile"]["category"]==category for row in records) for category in CATEGORIES}
        if set(counts.values()) != {count}:
            raise ValueError(f"Unbalanced profile categories in {part}")


def freeze(path):
    index = 0
    splits = {}
    for part,count in SPLIT_COUNTS.items():
        case_profiles = []
        seed = 904_000+index
        for category in CATEGORIES:
            for variant in range(count):
                case_profiles.append(profile(part,category,variant,index))
                index += 1
        splits[part] = teacher.freeze_records(case_profiles,seed)
    validate_splits(splits)
    payload = {
        "version":VERSION,"feature_version":FEATURE_VERSION,"feature_names":FEATURES,"scale":SCALE,
        "source_sha256":source(),"model_sha1":mjcf_hash(),"historical_sha256":OLD_SUITE,
        "teacher":teacher.setting(HOLD_GAIN_NM_M),"acceptance":phys.ACCEPTANCE,"limits":phys.LIMITS,
        "splits":splits,
    }
    bundle = {"payload":payload,"sha256":phys.canonical_digest(payload)}
    phys.write_json(path,bundle)
    print(bundle["sha256"],flush=True)


def load_protocol(path=PROTOCOL):
    bundle = teacher.read(path)
    data = bundle["payload"]
    if (bundle["sha256"] != phys.canonical_digest(data) or data["version"] != VERSION
            or data["feature_version"] != FEATURE_VERSION or data["feature_names"] != list(FEATURES)
            or data["scale"] != list(SCALE) or data["source_sha256"] != source()
            or data["model_sha1"] != mjcf_hash() or data["historical_sha256"] != OLD_SUITE
            or data["teacher"] != teacher.setting(HOLD_GAIN_NM_M)
            or data["acceptance"] != phys.ACCEPTANCE or data["limits"] != phys.LIMITS):
        raise ValueError("Protocol pairing mismatch")
    validate_splits(data["splits"])
    return bundle


def annotations(raw, *, teacher_commands=False):
    """Build features and regime labels from the pre-action evidence."""
    p = raw["profile"]
    commands = {c[0]:tuple(c) for c in p["commands"]}
    active = (-1,"initial_hold",0.)
    reversal = False
    hold_time = 0.
    moved = False
    prev_hold = True
    clock = ReferenceBlend()
    x, y, strata, audit = [], [], [], []
    for tick,(sample,control) in enumerate(zip(raw["samples"][:-1],raw["controls"],strict=True)):
        ref = Reference(**sample["reference"])
        if tick in commands:
            active = commands[tick]
            reversal = active[1]=="speed" and active[2]*ref.vx_m_s < 0.
        blend = clock.update(ref)
        if ref.holding:
            if not prev_hold:
                hold_time = ref.time_s
            phase = "stationary" if not moved else ("hold_entry" if ref.time_s-hold_time < .50 else "hold")
        elif reversal and ref.vx_m_s != active[2]:
            phase = "reversal"
        elif ref.ax_m_s2 != 0.:
            phase = "braking" if active[2]==0. or ref.vx_m_s*ref.ax_m_s2 < 0. else "ramp"
        else:
            phase = "cruise"
        moved |= not ref.holding
        prev_hold = ref.holding
        if control["blend"] != blend:
            raise ValueError(f"Causal blend mismatch at tick {tick}")
        x.append(feature_vector(control["observation"],ref,blend))
        target = control["action"]
        if not np.isfinite(target) or not abs(target)<=1. or target*ACTION_SCALE_NM != control["cmd_nm"]:
            raise ValueError(f"Invalid teacher or student action alignment at tick {tick}")
        y.append(target)
        strata.append(PHASES.index(phase))
        audit.append({"tick":tick,"phase":phase,"command":list(active),
                      "category":p.get("category",p["name"]),"action_nm":control["cmd_nm"]})
        if teacher_commands and control.get("supplement_nm") is None:
            raise ValueError("Teacher control evidence missing")
    return (np.asarray(x,dtype=np.float32),np.asarray(y,dtype=np.float32),
            np.asarray(strata,dtype=np.uint8),audit)


def trace_digest(raw):
    return phys.canonical_digest(raw)


def archive(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def save_trace(path, raw):
    with gzip.open(path,"xt",compresslevel=3) as f:
        json.dump(raw,f,separators=(",",":"),allow_nan=False)


def collect(item):
    part, index, case, directory = item
    name = case["profile"]["name"]
    raw = teacher.simulate(case,HOLD_GAIN_NM_M)
    metrics = teacher.metrics(raw,case,HOLD_GAIN_NM_M,phys.ACCEPTANCE)
    x,y,phase,annotated = annotations(raw,teacher_commands=True)
    raw["imitation_samples"] = annotated
    path = directory/part/f"{name}.json.gz"
    save_trace(path,raw)
    if (not metrics["passed"] or any(metrics[k] for k in
             ("saturation_steps","unload_cycles","torso_contact","leg_contact","terminated"))):
        raise ValueError(f"Teacher demonstration outside verified task envelope: {name}, {metrics['reasons']}")
    return {"part":part,"index":index,"name":name,"trace_digest":trace_digest(raw),"sha256":phys.sha256_file(path),
            "steps":len(x),"category":case["profile"]["category"],"metrics":metrics}, (x,y,phase)


def compact_digest(arrays):
    return phys.canonical_digest({
        key:[arr.dtype.str,list(arr.shape),hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()]
        for key,arr in arrays.items()
    })


def split_arrays(parts):
    features,targets,phases,ids,ticks = [],[],[],[],[]
    for index,(x,y,phase) in enumerate(parts):
        features.append(x)
        targets.append(y)
        phases.append(phase)
        ids.append(np.full(len(x),index,dtype=np.int16))
        ticks.append(np.arange(len(x),dtype=np.int32))
    return dict(zip(("x","y","phase","trajectory","tick"),
                    map(np.concatenate,(features,targets,phases,ids,ticks)),strict=True))


def generate(path, plan=PROTOCOL):
    bundle = load_protocol(plan)
    path.mkdir()
    inventory = {}
    with ProcessPoolExecutor(4) as pool:
        for part in ("train","validation"):
            records = bundle["payload"]["splits"][part]
            (path/part).mkdir()
            work = [(part,index,record,path) for index,record in enumerate(records)]
            output = list(pool.map(collect,work,chunksize=1))
            rows, parts = zip(*output,strict=True)
            arrays = split_arrays(parts)
            part_file = path/f"{part}.npz"
            np.savez_compressed(part_file,**arrays)
            inventory[part] = {"rows":list(rows),"arrays_sha256":compact_digest(arrays),
                               "file_sha256":phys.sha256_file(part_file),
                               "samples":len(arrays["x"]),
                               "phase_counts":dict(zip(PHASES,np.bincount(arrays["phase"],
                                               minlength=len(PHASES)).tolist(),strict=True))}
            print(part, inventory[part]["samples"], inventory[part]["phase_counts"],flush=True)
    descriptor = {"version":VERSION,"protocol_sha256":bundle["sha256"],"source_sha256":source(),
                  "model_sha1":mjcf_hash(),"inventory":inventory}
    phys.write_json(path/"manifest.json",{"payload":descriptor,"sha256":phys.canonical_digest(descriptor)})


def verify_dataset(path, *, deep=False):
    protocol = load_protocol()
    descriptor = teacher.read(path/"manifest.json")
    payload = descriptor["payload"]
    if (phys.canonical_digest(payload) != descriptor["sha256"] or payload["version"] != VERSION
            or payload["protocol_sha256"] != protocol["sha256"] or payload["source_sha256"] != source()
            or payload["model_sha1"] != mjcf_hash() or set(payload["inventory"]) != {"train","validation"}):
        raise ValueError("Dataset manifest does not match the current protocol")
    data = {}
    for part in ("train","validation"):
        spec = payload["inventory"][part]
        file = path/f"{part}.npz"
        if spec["file_sha256"] != phys.sha256_file(file):
            raise ValueError(f"Dataset file mismatch: {part}")
        with np.load(file,allow_pickle=False) as npz:
            arrays = {key:npz[key] for key in npz.files}
        if compact_digest(arrays) != spec["arrays_sha256"] or len(arrays["x"]) != spec["samples"]:
            raise ValueError("Corrupt dataset arrays")
        records = protocol["payload"]["splits"][part]
        row_inventory = spec["rows"]
        if len(records) != len(row_inventory):
            raise ValueError("Trajectory inventory differs from frozen split")
        packed = []
        for index,(row,record) in enumerate(zip(row_inventory,records,strict=True)):
            path_j = path/part/f'{row["name"]}.json.gz'
            if (row["name"] != record["profile"]["name"] or row["part"] != part or row["index"] != index
                    or row["steps"] != record["profile"]["steps"] or row["sha256"] != phys.sha256_file(path_j)):
                raise ValueError("Dataset ordering or trace digest changed")
            if deep:
                raw = archive(path_j)
                x,y,phase,annotated = annotations(raw,teacher_commands=True)
                if (raw["imitation_samples"] != annotated or trace_digest(raw) != row["trace_digest"]
                        or teacher.metrics(raw,record,HOLD_GAIN_NM_M,phys.ACCEPTANCE) != row["metrics"]):
                    raise ValueError(f"Pre-action trace validation failed at {row['name']}")
                packed.append((x,y,phase))
        if deep:
            for key,expected in split_arrays(packed).items():
                np.testing.assert_array_equal(arrays[key],expected)
        data[part] = arrays
    return descriptor,data


def audit(path, output):
    bundle, data = verify_dataset(path,deep=True)
    protocol = load_protocol()
    regenerated = 0
    for part in ("train","validation"):
        cases = protocol["payload"]["splits"][part]
        stride = SPLIT_COUNTS[part]
        for case in cases[::stride]:
            original = archive(path/part/f'{case["profile"]["name"]}.json.gz')
            new = teacher.simulate(case,HOLD_GAIN_NM_M)
            new["imitation_samples"] = annotations(new,teacher_commands=True)[3]
            if new != original:
                raise ValueError("Teacher regeneration changed a representative trajectory")
            regenerated += 1
    phases = {}
    for part, arrays in data.items():
        counts = np.bincount(arrays["phase"],minlength=len(PHASES))
        if min(counts) <= 0:
            raise ValueError("Missing temporal command regime")
        phases[part] = dict(zip(PHASES,counts.tolist(),strict=True))
    phys.write_json(output,{"status":"PASS","dataset_sha256":bundle["sha256"],"source_sha256":source(),
                           "full_label_verification":sum(len(a["y"]) for a in data.values()),
                           "representative_regenerations":regenerated,"phase_counts":phases})
    print("Verified all labels; regenerated",regenerated,"complete teacher trajectories",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","collect","audit"))
    parser.add_argument("path",type=Path)
    parser.add_argument("--audit-output",type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.path)
    elif args.mode == "collect":
        generate(args.path)
    else:
        if args.audit_output is None:
            parser.error("audit requires --audit-output")
        audit(args.path,args.audit_output)


if __name__ == "__main__":
    main()
