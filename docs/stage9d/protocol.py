"""Freeze the targeted startup-hold data and unseen evaluation protocol."""

from pathlib import Path

from docs.stage9c import evaluate as prior_eval
from docs.stage9c import protocol as stage9c
from rl import stage9b
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy

ROOT = stage9c.ROOT
BUNDLE = ROOT/"docs/stage9d/protocol_v1.json"
C_ROOT = ROOT/"runs/stage9c_recovery.RjFaYovq"
SEEDS = (72, 73, 74)
BASE = dict(zip(SEEDS,(66,67,68),strict=True))
CATEGORIES = ("still","inward","outward","threshold","then_move","normal")
SPLITS = {"train":96,"validation":24,"independent":32}
H_CFG = {"hold_cap_nm":.170}


def historical():
    c = prior_eval.suite()
    stage9b_success = [r for r in c["stage9b_other"]]
    return {**{group:c[group] for group in prior_eval.HISTORIC},
            "stage9b_preserved":stage9b_success,
            "known_holds":[r for r in c["diagnostics"] if "offtarget_hold" in r["profile"]["name"]],
            "stage9c_holds":[r for r in c["independent"] if r["profile"]["stratum"]=="hold"],
            "stage9c_nominal":[r for r in c["independent"] if r["profile"]["stratum"]=="preservation"]}


def prior_cases():
    c = prior_eval.suite()
    cases = [r for group in c.values() for r in group]
    cases += stage9b.runs9a()["payload"]["splits"]["train"]
    cases += legacy.read(C_ROOT/"demonstration_examples/protocol.json")["records"]
    return cases


def profiles(split):
    cases=[]
    independent = split=="independent"
    repeats = 8 if split=="train" else 2
    sections = ("hold","preserve") if independent else CATEGORIES
    shift = {"train":0.,"validation":.00047,"independent":.00091}[split]
    tag = {"train":0,"validation":1,"independent":2}[split]
    for side, sign in (("positive",1.), ("negative",-1.)):
        for kind_index, kind in enumerate(sections):
            for j in range(8 if independent else repeats):
                reference = sign*(.0037 + .00033*kind_index + shift)
                real_kind = (("still","outward","inward","threshold","outward","then_move","inward","then_move")[j]
                             if kind=="hold" else "normal" if kind=="preserve" else kind)
                u = (j+.55)/(8 if independent or split=="train" else 2)
                x_error = .0365 + .024*u + .00039*kind_index + shift
                speed = 0.
                pitch = -.44-1.01*u + .023*kind_index
                start_tick = 75 + 6*j + 8*kind_index + 17*tag + 2*(sign<0)
                duration = 1480 + 23*j + 9*kind_index + 7*tag + 5*(sign<0)
                command = [(start_tick,"speed",0.)]
                if real_kind=="inward":
                    speed = -.003 - .020*u
                if real_kind=="outward":
                    speed = .037 + .049*u
                if real_kind=="threshold":
                    x_error = .03475 + .0066*u + shift
                    speed = .019 + .019*u
                    pitch = -.45-.35*u
                if real_kind=="then_move":
                    speed = .033 + .035*u
                    travel = sign * (.073+.024*u)
                    travel_tick = 950+11*j+13*tag
                    command += [(travel_tick,"speed",travel),(travel_tick+285+j,"speed",0.)]
                    duration = 1960 + 12*j + 7*tag
                if real_kind=="normal":
                    x_error = .006 + .010*u + shift
                    pitch = -.60 + 1.60*u
                    speed = .005 + .009*u
                    drive = sign*(.067+.038*u)
                    variant = j%4
                    if variant in (1,2):
                        command = [(start_tick,"speed",drive)]
                        if variant==2:
                            command.append((start_tick+540,"speed",-drive))
                        command.append((start_tick+930+2*j,"speed",0.))
                        duration = 1830+13*j
                    elif variant==3:
                        command = [(start_tick,"position", sign*(.19+.08*u)),
                                   (start_tick+875+2*j,"position",reference)]
                        duration = 2040+13*j
                name = f"stage9d_{split}_{kind}_{side}_{j+1:02}"
                profile = phys.scenario(name, duration, command, x=reference+sign*x_error,
                            pitch=sign*pitch, speed=sign*speed, reference_x=reference)
                cases.append({**profile,"stratum":kind,"family":real_kind,"side":side})
    return cases


def pair(record):
    ini = record["initial"]
    return tuple(ini["qpos"]+ini["qvel"]), phys.canonical_digest(record["profile"]["commands"])


def check_unique(splits):
    history = list(map(pair,prior_cases()))
    states,commands = map(set,zip(*history,strict=True))
    for scope,records in splits.items():
        if len(records)!=SPLITS[scope]:
            raise ValueError(f"Unbalanced Stage 9D count for {scope}")
        for row in records:
            state, command = pair(row)
            if state in states or command in commands:
                raise ValueError(f"Repeated experiment state or schedule {row['profile']['name']}")
            states.add(state)
            commands.add(command)


def dependencies():
    names = ("docs/stage9d/protocol.py","docs/stage9c/controller.py","docs/stage9c/replay.py",
             "docs/stage9c/confirmation_v1.json","docs/stage9b/confirmation_v1.json",
             "controllers/command_imitation.py","scripts/run_stage8.py","rl/envs/wheel_legged_balance.py")
    return {name:phys.sha256_file(ROOT/name) for name in names}


def freeze():
    history = prior_cases()
    used = {pair(record)[1] for record in history}
    splits={}
    for i,split in enumerate(SPLITS):
        items=profiles(split)
        for entry in items:
            commands=entry["commands"]
            while phys.canonical_digest(commands) in used:
                # Delay the first planned arrival by one tick if a complete
                # schedule already exists. No dynamics inform this adjustment.
                commands[0][0] += 1
            used.add(phys.canonical_digest(commands))
        splits[split] = legacy.freeze_records(items,945100+i*1000)
    check_unique(splits)
    p = {"version":"stage9d-hold-v1","source_sha256":dependencies(),"model_sha1":stage9b.mjcf_hash(),
         "expert":H_CFG,"base_actors":{str(seed):stage9b.BC_HASHES[BASE[seed]] for seed in SEEDS},
         "acceptance":phys.ACCEPTANCE,"limits":phys.LIMITS,"splits":splits,
         "partition_hashes":{name:phys.canonical_digest(rows) for name,rows in splits.items()}}
    phys.write_json(BUNDLE,{"payload":p,"sha256":phys.canonical_digest(p)})


def load():
    doc=legacy.read(BUNDLE)
    p=doc["payload"]
    if (doc["sha256"]!=phys.canonical_digest(p) or p["version"]!="stage9d-hold-v1"
            or p["source_sha256"]!=dependencies() or p["model_sha1"]!=stage9b.mjcf_hash()
            or p["expert"]!=H_CFG or p["acceptance"]!=phys.ACCEPTANCE or p["limits"]!=phys.LIMITS
            or p["base_actors"]!={str(s):stage9b.BC_HASHES[BASE[s]] for s in SEEDS}
            or p["partition_hashes"]!={key:phys.canonical_digest(rows) for key,rows in p["splits"].items()}):
        raise ValueError("Frozen Stage 9D protocol changed")
    check_unique(p["splits"])
    return doc
