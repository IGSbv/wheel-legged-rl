"""Frozen physical recovery cases and provenance for Stage 9C."""

from pathlib import Path

from rl import stage9b as previous
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.run_stage9b import load_bundle

ROOT = Path(__file__).resolve().parents[2]
CONFIRMATION = ROOT / "docs/stage9c/confirmation_v1.json"
STAGE9B = ROOT / "runs/stage9b_pilot.Hbssbd0m"
DIAGNOSTIC_NAMES = tuple(f"recovery_{kind}_{direction}"
                         for direction in ("positive", "negative")
                         for kind in ("outward_drift", "long_offtarget_hold"))


def diagnostics():
    return [record for record in load_bundle()["payload"]["independent"]
            if record["profile"]["name"] in DIAGNOSTIC_NAMES]


def profiles(independent):
    # x, physical start speed, pitch, first command tick
    outward = (((.047, .109, 1.9, 57), (.054, .117, 2.1, 62),
                (.062, .121, 2.5, 69), (.066, .144, 2.6, 64),
                (.069, .155, 2.7, 81), (.076, .164, 3.0, 76))
               if independent else ((.048, .113, 1.7, 54), (.064, .139, 2.4, 66),
                                    (.072, .157, 2.7, 78)))
    hold = (((.041, .040, .7, 37), (.046, .069, 1.1, 51),
             (.053, .073, 1.2, 56), (.059, .078, 1.1, 46),
             (.064, .083, 1.4, 61), (.071, .087, 1.5, 55))
            if independent else ((.045, .047, .8, 39), (.057, .074, 1.05, 53),
                                 (.068, .085, 1.3, 66)))
    prefix = "confirm" if independent else "dev"
    cases = []

    def add(group, suffix, ticks, commands, **start):
        case = phys.scenario(f"{prefix}_{group}_{suffix}", ticks, commands, **start)
        cases.append({**case, "stratum": group})

    for sign, side in ((1, "positive"), (-1, "negative")):
        dtick = 2 if sign < 0 else 0
        for i, (x, speed, pitch, arrival) in enumerate(outward):
            add("outward", f"{side}_{i+1}", 1785 + i * 19,
                [(arrival + dtick, "speed", -sign * (.075 + .003 * i)),
                 (633 + 11 * i + dtick, "speed", 0.)],
                x=sign*x, speed=sign*speed, pitch=sign*pitch, reference_x=0.)
        for i, (x, speed, pitch, arrival) in enumerate(hold):
            reference = sign * (.004 + .001 * i)
            add("hold", f"{side}_{i+1}", 2115 + i * 11,
                [((96 + 6 * i if independent else arrival) + dtick, "speed", 0.)], x=sign*x, speed=sign*speed,
                pitch=-sign*pitch, reference_x=reference)
        count = 6 if independent else 3
        for i in range(count):
            x = sign * ((-.019 if independent else -.031) + .007 * i)
            speed = sign * (.066 + .013 * i + (.002 if independent else .004))
            ticks = 1565 + 67 * i
            arrival = (32 if independent else 24) + 5 * i + dtick
            start = {"x": x, "pitch": sign * (.41 + .24 * i),
                     "speed": sign * (.010 + .002 * i)}
            if i == 0:
                commands = [(arrival, "speed", 0.)]
            elif i in (1, 2):
                commands = [(arrival, "speed", speed), (491 + 13 * i + dtick, "speed", 0.)]
            elif i in (3, 4):
                commands = [(arrival, "speed", speed), (529 + 15 * i + dtick, "speed", -speed),
                            (997 + 11 * i, "speed", 0.)]
            else:
                commands = [(arrival, "position", sign*.268), (997 + dtick, "position", 0.)]
            add("preservation", f"{side}_{i+1}", ticks, commands, **start)
    return cases


def provenance():
    paths = ("docs/stage9c/protocol.py", "scripts/run_stage8.py", "scripts/run_stage8_1.py",
             "docs/stage9b/confirmation_v1.json", "controllers/reference_tracking.py",
             "controllers/hold_position_tracking.py", "rl/envs/wheel_legged_balance.py")
    return {path: phys.sha256_file(ROOT / path) for path in paths}


def freeze(path):
    previous_groups = previous.historical_records()
    prior = [r for rows in previous_groups.values() for r in rows]
    prior += previous.runs9a()["payload"]["splits"]["train"]
    prior += load_bundle()["payload"]["independent"]
    dev = legacy.freeze_records(profiles(False), 934100)
    confirm = legacy.freeze_records(profiles(True), 934200)
    starts = {tuple(r["initial"]["qpos"] + r["initial"]["qvel"]) for r in prior}
    schedules = {phys.canonical_digest(r["profile"]["commands"]) for r in prior}
    for record in dev + confirm:
        start = tuple(record["initial"]["qpos"] + record["initial"]["qvel"])
        schedule = phys.canonical_digest(record["profile"]["commands"])
        if start in starts or schedule in schedules:
            raise ValueError(f"Duplicate frozen start or command schedule: {record['profile']['name']}")
        starts.add(start)
        schedules.add(schedule)
    payload = {"version": "stage9c-recovery-v1", "source_sha256": provenance(),
               "mjcf_sha1": previous.mjcf_hash(), "acceptance": phys.ACCEPTANCE,
               "limits": phys.LIMITS, "development": dev, "independent": confirm}
    doc = {"sha256": phys.canonical_digest(payload), "payload": payload}
    phys.write_json(path, doc)
    return doc


def load():
    doc = legacy.read(CONFIRMATION)
    p = doc["payload"]
    if (doc["sha256"] != phys.canonical_digest(p) or p["version"] != "stage9c-recovery-v1"
            or p["source_sha256"] != provenance() or p["mjcf_sha1"] != previous.mjcf_hash()
            or p["acceptance"] != phys.ACCEPTANCE or p["limits"] != phys.LIMITS):
        raise ValueError("Stage 9C frozen protocol changed")
    return doc
