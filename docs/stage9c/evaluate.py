"""Release gating, paired Stage 9C evaluation and demonstration eligibility."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from docs.stage9c import candidates, protocol, replay
from docs.stage9c.controller import RecoveryLQR, RecoverySettings
from rl import stage9b
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.run_stage9b import load_bundle
from scripts.stage9a_data import archive

SOURCE = (
    "docs/stage9c/controller.py", "docs/stage9c/candidates.py", "docs/stage9c/replay.py",
    "docs/stage9c/evaluate.py", "docs/stage9c/local_modes.py", "docs/stage9c/offline.py",
    "docs/stage9c/diagnose.py", "tests/test_stage9c.py",
)
HISTORIC = ("validation", "historical_regression", "historical_confirmation", "confirmation")
ARCHIVED_GROUPS = (*HISTORIC, "diagnostics", "stage9b_other")


def sources():
    return {name:phys.sha256_file(protocol.ROOT / name) for name in SOURCE}


def verify_items(run):
    for name, count in (("stage8_1_audit.log",162),("stage9a_audit.log",472),("stage9b_audit.log",1345)):
        if sum(line.endswith(": OK") for line in (run/name).read_text().splitlines()) != count:
            raise ValueError(f"Historical checksum audit incomplete: {name}")
    for log in ("physics","rl","stationary"):
        if (run/f"{log}.exit").read_text().strip() != "0":
            raise ValueError(f"Required {log} suite did not pass")
    for raw, fragment in (("physics","71 passed"),("rl","230 passed")):
        if fragment not in (run/f"{raw}.log").read_text():
            raise ValueError(f"Unexpected {raw} inventory")
    stat = legacy.read(run/"stationary_parity.json")
    if sum(r["states"] for r in stat["groups"].values()) != 239:
        raise ValueError("Stationary parity does not contain all 239 states")
    diag = legacy.read(run/"diagnosis/summary.json")["cases"]
    if {d["name"] for d in diag} != set(protocol.DIAGNOSTIC_NAMES) or not all(d["exact_archive_parity"] for d in diag):
        raise ValueError("Historical physical reconstruction failed")
    offline = legacy.read(run/"offline/summary.json")
    if {d["name"] for d in offline} != set(protocol.DIAGNOSTIC_NAMES) or not all(d["exact_action_tape_replay"] for d in offline):
        raise ValueError("Noncausal evidence does not cover all four cases")
    for row in diag+offline:
        if phys.sha256_file(Path(row["trace"])) != row["trace_sha256"]:
            raise ValueError("Diagnostic evidence changed")
    if not (run/"independent_preflight_review.txt").read_text().startswith("PASS"):
        raise ValueError("Independent preflight review is missing")
    settings = legacy.read(run/"development/summary.json")
    for row in settings["results"]:
        if phys.sha256_file(Path(row["trace"])) != row["sha256"]:
            raise ValueError("Development trace changed")
    selection, scores = candidates.choose(settings["results"])
    if (settings["suite_sha256"] != protocol.load()["sha256"]
            or settings["settings"] != {n:asdict(s) for n,s in candidates.CANDIDATES.items()}
            or selection != settings["selection"] or scores != settings["selection_scores"]
            or not all(selection.values())):
        raise ValueError("Missing or inconsistent development selection")
    return selection


def release_proof(run):
    selection = verify_items(run)
    evidence_files = ("stage8_1_audit.log","stage9a_audit.log","stage9b_audit.log","physics.log","rl.log",
                      "stationary_parity.json","diagnosis/summary.json","offline/summary.json",
                      "development/summary.json","local_modes.json","independent_preflight_review.txt")
    return {"status":"GO", "selection":selection, "suite_sha256":protocol.load()["sha256"],
            "source_sha256":sources(), "stage9b_source_sha1":stage9b.source_hash(),
            "acceptance":phys.ACCEPTANCE, "limits":phys.LIMITS,
            "config_sha256":phys.canonical_digest({n:asdict(candidates.CANDIDATES[v]) for n,v in selection.items()}),
            "files":{p:phys.sha256_file(run/p) for p in evidence_files}}


def suite():
    history = stage9b.historical_records()
    protocol_v1 = protocol.load()
    diag = protocol.diagnostics()
    others = [row for row in load_bundle()["payload"]["independent"]
              if row["profile"]["name"] not in protocol.DIAGNOSTIC_NAMES]
    return {**history, "diagnostics": diag, "stage9b_other":others,
            "development":protocol_v1["payload"]["development"],
            "independent":protocol_v1["payload"]["independent"]}


def controller(label, settings, radius):
    if label == "bc_66":
        return replay.FrozenBC(66)
    if label == "teacher":
        return candidates.make("teacher",radius)
    return RecoveryLQR(radius,settings)


def baseline_source(label, group, name):
    scope = "stage9b" if group not in HISTORIC else group
    ledger = legacy.read(protocol.STAGE9B/"evaluation"/label/"results.json")
    rows = [r for r in ledger["groups"][scope] if r["name"] == name]
    if len(rows) != 1:
        raise ValueError("Historical replay does not have the required case")
    row = rows[0]
    path = Path(row["path"])
    if phys.sha256_file(path) != row["sha256"]:
        raise ValueError("Historical trace digest changed")
    return path, row


def execute(task):
    label, settings, group, record, out = task
    name = record["profile"]["name"]
    if group in ARCHIVED_GROUPS and label in ("teacher","bc_66"):
        path, archived = baseline_source(label,group,name)
        raw = archive(path)
        if any(raw[k] != record[k] for k in ("profile","seed","initial")):
            raise ValueError("Archived comparison start or command changed")
        raw["predict_timing_us"] = None
        metrics = replay.add_metrics(raw,phys.tracking_metrics(raw))
        if any(metrics[k] != v for k,v in archived["metrics"].items() if k in metrics):
            raise ValueError("Historical grading changed")
        reused = True
    else:
        raw = replay.simulate(record,lambda radius:controller(label,settings,radius),
                              detailed=(group=="diagnostics"))
        raw["stage9c"] = {"controller":label,"group":group,"settings":asdict(settings),
                          "case":name}
        path = out/label/group/f"{name}.json.gz"
        replay.save(path,raw)
        metrics = replay.score(raw,record)
        reused = False
    return {"label":label,"group":group,"name":name,"passed":metrics["passed"],"metrics":metrics,
            "trace":str(path),"sha256":phys.sha256_file(path),"archive_reused":reused}


def package_jobs(out, groups, settings):
    tasks=[]
    for label,cfg in settings.items():
        for group,records in groups.items():
            (out/label/group).mkdir(parents=True)
            tasks.extend((label,cfg,group,r,out) for r in records)
    # Chunk by label and partition, so archive checks and CPU simulators are isolated.
    with ProcessPoolExecutor(4) as pool:
        rows=[]
        for row in pool.map(execute,tasks):
            rows.append(row)
            print(row["label"],row["group"],row["name"],row["passed"],flush=True)
    return rows


def decision(rows, case_groups):
    lookup = {(r["label"],r["group"],r["name"]):r["metrics"] for r in rows}
    by = {(g,r["profile"]["name"]):r for g,rr in case_groups.items() for r in rr}
    labels = sorted({r["label"] for r in rows} - {"teacher","bc_66"})
    result = {}
    for label in labels:
        baseline_losses, nominal_losses = [], []
        gains = {"diagnostics":[],"independent":[],"development":[],"stage9b_other":[]}
        physical_valid = True
        all_invalid = 0
        max_median, max_p99, worst, late = 0.,0.,0.,0
        counts = Counter()
        for group,name in by:
            m = lookup[label,group,name]
            old = lookup["teacher",group,name]
            passed = m["passed"]
            counts[group] += int(passed)
            all_invalid += m["invalid_evidence"]
            t = m["predict_timing_us"]
            max_median, max_p99, worst = (max(max_median,t["median"]),max(max_p99,t["p99"]),
                                        max(worst,t["maximum"]))
            late += t["above_10ms"]
            physical_valid &= (m["survived"] and m["invalid_evidence"]==0
                               and m["pitch_peak_deg"]<=5.
                               and min(m["min_left_n"],m["min_right_n"])>=25.
                               and not (m["torso_contact"] or m["leg_contact"])
                               and m["saturation_steps"]==0)
            if old["passed"] and not passed:
                baseline_losses.append({"group":group,"name":name,"reasons":m["reasons"]})
                if group in HISTORIC or by[group,name]["profile"].get("stratum")=="preservation":
                    nominal_losses.append(name)
            if not old["passed"] and passed and group in gains:
                gains[group].append(name)
        qualified = []
        for kind in ("hold","outward"):
            historical = [n for n in gains["diagnostics"] if kind in n]
            novel = [n for n in gains["independent"] if by["independent",n]["profile"]["stratum"]==kind]
            signs = {by["independent",n]["profile"]["start"]["x_m"]>0. for n in novel}
            if (len(historical)==2 and len(signs)==2 and not nominal_losses and not baseline_losses
                    and physical_valid and max_p99<10000. and all_invalid==0):
                qualified.append(kind)
        result[label] = {"passes":dict(counts),"gains":gains,"baseline_losses":baseline_losses,
                         "nominal_losses":nominal_losses,"physically_valid_all":physical_valid,
                         "qualifying_classes":qualified,
                         "timing_us":{"max_of_medians":max_median,"max_of_p99":max_p99,
                                      "worst_observed":worst,"cycles_above_10ms":late}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("release","evaluate"))
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    proof = release_proof(args.run)
    if args.mode=="release":
        phys.write_json(args.run/"release.json",proof)
        print("GO",proof["selection"],flush=True)
        return
    if proof != legacy.read(args.run/"release.json"):
        raise ValueError("The independent release proof changed")
    out = args.run/"evaluation"
    out.mkdir()
    selected = {kind:candidates.CANDIDATES[label] for kind,label in proof["selection"].items()}
    settings = {"teacher":RecoverySettings(),"bc_66":RecoverySettings(),**selected}
    groups = suite()
    rows = package_jobs(out,groups,settings)
    outcome = decision(rows,groups)
    if "hold" in outcome["hold"]["qualifying_classes"] and "outward" in outcome["outward"]["qualifying_classes"]:
        joint = RecoverySettings(**{k:v for cfg in selected.values()
                                    for k,v in asdict(cfg).items() if v})
        rows.extend(package_jobs(out,groups,{"combined":joint}))
        settings["combined"] = joint
        outcome = decision(rows,groups)
    phys.write_json(out/"summary.json",{"status":"COMPLETED","release_sha256":phys.sha256_file(args.run/"release.json"),
                    "suite_sha256":proof["suite_sha256"],"settings":{n:asdict(s) for n,s in settings.items()},
                    "decision":outcome,"rows":rows})
    print(outcome,flush=True)


if __name__=="__main__":
    main()
