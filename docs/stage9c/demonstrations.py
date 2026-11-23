"""Export representative causal demonstrations after an authenticated pass."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from controllers.command_imitation import FEATURES, SCALE
from controllers.reference_tracking import Reference
from docs.stage9c import evaluate, protocol, replay
from docs.stage9c.controller import RecoveryLQR, RecoverySettings
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive


def export(run):
    bundle = evaluate.suite()
    summary = legacy.read(run/"evaluation/summary.json")
    release = legacy.read(run/"release.json")
    if (summary["release_sha256"] != phys.sha256_file(run/"release.json")
            or release != evaluate.release_proof(run)
            or summary["suite_sha256"] != protocol.load()["sha256"]
            or summary["decision"] != evaluate.decision(summary["rows"],bundle)):
        raise ValueError("Evaluation gate evidence does not reconcile")
    qualified = summary["decision"]["hold"]["qualifying_classes"]
    if "hold" not in qualified:
        raise ValueError("Hold demonstrations require a passing independent and preservation gate")
    settings = RecoverySettings(**summary["settings"]["hold"])
    profiles = []
    for sign, side in ((1.,"positive"),(-1.,"negative")):
        for i,(x,v,pitch,arrival) in enumerate(((.048,.061,1.16,137),(.059,.079,1.39,153))):
            profile = phys.scenario(f"demo_hold_{side}_{i+1}", 1909+97*i,
                        [(arrival+int(sign<0)*2,"speed",0.)], x=sign*x, speed=sign*v,
                        pitch=-sign*pitch, reference_x=sign*.0045)
            profiles.append({**profile,"stratum":"hold"})
    records = legacy.freeze_records(profiles,934800)
    prior = [row for rows in bundle.values() for row in rows]
    from rl.stage9b import runs9a
    prior += runs9a()["payload"]["splits"]["train"]
    for record in records:
        if any(record["initial"]==old["initial"] or
               record["profile"]["commands"]==old["profile"]["commands"] for old in prior):
            raise ValueError("Demonstration overlaps a diagnostic, training, or evaluation case")
    out = run/"demonstration_examples"
    out.mkdir()
    attempt_dir = out/"attempts"
    attempt_dir.mkdir()
    phys.write_json(out/"protocol.json",{"version":"stage9c-hold-demo-pilot-v1","records":records,
                    "evaluation_sha256":phys.sha256_file(run/"evaluation/summary.json"),
                    "acceptance":phys.ACCEPTANCE,"settings":asdict(settings)})
    outputs, attempts = [], []
    for record in records:
        name = record["profile"]["name"]
        raw = replay.simulate(record,lambda radius:RecoveryLQR(radius,settings),detailed=True)
        path = attempt_dir/f"{name}.json.gz"
        replay.save(path,raw)
        digest = phys.sha256_file(path)
        grade = replay.score(raw,record)
        attempts.append({"name":name,"trace":str(path),"sha256":digest,"metrics":grade})
        if not grade["passed"]:
            continue
        controller = RecoveryLQR(.09,settings)
        data=[]
        for i, (sample,command) in enumerate(zip(raw["samples"][:-1],raw["controls"],strict=True)):
            observation = np.asarray(command["observation"], dtype=np.float32)
            ref = Reference(**sample["reference"])
            applied = controller.predict(observation,ref)
            if float(applied[0]) != command["action"] or command["recovery"] != controller.telemetry:
                raise ValueError(f"Demonstration target or internal state misaligned at {i}")
            data.append({"tick":i,"pre_action":sample,"observation":command["observation"],
                         "stage9a_features":command["student_features"],
                         "hold_ramp":command["recovery"]["hold_blend"],"recovery":command["recovery"],
                         "normalized_action":command["action"],
                         "applied_wheel_torque_nm":[command["left_nm"],command["right_nm"]],
                         "contacts_500hz":command["substeps"]})
        sample_file = out/f"{name}.json.gz"
        replay.save(sample_file,
                    {"version":"stage9c-hold-example-v1","name":name,"strict_pass":True,
                     "source_trace":str(path),"source_trace_sha256":digest,
                     "contact_columns":raw["substep_columns"],"profile":record["profile"],
                     "initial":record["initial"],"seed":record["seed"],"settings":asdict(settings),
                     "rows":data})
        outputs.append({"path":str(sample_file),"sha256":phys.sha256_file(sample_file),"samples":len(data),
                        "source_scope":"demo_only","name":name,"strict_pass":True})
    phys.write_json(out/"manifest.json",
                    {"status":"HOLD_ONLY_READY","purpose":"representative examples, no training split",
                     "release_sha256":summary["release_sha256"],"suite_sha256":summary["suite_sha256"],
                     "stage9a_features":list(FEATURES),"stage9a_feature_scales":list(SCALE),
                     "additional_causal_feature":"startup_hold_blend_0_to_1",
                     "export_source_sha256":phys.sha256_file(Path(__file__)),
                     "demo_protocol_sha256":phys.sha256_file(out/"protocol.json"),
                     "attempts":attempts,"files":outputs})
    print("Archived",len(outputs),"state-aligned successful examples and",sum(row["samples"] for row in outputs),"ticks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    export(args.run)


if __name__=="__main__":
    main()
