"""Regrade preserved compact trials against detailed Stage 9C long-hold archives."""

import argparse
from pathlib import Path

from docs.stage9c import replay
from docs.stage9f.audit import replay_witness
from docs.stage9g import controller,execute,historical,long_hold_preservation as original,protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive


def collect(root):
    """Capture a fresh compact replay before detailed archive authentication."""
    b = protocol.load()
    method = legacy.read(root/"nomination.json")["selected"]
    frozen = legacy.read(root/"long_hold_gate.json")
    if frozen["sha256"]!=phys.canonical_digest(frozen["payload"]) or frozen["payload"]!=original.payload():
        raise ValueError("Long-hold collection contract differs")
    jobs = [("stage9c_long_hold",r,"expert",arm,protocol.RULES["clean"],0,None,"native")
            for r,_ in original.cases() for arm in ("R",method)]
    execute.run(jobs,root/"long_hold",{},b["payload"]["model"])


def main(root):
    bundle = protocol.load()
    frozen = legacy.read(root/"long_hold_gate.json")
    if frozen["sha256"]!=phys.canonical_digest(frozen["payload"]) or frozen["payload"]!=original.payload():
        raise ValueError("Long-hold inputs differ from frozen scope")
    method = legacy.read(root/"nomination.json")["selected"]
    rows = []
    folder = root/"long_hold"
    for case,prior in original.cases():
        name = case["profile"]["name"]
        archived = historical.archived_trace(prior)
        for arm in ("R",method):
            path = folder/"stage9c_long_hold"/arm/"expert"/"clean"/"0"/f"{name}.json.gz"
            raw = archive(path)
            if raw["stage9g"]!={"method":arm,"label":"expert","scope":"stage9c_long_hold"}:
                raise ValueError("Preserved physical attempt identity changed")
            replay_witness(raw)
            make = controller.factory(arm)
            execute.verify_action(raw,"expert",arm,make)
            grade = replay.score(raw,case)
            grade.update(execute.measures(raw,grade))
            if execute.fault(grade):
                raise ValueError("Long archived hold produced physical invalidity")
            witness = None
            if arm=="R":
                # The archive also captured raw qpos/qvel and all actuator
                # forces at 500 Hz. Reproduce that exact witness schema.
                detail = replay.simulate(case,make,detailed=True)
                keys = ("initial","samples","controls","terminated","truncated")
                if (any(archived[k]!=detail[k] for k in keys)
                        or tuple(archived["substep_columns"])!=tuple(detail["substep_columns"])):
                    raise ValueError("Detailed Stage 9C archive differs from original H")
                view = {**detail,"controls":[{**c,"substeps":[s[:9] for s in c["substeps"]]}
                                             for c in detail["controls"]]}
                if not historical.exact(raw,view,True) or not grade["passed"]:
                    raise ValueError("Preserved compact R path differs from detailed replay")
                dst = root/"long_hold_exact"/f"{name}.json.gz"
                dst.parent.mkdir(exist_ok=True)
                replay.save(dst,detail)
                witness = {"path":str(dst),"sha256":phys.sha256_file(dst)}
            delta = {"baseline_passed":prior["metrics"]["passed"],
                     "changed_action_ticks":sum(a["left_nm"]!=b["left_nm"] for a,b in
                                                zip(raw["controls"],archived["controls"],strict=True)),
                     "max_abs_x_trajectory_difference_m":max(abs(a["x_m"]-b["x_m"]) for a,b in
                                                 zip(raw["samples"],archived["samples"],strict=True))}
            rows.append({"scope":"stage9c_long_hold","name":name,"controller":"expert","method":arm,
                         "setting":"clean","tape_seed":0,"tape_sha256":None,
                         "side":"positive" if "positive" in name else "negative","stratum":"long_hold",
                         "scored_startup":True,"trace":str(path),"sha256":phys.sha256_file(path),
                         "prior_sha256":prior["sha256"],"exact":True if arm=="R" else None,
                         "detailed_parity":witness,"archive_delta":delta,"metrics":grade})
            print(name,arm,grade["passed"],grade["reasons"],flush=True)
    execute.save_phase(root,"long_hold",bundle,rows)
    losses = [r["name"] for r in rows if not r["metrics"]["passed"]]
    phys.write_json(root/"long_hold_gate_result.json",
                    {"status":"NO_GO" if losses else "GO","selected":method,
                     "frozen_sha256":frozen["sha256"],"losses":losses,
                     "summary_sha256":phys.sha256_file(folder/"summary.json"),
                     "diagnosis":"Initial compact replay matched the original 9 contact columns. The two R trajectories were independently replayed with the archive's full 12 columns. No V65 intervention was rerun."})
    print("NO_GO" if losses else "GO",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("--collect",action="store_true")
    args = cli.parse_args()
    if args.collect:
        collect(args.run)
    main(args.run)
