"""Preserve the two Stage 9C successes on the original long Stage 9B holds."""

import argparse
from pathlib import Path

from docs.stage9d import evaluate
from docs.stage9e import protocol as old_e
from docs.stage9g import execute,protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy


def cases():
    records = evaluate.cases(evaluate.protocol.load())["known_holds"]
    ledger = legacy.read(protocol.RUN_D/"evaluation"/"summary.json")["rows"]
    reference = {r["name"]:r for r in ledger if r["label"]=="expert" and r["group"]=="known_holds"}
    if len(records)!=2 or not all(r["metrics"]["passed"] for r in reference.values()):
        raise ValueError("Original signed long-hold successes are unavailable")
    return [(record,reference[record["profile"]["name"]]) for record in records]


def payload():
    return {"protocol_sha256":protocol.load()["sha256"],
            "source_sha256":phys.sha256_file(Path(__file__)),
            "decision":"Both original H strict wins must be retained before candidate confirmation",
            "cases":[{"profile":r["profile"],"seed":r["seed"],"initial":r["initial"],"prior_sha256":p["sha256"]}
                     for r,p in cases()]}


def freeze(run):
    data = payload()
    phys.write_json(run/"long_hold_gate.json",{"payload":data,"sha256":phys.canonical_digest(data)})
    print(phys.canonical_digest(data),flush=True)


def run(root):
    frozen = legacy.read(root/"long_hold_gate.json")
    if frozen["sha256"]!=phys.canonical_digest(frozen["payload"]) or frozen["payload"]!=payload():
        raise ValueError("Long-hold preservation suite changed")
    method = legacy.read(root/"nomination.json")["selected"]
    methods = ("R",method) if method else ("R",)
    jobs = [("stage9c_long_hold",r,"expert",m,old_e.CLEAN,0,p,"native")
            for r,p in cases() for m in methods]
    bundle = protocol.load()
    rows = execute.run(jobs,root/"long_hold",{},bundle["payload"]["model"])
    execute.save_phase(root,"long_hold",bundle,rows)
    decision = "GO" if all(r["metrics"]["passed"] for r in rows) else "NO_GO"
    phys.write_json(root/"long_hold_gate_result.json",{"status":decision,"selected":method,
                    "frozen_sha256":frozen["sha256"],
                    "summary_sha256":phys.sha256_file(root/"long_hold"/"summary.json"),
                    "losses":[r["name"] for r in rows if not r["metrics"]["passed"]]})
    print(decision,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","run"))
    p.add_argument("path",type=Path)
    a = p.parse_args()
    (freeze if a.mode=="freeze" else run)(a.path)
