"""Characterize frozen references after the candidate fails historical preservation."""

import argparse
from pathlib import Path

from docs.stage9e import execute as previous
from docs.stage9g import execute,protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy


def main(root):
    bundle = protocol.load()
    gate = legacy.read(root/"long_hold_gate_result.json")
    choice = legacy.read(root/"nomination.json")
    preserved = root/"long_hold"/"summary.json"
    if (gate["status"]!="NO_GO" or gate["selected"]!=choice["selected"]
            or phys.sha256_file(preserved)!=gate["summary_sha256"]
            or not gate["losses"]):
        raise ValueError("Raw-reference characterization requires a sealed candidate preservation failure")
    old = execute.read_phase(root,"historical",bundle,execute.old_jobs("historical","R"))
    if any(not r["exact"] for r in old):
        raise ValueError("Original frozen reference parity failed")
    jobs = execute.new_jobs("confirmation",bundle,("R",))
    rows = execute.run(jobs,root/"baseline_confirmation",previous.prior_checks(None),bundle["payload"]["model"])
    execute.save_phase(root,"baseline_confirmation",bundle,rows)
    print("Frozen references only:",len(rows),"independent trials",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    main(cli.parse_args().run)
