"""Regrade preserved parity and development traces into a corrected summary revision."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copyfile

from docs.stage9f import audit, execute, protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy


def repair(args):
    return audit.audit_one(args,reconcile_reversal_field=True)


def revise(src, dst, earlier):
    old=legacy.read(earlier)
    bundle=protocol.load()
    if (phys.canonical_digest(old["payload"])!=old["sha256"]
            or {k:v for k,v in old["payload"].items() if k!="sources"} !=
               {k:v for k,v in bundle["payload"].items() if k!="sources"}):
        raise ValueError("Regrading may not alter frozen cases, schedules, tapes, or rules")
    change=[p for p, sha in bundle["payload"]["sources"].items() if sha!=old["payload"]["sources"][p]]
    if change!=["docs/stage9f/execute.py"]:
        raise ValueError("Unexpected frozen runtime change")
    dst.mkdir()
    for f in ("rl.log","physics.log","rl.exit","physics.exit","historical_audit.log","independent_preflight_review.txt",
              "stage9d_checkpoint_audit.json","estimator_characteristics.json","environment.txt"):
        copyfile(src/f,dst/f)
    (dst/"diagnosis").mkdir()
    copyfile(src/"diagnosis/summary.json",dst/"diagnosis/summary.json")
    result={}
    for phase in ("parity","development"):
        input_file=src/phase/"summary.json"
        original=legacy.read(input_file)
        jobs=execute.historical(phase,None) if phase=="parity" else execute.expected(phase,bundle)
        execute.check_rows(jobs,original["rows"])
        if original["bundle"]!=old["sha256"]:
            raise ValueError("Original raw evidence doesn't match source revision")
        with ProcessPoolExecutor(6) as pool:
            values=list(pool.map(repair,zip(original["rows"],jobs,strict=True),chunksize=2))
        cycles,rows=zip(*values,strict=True)
        (dst/phase).mkdir()
        target=dst/phase/"summary.json"
        phys.write_json(target,{"bundle":bundle["sha256"],"rows":list(rows)})
        result[phase]={"rows":len(rows),"cycles":sum(cycles),"original_sha256":phys.sha256_file(input_file),
                       "regraded_sha256":phys.sha256_file(target)}
        print(phase,len(rows),sum(cycles),"original raw traces regraded without simulation",flush=True)
    phys.write_json(dst/"summary_revision.json",{"read_only_raw":True,"old_protocol_sha256":old["sha256"],
                    "new_protocol_sha256":bundle["sha256"],"changed_frozen_sources":change,
                    "restored_truth_field":"reversals","inserted_estimation_field":"estimator_reversal_delays",
                    "unchanged_case_selection_and_protocol":True,"phases":result})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("reconciled",type=Path)
    p.add_argument("prior_bundle",type=Path)
    a=p.parse_args()
    revise(a.original,a.reconciled,a.prior_bundle)
