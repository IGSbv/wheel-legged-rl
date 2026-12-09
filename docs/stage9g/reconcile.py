"""Reseal original-controller parity metadata after the prospective review."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docs.stage9g import execute,protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy


def check_artifact(pair):
    row,job = pair
    if (not row["exact"] or row["prior_sha256"]!=job[-2]["sha256"]
            or phys.sha256_file(Path(row["trace"]))!=row["sha256"]):
        raise ValueError(f"Historical record cannot be resealed: {row['name']}")


def seal(run):
    b = protocol.load()
    root = run/"prefreeze_review"
    prior = legacy.read(root/"protocol_v1.json")
    if prior["sha256"]!=phys.canonical_digest(prior["payload"]):
        raise ValueError("Previous protocol was not authenticated")
    old,new = prior["payload"].copy(),b["payload"].copy()
    old_sources,new_sources = old.pop("source_sha256"),new.pop("source_sha256")
    difference = [path for path,digest in new_sources.items() if old_sources[path]!=digest]
    if old!=new or difference!=["docs/stage9g/execute.py"]:
        raise ValueError("Protocol, model or controller law changed after parity started")
    old_path = run/"historical"/"summary.json"
    archived = legacy.read(old_path)
    if archived["protocol_sha256"]!=prior["sha256"]:
        raise ValueError("Historical trials used unexpected protocol revision")
    jobs = execute.old_jobs("historical","R")
    execute.check_rows(jobs,archived["rows"])
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(check_artifact,zip(archived["rows"],jobs,strict=True)))
    old_file = root/"historical_summary.json"
    old_path.rename(old_file)
    execute.save_phase(run,"historical",b,archived["rows"])
    phys.write_json(run/"historical_ledger_revision.json",
                    {"previous_protocol_sha256":prior["sha256"],"current_protocol_sha256":b["sha256"],
                     "only_changed_frozen_source":difference[0],"unchanged_trials":len(jobs),
                     "old_summary":str(old_file),"old_summary_sha256":phys.sha256_file(old_file),
                     "current_summary_sha256":phys.sha256_file(old_path)})
    print(len(jobs),"unchanged exact parity traces resealed",flush=True)


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("run",type=Path)
    seal(command.parse_args().run)
