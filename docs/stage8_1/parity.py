"""Exact stationary equality via the revised adapter's actual no-reference path."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from controllers.hold_position_tracking import HoldPositionLQR
from docs.stage8 import parity as historical
from rl.heldout_rollout import run_heldout_episode
from rl.provenance import source_hash
from rl.success_criteria import evaluate_episode
from scripts.run_stage8 import sha256_file, write_json


def proof_fingerprint():
    return historical.stationary_fingerprint(), sha256_file(Path(__file__))


def check(item):
    row, gain = item
    group, case, archive, verdict = row
    direct, old, original_grade = historical.record(case, False)
    env = historical.ParityEnv()
    adapter = HoldPositionLQR(float(env.model.geom("wheel_left_geom").size[0]), gain)
    roll = run_heldout_episode(env, case[0], adapter.predict, initial_state=case[1])
    grade = evaluate_episode(roll.trace)
    np.testing.assert_array_equal(roll.initial_qpos, old.initial_qpos)
    np.testing.assert_array_equal(roll.initial_qvel, old.initial_qvel)
    np.testing.assert_array_equal(env.cycles, direct.cycles)
    if (env.evidence != direct.evidence or grade.verdict != original_grade.verdict
            or grade.reasons != original_grade.reasons or grade.verdict != verdict
            or roll.termination_reason != old.termination_reason):
        raise ValueError(f"Stage 8.1 legacy mismatch at {group}/{case[0].name}")
    historical.compare_archive(group, archive, env, roll, grade)
    return {"name": case[0].name, "pass": grade.passed, "cycles": roll.n_steps, "verdict": grade.verdict}


def verify_proof(proof, settings):
    counts = {name: (row["states"], row["passes"]) for name,row in proof["groups"].items()}
    if (proof["status"] != "PASS" or proof["max_difference"] != 0. or proof["settings"] != settings
            or proof["source_sha1"] != source_hash() or tuple(proof["parity_sha256"]) != proof_fingerprint()
            or counts != historical.EXPECTED or sum(row["cycles"] for row in proof["groups"].values()) != 119500):
        raise ValueError("Stage 8.1 requires current, exact stationary parity")


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    settings = selection["settings"]
    if selection["source_sha1"] != source_hash():
        raise ValueError("Candidate selection source changed")
    gain = settings["extra_kp_nm_per_m"]
    evidence = {"status":"PASS", "settings":settings, "source_sha1":source_hash(),
                "max_difference":0., "parity_sha256":proof_fingerprint(), "groups":{}}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for group, rows in historical.historical_groups().items():
            outcomes = list(pool.map(check, [(row,gain) for row in rows], chunksize=2))
            result = {"states":len(outcomes), "passes":sum(r["pass"] for r in outcomes),
                      "cycles":sum(r["cycles"] for r in outcomes), "outcomes":outcomes}
            evidence["groups"][group] = result
            print(group, result["states"], result["passes"], result["cycles"], flush=True)
    verify_proof(evidence, settings)
    write_json(args.output,evidence)


if __name__ == "__main__":
    main()
