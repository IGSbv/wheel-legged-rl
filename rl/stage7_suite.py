"""Load and physically verify the frozen Stage 7 confirmation grid."""

import json
from pathlib import Path

from rl.provenance import mjcf_hash
from rl.recovery_suite import fingerprint
from rl.stage6_suite import validate_recovery_suite, load_suite as load_stage6

PATH = Path(__file__).with_name("configs") / "stage7_confirmation_v1.json"
VERSION = "stage7-confirmation-v1"
FINGERPRINT = "67f39406d0ed38109838f020a5c9232690e366d9049027310ceccca838215b28"


def load_suite():
    bundle = json.loads(PATH.read_text())
    if (bundle["version"] != VERSION or bundle["model_sha1"] != mjcf_hash()
            or bundle["sha256"] != FINGERPRINT or fingerprint(bundle["states"]) != FINGERPRINT):
        raise ValueError("Stage 7 confirmation state or model fingerprint mismatch")
    return bundle


def validate_confirmation(env, suite):
    prior = {tuple(row["qpos"]+row["qvel"]) for row in load_stage6()["states"]}
    if any(tuple(row["qpos"]+row["qvel"]) in prior for row in suite["states"]):
        raise ValueError("Stage 7 reuses a Stage 6 confirmation state")
    return validate_recovery_suite(env, suite)
