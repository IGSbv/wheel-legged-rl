"""Summarize Stage 3 using one observation per independently trained seed."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("control_original", "normalized_obs_only")
GROUPS = {"compatibility": 36, "nominal": 32, "stress": 32, "combined": 64}
FIELDS = ("passes", "survived", "position_failures", "pitch_failures",
          "peak_x_m", "pitch_rms_deg", "pitch_max_deg", "torque_rms_Nm",
          "saturation", "unloading_episodes", "low_load_window_episodes",
          "body_support_episodes", "invalid_evidence")
RATES = {"passes", "survived", "position_failures", "pitch_failures"}


def merged(groups):
    a, b = groups["nominal"]["summary"], groups["stress"]["summary"]
    out = {key: a[key] + b[key] for key in FIELDS}
    for key in ("peak_x_m", "pitch_max_deg"):
        out[key] = max(a[key], b[key])
    for key in ("pitch_rms_deg", "torque_rms_Nm"):
        out[key] = np.sqrt((a[key] ** 2 + b[key] ** 2) / 2)
    rows = groups["nominal"]["episodes"] + groups["stress"]["episodes"]
    out["saturation"] = sum(e["saturated_steps"] for e in rows) / sum(e["steps"] for e in rows)
    return out


def mean_sd(values):
    return {"mean": float(np.mean(values)), "sample_sd": float(np.std(values, ddof=1))}


def paired_interval(values):
    result = mean_sd(values)
    half = t.ppf(.975, len(values) - 1) * result["sample_sd"] / np.sqrt(len(values))
    result["ci95"] = [result["mean"] - half, result["mean"] + half]
    result["differences"] = values.tolist()
    result["sign_flip_p_two_sided"] = float(np.mean([
        abs(np.mean(values * signs)) >= abs(np.mean(values)) - 1e-12
        for signs in itertools.product((-1, 1), repeat=len(values))
    ]))
    return result


def summarize_cohort(runs, seeds):
    result = {}
    for label in ("update13", "final", "best"):
        result[label] = {}
        for group, count in GROUPS.items():
            per_arm = {}
            for arm in ARMS:
                per_arm[arm] = []
                for seed in seeds:
                    suites = runs[(arm, seed)]["checkpoints"][label]["suites"]
                    raw = merged(suites) if group == "combined" else suites[group]["summary"]
                    per_arm[arm].append({key: 100 * raw[key] / count if key in RATES else raw[key]
                                         for key in FIELDS})
            result[label][group] = {
                "seeds": list(seeds), "per_arm": per_arm,
                "arm_statistics": {
                    arm: {k: mean_sd([row[k] for row in per_arm[arm]]) for k in FIELDS}
                    for arm in ARMS
                },
                "paired": {
                    k: paired_interval(np.array([dn[k] - dc[k] for dc, dn in zip(
                        per_arm[ARMS[0]], per_arm[ARMS[1]], strict=True)]))
                    for k in ("passes", "peak_x_m")
                },
            }
    return result


def disturbance_summary(raw):
    suite = json.loads((ROOT / "rl/configs/stage3_robustness_v1.json").read_text())
    states = {row["condition"]["name"]: row for row in suite["states"]}
    summary = {}
    for arm in (*ARMS, "LQR"):
        summary[arm] = {}
        for group in ("nominal", "stress"):
            if arm == "LQR":
                episodes = raw["lqr"][group]["episodes"]
            else:
                episodes = [e for run in raw["runs"] if run["manifest"]["arm"] == arm
                            for e in run["checkpoints"]["final"]["suites"][group]["episodes"]]
            factors = {}
            for name, getter in (
                ("pitch", lambda row: row["condition"]["init_pitch_deg"]),
                ("position", lambda row: row["torso_x_m"]),
                ("pitch_rate", lambda row: row["condition"]["init_pitch_rate_rad_s"]),
                ("axle_speed", lambda row: row["axle_speed_m_s"]),
                ("outward_speed", lambda row: row["axle_speed_m_s"] * row["torso_x_m"] > 0),
            ):
                levels = {}
                for episode in episodes:
                    key = str(getter(states[episode["state"]]))
                    entry = levels.setdefault(key, {"cases": 0, "failures": 0, "position": 0, "pitch": 0})
                    entry["cases"] += 1
                    entry["failures"] += not episode["pass"]
                    entry["position"] += episode["position_failure"]
                    entry["pitch"] += any(r.startswith("per_step_window_pitch") for r in episode["reasons"])
                factors[name] = levels
            summary[arm][group] = factors
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("evaluation", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    raw = json.loads(args.evaluation.read_text())
    runs = {(r["manifest"]["arm"], r["manifest"]["seed"]): r for r in raw["runs"]}
    result = {"replication": summarize_cohort(runs, range(45, 50)),
              "combined": summarize_cohort(runs, range(42, 50)),
              "failures_by_disturbance": disturbance_summary(raw)}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
