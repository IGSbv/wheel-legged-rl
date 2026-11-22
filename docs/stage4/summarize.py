"""Generate the Stage 4 evidence tables using paired training-seed statistics."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from docs.stage4.evaluate import summarize
from rl.stage4 import ACTUAL, ARMS, JOBS, SEEDS

CONTROL, RESET = ARMS
LABELS = {CONTROL: "Original reset", RESET: "Position/velocity reset", "LQR": "LQR"}
SUITES = {
    "selection_reference": "15-state selection reference", "stage2_compatibility": "Stage 2 compatibility",
    "stage3_nominal": "Stage 3 nominal", "stage3_stress": "Stage 3 stress",
    "stage3_combined": "Stage 3 combined", "recovery": "Stage 4 recovery",
}


def paired(diffs):
    diffs = np.asarray(diffs, dtype=float)
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    half_width = float(t.ppf(.975, len(diffs) - 1) * sd / np.sqrt(len(diffs)))
    randomized = [abs(float(np.mean(diffs * signs))) for signs in product((-1, 1), repeat=len(diffs))]
    return {"mean_pp": mean, "sd_pp": sd, "ci95_pp": [mean - half_width, mean + half_width],
            "exact_p": sum(x >= abs(mean) - 1e-12 for x in randomized) / len(randomized)}


def select_rows(suites, key, direction=None):
    if key == "stage3_combined":
        rows = suites["stage3_nominal"]["episodes"] + suites["stage3_stress"]["episodes"]
    else:
        rows = suites[key]["episodes"]
    return [row for row in rows if direction is None or row["direction"] == direction]


def percentage(passes, states):
    return 100 * passes / states


def percent_summary(suites, key, direction=None):
    rows = select_rows(suites, key, direction)
    return percentage(sum(row["pass"] for row in rows), len(rows))


def grouped_rows(runs, lqr, arm, suite, direction=None):
    if arm == "LQR":
        return select_rows(lqr, suite, direction)
    return [row for (run_arm, _), evidence in runs.items() if run_arm == arm
            for row in select_rows(evidence["suites"], suite, direction)]


def print_training(evidence):
    print("## Training jobs and artifacts\n")
    print("| Seed | Arm | Run | Update 13 SHA-1 | Update 37 SHA-1 | CPU train + select (s) | Episodes |")
    print("|---:|---|---|---|---|---:|---:|")
    for row in evidence["runs"]:
        manifest = row["manifest"]
        arm, seed = manifest["arm"], manifest["seed"]
        run = manifest["run_id"]
        meta = row["checkpoint_metadata"]
        print(f'| {seed} | {LABELS[arm]} | [{run}](../runs/{run}/manifest.json) '
              f'| `{meta["13"]["model_sha1"]}` | `{meta["37"]["model_sha1"]}` '
              f'| {row["runner"]["wall_seconds"]:.1f} | {row["logged_episodes"]} |')
    total = sum(r["manifest"]["actual_timesteps"] for r in evidence["runs"])
    logged = sum(r["logged_episodes"] for r in evidence["runs"])
    print(f"\nThe ten verified jobs collected **{total:,} transitions** and logged "
          f"**{logged:,} completed training episodes**. Every job produced 37 post-update "
          "diagnostic records and paired checkpoints at updates 13 and 37. "
          "The update-37 archive and final alias matched in policy parameters and optimizer state.\n")


def results(evidence):
    runs = {(row["manifest"]["arm"], row["manifest"]["seed"]): row for row in evidence["runs"]}
    if set(runs) != set(JOBS):
        raise ValueError("Paired inference requires all ten Stage 4 jobs")
    lqr = evidence["lqr"]
    output = {}
    print_training(evidence)
    print("## Final fixed-budget replay\n")
    print("Each controller replays the same states. PPO percentages are means over the five seeds. "
          "LQR supplies one deterministic reference trajectory per state. The 15-state selection "
          "reference is shown for context.\n")
    print("| Suite | States | Original pass | Position/velocity pass | LQR pass | Original survival | "
          "Position/velocity survival | LQR survival |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, title in SUITES.items():
        counts = [summarize(grouped_rows(runs, lqr, arm, key)) for arm in LABELS]
        output[key] = dict(zip(LABELS, counts))
        rates = [percentage(row[metric], row["states"]) for metric in ("passes", "survived") for row in counts]
        print(f"| {title} | {counts[-1]['states']} | " + " | ".join(f"{v:.1f}%" for v in rates) + " |")

    print("\n### Paired recovery effects by seed\n")
    print("| Seed | Original pass | Position/velocity pass | All states Δ (pp) | Inward Δ (pp) | "
          "Outward Δ (pp) | Stage 3 combined Δ (pp) |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    pairs = []
    for seed in SEEDS:
        a, b = (runs[arm, seed]["suites"] for arm in ARMS)
        a_pass, b_pass = (percent_summary(suite, "recovery") for suite in (a, b))
        all_diff = b_pass - a_pass
        inward, outward = (percent_summary(b, "recovery", d) - percent_summary(a, "recovery", d)
                           for d in ("inward", "outward"))
        historical = percent_summary(b, "stage3_combined") - percent_summary(a, "stage3_combined")
        pairs.append({"seed": seed, "original_pass_pct": a_pass, "new_pass_pct": b_pass, "all_pp": all_diff,
                      "inward_pp": inward, "outward_pp": outward, "stage3_combined_pp": historical})
        print(f"| {seed} | {a_pass:.2f}% | {b_pass:.2f}% | {all_diff:+.2f} | "
              f"{inward:+.2f} | {outward:+.2f} | {historical:+.2f} |")
    output["pairs"] = pairs
    output["inference"] = {}
    print("\n| Endpoint | Mean paired Δ (pp) | Between-seed SD (pp) | 95% paired t interval (pp) | "
          "Exact two-sided sign-flip p |")
    print("|---|---:|---:|---:|---:|")
    for key, label in (("all_pp", "Recovery, primary"), ("inward_pp", "Recovery, inward"),
                       ("outward_pp", "Recovery, outward"), ("stage3_combined_pp", "Stage 3 combined")):
        stat = paired([row[key] for row in pairs])
        output["inference"][key] = stat
        lo, hi = stat["ci95_pp"]
        print(f'| {label} | {stat["mean_pp"]:+.2f} | {stat["sd_pp"]:.2f} | '
              f'[{lo:+.2f}, {hi:+.2f}] | {stat["exact_p"]:.4f} |')
    original, new = (float(np.std([row[key] for row in pairs], ddof=1))
                     for key in ("original_pass_pct", "new_pass_pct"))
    print(f"\nThe between-seed SD of the primary pass rate was {original:.2f} pp for original reset "
          f"and {new:.2f} pp for position/velocity reset. With five pairs, the smallest possible "
          "two-sided exact sign-flip p-value is 0.0625. Secondary uncertainty is descriptive and "
          "includes no multiplicity adjustment.\n")

    print("### Physical metrics and failure modes\n")
    print("Peak |X| includes the initial state. Final |X| is measured at the last available step. "
          "Position RMS uses the observed trajectory plus time zero. Pitch RMS uses the last 250 control samples, "
          "or all observed samples when the episode is shorter than 2.5 s. RMS metrics are equal-episode "
          "root means square. Saturation counts control samples where either applied wheel torque "
          "reaches 7.999 N·m. Unloading is any substep at or below 0.001 N. Unintended support "
          "means any torso or leg touch. Strict success also requires each wheel to stay at or above "
          "the 3.924 N final-window threshold and every final-window pitch sample to stay within ±1°.\n")
    print("| Suite | Controller | Mean / worst peak | Mean final | Position RMS | Pitch RMS | "
          "Wheel torque RMS | Saturation |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for key, title in SUITES.items():
        for arm, label in LABELS.items():
            row = output[key][arm]
            print(f'| {title} | {label} | {row["mean_peak_x_m"]*1000:.1f} / {row["max_peak_x_m"]*1000:.1f} mm '
                  f'| {row["mean_final_abs_x_m"]*1000:.1f} mm | {row["rms_x_m"]*1000:.1f} mm '
                  f'| {row["pitch_rms_deg"]:.3f}° | {row["torque_rms_Nm"]:.3f} N·m '
                  f'| {row["saturation_fraction"]*100:.3f}% |')
    print("\n| Recovery subset | Controller | Pass | Survivors | >100 mm | Pitch gate failures | "
          "Unloaded | Low load in final window | Support | Invalid |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    output["directions"] = {}
    for direction in (None, "inward", "outward"):
        output["directions"][direction or "all"] = {}
        for arm, label in LABELS.items():
            rows = grouped_rows(runs, lqr, arm, "recovery", direction)
            row = summarize(rows)
            row["pitch_failures"] = sum(any(r.startswith("per_step_window_pitch") for r in e["reasons"])
                                        for e in rows)
            row["failed_with_position"] = sum(not e["pass"] and e["position_failure"] for e in rows)
            row["terminations"] = {
                reason: sum(e["termination_reason"] == reason and not e["survival"] for e in rows)
                for reason in sorted({e["termination_reason"] for e in rows if not e["survival"]})
            }
            output["directions"][direction or "all"][arm] = row
            print(f'| {(direction or "all").capitalize()} | {label} | {row["passes"]}/{row["states"]} '
                  f'| {row["survived"]}/{row["states"]} | {row["position_failures"]} | {row["pitch_failures"]} '
                  f'| {row["unloading_episodes"]} | {row["low_load_window_episodes"]} | {row["body_support_episodes"]} '
                  f'| {row["invalid_evidence"]} |')
    print("\n| Historical suite | Controller | Position failures | Unloaded | Low load in final window | Support | Invalid |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for key in ("stage2_compatibility", "stage3_nominal", "stage3_stress"):
        for arm, label in LABELS.items():
            row = output[key][arm]
            print(f'| {SUITES[key]} | {label} | {row["position_failures"]} | {row["unloading_episodes"]} '
                  f'| {row["low_load_window_episodes"]} | {row["body_support_episodes"]} | {row["invalid_evidence"]} |')
    print("\n## Training diagnostics\n")
    print("![Learning curves for all ten Stage 4 PPO runs](stage4/learning_curves.svg)\n")
    print("| Final diagnostic | Original range across seeds | Position/velocity range across seeds |")
    print("|---|---:|---:|")
    for tag, label in (
        ("train/explained_variance", "Critic explained variance"),
        ("train/approx_kl", "Approximate KL"), ("train/clip_fraction", "PPO objective clipping"),
        ("train/value_loss", "Value loss"), ("policy/gaussian_clip_frac", "Gaussian sample clipping"),
        ("env/physical_sat_frac", "Applied training-wheel saturation"),
        ("rollout/ep_len_mean", "Rolling mean episode length"),
        ("rollout/ep_rew_mean", "Rolling mean episode return"),
    ):
        ranges = []
        for arm in ARMS:
            points = [ev["diagnostics"][tag][-1] for (key, _), ev in runs.items() if key == arm]
            if any(step != ACTUAL for step, _ in points):
                raise ValueError(f"Incomplete training diagnostic: {tag}")
            values = [value for _, value in points]
            ranges.append(f"{min(values):.4g} to {max(values):.4g}")
        print(f"| {label} | " + " | ".join(ranges) + " |")
    print("\n## Recovery trajectories\n")
    print("![Position, pitch, and applied torque for matched inward/outward recovery states](stage4/recovery_trajectories.svg)\n")
    print("Each thin line is one PPO seed. The green line is the deterministic LQR reference. "
          "The 100 mm guides in the left column apply throughout the episode. "
          "The ±1° pitch band applies after 2.5 s. The curves end where an episode terminates.\n")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    parser.add_argument("analysis_json", type=Path)
    args = parser.parse_args()
    data = json.loads(args.evidence.read_text())
    result = results(data)
    with args.analysis_json.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
