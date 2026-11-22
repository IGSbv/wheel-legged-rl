"""Verify Stage 5 artifacts and write the final factorial report."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree

import numpy as np

from docs.stage4.evaluate import summarize
from docs.stage4.summarize import paired
from docs.stage5.diagnostics import HORIZON_S
from docs.stage5.evaluate import CONFIRMATION
from docs.stage5.plots import render
from rl.stage5 import ACTUAL, ARMS, JOBS, ROOT, SEEDS, UPDATES

LABELS = dict(zip(ARMS, "ABCD")) | {"LQR": "LQR"}
KEYS = ("confirmation", *CONFIRMATION, "stage4_recovery", "stage3_nominal")
NAMES = dict(zip(KEYS, ("Confirmation", "Moderate", "Stress", "Stage 4 recovery", "Stage 3 nominal")))


def select(result, key="confirmation", direction=None, model="final"):
    suites = result[model]
    rows = [row for k in (CONFIRMATION if key == "confirmation" else (key,)) for row in suites[k]]
    return rows if direction is None else [row for row in rows if row["direction"] == direction]


def pass_rate(rows):
    return 100 * sum(row["pass"] for row in rows) / len(rows)


def motion(rows):
    basic = summarize(rows)
    out = {
        **basic, "pass_pct": pass_rate(rows), "survival_pct": 100 * basic["survived"] / len(rows),
        "invalid": sum(row["verdict"] == "INVALID_EVIDENCE" for row in rows),
    }
    for key in ("additional_peak_m", "final_x_m", "final_window_x_bias_m",
                "abs_final_window_x_bias_m", "outside_envelope_s"):
        out[key] = float(np.mean([row[key] for row in rows]))
    events = [r for r in rows if r["velocity_event_eligible"]]
    times = [r["velocity_recovery_time_s"] for r in events if r["velocity_recovery_time_s"] is not None]
    out.update(events_eligible=len(events), events_observed=len(times),
               observed_median_s=float(np.median(times)) if times else None,
               capped_event_mean_s=float(np.mean(times + [HORIZON_S] * (len(events)-len(times)))) if events else None,
               first_braking_mm_s=float(1e3 * np.mean([r["first_cycle_braking_dv_m_s"] for r in events])) if events else None,
               first_torque_along_v0_Nm=float(np.mean([r["first_torque_along_v0_Nm"] for r in events])) if events else None,
               pitch_failures=sum(any(reason.startswith("per_step_window_pitch") for reason in row["reasons"])
                                  for row in rows))
    return out


def contrast(a, b, c, d):
    return ((b-a+d-c)/2, (c-a+d-b)/2, d-b-c+a)


def effects(runs, *, key="confirmation", direction=None, measure=pass_rate, model="final"):
    matrix = {}
    for seed in SEEDS:
        values = [measure(select(runs[arm, seed], key, direction, model)) for arm in ARMS]
        matrix[seed] = {"values": values, "contrasts": contrast(*values)}
    intervals = {}
    for i, label in enumerate(("position", "velocity", "interaction")):
        p = paired([row["contrasts"][i] for row in matrix.values()])
        intervals[label] = {"mean": p["mean_pp"], "sd": p["sd_pp"], "ci95": p["ci95_pp"], "exact_p": p["exact_p"]}
    return {"by_seed": matrix, "intervals": intervals}


def path_link(path, label):
    return f"[{label}](../{Path(path).resolve().relative_to(ROOT).as_posix()})"


def rows_by_arm(runs, lqr, arm, key, direction=None):
    if arm == "LQR":
        return select(lqr, key, direction)
    return [row for seed in SEEDS for row in select(runs[arm, seed], key, direction)]


def stats_lines(label, p, units):
    low, high = p["ci95"]
    return f'| {label} | {p["mean"]:+.2f} {units} | {p["sd"]:.2f} | [{low:+.2f}, {high:+.2f}] | {p["exact_p"]:.4f} |'


def training_section(lines, runs):
    lines.extend([
        "## Twenty training runs", "",
        "| Seed | Arm | Manifest | Update 13 SHA-1 | Update 37 SHA-1 | Episodes | Final pass | Best update / pass |",
        "|---:|---|---|---|---|---:|---:|---:|",
    ])
    for (arm, seed), r in runs.items():
        mf = r["manifest"]
        link = path_link(Path(mf["run_dir"]) / "manifest.json", mf["run_id"])
        metadata = r["checkpoint_metadata"]
        lines.append(
            f'| {seed} | {LABELS[arm]} | {link} | `{metadata["13"]["model_sha1"]}` '
            f'| `{metadata["37"]["model_sha1"]}` | {r["episode_count"]} '
            f'| {pass_rate(select(r)):.2f}% | {r["best_update"]} / {pass_rate(select(r, model="best")):.2f}% |'
        )
    episodes = sum(r["episode_count"] for r in runs.values())
    starts = sum(sum(r["reset_categories"].values()) for r in runs.values())
    lines.extend([
        "",
        f"The twenty jobs collected **{ACTUAL*len(runs):,} transitions** over **{UPDATES*len(runs)} PPO updates**.",
        f"Logs retain {episodes:,} completed episodes and {starts:,} reset records. Each vector environment logged its active final episode start.",
        "Final aliases matched update 37 in policy and optimizer state. Each selected-best archive matches an eligible entry in the historical 15-state selection report.",
        "",
        "![Learning curves with all Stage 5 seeds and arm averages](stage5/learning_curves.svg)", "",
    ])


def performance_section(lines, runs, lqr):
    tables = {}
    lines.extend([
        "## Final fixed-budget replay", "",
        "The percentages below describe the same states for each controller. PPO rates equally weight the five training seeds. The deterministic LQR reference contributes one replay per state.",
        "", "| Suite | States per policy | A pass / survival | B pass / survival | C pass / survival | D pass / survival | LQR pass / survival |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for key in KEYS:
        tables[key] = {label: motion(rows_by_arm(runs, lqr, arm, key)) for arm, label in LABELS.items()}
        parts = [f'{r["pass_pct"]:.2f}% / {r["survival_pct"]:.2f}%' for r in tables[key].values()]
        lines.append(f'| {NAMES[key]} | {tables[key]["LQR"]["states"]} | ' + " | ".join(parts) + " |")

    lines.extend(["", "### Factorial estimates", "",
                  "| Training seed | A | B | C | D | Position (pp) | Velocity (pp) | Interaction (pp) |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"])
    primary = effects(runs)
    for seed, row in primary["by_seed"].items():
        cells = [f"{x:.2f}%" for x in row["values"]] + [f"{x:+.2f}" for x in row["contrasts"]]
        lines.append(f"| {seed} | " + " | ".join(cells) + " |")
    lines.extend(["", "| Endpoint | Mean contrast | Between-seed SD | 95% paired t interval | Exact sign-flip p |",
                  "|---|---:|---:|---:|---:|"])
    by_endpoint = {
        "Confirmation primary": (primary, "pp"),
        "Moderate": (effects(runs, key=CONFIRMATION[0]), "pp"),
        "Stress": (effects(runs, key=CONFIRMATION[1]), "pp"),
        "Inward": (effects(runs, direction="inward"), "pp"),
        "Outward": (effects(runs, direction="outward"), "pp"),
        "Stage 4 recovery": (effects(runs, key="stage4_recovery"), "pp"),
        "Stage 3 nominal": (effects(runs, key="stage3_nominal"), "pp"),
        "Selected-best confirmation": (effects(runs, model="best"), "pp"),
        "Outward absolute final-window bias": (
            effects(runs, direction="outward", measure=lambda rs: 1e3*motion(rs)["abs_final_window_x_bias_m"]), "mm"),
        "Outward time outside 100 mm": (
            effects(runs, direction="outward", measure=lambda rs: motion(rs)["outside_envelope_s"]), "s"),
        "Outward capped velocity recovery": (
            effects(runs, direction="outward", measure=lambda rs: motion(rs)["capped_event_mean_s"]), "s"),
    }
    for key, (report, units) in by_endpoint.items():
        lines.extend(stats_lines(f"{key} · {kind}", p, units) for kind, p in report["intervals"].items())

    lines.extend([
        "",
        "Positive pass-rate contrasts favor activation of the factor. Smaller values favor recovery for bias, time outside, and capped velocity recovery. Intervals are pointwise. Secondary endpoints are descriptive.",
        "The t intervals use four degrees of freedom. The exact sign-flip test with five pairs has a minimum attainable two-sided p-value of 0.0625.",
        "The state grid fixes the disturbance distribution. Moderate and stress jointly vary pitch, position and speed, so their contrast reflects the combined test disturbance.",
        "",
    ])
    return tables, {key: report for key, (report, _) in by_endpoint.items()}


def physical_section(lines, runs, lqr):
    lines.extend([
        "### Physical recovery diagnostics", "",
        "| Controller | Initial-to-peak add. X | Mean / worst peak X | Final signed / abs. X | Position RMS | Signed / abs. final-window bias | Pitch RMS | Wheel torque RMS | Saturation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    confirmation = {}
    for arm, label in LABELS.items():
        r = motion(rows_by_arm(runs, lqr, arm, "confirmation"))
        confirmation[label] = r
        lines.append(
            f'| {label} | {r["additional_peak_m"]*1e3:.1f} mm | '
            f'{r["mean_peak_x_m"]*1e3:.1f} / {r["max_peak_x_m"]*1e3:.1f} mm | '
            f'{r["final_x_m"]*1e3:+.1f} / {r["mean_final_abs_x_m"]*1e3:.1f} mm | '
            f'{r["rms_x_m"]*1e3:.1f} mm | {r["final_window_x_bias_m"]*1e3:+.1f} / '
            f'{r["abs_final_window_x_bias_m"]*1e3:.1f} mm | {r["pitch_rms_deg"]:.3f}° | '
            f'{r["torque_rms_Nm"]:.3f} N·m | {r["saturation_fraction"]*100:.3f}% |'
        )
    lines.extend([
        "", "The signed bias describes directional error. The average absolute bias retains offsets that cancel across mirrored starts.", "", "| Controller | >100 mm peak | Pitch failures | Substep wheel unload | Low final-window load | Torso/leg support | Invalid |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for label, r in confirmation.items():
        lines.append(f'| {label} | {r["position_failures"]} | {r["pitch_failures"]} | {r["unloading_episodes"]} | '
                     f'{r["low_load_window_episodes"]} | {r["body_support_episodes"]} | {r["invalid"]} |')
    lines.extend([
        "", "### Inward and outward braking", "",
        "| Direction | Controller | Pass | First-cycle speed drop | First applied torque × sign(v₀) | Speed event | Median observed | Capped mean | Time outside 100 mm |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    directional = {}
    for direction in ("inward", "outward"):
        directional[direction] = {}
        for arm, label in LABELS.items():
            r = motion(rows_by_arm(runs, lqr, arm, "confirmation", direction))
            directional[direction][label] = r
            median = f'{r["observed_median_s"]:.2f} s' if r["observed_median_s"] is not None else "—"
            lines.append(
                f'| {direction} | {label} | {r["passes"]}/{r["states"]} | {r["first_braking_mm_s"]:+.2f} mm/s | '
                f'{r["first_torque_along_v0_Nm"]:+.3f} N·m | {r["events_observed"]}/{r["events_eligible"]} '
                f'| {median} | {r["capped_event_mean_s"]:.2f} s | {r["outside_envelope_s"]:.2f} s |'
            )
    lines.extend([
        "", "The first-cycle speed drop is positive when the torso slows along its initial travel direction. The first applied torque uses the simulator actuator sign. The median uses observed speed events and the capped mean includes misses at five seconds. A brief reversal can satisfy the speed event while subsequent position exceeds the cap. Interpret time outside alongside survival because early termination shortens the observation window.",
        "", "![Outward velocity, position and torque on two fixed starts](stage5/outward_braking.svg)", "",
    ])
    return confirmation, directional


def feedback_section(lines, runs, lqr):
    lines.extend([
        "### Local feedback near trim", "",
        "| Controller | Position slope N·m/m | Rolling-speed slope N·m/(m/s) | Zero-state torque N·m |",
        "|---|---:|---:|---:|",
    ])
    by_arm = {}
    for arm, label in LABELS.items():
        probes = ([lqr["local_feedback"]] if arm == "LQR"
                  else [runs[arm, seed]["local_feedback"] for seed in SEEDS])
        by_arm[label] = probes
        cells = []
        for key in ("position", "rolling_velocity"):
            values = [r[key]["reported_slope"] for r in probes if r[key]["scale_consistent"]]
            cells.append(f"{np.median(values):+.3f} [{min(values):+.3f}, {max(values):+.3f}], "
                         f"{len(values)}/{len(probes)}" if values else f"—, 0/{len(probes)}")
        biases = [r["zero_Nm"] for r in probes]
        lines.append(f"| {label} | " + " | ".join(cells) + f" | [{min(biases):+.3f}, {max(biases):+.3f}] |")
    lines.extend([
        "",
        "Slope cells show medians, seed ranges, and the number of scale-consistent probes. Rolling-speed slopes include the wheel-rate contribution to the observation. These probes hold pitch, body configuration, and previous action fixed at trim. Closed-loop stability also depends on their feedback, dynamics, contact and saturation away from trim.",
        "",
    ])
    return by_arm


def interpretation(lines, runs, tables, factorial, direction):
    final = tables["confirmation"]
    primary = factorial["Confirmation primary"]["intervals"]
    outward = direction["outward"]
    most = max("ABCD", key=lambda k: final[k]["pass_pct"])
    outrun = max("ABCD", key=lambda k: outward[k]["pass_pct"])
    out_lqr = outward["LQR"]
    lines.extend(["## Interpretation and next research milestone", ""])
    for key, effect in primary.items():
        lo, hi = effect["ci95"]
        evidence = "interval covers zero" if lo <= 0 <= hi else "interval lies entirely on one side of zero"
        lines.append(f"- **{key.capitalize()} effect** was {effect['mean']:+.2f} pp "
                     f"and its 95% interval was [{lo:+.2f}, {hi:+.2f}] pp. The {evidence}.")
    lines.extend([
        "",
        f"Arm {most} had the largest observed PPO mean, {final[most]['pass_pct']:.2f}%, while LQR passed "
        f"{final['LQR']['pass_pct']:.2f}% of the suite. On outward starts the highest observed PPO rate "
        f"was {outward[outrun]['pass_pct']:.2f}% (arm {outrun}) and LQR passed {out_lqr['passes']}/{out_lqr['states']}.",
        "",
    ])
    failures = {}
    for arm in ARMS:
        rows = [row for seed in SEEDS for row in select(runs[arm, seed])]
        failed = [row for row in rows if not row["pass"]]
        failures[LABELS[arm]] = {
            "failures": len(failed),
            "failed_position": sum(row["position_failure"] for row in failed),
            "ends_outside": sum(row["final_abs_x_m"] > .1 for row in rows),
            "early_reasons": dict(Counter(row["termination_reason"] for row in rows if not row["survival"])),
        }
    lines.extend([
        "| PPO arm | Strict failures | Failures exceeding 100 mm peak | Episodes ending outside 100 mm | Early terminations |",
        "|---|---:|---:|---:|---:|",
    ])
    for label, row in failures.items():
        lines.append(f'| {label} | {row["failures"]} | {row["failed_position"]} | {row["ends_outside"]} | '
                     f'{sum(row["early_reasons"].values())} |')
    lines.append("")
    out = factorial["Outward"]["intervals"]
    improves_outward = any(out[f]["ci95"][0] > 0 for f in ("position", "velocity"))
    lqr_gap = (final["LQR"]["pass_pct"] - final[most]["pass_pct"],
               out_lqr["pass_pct"] - outward[outrun]["pass_pct"])
    if improves_outward and min(lqr_gap) <= 10:
        recommendation = "A. A structured recovery curriculum"
        rationale = ("At least one reset factor showed positive outward effects across training seeds. "
                     "Test a progression keyed to braking margin while retaining simultaneous controls "
                     "and a fresh confirmation suite.")
    elif min(lqr_gap) > 10 and final["LQR"]["survival_pct"] >= 95:
        recommendation = "D. Bounded residual PPO around LQR"
        rationale = (
            f"LQR led the observed PPO means by {lqr_gap[0]:.2f} pp overall and {lqr_gap[1]:.2f} pp outward. "
            f"Its mean outward time outside the cap was {out_lqr['outside_envelope_s']:.2f} s, "
            f"compared with {outward[outrun]['outside_envelope_s']:.2f} s for arm {outrun}. "
            "Use the validated LQR torque as the starting controller and predefine a bounded learned correction. "
            "Measure whether it reduces peak outward excursion while preserving LQR's inward recovery, "
            "support and torque limits. Pair seeds and compare directly with standalone LQR on newly frozen states."
        )
    else:
        recommendation = "B. Position/velocity-aware reward design"
        rationale = (
            "Strict success requires limiting excursion throughout the rollout, and a velocity recovery event "
            "can coexist with persistent position error. Test a reward term that distinguishes initial braking "
            "from sustained position bias while preserving the strict evaluator and an original-reward control."
        )
    lines.extend([
        f"**Recommended next milestone — {recommendation}.** {rationale}",
        "",
        "Stage 5 conclusions apply to the fixed budget, exact reset atoms and planar MuJoCo conditions. "
        "The five paired seeds constrain precision. A local torque slope can differ away from trim, "
        "and it cannot establish a global stability or safety guarantee.",
        "",
    ])
    return failures, recommendation


def verify_matched_reset_logs(runs):
    groups = {(r["manifest"]["arm"], r["manifest"]["seed"]): r["manifest"] for r in runs}
    starts_checked = 0
    for seed in SEEDS:
        for index in range(4):
            records = []
            for arm in ARMS:
                path = Path(groups[arm, seed]["run_dir"]) / "initial_states" / f"env_{index}.jsonl"
                records.append([json.loads(line) for line in path.read_text().splitlines()])
            for a, b, c, d in zip(*records):
                if (not a["pitch_rad"] == b["pitch_rad"] == c["pitch_rad"] == d["pitch_rad"]
                        or b["position_offset_m"] != d["position_offset_m"]
                        or c["axle_speed_m_s"] != d["axle_speed_m_s"]
                        or a["qpos"][0] != c["qpos"][0]
                        or a["qpos"][0] + b["position_offset_m"] != b["qpos"][0]
                        or a["qpos"][0] + d["position_offset_m"] != d["qpos"][0]):
                    raise ValueError(f"Reset stream divergence at seed {seed}, vector {index}, reset {a['reset_index']}")
                starts_checked += 1
    return starts_checked


def verify_evidence(run, evidence):
    ledger = json.loads((run / "summary.json").read_text())
    rows = evidence["runs"]
    cases = {"confirmation_moderate": 32, "confirmation_stress": 32, "stage4_recovery": 72, "stage3_nominal": 32}
    if ([(r["manifest"]["arm"], r["manifest"]["seed"]) for r in rows] != list(JOBS)
            or len({r["manifest"]["run_dir"] for r in rows}) != 20
            or len(ledger["results"]) != 20 or any(r["status"] != "COMPLETED" for r in ledger["results"])
            or sum(r["manifest"]["actual_timesteps"] for r in rows) != 3_031_040):
        raise ValueError("Incomplete or duplicate verified training evidence")
    for r in rows:
        m = r["manifest"]
        if ((m["requested_timesteps"], m["actual_timesteps"], m["updates_completed"]) != (150000, ACTUAL, UPDATES)
                or sum(r["reset_categories"].values()) != r["episode_count"] + m["n_envs"]):
            raise ValueError(f"Training or reset-log budget mismatch: {m['run_id']}")
    lqr = evidence["lqr"]
    if (sum(r["pass"] for r in select(lqr, "stage4_recovery")),
            sum(r["pass"] for r in select(lqr, "stage3_nominal"))) != (52, 32):
        raise ValueError("Historical LQR scalar replay parity failed")
    traces = 0
    for r in [*rows, lqr]:
        if {k: len(v) for k, v in r["final"].items()} != cases:
            raise ValueError("Final replay matrix incomplete")
        for policy in (r["final"], r.get("best", {})):
            for suite, episodes in policy.items():
                actual_ids = {e["state"] for e in episodes}
                reference_ids = {e["state"] for e in lqr["final"][suite]}
                if (len(episodes) != cases[suite] or actual_ids != reference_ids or len(actual_ids) != len(episodes)
                        or any(e["verdict"] == "INVALID_EVIDENCE" for e in episodes)):
                    raise ValueError("Invalid or unpaired replay evidence")
        name = f'{r["manifest"]["arm"]}_s{r["manifest"]["seed"]}' if "manifest" in r else "LQR"
        with gzip.open(run / "evaluation" / f"{name}_trajectories.jsonl.gz", "rt") as stream:
            trajectory = [json.loads(line) for line in stream]
        expected = {row["state"]: row["steps"] for row in select(r)}
        if len(trajectory) != len(expected) or {t["state"] for t in trajectory} != set(expected):
            raise ValueError(f"Missing or duplicated confirmation trajectory for {name}")
        for t in trajectory:
            n = expected[t["state"]]
            if not (len(t["x_m"]) == len(t["pitch_deg"]) == n and len(t["vx_m_s"]) == n+1
                    and math.isclose(t["dt_s"], .01)):
                raise ValueError(f"Misaligned physical trace for {name}/{t['state']}")
        traces += len(trajectory)
    return traces, verify_matched_reset_logs(rows)


def reproduce_section(lines, run, rows, traces):
    export = run / "evaluation"
    replays = sum(len(points) for r in rows for points in r["final"].values()) + 168
    best_extra = sum(64 for r in rows if r["best_update"] != UPDATES)
    lines.extend([
        "## Evidence and reproduction", "",
        f"Final policies and LQR produced {replays:,} graded rollouts with {traces:,} complete or termination-bounded "
        f"confirmation trajectories. Selected-best models added {best_extra:,} replays, with final-equivalent "
        "selections using their matching update-37 records. All included evidence passed the trace contract.", "",
        f'- {path_link(run / "summary.json", "Training ledger and run logs")}',
        f'- {path_link(export / "evaluation.json", "Per-seed replay, optimizer and local feedback records")}',
        f'- {path_link(export / "factorial_analysis.json", "Factorial inference and physical summaries")}',
        f'- {path_link(export / "evidence.sha256", "Evaluation, report and figure hashes")}',
        "",
        "Use the existing WSL2 RL venv from the repository root. The default runner inventories verified jobs, "
        "and the replay command writes into a fresh directory.",
        "",
        "```bash", "unset PYTHONPATH", "export MUJOCO_GL=disable PYTHONNOUSERSITE=1",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        ".venv-rl/bin/python -m scripts.run_stage5",
        'review=$(mktemp -d /tmp/wlstage5-review.XXXXXX)',
        f'.venv-rl/bin/python -m docs.stage5.evaluate {run.relative_to(ROOT)}/summary.json "$review/replay"',
        "```", "",
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    report = args.report.resolve()
    base = report.read_text()
    if "## Twenty training runs" in base:
        raise ValueError("This report already contains verified results")
    export = run / "evaluation"
    evidence = json.loads((export / "evaluation.json").read_text())
    traces, matched_resets = verify_evidence(run, evidence)
    rows, lqr = evidence["runs"], evidence["lqr"]
    runs = {(r["manifest"]["arm"], r["manifest"]["seed"]): r for r in rows}
    lines = []
    training_section(lines, runs)
    lines.extend([
        f"Across the common prefix in each seed and vector, {matched_resets:,} reset ordinals had matching pitch "
        "draws across all four arms, matching position draws in B and D, and matching velocity draws in C and D.",
        "",
        "| Arm | Nominal | Position only | Velocity only | Both |",
        "|---|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        counts = Counter()
        for seed in SEEDS:
            counts.update(runs[arm, seed]["reset_categories"])
        parts = [f"{counts[category]:,}" for category in ("nominal", "position_only", "velocity_only", "position_and_velocity")]
        lines.append(f"| {LABELS[arm]} | " + " | ".join(parts) + " |")
    lines.append("")
    tables, factorial = performance_section(lines, runs, lqr)
    confirmation, direction = physical_section(lines, runs, lqr)
    feedback = feedback_section(lines, runs, lqr)
    failures, recommendation = interpretation(lines, runs, tables, factorial, direction)
    reproduce_section(lines, run, rows, traces)
    render(rows, export, report.parent / "stage5")
    for name, count in (("learning_curves.svg", 144), ("outward_braking.svg", 126)):
        root = ElementTree.parse(report.parent / "stage5" / name).getroot()
        if len(root.findall(".//{http://www.w3.org/2000/svg}polyline")) != count:
            raise ValueError(f"Figure curves missing from {name}")
    analysis = export / "factorial_analysis.json"
    with analysis.open("x") as stream:
        json.dump({"tables": tables, "factorial": factorial, "confirmation": confirmation, "direction": direction,
                   "feedback": feedback, "failure_modes": failures, "recommendation": recommendation, "matched_reset_ordinals": matched_resets},
                  stream, indent=2, allow_nan=False)
    full = base.rstrip() + "\n\n" + "\n".join(lines) + "\n"
    hashfile = export / "evidence.sha256"
    for link in re.findall(r"\]\(([^)]+)\)", full):
        target = (report.parent / link).resolve()
        if target != hashfile and not target.exists():
            raise ValueError(f"Report link target missing: {target}")
    subprocess.run(["git", "diff", "--check"], cwd=ROOT, check=True)
    temp = report.with_suffix(".pending")
    with temp.open("x") as stream:
        stream.write(full)
    files = [run / "summary.json", export / "evaluation.json", analysis, *sorted(export.glob("*.gz")),
             *sorted((report.parent / "stage5").glob("*.py")), *sorted((report.parent / "stage5").glob("*.svg"))]
    with hashfile.open("x") as stream:
        for path in files:
            stream.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT)}\n")
        stream.write(f"{hashlib.sha256(temp.read_bytes()).hexdigest()}  {report.relative_to(ROOT)}\n")
    temp.replace(report)
    subprocess.run(["sha256sum", "-c", str(hashfile)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    print("Verified 20 unique jobs, all physical replay evidence, historical LQR parity, links and figures.")
    print(f"Stage 5 report complete: {report}", flush=True)


if __name__ == "__main__":
    main()
