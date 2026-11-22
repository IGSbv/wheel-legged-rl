"""Build the Stage 6 pilot report from paired, verified rollout evidence."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree

import numpy as np

from docs.stage4.summarize import paired
from docs.stage5.report import motion
from docs.stage6.evaluate import PRIMARY, rms, write_json
from docs.stage6.plots import render
from rl.stage6 import ACTUAL, ARMS, JOBS, ROOT, SEEDS, UPDATES
from rl.stage6_suite import load_suite

SUITES = {PRIMARY: 80, "stage5_confirmation": 64, "selection_reference": 15}
GROUPS = ("all", "nominal", "inward", "outward", "moderate_outward", "stress_outward")


def link(path, label):
    relative = Path(path).resolve().relative_to(ROOT).as_posix()
    return f"[{label}](../{relative})"


def subset(rows, group):
    if group == "all":
        return rows
    if group == "nominal":
        return [r for r in rows if r["group"] == "nominal"]
    if group in ("outward", "inward"):
        return [r for r in rows if r["direction"] == group and r["group"] != "nominal"]
    intensity, direction = group.split("_")
    return [r for r in rows if r["group"] == intensity and r["direction"] == direction]


def compare(reference, candidate):
    before, after = ({row["state"]: row for row in rows} for rows in (reference, candidate))
    if (set(before) != set(after) or len(before) != len(reference) or len(after) != len(candidate)
            or any(before[key]["pass"] not in (True, False) or after[key]["pass"] not in (True, False) for key in before)):
        raise ValueError("Unpaired or duplicate case results")
    gains = [key for key in before if not before[key]["pass"] and after[key]["pass"]]
    losses = [key for key in before if before[key]["pass"] and not after[key]["pass"]]
    ref_total = sum(row["pass"] for row in reference)
    ppo_total = sum(row["pass"] for row in candidate)
    if len(gains) - len(losses) != ppo_total - ref_total:
        raise ValueError("Paired net success identity failed")
    return {"states": len(reference), "baseline_pass": ref_total, "policy_pass": ppo_total,
            "gain_ids": gains, "loss_ids": losses, "net": ppo_total-ref_total,
            "net_pp": 100*(ppo_total-ref_total)/len(reference)}


def by_group(reference, candidate):
    return {g: compare(subset(reference, g), subset(candidate, g)) for g in GROUPS}


def physical(rows):
    summary = motion(rows)
    return {**summary, "mean_outward_mm": float(np.mean([r["outward_excursion_m"] for r in rows]))*1000,
            "max_pitch_deg": max(r["max_pitch_deg"] for r in rows),
            "baseline_rms_nm": rms([r["baseline_rms_nm"] for r in rows]),
            "residual_rms_nm": rms([r["residual_rms_nm"] for r in rows]),
            "realized_rms_nm": rms([r["realized_residual_rms_nm"] for r in rows]),
            "residual_clip_fraction": sum(r["clipped_residual_steps"] for r in rows)/sum(r["steps"] for r in rows),
            "total_clip_fraction": sum(r["total_clip_steps"] for r in rows)/sum(r["steps"] for r in rows),
            "x_align": [sum(r["residual_sign_x"][i] for r in rows) for i in range(3)],
            "vx_align": [sum(r["residual_sign_vx"][i] for r in rows) for i in range(3)]}


def report_jobs(lines, runs, baseline, summaries):
    lines.extend(["## Fixed-budget pilot results", "",
                  "| Seed | Arm | Manifest | Strict pass | New passes on LQR failures | Lost LQR passes | Net Δ | Nominal losses | Outward gain / loss | Selected best update / pass |",
                  "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in runs:
        m = r["manifest"]
        primary = r["final"][PRIMARY]
        group = by_group(baseline[PRIMARY], primary)
        all_states, nominal, outward = (group[k] for k in ("all", "nominal", "outward"))
        best = compare(baseline[PRIMARY], r["best"])
        selection = compare(baseline["selection_reference"], r["final"]["selection_reference"])
        historical = compare(baseline["stage5_confirmation"], r["final"]["stage5_confirmation"])
        summaries[m["run_id"]] = {"arm": m["arm"], "seed": m["seed"],
                                  "groups": group, "physical": physical(primary),
                                  "outward": physical(subset(primary, "outward")),
                                  "selection": selection, "stage5_confirmation": historical, "best": best}
        manifest = link(Path(m["run_dir"]) / "manifest.json", m["run_id"])
        lines.append(f'| {m["seed"]} | {m["arm"]} | {manifest} | {all_states["policy_pass"]}/80 '
                     f'| {len(all_states["gain_ids"])}/{80-all_states["baseline_pass"]} '
                     f'| {len(all_states["loss_ids"])}/{all_states["baseline_pass"]} | {all_states["net"]:+d} '
                     f'| {len(nominal["loss_ids"])} | {len(outward["gain_ids"])} / {len(outward["loss_ids"])} '
                     f'| {r["best_metadata"]["completed_optimizer_updates"]} / {best["policy_pass"]}/80 |')
    base = sum(r["pass"] for r in baseline[PRIMARY])
    lines.extend(["", f"Direct LQR passed **{base}/80**. New passes use the LQR-failing states as their denominator. "
                  "Lost passes use the states LQR passed. The net column is gains minus losses. "
                  "Selected-best results use the checkpoint chosen on the 15-state suite.",
                  "", "| Seed | Arm | Saved update-13 SHA-1 | Training episodes | Selection-suite pass / losses | Stage 5 confirmation net |",
                  "|---:|---|---|---:|---:|---:|"])
    for r in runs:
        m = r["manifest"]
        data = summaries[m["run_id"]]
        s, historical = data["selection"], data["stage5_confirmation"]
        lines.append(f'| {m["seed"]} | {m["arm"]} | `{r["final_metadata"]["model_sha1"]}` | {r["episode_count"]} | '
                     f'{s["policy_pass"]}/15 / {len(s["loss_ids"])} | {historical["net"]:+d} |')
    lines.extend([
        "", "| Arm | Final rolling episode return | Approximate KL | Gaussian action clip | Training LQR / residual / applied torque RMS (N·m) |",
        "|---|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        group = [r for r in runs if r["manifest"]["arm"] == arm]

        def span(tag, scale=1.):
            points = [r["optimizer"][tag][-1] for r in group]
            if any(step != ACTUAL or not np.isfinite(value) for step, value in points):
                raise ValueError(f"Invalid training diagnostic {tag}")
            values = [scale * value for _, value in points]
            return f"{min(values):.3g}–{max(values):.3g}"

        rms_fields = ("lqr_nm", "residual_nm", "command_nm")
        values = " / ".join(span(f"residual/{key}_rms") for key in rms_fields)
        lines.append(f'| {arm} | {span("rollout/ep_rew_mean")} | {span("train/approx_kl")} | '
                     f'{span("policy/gaussian_clip_frac", 100)}% | {values} |')
    lines.extend(["", "Training cells are ranges across the three seeds at update 13.", ""])


def outcomes(lines, summaries, baseline):
    lines.extend(["### Paired recovery effects", "",
                  "| Subset | LQR pass | R1 seed nets | R1 mean net / SD | R2 seed nets | R2 mean net / SD |",
                  "|---|---:|---|---:|---|---:|"])
    stats = {}
    for group in GROUPS:
        ref = subset(baseline[PRIMARY], group)
        records = {}
        line = [group.replace("_", " ").capitalize(), f"{sum(r['pass'] for r in ref)}/{len(ref)}"]
        for arm in ARMS:
            data = sorted((v for v in summaries.values() if v["arm"] == arm), key=lambda v:v["seed"])
            contrasts = [r["groups"][group] for r in data]
            seed_nets = [x["net"] for x in contrasts]
            stats_row = paired([x["net_pp"] for x in contrasts])
            records[arm] = {"seed_nets": seed_nets, **stats_row}
            line += [", ".join(f"{x:+d}" for x in seed_nets), f'{stats_row["mean_pp"]:+.2f} / {stats_row["sd_pp"]:.2f} pp']
        stats[group] = records
        lines.append("| " + " | ".join(line) + " |")
    lines.extend(["", "| Primary arm | Mean difference (pp) | Between-seed SD (pp) | 95% paired t interval (pp) |",
                  "|---|---:|---:|---:|"])
    for arm, entry in stats["all"].items():
        lo, hi = entry["ci95_pp"]
        lines.append(f'| {arm} | {entry["mean_pp"]:+.2f} | {entry["sd_pp"]:.2f} | [{lo:+.2f}, {hi:+.2f}] |')
    lines.extend(["",
                  "Seed nets are ordered 60, 61, 62. Percentages use the number of states in that subset. "
                  "The intervals use the three training seeds with two degrees of freedom. State replays within "
                  "a seed are repeated measurements on a fixed grid. The small seed count limits inference.",
                  ""])
    return stats


def physical_section(lines, summaries, baseline):
    lines.extend(["### Individual physical outcomes", "",
                  "| Seed | Arm | Survived | Mean / max peak X | Mean outward addition | Final signed / abs. X | Signed final-window bias | Position RMS | Pitch RMS / max | Outside 100 mm |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    all_records = [{"seed": "—", "arm": "LQR", "physical": physical(baseline[PRIMARY]),
                    "outward": physical(subset(baseline[PRIMARY], "outward"))}, *summaries.values()]
    for r in all_records:
        m = r["physical"]
        lines.append(f'| {r["seed"]} | {r["arm"]} | {m["survived"]}/80 | '
                     f'{m["mean_peak_x_m"]*1e3:.1f} / {m["max_peak_x_m"]*1e3:.1f} mm | {m["mean_outward_mm"]:.1f} mm '
                     f'| {m["final_x_m"]*1e3:+.1f} / {m["mean_final_abs_x_m"]*1e3:.1f} mm '
                     f'| {m["final_window_x_bias_m"]*1e3:+.1f} mm | {m["rms_x_m"]*1e3:.1f} mm '
                     f'| {m["pitch_rms_deg"]:.3f}° / {m["max_pitch_deg"]:.2f}° | {m["outside_envelope_s"]:.2f} s |')
    lines.extend(["",
                  "Additional outward excursion uses signed X along the start offset. Absolute peak includes excursions "
                  "on either side. Final-window quantities use up to the last 250 observed samples. Time beyond the "
                  "cap counts the observed 10 ms samples. Early termination shortens that window.", "",
                  "| Seed | Arm | LQR term RMS | Requested residual RMS | Realized correction RMS | Actual applied RMS | Network / sum clipping | Actuator saturation | Wheel unload / support / invalid |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in all_records:
        m = r["physical"]
        lines.append(f'| {r["seed"]} | {r["arm"]} | {m["baseline_rms_nm"]:.3f} | {m["residual_rms_nm"]:.3f} | '
                     f'{m["realized_rms_nm"]:.3f} | {m["torque_rms_Nm"]:.3f} N·m | '
                     f'{100*m["residual_clip_fraction"]:.2f}% / {100*m["total_clip_fraction"]:.2f}% | '
                     f'{100*m["saturation_fraction"]:.3f}% | {m["unloading_episodes"]} / '
                     f'{m["body_support_episodes"]} / {m["invalid"]} |')
    lines.extend(["", "Torque columns use N·m per wheel. The baseline term for a residual policy is LQR evaluated on "
                  "that policy's visited state. Realized correction is measured actuator torque minus this baseline "
                  "term. Saturation uses measured force and the 7.999 N·m reporting threshold.", "",
                  "### Outward braking", "",
                  "| Seed | Arm | Pass | First-cycle speed drop | Mean additional outward X | Speed reached or reversed | Median time among events | Capped recovery time | Time outside | Residual sign with X / speed |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in all_records:
        m = r["outward"]
        signed = [f"{100*v[2]/sum(v):.1f}%" if sum(v) and r["arm"]!="LQR" else "—"
                  for v in (m["x_align"],m["vx_align"])]
        median = "—" if m["observed_median_s"] is None else f'{m["observed_median_s"]:.2f} s'
        lines.append(f'| {r["seed"]} | {r["arm"]} | {m["passes"]}/{m["states"]} | '
                     f'{m["first_braking_mm_s"]:+.2f} mm/s | {m["mean_outward_mm"]:.1f} mm | '
                     f'{m["events_observed"]}/{m["events_eligible"]} | {median} | {m["capped_event_mean_s"]:.2f} s | '
                     f'{m["outside_envelope_s"]:.2f} s | {" / ".join(signed)} |')
    lines.extend(["",
                  "A positive first-cycle speed drop means early braking. Speed recovery is the first projected torso "
                  "speed below or equal to 0.020 m/s, including reversals. The capped timing assigns five seconds to "
                  "misses. Residual sign columns count a positive signed product on each observed cycle. "
                  "The measured velocity change supplies the physical braking evidence.", "",
                  "![Position, longitudinal velocity and pitch on two outward starts](stage6/recovery_trajectories.svg)",
                  "", "![Torque decomposition at seed 61](stage6/torque_decomposition.svg)", ""])


def verify(run, evidence):
    rows = evidence["runs"]
    ledger = json.loads((run / "summary.json").read_text())
    ids = [(r["manifest"]["arm"], r["manifest"]["seed"]) for r in rows]
    if (ids != list(JOBS) or len({r["manifest"]["run_id"] for r in rows}) != 6
            or [r["runner"] for r in rows] != ledger["results"]
            or any(r["status"] != "COMPLETED" for r in ledger["results"])
            or sum(r["manifest"]["actual_timesteps"] for r in rows) != 319488
            or any(r["manifest"]["updates_completed"] != UPDATES for r in rows)):
        raise ValueError("Incomplete or duplicate verified Stage 6 pilot")
    base = evidence["lqr"]
    for group, cases in base.items():
        if len(cases) != SUITES[group]:
            raise ValueError("Missing reference episodes")
    frozen = {r["condition"]["name"]: r for r in load_suite()["states"]}
    n_traces = 0
    policies = [(f'{r["manifest"]["arm"]}_s{r["manifest"]["seed"]}', r["final"], r["best"],
                 ARMS[r["manifest"]["arm"]]) for r in rows]
    for name, results, best, limit in [*policies, ("LQR", base, None, 0.)]:
        if {key: len(rows) for key, rows in results.items()} != SUITES:
            raise ValueError(f"Wrong replay matrix for {name}")
        for suite, outcomes in results.items():
            compare(base[suite], outcomes)
            if any(row["verdict"] == "INVALID_EVIDENCE" for row in outcomes):
                raise ValueError(f"Invalid physical evidence for {name}/{suite}")
        if best is not None:
            compare(base[PRIMARY], best)
            if any(row["verdict"] == "INVALID_EVIDENCE" for row in best):
                raise ValueError(f"Invalid selected-best evidence for {name}")
        expected = {r["state"]: r["steps"] for r in results[PRIMARY]}
        seen = set()
        with gzip.open(run / "evaluation" / f"{name}_traces.jsonl.gz", "rt") as stream:
            for line in stream:
                row = json.loads(line)
                key = row["state"]
                if (key in seen or row["initial_qpos"] != frozen[key]["qpos"]
                        or row["initial_qvel"] != frozen[key]["qvel"]):
                    raise ValueError(f"Initial state trace mismatch: {name}/{key}")
                seen.add(key)
                n = expected[key]
                if (len(row["x_m"]) != n+1 or len(row["vx_m_s"]) != n+1 or row["dt_s"] != .01
                        or any(len(row[k]) != n for k in
                               ("controls", "pitch_deg", "low_left_n", "low_right_n", "torso_touch", "leg_touch"))):
                    raise ValueError(f"Trace alignment failed: {name}/{key}")
                controls = row["controls"]
                raw = np.array([c["raw_policy_action"] for c in controls])
                lqr = np.array([c["lqr_nm"] for c in controls])
                correction = np.array([c["residual_nm"] for c in controls])
                cmd = np.array([c["command_nm"] for c in controls])
                if not np.isfinite(raw).all():
                    raise ValueError(f"Nonfinite actor output: {name}/{key}")
                np.testing.assert_array_equal(correction, limit*np.clip(raw, -1, 1))
                np.testing.assert_array_equal(cmd, np.clip(lqr+correction, -8, 8))
                for side in ("left", "right"):
                    np.testing.assert_allclose([c[f"{side}_nm"] for c in controls], cmd, atol=1e-10, rtol=0)
                n_traces += 1
        if seen != set(frozen):
            raise ValueError(f"Missing frozen traces for {name}")
    return n_traces


def evidence_section(lines, run, runs, traces):
    output = run/"evaluation"
    checked = 159*(len(runs)+1)
    secondary = 80*sum(r["best_metadata"]["completed_optimizer_updates"] != UPDATES for r in runs)
    lines.extend([
        "## Reproducibility and limitations", "",
        f"The final replay includes {checked:,} graded episodes and {traces:,} stored primary trajectories. "
        f"Selected-best policies added {secondary} replays. For a selected update-13 alias, the corresponding final "
        "records serve both roles. The original LQR comparator reproduced the preflight state-by-state outcomes. "
        "The analysis verified the torque identity, all stored initial generalized states, the state-by-state "
        "gain/loss identity, and the final checkpoint aliases. All accepted trajectories had valid evidence.",
        "",
        f'- {link(run/"summary.json", "Sequential pilot ledger and child logs")}',
        f'- {link(output/"evaluation.json", "Per-state results and optimizer diagnostics")}',
        f'- {link(output/"paired_analysis.json", "Gain and regression state IDs and seed-level statistics")}',
        f'- {link(output/"evidence.sha256", "Replay, figure and report SHA-256 inventory")}',
        "",
        "From the repository root with the existing WSL2 RL environment:",
        "", "```bash", "unset PYTHONPATH", "export MUJOCO_GL=disable PYTHONNOUSERSITE=1",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        ".venv-rl/bin/python -m scripts.run_stage6",
        'review=$(mktemp -d /tmp/wlstage6-review.XXXXXX)',
        f'.venv-rl/bin/python -m docs.stage6.evaluate {run.relative_to(ROOT)}/summary.json "$review/replay"',
        "```", "",
        "The action limits bound the command contribution on this fixed MuJoCo model. The three-seed results "
        "apply to the chosen reward, resets, gains and observation timing. Hardware transfer, model uncertainty, "
        "and the closed-loop region of attraction remain unmeasured.", "",
    ])


def recommendation(lines, summaries, stats):
    lines.extend(["## Interpretation and recommendation", ""])
    eligible = []
    for arm in ARMS:
        cases = [r for r in summaries.values() if r["arm"] == arm]
        totals = [r["groups"]["all"] for r in cases]
        gan = sum(len(r["gain_ids"]) for r in totals)
        los = sum(len(r["loss_ids"]) for r in totals)
        nom = sum(len(r["groups"]["nominal"]["loss_ids"]) for r in cases)
        outward = sum(r["groups"]["outward"]["net"] for r in cases)
        lines.append(f"- **{arm}** recovered {gan} LQR failures and lost {los} LQR successes across the three "
                     f"seeds, with {nom} nominal losses and a net {outward:+d} outward passes.")
        if all(r["groups"]["all"]["net"] > 0 and r["groups"]["outward"]["net"] > 0
               and not r["groups"]["nominal"]["loss_ids"] and not r["selection"]["loss_ids"] for r in cases):
            eligible.append(arm)
    if eligible:
        arm = max(eligible, key=lambda name: stats["all"][name]["mean_pp"])
        choice = "A. Expand residual PPO to a matched 150k study."
        detail = (f"{arm} earned positive overall and outward nets in all three seeds, and preserved every "
                  "nominal and selection-suite success. A larger paired study can test whether the gain "
                  "persists with additional seeds and different feasible outward starts.")
    else:
        choice = "B. Revise the residual objective or action envelope."
        detail = ("The pilot did not show a repeatable outward and overall advantage coupled with nominal "
                  "preservation across all three seeds. Use the gain and loss states to design a single "
                  "controlled revision that tests early braking while preserving the baseline successes.")
    lines.extend(["", detail, "", f"**{choice}**"])
    return choice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    run, report = args.run.resolve(), args.report.resolve()
    base = report.read_text()
    if "## Fixed-budget pilot results" in base:
        raise ValueError("This report already has verified results")
    output = run/"evaluation"
    evaluation = output/"evaluation.json"
    evidence = json.loads(evaluation.read_text())
    traces = verify(run, evidence)
    rows, lqr = evidence["runs"], evidence["lqr"]
    summaries, lines = {}, []
    report_jobs(lines, rows, lqr, summaries)
    stats = outcomes(lines, summaries, lqr)
    physical_section(lines, summaries, lqr)
    evidence_section(lines, run, rows, traces)
    choice = recommendation(lines, summaries, stats)
    render(output, report.parent/"stage6")
    for name, count in (("recovery_trajectories.svg", 42), ("torque_decomposition.svg", 12)):
        root = ElementTree.parse(report.parent/"stage6"/name).getroot()
        if len(root.findall(".//{http://www.w3.org/2000/svg}polyline")) != count:
            raise ValueError(f"Missing curves in {name}")
    analysis = output/"paired_analysis.json"
    write_json(analysis, {"by_run": summaries, "by_subset": stats, "recommendation": choice,
                          "lqr": {g: physical(subset(lqr[PRIMARY], g)) for g in GROUPS}})
    full = base.rstrip()+"\n\n"+"\n".join(lines).rstrip()+"\n"
    checksum = output/"evidence.sha256"
    for match in re.findall(r"\]\(([^)]+)\)", full):
        target = (report.parent/match).resolve()
        if target != checksum and not target.exists():
            raise ValueError(f"Missing evidence link: {match}")
    subprocess.run(["git", "diff", "--check"], cwd=ROOT, check=True)
    temp = report.with_suffix(".pending")
    with temp.open("x") as stream:
        stream.write(full)
    entries = [run/"summary.json", evaluation, analysis, *sorted(output.glob("*.gz")),
               *sorted((report.parent/"stage6").glob("*.py")), *sorted((report.parent/"stage6").glob("*.svg"))]
    with checksum.open("x") as stream:
        for path in entries:
            stream.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT)}\n")
        stream.write(f"{hashlib.sha256(temp.read_bytes()).hexdigest()}  {report.relative_to(ROOT)}\n")
    temp.replace(report)
    subprocess.run(["sha256sum", "-c", str(checksum)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    print("Stage 6 report complete and verified.", flush=True)


if __name__ == "__main__":
    main()
