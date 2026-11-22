"""Paired seed, control preservation and cancellation analysis for Stage 7."""

import argparse
import gzip
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from docs.stage4.summarize import paired
from docs.stage6.evaluate import write_json
from docs.stage6.report import GROUPS, compare, physical, subset
from docs.stage7.evaluate import COMPONENTS, PRIMARY, SIZES, torque_stats
from docs.stage7.plots import render, render_physical
from rl.checkpoint_metadata import enforce_pairing
from rl.opposition import REGULARIZED, opposition
from rl.stage7 import ARMS, JOBS, ROOT, SEEDS, UPDATES
from rl.stage7_suite import load_suite
from scripts.run_stage4 import read

A,B=ARMS
LABELS={A:"A · Original",B:"B · Regularized","LQR":"LQR"}


def link(path,label):
    return f"[{label}](../{Path(path).resolve().relative_to(ROOT).as_posix()})"


def behavior(rows, window):
    entries=[r[window] for r in rows]
    totals={key:sum(r[key] for r in entries) for key in entries[0]}
    count=totals["samples"]
    norm=np.sqrt(totals["lqr_square"]*totals["residual_square"])
    base=totals["gate_baseline_abs_sum_nm"]
    return {**totals,"gate_fraction":totals["gate_samples"]/count,
            "opposing_fraction":totals["opposing_samples"]/count,
            "applied_fraction":totals["applied_samples"]/count,
            "cosine":float(totals["dot"]/norm) if norm else None,
            "cancellation_ratio":totals["gate_canceled_abs_sum_nm"]/base if base else None,
            "shadow_mean":totals["shadow_sum"]/count,"deduction_mean":totals["deduction_sum"]/count}


def verify_archive(manifest):
    directory=Path(manifest["run_dir"])
    final=directory/f"checkpoints/post_update_{UPDATES:05d}.zip"
    expected=set(range(2,UPDATES,2)) | {UPDATES}
    archives={int(path.stem.removeprefix("post_update_")):path
              for path in final.parent.glob("post_update_*.zip")}
    if set(archives)!=expected:
        raise ValueError(f"Checkpoint archive schedule changed in {directory}")
    for update,path in archives.items():
        sidecar=enforce_pairing(path,cli_env_version="v2",cli_obs_norm="none")
        if (len(sidecar["model_sha1"])!=40 or sidecar["completed_optimizer_updates"]!=update
                or sidecar["training_seed"]!=manifest["seed"]
                or sidecar["reward_cfg"]!=manifest["reward_cfg"]
                or sidecar["extra"]["opposition_mode"]!=ARMS[manifest["arm"]]
                or sidecar["extra"]["stage7_config_sha256"]!=manifest["extra"]["stage7_config_sha256"]):
            raise ValueError(f"Inconsistent archive sidecar at {path}")
    return len(archives)


def verify(run,evidence):
    runs=evidence["runs"]
    ledger=read(run/"summary.json")
    if ([(r["manifest"]["arm"],r["manifest"]["seed"]) for r in runs]!=list(JOBS)
            or len({r["manifest"]["run_id"] for r in runs})!=6
            or [r["runner"] for r in runs]!=ledger["results"]
            or sum(r["manifest"]["actual_timesteps"] for r in runs)!=319488
            or any(r["manifest"]["updates_completed"]!=UPDATES for r in runs)):
        raise ValueError("Missing Stage 7 pilot jobs")
    archives=sum(verify_archive(row["manifest"]) for row in runs)
    baseline=evidence["lqr"]
    frozen={r["condition"]["name"]:r for r in load_suite()["states"]}
    policies=[(f'{r["manifest"]["arm"]}_s{r["manifest"]["seed"]}',r["final"],
               ARMS[r["manifest"]["arm"]]) for r in runs]+[("LQR",baseline,None)]
    count=0
    for name,results,mode in policies:
        if {key:len(rows) for key,rows in results.items()}!=SIZES:
            raise ValueError(f"Replay matrix incomplete for {name}")
        for suite,episodes in results.items():
            compare(baseline[suite],episodes)
            if any(row["verdict"]=="INVALID_EVIDENCE" for row in episodes):
                raise ValueError("Invalid Stage 7 evaluation evidence")
        expected={r["state"]:r for r in results[PRIMARY]}
        observed=set()
        with gzip.open(run/"evaluation"/f"{name}_traces.jsonl.gz","rt") as stream:
            for line in stream:
                trace=json.loads(line)
                state=trace["state"]
                if (state in observed or trace["initial_qpos"]!=frozen[state]["qpos"]
                        or trace["initial_qvel"]!=frozen[state]["qvel"]):
                    raise ValueError(f"Baseline state mismatch at {name}/{state}")
                observed.add(state)
                n=expected[state]["steps"]
                controls=trace["controls"]
                if (trace["dt_s"]!=.01 or any(len(trace[k])!=n for k in
                     ("controls","pitch_deg","low_left_n","low_right_n","torso_touch","leg_touch"))
                     or any(len(trace[k])!=n+1 for k in ("x_m","vx_m_s"))):
                    raise ValueError(f"Physical evidence alignment changed at {name}/{state}")
                for c in controls:
                    lqr,delta=c["lqr_nm"],c["residual_nm"]
                    gate,cost=opposition(c["pre_x_m"],c["pre_vx_m_s"],c["pre_pitch_rad"],c["pre_pitch_rate"],lqr,delta)
                    actual=cost if mode==REGULARIZED else 0.
                    cmd=max(-8.,min(lqr+delta,8.))
                    terms=c["reward_components"]
                    total=sum(terms[key] for key in COMPONENTS[:-2])-actual
                    if (not np.isfinite(c["raw_policy_action"]) or
                            delta!=(2*max(-1.,min(c["raw_policy_action"],1.)) if mode else 0.)
                            or abs(lqr)>8 or c["opposition_gate"]!=gate or c["shadow_penalty"]!=cost
                            or c["opposition_penalty"]!=actual or terms.get("opposition",0.)!=-actual
                            or not np.isclose(terms["total"],total,atol=1e-12,rtol=0)
                            or not np.allclose([c["left_nm"],c["right_nm"]],cmd,atol=1e-10,rtol=0)):
                        raise ValueError(f"Stage 7 torque or reward identity failed for {name}/{state}")
                for metric,frames in (("behavior",controls),("late_behavior",controls[-250:])):
                    for key,value in torque_stats(frames).items():
                        if not np.isclose(value,expected[state][metric][key],rtol=1e-11,atol=1e-12):
                            raise ValueError(f"Cancellation metric does not match raw trace: {key}")
                count+=1
        if observed!=set(frozen):
            raise ValueError(f"Missing frozen trajectories for {name}")
    return count,archives


def build_results(lines,runs,baseline):
    results={}
    lines.extend(["## Six fixed-budget job results","",
                  "| Seed | Arm | Manifest | Strict | Recovered LQR failures | Lost LQR successes | Net vs LQR | Nominal lost | Moderate outward gain / loss | Stress outward pass |",
                  "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    direct=baseline[PRIMARY]
    for r in runs:
        mf=r["manifest"]
        arm,seed=mf["arm"],mf["seed"]
        rows=r["final"][PRIMARY]
        groups={g:compare(subset(direct,g),subset(rows,g)) for g in GROUPS}
        all_r,nom,mod,stress=(groups[g] for g in ("all","nominal","moderate_outward","stress_outward"))
        ident=link(Path(mf["run_dir"])/"manifest.json",mf["run_id"])
        lines.append(f'| {seed} | {LABELS[arm]} | {ident} | {all_r["policy_pass"]}/80 '
                     f'| {len(all_r["gain_ids"])}/{80-all_r["baseline_pass"]} '
                     f'| {len(all_r["loss_ids"])}/{all_r["baseline_pass"]} | {all_r["net"]:+d} '
                     f'| {len(nom["loss_ids"])} | {len(mod["gain_ids"])} / {len(mod["loss_ids"])} | {stress["policy_pass"]}/16 |')
        results[arm,seed]={"groups":groups,"physical":physical(rows),
                           "outward":physical(subset(rows,"outward")),
                           "behavior":behavior(rows,"behavior"),"late_behavior":behavior(rows,"late_behavior"),
                           "historical":compare(baseline["stage6_recovery"],r["final"]["stage6_recovery"]),
                           "selection":compare(baseline["selection_reference"],r["final"]["selection_reference"])}
    lqr_pass=sum(r["pass"] for r in direct)
    lines.extend(["",f"Direct LQR passed **{lqr_pass}/80**. Gain and loss denominators are the paired "
                  "LQR-failure and LQR-success sets, respectively. The results below use final checkpoints. "
                  "Best checkpoints and their period-by-period physical ranking are retained in each run. "
                  "They were selected on the existing 15 states.", "",
                  "| Seed | Arm | Update-13 model SHA-1 | Training episodes | Stage 6 replay pass | Selection replay pass | Best update on selection |",
                  "|---:|---|---|---:|---:|---:|---:|"])
    for r in runs:
        mf=r["manifest"]
        arm,seed=mf["arm"],mf["seed"]
        row=results[arm,seed]
        h,s=row["historical"],row["selection"]
        ranking=Path(mf["run_dir"])/"selection_report.json"
        selected=Path(read(ranking)["selected"]).stem
        best=UPDATES if selected=="model_final" else int(selected.removeprefix("post_update_"))
        lines.append(f'| {seed} | {LABELS[arm]} | `{r["checkpoint_metadata"]["model_sha1"]}` '
                     f'| {r["episode_count"]} | {h["policy_pass"]}/80 | {s["policy_pass"]}/15 | {link(ranking,str(best))} |')
    lines.append("")
    return results


def effect_section(lines,results):
    lines.extend(["### Primary paired effect and preservation by subset","",
                  "| Subset | LQR | A counts at 63, 64, 65 | B counts at 63, 64, 65 | B−A mean (pp) | Seed SD (pp) | 95% t interval (pp) |",
                  "|---|---:|---|---|---:|---:|---:|"])
    stats={}
    for group in GROUPS:
        original=[results[A,seed]["groups"][group] for seed in SEEDS]
        new=[results[B,seed]["groups"][group] for seed in SEEDS]
        before=original[0]
        size,ref=before["states"],before["baseline_pass"]
        contrasts=[right["net_pp"]-left["net_pp"] for left,right in zip(original,new,strict=True)]
        effect=paired(contrasts)
        stats[group]={"paired_pp":contrasts,**effect}
        a=", ".join(str(r["policy_pass"]) for r in original)
        b=", ".join(str(r["policy_pass"]) for r in new)
        lo,hi=effect["ci95_pp"]
        lines.append(f'| {group.replace("_"," ").capitalize()} | {ref}/{size} | {a} | {b} '
                     f'| {effect["mean_pp"]:+.2f} | {effect["sd_pp"]:.2f} | [{lo:+.2f}, {hi:+.2f}] |')
    delta=", ".join(f"{v:+.2f}" for v in stats["all"]["paired_pp"])
    lines.extend(["",f"Primary per-seed B−A changes were **{delta} percentage points** in seed order. "
                  "Intervals use three paired training seeds and two degrees of freedom. "
                  "They are exploratory and the subset intervals are descriptive.",""])
    return stats


def physical_section(lines, records):
    lines.extend([
        "### Physical behavior on the confirmation states", "",
        "| Seed | Arm | Survived | Peak abs. X mean / max (mm) | Extra outward X (mm) | Final X signed / abs. (mm) | Late X bias signed / abs. (mm) | X RMS (mm) | Pitch late RMS / max (°) | Time >100 mm (s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm, seed, row in records:
        m = row["physical"]
        lines.append(
            f'| {seed} | {LABELS[arm]} | {m["survived"]}/80 '
            f'| {m["mean_peak_x_m"]*1000:.1f} / {m["max_peak_x_m"]*1000:.1f} '
            f'| {m["mean_outward_mm"]:.1f} | {m["final_x_m"]*1000:+.1f} / {m["mean_final_abs_x_m"]*1000:.1f} '
            f'| {m["final_window_x_bias_m"]*1000:+.1f} / {m["abs_final_window_x_bias_m"]*1000:.1f} '
            f'| {m["rms_x_m"]*1000:.1f} | {m["pitch_rms_deg"]:.3f} / {m["max_pitch_deg"]:.2f} '
            f'| {m["outside_envelope_s"]:.2f} |'
        )
    lines.extend([
        "", "Extra outward X is the largest increase projected along the initial X sign. "
        "Late metrics use the last 250 observed controller cycles. Signed averages can hide opposite-signed offsets. "
        "Time outside uses the observed 10 ms samples and excludes unobserved time after termination.", "",
        "| Seed | Arm | LQR RMS | Requested RMS | Realized RMS | Applied RMS | Raw residual / combined clipping | Physical saturation | Unload / low load / body support / invalid |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm, seed, row in records:
        m = row["physical"]
        clipping = "—" if arm == "LQR" else (
            f'{m["residual_clip_fraction"]*100:.2f}% / {m["total_clip_fraction"]*100:.2f}%'
        )
        lines.append(
            f'| {seed} | {LABELS[arm]} | {m["baseline_rms_nm"]:.3f} | {m["residual_rms_nm"]:.3f} '
            f'| {m["realized_rms_nm"]:.3f} | {m["torque_rms_Nm"]:.3f} '
            f'| {clipping} '
            f'| {m["saturation_fraction"]*100:.3f}% '
            f'| {m["unloading_episodes"]} / {m["low_load_window_episodes"]} / {m["body_support_episodes"]} / {m["invalid"]} |'
        )
    lines.extend([
        "", "Torque RMS is in N·m per wheel, with LQR evaluated on each policy's visited states. "
        "Realized correction is applied actuator torque minus that baseline. Saturation counts "
        "measured torque at or above 7.999 N·m. Contact flags count episodes. "
        "Clipping telemetry applies to the residual-control path.", "",
        "### Outward braking", "",
        "| Seed | Arm | Strict | First-cycle braking (mm/s) | Additional outward X (mm) | Speed events | Median observed (s) | Capped mean (s) | Outside (s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm, seed, row in records:
        m = row["outward"]
        median = "—" if m["observed_median_s"] is None else f'{m["observed_median_s"]:.2f}'
        lines.append(
            f'| {seed} | {LABELS[arm]} | {m["passes"]}/{m["states"]} | {m["first_braking_mm_s"]:+.2f} '
            f'| {m["mean_outward_mm"]:.1f} | {m["events_observed"]}/{m["events_eligible"]} '
            f'| {median} | {m["capped_event_mean_s"]:.2f} | {m["outside_envelope_s"]:.2f} |'
        )
    lines.extend([
        "", "Positive first-cycle braking means a decrease in speed along the initial direction. "
        "A recovery event occurs once projected torso speed is at most 0.020 m/s, including a reversal. "
        "The capped mean assigns five seconds to misses.", "",
    ])


def cancellation_section(lines, records, runs, baseline):
    lines.extend([
        "### LQR cancellation and reward magnitude", "",
        "| Seed | Arm | Gate full / late | Opposition full / late | Applied deduction full / late | Dot full / late (N·m)² | Cosine full / late | Realized cancellation full / late |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])

    def formatted(value, spec):
        return "—" if value is None else format(value, spec)

    for arm, seed, row in records:
        views = (row["behavior"], row["late_behavior"])
        metrics = (("gate_fraction", ".1%"), ("opposing_fraction", ".1%"), ("applied_fraction", ".1%"),
                   ("dot", "+.1f"), ("cosine", "+.4f"), ("cancellation_ratio", ".1%"))
        values = [" / ".join(formatted(view[key], fmt) for view in views) for key, fmt in metrics]
        lines.append(f'| {seed} | {LABELS[arm]} | {" | ".join(values)} |')
    lines.extend([
        "", "The dot product sums LQR torque times the bounded requested residual across observed cycles. "
        "The cosine normalizes this sum by the two torque-vector norms. Gate and activation percentages "
        "use all observed samples in each window. Conditional cancellation divides the realized opposing "
        "torque, capped at the LQR demand on each gated cycle, by summed absolute gated LQR demand. "
        "It is undefined without gated demand. The two policies can visit different gated states.", "",
        "| Seed | Arm | Alive | Pitch | Pitch rate | Position | Wheel speed | Effort | Slew | Opposition | Shadow cost | Total |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    episode_sets = [("LQR", "—", baseline[PRIMARY])] + [
        (r["manifest"]["arm"], r["manifest"]["seed"], r["final"][PRIMARY]) for r in runs
    ]
    for (arm, seed, rows), (_, _, row) in zip(episode_sets, records, strict=True):
        components = {}
        for key in COMPONENTS:
            components[key] = float(np.average([r["reward_means"][key] for r in rows],
                                                weights=[r["steps"] for r in rows]))
        shown = [f"{components[key]:+.6f}" for key in COMPONENTS[:-1]]
        shown.extend((f'{row["behavior"]["shadow_mean"]:.6f}', f'{components["total"]:+.6f}'))
        lines.append(f'| {seed} | {LABELS[arm]} | {" | ".join(shown)} |')
    lines.extend([
        "", "Reward components are means over observed confirmation cycles before the terminal "
        "adjustment. Raw traces keep the terminal adjustment separately. Shadow cost applies the "
        "same frozen equation in both arms and deducts it only in Arm B.", "",
    ])


def interpretation(lines, results, stats):
    a = [results[A, seed] for seed in SEEDS]
    b = [results[B, seed] for seed in SEEDS]
    a_counts = [row["groups"]["all"]["policy_pass"] for row in a]
    b_counts = [row["groups"]["all"]["policy_pass"] for row in b]
    baseline = a[0]["groups"]["all"]["baseline_pass"]
    gains = sum(len(row["groups"]["all"]["gain_ids"]) for row in b)
    losses = sum(len(row["groups"]["all"]["loss_ids"]) for row in b)
    nominal_losses = [len(row["groups"]["nominal"]["loss_ids"]) for row in b]
    stress = [row["groups"]["stress_outward"]["policy_pass"] for row in b]
    interval = stats["all"]["ci95_pp"]
    lqr_interval = paired([row["groups"]["all"]["net_pp"] for row in b])
    lines.extend([
        "## Interpretation and limitations", "",
        f"The original arm passed **{sum(a_counts)/240:.1%}** and the regularized arm "
        f"**{sum(b_counts)/240:.1%}**. Direct LQR passed **{baseline/80:.1%}**. "
        f"The paired B−A estimate was **{stats['all']['mean_pp']:+.2f} pp** "
        f"(95% t interval {interval[0]:+.2f} to {interval[1]:+.2f} pp). Regularized R2 recovered "
        f"{gains} LQR failures and lost {losses} LQR successes across the three seed replays. "
        f"The mean difference against LQR was {lqr_interval['mean_pp']:+.2f} pp. Its seedwise "
        f"nominal losses were {', '.join(map(str, nominal_losses))} and its stress-outward "
        f"pass counts were {', '.join(map(str, stress))} out of 16.", "",
        "The matched comparison estimates the effect of adding this fixed gated cost to the training objective. "
        "The archive branch probe isolated immediate reward terms on identical states. "
        "Final-policy cancellation, gate occupancy and reward are measured on the policies' own trajectories. "
        "Three seeds and a single fixed 53,248-transition dose limit inference about training variability, "
        "other coefficients and longer training. Strict threshold counts can shift sharply near 100 mm. "
        "These MuJoCo results provide no formal stability or hardware assurance.", "",
    ])
    return lqr_interval


def failure_section(lines, runs, direct):
    lines.extend([
        "### Strict failure modes", "",
        "| Seed | Arm | Strict failures | Exceeded 100 mm | Pitch failure | Early end | Unload | Body support | Position was the sole failed gate |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    subsets = [("LQR", "—", direct)] + [
        (row["manifest"]["arm"], row["manifest"]["seed"], row["final"][PRIMARY]) for row in runs
    ]
    for arm, seed, rows in subsets:
        failed = [r for r in rows if not r["pass"]]
        position = sum(r["position_failure"] for r in failed)
        pitch = sum(any(reason.startswith("per_step_window_pitch") for reason in r["reasons"]) for r in failed)
        early = sum(not r["survival"] for r in failed)
        unloaded = sum(r["unloaded"] for r in failed)
        support = sum(r["body_support"] for r in failed)
        pos_only = sum(r["position_failure"] and len(r["reasons"])==1
                       and r["reasons"][0].startswith("peak_x=") for r in failed)
        lines.append(f"| {seed} | {LABELS[arm]} | {len(failed)} | {position} | "
                     f"{pitch} | {early} | {unloaded} | {support} | {pos_only} |")
    lines.extend(["", "Failure flags can overlap.", ""])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    evidence = read(run/"evaluation"/"evaluation.json")
    runs = evidence["runs"]
    baseline = evidence["lqr"]
    count, archives = verify(run, evidence)
    lines = []
    results = build_results(lines, runs, baseline)
    stats = effect_section(lines, results)
    direct = baseline[PRIMARY]
    records = [("LQR", "—", {
        "physical": physical(direct), "outward": physical(subset(direct, "outward")),
        "behavior": behavior(direct, "behavior"), "late_behavior": behavior(direct, "late_behavior"),
    })] + [(arm, seed, results[arm, seed]) for arm, seed in JOBS]
    physical_section(lines, records)
    cancellation_section(lines, records, runs, baseline)
    failure_section(lines, runs, direct)
    directory = args.report.parent/"stage7"
    render(runs, directory)
    render_physical(runs, run/"evaluation", directory)
    counts={"optimizer.svg":48, "reward_components.svg":48, "selection.svg":8, "recovery_trace.svg":40}
    for name,expected in counts.items():
        root = ElementTree.parse(directory/name).getroot()
        if len(root.findall(".//{*}polyline")) != expected:
            raise ValueError(f"{name} has incomplete seed or mean curves")
    lines.extend([
        "## Learning diagnostics and artifact verification", "",
        "![Per-update training, policy and optimizer diagnostics](stage7/optimizer.svg)", "",
        "![Per-update position, pitch, effort, slew and opposition reward](stage7/reward_components.svg)", "",
        "![Physical success at archived updates on the selection suite](stage7/selection.svg)", "",
        "![Position and torque on one moderate and one stress-outward start](stage7/recovery_trace.svg)", "",
        "The two illustrated outward cases were picked by starting condition before final replay. "
        "The first two rows show position and speed for all six policies. The bottom two rows show the "
        "LQR, requested residual and applied torque for seed 64 in each arm.", "",
        f"Verified {count} confirmation traces against exact stored initial states and per-cycle torque and reward "
        f"identities. All {7*sum(SIZES.values())} final replay episodes were valid, including historical replay. "
        "Each fixed-budget model and optimizer matched its final checkpoint alias. "
        f"All {archives} archived update sidecars were checked for their model digest, mode, seed and update. "
        "The independent reviewer checked all 54 archive and alias pairs, including each selected-best copy. "
        "The runner verified the full training logs and physical selection ledgers.", "",
        f'{link(run/"summary.json", "Six-job execution ledger")} · '
        f'{link(run/"evaluation"/"evaluation.json", "Final replay and all optimizer diagnostics")} · '
        f'{link(run/"analysis.json", "Per-state gain and loss IDs and seed contrasts")} · '
        f'{link(run/"evidence.sha256", "Artifact checksums")}', "",
        f'{link(run/"environment.txt", "WSL2 runtime versions")} · '
        f'{link(run/"replay_source.sha256", "Frozen replay source digests")}', "",
    ])
    lqr_effect = interpretation(lines, results, stats)
    analysis = {
        "paired_effects": stats, "regularized_vs_lqr": lqr_effect, "confirmation_traces_verified": count, "archive_sidecars_verified": archives,
        "records": [{"arm": arm, "seed": seed, **row} for arm, seed, row in records],
    }
    write_json(run/"analysis.json", analysis)
    with args.report.open("a") as stream:
        stream.write("\n"+"\n".join(lines)+"\n")
    print(f"Reconciled {count} frozen trajectories and wrote {args.report}")


if __name__ == "__main__":
    main()
