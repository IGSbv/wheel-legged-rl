"""Summarize matched evidence and create standalone Stage 9F SVG figures."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from docs.stage4 import plots
from docs.stage9f import execute, protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive

COLORS = {"R": "#225d9b", "E5": "#a84229", "E10": "#28714e", "E20": "#7d397a",
          "reference": "#465465", "measured": "#8a969e", "expert": "#143750",
          "student_72": "#225d9b", "student_73": "#a84229", "student_74": "#28714e"}
plots.COLORS.update(COLORS)
CONDITIONS = ("clean", *execute.NOISE, "delay_10ms")


def metrics(rows):
    data = [row["metrics"] for row in rows]
    if not data:
        return None
    mean_names = ("estimated_live_rms_mm_s", "estimated_live_mae_mm_s", "estimated_live_bias_mm_s",
                  "noise_to_source_truth_rms_mm_s", "filtered_noise_only_rms_mm_s",
                  "rms_torque_step_nm", "high_freq_torque_step_rms_nm", "torque_rms_nm",
                  "x_rms_error_m", "v_rms_error_m_s", "pitch_rms_deg", "brake_ramp_rmse_mm_s")
    min_names = ("min_left_n", "min_right_n")
    max_names = ("pitch_peak_deg", "torque_peak_nm", "peak_torque_step_nm", "x_peak_error_m",
                 "v_peak_error_m_s", "max_estimation_error_mm_s", "correction_peak_nm")
    total_names = ("invalid_evidence", "saturation_steps", "unload_cycles", "torso_contact", "leg_contact")
    delays = [r["estimated_minus_true_ms"] for m in data for r in m["estimator_reversal_delays"]
              if r["estimated_minus_true_ms"] is not None]
    return {"trials":len(data), "pass":sum(r["passed"] for r in data), "survived":sum(r["survived"] for r in data),
            "reasons":dict(Counter(c for r in data for c in r["reasons"])),
            "mean":{k:float(np.mean(values)) for k in mean_names
                    if (values:=[r[k] for r in data if r[k] is not None])},
            "max":{k:max(r[k] for r in data) for k in max_names}, "min":{k:min(r[k] for r in data) for k in min_names},
            "sum":{k:sum(r[k] for r in data) for k in total_names}, "estimated_reversal_lag_ms":delays,
            "speed_settle_max_s":max((v for r in data for h in r["holds"]
                                      if (v:=h.get("speed_settle_after_hold_s")) is not None), default=None),
            "joint_settle_max_s":max((v for r in data for h in r["holds"]
                                      if (v:=h["settle_after_hold_s"]) is not None), default=None)}


def comparisons(rows):
    return {method:{label:{cond: group for cond in CONDITIONS
                            if (group:=metrics([r for r in rows if r["method"]==method and r["controller"]==label
                                               and r["setting"]==cond]))}
                    for label in protocol.CORE}
            for method in dict.fromkeys(r["method"] for r in rows)}


def changed(pairs):
    return [{"controller":r["controller"],"case":r["case"],"method":r["method"],"setting":r["setting"],
             "side":r["side"],"tape":r["noise_seed"],"net_strict":execute.difference(r,b),
             "physical_regression":bool(execute.new_fault(r["metrics"],b["metrics"])),
             "raw_reasons":b["metrics"]["reasons"],"new_reasons":r["metrics"]["reasons"]}
            for r,b in pairs if execute.difference(r,b) or execute.new_fault(r["metrics"],b["metrics"])]


def trajectory(rows, out, braking=False):
    title = "Velocity lag in signed reversal" if braking else "Stage 9E signed hold diagnostic"
    note = "Fields from saved controller ticks · not independent confirmation · horizontal velocity guides at ±10 mm/s"
    fig=plots.start(title,note,1120,745)
    traces={r["method"]:archive(Path(r["trace"])) for r in rows}
    x_max=12.5 if braking else 5.5
    ticks=[(k,f"{k:g} s") for k in (0,2,4,6,8,10,12) if k<x_max]
    curves=[[] for _ in range(6)]
    for name,raw in traces.items():
        samples=raw["samples"][:-1]
        t=np.arange(len(samples))*.01
        true,_,measured,estimate=execute.series(raw)
        data=np.array([c["left_nm"] for c in raw["controls"]])
        if name=="R":
            references=[np.array([s["reference"]["vx_m_s"] for s in samples])*1000.,
                        np.array([s["reference"]["x_m"] for s in samples])*1000.]
            curves[0].append(("reference",t[t<=x_max],references[0][t<=x_max],False))
            curves[1].append(("reference",t[t<=x_max],references[1][t<=x_max],False))
            curves[0].append(("measured",t[t<=x_max],measured[t<=x_max]*1000.,False))
        arrays=(true*1000., np.array([s["x_m"] for s in samples])*1000., data,
                np.r_[0.,np.diff(data)], (estimate-true)*1000.,
                np.array([min(c["min_left_n"],c["min_right_n"]) for c in raw["controls"]]))
        for goal,y in zip(curves,arrays,strict=True):
            mask=t<=x_max
            goal.append((name,t[mask],y[mask],name in ("R",next(reversed(traces)))))
    for i,label in enumerate(("True X speed (mm/s)","Torso X and reference (mm)","Applied wheel torque (N·m)",
                              "Wheel torque step (N·m)","Estimated minus true speed (mm/s)","Minimum bilateral substep load (N)")):
        plots.plot(fig,(62+(i%2)*560,104+(i//2)*208,480,152),label,curves[i],ticks,x_max,
                   (-10,10) if i==0 else ())
    legend=" · ".join(traces)
    fig.append(f'<text x="62" y="729" font-size="13">Methods in overlay order: {legend} · raw blue, E5 orange, E10 green, E20 purple · reference and measured inputs grey</text>')
    plots.finish(fig,out)


def signed_velocity(rows, out):
    fig=plots.start("True, measured and estimated velocity in the two known holds",
                    "Original Stage 9E velocity-noise tape · H expert · ±10 mm/s guides · estimator estimates follow their own closed-loop plant",1120,480)
    for i,side in enumerate(("positive","negative")):
        curves=[]
        for row in rows:
            if side not in row["case"]:
                continue
            raw=archive(Path(row["trace"]))
            true,_,measured,estimated=execute.series(raw)
            t=np.arange(len(true))*.01
            mask=t<=5.5
            if row["method"]=="R":
                curves.append(("measured",t[mask],measured[mask]*1000.,False))
                curves.append(("R",t[mask],true[mask]*1000.,True))
            else:
                curves.append((row["method"],t[mask],estimated[mask]*1000.,row["method"]=="E5"))
        plots.plot(fig,(62+i*559,100,475,306),f"{side.title()} X offset · speed (mm/s)",curves,
                   [(k,f"{k} s") for k in range(6)],5.5,(-10,10),marker=3.)
    fig.append('<text x="62" y="459" font-size="13">True raw speed in blue · measured raw in grey · estimate E5 orange, E10 green, E20 purple · vertical line is the speed deadline</text>')
    plots.finish(fig,out)


def settling_figure(rows, out):
    fig=plots.start("True speed after the frozen hold begins",
                    "Original Stage 9E noise tape · vertical line is the 1 second deadline · horizontal line is the 10 mm/s band",1120,945)
    for i,label in enumerate(protocol.CORE):
        for j,side in enumerate(("positive","negative")):
            curves=[]
            for row in rows:
                if row["controller"]!=label or side not in row["case"]:
                    continue
                raw=archive(Path(row["trace"]))
                onset=round(row["metrics"]["holds"][0]["hold_begin_s"]/.01)
                true=execute.series(raw)[0][onset:]
                index=np.arange(len(true))*.01
                mask=index<=4.
                curves.append((row["method"],index[mask],abs(true[mask])*1000.,row["method"] in ("R","E20")))
            plots.plot(fig,(62+j*558,105+i*200,476,148),
                       f"{label.replace('_',' ')} · {side} · absolute speed (mm/s)",curves,
                       [(k,f"{k} s") for k in range(5)],4.,(10.,),marker=1.)
    fig.append('<text x="62" y="925" font-size="13">Raw blue · E5 orange · E10 green · E20 purple</text>')
    plots.finish(fig,out)


def pass_plot(data, out):
    fig=plots.start("Strict success by noise level and frozen controller",
                    "Development excludes the two original Stage 9E diagnostics · independent levels combine both predefined tapes",1120,490)
    for i,(split,key) in enumerate((("Development","development"),("Independent","confirmation"))):
        for j,(label,setting) in enumerate((("2 mm/s","velocity_2mm_s"),("5 mm/s","velocity_5mm_s"))):
            x,y=61+j*559,105+i*189
            groups=list(data[key])
            curves=[]
            for controller in protocol.CORE:
                rates=[100.*data[key][m][controller][setting]["pass"]/data[key][m][controller][setting]["trials"]
                       for m in groups]
                if len(groups)==1:
                    curves.append((controller,[.8,1.2],[rates[0]]*2,True))
                else:
                    curves.append((controller,np.arange(1,len(groups)+1),rates,True))
            ticks=[(k,m) for k,m in enumerate(groups,1)]
            plots.plot(fig,(x,y,462,127),f"{split}, {label} noise · pass (%)",curves,ticks,len(groups)+.5,(0,100))
    fig.append('<text x="62" y="469" font-size="13">H navy · student 72 blue · student 73 orange · student 74 green · equal values can overlap</text>')
    plots.finish(fig,out)


def timing_plot(timing, out):
    n=6
    stats=("median","p90","p99","p99_9","maximum")
    fig=plots.start("Full-controller sampled wall-clock latency",
                    "Logarithmic scale in microseconds · horizontal guide at 10,000 µs (10 ms) · pinned-core serial and same-core contention",1120,488)
    for i,(mode,report) in enumerate(timing.items()):
        for j,name in enumerate(("R",report["timed_filter"])):
            curves=[]
            for row in report["rows"]:
                stats_us=row["metrics_us"][name+"_full_ns"]["wall"]
                curves.append((row["controller"],np.arange(1,6),np.log10([stats_us[k] for k in stats]),True))
            plots.plot(fig,(62+j*558,104+i*192,478,124),f"{mode} · {name} · log₁₀(µs)",curves,
                       list(enumerate(("p50","p90","p99","p99.9","max"),1)),n,(4.,))
    fig.append('<text x="62" y="469" font-size="13">H navy · student 72 blue · student 73 orange · student 74 green</text>')
    plots.finish(fig,out)


def generate(run):
    choice=legacy.read(run/"selection.json")
    ledger={phase:legacy.read(run/phase/"summary.json")["rows"]
            for phase in ("parity","development","confirmation","preservation")}
    dev=ledger["development"]
    confirmation=ledger["confirmation"]
    keep=ledger["preservation"]
    historical_pairs=[(r,{"metrics":r["archived_metrics"]}) for r in keep]
    timing={k:legacy.read(run/f"timing_{k}/summary.json") for k in ("serial","load")}
    package={"protocol_sha256":choice["bundle"],"selected":choice["selected"],"development":comparisons(
        [r for r in dev if r["scope"]=="development"]),"development_old":comparisons(
        [{**r,"setting":"velocity_2mm_s"} for r in dev if r["scope"]=="known_noise"]),
        "confirmation":comparisons(confirmation),"parity":metrics(ledger["parity"]),
        "confirmation_changed":changed(execute.matches(confirmation)),
        "historical_changed":changed(historical_pairs),"development_changed":changed(execute.matches(dev)),
        "development_selection":choice["development"],
        "preservation":{scope:{label:metrics([r for r in keep if r["scope"]==scope and r["controller"]==label])
                               for label in protocol.CORE} for scope in dict.fromkeys(r["scope"] for r in keep)},
        "replay_counts":{k:len(v) for k,v in ledger.items()}}
    phys.write_json(run/"report_metrics.json",package)
    figs=run/"figures"
    figs.mkdir()
    known=[r for r in dev if r["scope"]=="known_noise" and r["controller"]=="expert"]
    trajectory([r for r in known if "positive" in r["case"]],figs/"hold_torque.svg")
    signed_velocity(known,figs/"signed_velocity.svg")
    settling_figure([r for r in dev if r["scope"]=="known_noise"],figs/"persistent_speed.svg")
    reversed_case=[r for r in dev if r["case"]=="stage9f_development_disturbance_positive_01"
                   and r["setting"]=="clean" and r["controller"]=="expert"]
    trajectory(reversed_case,figs/"reversal_lag.svg",braking=True)
    pass_plot(package,figs/"strict_success.svg")
    timing_plot(timing,figs/"timing.svg")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    generate(parser.parse_args().run)
