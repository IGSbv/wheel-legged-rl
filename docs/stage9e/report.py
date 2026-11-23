"""Reconcile matched Stage 9E physical effects and plot immutable evidence."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from docs.stage4 import plots
from docs.stage9e import execute,protocol,simulation,timing
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive

SHORT={"lqr":"LQR","expert":"H expert",**{f"bc_{s}":f"BC {s}" for s in (66,67,68)},
       **{f"student_{s}":str(s) for s in (72,73,74)}}
COLORS={"student_72":"#a4512d","student_73":"#6d45a3","student_74":"#167ea0",
        "clean":"#315a7b","combined_mild":"#589a36","combined_high":"#9b322a",
        "delay_10ms":"#bc6a21","delay_20ms":"#81478d","torso_minus_5pct":"#5289a3",
        "torso_plus_5pct":"#188f7c","ref":"#22262b","below":"#428ad1","equal":"#535978",
        "above":"#17825e","depart":"#aa5427","serial":"#356589","load":"#a23e35"}
HISTORIC_NEW={"tracking","disturbance"}


def verify_files(rows):
    for r in rows:
        if r["status"]=="COMPLETE" and phys.sha256_file(Path(r["trace"]))!=r["sha256"]:
            raise ValueError("Verified Stage 9E trace bytes changed")


def physical(rows):
    m=[r["metrics"] for r in rows if r["status"]=="COMPLETE"]
    errors=Counter(k for x in m for k in x["reasons"])
    survival=sum(x["survived"] for x in m)
    fields=("x_peak_error_m","x_rms_error_m","v_peak_error_m_s","v_rms_error_m_s","final_x_error_m",
            "final_velocity_error_m_s","pitch_peak_deg","torque_rms_nm","torque_peak_nm",
            "rms_torque_step_nm","peak_torque_step_nm","correction_peak_nm")
    reduced={key:{"mean":float(np.mean([x[key] for x in m])),
                  "maximum":float(max(x[key] for x in m))} for key in fields} if m else {}
    reduced.update(valid=len(m),attempted=len(rows),invalid_initial=len(rows)-len(m),survived=survival,
          passed=sum(x["passed"] for x in m),saturation=sum(x["saturation_steps"] for x in m),
          unloading=sum(x["unload_cycles"] for x in m),unintended_support=sum(x["torso_contact"] or x["leg_contact"] for x in m),
          invalid_evidence=sum(x["invalid_evidence"] for x in m),reasons=dict(errors),
          pitch_exceedances=sum(x["pitch_peak_deg"]>5. for x in m),
          residual_clipping=sum(x["correction_clips"] for x in m),
          low_load_episodes=sum(min(x["min_left_n"],x["min_right_n"])<25. for x in m),
          min_load_n=float(min(min(x["min_left_n"],x["min_right_n"]) for x in m)) if m else None,
          settles=[h for x in m for h in x["holds"]])
    return reduced


def hold_first(m,field):
    holds=m.get("holds",[])
    return holds[0].get(field) if holds else None


def comparisons(rows,clean):
    p=physical(rows)
    p["losses"]=[]; p["gains"]=[]; p["latch_flips"]=[]
    peak=[]; rms=[]; joint=[]; torque=[]
    m=[r for r in rows if r["status"]=="COMPLETE"]
    for row in m:
        a=row["metrics"]; b=clean[row["controller"],row["case"]]["metrics"]
        stamp={"case":row["case"],"noise_seed":row["noise_seed"],"side":row["side"]}
        if b["passed"] and not a["passed"]:
            p["losses"].append({**stamp,"reasons":a["reasons"]})
        if a["passed"] and not b["passed"]:
            p["gains"].append(stamp)
        if a["first_armed"]!=b["first_armed"]:
            p["latch_flips"].append({**stamp,"old":b["first_armed"],"new":a["first_armed"],
                                     "measured_x_error_m":a["first_measured_x_error_m"]})
        if a["survived"] and b["survived"]:
            peak.append(1000.*(a["x_peak_error_m"]-b["x_peak_error_m"]))
            rms.append(1000.*(a["x_rms_error_m"]-b["x_rms_error_m"]))
            torque.append(a["rms_torque_step_nm"]-b["rms_torque_step_nm"])
            a1=hold_first(a,"settle_after_hold_s")
            b1=hold_first(b,"settle_after_hold_s")
            if a1 is not None and b1 is not None:
                joint.append(a1-b1)
    p["common_survivors"]=len(peak)
    p["mean_peak_X_increase_mm"]=float(np.mean(peak)) if peak else None
    p["largest_peak_X_increase_mm"]=float(max(peak)) if peak else None
    p["mean_X_RMS_increase_mm"]=float(np.mean(rms)) if rms else None
    p["mean_first_hold_settling_increase_s"]=float(np.mean(joint)) if joint else None
    p["mean_torque_step_rms_increase_nm"]=float(np.mean(torque)) if torque else None
    return p


def compare_clean(rows,by):
    out={}
    for l in protocol.ALL:
        r=[x for x in rows if x["controller"]==l]
        p=physical(r)
        p["strata"]={name:physical([x for x in r if x["stratum"]==name]) for name in protocol.STRATA}
        p["signed_hold_departure"]={side:physical([x for x in r if x["stratum"] in ("hold","departure")
                                      and x["side"]==side])["passed"] for side in ("positive","negative")}
        p["H_successes_retained"]=sum(x["metrics"]["passed"] and by["expert",x["case"]]["metrics"]["passed"] for x in r)
        p["H_losses"]=[x["case"] for x in r if by["expert",x["case"]]["metrics"]["passed"] and not x["metrics"]["passed"]]
        if l.startswith("student"):
            bc=f"bc_{protocol.stage9d.BASE[int(l[-2:])]}"
            p["paired_BC_gains"]=[x["case"] for x in r if x["metrics"]["passed"] and not by[bc,x["case"]]["metrics"]["passed"]]
            p["paired_BC_losses"]=[x["case"] for x in r if by[bc,x["case"]]["metrics"]["passed"] and not x["metrics"]["passed"]]
            p["paired_BC_nominal_losses"]=[x["case"] for x in r if x["stratum"] in HISTORIC_NEW and x["case"] in p["paired_BC_losses"]]
        out[l]=p
    return out


def timing_evidence(run):
    catalog={}
    for mode in ("serial","load"):
        doc=legacy.read(run/f"timing_{mode}/summary.json")
        counts=doc["timing_protocol"]
        record={}
        for row in doc["rows"]:
            if phys.sha256_file(Path(row["path"]))!=row["sha256"]:
                raise ValueError("Timing sample digest changed")
            with np.load(row["path"],allow_pickle=False) as arrays:
                for phase in timing.PHASES:
                    values=arrays[f"{phase}_ns"]
                    active=arrays[f"{phase}_active"]
                    if (values.shape!=(counts["measured_calls"],2) or int(active.sum())!=row["warm"][phase]["active_measured"]
                            or np.any(values<0) or timing.series(values)!=row["warm"][phase]["summary_us"]):
                        raise ValueError("Timing distribution or count changed")
                cold=arrays["cold_ns"]
                if cold.shape!=(counts["cold_instances"],4,2):
                    raise ValueError("Missing cold timing calls")
                for index,phase in enumerate(("construct","first_inactive","first_active","next_active")):
                    if timing.series(cold[:,index,:])!=row["cold_us"][phase]:
                        raise ValueError("Cold timing distribution changed")
            record[row["label"]]=row
        catalog[mode]=record
    return catalog


def timing_figures(catalog,directory):
    q=(50.,90.,99.,99.9,100.)
    svg=plots.start("Sampled inference latency distribution","Each panel uses 6,000 calls per model · dotted line is the 10 ms deadline · log-time units",1150,500)
    for i,mode in enumerate(("serial","load")):
        for j,phase in enumerate(timing.PHASES):
            curves=[]
            for l,row in catalog[mode].items():
                with np.load(row["path"],allow_pickle=False) as ar:
                    ms=np.percentile(ar[f"{phase}_ns"][:,0]/1e6,q)
                curves.append((l,np.arange(5),np.log10(ms),True))
            plots.plot(svg,(63+383*j,95+175*i,300,120),f"{mode} / {phase} · log10(ms)",curves,
                       list(enumerate(map(str,q))),4,guides=(1,))
    svg.append('<text x="575" y="470" text-anchor="middle" font-size="12">Sample percentiles (100 is observed maximum)</text>')
    plots.finish(svg,directory/"timing_percentiles.svg")
    svg=plots.start("Worst observed full-controller call","Wall time in log10(ms) · narrow bars are process CPU time for the same worst wall call",1030,355)

    for i,mode in enumerate(("serial","load")):
        for j,(l,row) in enumerate(catalog[mode].items()):
            with np.load(row["path"],allow_pickle=False) as ar:
                data=ar["full_ns"]
                wall,cpu=data[np.argmax(data[:,0])]/1e6
            x=118+152*(3*i+j)
            y=277-55*(np.log10(wall)+1)
            yc=277-55*(np.log10(cpu)+1)
            svg.append(f'<rect x="{x}" y="{y:.2f}" width="46" height="{277-y:.2f}" fill="{COLORS[l]}"/>')
            if yc<277:
                svg.append(f'<rect x="{x+51}" y="{yc:.2f}" width="11" height="{277-yc:.2f}" fill="#516271"/>')
            svg.append(f'<text x="{x+24}" y="{y-6:.2f}" text-anchor="middle" font-size="12">{wall:.2f} ms</text>')
            svg.append(f'<text x="{x+26}" y="297" text-anchor="middle" font-size="12">{SHORT[l]} · {mode}</text>')
    svg.append('<path d="M80 167H1010" stroke="#88252b" stroke-dasharray="4 3"/><text x="29" y="171" font-size="11">10 ms</text>')
    plots.finish(svg,directory/"timing_worst_full.svg")


def trajectory(rows,title,path,kind):
    traces={label:archive(Path(row["trace"])) for label,row in rows.items() if row["status"]=="COMPLETE"}
    t_end=max(len(raw["samples"])-1 for raw in traces.values())*.01
    metrics=(("Global X and reference (m)","x"),("Position error (mm)","error"),
              ("Velocity error (mm/s)","velocity"),("Torso pitch (degrees)","pitch"),
              ("Per-wheel torque (N·m)","tau"),("Minimum bilateral load (N)","load"),
              ("Startup blend","blend"),("Learned correction (N·m)","correction"))
    svg=plots.start(title,kind,1185,775)
    for i,(title,key) in enumerate(metrics):
        curves=[]
        for label,trace in traces.items():
            s=trace["samples"]; c=trace["controls"]
            values={
                "x":[q["x_m"] for q in s],
                "error":[1e3*(q["x_m"]-q["reference"]["x_m"]) for q in s],
                "velocity":[1e3*(q["vx_m_s"]-q["reference"]["vx_m_s"]) for q in s],
                "pitch":[q["pitch_deg"] for q in s],
                "load":[min(q["min_left_n"],q["min_right_n"]) for q in c],
                "tau":[q["left_nm"] for q in c],
                "blend":[q["recovery"].get("hold_blend",0.) for q in c],
                "correction":[q["recovery"].get("residual_nm",0.) for q in c],
            }[key]
            seq=np.asarray(values)
            curves.append((label,np.arange(len(seq))*.01,seq,label=="clean"))
            if key=="x":
                ref=np.asarray([q["reference"]["x_m"] for q in s])
                curves.append(("ref",np.arange(len(ref))*.01,ref,False))
        marks=(-10,10) if key in ("error","velocity") else (-5,5) if key=="pitch" else (25,) if key=="load" else ()
        plots.plot(svg,(56+590*(i%2),96+164*(i//2),471,111),title,curves,
                   [(float(x),f"{x:.1f}") for x in np.linspace(0.,t_end,5)],t_end,guides=marks)
    svg.append('<text x="590" y="738" text-anchor="middle" font-size="12">Physical simulation time (s)</text>')
    plots.finish(svg,path)


def heatmap(summary,folder):
    labels=protocol.CORE
    svg=plots.start("Strict physical success by perturbation","Counts use the original physical grader · separate fixed-tape observations · left to right H, 72, 73, 74",
                    940,630)
    for i, (cond,group) in enumerate(summary.items()):
        y=82+43*i
        svg.append(f'<text x="230" y="{y+22}" text-anchor="end" font-size="13">{cond.replace("_"," ")}</text>')
        for j,l in enumerate(labels):
            m=group[l]
            ratio=m["passed"]/max(1,m["valid"])
            c=(int(242-115*ratio),int(235-44*ratio),int(231-48*ratio))
            x=251+158*j
            svg.append(f'<rect x="{x}" y="{y}" width="140" height="30" rx="3" fill="rgb{c}"/>')
            svg.append(f'<text x="{x+70}" y="{y+20}" text-anchor="middle" font-size="13">{m["passed"]}/{m["valid"]}</text>')
    plots.finish(svg,folder/"perturbation_success.svg")


def format_tables(clean,stress,timing_info,threshold,directory):
    lines=["## Clean independent physical comparison","",
    "| Controller | Strict / 48 | Survived | Hold / departure (+/−) | Threshold / 8 | Tracking / disturbance | H successes retained | Mean X RMS / peak (mm) | Mean V RMS / peak (mm/s) | Min load (N) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,m in clean.items():
        s=m["strata"]
        signed=m["signed_hold_departure"]
        lines.append(f"| {SHORT[name]} | {m['passed']} | {m['survived']} | {signed['positive']}/{signed['negative']} "
                  f"| {s['threshold']['passed']} | {s['tracking']['passed']}/{s['disturbance']['passed']} | {m['H_successes_retained']} "
                  f"| {1000*m['x_rms_error_m']['mean']:.2f} / {1000*m['x_peak_error_m']['maximum']:.2f} "
                  f"| {1000*m['v_rms_error_m_s']['mean']:.2f} / {1000*m['v_peak_error_m_s']['maximum']:.2f} | {m['min_load_n']:.2f} |")
    lines += ["","Each sign has 12 hold/departure cases, and tracking and disturbance each have eight profiles.","",
              "## Perturbation effects relative to matched clean trials","",
              "| Condition | Controller | Strict / valid | Survived | Losses / gains | Latch flips | Mean Δ X RMS (mm) | Mean Δ first joint hold (s) | Peak pitch (°) | Min load (N) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    show=lambda v:"—" if v is None else f"{v:+.3f}"
    for cond,arm in stress.items():
        for l,m in arm.items():
            lines.append(f"| {cond} | {SHORT[l]} | {m['passed']}/{m['valid']} | {m['survived']} | {len(m['losses'])}/{len(m['gains'])} "
                         f"| {len(m['latch_flips'])} | {show(m['mean_X_RMS_increase_mm'])} | {show(m['mean_first_hold_settling_increase_s'])} "
                         f"| {m['pitch_peak_deg']['maximum']:.3f} | {m['min_load_n']:.2f} |")
    lines += ["","Continuous differences use full-horizon clean/perturbed pairs. The settling column uses pairs with a recorded persistent first hold in both conditions. Failed trials stay in the strict and survival denominators.","",
              "## Threshold trace semantics","",
              "| Case | Controller | Measured initial X (mm) | Armed at first tick | First positive blend (s) | Blend exit (s) | Max blend | First joint hold (s) | Strict |",
              "|---|---|---:|---|---:|---:|---:|---:|---|"]
    for row in threshold:
        m=row["metrics"]
        t=lambda x:"—" if x is None else f"{x:.2f}"
        lines.append(f"| {row['case']} | {SHORT[row['controller']]} | {1000*m['first_measured_x_error_m']:+.3f} | {m['first_armed']} "
                     f"| {t(m['first_active_s'])} | {t(m['first_exit_s'])} | {m['max_hold_blend']:.3f} "
                     f"| {t(hold_first(m,'settle_after_hold_s'))} | {'PASS' if m['passed'] else 'FAIL'} |")
    lines+=["","## Sampled wall-clock warm timing","",
       "| Condition | Student | Path | N | p50 (ms) | p90 | p99 | p99.9 | Maximum | >5 ms | >10 ms |",
       "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode,models in timing_info.items():
        for l,row in models.items():
            for phase,warm in row["warm"].items():
                m=warm["summary_us"]["wall"]
                vals=" | ".join(f"{m[x]/1000:.3f}" for x in ("median","p90","p99","p99_9","maximum"))
                lines.append(f"| {mode} | {SHORT[l]} | {phase} | {m['samples']} | {vals} | {m['above_5ms']} | {m['above_10ms']} |")
    lines+=["","### Fresh-controller timing in initialized Python","",
       "| Condition | Student | Construction p50 / max (ms) | Inactive first p50 / max (ms) | Active first p50 / max (ms) | Active first >10 ms |",
       "|---|---|---:|---:|---:|---:|"]
    for mode,models in timing_info.items():
        for l,row in models.items():
            a=row["cold_us"]
            data=" | ".join(f"{a[p]['wall']['median']/1000:.3f} / {a[p]['wall']['maximum']/1000:.3f}" for p in
                           ("construct","first_inactive","first_active"))
            lines.append(f"| {mode} | {SHORT[l]} | {data} | {a['first_active']['wall']['above_10ms']} |")
    lines.append("")
    return "\n".join(lines)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("figures",type=Path)
    a=ap.parse_args()
    bundle=protocol.load()
    runs={p:legacy.read(a.run/p/"summary.json") for p in ("clean","single","paired")}
    for phase,results in runs.items():
        if results!=execute.summarize_jobs(phase,bundle,results["rows"],None if phase=="clean" else phase):
            raise ValueError("Result ledger changed")
        verify_files(results["rows"])
    parity=legacy.read(a.run/"parity/summary.json")["rows"]
    verify_files(parity)
    clean=[r for r in runs["clean"]["rows"] if r["scope"]=="clean"]
    neg=[r for r in runs["clean"]["rows"] if r["scope"]=="negative"]
    index={(r["controller"],r["case"]):r for r in clean}
    clean_stats=compare_clean(clean,index)
    tests=runs["single"]["rows"]+runs["paired"]["rows"]
    conditions=[r["name"] for r in (*protocol.SINGLE,*protocol.PERTURBATIONS)]
    perturbed={cond:{l:comparisons([r for r in tests if r["setting"]==cond and r["controller"]==l],index)
                      for l in protocol.CORE} for cond in conditions}
    timings=timing_evidence(a.run)
    threshold=[r for r in clean if r["stratum"]=="threshold" and r["controller"] in protocol.CORE]
    out=a.figures
    out.mkdir()
    old=plots.COLORS
    plots.COLORS=COLORS
    try:
        heatmap(perturbed,out)
        timing_figures(timings,out)
        for side in ("positive","negative"):
            labels=("below","equal","above","depart")
            rows={l:index["student_73",f"stage9e_threshold_{side}_{i+1:02}"] for i,l in enumerate(labels)}
            trajectory(rows,f"Clean threshold cases · {side}",out/f"threshold_{side}.svg",
                       "Blue below · gray exact · green above · rust movement during ramp · charcoal reference")
        query="stage9e_hold_positive_02"
        scoped={r["setting"]:r for r in tests if r["case"]==query and r["controller"]=="student_73"
                and r["scope"]=="paired" and r["noise_seed"] in (0,protocol.NOISE_SEEDS[0])}
        trajectory({"clean":index["student_73",query],**scoped},"Paired perturbations on one frozen hold",
                   out/"paired_hold_response.svg","Blue clean · green mild noise · red higher noise · orange/purple delay · teal plant variants")
    finally:
        plots.COLORS=old
    with (a.run/"tables.md").open("x") as stream:
        stream.write(format_tables(clean_stats,perturbed,timings,threshold,out))
    result={"protocol_sha256":bundle["sha256"],"parity_cycles":sum(r["cycles"] for r in parity),
            "clean":clean_stats,"negative_controls":{l:physical([r for r in neg if r["controller"]==l])
            for l in protocol.ALL},"perturbations":perturbed,"timing":timings,
            "trajectory_rows":sum(len(r["rows"]) for r in runs.values())+len(parity)}
    phys.write_json(a.run/"analysis.json",result)
    print("Reconciled",result["trajectory_rows"],"paired and preservation traces",flush=True)


if __name__=="__main__":
    main()
