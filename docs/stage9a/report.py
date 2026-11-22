"""Reconcile Stage 9A scored trajectories and render learning and tracking figures."""

import argparse
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from docs.stage4 import plots
from docs.stage8.report import md_link
from docs.stage9a import evaluate as ev
from scripts import run_stage8 as phys
from scripts import stage9a_data as data
from scripts import stage9a_train as train

LABEL = {"teacher":"Teacher","seed_66":"Seed 66","seed_67":"Seed 67","seed_68":"Seed 68"}
COLORS = {"teacher":"#267451","seed_66":"#245890","seed_67":"#a64627","seed_68":"#74499b",
          "reference":"#3a3d45"}
PLOT_CASES = (
    ("historical_regression","brake_to_stop"), ("confirmation","confirmation_stop_00"),
    ("confirmation","confirmation_reversal_01"), ("confirmation","confirmation_return_origin_00"),
)


def check(exp):
    path=exp/"evaluation"
    meta=data.teacher.read(path/"summary.json")
    descriptor,_=data.verify_dataset(exp/"dataset")
    protocol=data.load_protocol()
    groups=ev.suites(protocol)
    if (meta["provenance"]!=train.binding(descriptor) or meta["evaluator_sha256"]!=phys.sha256_file(Path(ev.__file__))
            or meta["controllers"]!=list(ev.LABELS) or meta["protocol_sha256"]!=protocol["sha256"]
            or meta["release_sha256"]!=phys.sha256_file(exp/"release.json")
            or meta["groups"]!={k:[x["profile"]["name"] for x in v] for k,v in groups.items()}):
        raise ValueError("Evaluation source or matrix changed")
    inspected={}
    captures={}
    for label in ev.LABELS:
        report=data.teacher.read(path/label/"results.json")
        if report["label"]!=label or set(report["groups"])!=set(groups):
            raise ValueError("Run matrix does not match frozen controller label")
        inspected[label]={}
        for group,records in groups.items():
            rows=report["groups"][group]
            verified=[]
            for case,item in zip(records,rows,strict=True):
                name=case["profile"]["name"]
                tape=path/item["path"]
                if tape!=path/label/group/f"{name}.json.gz" or phys.sha256_file(tape)!=item["trace_sha256"]:
                    raise ValueError("Wrong physical trace paired with evaluation")
                raw=data.archive(tape)
                if (raw["evaluation_controller"]!=label or raw["checkpoint"]!=report["checkpoint"]
                        or any(raw[key]!=case[key] for key in ("profile","seed","initial"))):
                    raise ValueError("Frozen trace metadata pairing changed")
                before=phys.tracking_metrics(raw,phys.ACCEPTANCE)
                if any(val!=item["metrics"][key] for key,val in before.items()):
                    raise ValueError("Saved score differs from the unchanged Stage 8 grader")
                y=np.array([r["action"]*8. for r in raw["controls"]])
                if label!="teacher":
                    diagnostic=item["shadow"]
                    target=np.asarray(raw["shadow_teacher_nm"])
                    diff=y-target
                    if (len(target)!=len(y) or not np.isclose(diff@diff,diagnostic["sum_squared_nm2"],rtol=1e-12)
                            or not np.isclose(ev.rms(diff),diagnostic["rmse_nm"],rtol=1e-12)):
                        raise ValueError("Shadow diagnostic disagrees with measured action and saved teacher targets")
                m=item["metrics"]
                vx_error=[s["vx_m_s"]-s["reference"]["vx_m_s"] for s in raw["samples"]]
                if m["v_peak_error_m_s"]!=max(abs(v) for v in vx_error):
                    raise ValueError("Peak velocity-reference error differs from saved state")
                full=raw["truncated"] and not raw["terminated"] and len(y)==case["profile"]["steps"]
                verified.append({**item,"survived":full})
                if (group,name) in PLOT_CASES:
                    captures.setdefault((group,name),{})[label]=raw
            inspected[label][group]=verified
    return inspected,captures


def fmt(value,scale=1.,digits=2):
    return "—" if value is None else f"{value*scale:.{digits}f}"


def outcome(rows,teacher):
    before={r["metrics"]["name"]:r["metrics"]["passed"] for r in teacher}
    after={r["metrics"]["name"]:r["metrics"]["passed"] for r in rows}
    return {"pass":sum(after.values()),"total":len(after),"survived":sum(r["survived"] for r in rows),
            "gains":[k for k,v in after.items() if v and not before[k]],
            "losses":[k for k,v in after.items() if not v and before[k]],
            "failed":{r["metrics"]["name"]:r["metrics"]["reasons"] for r in rows if not r["metrics"]["passed"]}}


def aggregate(evidence):
    summary={}
    for label in ev.LABELS:
        summary[label]={}
        for group,rows in evidence[label].items():
            ms=[r["metrics"] for r in rows]
            item=outcome(rows,evidence["teacher"][group])
            means=("x_rms_error_m","v_rms_error_m_s","pitch_final_rms_deg","torque_rms_nm")
            peaks=("x_peak_error_m","v_peak_error_m_s","pitch_peak_deg","torque_peak_nm")
            item.update({f"mean_{k}":float(np.mean([m[k] for m in ms])) for k in means})
            item.update({f"max_{k}":max(m[k] for m in ms) for k in peaks})
            item["min_wheel_load_n"]=min(min(m["min_left_n"],m["min_right_n"]) for m in ms)
            item["physical"]={k:sum(m[k] for m in ms) for k in
                              ("saturation_steps","unload_cycles","torso_contact","leg_contact","invalid_evidence","terminated")}
            all_holds=[h for m in ms for h in m["holds"]]
            for key in ("speed_settle_after_hold_s","settle_after_hold_s","directed_overshoot_m"):
                if all_holds and all(h.get(key) is not None for h in all_holds):
                    item[key]=max(h[key] for h in all_holds)
                else:
                    item[key]=None
            item["unsettled_holds"]=sum(h.get("settle_after_hold_s") is None for h in all_holds)
            reversals=[h["lag_s"] for m in ms for h in m["reversals"]]
            item["max_reversal_lag_s"]=max(reversals) if reversals and all(t is not None for t in reversals) else None
            item["cycles"]=sum(m["steps"] for m in ms)
            if label!="teacher":
                shadows=[r["shadow"] for r in rows]
                rmse=lambda items: (sum(r["sum_squared_nm2"] for r in items)/sum(r["samples"] for r in items))**.5
                low=sum(r["hold_low_torque_samples"] for r in shadows)
                lag={}
                for j in range(-10,11):
                    contributions=[r["lag_sums"][str(j)] for r in shadows]
                    cnt=sum(r[0] for r in contributions)
                    lag[j]=(sum(r[1] for r in contributions)/cnt)**.5 if cnt else None
                item["shadow"]={
                    "rmse_nm":rmse(shadows),
                    "phase_rmse_nm":{p:rmse([r["phase"][p] for r in shadows]) for p in data.PHASES
                                     if sum(r["phase"][p]["samples"] for r in shadows)>0},
                    "hold_low_nm":sum(r["hold_low_torque_signed_projection_sum_nm"] for r in shadows)/low if low else None,
                    "hold_low_count":low,"lag_rmse_nm":lag,
                    "best_lag_ticks":min((k for k in lag if lag[k] is not None),key=lambda k:(lag[k],abs(k))),
                    "raw_clipping_ticks":sum(r["student_raw_clip_ticks"] for r in shadows),
                }
            summary[label][group]=item
    return summary


def evaluation_table(exp,evidence,summary):
    lines=["## Autonomous MuJoCo evaluation","",
           "| Suite | Controller | Strict pass | Full horizon | Teacher passes lost | X RMS mean / peak max (mm) | V RMS mean / peak max (mm/s) |",
           "|---|---|---:|---:|---|---:|---:|"]
    for group in ev.GROUPS:
        for label in ev.LABELS:
            m=summary[label][group]
            path=exp/"evaluation"/label/"results.json"
            lines.append(f'| {group.replace("_"," ")} | {md_link(path,LABEL[label])} | {m["pass"]}/{m["total"]} '
                         f'| {m["survived"]}/{m["total"]} | {", ".join(m["losses"]) or "—"} '
                         f'| {m["mean_x_rms_error_m"]*1000:.2f} / {m["max_x_peak_error_m"]*1000:.2f} '
                         f'| {m["mean_v_rms_error_m_s"]*1000:.2f} / {m["max_v_peak_error_m_s"]*1000:.2f} |')
    lines+=["","Reported RMS means average episode RMS values. Peak maxima take the maximum across profiles. "
            "The result files link every score to its compressed raw trajectory.","",
            "### Independent confirmation physical and stopping outcomes","",
            "| Controller | Longest speed / joint settle (s) | Max overshoot (mm) | Max reversal lag (s) | Final pitch RMS mean / peak max (°) | Applied torque RMS mean / peak max (N·m) | Min wheel load (N) | Sat. / unload / contact / invalid |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label in ev.LABELS:
        item=summary[label]["confirmation"]
        p=item["physical"]
        flag=f'{p["saturation_steps"]} / {p["unload_cycles"]} / {p["torso_contact"]+p["leg_contact"]} / {p["invalid_evidence"]}'
        lines.append(f'| {LABEL[label]} | {fmt(item["speed_settle_after_hold_s"])} / {fmt(item["settle_after_hold_s"])} '
                     f'| {fmt(item["directed_overshoot_m"],1e3)} | {fmt(item["max_reversal_lag_s"])} '
                     f'| {fmt(item["mean_pitch_final_rms_deg"],digits=3)} / {fmt(item["max_pitch_peak_deg"])} '
                     f'| {fmt(item["mean_torque_rms_nm"],digits=3)} / {fmt(item["max_torque_peak_nm"],digits=3)} '
                     f'| {fmt(item["min_wheel_load_n"])} | {flag} |')
    lines+=["","### Independent outcomes by state","",
            "| Frozen profile | Teacher / 66 / 67 / 68 | X RMS by policy (mm) | Joint settling by policy (s) | Final X error by policy (mm) |",
            "|---|---|---|---|---|"]
    for rows in zip(*(evidence[l]["confirmation"] for l in ev.LABELS),strict=True):
        ms=[r["metrics"] for r in rows]
        if len({m["name"] for m in ms})!=1:
            raise ValueError("Confirmation table misalignment")
        verdicts="/".join("PASS" if m["passed"] else "FAIL" for m in ms)
        x_rms="/".join(fmt(m["x_rms_error_m"],1e3,2) for m in ms)
        joint="/".join("+".join(fmt(h.get("settle_after_hold_s")) for h in m["holds"]) or "—" for m in ms)
        end="/".join(fmt(m["final_x_error_m"],1e3,2) for m in ms)
        lines.append(f'| {ms[0]["name"]} | {verdicts} | {x_rms} | {joint} | {end} |')
    lines+=["","Multi-target position trajectories show one settle time per hold, joined by +. "
            "The final X error is signed. The raw result records preserve every per-profile metric and failure reason.","",
            "### Same-state teacher comparisons on student trajectories","",
            "| Seed | Validation closed-loop RMSE (mN·m) | Confirmation RMSE (mN·m) | Braking / reversal / hold-entry confirmation RMSE (mN·m) | Signed low hold torque bias (mN·m) | Best transition lag (ticks) |",
            "|---:|---:|---:|---:|---:|---:|"]
    for label in ev.LABELS[1:]:
        a=summary[label]["validation"]["shadow"]
        b=summary[label]["confirmation"]["shadow"]
        phase="/".join(fmt(b["phase_rmse_nm"].get(k),1e3,3) for k in ("braking","reversal","hold_entry"))
        lines.append(f'| {label[-2:]} | {fmt(a["rmse_nm"],1e3,3)} | {fmt(b["rmse_nm"],1e3,3)} '
                     f'| {phase} | {fmt(b["hold_low_nm"],1e3,3)} | {b["best_lag_ticks"]} |')
    lines+=["","Low hold torque bias projects student-minus-teacher error along the teacher's command sign "
            "for hold magnitudes from 0.005 to 0.05 N·m. The lag scan offsets sample alignment by "
            "up to 100 ms around transitions. It is a diagnostic of waveform alignment.", ""]
    return lines


def render_learning(exp, path):
    svg=plots.start("Supervised convergence","Validation action RMSE across three random initializations",1040,365)
    curves=[]
    for l in ev.LABELS[1:]:
        m=data.teacher.read(exp/"students"/l/"manifest.json")
        x=np.asarray([r["epoch"] for r in m["history"]])
        y=np.asarray([r["validation"]["rmse_nm"]*1000 for r in m["history"]])
        curves.append((l,x,y,True))
    plots.plot(svg,(74,104,901,201),"Held-out teacher-action RMSE (mN·m)",
               curves,[(e,str(e)) for e in (1,4,8,12,16,20,24)],24)
    svg.append('<text x="520" y="347" text-anchor="middle" font-size="12">Epoch · blue seed 66 · rust seed 67 · purple seed 68</text>')
    plots.finish(svg,path)


def render_case(traces,path):
    ref=traces["teacher"]
    xmax=ref["samples"][-1]["reference"]["time_s"]
    times=np.asarray([r["reference"]["time_s"] for r in ref["samples"]])
    if xmax<=0.:
        raise ValueError("Empty plot reference")
    panels=[]
    for title,field,reffield in (("Torso X (m)","x_m","x_m"),("Longitudinal speed (m/s)","vx_m_s","vx_m_s"),
                                  ("Torso pitch (°)","pitch_deg",None),("Applied wheel torque (N·m)","left_nm",None),
                                  ("Post-hold position error (mm)","post_hold",None),("Minimum substep load (N)","load",None)):
        curves=[]
        for label,raw in traces.items():
            s,c=raw["samples"],raw["controls"]
            t=np.asarray([r["reference"]["time_s"] for r in s])
            if field=="left_nm":
                t,y=t[1:],np.asarray([r["left_nm"] for r in c])
            elif field=="load":
                t,y=t[1:],np.asarray([min(r["min_left_n"],r["min_right_n"]) for r in c])
            elif field=="post_hold":
                first=1+max([i for i,r in enumerate(s) if not r["reference"]["holding"]],default=-1)
                t,y=t[first:],np.asarray([1e3*(r["x_m"]-r["reference"]["x_m"]) for r in s[first:]])
            else:
                y=np.asarray([r[field] for r in s])
            if len(y):
                curves.append((label,t,y,label=="teacher"))
        if reffield is not None:
            curves.append(("reference",times,np.asarray([r["reference"][reffield] for r in ref["samples"]]),False))
        guides=(-10,10) if field=="post_hold" else ((25,) if field=="load" else (0,))
        panels.append((title,curves,guides))
    svg=plots.start(ref["profile"]["name"].replace("_"," "),
                    "Grey reference · green teacher · blue 66 · rust 67 · purple 68",1120,660)
    ticks=[(float(t),f"{t:.1f}") for t in np.linspace(0,xmax,6)]
    for i,(title,curves,guides) in enumerate(panels):
        x,y,w,h=65+547*(i%2),95+176*(i//2),470,123
        for tick,_,_ in ref["profile"]["commands"]:
            if 0<tick*.01<xmax:
                mx=x+w*tick*.01/xmax
                svg.append(f'<path d="M{mx:.1f},{y}v{h}" stroke="#a1aab1" stroke-dasharray="3 4"/>')
        plots.plot(svg,(x,y,w,h),title,curves,ticks,xmax,guides=guides)
    svg.append('<text x="560" y="634" text-anchor="middle" font-size="12">Time (s) · dashed vertical lines mark commands</text>')
    plots.finish(svg,path)
    assert len(ElementTree.parse(path).getroot().findall(".//{*}polyline"))>18


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--figures",type=Path,default=Path("docs/stage9a"))
    args=parser.parse_args()
    evidence,captures=check(args.experiment)
    results=aggregate(evidence)
    lines=evaluation_table(args.experiment,evidence,results)
    palette=plots.COLORS
    plots.COLORS=COLORS
    try:
        render_learning(args.experiment,args.figures/"learning.svg")
        for (_,name),records in captures.items():
            render_case(records,args.figures/f"{name}.svg")
    finally:
        plots.COLORS=palette
    lines.extend(["## Learning and tracking curves","","![Validation action learning curves](stage9a/learning.svg)",""])
    for _,name in PLOT_CASES:
        lines.extend([f'![{name.replace("_"," ")} comparison](stage9a/{name}.svg)',""])
    with args.output.open("x") as file:
        file.write("\n".join(lines)+"\n")
    phys.write_json(args.experiment/"analysis.json",results)
    print("Verified",sum(len(group) for run in evidence.values() for group in run.values()),
          "autonomous and teacher trajectories",flush=True)


if __name__=="__main__":
    main()
