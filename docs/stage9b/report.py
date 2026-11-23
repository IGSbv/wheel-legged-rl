"""Score matched Stage 9B contrasts from immutable finished trajectories."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t as student_t

from docs.stage4 import plots
from docs.stage8.report import md_link
from docs.stage9b.evaluate import BASELINES, label_for
from rl import stage9b as s
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts import stage9a_data as data
from scripts.run_stage9b import load_bundle

SHORT={s.ARMS[0]:"Anchored",s.ARMS[1]:"Standard",s.ARMS[2]:"Scratch"}
COLORS={"teacher":"#267451","bc":"#384a5b","reference":"#737883",
        s.ARMS[0]:"#245890",s.ARMS[1]:"#a64627",s.ARMS[2]:"#74499b"}
PLOT_STATES=("preserve_stop_positive","preserve_reverse_negative","recovery_outward_drift_positive")


def load_results(p):
    results={}
    roots=p/"evaluation"
    meta=legacy.read(roots/"summary.json")
    labels=[*BASELINES,*[label_for(*job) for job in s.JOBS]]
    bundle=load_bundle()
    frozen={**s.historical_records(),"stage9b":bundle["payload"]["independent"]}
    case_index={group:{r["profile"]["name"]:r for r in rows} for group,rows in frozen.items()}
    names={group:list(items) for group,items in case_index.items()}
    if (meta["controllers"]!=labels or meta["source_sha1"]!=s.source_hash()
            or meta["protocol_sha256"]!=bundle["sha256"] or meta["groups"]!=names
            or meta["release_sha256"]!=phys.sha256_file(p/"release.json")
            or meta["evaluator_sha256"]!=phys.sha256_file(Path(__file__).with_name("evaluate.py"))):
        raise ValueError("Final evaluation identity changed")
    samples={}
    audited=0
    for label in labels:
        container=legacy.read(roots/label/"results.json")
        if label=="teacher":
            expected_checkpoint=None
        elif label.startswith("bc_"):
            expected_checkpoint=s.BC_HASHES[int(label[-2:])]
        else:
            expected_checkpoint=legacy.read(p/"production"/label/"manifest.json")["final_checkpoint_sha256"]
        if (container["label"]!=label or set(container["groups"])!=set(meta["groups"])
                or container["checkpoint_sha256"]!=expected_checkpoint):
            raise ValueError("Unexpected evaluation grouping or checkpoint")
        ordered={}
        for group,rows in container["groups"].items():
            if [r["name"] for r in rows]!=meta["groups"][group]:
                raise ValueError("Unpaired frozen case ordering")
            ordered[group]={r["name"]:r for r in rows}
            for row in rows:
                path=Path(row["path"])
                if phys.sha256_file(path)!=row["sha256"]:
                    raise ValueError("Evaluation trace digest changed")
                if group!="stage9b":
                    continue
                raw=data.archive(path)
                if (raw["stage9b"]["controller"]!=label or
                        raw["stage9b"]["checkpoint_sha256"]!=container["checkpoint_sha256"]):
                    raise ValueError("Wrong pilot controller bound to trace")
                actual=phys.tracking_metrics(raw,phys.ACCEPTANCE)
                if any(row["metrics"][key]!=v for key,v in actual.items()):
                    raise ValueError("Tracking grader differs from recorded verdict")
                expected=case_index[group][row["name"]]
                if (any(raw[k]!=expected[k] for k in ("profile","seed","initial"))
                        or row["stratum"]!=expected["profile"]["stratum"]):
                    raise ValueError("Independent raw profile does not match the frozen bundle")
                identity=(raw["profile"],raw["seed"],raw["initial"])
                match=samples.setdefault((group,row["name"]),identity)
                if identity!=match:
                    raise ValueError("Independent replay conditions differ")
                audited+=1
        results[label]=ordered
    return results,audited


def subset(results,label,group):
    if group in ("preservation","recovery"):
        return {k:v for k,v in results[label]["stage9b"].items() if v["stratum"]==group}
    if group=="historical":
        return {k:v for g,rows in results[label].items() if g!="stage9b" for k,v in rows.items()}
    return results[label][group]


def summary(rows,teacher):
    metrics=[r["metrics"] for r in rows.values()]
    names={n for n,r in rows.items() if r["metrics"]["passed"]}
    reference={n for n,r in teacher.items() if r["metrics"]["passed"]}
    stats={k:float(np.mean([r[k] for r in metrics])) for k in (
        "x_rms_error_m","v_rms_error_m_s","pitch_final_rms_deg","torque_rms_nm","torque_rate_rms_nm","final_x_error_m")}
    for k in ("x_peak_error_m","v_peak_error_m_s","pitch_peak_deg"):
        stats[k]=max(r[k] for r in metrics)
    holds=[h for r in metrics for h in r["holds"]]
    reversals=[h for r in metrics for h in r["reversals"]]
    for key in ("speed_settle_after_hold_s","settle_after_hold_s","directed_overshoot_m"):
        available=[h[key] for h in holds if h.get(key) is not None]
        stats[key]=None if not available else max(available)
    available=[h["lag_s"] for h in reversals if h["lag_s"] is not None]
    stats["reversal_lag_s"]=None if not available else max(available)
    stats["min_load_n"]=min(min(r["min_left_n"],r["min_right_n"]) for r in metrics)
    stats["saturation"]=sum(r["saturation_steps"] for r in metrics)
    stats["unload"]=sum(r["unload_cycles"] for r in metrics)
    stats["support"]=sum(r["torso_contact"] or r["leg_contact"] for r in metrics)
    stats["invalid"]=sum(r["invalid_evidence"] for r in metrics)
    stats.update(cases=len(rows),passes=len(names),survived=sum(r["survived"] for r in metrics),
                 gains=sorted(names-reference),losses=sorted(reference-names),
                 never_settled=sum(h.get("settle_after_hold_s") is None for h in holds))
    return stats


def contrasts(results):
    out={}
    groups=("preservation","recovery","stage9b","historical")
    combinations=("anchored – BC","standard – BC","anchored – standard","standard – scratch",
                  "anchored – LQR","standard – LQR","scratch – LQR","BC – LQR")
    for group in groups:
        out[group]={}
        for name in combinations:
            samples=[]
            for seed in s.SEEDS:
                choices={"anchored":label_for(s.ARMS[0],seed),"standard":label_for(s.ARMS[1],seed),
                         "scratch":label_for(s.ARMS[2],seed),"BC":f"bc_{s.MAP[seed]}","LQR":"teacher"}
                a,b=(subset(results,choices[part],group) for part in name.split(" – "))
                if set(a)!=set(b):
                    raise ValueError("Seed pairing lost common profiles")
                passes=100*(sum(row["metrics"]["passed"] for row in a.values())
                            -sum(row["metrics"]["passed"] for row in b.values()))/len(a)
                matched=[k for k in a if a[k]["metrics"]["survived"] and b[k]["metrics"]["survived"]]
                xm=[1000*(b[k]["metrics"]["x_rms_error_m"]-a[k]["metrics"]["x_rms_error_m"]) for k in matched]
                samples.append({"seed":seed,"strict_pp":passes,"x_improvement_mm":float(np.mean(xm)) if xm else None,
                                "shared_survived":len(xm)})
            out[group][name]=samples
    return out


def interval(values):
    if any(v is None for v in values):
        return "—"
    mean=float(np.mean(values))
    sd=float(np.std(values,ddof=1))
    half=float(student_t.ppf(.975,2)*sd/np.sqrt(3))
    return f"{mean:+.2f} [{mean-half:+.2f}, {mean+half:+.2f}]"


def display(values):
    return " / ".join("—" if x is None else f"{x:+.2f}" for x in values)


def physical_table(p, results, aggregates):
    lines=["## Fixed-budget physical outcomes","",
        "| Controller | Historical 54 | Independent 20 | Preservation | Recovery | Independent survival | LQR gains | LQR losses |",
        "|---|---:|---:|---:|---:|---:|---|---|"]
    for label,stats in aggregates.items():
        primary=stats["stage9b"]
        url=md_link(p/"evaluation"/label/"results.json",label)
        lines.append(f'| {url} | {stats["historical"]["passes"]}/54 | {primary["passes"]}/20 '
                     f'| {stats["preservation"]["passes"]}/10 | {stats["recovery"]["passes"]}/10 '
                     f'| {primary["survived"]}/20 | {", ".join(primary["gains"]) or "—"} '
                     f'| {", ".join(primary["losses"]) or "—"} |')
    lines+=["","### Independent physical metrics","",
            "| Controller | X RMS mean / peak (mm) | V RMS mean / peak (mm/s) | Final X bias mean (mm) | Pitch final RMS / peak (°) | Wheel RMS / torque-change RMS (N·m) | Min load (N) | Sat. / unload / support / invalid |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label,stats in aggregates.items():
        r=stats["stage9b"]
        lines.append(f'| {label} | {r["x_rms_error_m"]*1000:.1f} / {r["x_peak_error_m"]*1000:.1f} '
                     f'| {r["v_rms_error_m_s"]*1000:.1f} / {r["v_peak_error_m_s"]*1000:.1f} '
                     f'| {r["final_x_error_m"]*1000:+.1f} | {r["pitch_final_rms_deg"]:.2f} / {r["pitch_peak_deg"]:.2f} '
                     f'| {r["torque_rms_nm"]:.3f} / {r["torque_rate_rms_nm"]:.3f} | {r["min_load_n"]:.2f} '
                     f'| {r["saturation"]} / {r["unload"]} / {r["support"]} / {r["invalid"]} |')
    lines+=["","RMS averages include valid observed portions of early terminations. Their shorter durations affect "
            "comparability. The seed-paired X contrast below uses full-horizon matches. Peak values are episode maxima "
            "and bilateral load is the lowest measured substep load.","",
            "### Stopping, reversal and physical retention relative to BC","",
            "| Arm / seed | New passes vs BC | Lost BC passes | Max speed / joint settling (s) | Unsettled holds | Max overshoot (mm) | Max reversal lag (s) | Worse joint settling / reversal (>0.10 s) |",
            "|---|---|---|---:|---:|---:|---:|---:|"]
    show=lambda v,scale=1:"—" if v is None else f"{v*scale:.2f}"
    for arm,seed in s.JOBS:
        label=label_for(arm,seed)
        a=subset(results,label,"stage9b")
        b=subset(results,f"bc_{s.MAP[seed]}","stage9b")
        r=summary(a,b)
        worse=[0,0]
        for key in a:
            left,right=(source[key]["metrics"] for source in (a,b))
            for i,(field,tkey) in enumerate((("holds","settle_after_hold_s"),("reversals","lag_s"))):
                for other,frozen in zip(left[field],right[field]):
                    va,vb=other.get(tkey),frozen.get(tkey)
                    worse[i]+=int(vb is not None and (va is None or va-vb>.10000001))
        lines.append(f'| {SHORT[arm]} {seed} | {", ".join(r["gains"]) or "—"} | {", ".join(r["losses"]) or "—"} '
                     f'| {show(r["speed_settle_after_hold_s"])} / {show(r["settle_after_hold_s"])} | {r["never_settled"]} '
                     f'| {show(r["directed_overshoot_m"],1000)} | {show(r["reversal_lag_s"])} | {worse[0]} / {worse[1]} |')
    lines+=["","An early termination can prevent a scheduled hold or reversal from starting. Those failed cases are "
            "retained in the strict and survival columns. Interval maxima use observed events, and matched lag counts "
            "use recorded corresponding events.",""]
    return lines


def statistics_table(comparison):
    lines=["## Paired training-seed contrasts","",
           "| Suite | Contrast | Strict changes, 69 / 70 / 71 (pp) | Mean [95% t interval] (pp) | Common-full X RMS gain by seed (mm) | Mean [95% t interval] (mm) | Shared full-horizon counts |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for group in ("stage9b","recovery"):
        for name,items in comparison[group].items():
            strict=[i["strict_pp"] for i in items]
            x=[i["x_improvement_mm"] for i in items]
            counts=" / ".join(str(i["shared_survived"]) for i in items)
            lines.append(f"| {group} | {name} | {display(strict)} | {interval(strict)} | {display(x)} | {interval(x)} | {counts} |")
    lines+=["","The independent experimental unit is the training seed. Positive continuous gains indicate lower X RMS "
            "for the first controller. Intervals use two degrees of freedom. Zero-width sample intervals occur when "
            "all three paired differences coincide and give no population equivalence bound. Common-full subsets vary "
            "when policies terminate. Three seeds make these descriptive and exploratory.", ""]
    return lines


@torch.inference_mode()
def common_state_drift(exp,manifests):
    """Compare final means on the same archived BC-validation features."""
    s.configure(0)
    source=s.STAGE9A/"dataset"
    manifest=legacy.read(source/"manifest.json")["payload"]["inventory"]["validation"]
    path=source/"validation.npz"
    if phys.sha256_file(path)!=manifest["file_sha256"]:
        raise ValueError("Archived common-state drift features changed")
    with np.load(path,allow_pickle=False) as arrays:
        features=torch.from_numpy(arrays["x"].copy())
    release=legacy.read(exp/"release.json")
    scores={}
    for (arm,seed),path in manifests.items():
        actor,_,_,_=s.verify_checkpoint(path.parent/"model_final.pt",s.actor_identity(arm,seed,release),13)
        bc=s.bc_actor(s.MAP[seed])
        a=actor(features).clamp(-1,1)
        b=bc(features).clamp(-1,1)
        error=(a-b)*8.
        scores[label_for(arm,seed)]={"physical_rms_nm":float(error.square().mean().sqrt()),
                                     "peak_nm":float(error.abs().max()),"validation_ticks":len(error)}
    return scores


def learning(exp,target,axes,title):
    svg=plots.start(title,"Blue anchored · rust standard · purple scratch · bold arm averages",1200,515)
    manifests={job:legacy.read(exp/"production"/label_for(*job)/"manifest.json") for job in s.JOBS}
    for i,(key,label,factor) in enumerate(axes):
        curves=[]
        for arm in s.ARMS:
            arr=[]
            for seed in s.SEEDS:
                rows=manifests[arm,seed]["rows"]
                ys=np.asarray([(row[key] if key in row else row["features_and_physics"][key])*factor for row in rows])
                arr.append(ys)
                curves.append((arm,np.arange(1,14),ys,False))
            curves.append((arm,np.arange(1,14),np.mean(arr,axis=0),True))
        plots.plot(svg,(68+395*(i%3),94+182*(i//3),310,125),label,curves,
                   [(j,str(j)) for j in (1,4,8,13)],13)
    svg.append('<text x="600" y="477" text-anchor="middle" font-size="12">Completed PPO rollout updates</text>')
    plots.finish(svg,target)


def plot_case(results,name,path):
    ids=["teacher","bc_66",*[label_for(arm,69) for arm in s.ARMS]]
    labels=("teacher","bc",*s.ARMS)
    raws=[data.archive(Path(results[label]["stage9b"][name]["path"])) for label in ids]
    t_end=raws[0]["profile"]["steps"]*.01
    xref=np.asarray([r["reference"]["x_m"] for r in raws[0]["samples"]])
    vref=np.asarray([r["reference"]["vx_m_s"] for r in raws[0]["samples"]])
    specs=(("X tracking (m)","x_m",xref),("Velocity tracking (m/s)","vx_m_s",vref),
           ("Pitch (°)","pitch_deg",None),("Wheel torque (N·m)","tau",None),
           ("Position error (mm)","error",None),("Minimum wheel load (N)","min",None))
    svg=plots.start(name.replace("_"," "),"Green LQR · dark BC 66 · blue anchored · rust standard · purple scratch · PPO seed 69",1120,660)
    for i,(title,key,ref) in enumerate(specs):
        curves=[]
        for label,raw in zip(labels,raws,strict=True):
            c,states=raw["controls"],raw["samples"]
            if key=="tau":
                vals=[r["left_nm"] for r in c]
                start=1
            elif key=="min":
                vals=[min(r["min_left_n"],r["min_right_n"]) for r in c]
                start=1
            elif key=="error":
                vals=[1e3*(r["x_m"]-r["reference"]["x_m"]) for r in states]
                start=0
            else:
                vals=[r[key] for r in states]
                start=0
            curves.append((label,.01*np.arange(start,start+len(vals)),np.asarray(vals),label=="teacher"))
        if ref is not None:
            curves.append(("reference",.01*np.arange(len(ref)),ref,False))
        guide=(-10,10) if key=="error" else ((25,) if key=="min" else ())
        x,y,w,h=65+547*(i%2),95+175*(i//2),465,122
        for tick,_,_ in raws[0]["profile"]["commands"]:
            mark=x+w*tick*.01/t_end
            svg.append(f'<path d="M{mark:.1f},{y}v{h}" stroke="#a1aab1" stroke-dasharray="3 4"/>')
        plots.plot(svg,(x,y,w,h),title,curves,[(float(t),f"{t:.1f}") for t in np.linspace(0,t_end,6)],t_end,guides=guide)
    svg.append('<text x="560" y="632" text-anchor="middle" font-size="12">Time (s) · dashed marks indicate commands</text>')
    plots.finish(svg,path)


def plot_relationships(p,aggregates,path):
    """Show distinct seed points for final objective, drift and physical evidence."""
    svg=plots.start("Pilot training metrics and physical outcomes",
                    "Blue anchored · rust standard · purple scratch · labels identify PPO training seeds",1120,440)
    rows=[]
    for arm,seed in s.JOBS:
        label=label_for(arm,seed)
        manifest=legacy.read(p/"production"/label/"manifest.json")
        final=manifest["rows"][-1]
        independent=aggregates[label]["stage9b"]
        rows.append((arm,seed,final["reward"],1000*final["selection"]["mean_rms_x"],
                     final["physical_drift_nm"],independent["passes"]))
    specs=((2,3,"Final training mean reward","Development physical X RMS (mm)"),
           (4,5,"Final physical BC drift (N·m)","Independent strict passes / 20"))
    for i,(kx,ky,xlabel,ylabel) in enumerate(specs):
        x0,y0,w,h=75+554*i,107,472,231
        xs=np.array([row[kx] for row in rows])
        ys=np.array([row[ky] for row in rows])
        span_x=max(float(np.ptp(xs)),1e-9)
        span_y=max(float(np.ptp(ys)),1.)
        lo_x,hi_x=xs.min()-.08*span_x,xs.max()+.12*span_x
        lo_y,hi_y=ys.min()-.08*span_y,ys.max()+.1*span_y

        def place(x,y):
            return x0+(x-lo_x)*w/(hi_x-lo_x), y0+(hi_y-y)*h/(hi_y-lo_y)

        svg.append(f'<text x="{x0}" y="{y0-13}" font-size="14" font-weight="bold">{ylabel}</text>')
        for value in np.linspace(lo_y,hi_y,5):
            _,y=place(0,value)
            svg.append(f'<path d="M{x0},{y:.1f}h{w}" stroke="#dce4ec"/>')
            svg.append(f'<text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" font-size="10">{value:.3g}</text>')
        for value in np.linspace(lo_x,hi_x,5):
            x,_=place(value,0)
            svg.append(f'<text x="{x:.1f}" y="{y0+h+15}" font-size="10" text-anchor="middle">{value:.3g}</text>')
        for row in rows:
            x,y=place(row[kx],row[ky])
            color=COLORS[row[0]]
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
            svg.append(f'<text x="{x+5:.1f}" y="{y-4:.1f}" fill="{color}" font-size="9">{row[1]}</text>')
        svg.append(f'<text x="{x0+w/2}" y="{y0+h+42}" text-anchor="middle" font-size="13">{xlabel}</text>')
    plots.finish(svg,path)


def release_result(manifests,aggregates,comparison):
    outcomes={}
    for arm in s.ARMS:
        outcomes[arm]=[]
        for seed in s.SEEDS:
            r=aggregates[label_for(arm,seed)]
            outcomes[arm].append({"seed":seed,"preservation_passes":r["preservation"]["passes"],
                                  "recovery_passes":r["recovery"]["passes"],"historical_passes":r["historical"]["passes"],
                                  "manifest":str(manifests[arm,seed])})
    def retention_losses(arm,seed):
        policy=aggregates[label_for(arm,seed)]
        return sum(len(policy[group]["losses"]) for group in ("preservation","historical"))

    retain=all(not retention_losses(s.ARMS[0],seed) for seed in s.SEEDS)
    improves=lambda row: row["strict_pp"]>0 or (row["x_improvement_mm"] is not None and row["x_improvement_mm"]>=2.)
    rows=comparison["recovery"]["anchored – BC"]
    improvements=sum(improves(row) for row in rows)
    av=comparison["recovery"]["anchored – standard"]
    defensible=sum(improves(row) or retention_losses(s.ARMS[0],row["seed"])<retention_losses(s.ARMS[1],row["seed"])
                   for row in av)>=2
    return {"retained_preservation_and_historical":retain,"seeds_with_predeclared_recovery_improvement":improvements,
            "defensible_retention_or_recovery_advantage_over_unanchored":defensible,
            "anchored_expansion_gate":retain and improvements>=2 and defensible,"seed_outcomes":outcomes}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    p=args.experiment
    results,audited=load_results(p)
    groups=("stage9b","preservation","recovery","historical")
    aggregates={label:{group:summary(subset(results,label,group),subset(results,"teacher",group)) for group in groups}
                for label in results}
    comparison=contrasts(results)
    manifests={job:p/"production"/label_for(*job)/"manifest.json" for job in s.JOBS}
    decision=release_result(manifests,aggregates,comparison)
    common=common_state_drift(p,manifests)
    statements=physical_table(p,results,aggregates)+statistics_table(comparison)
    statements+=["## PPO diagnostics","",
        "| Arm / seed | Manifest | Reward update 1 / 13 | Final BC drift rollout / common (N·m) | Max exact latent KL | Final entropy (nats) | Training failures | Latent clip / saturation | Best development update |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (arm,seed),path in manifests.items():
        m=legacy.read(path)
        r=m["rows"]
        statements.append(f'| {SHORT[arm]} {seed} | {md_link(path,"Manifest")} | {r[0]["reward"]:.3f} / {r[-1]["reward"]:.3f} '
                          f'| {r[-1]["physical_drift_nm"]:.4f} / {common[label_for(arm,seed)]["physical_rms_nm"]:.4f} | {max(z["latent_kl_old_to_new"] for z in r):.5f} '
                          f'| {r[-1]["latent_entropy"]:.3f} | {sum(z["failures"] for z in r)} '
                          f'| {sum(z["latent_clipping"] for z in r)} / {sum(z["physical_saturation"] for z in r)} '
                          f'| {m["best_update"]} |')
    statements+=["","Entropy describes the real Gaussian latent. Reward uses training transitions. BC drift is "
                 "reported separately on the corresponding collected states and on 26,434 common archived BC validation "
                 "states. The archived best selection does not replace any final policy.",""]
    fig=Path("docs/stage9b")
    old=plots.COLORS
    plots.COLORS=COLORS
    try:
        learning(p,fig/"training.svg",(("reward","Mean command reward",1),("x_error_m","Training X RMS (mm)",1000),
                 ("latent_entropy","Latent entropy (nats)",1),("latent_kl_old_to_new","Analytic rollout KL",1),
                 ("ppo_clip_fraction","PPO clip fraction",1),("physical_drift_nm","Physical BC drift (N·m)",1)),
                 "PPO training, physical error and actor drift")
        plot_relationships(p,aggregates,fig/"physical_relationships.svg")
        for name in PLOT_STATES:
            plot_case(results,name,fig/f"{name}.svg")
    finally:
        plots.COLORS=old
    statements+=["## Tracking and learning figures","",
                  "![PPO training and entropy curves](stage9b/training.svg)","",
                  "![Final training reward and policy drift versus physical outcomes](stage9b/physical_relationships.svg)",""]
    for name in PLOT_STATES:
        statements+= [f"![{name.replace('_',' ')}](stage9b/{name}.svg)",""]
    with args.output.open("x") as stream:
        stream.write("\n".join(statements)+"\n")
    phys.write_json(p/"analysis.json",{"aggregate":aggregates,"paired":comparison,"decision_gate":decision,
                                      "independent_traces_regraded":audited,"common_state_drift":common})
    print("Verified and regraded",audited,"independent traces",flush=True)


if __name__=="__main__":
    main()
