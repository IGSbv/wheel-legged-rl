"""Render training and autonomous recovery from immutable Stage 9D artifacts."""

import argparse
from pathlib import Path

import numpy as np

from docs.stage4 import plots
from docs.stage8.report import md_link
from docs.stage9d import evaluate, protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive

COLORS={"lqr":"#4f6b84","expert":"#27734f","bc_66":"#525867","student_72":"#a4512d",
        "student_73":"#6d45a3","student_74":"#167ea0","ref":"#28313e"}
DISPLAY={"lqr":"Original LQR","expert":"H expert","bc_66":"BC 66","bc_67":"BC 67",
         "bc_68":"BC 68",**{f"student_{n}":f"Student {n}" for n in protocol.SEEDS}}


def trajectory(name,group,rows,target):
    interesting=("expert","bc_66",*evaluate.MODELS)
    data={p:archive(Path(rows[p,group,name]["trace"])) for p in interesting}
    reference=data["expert"]["samples"]
    end=(len(reference)-1)*.01
    title=name.replace("stage9d_","").replace("_"," ")
    svg=plots.start(title,"Green H expert · gray BC 66 · rust 72 · purple 73 · cyan 74 · charcoal reference",
                    1195,655)
    t_ref=np.arange(len(reference))*.01
    definitions=(("Position and reference (m)","x",()),("Speed and reference (m/s)","v",()),
                 ("Wheel torque (N·m)","t",()),("Startup hold blend","b",()),
                 ("Correction torque (N·m)","delta",()),("Position error (mm)","e",(-10,10)))
    for index,(heading,key,guides) in enumerate(definitions):
        curves=[]
        for p,raw in data.items():
            s,c=raw["samples"],raw["controls"]
            values={"x":[r["x_m"] for r in s],"v":[r["vx_m_s"] for r in s],
                    "t":[r["left_nm"] for r in c],
                    "b":[r.get("recovery",{}).get("hold_blend",0.) for r in c],
                    "delta":[r.get("recovery",{}).get("residual_nm",r.get("recovery",{}).get("hold_correction_nm",0.)) for r in c],
                    "e":[1000*(r["x_m"]-r["reference"]["x_m"]) for r in s]}[key]
            curves.append((p,np.arange(len(values))*.01,np.asarray(values),p=="expert"))
        if key in ("x","v"):
            field="x_m" if key=="x" else "vx_m_s"
            curves.append(("ref",t_ref,np.asarray([s["reference"][field] for s in reference]),False))
        x,y,w,h=67+593*(index%2),91+181*(index//2),475,124
        ticks=[(float(t),f"{t:.1f}") for t in np.linspace(0,end,5)]
        plots.plot(svg,(x,y,w,h),heading,curves,ticks,end,guides=guides)
        for tick,_,_ in data["expert"]["profile"]["commands"]:
            mark=x+w*tick*.01/end
            svg.append(f'<path d="M{mark:.1f},{y}v{h}" stroke="#85919c" stroke-dasharray="3 4"/>')
    svg.append('<text x="595" y="619" text-anchor="middle" font-size="12">Time (s) · dashed lines mark command arrival</text>')
    plots.finish(svg,target)


def learning(manifests,target):
    names=(("active","Active"),("ramp","Ramp"),("engaged_large","Large error"),
           ("engaged_mid","Medium error"),("near_target","Near target"),("before_movement","Before movement"))
    svg=plots.start("Stage 9D conditional validation error","Rust 72 · purple 73 · cyan 74",
                    1200,515)
    for i,(key,title) in enumerate(names):
        curves=[]
        for seed,doc in manifests.items():
            r=doc["checkpoints"]
            curves.append((f"student_{seed}",np.array([x["epoch"] for x in r]),
                          np.array([1000*x["validation"][key]["rmse_nm"] for x in r]),True))
        plots.plot(svg,(65+397*(i%3),91+181*(i//3),310,128),title+" RMSE (mN·m)",
                   curves,[(x,str(x)) for x in (0,5,10,20,30)],30)
    svg.append('<text x="600" y="481" text-anchor="middle" font-size="12">Supervised epoch</text>')
    plots.finish(svg,target)


def pass_graph(outcomes,target):
    labels=("lqr","expert","bc_66",*evaluate.MODELS)
    svg=plots.start("Independent startup-hold recovery","Strict passes on 16 frozen hold cases",780,386)
    for i in range(17):
        x=176+33*i
        svg.append(f'<path d="M{x},73v230" stroke="#e1e6eb"/>')
        svg.append(f'<text x="{x}" y="324" text-anchor="middle" font-size="10">{i}</text>')
    for i,label in enumerate(labels):
        value=outcomes[label]["independent_strata"]["hold"]
        y=87+37*i
        svg.append(f'<text x="160" y="{y+14}" text-anchor="end" font-size="13">{DISPLAY[label]}</text>')
        svg.append(f'<rect x="176" y="{y}" height="20" width="{33*value}" fill="{COLORS[label]}"/>')
        svg.append(f'<text x="{183+33*value}" y="{y+14}" font-size="12">{value}/16</text>')
    plots.finish(svg,target)



def maneuver(profile):
    commands = profile["commands"]
    if profile["stratum"] == "hold":
        return "Startup, then movement" if any(cmd[2] != 0. for cmd in commands) else "Startup hold"
    if any(cmd[1] == "position" for cmd in commands):
        return "Return to target"
    speeds = [cmd[2] for cmd in commands if cmd[2]]
    if not speeds:
        return "Normal hold"
    return "Direction reversal" if len(speeds)>1 and speeds[0]*speeds[1]<0. else "Cruise, then brake"


def report(run,folder):
    doc=legacy.read(run/"evaluation/summary.json")
    rows=doc["rows"]
    outcomes=evaluate.decide(rows,evaluate.cases(protocol.load()))
    release=legacy.read(run/"release.json")
    if (outcomes!=doc["outcomes"] or doc["release_sha256"]!=phys.sha256_file(run/"release.json")
            or release["source_sha256"]!=evaluate.sources()):
        raise ValueError("Evaluation summary or release proof changed")
    files_checked=set()
    for row in rows:
        key=(row["trace"],row["sha256"])
        if key not in files_checked and phys.sha256_file(Path(row["trace"]))!=row["sha256"]:
            raise ValueError("Physical trace digest changed")
        files_checked.add(key)
    ix={(r["label"],r["group"],r["name"]):r for r in rows}
    manifests={s:legacy.read(run/f"training/seed_{s}/manifest.json") for s in protocol.SEEDS}
    text=["## Supervised checkpoint results","",
          "| Seed | Selected epoch | Active MAE / RMSE / P95 (mN·m) | Ramp RMSE | Near-target RMSE | Departure RMSE | Active sign agreement | Residual clips |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s,m in manifests.items():
        q=next(x["validation"] for x in m["checkpoints"] if x["epoch"]==m["selected"])
        active=q["active"]
        link=md_link(run/f"training/seed_{s}/manifest.json",str(s))
        text.append(f"| {link} | {m['selected']} | {active['mae_nm']*1000:.3f} / {active['rmse_nm']*1000:.3f} / {active['p95_abs_nm']*1000:.3f} "
                    f"| {q['ramp']['rmse_nm']*1000:.3f} | {q['near_target']['rmse_nm']*1000:.3f} "
                    f"| {q['before_movement']['rmse_nm']*1000:.3f} | {active['sign_agreement']:.2%} | {active['clipped']} |")
    text+=["","Sign agreement excludes |target| below 0.5 mN·m. The manifest retains every phase, epoch loss, full checkpoint and optimizer hash.","",
           "## Autonomous physical comparison","",
           "| Controller | Development | Historical | Stage 9B preservation | Stage 9C nominal | Known holds | Stage 9C holds | New preservation | New hold | H successes retained |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label,r in outcomes.items():
        k=r["group_passes"]; n=r["independent_strata"]
        text.append(f"| {DISPLAY[label]} | {k['dev']}/24 | {sum(k[g] for g in evaluate.OLD_GROUPS)}/54 | {k['stage9b_preserved']}/16 "
                    f"| {k['stage9c_nominal']}/12 | {k['known_holds']}/2 | {k['stage9c_holds']}/12 "
                    f"| {n['preserve']}/16 | {n['hold']}/16 | {r['expert_successes_retained']}/{r['expert_successes']} |")
    text+=["","### Known hold settling","",
           "| Controller | Positive speed/joint settle (s) | Negative speed/joint settle (s) | Positive/negative position RMS (mm) |",
           "|---|---:|---:|---:|"]
    for label in evaluate.ALL:
        m=[ix[label,"known_holds",f"recovery_long_offtarget_hold_{side}"]["metrics"] for side in ("positive","negative")]
        h=[x["holds"][-1] for x in m]
        joined=[" / ".join("—" if q[k] is None else f"{q[k]:.2f}"
                  for k in ("speed_settle_after_hold_s","settle_after_hold_s")) for q in h]
        text.append(f"| {DISPLAY[label]} | {' | '.join(joined)} | {m[0]['x_rms_error_m']*1000:.2f} / {m[1]['x_rms_error_m']*1000:.2f} |")
    text+=["","### Independent hold metrics","",
           "| Controller | RMS X mean / peak (mm) | RMS V mean / peak (mm/s) | Joint settle range (s) | Pitch peak (°) | Peak wheel torque (N·m) | Minimum load (N) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    suite=evaluate.cases(protocol.load())["independent"]
    names=[r["profile"]["name"] for r in suite if r["profile"]["stratum"]=="hold"]
    for label in evaluate.ALL:
        m=[ix[label,"independent",n]["metrics"] for n in names]
        vals=[h["settle_after_hold_s"] for r in m for h in r["holds"] if h["settle_after_hold_s"] is not None]
        settle="—" if not vals else f"{min(vals):.2f}–{max(vals):.2f}"
        text.append(f"| {DISPLAY[label]} | {1000*np.mean([r['x_rms_error_m'] for r in m]):.2f} / {1000*max(r['x_peak_error_m'] for r in m):.2f} "
                    f"| {1000*np.mean([r['v_rms_error_m_s'] for r in m]):.2f} / {1000*max(r['v_peak_error_m_s'] for r in m):.2f} "
                    f"| {settle} | {max(r['pitch_peak_deg'] for r in m):.3f} | {max(r['torque_peak_nm'] for r in m):.3f} "
                    f"| {min(min(r['min_left_n'],r['min_right_n']) for r in m):.2f} |")
    text+=["","Settling range includes reported persistent events, including post-movement holds and eventual entries after the deadline.","",
           "### Independent strict outcomes by maneuver","",
           "| Maneuver | Cases | LQR | H expert | BC 66 | BC 67 | BC 68 | Student 72 | Student 73 | Student 74 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    maneuvers={}
    for record in suite:
        profile=record["profile"]
        maneuvers.setdefault(maneuver(profile),[]).append(profile["name"])
    for name,members in maneuvers.items():
        counts=[str(sum(ix[label,"independent",case]["passed"] for case in members)) for label in evaluate.ALL]
        text.append(f"| {name} | {len(members)} | " + " | ".join(counts)+" |")
    text+=["","The raw ledger retains individual braking overshoot, persistent hold, cruise and reversal metrics within each profile.",""]
    folder.mkdir(exist_ok=True)
    previous=plots.COLORS
    plots.COLORS=COLORS
    try:
        learning(manifests,folder/"learning.svg")
        pass_graph(outcomes,folder/"independent_hold_passes.svg")
        trajectory("recovery_long_offtarget_hold_positive","known_holds",ix,folder/"known_hold_positive.svg")
        trajectory("recovery_long_offtarget_hold_negative","known_holds",ix,folder/"known_hold_negative.svg")
        trajectory("stage9d_independent_hold_positive_06","independent",ix,folder/"hold_then_move.svg")
    finally:
        plots.COLORS=previous
    with (run/"tables.md").open("x") as f:
        f.write("\n".join(text)+"\n")
    phys.write_json(run/"analysis.json",{"trace_rows":len(rows),"raw_archive_reused":sum(row["archived"] for row in rows),
                    "outcomes":outcomes,"all_go":doc["all_go"],"historical_parity":len(
                        legacy.read(run/"preservation/summary.json")["parity"])})
    print("Reconciled",len(rows),"policy/profile outcomes",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("figures",type=Path)
    args=parser.parse_args()
    report(args.run,args.figures)


if __name__=="__main__":
    main()
