"""Create Stage 9G result summaries and standalone scientific figures."""

import argparse
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np

from docs.stage4 import plots
from docs.stage9g import execute,protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive

COLORS = {"R":"#225d9b","V65":"#28714e","V75":"#a84229","V85":"#7d397a","G":"#986500",
          "R_target":"#7da6c9","V65_target":"#78b390","V75_target":"#c98265","V85_target":"#bb87bb",
          "student_72":"#ac763d","student_73":"#69459b","student_74":"#b04460"}
plots.COLORS.update(COLORS)


def account(rows):
    result = {}
    for r in rows:
        name = f"{r['scope']} · {r['controller']} · {r['method']} · {r['setting']}"
        metrics = r["metrics"]
        out = result.setdefault(name,{"trials":0,"passes":0,"survived":0,"invalid":0,"saturation":0,
                                     "unload":0,"support":0,"reasons":Counter(),"max_pitch_deg":0.,
                                     "min_wheel_n":float("inf"),"peak_torque_nm":0.,"signed_passes":Counter()})
        out["trials"]+=1
        out["passes"]+=metrics["passed"]
        out["survived"]+=metrics["survived"]
        out["invalid"]+=metrics["invalid_evidence"]
        out["saturation"]+=metrics["saturation_steps"]
        out["unload"]+=metrics["unload_cycles"]
        out["support"]+=metrics["torso_contact"] or metrics["leg_contact"]
        out["reasons"].update(metrics["reasons"])
        out["max_pitch_deg"]=max(out["max_pitch_deg"],metrics["pitch_peak_deg"])
        out["min_wheel_n"]=min(out["min_wheel_n"],metrics["min_left_n"],metrics["min_right_n"])
        out["peak_torque_nm"]=max(out["peak_torque_nm"],metrics["torque_peak_nm"])
        if metrics["passed"] and r["side"] is not None:
            out["signed_passes"][r["side"]]+=1
    return result


def figures_trial(rows,case,out,note,xmax):
    sides = ("positive","negative")
    layout = ("Velocity and inward target (mm/s)","Reference-relative X (mm)",
              "Applied wheel torque (N·m)","Wheel torque step (N·m)",
              "Torso pitch (degrees)","Minimum bilateral substep wheel load (N)")
    doc = plots.start(case,note,1150,1275)
    for j,side in enumerate(sides):
        traces = [r for r in rows if side in r["name"]]
        panels = [[] for _ in layout]
        for row in traces:
            raw = archive(Path(row["trace"]))
            t = np.arange(len(raw["controls"]))*.01
            mask = t<=xmax
            states = raw["samples"][:-1]
            w = np.asarray([c["left_nm"] for c in raw["controls"]])
            values = (1000.*np.asarray([s["vx_m_s"] for s in states]),
                      1000.*np.asarray([s["x_m"]-s["reference"]["x_m"] for s in states]),
                      w,np.r_[0.,np.diff(w)],np.array([s["pitch_deg"] for s in states]),
                      np.array([min(c["min_left_n"],c["min_right_n"]) for c in raw["controls"]]))
            m = row["method"]
            tgt = 1000.*np.array([c["recovery"].get("inward_speed_target_m_s",0.) for c in raw["controls"]])
            panels[0].append((m+"_target" if m+"_target" in COLORS else m,t[mask],tgt[mask],False))
            for panel,y in zip(panels,values,strict=True):
                panel.append((m,t[mask],y[mask],True))
        boundary = traces[0]["metrics"]["speed_windows"][0]["scored_start_s"]
        ticks = [(x,f"{x:g} s") for x in np.linspace(0,xmax,6)]
        for i,(label,curves) in enumerate(zip(layout,panels,strict=True)):
            guides = (-10.,10.) if i in (0,1) else (25.,) if i==5 else ()
            plots.plot(doc,(68+j*573,97+i*193,490,138),f"{side.title()} · {label}",curves,ticks,xmax,
                       guides,marker=boundary)
    doc.append('<text x="68" y="1254" font-size="13">Blue R · green V65 · light curves show velocity targets · vertical line marks the scored hold start</text>')
    plots.finish(doc,out)


def late_speed(rows,out):
    title = "Score-window true speed and the restoring target"
    note = "Signed noisy Stage 9E reproductions · gray band limits ±10 mm/s · vertical line marks the 1 second deadline"
    doc = plots.start(title,note,1120,480)
    for i,side in enumerate(("positive","negative")):
        curves = []
        for row in rows:
            if side not in row["name"]:
                continue
            raw = archive(Path(row["trace"]))
            start = round(row["metrics"]["speed_windows"][0]["scored_start_s"]/.01)
            samples = raw["samples"][start:-1]
            controls = raw["controls"][start:]
            t = np.arange(len(controls))*.01
            mask = t<=4.
            true = np.array([state["vx_m_s"] for state in samples])*1000.
            target = np.array([c["recovery"]["inward_speed_target_m_s"] for c in controls])*1000.
            m = row["method"]
            curves.append((m,t[mask],true[mask],True))
            curves.append((m+"_target",t[mask],target[mask],False))
        plots.plot(doc,(62+i*562,102,478,301),f"{side.title()} · signed velocity (mm/s)",curves,
                   [(n,f"{n} s") for n in range(5)],4.,(-10.,10.),marker=1.)
    doc.append('<text x="62" y="460" font-size="13">Original H blue · V65 green · targets are the lighter lines</text>')
    plots.finish(doc,out)


def tradeoff(rows,out):
    doc = plots.start("Position versus physical speed margin",
                      "Noisy development holds and departures · one marker per trajectory · positive speed margin is within the true band",1120,476)
    for j,(setting,name) in enumerate(zip(protocol.NOISE,("2 mm/s","5 mm/s"),strict=True)):
        left,top,width,height = 72+j*562,93,469,310
        x_min,x_max,y_min,y_max = -8.,4.,0.,8.
        x = lambda a:left+width*(a-x_min)/(x_max-x_min)
        y = lambda a:top+height*(y_max-a)/(y_max-y_min)
        doc.append(f'<text x="{left}" y="{top-16}" font-size="15" font-weight="bold">{name} feedback noise</text>')
        for value in range(-8,5,2):
            xx=x(value)
            doc.append(f'<path d="M{xx:.2f},{top}v{height}" stroke="#dde5ec"/><text x="{xx:.2f}" y="{top+height+15}" text-anchor="middle" font-size="10">{value}</text>')
        for value in (0,2,4,6,7.5,8):
            yy=y(value)
            doc.append(f'<path d="M{left},{yy:.2f}h{width}" stroke="#dde5ec"/><text x="{left-7}" y="{yy+4:.2f}" text-anchor="end" font-size="10">{value:g}</text>')
        doc.append(f'<path d="M{x(0):.2f},{top}v{height} M{left},{y(7.5):.2f}h{width}" stroke="#515d67" stroke-dasharray="5 4"/>')
        doc.append(f'<text x="{left}" y="{top+height+33}" font-size="12">Minimum late true-speed margin (mm/s)</text>')
        for r in rows:
            if r["setting"]!=setting or not r["scored_startup"]:
                continue
            h = r["metrics"]["speed_windows"][0]
            v,z = h["min_true_speed_margin_after_deadline_mm_s"],h["joint_settle_s"]
            if z is None:
                continue
            a,b = x(max(x_min,min(x_max,v))),y(min(y_max,z))
            title = escape(f"{r['name']} {r['method']}: {v:.3f} mm/s, {z:.2f} s")
            doc.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="4" fill="{COLORS[r["method"]]}" opacity=".76"><title>{title}</title></circle>')
    doc.append('<text x="72" y="460" font-size="12">Vertical axis shows joint settling (s) · R blue · V65 green · V75 orange · V85 purple</text>')
    plots.finish(doc,out)


def successes(rows,out,title):
    doc = plots.start(title,"Shared initial states and tapes · strict physical verdicts",1040,420)
    modes = list(dict.fromkeys((r["method"] if r["controller"]=="expert" else r["controller"]) for r in rows))
    for i,setting in enumerate(("clean",*protocol.NOISE,"delay_10ms")):
        subset = [r for r in rows if r["setting"]==setting]
        for j,mode in enumerate(modes):
            group = [r for r in subset if (r["method"] if r["controller"]=="expert" else r["controller"])==mode]
            if not group:
                continue
            a=sum(r["metrics"]["passed"] for r in group)
            top=83+78*i+10*j
            width=728*a/len(group)
            doc.append(f'<rect x="195" y="{top}" width="{width:.1f}" height="7" fill="{COLORS[mode]}"/>')
            doc.append(f'<text x="{201+width:.1f}" y="{top+7}" font-size="10">{a}/{len(group)} {mode}</text>')
        doc.append(f'<text x="24" y="{94+78*i}" font-size="13">{escape(setting.replace("_"," "))}</text>')
    plots.finish(doc,out)


def generate(root):
    b = protocol.load()
    present = ("historical","development","governor","long_hold","preservation","confirmation","baseline_confirmation")
    rows = {phase:legacy.read(root/phase/"summary.json")["rows"] for phase in present if (root/phase/"summary.json").is_file()}
    choice = legacy.read(root/"nomination.json")
    selected = choice["selected"]
    paired = []
    if selected and "confirmation" in rows:
        paired = execute.pairs(rows["confirmation"],[r for r in rows["confirmation"] if r["method"]==selected],"confirmation")
    summary = {"nomination":choice,"phase_counts":{m:len(r) for m,r in rows.items()},
               "summary":{phase:account(records) for phase,records in rows.items()},
               "confirmation_comparison":execute.compare(paired,"confirmation") if paired else None,
               "confirmation_changes":[{"name":a["name"],"setting":a["setting"],"tape_seed":a["tape_seed"],
                                         "side":a["side"],"before":b["metrics"]["reasons"],"after":a["metrics"]["reasons"]}
                                        for a,b in paired if a["metrics"]["passed"]!=b["metrics"]["passed"]],
               "final_protocol_sha256":b["sha256"]}
    phys.write_json(root/"report_metrics.json",summary)
    out = root/"figures"
    out.mkdir()
    dev = rows["development"]
    named = [r for r in dev if r["setting"]=="noise_velocity" and r["method"] in ("R",selected or "V65")]
    figures_trial(named,"Known noisy signed Stage 9E holds",out/"known_noisy_holds.svg",
                  "Archived noise tape · physical velocity, torque and support · subsequent trajectories are controlled continuously",5.)
    late_speed(named,out/"late_speed.svg")
    tradeoff([r for r in dev if r["scope"]=="development"],out/"speed_position_tradeoff.svg")
    successes([r for r in dev if r["scope"]=="development"],out/"development_strict.svg","Development strict success")
    if "long_hold" in rows:
        figures_trial(rows["long_hold"],"Archived Stage 9C long-hold preservation",out/"long_hold_preservation.svg",
                      "Only the startup target differs · stopped-reference position band at ±10 mm",10.)
    if "confirmation" in rows:
        successes(rows["confirmation"],out/"confirmation_strict.svg","Independent strict success")
    elif "baseline_confirmation" in rows:
        successes(rows["baseline_confirmation"],out/"confirmation_strict.svg","Independent frozen reference strict success")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    generate(p.parse_args().run)
