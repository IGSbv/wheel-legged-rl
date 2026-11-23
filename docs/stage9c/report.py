"""Render Stage 9C plots and generate paired metrics from saved traces."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from docs.stage4 import plots
from docs.stage8.report import md_link
from docs.stage9c import evaluate, protocol
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy
from scripts.stage9a_data import archive

COLORS = {"teacher":"#315a7b","bc_66":"#72767e","hold":"#147255","outward":"#a74b24",
          "offline":"#854e9f","reference":"#151e27","combined":"#ac2c81",
          "pitch":"#315a7b","pitch rate":"#788491","position":"#a74b24",
          "velocity":"#854e9f","spin":"#cf8537","supplement":"#147255"}


def trajectories(name, paths, target):
    data = {key:archive(Path(value)) for key,value in paths.items()}
    base = data["teacher"]
    magnitude = .090 if "outward" in name else .010
    marks = [int(cmd[0])*.01 for cmd in base["profile"]["commands"]]
    x_end = 2.25 if "outward" in name else (len(base["samples"])-1)*.01

    def lines(key):
        curves=[]
        for label,raw in data.items():
            s,c = raw["samples"],raw["controls"]
            parts = {
                "x":[r["x_m"] for r in s],
                "v":[r["vx_m_s"] for r in s],
                "e":[1e3*(r["x_m"]-r["reference"]["x_m"]) for r in s],
                "ev":[1e3*(r["vx_m_s"]-r["reference"]["vx_m_s"]) for r in s],
                "pitch":[r["pitch_deg"] for r in s],
                "pitch_rate":[np.degrees(r["observation"][1]) for r in c],
                "torque":[r["left_nm"] for r in c],
                "load":[min(r["min_left_n"],r["min_right_n"]) for r in c],
            }
            y = np.asarray(parts[key])
            t = np.arange(len(y))*.01
            mask = t <= x_end
            curves.append((label,t[mask],y[mask],label in ("teacher","hold","outward")))
        if key in ("x","v"):
            field = "x_m" if key=="x" else "vx_m_s"
            refs = np.asarray([r["reference"][field] for r in base["samples"]])
            t = np.arange(len(refs))*.01
            mask = t <= x_end
            curves.append(("reference",t[mask],refs[mask],False))
        return curves

    pieces = base["controls"]
    seq = np.array([r["baseline_parts_nm"]+[r["supplement_nm"]] for r in pieces]).T
    t_parts = np.arange(seq.shape[1])*.01
    mask = t_parts<=x_end
    torques = [(label,t_parts[mask],ys[mask],label=="position") for label,ys in
               zip(("pitch","pitch rate","position","velocity","spin","supplement"),seq,strict=True)]
    panels = [
        ("Position and reference (m)", lines("x"), ()),
        ("Velocity and reference (m/s)", lines("v"), ()),
        ("Reference-relative X (mm)",lines("e"),(-1000*magnitude,1000*magnitude)),
        ("Velocity error (mm/s)",lines("ev"),(-10,10)),
        ("Torso pitch (°)",lines("pitch"),(-5,5)),
        ("Pitch rate (°/s)",lines("pitch_rate"),()),
        ("LQR torque components (N·m)",torques,()),
        ("Applied wheel torque (N·m)",lines("torque"),()),
        ("Min. substep wheel load (N)",lines("load"),(25,)),
    ]
    style = "Blue LQR · gray frozen BC66 · green H · rust O · purple offline tape · black reference"
    svg = plots.start(name.replace("_"," "),style,1230,610)
    ticks = [(float(v),f"{v:.2g}") for v in np.linspace(0.,x_end,5)]
    color_before = plots.COLORS
    plots.COLORS = COLORS
    try:
        for i,(title,curves,guides) in enumerate(panels):
            x,y,w,h = 61+407*(i%3),89+169*(i//3),338,116
            plots.plot(svg,(x,y,w,h),title,curves,ticks,x_end,guides=guides)
            svg.extend(f'<path d="M{x+w*t/x_end:.1f},{y}v{h}" stroke="#717880" '
                       f'stroke-dasharray="4 4" opacity=".55"/>' for t in marks if t < x_end)
    finally:
        plots.COLORS = color_before
    svg.append('<text x="600" y="592" text-anchor="middle" font-size="12">'
               'Time (s) · dashed vertical lines are live command arrivals</text>')
    plots.finish(svg,target)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("figure_dir",type=Path)
    args=parser.parse_args()
    run=args.run
    archive_result=legacy.read(run/"evaluation/summary.json")
    scoped=evaluate.suite()
    rows=archive_result["rows"]
    indexed={(r["label"],r["group"],r["name"]):r for r in rows}
    matches = evaluate.decision(rows,scoped)
    if matches != archive_result["decision"] or archive_result["suite_sha256"] != protocol.load()["sha256"]:
        raise ValueError("Result changed after evaluation")
    counts={}
    lines=["## Fixed candidate comparison","",
           "| Controller | Development | Stage 9A historical | Other Stage 9B | Known holds | Known outward | New preservation | New hold | New outward |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label in archive_result["settings"]:
        hist = [r for r in rows if r["label"]==label]
        n = Counter()
        for item in hist:
            g,key = item["group"],item["name"]
            if g=="diagnostics":
                key = "known_outward" if "outward" in key else "known_hold"
            elif g=="independent":
                key = key.split("_")[1]
            else:
                key = "historical" if g in evaluate.HISTORIC else g
            n[key] += int(item["passed"])
        counts[label]=dict(n)
        lines.append(f"| {label} | {n['development']}/18 | {n['historical']}/54 | {n['stage9b_other']}/16 "
                     f"| {n['known_hold']}/2 | {n['known_outward']}/2 | {n['preservation']}/12 "
                     f"| {n['hold']}/12 | {n['outward']}/12 |")
    lines.extend(["","## Diagnostic-case physical results","",
                  "| Case | Policy | Verdict | Peak/RMS X (mm) | Pre/post arrival peak (mm) | Time outside 90 mm (s) | Speed/joint settling (s) | Pitch RMS/peak (°) | Torque RMS/peak (N·m) | Min load (N) |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    offline = {r["name"]:r for r in legacy.read(run/"offline/summary.json")}
    diagnosis = {r["name"]:r for r in legacy.read(run/"diagnosis/summary.json")["cases"]}
    args.figure_dir.mkdir(exist_ok=True)
    for name in protocol.DIAGNOSTIC_NAMES:
        paths = {}
        for label in [*archive_result["settings"],"offline"]:
            row = offline[name] if label=="offline" else indexed[label,"diagnostics",name]
            paths[label] = (diagnosis[name] if label=="teacher" else row)["trace"]
            m = row["metrics"]
            h = m["holds"][-1]
            status = "PASS" if m["passed"] else "FAIL"
            item = md_link(Path(row["trace"]),label)
            show = lambda n: "—" if n is None else f"{n:.2f}"
            lines.append(f"| {name} | {item} | {status} | {m['x_peak_error_m']*1e3:.2f}/{m['x_rms_error_m']*1e3:.2f} "
                         f"| {m['pre_arrival_peak_m']*1e3:.2f}/{m['post_arrival_peak_m']*1e3:.2f} "
                         f"| {m['time_outside_90mm_s']:.2f} | {show(h['speed_settle_after_hold_s'])}/{show(h['settle_after_hold_s'])} "
                         f"| {m['pitch_rms_deg']:.2f}/{m['pitch_peak_deg']:.2f} | {m['torque_rms_nm']:.3f}/{m['torque_peak_nm']:.3f} "
                         f"| {min(m['min_left_n'],m['min_right_n']):.2f} |")
        trajectories(name, paths,args.figure_dir/f"{name}.svg")
    for r in rows:
        if phys.sha256_file(Path(r["trace"])) != r["sha256"]:
            raise ValueError("Paired raw trace changed")
    stat = {"counts":counts,"rows":len(rows),"new_replays":sum(not r["archive_reused"] for r in rows),
            "suite_sha256":archive_result["suite_sha256"],"decision":matches}
    phys.write_json(run/"analysis.json",stat)
    with (run/"tables.md").open("x") as stream:
        stream.write("\n".join(lines)+"\n")
    print(stat,flush=True)


if __name__=="__main__":
    main()
