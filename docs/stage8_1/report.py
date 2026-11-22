"""Reconcile both final verdict inventories and render stop-and-hold figures."""

import argparse
import gzip
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from docs.stage4 import plots
from docs.stage8 import report as figures
from scripts import run_stage8 as base
from scripts import run_stage8_1 as stage


def archive(path):
    with gzip.open(path,"rt") as stream:
        return json.load(stream)


def stage8_baseline(bundle):
    outcomes = stage.read(stage.ORIGINAL_ARCHIVE/"results.json")
    if outcomes["suite_sha256"] != stage.ORIGINAL_SUITE_SHA:
        raise ValueError("Wrong Stage 8 archive")
    acceptance = bundle["payload"]["acceptance"]
    records = {}
    for entry,result in zip(bundle["payload"]["scenarios"],outcomes["results"],strict=True):
        name = entry["profile"]["name"]
        trace = archive(stage.ORIGINAL_ARCHIVE/f"{name}.json.gz")
        for key in ("profile","seed","initial"):
            if trace[key] != entry[key]:
                raise ValueError(f"Wrong archive start or commands for {name}")
        if base.tracking_metrics(trace,acceptance) != result:
            raise ValueError(f"Original score changed at {name}")
        records[name] = (trace,result)
    return records


def check(run,bundle,settings):
    result = stage.read(run/"results.json")
    if (result["suite_sha256"] != bundle["sha256"] or result["settings"] != settings
            or result["source_sha1"] != stage.source_hash() or result["model_sha1"] != stage.mjcf_hash()):
        raise ValueError("Final results do not match frozen settings, suite and source")
    checked = []
    for record,row in zip(bundle["payload"]["scenarios"],result["results"],strict=True):
        path = run/f'{record["profile"]["name"]}.json.gz'
        raw = archive(path)
        replayed = stage.metrics(raw,record,settings["extra_kp_nm_per_m"],bundle["payload"]["acceptance"])
        if replayed != row:
            raise ValueError(f"Saved score does not match raw trace for {path.name}")
        checked.append((path,raw,row))
    return checked


def validate_prefix(before,after):
    ref_a = [r["reference"] for r in before["samples"]]
    ref_b = [r["reference"] for r in after["samples"]]
    if ref_a != ref_b:
        raise ValueError("Historical reference trajectory changed")
    active = next((i for i,c in enumerate(after["controls"]) if c["supplement_nm"]),len(after["controls"]))
    if before["samples"][:active+1] != after["samples"][:active+1]:
        raise ValueError("Physics changed before first hold supplement")
    for old,new in zip(before["controls"][:active],after["controls"][:active],strict=True):
        if any(new[k] != value for k,value in old.items()):
            raise ValueError("Actuation changed before first hold supplement")
    return active


def compare_figure(old,new,target):
    rows = []
    for trace in (old,new):
        t = np.array([s["reference"]["time_s"] for s in trace["samples"]])
        c = trace["controls"]
        x,v,pitch = (np.array([s[k] for s in trace["samples"]]) for k in ("x_m","vx_m_s","pitch_deg"))
        xr,vr = (np.array([s["reference"][k] for s in trace["samples"]]) for k in ("x_m","vx_m_s"))
        rows.append({"t":t,"tc":t[:-1],"position":x,"velocity":v,"xr":xr,"vr":vr,
                     "x_error":1000*(x-xr),"v_error":1000*(v-vr),"pitch":pitch,
                     "torque":np.array([k["left_nm"] for k in c]),
                     "addition":np.array([k.get("supplement_nm",0.) for k in c]),
                     "load":np.array([min(k["min_left_n"],k["min_right_n"]) for k in c])})
    specs = (
        ("X and reference (m)","position","xr","t",()),
        ("Speed and reference (m/s)","velocity","vr","t",(0,)),
        ("Position error (mm)","x_error",None,"t",(-10,10)),
        ("Velocity error (mm/s)","v_error",None,"t",(-10,10)),
        ("Pitch (°)","pitch",None,"t",(0,)),
        ("Applied torque per wheel (N·m)","torque",None,"tc",(0,)),
        ("Hold supplement per wheel (N·m)","addition",None,"tc",(0,)),
        ("Lower wheel load per cycle (N)","load",None,"tc",(25,)),
    )
    svg = plots.start("Known stop regression · original and corrected",
                      "Grey reference · blue Stage 8 · orange Stage 8.1 · dashed lines mark stop, hold and the fixed deadline",
                      1120,810)
    saved = plots.COLORS
    plots.COLORS = {"old":"#2e6090","new":"#ae4b28","ref":"#5b5d65"}
    try:
        xmax = float(rows[0]["t"][-1])
        ticks = [(t,str(t)) for t in (0,3,6,9,12,15)]
        for i,(title,key,ref,time,guides) in enumerate(specs):
            x,y,w,h = 67+547*(i%2), 88+177*(i//2),475,127
            curves = [(name,row[time],row[key],True) for name,row in zip(("old","new"),rows,strict=True)]
            if ref is not None:
                curves.insert(0,("ref",rows[0]["t"],rows[0][ref],False))
            for mark in (5.35,6.54,14.04):
                px = x+w*mark/xmax
                svg.append(f'<path d="M{px:.1f},{y}v{h}" stroke="#98a5ad" stroke-dasharray="4 5"/>')
            plots.plot(svg,(x,y,w,h),title,curves,ticks,xmax,guides=guides)
    finally:
        plots.COLORS = saved
    svg.append('<text x="560" y="790" text-anchor="middle" font-size="13">Time (s)</text>')
    plots.finish(svg,target)
    assert len(ElementTree.parse(target).getroot().findall(".//{*}polyline")) == 18


def table(label, run, checked, old=None):
    lines = [f"## {label}", "",
             "| Profile | Pass | X RMS / peak (mm) | V RMS / peak (mm/s) | Final X / V error (mm, mm/s) | Peak pitch (°) | Applied torque RMS / peak (N·m) | Min load L / R (N) | Sat. / unload / contact / invalid |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for path,_,r in checked:
        lines.append(
            f'| {figures.md_link(path,r["name"])} | {"PASS" if r["passed"] else "FAIL"} '
            f'| {r["x_rms_error_m"]*1000:.1f} / {r["x_peak_error_m"]*1000:.1f} '
            f'| {r["v_rms_error_m_s"]*1000:.1f} / {r["v_peak_error_m_s"]*1000:.1f} '
            f'| {r["final_x_error_m"]*1000:+.2f} / {r["final_v_error_m_s"]*1000:+.2f} '
            f'| {r["pitch_peak_deg"]:.2f} | {r["torque_rms_nm"]:.3f} / {r["torque_peak_nm"]:.3f} '
            f'| {r["min_left_n"]:.2f} / {r["min_right_n"]:.2f} '
            f'| {r["saturation_steps"]} / {r["unload_cycles"]} / '
            f'{int(r["torso_contact"] or r["leg_contact"])} / {r["invalid_evidence"]} |')
    lines.extend(["","### Stops and position approaches","",
        "| Profile | Target (m) | Reference hold (s) | Speed / joint settle (s after hold) | Old joint settle (s) | Overshoot (mm) | Hold final X / abs. speed error (mm, mm/s) |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for _,_,r in checked:
        before = [] if old is None else old[r["name"]][1]["holds"]
        for i,h in enumerate(r["holds"]):
            # A controller may fail to settle yet still produce valid physical evidence.
            old_settle = before[i].get("settle_after_hold_s") if i < len(before) else None
            vals = [figures.display(h.get(field),scale,precision) for field,scale,precision in (
                ("target_m",1,3),("hold_begin_s",1,2),("speed_settle_after_hold_s",1,2),
                ("settle_after_hold_s",1,2),("directed_overshoot_m",1000,1),
                ("final_position_error_m",1000,2),("final_speed_error_m_s",1000,2))]
            lines.append(f'| {r["name"]} | {vals[0]} | {vals[1]} | {vals[2]} / {vals[3]} '
                         f'| {figures.display(old_settle)} | {vals[4]} | {vals[5]} / {vals[6]} |')
    lines.extend(["","Profiles without a commanded hold have no settling time. Final errors in the first table "
                  "are signed and referenced to the same-time trajectory. A position-approach episode can have "
                  "two separate hold targets and interval ends.","",
                  "### Reversals","",
                  "| Profile | Switch (s) | Reference / actual arrival (s) | Lag (s) |",
                  "|---|---:|---:|---:|"])
    for _,_,r in checked:
        for h in r["reversals"]:
            lines.append(f'| {r["name"]} | {h["onset_s"]:.2f} | {figures.display(h["reference_s"])} / '
                         f'{figures.display(h["actual_s"])} | {figures.display(h["lag_s"])} |')
    lines.extend(["",figures.md_link(run/"results.json","Complete scored metrics"),""])
    return lines


def differences(checks,old):
    lines = ["### Change from the archived Stage 8 result","",
             "| Profile | Pass Old → New | Δ X RMS / peak (mm) | Δ V RMS / peak (mm/s) | Δ peak pitch (°) | Δ max torque (N·m) | Exact pre-correction cycles |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for _,raw,row in checks:
        before,revised = old[row["name"]]
        velocity_peak = max(abs(s["vx_m_s"]-s["reference"]["vx_m_s"]) for s in before["samples"])
        prefix = validate_prefix(before,raw)
        x_rms,x_peak,v_rms,pitch,torque = (row[k]-revised[k] for k in (
            "x_rms_error_m","x_peak_error_m","v_rms_error_m_s","pitch_peak_deg","torque_peak_nm"))
        gain = f'{"PASS" if revised["passed"] else "FAIL"} → {"PASS" if row["passed"] else "FAIL"}'
        lines.append(f'| {row["name"]} | {gain} | {x_rms*1000:+.1f} / {x_peak*1000:+.1f} '
                     f'| {v_rms*1000:+.1f} / {(row["v_peak_error_m_s"]-velocity_peak)*1000:+.1f} '
                     f'| {pitch:+.3f} | {torque:+.3f} | {prefix} |')
    lines.extend(["","Each old reference series and the corresponding initial states matched exactly. "
                  "Physics states and controls also matched through the first nonzero hold supplement. "
                  "When the supplement stayed zero the entire trace matched.", ""])
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--figures", type=Path, default=Path("docs/stage8_1"))
    args = parser.parse_args()
    original = stage.original_suite()
    frozen = stage.load_confirmation()
    baseline = stage8_baseline(original)
    settings = frozen["payload"]["settings"]
    regression = check(args.run/"regression",original,settings)
    confirmation = check(args.run/"confirmation",frozen,settings)
    lines = table("Original ten-profile regression",args.run/"regression",regression,baseline)
    lines += differences(regression,baseline)
    lines += table("Independent confirmation",args.run/"confirmation",confirmation)
    brake = next(raw for _,raw,m in regression if m["name"]=="brake_to_stop")
    compare_figure(baseline["brake_to_stop"][0],brake,args.figures/"brake_comparison.svg")
    for name in ("fast_reverse_stop","return_from_negative","forward_reverse_stop"):
        raw = next(raw for _,raw,m in confirmation if m["name"]==name)
        figures.figure(raw,args.figures/f"{name}.svg")
    lines += ["## Tracking curves","",
        "![Original and revised stop comparison](stage8_1/brake_comparison.svg)","",
        "![Independent fast reverse stop](stage8_1/fast_reverse_stop.svg)","",
        "![Independent return from negative X](stage8_1/return_from_negative.svg)","",
        "![Independent forward-to-reverse braking](stage8_1/forward_reverse_stop.svg)",""]
    with args.out.open("x") as stream:
        stream.write("\n".join(lines)+"\n")
    print(f"Reconciled {len(regression)} regression and {len(confirmation)} independent traces.")


if __name__=="__main__":
    main()
