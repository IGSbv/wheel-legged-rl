"""Recompute the Stage 8 confirmation metrics and render standard SVG traces."""

import argparse
import gzip
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from docs.stage4 import plots
from scripts.run_stage8 import load_confirmation, tracking_metrics

ROOT = Path(__file__).resolve().parents[2]
ILLUSTRATIONS = ("brake_to_stop", "direction_reversal", "return_to_origin", "moving_pitch_disturbance")


def md_link(path, title):
    value = path.resolve().relative_to(ROOT).as_posix()
    return f"[{title}](../{value})"


def figure(raw, target):
    state, runs = raw["samples"], raw["controls"]
    t = np.asarray([row["reference"]["time_s"] for row in state])
    stop = float(t[-1])
    tx = t[1:]
    x = np.asarray([row["x_m"] for row in state])
    v = np.asarray([row["vx_m_s"] for row in state])
    rx = np.asarray([row["reference"]["x_m"] for row in state])
    rv = np.asarray([row["reference"]["vx_m_s"] for row in state])
    pitch = np.asarray([row["pitch_deg"] for row in state])
    torque = np.asarray([row["left_nm"] for row in runs])
    left, right = (np.asarray([row[key] for row in runs]) for key in ("min_left_n", "min_right_n"))
    axis = {
        "reference": "#252c3a", "measured": "#245890", "left": "#267956", "right": "#a84229",
    }
    panels = (
        ("Absolute X (m)", [("reference", t, rx, False), ("measured", t, x, True)], (0,)),
        ("Torso X velocity (m/s)", [("reference", t, rv, False), ("measured", t, v, True)], (0,)),
        ("Torso pitch (°)", [("measured", t, pitch, True)], (0,)),
        ("Applied torque per wheel (N·m)", [("measured", tx, torque, True)], (0,)),
        ("Minimum substep load per cycle (N)", [("left", tx, left, True), ("right", tx, right, False)], (25,)),
        ("Position tracking error (mm)", [("measured", t, 1000*(x-rx), True)], (0,)),
    )
    name = raw["profile"]["name"].replace("_", " ").capitalize()
    svg = plots.start(name, "Dark reference · blue measured · green left load · rust right load", 1080, 650)
    tick_locations = np.linspace(0., stop, 6)
    ticks = [(value, f"{value:.1f}") for value in tick_locations]
    previous = plots.COLORS
    plots.COLORS = axis
    try:
        for index, (label, traces, guides) in enumerate(panels):
            x0, y0, width, height = 67+530*(index%2), 96+171*(index//2), 448, 117
            for tick, _, _ in raw["profile"]["commands"]:
                command_time = tick * .01
                if 0. < command_time < stop:
                    pos = x0 + width * command_time / stop
                    svg.append(f'<path d="M{pos:.1f},{y0}v{height}" stroke="#9aaaaf" stroke-dasharray="3 4"/>')
            plots.plot(svg, (x0, y0, width, height), label, traces, ticks, stop, guides=guides)
    finally:
        plots.COLORS = previous
    svg.append('<text x="540" y="601" text-anchor="middle" font-size="12">Time (s)</text>')
    svg.append('<text x="540" y="627" text-anchor="middle" font-size="12">'
               'Vertical dashes mark command changes. Load guide shows the 25 N acceptance floor.</text>')
    plots.finish(svg, target)
    assert len(ElementTree.parse(target).getroot().findall(".//{*}polyline")) == 9


def verify(run):
    suite = load_confirmation()
    evidence = json.loads((run/"results.json").read_text())
    payload = suite["payload"]
    if (evidence["suite_sha256"] != suite["sha256"] or evidence["model_sha1"] != payload["model_sha1"]
            or evidence["source_sha1"] != payload["source_sha1"]):
        raise ValueError("Confirmation provenance changed")
    outputs = []
    for record, metrics in zip(payload["scenarios"], evidence["results"], strict=True):
        profile = record["profile"]
        file = run/f'{profile["name"]}.json.gz'
        with gzip.open(file, "rt") as stream:
            raw = json.load(stream)
        if (raw["profile"] != profile or raw["initial"] != record["initial"] or raw["seed"] != record["seed"]
                or tracking_metrics(raw, payload["acceptance"]) != metrics):
            raise ValueError(f"Unable to independently reconcile saved results for {profile['name']}")
        outputs.append((file, raw, metrics))
    if len(outputs) != 10:
        raise ValueError("Incomplete confirmation run")
    return suite, outputs


def display(value, scale=1., precision=2):
    return "—" if value is None else f"{value*scale:.{precision}f}"


def tables(run, outputs):
    lines = [
        "## Frozen confirmation results", "",
        "| Profile | Result | Time (s) | X RMS / peak error (mm) | Velocity RMS error (mm/s) | Absolute global X (m) | Peak speed (m/s) | Pitch RMS / peak (°) | Applied torque RMS / peak (N·m) | Minimum L/R load (N) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for path, raw, row in outputs:
        passed = "PASS" if row["passed"] else "FAIL"
        pitch = f'{row["pitch_rms_deg"]:.2f} / {row["pitch_peak_deg"]:.2f}'
        torque = f'{row["torque_rms_nm"]:.3f} / {row["torque_peak_nm"]:.3f}'
        load = f'{row["min_left_n"]:.2f} / {row["min_right_n"]:.2f}'
        x_error = f'{row["x_rms_error_m"]*1e3:.1f} / {row["x_peak_error_m"]*1e3:.1f}'
        lines.append(
            f'| {md_link(path, row["name"].replace("_", " "))} | {passed} | {row["steps"]*.01:.2f} '
            f'| {x_error} | {row["v_rms_error_m_s"]*1e3:.1f} | {row["max_abs_x_m"]:.3f} '
            f'| {row["peak_v_m_s"]:.3f} | {pitch} | {torque} | {load} |'
        )
    lines.extend([
        "", "Each profile links to its complete raw trace. Absolute global X is the maximum absolute position.",
        "The X error is relative to the same-tick commanded position.", "",
        "### Sustained speed", "",
        "| Profile | Command (m/s) | Mean measured (m/s) | RMS error (mm/s) |",
        "|---|---:|---:|---:|",
    ])
    for _, _, row in outputs:
        if row["cruise"] is not None:
            c = row["cruise"]
            lines.append(f'| {row["name"].replace("_"," ")} | {c["target_m_s"]:+.3f} '
                         f'| {c["mean_v_m_s"]:+.3f} | {c["rms_error_m_s"]*1000:.1f} |')
    lines.extend([
        "", "### Stop, position approach and hold", "",
        "| Profile | Hold target (m) | Hold begins (s) | Speed settles after hold (s) | Position and speed settle after hold (s) | Overshoot (mm) | Final X error (mm) | Final speed error (mm/s) | Peak braking (m/s²) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, _, row in outputs:
        for h in row["holds"]:
            metric_items = (
                ("target_m", 1, 3), ("hold_begin_s", 1, 2), ("speed_settle_after_hold_s", 1, 2),
                ("settle_after_hold_s", 1, 2), ("directed_overshoot_m", 1000, 1),
                ("final_position_error_m", 1000, 1), ("final_speed_error_m_s", 1000, 1),
                ("peak_measured_braking_m_s2", 1, 3),
            )
            cells = [display(h.get(key), scale, digits) for key, scale, digits in metric_items]
            lines.append(f'| {row["name"].replace("_"," ")} | {" | ".join(cells)} |')
    lines.extend([
        "", "Settling requires the signal to stay inside the band until the next command or the final sample.",
        "The confirmed tail must last at least 0.50 s. Overshoot is measured along the commanded approach from",
        "the command tick through the final sample of that segment.", "",
        "### Direction reversal", "",
        "| Profile | Command switch (s) | Measured velocity at switch (m/s) | Reference reversal arrival (s) | Actual reversal arrival (s) | Lag (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for _, _, row in outputs:
        for r in row["reversals"]:
            cells = [display(r[key], precision=precision) for key, precision in (
                ("onset_s", 2), ("initial_actual_v_m_s", 3), ("reference_s", 2), ("actual_s", 2), ("lag_s", 2),
            )]
            lines.append(f'| {row["name"].replace("_"," ")} | {" | ".join(cells)} |')
    lines.extend([
        "", "Reversal arrival is elapsed time after the switch until the new signed speed reaches 10 mm/s.",
        "The raw traces preserve full generalized coordinates, measured actuator forces and contact flags.", "",
        "### Trajectory plots", "",
    ])
    for label in ILLUSTRATIONS:
        lines.extend([f'![{label.replace("_", " ").capitalize()} position, velocity, pitch, torque and loads](stage8/{label}.svg)', ""])
    saturation = sum(row["saturation_steps"] for _, _, row in outputs)
    unload = sum(row["unload_cycles"] for _, _, row in outputs)
    contact = sum(row["torso_contact"] or row["leg_contact"] for _, _, row in outputs)
    term = sum(row["terminated"] for _, _, row in outputs)
    lines.extend([
        f"Confirmation totals were {saturation} saturated controller cycles, {unload} unloading cycles, "
        f"{contact} profiles with unintended ground contact and {term} early terminations.",
        f"All {len(outputs)} machine-readable traces reconciled with their frozen state, schedule and recorded metrics.",
        f'{md_link(run/"results.json", "Full machine-readable metrics")}', "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("table_output", type=Path)
    parser.add_argument("--figures", type=Path, default=ROOT/"docs/stage8")
    args = parser.parse_args()
    _, records = verify(args.run)
    for _, raw, _ in records:
        name = raw["profile"]["name"]
        if name in ILLUSTRATIONS:
            figure(raw, args.figures/f"{name}.svg")
    with args.table_output.open("x") as stream:
        stream.write(tables(args.run, records)+"\n")
    print(f"Reconciled {len(records)} confirmation profiles", flush=True)


if __name__ == "__main__":
    main()
