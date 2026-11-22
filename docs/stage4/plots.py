"""Render standalone Stage 4 learning and recovery figures as SVG."""

import argparse
from html import escape
import gzip
import json
from pathlib import Path

import numpy as np

from rl.stage4 import ACTUAL, ARMS, ROLLOUT_SIZE

CONTROL, RESET = ARMS
COLORS = {CONTROL: "#225d9b", RESET: "#a84229", "LQR": "#28714e"}
LEARNING = (
    ("rollout/ep_rew_mean", "Rolling episode return"),
    ("rollout/ep_len_mean", "Rolling episode length (steps)"),
    ("train/explained_variance", "Critic explained variance"),
    ("train/approx_kl", "Approximate KL"),
    ("train/value_loss", "Critic value loss (log₁₀)"),
    ("env/physical_sat_frac", "Training physical saturation (%)"),
)
TRAJECTORIES = (
    ("recovery_32", "−55 mm, 0.20 m/s inward"),
    ("recovery_34", "−55 mm, 0.20 m/s outward"),
    ("recovery_65", "−85 mm, 0.29 m/s inward"),
    ("recovery_67", "−85 mm, 0.29 m/s outward"),
)


def start(title, note, width, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="description">{escape(note)}</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" fill="#192738">',
        f'<text x="22" y="30" font-size="20" font-weight="bold">{escape(title)}</text>',
        f'<text x="22" y="51" font-size="13">{escape(note)}</text>',
    ]


def finish(output, path):
    with path.open("x") as stream:
        stream.write("\n".join([*output, "</g></svg>"]) + "\n")


def plot(output, bounds, title, curves, ticks, x_max, guides=(), marker=None):
    left, top, width, height = bounds
    values = np.concatenate([y_data for _, _, y_data, _ in curves])
    low = min((float(values.min()), *guides))
    high = max((float(values.max()), *guides))
    pad = max((high - low) * .08, 1e-6)
    low, high = low - pad, high + pad

    def x(value):
        return left + width * value / x_max

    def y(value):
        return top + height * (high - value) / (high - low)

    output.append(f'<text x="{left}" y="{top-10}" font-size="13" font-weight="bold">{escape(title)}</text>')
    for value in np.linspace(low, high, 5):
        pos = y(value)
        output.append(f'<path d="M{left},{pos:.1f}h{width}" stroke="#dce4ec"/>')
        output.append(f'<text x="{left-7}" y="{pos+4:.1f}" text-anchor="end" font-size="10">{value:.3g}</text>')
    for value in guides:
        pos = y(value)
        output.append(f'<path d="M{left},{pos:.1f}h{width}" stroke="#627286" stroke-dasharray="4 4"/>')
    if marker is not None:
        output.append(f'<path d="M{x(marker):.1f},{top}v{height}" stroke="#627286" stroke-dasharray="4 4"/>')
    for value, label in ticks:
        output.append(f'<text x="{x(value):.1f}" y="{top+height+16}" text-anchor="middle" '
                      f'font-size="10">{escape(label)}</text>')
    for arm, x_data, y_data, prominent in curves:
        points = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(x_data, y_data))
        width_px, opacity = (2.4, 1) if prominent else (1.25, .36)
        output.append(f'<polyline points="{points}" fill="none" stroke="{COLORS[arm]}" '
                      f'stroke-width="{width_px}" opacity="{opacity}"/>')


def learning(runs, path):
    output = start("Stage 4 PPO learning curves",
                   "Blue: original reset · orange: position/velocity reset · thin: individual seeds · bold: arm mean",
                   1200, 485)
    for i, (tag, title) in enumerate(LEARNING):
        curves = []
        for arm in ARMS:
            data = [np.asarray(run["diagnostics"][tag]) for run in runs if run["manifest"]["arm"] == arm]
            train_steps = data[0][:, 0]
            if any(not np.array_equal(curve[:, 0], train_steps) for curve in data):
                raise ValueError(f"Unaligned training diagnostics for {tag}")
            levels = np.stack([curve[:, 1] for curve in data])
            if tag == "train/value_loss":
                levels = np.log10(np.maximum(levels, 1e-12))
            if tag == "env/physical_sat_frac":
                levels *= 100
            for line in levels:
                curves.append((arm, train_steps, line, False))
            curves.append((arm, train_steps, levels.mean(axis=0), True))
        plot(output, (65 + 399 * (i % 3), 85 + 186 * (i // 3), 310, 128), title, curves,
             [(0, "0"), (53248, "53.2k"), (100000, "100k"), (ACTUAL, "151.6k")], ACTUAL,
             marker=13 * ROLLOUT_SIZE)
    output.append('<text x="600" y="465" text-anchor="middle" font-size="12">'
                  'Collected transitions · vertical line at update 13</text>')
    finish(output, path)


def trajectories(trace_path, path):
    keys = {key for key, _ in TRAJECTORIES}
    with gzip.open(trace_path, "rt") as stream:
        rows = [row for line in stream if (row := json.loads(line))["state"] in keys]
    output = start("Independent recovery trajectories",
                   "Blue: original reset · orange: position/velocity reset · green: LQR · each PPO line is one seed",
                   1200, 1160)
    for i, (key, title) in enumerate(TRAJECTORIES):
        for j, (variable, units, guides) in enumerate(
            (("x_m", "Torso X (mm)", (-100, 100)),
             ("pitch_deg", "Pitch (degrees)", (-1, 1)),
             ("torque_left_Nm", "Left wheel torque (N·m)", (-8, 8)))
        ):
            curves = []
            for row in rows:
                if row["state"] != key:
                    continue
                data = np.asarray(row[variable])
                start_index = 1
                if variable == "x_m":
                    data = 1e3 * np.r_[row["qpos_0"][0], data]
                    start_index = 0
                t = (np.arange(len(data)) + start_index) * row["dt_s"]
                curves.append((row["arm"], t, data, row["arm"] == "LQR"))
            if len(curves) != 11:
                raise ValueError(f"Expected ten PPO policies and LQR for {key}")
            x0, y0 = 68 + 397 * j, 108 + 260 * i
            plot(output, (x0, y0, 310, 168), f"{title} · {units}", curves,
                 [(0, "0"), (1, "1"), (2.5, "2.5"), (5, "5")], 5, guides, marker=2.5)
    output.append('<text x="600" y="1138" text-anchor="middle" font-size="12">'
                  'Seconds · vertical line at the start of the final pitch window</text>')
    finish(output, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = json.loads((args.evidence / "evaluation.json").read_text())["runs"]
    learning(runs, args.output / "learning_curves.svg")
    trajectories(args.evidence / "recovery_traces.jsonl.gz", args.output / "recovery_trajectories.svg")


if __name__ == "__main__":
    main()
