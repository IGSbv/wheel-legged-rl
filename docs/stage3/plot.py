"""Render optimizer and rollout trajectories from Stage 3 replay evidence."""

import argparse
from html import escape
import json
from pathlib import Path

import numpy as np

PANELS = (
    ("train/explained_variance", "Critic explained variance"),
    ("train/approx_kl", "Approximate KL"),
    ("train/clip_fraction", "PPO objective clip fraction"),
    ("train/value_loss", "Value loss (log10)"),
    ("train/policy_gradient_loss", "Policy gradient loss"),
    ("train/entropy_loss", "Entropy loss"),
    ("policy/gaussian_clip_frac", "Gaussian sample clipping"),
    ("env/physical_sat_frac", "Applied wheel saturation"),
    ("rollout/ep_len_mean", "Rolling mean episode length"),
    ("rollout/ep_rew_mean", "Rolling mean episode return"),
    ("rollout/ep_rew_std", "Within-rollout return SD"),
    ("reward/position_mean", "Mean position reward"),
)
COLORS = {"control_original": "#205a9a", "normalized_obs_only": "#a33c24"}


def drawing(runs):
    output = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1015" '
        'viewBox="0 0 1200 1015" role="img" aria-labelledby="title">',
        '<title id="title">Stage 3 PPO learning curves across eight paired seeds</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" fill="#192738">',
        '<text x="20" y="30" font-size="21" font-weight="bold">Stage 3 PPO learning curves</text>',
        '<text x="20" y="53" fill="#205a9a">Control</text>',
        '<text x="90" y="53" fill="#a33c24">Fixed observation scaling</text>',
        '<text x="325" y="53">Solid: mean of 8 seeds · thin: individual seeds</text>',
    ]
    for i, (tag, title) in enumerate(PANELS):
        x0, y0 = 68 + 400 * (i % 3), 100 + 231 * (i // 3)
        w, h = 306, 154
        values = {}
        for arm in COLORS:
            curves = [run["diagnostics"][tag] for run in runs if run["manifest"]["arm"] == arm]
            # Episode SD can be absent at boundaries with no completed episodes.
            levels = sorted({step for curve in curves for step, _ in curve})
            matrix = np.full((len(curves), len(levels)), np.nan)
            column = {step: j for j, step in enumerate(levels)}
            for line, curve in enumerate(curves):
                for step, value in curve:
                    matrix[line, column[step]] = value
            if tag == "train/value_loss":
                matrix = np.log10(np.maximum(matrix, 1e-12))
            values[arm] = levels, matrix
        lows = [np.nanmin(rows) for _, rows in values.values()]
        highs = [np.nanmax(rows) for _, rows in values.values()]
        low, high = min(lows), max(highs)
        pad = max(.08 * (high - low), 1e-8)
        low, high = low - pad, high + pad

        def x(step):
            return x0 + w * step / 151552

        def y(value):
            return y0 + h * (high - value) / (high - low)

        output.append(f'<text x="{x0}" y="{y0 - 13}" font-size="14" font-weight="bold">'
                      f'{escape(title)}</text>')
        for value in np.linspace(low, high, 4):
            pos = y(value)
            output.append(f'<path d="M{x0},{pos:.1f}h{w}" stroke="#dbe3ee"/>')
            output.append(f'<text x="{x0-7}" y="{pos+4:.1f}" text-anchor="end" '
                          f'font-size="10">{value:.3g}</text>')
        for step in (0, 53248, 100000, 151552):
            pos = x(step)
            if step == 53248:
                output.append(f'<path d="M{pos:.1f},{y0}v{h}" stroke="#74869c" '
                              'stroke-dasharray="3 3"/>')
            label = f"{step / 1000:.1f}k" if step else "0"
            output.append(f'<text x="{pos:.1f}" y="{y0+h+17}" text-anchor="middle" '
                          f'font-size="10">{label}</text>')
        for arm, (levels, rows) in values.items():
            for k, line in enumerate([*rows, np.nanmean(rows, axis=0)]):
                points = " ".join(f"{x(step):.1f},{y(value):.1f}" for step, value in zip(levels, line)
                                  if np.isfinite(value))
                mean = k == len(rows)
                output.append(f'<polyline points="{points}" fill="none" stroke="{COLORS[arm]}" '
                              f'stroke-width="{2.4 if mean else 1}" '
                              f'opacity="{1 if mean else .22}"/>')
    output.append('<text x="600" y="998" text-anchor="middle" font-size="12">'
                  'Collected transitions · dotted marker at 53,248</text></g></svg>')
    return "\n".join(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evaluation", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    runs = json.loads(args.evaluation.read_text())["runs"]
    with args.out.open("x") as stream:
        stream.write(drawing(runs))
