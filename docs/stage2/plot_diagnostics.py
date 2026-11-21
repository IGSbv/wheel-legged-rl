"""Plot recorded Stage 2 diagnostics as a dependency-free SVG."""

import argparse
from html import escape
import json
from pathlib import Path

PANELS = (
    ("train/explained_variance", "Critic explained variance"),
    ("train/approx_kl", "Approximate KL"),
    ("train/clip_fraction", "PPO objective clip fraction"),
    ("train/value_loss", "Value loss (log10)"),
    ("train/policy_gradient_loss", "Policy gradient loss"),
    ("train/entropy_loss", "Entropy loss"),
    ("policy/gaussian_clip_frac", "Gaussian sample clipping"),
    ("env/physical_sat_frac", "Wheel torque saturation"),
    ("rollout/ep_len_mean", "Mean training episode length"),
    ("rollout/ep_rew_mean", "Mean training return"),
    ("rollout/ep_rew_std", "Within-rollout return SD"),
    ("reward/position_mean", "Mean position reward"),
)
COLORS = {"control_original": "#2358a1", "normalized_obs_only": "#bf5326"}
DASH = {42: "", 43: "8 4", 44: "2 4"}


def drawing(runs):
    import math

    width, height = 1200, 1025
    output = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
        '<title id="title">Stage 2 training diagnostics across six PPO runs</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" fill="#182638">',
        '<text x="20" y="30" font-size="21" font-weight="bold">Stage 2 training diagnostics</text>',
        '<text x="20" y="53" fill="#2358a1">Control</text>',
        '<text x="90" y="53" fill="#bf5326">Fixed observation scaling</text>',
        '<text x="320" y="53">Seed 42 solid · 43 dashed · 44 dotted</text>',
    ]
    for index, (tag, title) in enumerate(PANELS):
        left = (index % 3) * 400 + 68
        top = (index // 3) * 233 + 100
        w, h = 308, 158
        series = []
        for run in runs:
            data = run["diagnostics"][tag]
            if tag == "train/value_loss":
                data = [(step, math.log10(max(value, 1e-12))) for step, value in data]
            series.append((run["manifest"], data))
        values = [value for _, data in series for _, value in data if math.isfinite(value)]
        low, high = min(values), max(values)
        pad = max((high - low) * 0.08, 1e-8)
        low, high = low - pad, high + pad

        def x(step):
            return left + step / 151552 * w

        def y(value):
            return top + (high - value) / (high - low) * h

        output.append(f'<text x="{left}" y="{top-14}" font-size="14" font-weight="bold">'
                      f'{escape(title)}</text>')
        for i in range(4):
            value = low + (high - low) * i / 3
            pos = y(value)
            output.append(f'<path d="M{left},{pos:.1f}h{w}" stroke="#dbe3ee"/>')
            output.append(f'<text x="{left-7}" y="{pos+4:.1f}" text-anchor="end" '
                          f'font-size="10">{value:.3g}</text>')
        for step in (0, 53248, 100000, 151552):
            pos = x(step)
            if step == 53248:
                output.append(f'<path d="M{pos:.1f},{top}v{h}" stroke="#74869c" '
                              'stroke-dasharray="3 3"/>')
            label = f"{step / 1000:.1f}k" if step else "0"
            output.append(f'<text x="{pos:.1f}" y="{top+h+18}" text-anchor="middle" '
                          f'font-size="10">{label}</text>')
        for info, data in series:
            points = " ".join(f"{x(step):.1f},{y(value):.1f}" for step, value in data
                              if math.isfinite(value))
            output.append(f'<polyline points="{points}" fill="none" '
                          f'stroke="{COLORS[info["arm"]]}" stroke-width="1.6" '
                          f'stroke-dasharray="{DASH[info["seed"]]}"/>')
    output.append('<text x="600" y="1008" text-anchor="middle" font-size="12">'
                  'Collected transitions · vertical marker at 53,248</text></g></svg>')
    return "\n".join(output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("evaluation", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    with args.out.open("x") as file:
        file.write(drawing(json.loads(args.evaluation.read_text())["runs"]))
