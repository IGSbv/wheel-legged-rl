"""Static learning and braking plots for the frozen Stage 5 matrix."""

import gzip
import json

import numpy as np

from docs.stage4 import plots
from rl.stage5 import ACTUAL, ARMS, ROLLOUT_SIZE

COLORS = dict(zip(ARMS, ("#245890", "#a94527", "#694b9a", "#8c680d")))
COLORS["LQR"] = "#267552"
LEGEND = "Blue A · rust B · violet C · ochre D · green LQR"
LEARNING = (
    ("rollout/ep_rew_mean", "Rolling episode return"),
    ("rollout/ep_len_mean", "Rolling episode length (steps)"),
    ("train/approx_kl", "Approximate KL"),
    ("train/explained_variance", "Critic explained variance"),
    ("train/value_loss", "Critic value loss (log₁₀)"),
    ("env/physical_sat_frac", "Training wheel saturation (%)"),
)


def learning(runs, path):
    output = plots.start("Stage 5 PPO learning curves", f"{LEGEND} · thin seed traces, bold arm means", 1200, 485)
    for i, (tag, title) in enumerate(LEARNING):
        curves = []
        for arm in ARMS:
            records = np.asarray([row["optimizer"][tag] for row in runs if row["manifest"]["arm"] == arm])
            if records.shape != (5, 37, 2) or not np.isfinite(records).all():
                raise ValueError(f"Incomplete learning records for {tag}")
            steps = records[0, :, 0]
            if not np.all(records[:, :, 0] == steps):
                raise ValueError(f"Misaligned learning records for {tag}")
            values = records[:, :, 1]
            if tag == "train/value_loss":
                values = np.log10(np.maximum(values, 1e-12))
            if tag == "env/physical_sat_frac":
                values = 100 * values
            curves.extend((arm, steps, line, False) for line in values)
            curves.append((arm, steps, values.mean(axis=0), True))
        plots.plot(output, (68 + 397 * (i % 3), 85 + 187 * (i // 3), 310, 129), title,
                   curves, [(0, "0"), (53248, "53.2k"), (100000, "100k"), (ACTUAL, "151.6k")],
                   ACTUAL, marker=13 * ROLLOUT_SIZE)
    output.append('<text x="600" y="463" text-anchor="middle" font-size="12">'
                  'Collected transitions · vertical line at update 13</text>')
    plots.finish(output, path)


def braking(directory, runs, path):
    selected = ("moderate_10", "stress_26")
    labels = [(f'{r["manifest"]["arm"]}_s{r["manifest"]["seed"]}', r["manifest"]["arm"]) for r in runs]
    labels.append(("LQR", "LQR"))
    traces = {state: [] for state in selected}
    for name, arm in labels:
        with gzip.open(directory / f"{name}_trajectories.jsonl.gz", "rt") as stream:
            for line in stream:
                row = json.loads(line)
                if row["state"] in traces:
                    traces[row["state"]].append((arm, row))
    titles = ("Moderate, −26 mm, −0.175 m/s", "Stress, −92 mm, −0.315 m/s")
    output = plots.start("Outward braking on matched starts", LEGEND + " · thin traces are individual seeds", 1200, 595)
    for i, state in enumerate(selected):
        if len(traces[state]) != 21:
            raise ValueError(f"Expected twenty PPO trajectories plus LQR for {state}")
        for j, (name, guides) in enumerate((("X (mm)", (-100, 100)), ("Torso speed (m/s)", (-.02, .02)),
                                           ("Applied left torque (N·m)", (0.,)))):
            curves = []
            for arm, row in traces[state]:
                values, start = [
                    (1000 * np.r_[row["qpos_0"][0], row["x_m"]], 0),
                    (row["vx_m_s"], 0), (row["left_torque_Nm"], 1),
                ][j]
                steps = (start + np.arange(len(values))) * row["dt_s"]
                curves.append((arm, steps, np.asarray(values), arm == "LQR"))
            plots.plot(output, (65 + 397*j, 98 + 240*i, 310, 164),
                       f"{titles[i]} · {name}", curves, [(0, "0"), (1, "1"), (2.5, "2.5"), (5, "5")],
                       5., guides)
    output.append('<text x="600" y="575" text-anchor="middle" font-size="12">Time (s)</text>')
    plots.finish(output, path)


def render(runs, evidence, output):
    saved = plots.COLORS
    plots.COLORS = COLORS
    try:
        learning(runs, output / "learning_curves.svg")
        braking(evidence, runs, output / "outward_braking.svg")
    finally:
        plots.COLORS = saved
