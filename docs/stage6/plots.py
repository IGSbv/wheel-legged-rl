"""Static Stage 6 recovery trajectory and torque decomposition figures."""

import gzip
import json

import numpy as np

from docs.stage4 import plots
from rl.stage6 import ARMS, SEEDS

STATES = ("moderate_26", "stress_74")
COLORS = {"R1": "#245890", "R2": "#ac4025", "LQR": "#267552",
          "baseline": "#267552", "correction": "#8b4c9f", "applied": "#245890"}


def traces(directory):
    output = {state: [] for state in STATES}
    jobs = [("LQR", None)] + [(arm, seed) for arm in ARMS for seed in SEEDS]
    for arm, seed in jobs:
        name = arm if seed is None else f"{arm}_s{seed}"
        with gzip.open(directory / f"{name}_traces.jsonl.gz", "rt") as stream:
            for line in stream:
                row = json.loads(line)
                if row["state"] in output:
                    output[row["state"]].append((arm, seed, row))
    if any(len(rows) != 7 for rows in output.values()):
        raise ValueError("Missing trajectory for a Stage 6 figure")
    return output


def recovery(rows, output):
    fig = plots.start("Bounded residual PPO on fixed outward starts",
                      "Blue R1 · rust R2 · green LQR · thin PPO traces show individual seeds", 1200, 600)
    labels = ("Moderate −34 mm, −0.195 m/s", "Stress −88 mm, −0.305 m/s")
    variables = (("Torso X (mm)", (-100., 100.)), ("Torso speed (m/s)", (-.02, .02)), ("Pitch (deg)", (-1., 1.)))
    for i, state in enumerate(STATES):
        for j, (label, guide) in enumerate(variables):
            curves = []
            for arm, _, row in rows[state]:
                values = (1e3*np.asarray(row["x_m"]), row["vx_m_s"], row["pitch_deg"])[j]
                t = (np.arange(len(values)) + (1 if j == 2 else 0))*row["dt_s"]
                curves.append((arm, t, np.asarray(values), arm == "LQR"))
            plots.plot(fig, (68 + 397*j, 98 + 235*i, 310, 164), f"{labels[i]} · {label}",
                       curves, [(0, "0"), (1, "1"), (2.5, "2.5"), (5, "5")], 5., guide)
    fig.append('<text x="600" y="579" text-anchor="middle" font-size="12">Time (s)</text>')
    plots.finish(fig, output)


def torques(rows, output):
    fig = plots.start("Wheel torque decomposition on fixed outward starts",
                      "Green LQR term on the current trajectory · violet requested residual · blue applied torque",
                      1050, 590)
    for i, state in enumerate(STATES):
        for j, arm in enumerate(ARMS):
            row, = [row for a, seed, row in rows[state] if (a, seed) == (arm, 61)]
            controls = row["controls"][:100]
            t = (1+np.arange(len(controls)))*row["dt_s"]
            curves = [(key, t, np.array([c[field] for c in controls]), True)
                      for key, field in (("baseline", "lqr_nm"), ("correction", "residual_nm"), ("applied", "left_nm"))]
            plots.plot(fig, (70+510*j, 95+236*i, 430, 165), f"{state} · {arm}, seed 61 (N·m)",
                       curves, [(0., "0"), (.25, ".25"), (.5, ".5"), (.75, ".75"), (1., "1")], 1., (-8., 0., 8.))
    fig.append('<text x="525" y="572" text-anchor="middle" font-size="12">Time (s), initial second</text>')
    plots.finish(fig, output)


def render(directory, output):
    saved = plots.COLORS
    plots.COLORS = COLORS
    try:
        rows = traces(directory)
        recovery(rows, output / "recovery_trajectories.svg")
        torques(rows, output / "torque_decomposition.svg")
    finally:
        plots.COLORS = saved
