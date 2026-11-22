"""Plot per-update optimizer diagnostics and measured reward components."""

import numpy as np

from docs.stage4 import plots
from rl.stage7 import ACTUAL, ARMS

OPTIMIZER=(
    ("rollout/ep_rew_mean","Rolling episode return"),
    ("train/approx_kl","Approximate KL"),
    ("train/clip_fraction","PPO clipping fraction"),
    ("train/explained_variance","Critic explained variance"),
    ("train/value_loss","Value loss"),
    ("policy/gaussian_clip_frac","Gaussian action clipping"),
)
REWARD=(
    ("reward/position_mean","Position reward"),
    ("reward/pitch_mean","Pitch reward"),
    ("reward/action_mean","Combined effort reward"),
    ("reward/action_osc_mean","Combined slew reward"),
    ("reward/opposition_mean","Applied opposition reward"),
    ("residual/shadow_penalty_mean","Shadow opposition cost"),
)


def figure(runs, panels, title, target):
    fig=plots.start(title,"Blue original · rust regularized · thin seed traces, bold arm means",1200,490)
    for i,(key,label) in enumerate(panels):
        curves=[]
        for arm in ARMS:
            traces=np.asarray([r["optimizer"][key] for r in runs if r["manifest"]["arm"]==arm])
            if traces.shape!=(3,13,2) or not np.isfinite(traces).all():
                raise ValueError(f"Missing update diagnostics {key}/{arm}")
            t=traces[0,:,0]
            if not np.all(traces[:,:,0]==t) or t[-1]!=ACTUAL:
                raise ValueError(f"Update time base changed: {key}")
            curves.extend((arm,t,values,False) for values in traces[:,:,1])
            curves.append((arm,t,traces[:,:,1].mean(axis=0),True))
        plots.plot(fig,(68+398*(i%3),90+183*(i//3),310,128),label,curves,
                   [(0,"0"),(16384,"16.4k"),(32768,"32.8k"),(ACTUAL,"53.2k")],ACTUAL)
    fig.append('<text x="600" y="465" text-anchor="middle" font-size="12">Collected transitions</text>')
    plots.finish(fig,target)


def render(runs, target):
    previous=plots.COLORS
    plots.COLORS=dict(zip(ARMS,("#245890","#a84229")))
    try:
        figure(runs,OPTIMIZER,"Stage 7 optimizer and rollout diagnostics",target/"optimizer.svg")
        figure(runs,REWARD,"Stage 7 reward components",target/"reward_components.svg")
    finally:
        plots.COLORS=previous


def selection_figure(runs, target):
    from pathlib import Path

    from scripts.run_stage4 import read

    curves = []
    updates = np.array([2, 4, 6, 8, 10, 12, 13])
    for arm in ARMS:
        traces = []
        for r in runs:
            manifest = r["manifest"]
            if manifest["arm"] != arm:
                continue
            ranking = read(Path(manifest["run_dir"])/"selection_report.json")["scores_ordered"]
            scores = {Path(row["checkpoint_path"]).stem: row for row in ranking}
            counts = np.array([15*scores[f"post_update_{i:05d}"]["pass_rate"] for i in updates])
            if any(abs(counts-counts.round()) > 1e-9):
                raise ValueError("Invalid physical selection rate")
            curves.append((arm, updates, counts, False))
            traces.append(counts)
        curves.append((arm, updates, np.mean(traces, axis=0), True))
    fig = plots.start("Physical checkpoint selection",
                      "15 historical states · blue original · rust regularized · thin seed traces, bold means",
                      790, 375)
    plots.plot(fig, (78, 94, 650, 218), "Strict passes",
               curves, [(int(i), str(i)) for i in updates], 13, guides=(0, 15))
    fig.append('<text x="400" y="359" text-anchor="middle" font-size="12">PPO updates completed</text>')
    plots.finish(fig,target/"selection.svg")


def recovery_figure(runs, evidence, target):
    import gzip
    import json

    examples = {"moderate_35": "−67 mm · −0.140 m/s · +2.4°",
                "stress_75": "−91 mm · −0.318 m/s · +5.1°"}
    files = [("LQR", None, "LQR")] + [
        (r["manifest"]["arm"], r["manifest"]["seed"],
         f'{r["manifest"]["arm"]}_s{r["manifest"]["seed"]}') for r in runs
    ]
    paired_examples = {key: [] for key in examples}
    for arm, seed, filename in files:
        with gzip.open(evidence/f"{filename}_traces.jsonl.gz", "rt") as stream:
            for line in stream:
                trace = json.loads(line)
                if trace["state"] in examples:
                    paired_examples[trace["state"]].append((arm, seed, trace))
    fig = plots.start("Two confirmation starts moving outward",
                      "Green LQR · blue original · rust regularized · torque component colors labelled below",
                      1080, 871)
    ticks = [(s, str(s)) for s in range(6)]
    for column, (name, title) in enumerate(examples.items()):
        rows = paired_examples[name]
        if len(rows) != 7:
            raise ValueError(f"Missing traces for {name}")
        x = 61+529*column
        fig.append(f'<text x="{x}" y="73" font-size="14" font-weight="bold">{title}</text>')
        panels = (("x_m", "Signed position (mm)", 1000, (-100, 100)),
                  ("vx_m_s", "Longitudinal velocity (m/s)", 1, (0,)))
        for i, (field, label, scale, guides) in enumerate(panels):
            curves = [(arm, np.arange(len(tr[field]))*tr["dt_s"], scale*np.array(tr[field]), arm == "LQR")
                      for arm, _, tr in rows]
            plots.plot(fig, (x, 114+177*i, 465, 130), label, curves, ticks, 5, guides=guides)
        for i, (arm, label) in enumerate(zip(ARMS, ("Original", "Regularized"), strict=True)):
            trace, = [tr for method, seed, tr in rows if method == arm and seed == 64]
            controls = trace["controls"]
            t = np.arange(len(controls))*trace["dt_s"]
            terms = (("base", "lqr_nm"), ("residual", "residual_nm"), ("applied", "left_nm"))
            curves = [(key, t, np.array([c[field] for c in controls]), True) for key, field in terms]
            plots.plot(fig, (x, 468+177*i, 465, 130), f"{label} seed 64 · torque (N·m)",
                       curves, ticks, 5, guides=(-8, 8))
    fig.append('<text x="540" y="810" text-anchor="middle" font-size="12">Time (s)</text>')
    fig.append('<text x="540" y="836" text-anchor="middle" font-size="12">'
               '<tspan fill="#28714e">LQR demand</tspan> · '
               '<tspan fill="#8a3b83">requested residual</tspan> · '
               '<tspan fill="#303742">applied torque</tspan></text>')
    plots.finish(fig,target/"recovery_trace.svg")


def render_physical(runs, evidence, target):
    previous=plots.COLORS
    plots.COLORS={**dict(zip(ARMS,("#245890","#a84229"))), "LQR":"#28714e",
                  "base":"#28714e", "residual":"#8a3b83", "applied":"#303742"}
    try:
        selection_figure(runs,target)
        recovery_figure(runs,evidence,target)
    finally:
        plots.COLORS=previous
