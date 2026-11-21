"""Pull per-arm ep_rew_mean and ep_len_mean trajectories from TB."""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from pathlib import Path
from collections import defaultdict
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REPO = Path("/home/sbv/projects/wheel-legged-rl")
coll = json.loads((REPO / "runs" / "stage1_collected.json").read_text())

by_arm = defaultdict(list)
for r in coll:
    if not r.get("run_dir"): continue
    tb_dir = REPO / "runs" / r["run_dir"] / "tensorboard" / "PPO_1"
    if not tb_dir.exists(): continue
    ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
    try:
        ea.Reload()
    except Exception as e:
        print(f"skip {tb_dir}: {e}")
        continue
    def _series(tag):
        try:
            return [(e.step, e.value) for e in ea.Scalars(tag)]
        except KeyError:
            return []
    data = {
        "arm": r["arm"], "seed": r["seed"], "run_dir": r["run_dir"],
        "ep_rew_mean": _series("rollout/ep_rew_mean"),
        "ep_len_mean": _series("rollout/ep_len_mean"),
        "std_mean":    _series("policy/std_mean"),
        "gaussian_clip_frac": _series("policy/gaussian_clip_frac"),
        "physical_sat_frac": _series("env/physical_sat_frac"),
        "position_cost_mean": _series("reward/position_mean"),
        "pitch_cost_mean":    _series("reward/pitch_mean"),
    }
    by_arm[r["arm"]].append(data)

(REPO / "runs" / "stage1_trajectories.json").write_text(
    json.dumps(by_arm, indent=2, default=str))

# Print final-iteration metrics per run
print(f"{'arm':30s} {'seed':>4s} {'ep_len_final':>12s} {'ep_rew_final':>12s} "
      f"{'std_final':>9s} {'gauss_clip':>10s} {'pitch_cost':>10s} {'pos_cost':>10s}")
for arm, runs in by_arm.items():
    for d in runs:
        def _last(s): return s[-1][1] if s else None
        print(f"{arm:30s} {d['seed']:>4d} "
              f"{_last(d['ep_len_mean']):>12.2f} "
              f"{_last(d['ep_rew_mean']):>12.2f} "
              f"{_last(d['std_mean']):>9.4f} "
              f"{_last(d['gaussian_clip_frac'])*100:>9.2f}% "
              f"{_last(d['pitch_cost_mean']):>10.4f} "
              f"{_last(d['position_cost_mean']):>10.4f}")

# Initial vs final (did episode length rise?)
print("\nInitial vs final ep_len_mean (did survival improve?):")
print(f"{'arm':30s} {'seed':>4s} {'init':>7s} {'final':>7s} {'delta':>7s}")
for arm, runs in by_arm.items():
    for d in runs:
        if d["ep_len_mean"]:
            init = d["ep_len_mean"][0][1]; final = d["ep_len_mean"][-1][1]
            print(f"{arm:30s} {d['seed']:>4d} {init:>7.1f} {final:>7.1f} {final-init:+7.1f}")
