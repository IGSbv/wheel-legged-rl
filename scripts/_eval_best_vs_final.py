"""For each Stage 1 run, extract best and final checkpoint scores from the
selection_report (which already evaluated all candidates on the fixed 15-state
suite). This saves ~10 minutes of redundant evaluation."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path
import numpy as np

REPO = Path("/home/sbv/projects/wheel-legged-rl")
coll = json.loads((REPO / "runs" / "stage1_collected.json").read_text())

rows = []
for r in coll:
    if not r.get("run_dir"): continue
    rd = REPO / "runs" / r["run_dir"]
    sel = json.loads((rd / "selection_report.json").read_text())
    scores = sel["scores_ordered"]
    # Final checkpoint by update number in filename
    scores_by_update = []
    for s in scores:
        name = Path(s["checkpoint_path"]).name
        # name is "post_update_00001.zip" or "model_final.zip"
        if name == "model_final.zip":
            u = -1
        else:
            try:
                u = int(name.replace("post_update_","").replace(".zip",""))
            except ValueError:
                u = -2
        scores_by_update.append((u, s))
    final_u, final_score = max(scores_by_update, key=lambda t: t[0])
    best = next((s for s in scores if s["checkpoint_path"] == sel["selected"]), None)

    rows.append({
        "arm": r["arm"], "seed": r["seed"],
        "best_name":   Path(best["checkpoint_path"]).name if best else None,
        "best_update": None if best is None else int(Path(best["checkpoint_path"]).name
                                                     .replace("post_update_","")
                                                     .replace(".zip",""))
                        if "post_update_" in Path(best["checkpoint_path"]).name else -1,
        "best_pass_rate":  best["pass_rate"] if best else 0.0,
        "best_peak_x_m":   best["peak_x_m"]  if best else float("inf"),
        "best_rms_pitch":  best["rms_pitch_window_deg"] if best else float("inf"),
        "best_rms_tau":    best["rms_wheel_tau_Nm"]    if best else float("inf"),
        "final_name": Path(final_score["checkpoint_path"]).name,
        "final_update": final_u,
        "final_pass_rate":  final_score["pass_rate"],
        "final_peak_x_m":   final_score["peak_x_m"],
        "final_rms_pitch":  final_score["rms_pitch_window_deg"],
        "final_rms_tau":    final_score["rms_wheel_tau_Nm"],
    })

(REPO / "runs" / "stage1_best_vs_final.json").write_text(
    json.dumps(rows, indent=2, default=str))

print("Per-run best vs final:")
print(f"{'arm':30s} {'seed':>4s} {'best_upd':>8s} {'best_pass':>9s} {'best_x_mm':>9s} {'best_p_deg':>10s} "
      f"{'fin_upd':>7s} {'fin_pass':>8s} {'fin_x_mm':>8s} {'fin_p_deg':>9s}")
for r in rows:
    print(f"{r['arm']:30s} {r['seed']:>4d} "
          f"{r['best_update']:>8d} {r['best_pass_rate']*100:>8.1f}% {r['best_peak_x_m']*1000:>9.1f} {r['best_rms_pitch']:>10.3f} "
          f"{r['final_update']:>7d} {r['final_pass_rate']*100:>7.1f}% {r['final_peak_x_m']*1000:>8.1f} {r['final_rms_pitch']:>9.3f}")

# Aggregate
print("\nBest vs final aggregate (mean ± std across 3 seeds):")
from collections import defaultdict
by = defaultdict(list)
for r in rows: by[r["arm"]].append(r)
print(f"{'arm':30s} {'best_pass':>14s} {'final_pass':>14s} {'best_x_mm':>14s} {'final_x_mm':>14s}")
for arm, lst in by.items():
    def _agg(key, mult=1):
        v = [r[key]*mult for r in lst]
        return f"{np.mean(v):6.2f}±{np.std(v):5.2f}"
    print(f"{arm:30s} {_agg('best_pass_rate', 100):>14s} {_agg('final_pass_rate', 100):>14s} "
          f"{_agg('best_peak_x_m', 1000):>14s} {_agg('final_peak_x_m', 1000):>14s}")
