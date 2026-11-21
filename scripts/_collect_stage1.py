"""Regenerate a versioned summary from the historical Stage 1 artifacts."""
from __future__ import annotations
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SUMMARY = REPO / "runs" / "experiment_20261121_130159_a86bb18a" / "summary.json"

def checkpoint_scores(run_dir: Path, manifest: dict, selection: dict) -> tuple[dict, dict]:
    """Return the selected and final scores using artifact identity."""
    scores = {Path(entry["checkpoint_path"]).resolve(): entry
              for entry in selection["scores_ordered"]}
    final = (run_dir / "model_final.zip").resolve(strict=True)
    metadata = json.loads(final.with_suffix(".zip.meta.json").read_text())
    if (metadata["collected_transitions"] != manifest["actual_timesteps"]
            or metadata["completed_optimizer_updates"] != manifest["updates_completed"]):
        raise ValueError(f"Final checkpoint does not match completed budget for {run_dir}")
    return scores[Path(selection["selected"]).resolve()], scores[final]


def _load_selection_report(run_dir: Path) -> dict:
    p = run_dir / "selection_report.json"
    if not p.exists(): return {}
    return json.loads(p.read_text())


def _load_manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text())


def _best_metadata(run_dir: Path) -> dict | None:
    best = run_dir / "best" / "model.zip"
    meta = best.with_suffix(".zip.meta.json")
    if meta.exists():
        return json.loads(meta.read_text())
    return None


def _training_log_metrics(log_path: Path) -> dict:
    """Extract the LAST SB3 dump table: fps, iterations, ep_rew_mean,
    ep_len_mean, explained_variance, approx_kl, clip_fraction, value_loss,
    policy_gradient_loss, entropy_loss, std, our custom metrics."""
    if not log_path.exists():
        return {}
    text = log_path.read_text()
    metrics = {}
    def _grab(key, pat):
        m = list(re.finditer(pat, text))
        if m:
            metrics[key] = float(m[-1].group(1))
    _grab("fps",                     r"fps\s*\|\s*([-+e\d\.]+)")
    _grab("ep_rew_mean",             r"ep_rew_mean\s*\|\s*([-+e\d\.]+)")
    _grab("ep_len_mean",             r"ep_len_mean\s*\|\s*([-+e\d\.]+)")
    _grab("explained_variance",      r"explained_variance\s*\|\s*([-+e\d\.]+)")
    _grab("approx_kl",               r"approx_kl\s*\|\s*([-+e\d\.]+)")
    _grab("clip_fraction",           r"clip_fraction\s*\|\s*([-+e\d\.]+)")
    _grab("value_loss",              r"value_loss\s*\|\s*([-+e\d\.]+)")
    _grab("policy_gradient_loss",    r"policy_gradient_loss\s*\|\s*([-+e\d\.]+)")
    _grab("entropy_loss",            r"entropy_loss\s*\|\s*([-+e\d\.]+)")
    _grab("std",                     r"\|\s*std\s*\|\s*([-+e\d\.]+)")
    _grab("gaussian_clip_frac",      r"gaussian_clip_frac\s*\|\s*([-+e\d\.]+)")
    _grab("env_step_action_clip_frac", r"env_step_action_clip_frac\s*\|\s*([-+e\d\.]+)")
    _grab("physical_sat_frac",       r"physical_sat_frac\s*\|\s*([-+e\d\.]+)")
    _grab("log_std_mean",            r"log_std_mean\s*\|\s*([-+e\d\.]+)")
    return metrics


def main(out: Path):
    # Build main results table
    runner = json.loads(SUMMARY.read_text())
    results = []
    for row in runner["results"]:
        arm = row["job"]["arm"]; seed = row["job"]["seed"]
        log_path = REPO / row["log_path"]
        rd = Path(re.search(r"\[train_ppo\] run_dir = (.+)", log_path.read_text())[1])
        mf = _load_manifest(rd)
        sel = _load_selection_report(rd)
        best_md = _best_metadata(rd)
        log_path = REPO / row["log_path"]
        train_metrics = _training_log_metrics(log_path)

        scores_ordered = sel["scores_ordered"]
        best_entry, final_entry = checkpoint_scores(rd, mf, sel)

        results.append({
            "arm": arm, "seed": seed, "run_dir": rd.name,
            "wall_s": row["wall_seconds"],
            "requested_timesteps": mf.get("requested_timesteps"),
            "actual_timesteps":    mf.get("actual_timesteps"),
            "updates_completed":   mf.get("updates_completed"),
            "rollouts_completed":  mf.get("rollouts_completed"),
            "status":              mf.get("status"),
            "best_checkpoint":     Path(sel["selected"]).name if sel.get("selected") else None,
            "best_pass_rate":      best_entry.get("pass_rate") if best_entry else None,
            "best_peak_x_m":       best_entry.get("peak_x_m") if best_entry else None,
            "best_rms_pitch_deg":  best_entry.get("rms_pitch_window_deg") if best_entry else None,
            "best_rms_tau_Nm":     best_entry.get("rms_wheel_tau_Nm") if best_entry else None,
            "final_checkpoint": "model_final.zip",
            "final_pass_rate":     final_entry.get("pass_rate") if final_entry else None,
            "final_peak_x_m":      final_entry.get("peak_x_m") if final_entry else None,
            "final_rms_pitch_deg": final_entry.get("rms_pitch_window_deg") if final_entry else None,
            "final_rms_tau_Nm":    final_entry.get("rms_wheel_tau_Nm") if final_entry else None,
            "n_candidates":        len(scores_ordered),
            "n_eligible":          sum(1 for s in scores_ordered if not s.get("rejection_reason")),
            "selected_updates":    (best_md or {}).get("completed_optimizer_updates"),
            "selected_transitions":(best_md or {}).get("collected_transitions"),
            "selection_rationale": sel.get("rationale", "")[:180],
            "effective_config_hash": mf.get("extra", {}).get("effective_config_hash", "")[:12],
            "heldout_fingerprint": mf.get("extra", {}).get("heldout_suite_fingerprint", "")[:12],
            "source_hash":         (mf.get("extra", {}).get("provenance", {}) or {}).get("source_hash", "")[:12],
            "git_sha":             (mf.get("extra", {}).get("provenance", {}) or {}).get("git_sha", "")[:12],
            "git_dirty":           (mf.get("extra", {}).get("provenance", {}) or {}).get("git_dirty"),
            # Training diagnostics
            "train_fps":           train_metrics.get("fps"),
            "ep_rew_mean":         train_metrics.get("ep_rew_mean"),
            "ep_len_mean":         train_metrics.get("ep_len_mean"),
            "explained_variance":  train_metrics.get("explained_variance"),
            "approx_kl":           train_metrics.get("approx_kl"),
            "clip_fraction":       train_metrics.get("clip_fraction"),
            "value_loss":          train_metrics.get("value_loss"),
            "policy_gradient_loss":train_metrics.get("policy_gradient_loss"),
            "entropy_loss":        train_metrics.get("entropy_loss"),
            "std_final":           train_metrics.get("std"),
            "gaussian_clip_frac":  train_metrics.get("gaussian_clip_frac"),
            "env_step_action_clip_frac": train_metrics.get("env_step_action_clip_frac"),
            "physical_sat_frac":   train_metrics.get("physical_sat_frac"),
            "log_std_mean_final":  train_metrics.get("log_std_mean"),
        })

    # Dump as JSON
    with out.open("x") as file:
        json.dump(results, file, indent=2, default=str)
    print(f"wrote {out} ({len(results)} rows)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO / "runs" / "stage1_collected_v2.json")
    main(parser.parse_args().out)
