"""Physical checkpoint selection for Milestone 2.2A.1.

A CheckpointSelector grades each candidate checkpoint on a FIXED held-out
evaluation suite that is INDEPENDENT of training seed, then selects the
best one by a predeclared lexicographic ranking:

    1.  highest precise-balance pass rate           (higher is better)
    2.  lowest peak |x|  across ALL eval episodes   (lower  is better)
    3.  lowest RMS pitch in regulation window       (lower  is better)
    4.  lowest RMS applied wheel torque             (lower  is better)

Tie-breakers (2-4) are applied ONLY among checkpoints with the same pass
rate.  This insulates the selection from the reward formulation and makes
original-vs-revised-reward comparisons sound.

The held-out evaluation suite is a cross-product of:
    initial_pitches = [-5, -3, 0, +3, +5] deg
    episodes_per_pitch = 3
    seeds = HELDOUT_EVAL_SEED_BASE + k

All experiments must use the SAME HELDOUT_EVAL_SEED_BASE (default 100000).
This is fixed in code and MUST not be a function of training seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import json
import numpy as np


HELDOUT_EVAL_SEED_BASE = 100_000
HELDOUT_INIT_PITCHES_DEG = (-5.0, -3.0, 0.0, +3.0, +5.0)
HELDOUT_EPISODES_PER_PITCH = 3


@dataclass
class CheckpointScore:
    checkpoint_path: str
    pass_rate: float                      # [0, 1]
    peak_x_m: float                       # max over all eval episodes
    rms_pitch_window_deg: float           # RMS in regulation window across episodes
    rms_wheel_tau_Nm: float               # RMS wheel torque across episodes
    mean_training_env_reward: float       # DIAGNOSTIC ONLY - not used in ranking
    mean_eval_env_reward: float           # DIAGNOSTIC ONLY - not used in ranking
    n_eval_episodes: int
    rejection_reason: Optional[str] = None  # non-None => INELIGIBLE

    def ranking_tuple(self) -> Tuple[float, float, float, float]:
        """Return a tuple ordered such that min() picks the best."""
        # Primary: HIGHER pass_rate => rank earlier => negate
        return (-self.pass_rate, self.peak_x_m,
                self.rms_pitch_window_deg, self.rms_wheel_tau_Nm)


@dataclass
class SelectionProvenance:
    heldout_seed_base: int = HELDOUT_EVAL_SEED_BASE
    init_pitches_deg: Tuple[float, ...] = HELDOUT_INIT_PITCHES_DEG
    episodes_per_pitch: int = HELDOUT_EPISODES_PER_PITCH
    ranking_tie_breakers: Tuple[str, ...] = (
        "pass_rate(desc)", "peak_x_m(asc)", "rms_pitch_window_deg(asc)", "rms_wheel_tau_Nm(asc)",
    )


def heldout_initial_conditions() -> List[Tuple[float, int]]:
    """Return the fixed (init_pitch_deg, seed) list used by every selection."""
    out = []
    for p_i, p_deg in enumerate(HELDOUT_INIT_PITCHES_DEG):
        for k in range(HELDOUT_EPISODES_PER_PITCH):
            seed = HELDOUT_EVAL_SEED_BASE + 100 * p_i + k
            out.append((p_deg, seed))
    return out


def _demote_non_finite(scores: List[CheckpointScore]) -> List[CheckpointScore]:
    """Mark any candidate with a non-finite ranking value as ineligible.
    This is a defence-in-depth check: the scorer already rejects these, but
    a direct caller of rank_checkpoints must not silently accept NaN-ranked
    candidates."""
    import math
    out = []
    for s in scores:
        if s.rejection_reason is None:
            vals = (s.pass_rate, s.peak_x_m, s.rms_pitch_window_deg, s.rms_wheel_tau_Nm)
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
                s = CheckpointScore(
                    checkpoint_path=s.checkpoint_path,
                    pass_rate=s.pass_rate, peak_x_m=s.peak_x_m,
                    rms_pitch_window_deg=s.rms_pitch_window_deg,
                    rms_wheel_tau_Nm=s.rms_wheel_tau_Nm,
                    mean_training_env_reward=s.mean_training_env_reward,
                    mean_eval_env_reward=s.mean_eval_env_reward,
                    n_eval_episodes=s.n_eval_episodes,
                    rejection_reason=f"non_finite_ranking_metric({vals})",
                )
        out.append(s)
    return out


def rank_checkpoints(scores: List[CheckpointScore]) -> List[CheckpointScore]:
    """Return scores sorted best-first. Ineligible checkpoints go last.

    Milestone 2.2A.3: any candidate with a non-finite metric is demoted to
    ineligible before sorting, so it cannot be selected as best."""
    scores = _demote_non_finite(scores)
    eligible = [s for s in scores if s.rejection_reason is None]
    ineligible = [s for s in scores if s.rejection_reason is not None]
    eligible_sorted = sorted(eligible, key=lambda s: s.ranking_tuple())
    return eligible_sorted + ineligible


def select_best_checkpoint(scores: List[CheckpointScore]) -> Tuple[Optional[CheckpointScore], str]:
    """Return (best_score, rationale_str). If none eligible, (None, reason)."""
    ranked = rank_checkpoints(scores)
    eligible = [s for s in ranked if s.rejection_reason is None]
    if not eligible:
        return None, "no eligible checkpoints"
    best = eligible[0]
    rationale = (
        f"selected {Path(best.checkpoint_path).name} by physical ranking: "
        f"pass_rate={best.pass_rate*100:.1f}%, "
        f"peak_x={best.peak_x_m*1000:.1f}mm, "
        f"rms_pitch={best.rms_pitch_window_deg:.3f}deg, "
        f"rms_tau={best.rms_wheel_tau_Nm:.3f}Nm"
    )
    if len(eligible) > 1:
        runner = eligible[1]
        rationale += (f"; runner-up: {Path(runner.checkpoint_path).name} "
                      f"(pass_rate={runner.pass_rate*100:.1f}%, "
                      f"peak_x={runner.peak_x_m*1000:.1f}mm)")
    return best, rationale


def write_selection_report(out_path: Path, scores: List[CheckpointScore],
                           best: Optional[CheckpointScore], rationale: str):
    """Persist the selection table and rationale for later audit."""
    payload = {
        "heldout_suite": {
            "seed_base": HELDOUT_EVAL_SEED_BASE,
            "init_pitches_deg": list(HELDOUT_INIT_PITCHES_DEG),
            "episodes_per_pitch": HELDOUT_EPISODES_PER_PITCH,
        },
        "ranking_tie_breakers": [
            "pass_rate(desc)", "peak_x_m(asc)",
            "rms_pitch_window_deg(asc)", "rms_wheel_tau_Nm(asc)",
        ],
        "scores_ordered": [
            {
                "checkpoint_path": s.checkpoint_path,
                "pass_rate": s.pass_rate,
                "peak_x_m": s.peak_x_m,
                "rms_pitch_window_deg": s.rms_pitch_window_deg,
                "rms_wheel_tau_Nm": s.rms_wheel_tau_Nm,
                "mean_training_env_reward": s.mean_training_env_reward,
                "mean_eval_env_reward": s.mean_eval_env_reward,
                "n_eval_episodes": s.n_eval_episodes,
                "rejection_reason": s.rejection_reason,
                "ranking_tuple": list(s.ranking_tuple()),
            }
            for s in rank_checkpoints(scores)
        ],
        "selected": best.checkpoint_path if best else None,
        "rationale": rationale,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
