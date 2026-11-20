"""Observation-normalization options for the balance env.

Three modes are supported via config, in increasing sophistication:

  "none"                : raw observation passed through unchanged (M2.1 default)
  "fixed_engineering"   : divide each component by a hard-coded engineering
                          scale so each enters the policy at O(1) magnitude.
                          Deterministic, no running statistics.
  "vec_normalize"       : SB3 VecNormalize with norm_obs=True, norm_reward=False.
                          Running statistics ARE updated during training; MUST
                          be frozen (training=False, norm_reward=False) during
                          evaluation, and loaded from the same file as the
                          model checkpoint.

For an apples-to-apples ablation, only ONE mode is active per experiment arm.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Engineering scales for "fixed_engineering" mode (same layout as the env's
# observation space). Chosen so that normal operating ranges roughly span
# [-1, +1] after dividing.
#
# Order:
#   0 pitch (rad)
#   1 pitch_rate (rad/s)
#   2 x (m)
#   3 x_dot (m/s)
#   4 mean wheel vel (rad/s)
#   5 hip err (rad)
#   6 hip vel (rad/s)
#   7 knee err (rad)
#   8 knee vel (rad/s)
#   9 prev action [-1, +1]
FIXED_ENGINEERING_SCALE = np.array([
    0.20,   # pitch   ~ [-11, +11] deg scaled to ~[-1, +1]
    5.0,    # pitch_rate (10 deg at 50 Hz => 8 rad/s; 5 keeps most of it in [-1,+1])
    0.30,   # x (30 cm operating range)
    1.0,    # x_dot
    20.0,   # mean wheel vel (20 rad/s = 2 m/s rolling)
    0.3,    # hip err
    10.0,   # hip vel
    0.3,    # knee err
    10.0,   # knee vel
    1.0,    # prev action (already in [-1, +1])
], dtype=np.float32)


def apply_fixed_engineering(obs: np.ndarray) -> np.ndarray:
    """Scale raw observation by the fixed engineering constants above."""
    return (obs / FIXED_ENGINEERING_SCALE).astype(np.float32)


def normalization_metadata():
    """Return a dict describing the active normalization for provenance
    serialisation in run manifests."""
    return {
        "fixed_engineering_scale": FIXED_ENGINEERING_SCALE.tolist(),
    }
