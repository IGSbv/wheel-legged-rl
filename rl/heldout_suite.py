"""Versioned held-out evaluation suite (Milestone 2.2A.2).

Five pitch angles times three physically-distinct variants gives 15
reset states. Each state is deterministic, independent of training seed,
and verifiable (the (pitch, pitch_rate, x_offset) triplet maps to a
unique mujoco (qpos, qvel) after rotate-about-axle initialisation and
the small post-reset adjustments listed below).

Historical "v1" suite (5 states, one per pitch) is kept so a prior
checkpoint can still be evaluated on its original benchmark; v2 is the
new 15-state suite used for all Milestone 2.2B comparisons.

Each state is pinned by:
    HELDOUT_SUITE_V2_FINGERPRINT   - a SHA-1 of the state table; the
                                     evaluator records this string so a
                                     silent change to the table would
                                     show up as a different fingerprint
                                     in any new selection report.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from typing import List, Tuple


# -------- v1 (legacy) --------
# One state per pitch; used by the Milestone 2.1/2.2A evaluator.
HELDOUT_V1_SEED_BASE = 100_000
HELDOUT_V1_PITCHES_DEG = (-5.0, -3.0, 0.0, +3.0, +5.0)


def heldout_v1_states() -> List[Tuple[float, int]]:
    """Return the 5-state legacy suite: (init_pitch_deg, seed) pairs."""
    return [(p, HELDOUT_V1_SEED_BASE + 100 * i) for i, p in enumerate(HELDOUT_V1_PITCHES_DEG)]


def heldout_v1_as_states() -> Tuple["HeldoutState", ...]:
    """Adapter: expose the 5-state v1 legacy suite as HeldoutState objects
    so it can be fed to the same ``run_heldout_episode`` helper the v2
    pipeline uses. Variant names are 'legacy_pitchXXX'. The field
    ``init_pitch_rate_rad_s`` and ``init_x_offset_m`` are 0 (v1 behaviour)."""
    return tuple(
        HeldoutState(
            name=f"legacy_pitch{p:+.0f}",
            init_pitch_deg=p,
            init_pitch_rate_rad_s=0.0,
            init_x_offset_m=0.0,
            seed=HELDOUT_V1_SEED_BASE + 100 * i,
        )
        for i, p in enumerate(HELDOUT_V1_PITCHES_DEG)
    )


# -------- v2 (M2.2A.2 default) --------
@dataclass(frozen=True)
class HeldoutState:
    """Physically-distinct variant of a reset state. init_pitch_deg selects
    the pitch component; variants differ by (pitch_rate_rad_s, x_offset_m)
    and/or seed. All values are small and preserve wheel-ground contact
    for the pitch range used."""
    name: str
    init_pitch_deg: float
    init_pitch_rate_rad_s: float
    init_x_offset_m: float
    seed: int


# 15 states: 5 pitches x 3 variants.
# Variant a : baseline (zero rate, zero x offset, seed A)
# Variant b : small nonzero pitch rate (+0.1 rad/s), seed B
# Variant c : small x offset (+0.005 m, within drift cap of 0.10 m), seed C
HELDOUT_V2_STATES: Tuple[HeldoutState, ...] = tuple(
    state
    for p_i, pitch in enumerate((-5.0, -3.0, 0.0, +3.0, +5.0))
    for state in (
        HeldoutState(f"pitch{pitch:+.0f}_a", pitch, 0.0,   0.000, 100_000 + 10_000 * p_i + 0),
        HeldoutState(f"pitch{pitch:+.0f}_b", pitch, +0.1, 0.000, 100_000 + 10_000 * p_i + 1),
        HeldoutState(f"pitch{pitch:+.0f}_c", pitch, 0.0,  +0.005, 100_000 + 10_000 * p_i + 2),
    )
)


def _table_bytes() -> bytes:
    return json.dumps([asdict(s) for s in HELDOUT_V2_STATES], sort_keys=True).encode()


HELDOUT_SUITE_V2_FINGERPRINT = hashlib.sha1(_table_bytes()).hexdigest()


def heldout_v2_states() -> Tuple[HeldoutState, ...]:
    return HELDOUT_V2_STATES


def validate_states_are_distinct() -> None:
    """Internal invariant check. Called at import-time via tests."""
    seen_keys = set()
    for s in HELDOUT_V2_STATES:
        key = (round(s.init_pitch_deg, 6),
               round(s.init_pitch_rate_rad_s, 6),
               round(s.init_x_offset_m, 6),
               s.seed)
        if key in seen_keys:
            raise ValueError(f"duplicate held-out state: {s}")
        seen_keys.add(key)
    if len(seen_keys) != 15:
        raise ValueError(f"expected 15 distinct states, got {len(seen_keys)}")


validate_states_are_distinct()   # trips on import if someone edits the table
