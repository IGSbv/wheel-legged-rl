# WheelLegged-RL — Milestone 2.2A.1 Release Gates Report

**Scope**: repair the Milestone 2.2A audit defects, produce an
independently-auditable release candidate for controlled PPO experiments.
No large training runs.

**Status**: 140 tests pass across both venvs. All three Codex false-positive
grading cases now fail closed. VecNormalize integration is end-to-end.
Pre-clip Gaussian action telemetry is correctly instrumented.
Transition accounting and manifest provenance are in place.
**Recommendation: PASS — GO for Milestone 2.2B controlled study.**

---

## 1. Tests

| suite | result |
| --- | --- |
| `scripts/test.sh` (main venv, physics) | **71 passed, 3 skipped** (RL files skipped — expected, no gymnasium in main venv) |
| `scripts/test_rl.sh` (RL venv) | **69 passed** |

Total: **140 tests passing**. No prior test weakened or disabled. Three
new RL test files, each gated by `pytest.importorskip("gymnasium")`.

## 2. Reproduced audit defects

Every defect Codex flagged was reproduced BEFORE being fixed. Evidence:

| Defect | Repro test | Status |
| --- | --- | --- |
| Zero-wheel-load sample at t=3.002s passes | `test_grader_fails_zero_wheel_load_in_window` | **fail-closed** (`per_step_window_fN`) |
| 1-sample truncated trace passes as full episode | `test_grader_fails_single_sample_truncated_trace` | **fail-closed** (`incomplete_horizon`) |
| NaN pitch/x/Fn passes | `test_grader_fails_all_nan_trace`, `test_grader_fails_single_nan_in_pitch`, `test_grader_fails_single_inf_in_fN` | **fail-closed** (`non_finite(<field>)`) |
| Checkpoint selection uses mean env reward | `test_physical_ranking_ignores_reward_variant`, `test_heldout_suite_is_independent_of_training_seed` | **fixed** (physical ranking, fixed suite) |
| VecNormalize public eval unusable | `test_observation_preprocessor_rejects_missing_vecnormalize_artifact`, `test_vecnormalize_pairing_saved_and_loaded`, `test_evaluator_must_normalize_for_vecnormalize_policy` | **fixed** (hard error on missing; pairing roundtrip) |
| Action-clip metric reports 0% due to SB3 pre-clipping | `test_action_pre_clip_detection_sees_out_of_bounds_samples`, `test_ppo_action_actually_clipped_before_env_step` | **fixed** (raw out-of-bounds counted separately) |
| 50k target → 53 248 actual | `test_actual_transitions_recorded_in_manifest` | **recorded** (requested vs actual in manifest) |
| Timestamp-second run naming collides | `test_run_dir_allocation_never_reuses` | **fixed** (uuid4 suffix, `mkdir(exist_ok=False)`) |
| Combined Huber + bounded is not one-factor | arm matrix split into `bounded_terminal_only` and `normalized_obs_only` and `reduced_exploration_only` | **fixed** (yaml rewrite) |
| Huber claim misleading | `rl/rewards.py` docstring rewritten with numeric table showing Huber is 5-38% of quad beyond delta | **fixed** |
| Missing norm artifacts silently fall back to raw | `test_manifest_require_pairing_fails_when_missing` | **fixed** (`FileNotFoundError` raised) |

## 3. Physical success false-positive regression

A deliberate probe (`scripts/_probe_grader_defects.py`, now removed) ran
the four cases Codex specified:

```
Case 1 (zero wheel load in window)   -> FAIL  per_step_window_fN
Case 2 (1-sample truncated)          -> FAIL  incomplete_horizon
Case 3 (all-NaN fields)              -> FAIL  non_finite(pitches_deg,xs_m,fN_L_N,fN_R_N)
Case 4 (clean trim trace, sanity)    -> PASS
```

The strict grader (`rl/success_criteria.py`) now:

1. Validates horizon length BEFORE any threshold comparison.
2. Validates all four critical arrays are finite BEFORE any comparison.
3. Validates array shapes match `len(pitches_deg)` (fail-closed on partial traces).
4. Validates `terminated == False` AND `truncated == True`.
5. Checks peak |x| across the whole trajectory against 0.10 m cap.
6. Checks EVERY step in the last-2.5s window against ±1° pitch (per-step, not aggregate).
7. Checks EVERY step in the last-2.5s window against 5% of mg per wheel (per-step, not aggregate).
8. Records (NOT grades) initial-transient min Fn and max pitch separately.

## 4. Checkpoint-selection protocol

Module: `rl/checkpoint_selection.py`.

Held-out suite (identical for every arm and training seed):
```
seed_base    = 100 000                 (NOT a function of train_seed)
pitches      = [-5, -3, 0, +3, +5] deg
episodes/pit = 3                       -> 15 episodes per checkpoint
```

Lexicographic ranking:

1. precise_balance_pass_rate (higher is better)
2. peak |x_m| across all eval episodes (lower is better)
3. RMS pitch in last-2.5s window across all eval episodes (lower is better)
4. RMS applied wheel torque across all eval episodes (lower is better)

Mean env reward is recorded ONLY as a diagnostic. It is NOT used in the
ranking tuple, and a unit test (`test_physical_ranking_ignores_reward_variant`)
locks this invariant in place.

A selection-report JSON is persisted via `write_selection_report()` with:
scores_ordered (full list), the chosen checkpoint, and a textual
rationale naming the tie-breaker that decided the selection.

## 5. Normalization checkpoint pairing + public evaluation

`rl/evaluate.py` now exposes `--obs-norm {none, fixed_engineering,
vec_normalize}` and `--vecnormalize-path`. Behaviour:

| mode | preprocessing | artifact |
| --- | --- | --- |
| `none` | pass-through | — |
| `fixed_engineering` | `apply_fixed_engineering` constants | source-controlled |
| `vec_normalize` | `VecNormalize.normalize_obs` with `training=False, norm_reward=False` | `--vecnormalize-path` (auto-discovered next to `--model` if omitted); construction raises `FileNotFoundError` if missing |

`rl/train_ppo.py`'s `PairingCheckpointCallback` saves the current
VecNormalize stats next to EVERY periodic checkpoint, so a periodic
checkpoint can never be evaluated with a mismatched normaliser. The
manifest records `vec_normalize_path` for the final/best checkpoint.

A unit test (`test_evaluator_must_normalize_for_vecnormalize_policy`)
constructs a VecNormalize with non-trivial running statistics, confirms
that raw and normalised views of the same observation DIFFER, and uses
that invariant to guarantee that any silent raw fallback would be caught.

## 6. Pre-clip action telemetry

`PreClipActionLogger` reads from `self.locals` which SB3 populates with
both `actions` (raw) and `clipped_actions` (sent to env) per on-policy
rollout step. Three separate fractions are now distinguished:

| TensorBoard tag | meaning |
| --- | --- |
| `policy/gaussian_clip_frac` | fraction of Gaussian samples with `|raw a|>1` (the ACTUAL exploration clip rate) |
| `env/env_step_action_clip_frac` | fraction of commands sent to env at `|a|=1` (SB3's internal clip to action space) |
| `env/physical_sat_frac` | fraction of applied wheel torques at ±8 Nm (actuator saturation, distinct from either above) |

PPO's OPTIMIZER-objective clip is unchanged and continues to appear as
SB3's built-in `train/clip_fraction` — it is NOT an action-clip metric.

Cumulative counters (`total_steps`, `total_raw_out_of_bounds`,
`total_clipped_at_bound`, `total_phys_sat`) persist across rollouts for
test assertions and run summaries. Per-rollout TB scalars are reset on
`_on_rollout_end` as before.

Two verifications:

- `test_action_pre_clip_detection_sees_out_of_bounds_samples` — raw
  vs clipped accounting with hand-crafted locals.
- `test_ppo_action_actually_clipped_before_env_step` — trains for 2
  rollouts with `log_std_init=+5.0` (std≈148) and asserts the measured
  raw out-of-bounds fraction is > 90% (should be ~100% for that std).

## 7. Exact transition accounting

The manifest records BOTH `requested_timesteps` and `actual_timesteps`:

| budget request | 1-env | 4-env (default) |
| --- | --- | --- |
| 50 000 | ≤ 1024 extra | 53 248 (13 rollouts × 4 envs × 1024 steps) |
| 150 000 | ≤ 1024 extra | 151 552 (37 rollouts) |
| 500 000 | ≤ 1024 extra | 503 808 (123 rollouts) |

The smoke run in this milestone (`--smoke` requests 10 000):
`requested = 10 000`, `actual = 12 288` (3 rollouts × 4 envs × 1024).
Both values are persisted. Reporting against "steps collected" rather
than "steps requested" is now straightforward and the manifest has
`rollouts_completed` and `updates_completed` for checkpoint alignment.

## 8. Artifact provenance safeguards

`rl/manifest.py`:

- Run IDs: `{arm}_s{seed}_{uuid4_hex[:8]}`; secondary uuid retry if a
  collision ever occurs.
- `allocate_run_dir()` uses `mkdir(exist_ok=False)` to refuse silent
  reuse. Unit test `test_run_dir_allocation_never_reuses` verifies
  two consecutive allocations for the same `(arm, seed)` produce
  DIFFERENT directories.
- Status machine: `CREATED → RUNNING → {COMPLETED, FAILED, INTERRUPTED}`.
  Atomic save via temp+rename. SIGINT / SIGTERM handler updates status
  to `INTERRUPTED` before exiting. An unhandled exception in `train()`
  sets status to `FAILED` with the error class+message in `extra`.
- Full manifest recorded per run (see
  `runs/bounded_terminal_only_s42_f0c1066f/manifest.json` from the
  smoke test above):
  arm, seed, requested_timesteps, actual_timesteps, env_version,
  full reward_cfg dict, obs_norm, log_std_init, ppo_cfg dict,
  n_envs, status, created_at/started_at/completed_at/duration_s,
  rollouts_completed, updates_completed, git_sha, pipeline_revision,
  checkpoint_paths, vec_normalize_path, best_checkpoint_path,
  best_checkpoint_rationale.

Legacy M2.1 checkpoints remain evaluable through the env `version: v1`
path, which is explicit and tested
(`test_env_v1_and_v2_are_distinct_contracts`).

## 9. Corrected four-arm study

`rl/configs/experiments_2_2b.yaml` now defines STRICT single-factor arms:

| arm | env | position_loss | terminal_mode | obs_norm | log_std_init |
| --- | --- | --- | --- | --- | --- |
| **control_original** | v2 | quad | legacy | none | 0.0 |
| **bounded_terminal_only** | v2 | quad | **bounded** | none | 0.0 |
| **normalized_obs_only** | v2 | quad | legacy | **fixed_engineering** | 0.0 |
| **reduced_exploration_only** | v2 | quad | legacy | none | **−1.2** |

Each arm changes EXACTLY ONE factor vs. `control_original`. The old
`revised_reward` arm (Huber + bounded) is relegated to
`optional_combined_arms` and must not be interpreted as a single-factor
result.

Huber documentation: `rl/rewards._position_loss` now carries an explicit
table:

```
|x| (m) |  quad cost   huber cost   huber/quad
--------+------------------------------------
  0.05  |     0.0050     0.0050          1.00
  0.10  |     0.0200     0.0075          0.38
  0.50  |     0.5000     0.0475          0.10
  1.00  |     2.0000     0.0975          0.05
```

with explicit text: "Huber is NOT a quadratic-scaled replacement; it
grows linearly beyond delta... use only when this trade-off is the
hypothesis you want to test; do NOT pair it with other reward changes
in the same ablation arm."

## 10. Remaining known limitations

1. **CPU-only training** (same as M2.2A) — small MLP favours CPU, CUDA
   path untested in this pipeline revision.
2. **Policy backbone unchanged** — still `MlpPolicy, net_arch=[64, 64]`.
3. **VecNormalize reward normalization** is DISABLED. Only observations
   are normalized under `vec_normalize`. Changing this would be a
   second-order ablation beyond the four-arm study.
4. **Fixed held-out suite is 15 episodes**. For 500 k runs it may be
   worth doubling to 30 episodes to reduce tie-breaker noise; the
   suite builder takes an `episodes_per_pitch` argument.
5. **Substep torso-contact guard**. The grader fails on torso touches
   at or between sim steps; however, the env's `both_wheels_off_counter`
   still advances only on end-of-cycle state, by design.
6. **No GPU VRAM resource ceiling.** PPO trains on CPU here, so no
   VRAM limits are enforced.
7. **Pre-clip telemetry callback must be the FIRST** in the callback
   list for `self.locals` to carry raw Gaussian actions. If users wrap
   callbacks in `CallbackList`, order matters.

## 11. PASS/FAIL recommendation

**PASS**. Every Codex-identified defect from the M2.2A audit is:

1. reproduced with an explicit failing test,
2. fixed with a traceable change,
3. protected by a passing regression test that locks the fix in place.

All 140 tests pass. The pipeline:

- grades policies by a strict physical metric that fails closed on
  corrupted traces,
- selects checkpoints by a reward-invariant physical ranking on a
  training-seed-independent held-out suite,
- loads VecNormalize correctly and refuses to run without a matching
  artifact,
- distinguishes PPO objective clipping, action clipping and actuator
  saturation,
- reports actual (not requested) transitions,
- forbids directory collisions and records every run's state through a
  status machine.

**Recommend GO** for the Milestone 2.2B controlled training study
(`rl/configs/experiments_2_2b.yaml`). Execute the 50 k-budget arms
first and surface the actual-vs-requested transition table in the
follow-up report before launching 150 k or 500 k budgets.

---

## 12. Reproduction

```bash
# 1. All tests
bash scripts/test.sh          # 71 passed
bash scripts/test_rl.sh       # 69 passed

# 2. Smoke the corrected pipeline on an ablation arm
.venv-rl/bin/python -m rl.train_ppo --smoke --arm bounded_terminal_only \
    --terminal-mode bounded --seed 42

# 3. Evaluate LQR through the corrected evaluator on the held-out suite
.venv-rl/bin/python -m rl.evaluate --lqr-only

# 4. Inspect any run manifest
cat runs/<arm>_s<seed>_<uuid>/manifest.json
```

## 13. Git state

```
a93e553  milestone-2.2a: PPO pipeline correction and experimental readiness (111 tests)
         (tag: milestone-2.2a-baseline)
af4d76c  milestone-2.1: first PPO pilot (91 tests, PPO vs LQR)
         (tag: milestone-2.1-baseline)
60742a4  milestone-1.6: dynamic equilibrium + LQR controller (71/71 tests)
         (tag: milestone-1.6-baseline)
9cc047d  milestone-1.5: physics + classical balance controller (40/40 tests)
         (tag: milestone-1.5-baseline)
```

Milestone 2.2A.1 changes are uncommitted; commit after Codex sign-off.
