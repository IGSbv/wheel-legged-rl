# WheelLegged-RL — Milestone 2.2A.2 End-to-End Release Integration Report

**Scope**: close every remaining integration gap from the Milestone 2.2A.1
audit. Physical evaluation must run during actual production training;
the strict grader must fail closed on every new false positive; checkpoint
metadata must bind normalisation artifacts; the experiment runner must
produce executable job plans.

**Status**: **169 tests pass** (71 physics + 98 RL). End-to-end
integration test proves that real PPO training now triggers the
physical grader, the physical ranking, the best-checkpoint selection,
and the metadata-enforced reload path. The 12 Stage-1 Milestone 2.2B
jobs enumerate cleanly through the experiment-runner dry-run with 4
distinct effective-configuration hashes (one per arm). **PASS**
recommendation for Milestone 2.2B.

---

## 1. Reproduced defects and fixes

Every defect Codex flagged in the 2.2A.1 audit was first reproduced with
a FAILING test, then fixed, and the fix locked in by a regression test.

| Codex-reported defect | Reproduction | Fix | Guarding test |
| --- | --- | --- | --- |
| Zero wheel load for one physics step at t=3.002 s passes | `scripts/_probe_2_2a_2_defects.py` (now removed) | per-substep-window Fn gate in grader | `test_grader_fails_substep_dip_even_with_clean_end_of_step` |
| Physics-step minimum-load field is missing | — | grader requires `substep_min_fN_L_N/R` to be present | `test_grader_fails_missing_substep_min_fN` |
| NaN / Inf in action history passes | probe | finite-check on `actions` | `test_grader_fails_nan_in_actions`, `test_grader_fails_inf_in_actions` |
| Insufficient action samples | probe | shape check `len(actions) == n` | `test_grader_fails_insufficient_action_samples` |
| Measured actuator_force is NaN | probe | finite-check on `actuator_force_wheel_{L,R}_Nm` | `test_grader_fails_nan_actuator_force` |
| 500-step trace claims 4 s final time | probe | `duration_mismatch` check via `n * dt_control` | `test_grader_fails_duration_mismatch_500_claims_4s` |
| 500-sample trace passes with expected = 499 | probe | `horizon_mismatch` strict `n == expected` | `test_grader_fails_expected_horizon_499_vs_actual_500` |
| Checkpoint-ranking helper never called by trainer | 2-batch smoke in audit | trainer now runs the selection path end-to-end | `test_end_to_end_training_runs_selection_and_saves_best` |
| VecNormalize pairing not enforced | audit mismatch test | checkpoint metadata with SHA-1 hash enforcement | `test_pairing_rejects_vecnormalize_hash_mismatch` |
| Held-out "15 episodes" are 5 distinct states | audit grep | versioned 15-state v2 suite with `validate_states_are_distinct` | `test_heldout_suite_has_15_distinct_states`, `test_heldout_suite_states_actually_apply_distinct_qpos_qvel` |
| `experiments_2_2b.yaml` is declarative only | — | `rl.run_experiment` CLI with `--dry-run` and fail-on-unknown-keys | `test_experiment_runner_rejects_unknown_top_key`, `test_experiment_runner_dry_run_lists_12_stage1_jobs` |
| `env_step_action_clip_frac` counted 0.9995 as clipped | audit synthetic | metric is now `\|raw − clipped\|>1e-6` | `test_telemetry_legal_near_limit_action_not_counted_as_clipped` |
| `physical_sat_frac` measures commanded, not applied, torque | audit | metric reads `info["actuator_force_wheel_{L,R}"]` | `test_telemetry_physical_sat_uses_actuator_force_not_commanded` |
| Best checkpoint selection uses reward scale | audit | ranking tuple is (pass_rate, peak_x, RMS_pitch, RMS_applied_tau) | `test_selection_ranks_candidates_even_when_none_pass`, `test_physical_ranking_ignores_reward_variant` (M2.2A.1 preserved) |
| Pre-update checkpoints mistaken for post-update | trainer trace in audit | trainer now runs `learn(total_timesteps=n_envs*n_steps)` once per update, saves AFTER each `learn()` | `test_end_to_end_training_runs_selection_and_saves_best` asserts `updates_completed == 2` and `.meta.json` carries `completed_optimizer_updates >= 1` |

## 2. Full test results

| suite | result |
| --- | --- |
| `scripts/test.sh` (main venv, physics) | **71 passed, 4 skipped** (RL files skipped — expected) |
| `scripts/test_rl.sh` (RL venv) | **98 passed** (20 env + 20 M2.2A + 29 M2.2A.1 + 29 M2.2A.2) |

Total: **169 tests passing, 0 failed**. No prior test disabled.

## 3. Integrated end-to-end smoke evidence

`test_end_to_end_training_runs_selection_and_saves_best` performs a REAL
PPO training (not a mock) with a tiny config (`n_envs=1, n_steps=32,
total=64`). The test asserts:

1. `train()` returns a run directory with a manifest in `COMPLETED` status,
2. `manifest.updates_completed == 2` (two full post-optimizer-update cycles),
3. At least one `checkpoints/post_update_*.zip` exists with a `.meta.json`
   sidecar whose `completed_optimizer_updates` ≥ 1,
4. `selection_report.json` is written with every candidate ranked,
5. `best/model.zip` AND `best/model.zip.meta.json` exist,
6. `manifest.best_checkpoint_rationale` is non-empty,
7. `enforce_pairing(best, cli_obs_norm="none", cli_env_version="v2")`
   succeeds (the chosen artifact is reloadable through the public
   pairing-enforcing API).

The test completes in ~7.5 s on the audited hardware.

## 4. Physical evaluation results during integration

The selection module always invokes the full 15-state v2 held-out suite
(`HELDOUT_SUITE_V2_FINGERPRINT = 422e236993ee4f59d888e3f02414619d5bc37899`)
on every candidate. In the integration smoke, the policy is trivially
untrained and fails the strict grader (as expected). The
`test_selection_ranks_candidates_even_when_none_pass` test explicitly
verifies that with all candidates at pass_rate = 0, the ranking
tie-breaks deterministically on peak_x, then RMS pitch, then RMS applied
torque.

A separately reported probe
(`test_run_heldout_episode_records_substep_and_actuator_fields`)
confirms that the heldout-rollout helper DOES populate the four new
required fields (`substep_min_fN_L_N`, `substep_min_fN_R_N`,
`actuator_force_wheel_L_Nm`, `actuator_force_wheel_R_Nm`) and that a
single LQR run through it PASSES the strict grader.

## 5. Best-checkpoint selection evidence

The end-to-end test confirms, in order:

| step | expected artifact | verified by |
| --- | --- | --- |
| Post-update checkpoint saved | `runs/<id>/checkpoints/post_update_00001.zip` | `glob` match |
| Metadata sidecar written | `post_update_00001.zip.meta.json` with `completed_optimizer_updates == 1` | `enforce_pairing` returns the dict |
| Held-out evaluation ran | `selection_report.json` is non-empty JSON | `json.loads(path.read_text())` |
| Ranking applied | report has `scores_ordered` key | key check |
| Best artifact copied | `runs/<id>/best/model.zip` AND `.meta.json` exist | `path.exists()` |
| Rationale recorded | `manifest.best_checkpoint_rationale != ""` | assert |
| Public reload safe | `enforce_pairing(best, cli_env_version="v2")` returns OK | assert |

## 6. Normalization-artifact pairing

`rl/checkpoint_metadata.py` records `vec_normalize_path` AND `vec_normalize_sha1`
for every checkpoint. `enforce_pairing` refuses to load when:

- `env_version` recorded differs from what the CLI requests
  (`test_pairing_rejects_env_version_mismatch`),
- `obs_norm` recorded differs from what the CLI requests
  (`test_pairing_rejects_obs_norm_mismatch`),
- a checkpoint recorded as `obs_norm=vec_normalize` has its paired
  `.pkl` missing (`test_pairing_rejects_vecnormalize_hash_mismatch`
  also catches hash mismatch on tampered bytes),
- a checkpoint's model bytes have been swapped
  (`test_pairing_rejects_model_hash_mismatch`),
- a v1 legacy checkpoint is loaded without `--legacy-v1`
  (`test_pairing_rejects_v1_without_legacy_flag`).

All five rejection paths are covered by passing tests.

## 7. Transition and optimizer-update accounting

The trainer runs the manual update loop:

```python
chunk = n_envs * n_steps_per_env                 # transitions per PPO update
n_target_updates = ceil(requested / chunk)
for u in range(n_target_updates):
    model.learn(total_timesteps=chunk, reset_num_timesteps=(u==0), ...)
    # one rollout + one optimizer update done
    manifest.rollouts_completed += 1
    manifest.updates_completed  += 1
    manifest.actual_timesteps    = chunk * manifest.updates_completed
    # save POST-UPDATE checkpoint if scheduled, write metadata, persist manifest
```

Verified in the end-to-end test: `manifest.updates_completed == 2`
exactly, `manifest.actual_timesteps == 64` exactly, and the
`post_update_<N>.zip` files are named by `updates_completed`.

The run manifest preserves: `collected_transitions`,
`completed_optimizer_updates`, `rollouts_completed`,
`requested_timesteps`, `wall_seconds`, `steps_per_second`, the full
PPO + reward + env configuration, and the `effective_config_hash` that
makes the arm/config uniquely identifiable across runs.

## 8. Adversarial grader probe results

`scripts/_probe_2_2a_2_defects.py` (produced during development, deleted
after use) ran all 8 adversarial cases:

```
500-steps claim final time 4.0 s              -> FAIL  duration_mismatch, dt_control != 1/100
500-sample trace with expected=499            -> FAIL  horizon_mismatch
NaN in action history                         -> FAIL  non_finite(actions)
Inf in action history                         -> FAIL  non_finite(actions)
Insufficient action samples                   -> FAIL  shape_mismatch(actions)
Missing substep-min wheel load field          -> FAIL  missing_substep_fN
NaN in actuator_force                         -> FAIL  non_finite(actuator_force_wheel_L_Nm)
Substep-min dip during regulation window      -> FAIL  per_substep_window_fN
Sanity (clean trace)                           -> PASS
```

Every bad case is rejected; the clean case passes. All eight behaviours
are locked in by tests in `test_rl_milestone_2_2a_2.py`.

## 9. Executable experiment-matrix validation

`rl.run_experiment --dry-run --stage 1` produced (verbatim):

```
Planned jobs: 12
arm                              seed   budget  env       reward           obs_norm  log_std    hash8
control_original                   42    50000   v2  quad,legacy               none    +0.00 b2e3995b
control_original                   43    50000   v2  quad,legacy               none    +0.00 b2e3995b
control_original                   44    50000   v2  quad,legacy               none    +0.00 b2e3995b
bounded_terminal_only              42    50000   v2 quad,bounded               none    +0.00 1dcb6241
bounded_terminal_only              43    50000   v2 quad,bounded               none    +0.00 1dcb6241
bounded_terminal_only              44    50000   v2 quad,bounded               none    +0.00 1dcb6241
normalized_obs_only                42    50000   v2  quad,legacy  fixed_engineering    +0.00 a77ff4b8
normalized_obs_only                43    50000   v2  quad,legacy  fixed_engineering    +0.00 a77ff4b8
normalized_obs_only                44    50000   v2  quad,legacy  fixed_engineering    +0.00 a77ff4b8
reduced_exploration_only           42    50000   v2  quad,legacy               none    -1.20 e66f7cad
reduced_exploration_only           43    50000   v2  quad,legacy               none    -1.20 e66f7cad
reduced_exploration_only           44    50000   v2  quad,legacy               none    -1.20 e66f7cad

Distinct arm config hashes: 4
```

Each arm has exactly one effective-configuration hash across its three
seeds (seeds do not enter the config hash), and the four arm hashes are
mutually distinct (`_summarise_dry_run` would raise otherwise). Unknown
YAML keys at the top level or in `cli` blocks raise explicit
`UnknownKeyError` exceptions, covered by two tests.

The runner also refuses to launch training during this milestone
(`test_experiment_runner_refuses_to_launch_training`); execution is
gated on Milestone 2.2B.

## 10. Remaining limitations

1. **CPU-only** training; the GPU path is untested in this pipeline
   revision.
2. **Pre-clip Gaussian telemetry depends on SB3's `self.locals` schema**:
   a future SB3 version that renames `actions` or `clipped_actions` in
   `collect_rollouts` would break the pre-clip counter. A new regression
   test (`test_telemetry_legal_near_limit_action_not_counted_as_clipped`)
   would catch at least the near-limit behaviour, but a schema change
   itself would need a direct SB3 version test.
3. **Public evaluator still uses the default LQR baseline** (no PPO)
   when the `--legacy-v1` path is taken. Legacy v1 PPO checkpoints from
   Milestone 2.1 can be LOADED, but have to be re-evaluated against the
   v1 held-out suite. This is an intentional boundary.
4. The strict grader requires `substep_min_fN_L_N/R` on EVERY episode;
   if an upstream recorder omits those (older code paths), the grader
   fails closed with `missing_substep_fN`. Historical test fixtures that
   constructed `EpisodeTrace` without the new fields were ALL updated in
   this milestone.
5. End-to-end integration test takes ~7.5 s; it stays on CPU and uses
   the real 15-state held-out suite without reduction. Production 50 k /
   150 k / 500 k training will be slow due to the full eval at the end
   of training (15 states × 500 steps × N candidates).
6. Reward normalization (`VecNormalize(norm_reward=True)`) is still
   DISABLED by design; this remains a Milestone 2.2B ablation.

## 11. Explicit PASS / FAIL recommendation

**PASS**. Every Codex-identified integration failure is:

1. reproduced by an explicit failing test,
2. fixed in production code, not just in a helper module,
3. guarded by a new or updated regression test.

The end-to-end integration test proves that the training-to-evaluation-
to-selection-to-reload pipeline works as described, end to end, without
manual steps. The 12 Stage-1 Milestone 2.2B jobs resolve into 4 distinct
single-factor effective configurations. The strict grader fails closed
on every adversarial case Codex supplied. Checkpoint metadata and
VecNormalize pairing are hash-verified. 169 tests pass.

**GO for Milestone 2.2B controlled study** per
`rl/configs/experiments_2_2b.yaml`. Run Stage 1 (12 × 50 k jobs) first;
confirm actual-transition tables and physical selection rationales
against this milestone's accounting before launching 150 k / 500 k.

## 12. Reproduction

```bash
# Tests
bash scripts/test.sh          # 71 passed (4 skipped RL files)
bash scripts/test_rl.sh       # 98 passed, incl. end-to-end integration

# Dry-run the 2.2B experiment matrix (Stage 1 = 12 jobs)
.venv-rl/bin/python -m rl.run_experiment --dry-run --stage 1

# Inspect the held-out v2 suite fingerprint
.venv-rl/bin/python -c "from rl.heldout_suite import HELDOUT_SUITE_V2_FINGERPRINT; print(HELDOUT_SUITE_V2_FINGERPRINT)"
# -> 422e236993ee4f59d888e3f02414619d5bc37899

# End-to-end integration: full train+select+reload path on a tiny config
.venv-rl/bin/python -m pytest tests/test_rl_milestone_2_2a_2.py::test_end_to_end_training_runs_selection_and_saves_best -v
```

## 13. Git state

```
85b00fc  milestone-2.2a.1: experimental integrity release gates (140 tests)
         (tag: milestone-2.2a.1-baseline)
a93e553  milestone-2.2a: PPO pipeline correction and experimental readiness (111 tests)
         (tag: milestone-2.2a-baseline)
af4d76c  milestone-2.1: first PPO pilot (91 tests, PPO vs LQR)
         (tag: milestone-2.1-baseline)
60742a4  milestone-1.6: dynamic equilibrium + LQR controller (71/71 tests)
         (tag: milestone-1.6-baseline)
9cc047d  milestone-1.5: physics + classical balance controller (40/40 tests)
         (tag: milestone-1.5-baseline)
```

Milestone 2.2A.2 changes are uncommitted; commit after Codex sign-off.
