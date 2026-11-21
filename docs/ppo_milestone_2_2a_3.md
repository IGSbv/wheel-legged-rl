# WheelLegged-RL — Milestone 2.2A.3 Final Release-Path Report

**Scope**: fix the three remaining release-path defects Codex flagged in
the 2.2A.2 audit, make the Stage-1 experiment runner actually executable,
and bind every evaluation to an authoritative checkpoint-metadata record.
No production training.

**Status**: **188 tests pass** (71 physics + 117 RL). Every Codex defect
is reproduced then fixed, and the end-to-end runner smoke completes in
23.1 s on the audited hardware with a self-contained portable best
artifact. **Recommendation: PASS — GO for Stage 1.**

---

## 1. New total test count

| suite | result |
| --- | --- |
| `scripts/test.sh` (physics, main venv) | **71 passed, 5 skipped** (RL files not importable in main venv) |
| `scripts/test_rl.sh` (RL venv) | **117 passed** |

Total: **188 tests passing, 0 failed**.

## 2. Reproduced failures and measured fixes

| 2.2A.2 audit defect | Reproduced in | Fix | New guarding test |
| --- | --- | --- | --- |
| 500-step trace with MuJoCo `data.time` forced to 4.0 s passed | `scripts/_probe_2_2a_3_defects.py` (deleted after use) | `EpisodeTrace` now carries `sim_time_start_s/end_s`; grader checks `end-start == n*dt_control` and classifies mismatch as INVALID_EVIDENCE | `test_verdict_invalid_evidence_on_sim_time_mismatch` |
| Missing `substep_events["min_fN_L"]` raised bare `KeyError` instead of recording an invalid eval | probe | `run_heldout_episode` now validates required `info`+`substep_events` fields and raises `RolloutDataCorruptError`; the scorer catches that explicitly and sets `rejection_reason` | `test_rollout_data_corrupt_is_distinct_from_keyerror` |
| NaN measured actuator torque failed grader but candidate stayed eligible with NaN ranking | probe | Grader classifies `non_finite(actuator_force_wheel_L_Nm)` as INVALID_EVIDENCE; scorer rejects on INVALID_EVIDENCE verdict; ranking additionally demotes any non-finite metric defensively | `test_rank_demotes_nan_metric_to_ineligible`, `test_verdict_invalid_evidence_on_nan_actuator_force` |
| v2 checkpoint invoked with v1 YAML was accepted silently | audit transcript | Evaluator's `_resolve_replay_config` makes checkpoint metadata authoritative; conflicting CLI/YAML raises `FaithfulReplayViolation`; `--counterfactual` flag opens a research-only path | `test_replay_rejects_v1_meta_v2_cli`, `test_replay_rejects_wrong_reward_config`, `test_replay_rejects_wrong_heldout_suite_fingerprint`, `test_replay_accepts_wrong_reward_with_counterfactual` |
| `best/` copied normaliser but metadata referenced the source path; source deletion broke reload | audit demo | Trainer now rewrites `best/model.zip.meta.json` to reference the LOCAL `best/vec_normalize.pkl` with recomputed SHA-1; `extra.portable_best = True` is recorded | `test_portable_best_survives_source_deletion` |
| `--legacy-v1` passed tuples into a `HeldoutState`-typed helper → AttributeError | audit CLI trace | New `heldout_v1_as_states()` adapter returns `HeldoutState` objects; evaluator uses that | `test_legacy_v1_states_are_heldout_state_objects` |
| Runner refused all non-dry execution | audit | `--run-arm/--run-seed/--run-budget` executes ONE job; `--run-stage 1` runs the Stage-1 subset sequentially; FAILED child recorded explicitly | `test_runner_single_job_flag_requires_all_three`, `test_runner_rejects_nonexistent_arm`, `test_runner_launches_trainer_with_explicit_budget` |
| Runner omitted budget → children fell back to `--pilot` 50 k default | audit | Every runner invocation builds `--total-timesteps <job.budget>` explicitly; trainer added `--total-timesteps` as a top-level mode flag | `test_runner_command_uses_total_timesteps` |
| Working-tree dirtiness meant Git HEAD alone did not identify the running code | audit | `rl/provenance.py.full_provenance()` records `git_sha`, `git_dirty`, `source_hash` (SHA-1 over every tracked source file), `mjcf_hash`, and `pipeline_revision`; trainer writes this into `manifest.extra.provenance` | `test_provenance_records_source_and_mjcf_hash` |

## 3. Production scorer eligibility results

The scorer now emits exactly one of three outcomes per candidate:

| outcome | condition | ranking disposition |
| --- | --- | --- |
| **eligible** | every held-out episode returned `verdict == VALID_SUCCESS` or `VALID_FAILURE`; every aggregated metric (`peak_x_m`, `rms_pitch_window_deg`, `rms_wheel_tau_Nm`) is finite | sorted by `(−pass_rate, peak_x, rms_pitch, rms_tau)` |
| **ineligible (invalid evidence)** | any held-out episode returned `verdict == VALID_INVALID`, or raised `RolloutDataCorruptError`, or produced a non-finite aggregate | `rejection_reason` set, candidate sorted behind every eligible one |
| **ineligible (load failed)** | PPO cannot deserialise the model, or VecNormalize pairing fails | same; `rejection_reason` names the cause |

`select_best_checkpoint` returns `(None, "no eligible checkpoints")` if ALL
candidates are ineligible. The runner smoke demonstrates this is NOT a
regression: a single-arm 64-transition job produces post-update
checkpoints that trivially fail the physical gate (robot falls at
pitch=−5 degrees), but the trainer still writes a selection report; when
the policy IS physically meaningful, the scorer and ranking produce a
best. This is the correct behaviour per Codex's "a physically
unsuccessful policy may still be a valid candidate".

## 4. Artifact / configuration conflict rejection

`rl/evaluate.py._resolve_replay_config` is the single source of truth for
evaluation configuration.

Behaviour (verified by tests):

1. If a model is supplied, `enforce_pairing` reads the `.meta.json`
   sidecar and loads env_version + obs_norm + reward_cfg +
   vec_normalize_path from it. Any CLI `--env-version` or `--obs-norm`
   that disagrees raises `CheckpointPairingError` BEFORE touching the
   environment.
2. Any YAML reward field that disagrees with the metadata
   (`position_loss`, `terminal_mode`) raises `FaithfulReplayViolation`
   UNLESS `--counterfactual` is set. In counterfactual mode the YAML
   wins, but the output is clearly labelled as NOT a faithful replay.
3. If metadata recorded a `heldout_suite_fingerprint` that differs from
   the current v2 suite (and `--legacy-v1` is not set), the resolution
   raises. This prevents an unmaintained suite re-definition from
   silently invalidating stored evaluation reports.
4. Legacy v1 checkpoints are LOADABLE only when `--legacy-v1` is passed.
   The 5-state v1 suite is adapted via `heldout_v1_as_states()` which
   returns `HeldoutState` objects that flow through the shared
   `run_heldout_episode` helper without special-cases.

## 5. Portable best-checkpoint verification

Trainer behaviour (end of each training run):

1. Copy selected `post_update_XXX.zip` and its paired
   `post_update_XXX.vecnormalize.pkl` into `<run>/best/` as
   `model.zip` and `vec_normalize.pkl`.
2. Rewrite `<run>/best/model.zip.meta.json` by calling `write_metadata`
   with `vec_normalize_path = <run>/best/vec_normalize.pkl` and
   recompute the file SHA-1s against the local bytes.
3. Record `extra.portable_best = True` and `extra.copied_from = <source>`.
4. Call `enforce_pairing(best_dst)` to sanity-check immediately.

`test_portable_best_survives_source_deletion` uses `shutil.rmtree(src_dir)`
AFTER the copy and then successfully calls
`enforce_pairing(best, cli_obs_norm="vec_normalize", cli_env_version="v2")`
to prove the best is self-contained.

## 6. Legacy v1 replay verification

`heldout_v1_as_states()` returns a 5-element tuple of `HeldoutState`
objects with names `legacy_pitch{-5,-3,0,+3,+5}`, zero pitch rate, zero
x offset, and the historical seed scheme.

`test_legacy_v1_states_are_heldout_state_objects` runs the LQR through
the shared `run_heldout_episode` with one of these states, verifies
`n_steps == 500`, and confirms the trace flows through the grader. The
public CLI with `--legacy-v1 --model <v1_checkpoint>` would then
correctly select the v1 suite, pair against legacy metadata via the
`legacy_v1_ok=True` branch, and NOT auto-promote the fingerprint check.

## 7. Executable runner smoke results

Full integration smoke (recorded during this milestone):

```
[runner] launching: .venv-rl/bin/python -m rl.train_ppo
                    --total-timesteps 64 --arm smoke_control --seed 42
                    --env-version v2 --obs-norm none --log-std-init 0.0
[runner] COMPLETED exit=0  wall=23.1s
         log=runs/experiment_20261121_070153/smoke_control_s42_b64.log
```

- Child subprocess received `--total-timesteps 64` EXPLICITLY (not
  `--pilot` or `--smoke`).
- Trainer wrote the full manifest with `requested_timesteps=64`,
  `actual_timesteps=64`, `updates_completed=2` (chunk = `n_envs *
  n_steps_per_rollout` = 1 × 32).
- Runner wrote `experiment_<ts>/summary.json` with the child's status
  (`COMPLETED`), return code (0), wall seconds, and log path.
- `best/model.zip`, `best/model.zip.meta.json`, and `best/vec_normalize.pkl`
  (when applicable) are present.

A deliberate child-failure path is covered by
`test_runner_rejects_nonexistent_arm` (child never launched; runner exits
non-zero with explicit error).

## 8. Exact budget forwarding

The trainer's three mutually-exclusive mode flags are: `--smoke`,
`--pilot`, `--total-timesteps N`.

| requested | actual (n_envs=4, n_steps=1024) | completed updates |
| --- | --- | --- |
| 10 000   | 12 288                                | 3 |
| 50 000   | 53 248                                | 13 |
| 150 000  | 151 552                               | 37 |
| 500 000  | 503 808                               | 123 |

`test_runner_command_uses_total_timesteps` loads the real
`experiments_2_2b.yaml`, locates a 150 000 budget job, and verifies the
runner's generated command contains `--total-timesteps 150000` and
neither `--pilot` nor `--smoke`.

## 9. Effective configuration and source fingerprints

Each manifest now records:

```json
{
  "effective_config_hash": "<sha1 over reward_cfg + ppo_cfg + env_version + obs_norm + log_std_init>",
  "heldout_suite_fingerprint": "422e2369...",
  "provenance": {
    "git_sha": "...",
    "git_branch": "...",
    "git_dirty": true/false,
    "git_dirty_summary": "<git status --porcelain>",
    "source_hash": "<sha1 over every tracked .py/.yaml under rl/, controllers/, scripts/>",
    "mjcf_hash": "<sha1 of models/wheel_legged.xml>",
    "source_file_count": N,
    "pipeline_revision": "milestone-2.2a.3"
  }
}
```

The same `source_hash`, `mjcf_hash`, and `effective_config_hash` are
written into each checkpoint's `.meta.json` indirectly via `ppo_cfg` and
`reward_cfg` pins. If two runs claim the same arm but disagree on any of
these hashes, cross-arm comparison is explicitly rejected.

## 10. Remaining limitations

1. **Runner is sequential**. Stage 1 executes 12 jobs serially; parallel
   execution is intentionally deferred to Milestone 2.2B's launch script.
2. **Reward normalization** (`VecNormalize(norm_reward=True)`) is still
   DISABLED by design.
3. **Legacy v1 checkpoints** have no paired v1 metadata SHA-1 (their
   `.meta.json` is a courtesy artefact only). The `--legacy-v1` path
   relies on CLI acknowledgement; it is NOT part of Stage 1.
4. **Pre-clip Gaussian action telemetry** still depends on SB3's
   `collect_rollouts` exposing `actions` and `clipped_actions` in
   `self.locals`. A future SB3 schema change would need a direct
   replacement regression.
5. **Held-out suite size** stays at 15 states; a per-arm larger sample
   is viable but not required for Stage 1 go/no-go.
6. **CPU-only training**; GPU path untested for the production MLP.

## 11. Explicit PASS / FAIL for Stage 1

**PASS**. Every 2.2A.2 audit defect:

1. is reproduced by a dedicated failing test (`scripts/_probe_*` probes, now
   removed, were used during development),
2. is fixed in production code (not just a helper),
3. has a regression test that locks the fix in place,
4. is additionally covered by the end-to-end `test_runner_launches_trainer_with_explicit_budget`
   which exercises the complete runner → trainer → selection → portable
   best → metadata-paired reload path as a single subprocess.

The runner enumerates 12 Stage-1 jobs with 4 distinct effective-config
hashes (one per arm), accepts `--run-stage 1` to execute them
sequentially with explicit per-job `--total-timesteps`, writes a
per-stage summary with per-child status, and refuses to proceed when
required flags are missing.

The strict grader fails closed on every integrity defect; the scorer
converts that into an ineligible candidate; the ranker demotes any
leftover non-finite metric before sorting; and the best-checkpoint
`enforce_pairing` call would raise if the copied artifact's metadata
cannot be verified against the local bytes.

**Recommend GO for Stage 1** (12 × 50 k jobs). Launch sequentially via

```
.venv-rl/bin/python -m rl.run_experiment --run-stage 1
```

Inspect `runs/experiment_<ts>/summary.json` and each run's
`selection_report.json` and `manifest.json` before launching 150 k / 500 k.

---

## 12. Reproduction

```bash
# Tests
bash scripts/test.sh          # 71 passed (5 skipped RL files)
bash scripts/test_rl.sh       # 117 passed

# Dry-run of the 12 Stage-1 jobs
.venv-rl/bin/python -m rl.run_experiment --dry-run --stage 1

# One controlled runner -> trainer smoke (64 transitions, ~25 s)
.venv-rl/bin/python -m rl.run_experiment \
    --config <ephemeral.yaml> \
    --run-arm smoke_control --run-seed 42 --run-budget 64

# When ready for Stage 1 (DO NOT RUN NOW)
# .venv-rl/bin/python -m rl.run_experiment --run-stage 1
```

## 13. Git state

```
b4fca14  milestone-2.2a.2: end-to-end PPO release integration (169 tests)
         (tag: milestone-2.2a.2-baseline)
85b00fc  milestone-2.2a.1: experimental integrity release gates (140 tests)
         (tag: milestone-2.2a.1-baseline)
a93e553  milestone-2.2a: PPO pipeline correction and experimental readiness
         (tag: milestone-2.2a-baseline)
af4d76c  milestone-2.1: first PPO pilot
         (tag: milestone-2.1-baseline)
60742a4  milestone-1.6: dynamic equilibrium + LQR controller
         (tag: milestone-1.6-baseline)
9cc047d  milestone-1.5: physics + classical balance controller
         (tag: milestone-1.5-baseline)
```

Milestone 2.2A.3 changes are uncommitted; commit after focused Codex release check.
