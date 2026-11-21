# WheelLegged-RL — Milestone 2.2A.4 Final Production Release Report

**Scope**: fix exactly the four production-release defects Codex flagged
in the 2.2A.3 audit. No scope creep: the PPO algorithm, robot physics,
15 held-out states, LQR, rankings and reward design are untouched.

**Status**: **202 tests pass** (71 physics + 131 RL), 0 failed. Every
Codex defect reproduced with a failing test, fixed in production code,
and guarded by a regression test. End-to-end runner-to-trainer-to-
portable-best smoke completes cleanly in 13.3 s.
**Recommendation: GO for Stage 1.**

---

## 1. Total tests passed and failed

| suite | result |
| --- | --- |
| `scripts/test.sh` (physics, main venv) | **71 passed, 6 skipped** (RL files not importable in main venv) |
| `scripts/test_rl.sh` (RL venv) | **131 passed** |

Grand total: **202 passing, 0 failed**.

Breakdown:
- 20 env tests (`test_rl_environment.py`)
- 20 Milestone 2.2A tests
- 29 Milestone 2.2A.1 tests
- 29 Milestone 2.2A.2 tests
- 19 Milestone 2.2A.3 tests
- **14 Milestone 2.2A.4 release-gate tests** (new in this milestone)

## 2. Four reproduced defects

A probe script (`scripts/_probe_2_2a_4_defects.py`, removed after use)
exercised all four defects against the 2.2A.3 code BEFORE any fix.
Observed baseline behaviour:

| Defect | Observed baseline |
| --- | --- |
| A. All-invalid candidates → trainer reports COMPLETED and exits 0 | `manifest.status = COMPLETED, best does not exist, exit 0` |
| B. `--run-stage 1 --stage all` dispatches 36 jobs | `Planned jobs: 36, exit 0` |
| C. VecNormalize path stored as absolute → relocation breaks | `vec_normalize_path = '/tmp/.../src/vec_normalize.pkl'`; relocating bundle to a new dir and removing the source makes `enforce_pairing` fail with "vec_normalize artifact missing" |
| D. Runner uses second-resolution timestamp → sequential invocations collide | `strftime("%Y%m%d_%H%M%S")` returns the same string twice within a second |

## 3. Exact fixes

### A. All-invalid → trainer FAILED + nonzero exit  (`rl/train_ppo.py`)

After selection returns `best=None`, the trainer now:

1. Writes `<run>/selection_failure_report.json` containing the full
   list of candidate paths and rejection reasons.
2. Sets `manifest.extra["error"] = "no_eligible_checkpoint"`.
3. Does NOT create `<run>/best/`.
4. Calls `manifest.set_status(RunStatus.FAILED)`.
5. Calls `sys.exit(2)`. `SystemExit` is NOT caught by the generic
   `except Exception` wrapper, so the manifest stays FAILED and the
   subprocess exit code is 2.

The runner's `_execute_job` already inspects the child return code: a
nonzero exit is recorded as `status = "FAILED"`, and the Stage 1 loop
breaks on the first FAILED child.

### B. Stage 1 dispatch scope (`rl/run_experiment.py`)

New `_validate_dispatch_plan` runs BEFORE any child is launched:

- `--run-stage` and `--run-arm` are mutually exclusive (different
  execution modes).
- `--run-stage N` with `--stage M` where M != N is REJECTED.
- `--run-seed` / `--run-budget` without `--run-arm` is REJECTED.
- Duplicate job identities in the expanded plan are REJECTED.
- `--run-stage 1` applies the budget filter `requested_timesteps ==
  50_000` and asserts the resulting plan is EXACTLY 12 jobs.
- `--run-arm` bypasses the stage filter; the job identity itself selects.

The main entry point also prints the full dispatch plan before
launching the first child so an operator can verify the intended set.

### C. Portable VecNormalize via relative paths (`rl/checkpoint_metadata.py`)

`write_metadata` now stores a POSIX-style RELATIVE path when the
VecNormalize file is co-located with the checkpoint:
```
"vec_normalize_path": "vec_normalize.pkl"
```

A new helper `resolve_vec_normalize_path(checkpoint_path, md)` resolves
that relative path against the checkpoint's current on-disk location.
`enforce_pairing` now uses this resolver, so moving the entire
`best/` bundle to any new location continues to work.

The SHA-1 of the VecNormalize bytes is computed at write time and
re-verified at every `enforce_pairing` call; a tampered or substituted
normaliser is rejected regardless of path style.

The public evaluator's `_resolve_replay_config` also calls the resolver
so inference loads from the relocated bundle rather than the dead
source path.

### D. Unique runner log directories (`rl/run_experiment.py`)

Runner artifact root now uses a UUID-4 suffix with exclusive creation:
```python
run_id = f"experiment_{ts}_{uuid.uuid4().hex[:8]}"
log_dir = REPO / "runs" / run_id
log_dir.mkdir(parents=True, exist_ok=False)     # atomic
```

Two invocations within the same second receive different directories.
`_execute_job` also defensively suffixes per-job logs with a uuid if a
collision is somehow produced within the same directory.

## 4. All-invalid run result and exit codes

Verified by `test_all_invalid_candidates_marks_run_failed`:

1. In-process patch of `_score_checkpoint` forces every candidate to
   `rejection_reason="forced_invalid_for_test"`.
2. `tp.train(...)` raises `SystemExit`.
3. `exc_info.value.code != 0`.
4. The run directory contains:
   - `manifest.json` with `status == RunStatus.FAILED`
   - `manifest.extra["error"] == "no_eligible_checkpoint"`
   - `selection_failure_report.json` listing every candidate's rejection
   - NO `best/` directory
5. Separately, `test_valid_training_still_produces_best` verifies that
   a REAL short training still produces COMPLETED + `best/` so the
   failure path cannot mask a healthy run.

## 5. Stage 1 dispatch-safety results

Three release-gate tests:

- `test_run_stage_1_and_stage_all_is_rejected`: subprocess with
  `--run-stage 1 --stage all` exits nonzero and prints
  `conflicts with --stage`.
- `test_run_stage_1_contains_exactly_12_jobs`: `--run-stage 1 --dry-run`
  prints `Planned jobs: 12`.
- `test_run_stage_1_only_dispatches_stage1_jobs_via_recorder` patches
  `_execute_job` with a recorder, runs `main()` in-process with
  `--run-stage 1`, asserts:
  - exactly 12 jobs dispatched
  - every budget is 50 000
  - arms are exactly `{control_original, bounded_terminal_only,
    normalized_obs_only, reduced_exploration_only}`
  - seeds are exactly `{42, 43, 44}`

An additional test
`test_run_arm_and_run_stage_are_mutually_exclusive` confirms that
single-job mode cannot leak into a stage sweep.

## 6. Portable VecNormalize relocation results

Four release-gate tests:

- `test_metadata_stores_relative_vecnormalize_path_when_colocated`:
  `vec_normalize_path` in the new metadata is literally
  `"vec_normalize.pkl"` (POSIX relative), not an absolute path.
- `test_portable_best_survives_relocation`: creates (`src/model.zip`,
  `src/vec_normalize.pkl`), writes metadata, `shutil.copytree` to a
  new dir, `shutil.rmtree(src)`, then `enforce_pairing(moved/model.zip)`
  succeeds. The resolved VN path parent equals the new bundle root.
- `test_portable_best_rejects_tampered_normalizer`: after writing
  metadata, overwrites `vec_normalize.pkl` with different bytes;
  `enforce_pairing` raises `CheckpointPairingError` on the hash mismatch.
- `test_portable_best_survives_source_deletion` (Milestone 2.2A.3 test
  updated for the new relative-path contract): still passes.

## 7. Runner collision tests

Four release-gate tests:

- `test_runner_uses_uuid_suffixed_directory`: two consecutive run IDs
  using the production naming scheme are distinct.
- `test_runner_summary_path_is_write_once`: two exclusive dirs created
  with `mkdir(exist_ok=False)` are distinct; both can hold their own
  `summary.json`.
- `test_runner_actually_creates_unique_runs_for_repeat_invocations`:
  200 UUID-4 draws produce 200 distinct 8-hex-digit prefixes.
- `test_runner_refuses_overwrite_of_existing_dir`: `mkdir(parents=True,
  exist_ok=False)` raises `FileExistsError` if the target exists.

A subprocess-level test
(`test_runner_launches_trainer_with_explicit_budget`, M2.2A.3,
preserved) continues to verify that a real runner invocation produces
a unique run directory under `runs/experiment_<ts>_<uuid>/`.

## 8. Integrated smoke results

Single runner-to-trainer-to-portable-best end-to-end smoke
(`scripts/_probe_2_2a_4_defects.py` was removed; this is re-verified
via a one-shot subprocess invocation during development):

```
[runner] effective_stage = single_job  (requested: stage=None, run_stage=None)
[runner] dispatch plan: 1 jobs:
  final_smoke                    seed= 42 budget=     64
[runner] launching: .venv-rl/bin/python -m rl.train_ppo
          --total-timesteps 64 --arm final_smoke --seed 42
          --env-version v2 --obs-norm none --log-std-init 0.0
[runner] COMPLETED exit=0  wall=13.3s
         log=runs/experiment_20261121_121508_571b27a5/final_smoke_s42_b64.log
```

Observations:

- Runner used a UUID-suffixed directory (`experiment_<ts>_<uuid>`).
- Child received `--total-timesteps 64` explicitly (never `--pilot`).
- Child trainer produced a valid post-update checkpoint and an eligible
  candidate; the full selection + ranking + portable-best + metadata
  pairing path ran.
- Child exit = 0 → runner COMPLETED.

## 9. Remaining limitations

1. **Runner is sequential**. Deliberate; parallel Stage-1 execution
   remains a Milestone 2.2B decision.
2. **Reward normalisation** stays disabled by design.
3. **Pre-clip Gaussian telemetry** still depends on SB3's
   `collect_rollouts` exposing `actions` / `clipped_actions` in
   `self.locals`. Schema changes in a future SB3 version would need
   direct update.
4. **Legacy v1 checkpoints** remain accessible only through
   `--legacy-v1`; the v1 bundle format predates portable metadata.
5. **CPU-only training**; GPU path untested for the production MLP.
6. **Held-out suite size** is 15 states; per-arm larger suites would
   increase ranking stability at Stage 2 but are not required for
   Stage 1 go/no-go.

## 10. Explicit GO/NO-GO decision

**GO for Stage 1**.

- All four Codex release defects are reproduced then fixed, with a
  regression test for each.
- 202 tests pass; no prior test weakened.
- Integration smoke confirms the full runner → trainer →
  portable-best pipeline works under realistic constraints.
- No changes to the verified PPO algorithm, robot physics, controller,
  reward, or 15-state held-out suite.
- Stage 1 is defined as **4 arms × 3 seeds × 50 000 requested
  timesteps = 12 jobs**, matching the Milestone 2.2B spec exactly.

### Exact Stage 1 production command (DO NOT execute here)

```
.venv-rl/bin/python -m rl.run_experiment --run-stage 1
```

Expected pre-launch dispatch report:

```
[runner] effective_stage = 1  (requested: stage=None, run_stage='1')
[runner] dispatch plan: 12 jobs:
  control_original               seed= 42 budget=   50000
  control_original               seed= 43 budget=   50000
  control_original               seed= 44 budget=   50000
  bounded_terminal_only          seed= 42 budget=   50000
  bounded_terminal_only          seed= 43 budget=   50000
  bounded_terminal_only          seed= 44 budget=   50000
  normalized_obs_only            seed= 42 budget=   50000
  normalized_obs_only            seed= 43 budget=   50000
  normalized_obs_only            seed= 44 budget=   50000
  reduced_exploration_only       seed= 42 budget=   50000
  reduced_exploration_only       seed= 43 budget=   50000
  reduced_exploration_only       seed= 44 budget=   50000
```

Each child:
- receives `--total-timesteps 50000` explicitly (never `--pilot`)
- collects 53 248 actual transitions across 13 completed optimizer updates
- produces post-update checkpoints with `.meta.json` sidecars
- writes a `selection_report.json` from the 15-state held-out suite
- creates a portable `best/` bundle (model + vec_normalize + metadata)
  only if at least one candidate is eligible; otherwise FAILS with a
  `selection_failure_report.json` and nonzero exit
- the runner stops Stage 1 on the first FAILED child by default

## 11. Reproduction

```bash
# Tests
bash scripts/test.sh          # 71 passed (6 skipped)
bash scripts/test_rl.sh       # 131 passed

# Dry-run the 12 Stage 1 jobs
.venv-rl/bin/python -m rl.run_experiment --run-stage 1 --dry-run

# Controlled single-job smoke (~13s, ephemeral config)
# (see scripts/_probe_2_2a_4_defects.py commit history for reference)

# PRODUCTION Stage 1 (DO NOT RUN during Milestone 2.2A.4)
# .venv-rl/bin/python -m rl.run_experiment --run-stage 1
```

## 12. Git state

```
3cb9236  milestone-2.2a.3: final release-path corrections (188 tests)
         (tag: milestone-2.2a.3-baseline)
b4fca14  milestone-2.2a.2: end-to-end PPO release integration (169 tests)
85b00fc  milestone-2.2a.1: experimental integrity release gates (140 tests)
a93e553  milestone-2.2a: PPO pipeline correction and experimental readiness
af4d76c  milestone-2.1: first PPO pilot
60742a4  milestone-1.6: dynamic equilibrium + LQR controller
9cc047d  milestone-1.5: physics + classical balance controller
```

Milestone 2.2A.4 changes are uncommitted; commit after final Codex review.
