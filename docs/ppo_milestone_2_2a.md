# WheelLegged-RL — Milestone 2.2A: PPO pipeline correction report

**Scope**: fix the Milestone 2.1 defects Codex identified, preserve the
original artifacts, prepare a controlled Milestone 2.2B experiment matrix.
No long training runs.

**Status**: 111 / 111 tests pass. Pipeline corrected and versioned.
**Recommendation: GO** for the Milestone 2.2B controlled study.

---

## 1. Tests

| suite | result |
| --- | --- |
| `scripts/test.sh`     (main venv) | **71 passed, 2 skipped** (both RL test files skipped — expected, gymnasium not in `.venv`) |
| `scripts/test_rl.sh`  (RL venv)   | **40 passed** (20 original from M2.1 + 20 new M2.2A regression tests) |

No historical tests disabled or weakened. The M2.1 bug test at
`test_prev_action_timing_v1_preserves_legacy_bug` is explicit about the
old bug being intentionally preserved in v1 for legacy evaluation.

## 2. Files created / modified

### New
- `rl/normalization.py` — fixed-engineering scaling constants and helper.
- `rl/success_criteria.py` — precise balance grader (§8 of the brief).
- `rl/configs/experiments_2_2b.yaml` — 2.2B experiment matrix (plan only).
- `tests/test_rl_milestone_2_2a.py` — 20 regression tests covering every
  Codex-flagged defect plus deliberate failure cases.

### Modified
- `rl/envs/wheel_legged_balance.py` — env versioned (v1 legacy / v2
  corrected); prev-action timing fix in v2; substep contact events;
  classified contact pairs; world-frame normal force; `terminal_penalty`
  surfaced in `info`; `actuator_force_wheel_{L,R}` surfaced for
  ctrl-vs-realised-torque checks; finite-check guard on observations.
- `rl/rewards.py` — `position_loss` ∈ {`quad`, `huber`}, `terminal_mode` ∈
  {`legacy`, `bounded`, `scaled`} (M2.1 defaults preserved).
- `rl/evaluate.py` — full rewrite (see §4).
- `rl/train_ppo.py` — CLI knobs for `--env-version`, `--reward-variant`,
  `--obs-norm`, `--log-std-init`, `--seed`. Enhanced TB logging:
  per-component reward means, `physical_sat_frac`, `ppo_action_clip_frac`,
  `terminal_penalty_mean`, `policy/log_std_mean`, `policy/std_mean`.
  Deterministic eval via `EvalCallback` on a separate env.
- `rl/configs/ppo_balance.yaml` — adds `env.version`, `env.obs_norm`,
  `reward.position_loss`/`terminal_mode`, `ppo.policy_kwargs.log_std_init`.
- `scripts/test_rl.sh` — collects both RL test files.
- `tests/test_rl_environment.py` — updated two assertions to match the
  renamed `_classified_contacts()` 4-tuple (`fL, fR, torso, leg`).

### Preserved
- `rl/policies/lqr_policy.py`, `scripts/benchmark_rl.py`, every
  Milestone 1.x file, the 71 original physics tests, Milestone 2.1
  checkpoints under `runs/pilot_*/`.

## 3. Prev-action observation timing fix

### Defect reproduction (confirmed against the committed M2.1 env)

```
reset:                      obs[9] = +0.0000   (expect 0.0)             OK
step 1 (applied +0.250):    obs[9] = +0.0000   (should be +0.250)       BUG
step 2 (applied −0.500):    obs[9] = +0.2500   (should be −0.500)       BUG
step 3 (applied +0.750):    obs[9] = −0.5000   (should be +0.750)       BUG
```

### Fix

The env now has a `version` field on `EnvConfig`:

| version | observation [9] after step | reward_osc uses | use case |
| --- | --- | --- | --- |
| `v1` (legacy) | action from the PREVIOUS step (buggy) | action from BEFORE previous step | faithfully evaluating `runs/pilot_*` checkpoints saved before this revision |
| `v2` (default) | action JUST applied | action from the previous step (correct) | **all new training** |

Implementation: two separate state variables — `_prev_action` (what gets
embedded in the next observation) and `_last_applied_action` (the
prev-action value used when computing the osc reward). The osc reward is
computed with the OLD `_last_applied_action`; after the reward is
computed, `_last_applied_action` is updated unconditionally.  The
observation state (`_prev_action`) is updated BEFORE emitting obs in v2
and AFTER in v1.

Tested by `test_prev_action_timing_v2_contains_just_applied_action` and
`test_prev_action_timing_v1_preserves_legacy_bug`.

## 4. Evaluator correctness fixes

| defect | old | new |
| --- | --- | --- |
| 4.1 terminated/truncated reconstructed from `termination_reason` | fragile string match | preserved directly from env.step() return |
| 4.2 episode return omits terminal penalty | summed only component means | sums the actual per-step reward returned by env; terminal penalty is additionally logged separately |
| 4.3 wheel speed doubled | `obs[4] * 2.0` | `obs[4]` (already the mean) |
| 4.4 wheel contacts detected by OR of geoms | `c.geom1 == wheel OR c.geom2 == wheel` could mis-classify | `_classified_contacts` tests the explicit pair `{floor, wheel_X}` |
| 4.5 torso contact inferred from reason string | `if "torso" in reason` | explicit pair `{floor, torso_col}` checked every substep |
| 4.6 substep events missed | state read after mj_step only | per-substep accumulation of max tilt, min Fn, torso/leg touches |
| 4.7 contact-frame scalar vs. world force | raw `f6[0]` | `f6[0] * frame[0, 2]` (world +Z projection) |
| 4.8 slip from wheel-centre velocity | translational only | `v_contact = v_center + ω × (contact − center)`, projected onto floor tangent plane |
| 4.9 no ctrl-vs-actuator verification | silent | `info["actuator_force_wheel_{L,R}"]` compared to `info["wheel_tau_Nm"]`; max abs error reported |
| 4.10 no finite-check pass | — | env returns NaN-guarded obs and evaluator counts finite steps |

Tested by the 20 M2.2A regression tests.

## 5. Terminal-reward consistency

The M2.1 terminal-penalty scheme forfeits the remaining alive bonus:

```
penalty_legacy = -w_alive * (max_steps - current_step)
```

which produces a **−500 to −400** spike on early terminations (step 0
loses the full 500; step 100 loses ~400). This is the ~400 ep_rew_mean
offset observed in M2.1 TensorBoard curves.

Two bounded alternatives are available in v2:

```
penalty_bounded = -terminal_penalty_bounded                   (default 20)
penalty_scaled  = -terminal_penalty_bounded * (remaining / max_steps)
```

Numbers from the regression test `test_terminal_penalty_recorded_separately`:

| mode | penalty seen on early termination |
| --- | --- |
| `legacy`   | -455 to -499 units (depending on step) |
| `bounded`  | **-20.0 exactly** |
| `scaled`   | -20 × remaining_frac, capped at -20 |

The `bounded` mode decouples the terminal event from the step-count
discontinuity and is used in the `revised` reward variant.

**Preserved**: `terminal_mode: legacy` is the default (M2.1 behaviour).
Selecting `revised` requires an explicit CLI flag.

## 6. Revised reward options and rationale

The `--reward-variant revised` flag sets:

- `position_loss = "huber"` with `huber_delta_m = 0.05`
- `terminal_mode = "bounded"` with `terminal_penalty_bounded = 20.0`

Rationale:

- **Huber-x** gives a strong linear pull near `|x| = 0.05 m` and a near-
  quadratic shape closer to origin. Compared to the pure quadratic, it
  does not swamp the per-step reward with a tiny gradient when drift is
  small (the M2.1 critic had explained_variance 0.132; value-fit noise
  was dominated by the position term with the quadratic).
- **Bounded terminal** eliminates the step-count discontinuity.

Both changes are OFF by default. Experiments must specify them
explicitly. The original reward remains the control arm for 2.2B.

## 7. Observation normalization implementation

Three modes selectable via `env.obs_norm` (YAML) or `--obs-norm` (CLI):

| mode | description | reload requirement |
| --- | --- | --- |
| `none`              | pass-through | nothing extra |
| `fixed_engineering` | divide by `FIXED_ENGINEERING_SCALE` constants | scale constants are source-controlled |
| `vec_normalize`     | SB3 `VecNormalize(norm_obs=True, norm_reward=False)` running stats | `vec_normalize.pkl` saved next to the checkpoint; evaluator sets `training=False, norm_reward=False` |

Statistics are NEVER updated on evaluation data: `VecNormalize.training`
is forced to False in `rl/evaluate.py` and in the training-side eval
env. Checkpoint reload is unit-tested
(`test_checkpoint_reload_deterministic_predictions`).

Engineering-scale constants (in `rl/normalization.py`) target O(1)
magnitudes across the ten observation entries.

## 8. Exploration controls

`ppo.policy_kwargs.log_std_init` is now set in YAML and overridable via
`--log-std-init`:

| setting | initial std | measured action clipping (random-walk rollout) |
| --- | --- | --- |
| `0.0`  (M2.1 default) | 1.00 | ~40% |
| `-1.2` | 0.302 | ~0% (verified in the smoke run above: `env/ppo_action_clip_frac = 0`) |

Tested by `test_ppo_log_std_init_configurable`. Deterministic
predictions (used in evaluation) ignore this entirely.

**Preserved**: the default remains `log_std_init = 0.0` (M2.1 behaviour).

## 9. Training / evaluation instrumentation

TensorBoard tags now emitted every rollout:

| tag | what |
| --- | --- |
| `reward/{alive,pitch,pitch_rate,position,wheel_speed,action,action_osc}_mean` | mean per-step component over the rollout |
| `env/physical_sat_frac`     | fraction of steps with \|τ\| = 8 Nm |
| `env/ppo_action_clip_frac`  | fraction of steps with \|raw action\| > 1 |
| `env/terminal_penalty_mean` | average terminal penalty when a termination fires |
| `env/terminal_count`        | number of terminations this rollout |
| `rollout/ep_len_std`, `rollout/ep_rew_std` | episode length / return spread |
| `policy/log_std_mean`, `policy/std_mean` | Gaussian policy std (learned log_std) |
| SB3 built-ins | approx_kl, clip_fraction, value_loss, policy_gradient_loss, entropy_loss, explained_variance |

Checkpoint selection: an `EvalCallback` runs 5 deterministic episodes on
a SEPARATE eval environment every `eval_freq` transitions and saves the
best model in `runs/<name>/best/`. Training reward alone is NOT used for
selection.

## 10. Prepared Milestone 2.2B experiment matrix

`rl/configs/experiments_2_2b.yaml` defines **four arms × 3 seeds × 3
budgets = 36 training runs** that CAN be executed next:

| arm | env | reward | obs_norm | log_std_init | note |
| --- | --- | --- | --- | --- | --- |
| **control_original**    | v2 | original | none | 0.0 | longer-training control (ablation-free) |
| **revised_reward**      | v2 | revised | none | 0.0 | single change vs. control |
| **normalized_obs**      | v2 | original | fixed_engineering | 0.0 | single change vs. control |
| **reduced_exploration** | v2 | original | none | −1.2 | single change vs. control |

Seeds: `[42, 43, 44]`. Budgets: `[50 000, 150 000, 500 000]`.

Model selection: best deterministic eval precise_balance_pass_rate on
the held-out eval env, applied to every saved checkpoint.

LQR imitation (DAgger) and residual PPO are explicitly reserved for a
later milestone, as required.

## 11. Remaining known defects / limitations

- **CPU-only**. The RTX 4060 is visible to PyTorch but training a MlpPolicy
  [64,64] is faster on CPU (measured). Enable GPU only for wider nets.
- **SB3 `VecNormalize` not yet exercised end-to-end** on this env (the
  test uses `fixed_engineering`). `vec_normalize` mode is wired through
  the training script but 2.2B runs should verify reload fidelity
  separately.
- **Substep contact logic uses post-step contact state for counter
  updates**. The `both_wheels_off_counter` advances on end-of-step
  state only; brief mid-substep liftoff is REPORTED via
  `substep_events["wheels_off_substep_count"]` but does not advance the
  termination counter. This matches the M2.1 semantics and is deliberate.
- **Precise balance metric assumes flat floor**. The 2.2A grader does not
  model terrain roughness; extending to rough-ground scenarios is out of
  scope.
- **No resource-ceiling enforcement**. Training scripts log RAM / VRAM
  but do not abort on OOM.

## 12. PASS/FAIL recommendation

**PASS**. The pipeline now:

1. preserves the Milestone 2.1 checkpoint-evaluation path (v1 env) while
2. fixing every Codex-identified defect on the forward-looking v2 env,
3. versions every behaviour-affecting change (env, reward, normalization,
   exploration) so 2.2B arms are controlled ablations,
4. includes a precise-balance grader applied identically to LQR and PPO,
5. passes 111 tests, including 20 regression tests that specifically
   catch the old defects.

**Recommend GO** for the Milestone 2.2B controlled training study using
`rl/configs/experiments_2_2b.yaml`. Execute 50k-budget arms first and
report back for intermediate review before launching the 500k budgets.

---

## 13. Reproduction

```bash
# 1. Verify tests
bash scripts/test.sh                    # 71 passed (2 skipped RL files)
bash scripts/test_rl.sh                 # 40 passed

# 2. Reproduce the smoke on the corrected pipeline
.venv-rl/bin/python -m rl.train_ppo --smoke \
    --env-version v2 --reward-variant revised \
    --obs-norm fixed_engineering --log-std-init -1.2 --seed 42
# wall ~ 20 s, nan/inf params = 0, env/terminal_penalty_mean = -20 exactly

# 3. Evaluate an LQR run through the corrected evaluator
.venv-rl/bin/python -m rl.evaluate --lqr-only
# -> LQR: survive 100%, precise_pass 100%, ctrl_force_max_err 0 Nm
```

## 14. Git state

```
af4d76c  milestone-2.1: first PPO pilot (91 tests, PPO vs LQR)
         (tag: milestone-2.1-baseline)
60742a4  milestone-1.6: dynamic equilibrium + LQR controller (71/71 tests)
         (tag: milestone-1.6-baseline)
9cc047d  milestone-1.5: physics + classical balance controller (40/40 tests)
         (tag: milestone-1.5-baseline)
```

Milestone 2.2A changes are uncommitted; commit after Codex sign-off.
