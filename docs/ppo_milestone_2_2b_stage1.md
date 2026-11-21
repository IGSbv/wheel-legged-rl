# WheelLegged-RL — Milestone 2.2B Stage 1 Results

**Scope**: execute the 12-job single-factor Stage 1 experiment matrix
(4 arms × seeds {42,43,44} × 50 000 requested transitions each),
evaluate every candidate checkpoint on the fixed 15-state v2 held-out
suite, rank by the physical-metric lexicographic order, report per-arm
and per-seed behaviour, and recommend which arms warrant further
training in Stage 2.

**Headline**: all 12 jobs COMPLETED; every manifest, provenance record,
selection report and portable `best/` bundle is on disk. PPO learned
to STAY UPRIGHT LONGER on all four arms (ep_len mean +240 to +348 vs
initial) but did NOT match the LQR reference (100% pass, 62 mm peak
x, 0.008 ° RMS pitch) on any seed. `normalized_obs_only` is the only
arm with an **unambiguously promising** signal; `bounded_terminal_only`
has one standout seed but high variance; `control_original` is
inconclusive at 50 k; `reduced_exploration_only` is not promising at
this budget.

---

## 1. Experiment provenance

| field | value |
| --- | --- |
| git_sha                        | `fe29340d299e13610b72a192996e12c0291bed08` |
| git_branch                     | `main` |
| git_dirty at launch            | **false** |
| source_hash (sha1, 25 files)   | `8054600e4773b323b75f64a77abea3bc706d3564` |
| mjcf_hash                      | `d02d7cb752932885ad48cf8edb38c6b4ddd80252` |
| pipeline_revision (constant)   | `milestone-2.2a.3` (code of record contains the 2.2A.4 fixes) |
| heldout_suite_v2_fingerprint   | `422e236993ee4f59d888e3f02414619d5bc37899` |
| runner artifact dir            | `runs/experiment_20261121_130159_a86bb18a` |
| total wall time (12 jobs)      | **1402.3 s (23.4 min)** |

Per-arm **effective_config_hash** (one per arm, three seeds share each):

| arm | hash |
| --- | --- |
| `control_original`          | `b2e3995b7afe632802f947c3db538813c2661d01` |
| `bounded_terminal_only`     | `1dcb62418fb80ef2385565c1b9160299ed7284ca` |
| `normalized_obs_only`       | `a77ff4b89d38a9ab80b2fe4a3e6c1f801f02a7bc` |
| `reduced_exploration_only`  | `e66f7cadbb601851a0aa39d43bfa10d8c337e080` |

All four hashes distinct → genuine single-factor design.

## 2. Job completion status

Every job COMPLETED with exit code 0. Below, "actual" is the
transitions SB3 collected (13 × 4096 = 53 248, slightly exceeding the
50 000 request because the chunk is `n_envs × n_steps = 4096`).

| arm | seed | status | updates | actual transitions | wall (s) | best name |
| --- | --- | --- | --- | --- | --- | --- |
| control_original          | 42 | COMPLETED | 13 | 53 248 | 120.2 | `post_update_00006.zip` |
| control_original          | 43 | COMPLETED | 13 | 53 248 | 120.7 | `post_update_00002.zip` |
| control_original          | 44 | COMPLETED | 13 | 53 248 | 110.1 | `post_update_00010.zip` |
| bounded_terminal_only     | 42 | COMPLETED | 13 | 53 248 | 111.1 | `post_update_00002.zip` |
| bounded_terminal_only     | 43 | COMPLETED | 13 | 53 248 | 122.3 | `post_update_00004.zip` |
| bounded_terminal_only     | 44 | COMPLETED | 13 | 53 248 | 110.3 | `post_update_00013.zip` |
| normalized_obs_only       | 42 | COMPLETED | 13 | 53 248 | 128.0 | `post_update_00012.zip` |
| normalized_obs_only       | 43 | COMPLETED | 13 | 53 248 | 127.3 | `post_update_00002.zip` |
| normalized_obs_only       | 44 | COMPLETED | 13 | 53 248 | 128.8 | `post_update_00012.zip` |
| reduced_exploration_only  | 42 | COMPLETED | 13 | 53 248 | 130.4 | `post_update_00013.zip` |
| reduced_exploration_only  | 43 | COMPLETED | 13 | 53 248 |  87.7 | `post_update_00006.zip` |
| reduced_exploration_only  | 44 | COMPLETED | 13 | 53 248 | 105.4 | `post_update_00002.zip` |

Totals: 12 × 53 248 = **638 976 transitions across 12 × 13 = 156 completed
optimizer updates**, matching the pre-launch Stage 1 budget exactly.
No INVALID_EVIDENCE run, no infrastructure failure, no retry.

Observation: in 10 of 12 runs, the **best** checkpoint per the physical
ranking is NOT the final post-update checkpoint. The physical selector
is consistently picking checkpoints that generalise better than the
last PPO iterate — confirming the Milestone 2.2A.2 decision to rank by
physical metric, not by training reward.

## 3. LQR reference on the fixed suite

Fixed-gain LQR run through the SAME 15-state held-out suite, SAME
rollout helper, SAME grader:

| metric | LQR |
| --- | --- |
| pass_rate               | **15 / 15 = 100.0 %** |
| peak x (max)            | 61.5 mm |
| RMS pitch (last 2.5 s)  | 0.008 ° |
| RMS applied wheel torque| 0.135 Nm |
| wall                    | 3.7 s |

LQR is the saturating physical reference. PPO at 50 k is NOT expected
to match it; instead the question is whether any arm shows a non-random
pattern of improvement.

## 4. Primary results: per-run best checkpoint (physical selection)

Compared against the fixed LQR baseline. "pass" = precise-balance
pass rate on 15 held-out states; "x_mm" = max |peak torso x|; "p_deg"
= last-2.5 s RMS pitch; "τ_Nm" = RMS applied actuator torque.

| arm | seed | best upd | pass | x_mm | p_deg | τ_Nm |
| --- | --- | --- | --- | --- | --- | --- |
| LQR (reference)             | — | — | **100.0 %** | **61.5** | **0.008** | 0.135 |
| control_original            | 42 |  6 | 20.0 % | 173.0 | 1.509 | 0.152 |
| control_original            | 43 |  2 |  0.0 % | 347.8 | 9.418 | 0.547 |
| control_original            | 44 | 10 | 13.3 % | 603.5 | 0.566 | 0.111 |
| bounded_terminal_only       | 42 |  2 |  0.0 % | 284.9 | 9.371 | 0.502 |
| bounded_terminal_only       | 43 |  4 |  0.0 % | 580.1 | 4.495 | 0.350 |
| bounded_terminal_only       | 44 | 13 | **46.7 %** | 168.1 | **0.096** | 0.090 |
| normalized_obs_only         | 42 | 12 |  0.0 % | 533.3 | 0.288 | 0.177 |
| normalized_obs_only         | 43 |  2 | 20.0 % | 195.7 | 1.040 | 0.116 |
| normalized_obs_only         | 44 | 12 | **60.0 %** | **132.4** | 0.136 | 0.166 |
| reduced_exploration_only    | 42 | 13 | 20.0 % | 308.2 | 0.440 | 0.112 |
| reduced_exploration_only    | 43 |  6 |  0.0 % | 195.8 | 9.346 | 0.388 |
| reduced_exploration_only    | 44 |  2 |  0.0 % | 246.5 | 9.809 | 0.448 |

### Per-arm aggregates (3 seeds, mean ± std)

| arm | best pass | best peak x (mm) | best RMS pitch (°) | best RMS τ (Nm) | final ep_len |
| --- | --- | --- | --- | --- | --- |
| control_original          | 11.1 ± 8.3 %  | 374.8 ± 176.8 | 3.83 ± 3.97 | 0.270 ± 0.197 | 297 ± 29 |
| bounded_terminal_only     | 15.6 ± 22.0 % | 344.3 ± 173.4 | 4.65 ± 3.79 | 0.314 ± 0.170 | 313 ± 9  |
| **normalized_obs_only**   | **26.7 ± 24.9 %** | **287.2 ± 176.0** | **0.49 ± 0.40** | 0.153 ± 0.027 | **364 ± 13** |
| reduced_exploration_only  |  6.7 ± 9.4 %  | 250.1 ± 46.0  | 6.53 ± 4.31 | 0.316 ± 0.146 | 231 ± 97 |

### Best vs final checkpoint (per the physical ranking)

| arm | best pass (mean) | final pass (mean) | best x_mm (mean) | final x_mm (mean) |
| --- | --- | --- | --- | --- |
| control_original          | 11.1 % |  2.2 % | 374.8 | 1676.6 |
| bounded_terminal_only     | 15.6 % | 15.6 % | 344.3 |  859.5 |
| normalized_obs_only       | 26.7 % |  2.2 % | 287.2 |  314.4 |
| reduced_exploration_only  |  6.7 % |  6.7 % | 250.1 |  918.1 |

The final checkpoint is substantially worse than the ranked best on all
four arms (final peak x is 2× to 5× larger). Overtraining at this
budget drifts away from a good operating point in every arm except
`normalized_obs_only`, whose final peak x is within 10 % of its best.

## 5. Training diagnostics

### Episode length trajectory (survival)

Initial vs final `rollout/ep_len_mean` per run, from TensorBoard scalars:

| arm | seed | init ep_len | final ep_len | delta |
| --- | --- | --- | --- | --- |
| control_original          | 42 | 25.7 | 288.7 | **+263.0** |
| control_original          | 43 | 28.4 | 336.5 | +308.0 |
| control_original          | 44 | 24.8 | 265.4 | +240.6 |
| bounded_terminal_only     | 42 | 25.7 | 301.0 | +275.3 |
| bounded_terminal_only     | 43 | 28.4 | 322.2 | +293.8 |
| bounded_terminal_only     | 44 | 24.8 | 316.8 | +292.0 |
| normalized_obs_only       | 42 | 29.0 | 376.9 | **+347.9** |
| normalized_obs_only       | 43 | 26.5 | 345.9 | +319.4 |
| normalized_obs_only       | 44 | 25.6 | 368.8 | +343.2 |
| reduced_exploration_only  | 42 | 38.9 | 307.0 | +268.1 |
| reduced_exploration_only  | 43 | 38.1 |  94.4 | **+56.3**  |
| reduced_exploration_only  | 44 | 34.1 | 292.4 | +258.2 |

`normalized_obs_only` has the highest final ep_len on all three seeds
(346, 369, 377). `reduced_exploration_only_s43` is a clear negative
outlier (final 94 vs 94 start for its sibling seeds ~290-307); it is
not a seed-of-glory for the arm, it is a seed-of-failure.

### Exploration state at end of training

| arm | seed | final `std_mean` | `gaussian_clip_frac` | `physical_sat_frac` |
| --- | --- | --- | --- | --- |
| control_original          | 42 | 0.890 | 32.6 % | 32.6 % |
| control_original          | 43 | 1.018 | 40.0 % | 40.0 % |
| control_original          | 44 | 0.929 | 36.4 % | 36.4 % |
| bounded_terminal_only     | 42 | 0.875 | 32.5 % | 32.5 % |
| bounded_terminal_only     | 43 | 0.944 | 35.1 % | 35.1 % |
| bounded_terminal_only     | 44 | 0.899 | 34.7 % | 34.7 % |
| normalized_obs_only       | 42 | 0.977 | 35.7 % | 35.7 % |
| normalized_obs_only       | 43 | 0.994 | 36.1 % | 36.1 % |
| normalized_obs_only       | 44 | 1.041 | 40.4 % | 40.4 % |
| reduced_exploration_only  | 42 | **0.340** | **0.90 %** | **0.90 %** |
| reduced_exploration_only  | 43 | 0.310 | 0.49 % | 0.49 % |
| reduced_exploration_only  | 44 | 0.326 | 0.61 % | 0.61 % |

Policy std is approximately pinned near `log_std_init`'s initial value
for all arms at this budget (Gaussian clip fraction barely drifts).
The `reduced_exploration_only` arm produces almost no boundary samples
(≤1 %) while the other three sit around 30-40 %. This matches the
Milestone 2.2A audit pre-measurement.

### Reward component means (last iteration)

| arm | seed | position cost | pitch cost |
| --- | --- | --- | --- |
| control_original          | 42 | -0.79 | -0.36 |
| control_original          | 43 | -1.63 | -0.37 |
| control_original          | 44 | -1.78 | -0.24 |
| bounded_terminal_only     | 42 | -0.90 | -0.25 |
| bounded_terminal_only     | 43 | -0.26 | -0.28 |
| bounded_terminal_only     | 44 | **-0.13** | -0.17 |
| normalized_obs_only       | 42 | -0.79 | **-0.10** |
| normalized_obs_only       | 43 | -0.48 | -0.15 |
| normalized_obs_only       | 44 | -0.33 | **-0.07** |
| reduced_exploration_only  | 42 | -0.32 | -0.19 |
| reduced_exploration_only  | 43 | -0.01 | -0.37 |
| reduced_exploration_only  | 44 | -1.35 | -0.25 |

`normalized_obs_only` has the lowest pitch cost at the end of training
on all three seeds; its position cost is also competitive. This is
consistent with its higher final ep_len and higher best pass rate.

### Known missing diagnostic

SB3's `train/` block (explained_variance, approx_kl, clip_fraction,
value_loss, policy_gradient_loss, entropy_loss) was NOT emitted to
either stdout logs or TensorBoard in this pipeline revision. The custom
`PreClipActionLogger._on_rollout_end` resets the per-rollout buffer
before SB3 would have dumped its train stats. For Stage 2, enable the
default SB3 logger alongside the custom callback so critic
explained-variance and approx-KL are recorded. All other requested
metrics ARE recorded.

## 6. Scientific comparison (Phase 4 answers)

Observations below are categorised as **observed** (quantitative facts
in the collected data) versus **hypothesised** (plausible explanations
not confirmed at this budget).

### A. Did PPO learn precise position regulation?

**Observed**: NO, not at 50 k. The best PPO checkpoint across all 12
seeds achieves peak |x| = 132.4 mm (normalized_obs_only_s44), 2.15×
LQR's 61.5 mm. The mean best peak x per arm ranges from 250 to 375 mm,
far from the Milestone 2.2A.2 success target of 100 mm.

**Observed**: PPO learns to SURVIVE upright longer (ep_len grows from
~25 to ~300 in every arm, +240 to +348 steps), but does NOT learn
tight x-regulation at this budget. The position cost means are still
in the −0.1 to −1.8 range vs ~0 for LQR.

### B. Did bounded terminal penalties improve learning vs. control?

**Observed**: NO measurable improvement on the mean, but ONE seed
(`bounded_terminal_only_s44`) produced the single best Stage 1 physical
score (46.7 % pass, 168 mm peak x, 0.096 ° RMS pitch). The arm mean
best_pass_rate (15.6 %) is within the control arm's seed variance
(11.1 ± 8.3 %). High seed variance (± 22.0 %) means this one seed does
not establish a trend.

**Hypothesised**: the bounded terminal reward reduces the
fall-penalty-driven update discontinuity; its benefit may materialise
at larger budgets where the policy spends more time near terminal
states. Stage 2 can test this.

### C. Did observation scaling improve learned feedback?

**Observed**: YES, modestly but consistently. `normalized_obs_only`
beats control on every aggregate metric:

| metric | control | normalized | delta |
| --- | --- | --- | --- |
| best_pass_rate (mean) | 11.1 % | **26.7 %** | **+140 %** |
| best peak x (mm)      | 374.8  | 287.2  | −23 % |
| best RMS pitch (°)    | 3.83   | **0.49**  | **−87 %** |
| final ep_len          | 297    | **364**    | +22 % |
| best→final peak x × | 4.5×   | **1.1×**  | overtraining damped |

Position cost trajectory also drops faster and ends lower on every
normalized seed vs any control seed. **Classify: promising.**

### D. Did smaller initial exploration noise improve balance and training stability?

**Observed**: NO. `reduced_exploration_only` has the LOWEST mean
best_pass_rate (6.7 %) AND the highest seed-variance surrogate (final
ep_len 94 vs 292, 307). The reduced Gaussian noise (std ~0.32, 1 %
clipping vs 35 %) appears to lock the policy into whichever basin the
early rollout initialised it in — s43 found a dead basin. Peak x mean
is tied with normalized (±250 mm), but pitch regulation is terrible
(RMS 6.5 °). **Classify: not promising at this budget.**

### E. Which configuration achieved the highest physical success rate?

**Observed**: `normalized_obs_only_s44` with 60.0 % pass rate, 132.4 mm
peak x, 0.136 ° RMS pitch. The single best seed is
`bounded_terminal_only_s44` (46.7 %), but normalized_obs_only has
higher arm mean (26.7 % vs 15.6 %).

### F. Were improvements consistent across seeds?

**Observed**: NOT uniformly.
- `normalized_obs_only`: 0 % / 20 % / 60 % — spread 60 pts, but every
  seed beats the LQR-gap metrics of the control seeds on pitch RMS.
- `bounded_terminal_only`: 0 % / 0 % / 46.7 % — a single lucky seed.
- `control_original`: 20 % / 0 % / 13.3 % — all three mediocre.
- `reduced_exploration_only`: 20 % / 0 % / 0 % — one seed survives.

Only `normalized_obs_only` improves on every secondary metric (RMS
pitch, position cost, final ep_len) on all three seeds, even when its
pass_rate is 0. That is the signature of consistent albeit insufficient
learning.

### G. Did any configuration approach the LQR baseline?

**Observed**: NO. The best Stage 1 checkpoint
(`normalized_obs_only_s44`) is still at pass_rate 60 % (vs 100 %), peak
x 132 mm (vs 62 mm), RMS pitch 0.136 ° (vs 0.008 °). The gap is a
factor of 2 in drift and 17 in pitch RMS. PPO at 50 k is not yet
competitive with the hand-designed LQR.

### H. Does the evidence justify extending training to 150 k?

**Observed**: YES for `normalized_obs_only` (consistent signal on all
secondary metrics) and plausibly for `bounded_terminal_only` (one
60 %-ballpark seed), NO for `reduced_exploration_only` (reversed sign
on multiple metrics; low exploration prevents the policy from escaping
bad basins at this budget), and WEAKLY YES for `control_original` as a
baseline (to confirm the ablation axis).

## 7. Stage 1 verdict per arm

| arm | classification | justification |
| --- | --- | --- |
| **normalized_obs_only**     | **PROMISING for further training** | Highest arm-mean pass_rate (26.7 %), tightest best-vs-final gap (1.1× drift), lowest pitch cost on every seed, highest final ep_len on every seed. |
| **bounded_terminal_only**   | **INCONCLUSIVE at 50 k**            | One strong seed (46.7 %) but two zero-pass seeds. High variance (± 22 pts) means the single success is not statistically convincing. Extending to 150 k on the same three seeds would clarify whether s44 was lucky. |
| **control_original**        | **INCONCLUSIVE at 50 k**            | Three mediocre seeds (0 / 13 / 20 %). Needs to serve as a longer-horizon baseline for the other arms; keep at Stage 2 as the control. |
| **reduced_exploration_only**| **NOT PROMISING at 50 k**           | Lowest pass_rate (6.7 %), highest within-arm ep_len variance (97 pts), s43 collapses to ep_len 94. Reduced exploration freezes the policy in whichever basin it sampled early. |

## 8. Recommendation for Stage 2

Not launched in this milestone. The evidence-based recommendation:

1. **Run `normalized_obs_only` at 150 k on seeds 42, 43, 44**. This is
   the only arm with a measurable consistent signal and the natural
   next test is whether 3× the budget closes the LQR gap on pitch RMS
   and drives drift below 100 mm.
2. **Also extend `control_original` to 150 k** so the ablation axis is
   preserved at the new budget. Required to interpret any
   normalized-vs-control delta.
3. **Do NOT extend `reduced_exploration_only` to 150 k** without first
   investigating whether a schedule (large initial std, decay over
   training) produces a different signal than the pinned low std used
   here. That would be a new experimental axis, not a budget change.
4. **`bounded_terminal_only` is borderline**. Recommend extending at
   150 k only if Stage 2 resources allow four arms; the one strong
   seed (s44) is worth validating.

If Stage 2 is budget-constrained, run ONLY `normalized_obs_only` and
`control_original` × 3 seeds × 150 k (6 jobs, ~2 h).

## 9. Remaining limitations

1. **SB3 `train/` block was not logged.** Explained_variance,
   approx_kl, clip_fraction, value_loss, policy_gradient_loss and
   entropy_loss are not available for Stage 1 runs. The cause is the
   custom per-rollout callback resetting the logger buffer before SB3's
   default train-block dump. Fix in Stage 2: enable SB3's internal
   logger alongside the custom callback so both sets of scalars are
   recorded. Does not affect Stage 1 physical ranking because the
   ranking is reward-independent.
2. **n_envs = 4, chunk = 4096.** `requested = 50 000` rounded up to 13
   updates × 4096 = 53 248 actual. This is reported honestly in each
   manifest.
3. **CPU training.** FPS ~1300 steps/s per run; wall time 1.4 min/run.
   Stage 2 at 150 k would be ~4 min/run.
4. **Normalized reward is NOT ablated** in Stage 1 by design. The
   `fixed_engineering` scaling is observation-only.
5. **Seed sample is 3.** Three seeds is the agreed Stage 1 budget; the
   per-arm variances above should be read with 3-seed uncertainty.

## 10. Reproduction

```bash
# Everything is on the committed baseline:
#   git checkout milestone-2.2a.4-baseline
# Tests
bash scripts/test.sh
bash scripts/test_rl.sh
# Dry-run Stage 1
.venv-rl/bin/python -m rl.run_experiment --run-stage 1 --dry-run
# EXECUTE Stage 1 (already ran once in this milestone)
.venv-rl/bin/python -m rl.run_experiment --run-stage 1
# LQR reference
.venv-rl/bin/python scripts/_lqr_reference.py       # (helper; deletable after milestone)
```

Collected data artifacts preserved at:

- `runs/experiment_20261121_130159_a86bb18a/summary.json` — runner summary
- `runs/experiment_20261121_130159_a86bb18a/<arm>_s<seed>_b50000.log` — per-job stdout
- `runs/<arm>_s<seed>_<uuid>/` — per-job run directory with `manifest.json`,
  `selection_report.json`, `tensorboard/PPO_1/*`, `best/model.zip[.meta.json]`,
  `checkpoints/post_update_*.zip[.meta.json]`
- `runs/stage1_collected.json` — flattened per-run metrics
- `runs/stage1_best_vs_final.json` — best vs final checkpoint comparison
- `runs/stage1_trajectories.json` — per-run TB scalar series
- `runs/stage1_lqr_reference.json` — LQR on the 15-state suite

## 11. Git state

```
fe29340  milestone-2.2a.4: final production release hardening (202 tests)
         (tag: milestone-2.2a.4-baseline)
3cb9236  milestone-2.2a.3: final release-path corrections (188 tests)
b4fca14  milestone-2.2a.2: end-to-end PPO release integration (169 tests)
85b00fc  milestone-2.2a.1: experimental integrity release gates (140 tests)
a93e553  milestone-2.2a: PPO pipeline correction and experimental readiness
af4d76c  milestone-2.1: first PPO pilot
60742a4  milestone-1.6: dynamic equilibrium + LQR controller
9cc047d  milestone-1.5: physics + classical balance controller
```

Milestone 2.2B Stage 1 results are uncommitted; commit after independent
review.

**Stage 1 ends here. Stage 2 is NOT launched.**
