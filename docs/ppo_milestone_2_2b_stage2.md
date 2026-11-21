# Milestone 2.2B Stage 2

## Protocol frozen before production

The primary comparison is precise-balance success at update 37 on
stage2-test-v1, paired by training seed. Report the update-13 to update-37
change within each run, survival and position failures, and continuous
physical metrics. Report selected-best results separately. The training
seed is the experimental unit. The 15 original states are used for
checkpoint selection. The 36 new states are used only for final comparison
of fixed-budget and already-selected models and LQR.

Stage 2 uses fresh CPU PPO runs for control and fixed engineering observation
scaling with seeds 42, 43, and 44. All other settings are inherited from
Stage 1. Each run requests 150,000 transitions and completes 37 updates
or 151,552 transitions. Update 13 is the matched 53,248-transition snapshot.

The independent states cross pitch ±2° and ±4°, torso X offsets of −35,
0 and +35 mm relative to the pitch reset, and pitch rates of −0.12,
0 and +0.12 rad/s. The exact qpos/qvel arrays are frozen under
rl/configs/stage2_test_v1.json. Their canonical state-table SHA-256 is
64c8c60eac0ffc8be12121db372da13e8127b83a226c763707c1cbc39a104bb6.
Each initial state was checked for wheel load, ground penetration, body
support, joint limits, finiteness, and distance from the position limit.
Initial upward loads ranged from 37.92 to 49.71 N per wheel and the deepest
penetration was 0.439 mm. These nominal planar states test signed recovery
and a finer pitch grid. They do not test changes in terrain or hardware.

## Implementation and regression

- The trainer flushes SB3's pending optimizer metrics immediately after each
  single-update learn call. A matched two-update test compared raw sampled
  actions, model parameters, Adam state, and NumPy and Torch RNG state.
  They were identical with and without the flush. The six requested
  optimizer tags and existing physical and reward tags were present at
  both update boundaries in TensorBoard.
- The Stage 1 collector identifies the selected and final artifacts by path
  and checks the final metadata against the completed budget. Its default
  output is the versioned [stage1_collected_v2.json](../runs/stage1_collected_v2.json).
  Re-running the collector requires a fresh output path. The historical
  JSON and checkpoints remain intact.
- The Stage 2 runner filters the matrix to the two approved arms at exactly
  150,000 requested transitions and checks the six identities. It forwards
  the explicit budget and enables failure on any invalid selection
  candidate. Update 13 and 37 are explicitly saved after optimization.
- The evaluator uses the same success grader for the selection and
  independent suites. It adds reporting of maximum pitch within physics
  substeps for comparison. The success criteria and selection suite were
  unchanged. Training and candidate ranking do not import the independent
  suite loader.

Preflight on Ubuntu 22.04 WSL2 with Python 3.13.18, MuJoCo 4.0.1 and
SB3 2.9.2 reproduced **71 physics and 134 RL passes** in a temporary copy
(52.50 s and 35.02 s respectively). The first test pass caught a missing
rollout-result field in the new pitch diagnostic. I fixed it before
rerunning both suites and before production. The
[preflight logs](../runs/stage2_execution.jWYzDG/) include the final suites
and dry run. The existing RL suite also exercised actual tiny PPO training,
physical selection and best-artifact reload. A resolved-config comparison
confirmed the six jobs shared all parameters except observation scaling.

## Execution

All jobs completed sequentially without runner errors or invalid selection
evidence. Total training was **909,312 transitions and 222 completed
rollout/update cycles**. Times below distinguish the trainer's learning
timer from runner elapsed time, which also includes evaluation and artifact
handling.

| Arm | Seed | Run ID | Requested / actual | Updates | Training s | Runner s | Selected update |
|---|---:|---|---:|---:|---:|---:|---:|
| Control | 42 | control_original_s42_4f3989de | 150,000 / 151,552 | 37 | 183.4 | 315.5 | 24 |
| Control | 43 | control_original_s43_12329270 | 150,000 / 151,552 | 37 | 183.5 | 321.0 | 36 |
| Control | 44 | control_original_s44_b8e5dccf | 150,000 / 151,552 | 37 | 192.7 | 305.8 | 10 |
| Scaled | 42 | normalized_obs_only_s42_a18c51ce | 150,000 / 151,552 | 37 | 192.8 | 338.0 | 24 |
| Scaled | 43 | normalized_obs_only_s43_3bef5392 | 150,000 / 151,552 | 37 | 191.2 | 335.8 | 20 |
| Scaled | 44 | normalized_obs_only_s44_b4024367 | 150,000 / 151,552 | 37 | 195.6 | 336.6 | 30 |

All six manifests record the same source hash
`443b24644f9d71a65013523a3790e1c3beb85eb9`, from the Stage 2 working tree
based on commit `fe29340`, and the unchanged MJCF hash
`d02d7cb752932885ad48cf8edb38c6b4ddd80252`. The effective hashes are
`db1b311025826bdaa3c5ca9390399e3266b330a7` (control) and
`1384c7891931ac25dc249128a02bdcea9cae3f3a` (scaled). They match their
corresponding Stage 1 settings. These are manifest hashes. The runner's
arm-spec hashes describe a smaller settings payload. Each of the six
update-13 checkpoints exactly reproduced its corresponding Stage 1
final weights, Adam state, and complete selection-suite episode metrics.
This establishes prefix reproducibility for these fresh runs.

The [runner summary](../runs/experiment_20261121_150758_fd3574c0/summary.json)
links to child logs. The [evaluation record](../runs/stage2_execution.jWYzDG/evaluation.json)
contains the manifests, checkpoint decisions, both suite results by state,
and TensorBoard series. The selection suite fingerprint remains
`422e236993ee4f59d888e3f02414619d5bc37899`.

## Independent test results

Each cell gives **passes / survivors** out of 36, followed by peak
absolute X in millimetres. “Best” is the checkpoint already selected on
the original suite. It was frozen before the first independent evaluation.

| Arm | Seed | Update 13 | Update 37 | Selected best |
|---|---:|---|---|---|
| Control | 42 | 3 / 36 · 419.0 | 36 / 36 · 92.5 | 36 / 36 · 80.4 |
| Control | 43 | 0 / 9 · 2,300.9 | 9 / 36 · 127.1 | 33 / 36 · 109.2 |
| Control | 44 | 0 / 8 · 1,978.5 | 0 / 36 · 231.5 | 3 / 36 · 574.6 |
| Scaled | 42 | 0 / 36 · 647.5 | 36 / 36 · 84.9 | 36 / 36 · 74.6 |
| Scaled | 43 | 9 / 36 · 200.4 | 36 / 36 · 80.4 | 36 / 36 · 74.4 |
| Scaled | 44 | 3 / 36 · 173.5 | 36 / 36 · 75.9 | 36 / 36 · 73.0 |
| LQR | — | — | 36 / 36 · 79.8 | — |

### Matched-budget comparison

Mean ± **sample SD** across the three training seeds. Pitch RMS and
torque RMS are computed per episode, combined by RMS across states within
a seed, then summarized across seeds. Peak X is the worst trajectory per
seed. Short failures contribute pitch RMS from their available samples.
Use survival alongside those RMS numbers.

| Arm / checkpoint | Pass % | Survival % | Peak X, mm | Pitch RMS, ° | Applied torque RMS, N·m |
|---|---:|---:|---:|---:|---:|
| Control 13 | 2.8 ± 4.8 | 49.1 ± 44.1 | 1,566.1 ± 1,006.4 | 4.564 ± 3.840 | 0.514 ± 0.362 |
| Scaled 13 | 11.1 ± 12.7 | 100 ± 0 | 340.5 ± 266.3 | 0.381 ± 0.190 | 0.155 ± 0.022 |
| Control 37 | 41.7 ± 52.0 | 100 ± 0 | 150.4 ± 72.4 | 0.357 ± 0.366 | 0.144 ± 0.018 |
| Scaled 37 | **100 ± 0** | 100 ± 0 | **80.4 ± 4.5** | 0.201 ± 0.073 | 0.165 ± 0.015 |
| Control best | 66.7 ± 50.7 | 100 ± 0 | 254.7 ± 277.4 | 0.206 ± 0.237 | 0.139 ± 0.033 |
| Scaled best | **100 ± 0** | 100 ± 0 | **74.0 ± 0.9** | 0.150 ± 0.099 | 0.225 ± 0.023 |
| LQR | **100** | 100 | 79.8 | **0.008** | **0.115** |

The primary paired update-37 success differences (scaled minus control)
were **0, +75, and +100 percentage points**, with mean **+58.3 points**.
Peak X was lower by **7.6, 46.7, and 155.6 mm**, respectively. All three
scaled seeds passed all states, so the absolute result is not driven by
one seed. The relative pass advantage is driven by control seeds 43 and
44, and the magnitude is uncertain with three seeds. The 36 deterministic
states are a coverage grid, not independent training replications.

From update 13 to 37, control improved by **33, 9, and 0 successes** and
scaling improved by **36, 27, and 33 successes**, in seed order. Peak X
decreased for every seed in both arms. By update 37 all six policies
survived every independent episode, so survival no longer explains the
remaining success gap.

### Physical failure modes

| Arm and seed | Update 13 position breaches | Update 37 position breaches | Update 37 pitch RMS / max, ° | Update 37 torque RMS, N·m |
|---|---:|---:|---:|---:|
| Control 42 | 33 | 0 | 0.101 / 0.359 | 0.127 |
| Control 43 | 36 | 27 | 0.192 / 0.388 | 0.163 |
| Control 44 | 36 | 36 | 0.777 / 1.546 | 0.141 |
| Scaled 42 | 36 | 0 | 0.169 / 0.340 | 0.168 |
| Scaled 43 | 27 | 0 | 0.149 / 0.475 | 0.149 |
| Scaled 44 | 33 | 0 | 0.284 / 0.728 | 0.178 |
| LQR | — | 0 | 0.008 / 0.014 | 0.115 |

Position breaches count measured trajectories outside 100 mm, including
episodes that also terminated or violated pitch. At update 13, control
seeds 43 and 44 had **27 and 28 tilt terminations**. At update 37, seed
43's 27 failures were position-only. Seed 44 exceeded the position bound
in all 36 states and also exceeded the pitch band in 21. No independent
episode in any policy had wheel unloading, a final-window low-load event,
torso or leg support, applied wheel saturation or invalid evidence.
The raw records also include the maximum pitch sampled inside each
control interval.

The scaled policies meet the same binary criterion as LQR on these
states and approach its peak displacement. They still make larger pitch
corrections and use more torque on average. At the final budget their
mean pitch RMS was **0.201°**, about 25 times LQR, and mean applied RMS
torque was **0.165 N·m**, about 43% higher. Their selected checkpoints
trade tighter peak X and lower mean pitch RMS for higher mean torque
than their own final checkpoints. No performance claim extends beyond
the nominal planar suite.

## Original selection suite

Each cell gives passes / survivors out of 15, with maximum absolute X
in millimetres. This suite measures the ranking objective and keeps the
Stage 1 comparison directly reproducible. It remains separate from the
primary test.

| Arm | Seed | Update 13 | Update 37 | Selected best |
|---|---:|---|---|---|
| Control | 42 | 1 / 15 · 403.7 | 15 / 15 · 83.6 | 15 / 15 · 66.1 |
| Control | 43 | 0 / 3 · 2,642.7 | 4 / 15 · 124.7 | 12 / 15 · 105.7 |
| Control | 44 | 0 / 3 · 1,983.5 | 0 / 15 · 257.5 | 2 / 15 · 603.5 |
| Scaled | 42 | 0 / 15 · 601.6 | 15 / 15 · 73.9 | 15 / 15 · 55.5 |
| Scaled | 43 | 1 / 15 · 187.0 | 15 / 15 · 67.5 | 15 / 15 · 55.7 |
| Scaled | 44 | 0 / 15 · 154.5 | 15 / 15 · 60.0 | 15 / 15 · 53.9 |
| LQR | — | — | 15 / 15 · 61.5 | — |

At update 37 the arm means were **42.2% control and 100% scaled**.
Control's seed-44 selector recovered an early update-10 snapshot that
had the same selection behavior as its Stage 1 winner. The late endpoint
had smaller worst X but lost both of those selection passes. Peak
statistics and pass rate therefore answer different questions.
The only nonzero saturation in selection replay was **0.067% of control
steps** for scaled seed 42's selected model. There were no unloading,
body-support or invalid-evidence cases in these replays.

## Training diagnostics

![Training trajectories for critic explained variance, KL, PPO clipping, value, entropy and policy losses, action clipping, physical saturation, episode length, return and position reward](stage2/training_diagnostics.svg)

All six runs recorded the optimizer and custom physical diagnostics at
**37 boundaries**, including the final update. The table shows last-update
or last-rollout values. Return mean is SB3's rolling episode mean.
Return SD is computed across episodes ending within the final rollout,
so these two columns summarize different windows. The raw returns are
not available as individual per-episode rows.

| Arm | Seed | Explained variance | Approx. KL | PPO clip % | Value loss | Gaussian clip / applied saturation % | Episode length | Return mean / SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 42 | −0.039 | 0.0169 | 9.14 | 0.069 | 0.10 / 0.10 | 500 | 463.3 / 1.32 |
| Control | 43 | 0.697 | 0.0144 | 8.82 | 0.138 | 2.56 / 2.56 | 500 | 442.3 / 3.49 |
| Control | 44 | 0.935 | 0.0078 | 7.27 | 1.965 | 31.32 / 31.32 | 453 | 141.1 / 39.56 |
| Scaled | 42 | 0.190 | 0.0095 | 4.69 | 0.022 | 0 / 0 | 500 | 476.4 / 0.77 |
| Scaled | 43 | 0.047 | 0.0061 | 4.69 | 0.016 | 0 / 0 | 500 | 485.0 / 0.47 |
| Scaled | 44 | 0.082 | 0.0094 | 6.18 | 0.022 | 0 / 0 | 500 | 482.3 / 0.76 |

All six final value losses were lower than at update 13. Explained
variance varied substantially. The scaled critics' small final losses
coexist with low explained variance, which is compatible with smaller
return variance and does not demonstrate stronger prediction of
between-state differences. Maximum approximate KL across all updates
was **0.0246** and maximum PPO objective clip fraction was **14.58%**.
Diagnostics were finite and there were no invalid candidates.
The highest final exploration and saturation belonged to control seed
44. This association does not identify a cause of its weak position
regulation. The zero saturation observed in independent evaluation
refers to deterministic inference, separate from stochastic training.

## Decision

**A. Continue standalone PPO by adding matched seeds at the current
151,552-transition evaluation budget.** The scaled arm met the primary
nominal success criterion on every tested seed, with better worst-case
position recovery than the paired controls. More seeds and a separate,
predeclared evaluation on a broader feasible state envelope are more
informative now than increasing the budget to 500k on this saturated
36-state test. Preserve LQR as the physical reference and track pitch
and torque headroom when success rates tie. I would defer changing the
objective, imitation and residual PPO until a broader fixed-budget
comparison shows which failures remain.

This result covers one planar model, one physical parameter set, and
three matched seeds. PPO approaches LQR in task success and peak X on
these states while retaining a substantial pitch RMS gap. The present
data do not establish robustness to roll, payloads, terrain, control
timing changes, or hardware transfer. No follow-up jobs were launched.

## Reproduction for independent review

All **12 fixed-budget checkpoints** were also reloaded through the public
evaluator. Its original-suite pass count, peak X, pitch RMS and torque
RMS agreed with the comparison script to within 1e-12. See the
[public replay records](../runs/stage2_execution.jWYzDG/public_replay/)
and [replay completion log](../runs/stage2_execution.jWYzDG/public_replay.log).

The following commands check the plan and reproduce the evaluation from
existing artifacts. Use a new destination for each report because the
collector and evaluator open output files exclusively.

```bash
env -u PYTHONPATH .venv-rl/bin/python -m rl.run_experiment --run-stage 2 --dry-run
.venv-rl/bin/python scripts/_collect_stage1.py --out /tmp/stage1_collected_v2_review.json
env -u PYTHONPATH MUJOCO_GL=disable .venv-rl/bin/python -m scripts.evaluate_stage2 \
  runs/experiment_20261121_150758_fd3574c0/summary.json --out /tmp/stage2_review.json
.venv-rl/bin/python docs/stage2/plot_diagnostics.py /tmp/stage2_review.json /tmp/stage2_review.svg
```
