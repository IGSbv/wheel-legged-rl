# Milestone 2.2B Stage 3 — Replication and robustness

## Protocol frozen before training

Stage 2 source checkpoint is `d47fe8c`. Historical training and evaluation
artifacts remain at their original paths. Stage 3 adds five matched seeds
(45–49) to the two existing arms, for ten fresh jobs requesting 150,000
transitions apiece. All settings affecting learning stay fixed. The only
arm difference is fixed engineering observation scaling. The trainer saves
post-update checkpoints at 53,248 and 151,552 transitions. Per-environment
SB3 Monitor CSVs preserve individual episode returns and lengths.

The original 15-state selection suite remains the sole selection criterion.
The 36-state Stage 2 suite is a compatibility check. Stage 3 uses the new
64-state robustness suite for its primary comparison. Its frozen canonical
state-table SHA-256 is
`e961a96afe7b124750f866ba1da8978251da883d983ec8d20948245cb99dd2a4`.
The model, reward, action timing, and physical success grader are unchanged.
The exact qpos, qvel and labels are in
[stage3_robustness_v1.json](../rl/configs/stage3_robustness_v1.json).

| 32-state group | Pitch | Absolute initial torso X | Pitch rate | Wheel axle longitudinal speed | Target tread slip |
|---|---|---|---|---|---|
| Nominal | ±2°, ±4° | ±35 mm | ±0.12 rad/s | ±0.12 m/s | 0 |
| Stress | ±5°, ±6° | ±65 mm | ±0.28 rad/s | ±0.26 m/s | ±0.025 m/s, sign of pitch rate |

Each pitch crosses both position, pitch-rate and speed signs. The velocity
construction sets axle vertical velocity to zero and uses the wheel point
Jacobian to initialize rolling or the prescribed small slip. Initial wheel
loads were 40.56–46.25 N for nominal and 48.15–56.48 N for stress, with
maximum contact penetration of 0.439 and 0.712 mm respectively. All states
were finite, inside joint limits and supported by both wheels without body
contact. Nominal is moderate within the validated planar model, although its
velocity starts are outside PPO's training reset distribution. Stress is
a stronger out-of-distribution challenge. Both groups use the same physical
thresholds and remain separate in analysis.

The primary comparison uses final checkpoints at 151,552 transitions, paired
by training seed. The five new pairs are the replication cohort. All eight
pairs provide a combined descriptive estimate. The 32-state nominal and
stress rates are reported separately, with equal weighting in the combined
64-state rate. Stage 2 policies, new policies and LQR are evaluated only
after all new training and selection decisions are frozen. The robustness
outcomes cannot feed back into selection, reset definitions or hyperparameters.

## Implementation and preflight

- The archived Stage 2 source was committed before implementation. Stage 3
  evaluation, its exact suite, and the training dispatch configuration were
  committed as `0a56ff1` before the first new job. The evaluation script
  SHA-256 is `260112b0aefefb57618401c6c7e51fbc8529a84a5f0a8a696f1e48c819e771de`.
  The unchanged success grader SHA-256 is
  `894bb9a0b268be6cfa3ebb564ec24a63ebffebcfe145586324991a3ab319a352`.
- Fresh PPO training uses the validated Stage 2 loop and adds only Monitor
  CSV output per environment. The existing checkpoint pairing and logger
  regression tests passed. Historical final model pairing was checked for
  all six prior artifacts before launch.
- Full headless preflight reproduced **71 physics tests in 55.36 s** and
  **136 RL tests in 41.30 s**. Dry-run listed exactly ten jobs, each
  forwarding `--total-timesteps 150000` and the strict candidate-evidence
  gate. All effective training settings matched their Stage 2 counterparts.
  There was about 14 GiB available memory and 891 GiB free on disk.
- Nominal acceptance requires a complete five-second horizon, no torso or
  leg floor support, at most 100 mm absolute torso X, at most 1° absolute
  pitch over the final 2.5 s, and at least 3.924 N per wheel throughout that
  window. Invalid evidence is a separate outcome. The same gates apply to
  stress experiments to make the loss of margin visible.

## Statistical method

Each arm/seed yields one pass rate per suite. The paired difference is
scaled minus control at the same seed and budget. Between-seed variability
uses sample standard deviations. Approximate 95% paired t intervals
assume independent seed pairs and a roughly normal sampling distribution
of their mean. They are descriptive with five or eight pairs and bounded,
discrete rates. Exact two-sided sign-flip values are an additional
sensitivity summary under a symmetric paired null; neither calculation
treats deterministic episodes as independent training runs. No tests
were used to adapt the planned comparisons.

## Execution records

The [runner summary](../runs/experiment_20261121_193412_62203918/summary.json) records ten completed jobs.
The [full evaluation](../runs/stage3_execution.wQZGwR/evaluation.json) links the manifests, checkpoints, telemetry and per-state verdicts.
The [statistical results](../runs/stage3_execution.wQZGwR/analysis.json) contain all rates, continuous metrics and paired intervals.

| Arm | Seed | Manifest | Training s | Runner s | Selected update | Logged episodes |
|---|---:|---|---:|---:|---:|---:|
| Control | 45 | [control_original_s45_f61a533e](../runs/control_original_s45_f61a533e/manifest.json) | 213.8 | 363.6 | 37 | 884 |
| Control | 46 | [control_original_s46_ef2b1502](../runs/control_original_s46_ef2b1502/manifest.json) | 211.9 | 359.7 | 36 | 802 |
| Control | 47 | [control_original_s47_4f989a8e](../runs/control_original_s47_4f989a8e/manifest.json) | 212.6 | 353.9 | 28 | 780 |
| Control | 48 | [control_original_s48_a906ded8](../runs/control_original_s48_a906ded8/manifest.json) | 213.0 | 366.1 | 37 | 782 |
| Control | 49 | [control_original_s49_83cfd293](../runs/control_original_s49_83cfd293/manifest.json) | 210.8 | 358.3 | 34 | 742 |
| Scaled | 45 | [normalized_obs_only_s45_91165bfe](../runs/normalized_obs_only_s45_91165bfe/manifest.json) | 203.5 | 342.7 | 36 | 661 |
| Scaled | 46 | [normalized_obs_only_s46_2a88ccd7](../runs/normalized_obs_only_s46_2a88ccd7/manifest.json) | 195.1 | 339.7 | 26 | 639 |
| Scaled | 47 | [normalized_obs_only_s47_0a6086c2](../runs/normalized_obs_only_s47_0a6086c2/manifest.json) | 187.4 | 326.6 | 28 | 660 |
| Scaled | 48 | [normalized_obs_only_s48_630f5224](../runs/normalized_obs_only_s48_630f5224/manifest.json) | 187.0 | 324.7 | 26 | 651 |
| Scaled | 49 | [normalized_obs_only_s49_3f6bcffb](../runs/normalized_obs_only_s49_3f6bcffb/manifest.json) | 197.9 | 353.9 | 34 | 645 |

## Paired physical results

Final checks use update 37 for both arms. Pass counts are out of 36 for compatibility and out of 32 for each robustness group. The last column is the paired success-rate difference in percentage points on all 64 robustness states.

| Seed | Cohort | Compatibility C / scaled | Nominal C / scaled | Stress C / scaled | Combined scaled − C, pp |
|---:|---|---:|---:|---:|---:|
| 42 | Stage 2 | 36 / 36 | 23 / 16 | 11 / 4 | -21.9 |
| 43 | Stage 2 | 9 / 36 | 4 / 26 | 2 / 9 | +45.3 |
| 44 | Stage 2 | 0 / 36 | 0 / 22 | 0 / 4 | +40.6 |
| 45 | New | 36 / 36 | 28 / 28 | 16 / 12 | -6.2 |
| 46 | New | 34 / 24 | 21 / 6 | 9 / 0 | -37.5 |
| 47 | New | 36 / 36 | 23 / 20 | 8 / 4 | -10.9 |
| 48 | New | 36 / 33 | 25 / 15 | 9 / 4 | -23.4 |
| 49 | New | 36 / 36 | 27 / 24 | 10 / 9 | -6.2 |

| Cohort | Group | Control mean ± SD, % | Scaled mean ± SD, % | Paired delta, pp | Approx. 95% CI, pp |
|---|---|---:|---:|---:|---:|
| New five | compatibility | 98.9 ± 2.5 | 91.7 ± 14.4 | -7.2 | [-22.2, +7.7] |
| New five | nominal | 77.5 ± 8.9 | 58.1 ± 26.7 | -19.4 | [-43.2, +4.4] |
| New five | stress | 32.5 ± 10.0 | 18.1 ± 14.7 | -14.4 | [-25.6, -3.2] |
| New five | combined | 55.0 ± 8.8 | 38.1 ± 20.5 | -16.9 | [-33.6, -0.1] |
| All eight | compatibility | 77.4 ± 40.7 | 94.8 ± 11.7 | +17.4 | [-20.1, +54.8] |
| All eight | nominal | 59.0 ± 33.5 | 61.3 ± 22.3 | +2.3 | [-34.0, +38.7] |
| All eight | stress | 25.4 ± 15.8 | 18.0 ± 12.1 | -7.4 | [-21.7, +6.8] |
| All eight | combined | 42.2 ± 24.2 | 39.6 ± 16.8 | -2.5 | [-27.6, +22.5] |

### Combined robustness over training and selection

| Cohort | Checkpoint | Control pass % | Scaled pass % | Control survival % | Scaled survival % |
|---|---|---:|---:|---:|---:|
| New five | update13 | 1.9 | 8.1 | 75.3 | 100.0 |
| New five | final | 55.0 | 38.1 | 100.0 | 96.9 |
| New five | best | 64.4 | 63.4 | 100.0 | 100.0 |
| All eight | update13 | 1.6 | 6.1 | 63.9 | 100.0 |
| All eight | final | 42.2 | 39.6 | 100.0 | 98.0 |
| All eight | best | 53.3 | 61.1 | 100.0 | 100.0 |

### Final physical metrics across all eight seeds

Means of seed summaries. Peak X takes the maximum across the states for each seed before averaging. Pitch and torque are per-episode RMS combined by RMS across states within a seed. Pitch failures here are the final-window gate violations reported by the grader. Early falls are counted separately under survival.

| Group | Policy | Survival % | X failures % | Pitch failures % | Peak X, mm | Pitch RMS, ° | Applied torque RMS, N·m | Saturation % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| compatibility | Control | 100.0 | 22.6 | 7.3 | 112.3 | 0.209 | 0.153 | 0.000 |
| compatibility | Scaled | 100.0 | 5.2 | 0.0 | 89.8 | 0.142 | 0.157 | 0.000 |
| compatibility | LQR | 100.0 | 0.0 | 0.0 | 79.8 | 0.008 | 0.115 | 0.000 |
| nominal | Control | 100.0 | 41.0 | 7.4 | 186.7 | 0.298 | 0.155 | 0.000 |
| nominal | Scaled | 100.0 | 38.7 | 3.9 | 196.5 | 0.300 | 0.158 | 0.000 |
| nominal | LQR | 100.0 | 0.0 | 0.0 | 85.1 | 0.008 | 0.187 | 0.000 |
| stress | Control | 100.0 | 74.6 | 26.6 | 400.0 | 0.660 | 0.260 | 0.019 |
| stress | Scaled | 96.1 | 82.0 | 32.8 | 496.9 | 1.023 | 0.291 | 0.007 |
| stress | LQR | 100.0 | 37.5 | 0.0 | 170.3 | 0.010 | 0.355 | 0.075 |

Each new run collected **151,552 transitions in 37 updates**, for a total
of **1,515,520 transitions and 370 updates**. Training took 2,033.1 s
in total and runner wall time was 3,489.4 s, including selection. No job
failed or was restarted. The ten manifests share source SHA-1
`e91cc10beacf8f3577a5dc82e26d10ee51af9a77`, Git revision
`0a56ff14d4a28084ea7f5c4d9860af04a72c517c`, and the unchanged model
hash `d02d7cb752932885ad48cf8edb38c6b4ddd80252`. Effective configuration
hashes were `db1b311025826bdaa3c5ca9390399e3266b330a7` for control and
`1384c7891931ac25dc249128a02bdcea9cae3f3a` for scaling, matching Stage 2.
All new runs used the original selection fingerprint
`422e236993ee4f59d888e3f02414619d5bc37899`.

Replaying the six historical final policies and LQR on the 36-state
suite reproduced the full Stage 2 per-episode metrics exactly. The
Stage 3 comparison reloaded and verified the update-13, final and
already-selected bundles for all sixteen training runs. Across 4,800
PPO replay episodes and 100 LQR episodes, no invalid evidence was
observed. The independent replay did not write back to selection
reports or change model choices.

## Scientific interpretation

**Normalization did not consistently improve position regulation.** At
the matched final budget, control won on the 64-state suite in all
five new pairs. The mean scaled-minus-control difference was **−16.9
percentage points**. The paired t interval just excludes zero
[−33.64, −0.11], while the exact two-sided sign-flip sensitivity value
is **0.0625**. With five pairs these results support a directional
replication finding and leave its magnitude uncertain. The two large
positive older differences at seeds 43 and 44 pull the all-eight mean
to **−2.5 points** and its interval spans both directions. Scaling
still has the higher all-eight mean on the historical compatibility
suite, where several policies meet the ceiling.

**The larger budget improved both arms, with control catching up.** On
the new seeds, combined robustness rose from **1.9% to 55.0%** for
control and **8.1% to 38.1%** for scaling between updates 13 and 37.
Control improved both survival and precise balance. Scaling began
with full survival and improved precise balance substantially, while
one final scaled seed fell in ten stress states. The improvement from
50k to 150k therefore does not imply that another budget increase
would resolve the remaining position failures.

**Selection timing matters, especially for scaling.** On the new five
pairs, the checkpoints chosen by the original suite achieved **64.4%
control and 63.4% scaled** on the new 64 states, compared with **55.0%
and 38.1%** for final checkpoints. Across all eight pairs, selected
scaling reached **61.1%**, versus **39.6%** at its final checkpoint.
Selection was frozen before robustness replay, so these are independent
evaluations of that selection rule. The comparison shows sensitivity
to the iterate and does not justify choosing replacement checkpoints
using the robustness results.

### Disturbances and failure modes

Every final PPO failure on the robustness suite exceeded the 100 mm
position limit. Pitch excursions overlapped some of those failures.
All sixteen final policies survived all nominal states, and all control
finals survived every stress state. Scaled seed 46 accounted for all ten
final-stage PPO stress terminations, by tilt. No final PPO had a
wheel-unloading event, low wheel load in the final window, torso or leg
support, or invalid evidence on either robustness group. Applied torque
saturation was rare. The result points to limits in position recovery
during these initial disturbances.

The direction of axle velocity relative to the initial position was
the clearest measured separator. These are descriptive state counts
pooled across seeds, with 128 outcomes per condition for each PPO arm.

| Group | Policy | Failures with outward speed | Failures with inward speed |
|---|---|---:|---:|
| Nominal | Control | 64/128 | 41/128 |
| Nominal | Scaled | 63/128 | 36/128 |
| Stress | Control | 106/128 | 85/128 |
| Stress | Scaled | 119/128 | 91/128 |
| Stress | LQR | 12/16 | 0/16 |

The pitch, position and initial velocity magnitudes all increase from
nominal to stress, and stress slip sign is linked to pitch-rate sign.
The data cannot isolate a causal effect of slip or any one magnitude.
The paired sign contrasts and per-state records describe where the
existing policies fail. In particular, the outward cases put a braking
demand on the controller before the excursion limit is reached.

### Remaining gap to LQR

LQR passed **36/36 compatibility**, **32/32 nominal**, and **20/32
stress**. Its twelve stress failures exceeded the position limit, but
all survived. Two stress episodes had brief wheel unloading and
neither breached the final-window load requirement. LQR experienced
slightly more stress saturation than the PPO means and used higher
stress RMS torque, **0.355 N·m** versus **0.260 control** and **0.291
scaled**. It nonetheless held pitch RMS near **0.010°** at stress,
compared with **0.660°** and **1.023°** for the PPO arms. LQR also
limited maximum X to 170 mm, compared with seed-averaged maxima of
400 mm and 497 mm. None of these stress results establish performance
under roll disturbances, model mismatch or hardware.

## Learning curves and critic diagnostics

![Learning curves across eight paired seeds showing physical and optimizer telemetry](stage3/learning_curves.svg)

The new runs preserved **7,246 individual completed episodes** across
40 Monitor CSVs, linked through the evaluation record. All sixteen
runs have 37 update boundaries for the optimizer and primary
physical diagnostics. For the five new seed pairs:

| Final training diagnostic | Control range | Scaled range |
|---|---:|---:|
| Critic explained variance | 0.092–0.314 | 0.102–0.860 |
| Approximate KL | 0.0119–0.0207 | 0.0062–0.0176 |
| PPO objective clipping | 6.65–11.03% | 4.52–7.01% |
| Value loss | 0.062–1.351 | 0.0065–0.0362 |
| Gaussian sample clipping | 0–27.34% | 0–0.10% |
| Applied training-wheel saturation | 0–27.34% | 0–0.10% |
| Rolling mean episode length | 497.9–500.0 | 500.0 |
| Rolling mean episode return | 261.6–467.3 | 446.3–491.6 |

There were no nonfinite optimizer diagnostics in the replayed log
records. Critic explained variance varied substantially during
training, with a minimum of **−2.43** in the new scaled arm and
**−0.82** in control. Peak approximate KL across the new runs was
**0.0312**, and peak PPO clip fraction was **15.48%**. Smaller final
scaled training losses and lower stochastic saturation did not
translate to better disturbance regulation. Scaled seed 46 is an
example: it ended near **0.860** explained variance with a rolling
episode length of 500, yet failed all 32 stress cases and terminated
in ten. Critic fit and training survival describe the training-reset
distribution. Physical replay measures a different operating envelope.

## Reproduction

Run these checks from the repository root under Ubuntu WSL2. Use fresh
output paths. The evaluation replays archived checkpoints and performs
no training.

```bash
env -u PYTHONPATH .venv-rl/bin/python -m rl.run_experiment --run-stage 3 --dry-run
env -u PYTHONPATH MUJOCO_GL=disable .venv-rl/bin/python -m scripts.evaluate_stage3 \
  runs/experiment_20261121_193412_62203918/summary.json --out /tmp/stage3-review.json
.venv-rl/bin/python docs/stage3/analyze.py /tmp/stage3-review.json /tmp/stage3-analysis.json
.venv-rl/bin/python docs/stage3/plot.py /tmp/stage3-review.json /tmp/stage3-curves.svg
```

## Recommendation

**2. Improve the position-regulation curriculum.** The direct evidence
is the combination of near-complete survival, position failures in
every failing final PPO episode, and worse outcomes with outward
initial velocity. A subsequent controlled comparison should add
grounded, signed position and rolling-velocity starts to the training
reset distribution while keeping a matched original-reset control at
the same budget. Establish a new frozen evaluation grid outside those
training starts. Include the unchanged LQR reference and report peak
X and pitch headroom alongside pass rate. The current results do not
justify jumping to a larger budget or coordinated leg motion. No
follow-up job was launched.
