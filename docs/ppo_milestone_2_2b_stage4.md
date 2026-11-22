# Milestone 2.2B Stage 4 — Physically grounded position and velocity resets

## Shutdown recovery

The repository recovered on branch `main` at
`0a56ff14d4a28084ea7f5c4d9860af04a72c517c`. The tracked working-tree
changes were confined to the README and the Stage 3 report. The untracked
Stage 3 analysis, plot, and task lock were present before this work.
Git history, refs and stash, recently written source, the run tree and
manifest inventory, and live WSL processes showed no Stage 4 implementation,
checkpoint, partially trained job, or active process. All 43 discovered
manifests were marked `COMPLETED`. The latest experimental bundle was
Stage 3. All ten Stage 4 jobs were missing.

Stage 3 supplied the recovered scientific evidence and the matched original
training protocol. The latest ten archived Stage 3 jobs each recorded
37 completed PPO updates and 151,552 transitions. Their update 13 and 37
checkpoints and saved optimizer counts were audited against the training
logs, metadata, model hashes, and TensorBoard records. The archived
Stage 3 source fingerprint was
`e91cc10beacf8f3577a5dc82e26d10ee51af9a77`. The audit is saved in
[runs/stage4_preflight.vOLzY8/shutdown_recovery.log](../runs/stage4_preflight.vOLzY8/shutdown_recovery.log).
The observed shutdown left Stage 3 evidence usable. There were no Stage 4
artifacts to resume or replace. PPO archives carry learned parameters and
optimizer state. Exact continuation also requires matching simulator,
vector environment, and random generator state, which this trainer has
never demonstrated.

Stage 3 found 42.2% combined robustness for original PPO, 39.6% for
fixed-scaled PPO, and 81.3% for LQR. Every failing final PPO episode exceeded
100 mm peak position error. Outward initial motion was an important
failure condition. [Stage 3 report](ppo_milestone_2_2b_stage3.md)

## Protocol frozen before training

The matched training seeds are 50–54. Both arms use raw observations,
environment v2, the original quadratic position loss and legacy terminal
penalty, the same 64×64 PPO MLP and optimization settings, and the same
MuJoCo model, 100 Hz control and 8 N·m wheel command cap. Four CPU
environments collect 1,024 transitions each before every PPO update.
Each run requests 150,000 transitions and completes 37 updates for 151,552
actual transitions. The ten-job plan totals 1,515,520 transitions. Preserve
the post-update 13 and 37 checkpoints at 53,248 and 151,552 transitions.
Existing physical checkpoint selection uses the same 15-state suite and
periodic checkpoint schedule for both arms.

- **`original_reset_control`** uses `pitch_only_v1` with the original
  uniform ±3° perturbation, rotation about the contact reference, and zero
  initial generalized velocity.
- **`position_velocity_reset`** uses `position_velocity_v1` with the same
  pitch range, with torso X sampled uniformly from −80 to +80 mm in
  20 mm increments and axle speed from −0.24 to +0.24 m/s in 0.08 m/s
  increments. Independently sample pitch rate uniformly over ±0.18 rad/s.
  The distribution includes both travel directions, inward and outward
  combinations, and zero position or speed cases. The training observation,
  reward, time limit and termination logic are shared.

The enriched reset keeps the historical pitch geometry. It translates the
root along X and uses the wheel-center Jacobian to set the axle speed
and zero vertical speed. It then solves each wheel's relative angular
speed from the Jacobian at its contact point to give zero contact-point
velocity. The final MuJoCo forward pass recomputes contacts and observations
at time zero. Explicit-pitch replay uses the original reset in both arms.

### Frozen suites and primary endpoint

| Suite | Role | States | State-table fingerprint |
|---|---|---:|---|
| Held-out v2 | Checkpoint selection and historical reference | 15 | SHA-1 `422e236993ee4f59d888e3f02414619d5bc37899` |
| Stage 2 compatibility | Historical validation | 36 | SHA-256 `64c8c60eac0ffc8be12121db372da13e8127b83a226c763707c1cbc39a104bb6` |
| Stage 3 robustness v1 | Historical validation | 64 | SHA-256 `e961a96afe7b124750f866ba1da8978251da883d983ec8d20948245cb99dd2a4` |
| Stage 4 recovery v1 | Independent primary evaluation | 72 | SHA-256 `a00fb57b5b4b7f3fcf86676a84aea5b939e79b679daeaa6daccc50708cac455f` |

The independent suite crosses absolute torso offsets of 30, 55, and
85 mm with absolute axle speeds of 0.11, 0.20, and 0.29 m/s. Both signs of
X and directions of travel are included, with two mirrored pitch/rate
pairs. The suite spans in-range and extrapolation cases. Its position
and speed coordinates are excluded from the discrete training grid.
Only preflight integrity checks and the final evaluator load the recovery
suite. The evaluator replays its frozen generalized coordinates directly. [Frozen recovery states](../rl/configs/stage4_recovery_v1.json)

The primary endpoint is strict five-second physical balance success on
all 72 recovery states at update 37. The training seed is the paired
experimental unit. Report enriched minus original percentage points for
all five pairs, their sample standard deviation and a two-sided 95%
paired Student t interval. Also report the exact two-sided sign-flip
p-value, conditional on exchangeable arm labels under the sharp null.
Inward and outward splits, position and pitch metrics, historical
suites, and LQR are secondary or descriptive. The fixed trajectory panels
use `recovery_32`, `recovery_34`, `recovery_65` and `recovery_67`.

## Preflight results and provenance

- **Physics suite** passed all 71 tests. **RL suite** passed all 141 tests,
  including five Stage 4 regressions. The five focused tests also passed
  on the exact dispatch checkout. The tests covered seeded reset
  reproducibility, historical reset RNG behavior, contact and no-slip
  kinematics, identical non-reset settings and checkpoint replay, tamper
  detection, reuse of completed jobs, and stop-on-failure behavior.
  [Physics log](../runs/stage4_preflight.vOLzY8/physics.log) ·
  [RL log](../runs/stage4_preflight.vOLzY8/rl.log) ·
  [Focused log](../runs/stage4_preflight.vOLzY8/stage4_latest.log)
- **567 training corners and center combinations** were checked for
  both wheel contact loads, joint limits, axle and contact velocity,
  no unintended support, and contact penetration. Wheel loads ranged
  from 39.040 to 43.350 N and the deepest contact was 0.343 mm.
  The independent suite had 36 inward and 36 outward starts, loads
  of 39.678–48.440 N, and deepest contact of 0.497 mm. Both historical
  validation suites passed their physical and byte-level integrity
  checks. [Dispatch preflight](../runs/stage4_preflight.vOLzY8/dispatch.log)
- **Compute** used the existing WSL2 virtual environments. Training
  ran sequentially on an AMD Ryzen 7 7840HS CPU with one OpenMP, MKL,
  and OpenBLAS thread per child process. At dispatch, 14.35 GiB of
  memory and 890.73 GiB of disk were available. The RL environment
  used Python 3.13.18, MuJoCo 4.0.1, Stable-Baselines3 2.9.2, PyTorch
  2.15.0, NumPy 2.5.5, Gymnasium 1.4.0, and SciPy 1.18.1.

| Provenance field | Fingerprint |
|---|---|
| Stage 4 source SHA-1 | `95ceac98b37474ede02ed7cbf30e50d68a791f7b` |
| MuJoCo model XML SHA-1 | `d02d7cb752932885ad48cf8edb38c6b4ddd80252` |
| Base PPO YAML SHA-256 | `a84a064863d4426881a433f66525344493317376960a455553f9a94b567ee06a` |
| Original reset resolved configuration SHA-256 | `e45b219083a5b73ce34a6f4415bfe179c6bbd03dde2ab240002695d372e05296` |
| Position/velocity reset resolved configuration SHA-256 | `0ec34b82efae18e95bbcd570d938f54575f37ea2aed853eb53b4759d8cca50cc` |

The run manifests record the Git parent and the actual training-source
digest of the working tree. The per-file SHA-256 inventory includes
all training sources, the MJCF model and the three versioned JSON
suites. [Source inventory](../runs/stage4_preflight.vOLzY8/source_files.sha256) ·
[Training runner ledger](../runs/stage4_execution.aiy_vriq/summary.json)

The recovery audit also verified update 13 and 37 archive pairing for
all six Stage 2 training runs. An extra parity check compared the
current control to the historical Git revision across seeds 50–54.
Initial states, observations and reset info matched exactly, along with
simulator states, rewards and episode flags over 242 control steps.
[Stage 2 archive audit](../runs/stage4_preflight.vOLzY8/stage2_archive.log) ·
[Original reset parity](../runs/stage4_preflight.vOLzY8/original_reset_parity.log)

## Training jobs and artifacts

| Seed | Arm | Run | Update 13 SHA-1 | Update 37 SHA-1 | CPU train + select (s) | Episodes |
|---:|---|---|---|---|---:|---:|
| 50 | Original reset | [original_reset_control_s50_2331c5e6](../runs/original_reset_control_s50_2331c5e6/manifest.json) | `9bcd20e79259236ccac99f9da9960d87c3d7d821` | `eda47302314562ae398812972fb6bd764a0728d7` | 349.5 | 772 |
| 50 | Position/velocity reset | [position_velocity_reset_s50_ce3e119f](../runs/position_velocity_reset_s50_ce3e119f/manifest.json) | `2b1adee91650805d975d3ac6730067935264b8e0` | `3274dfa077ec98922e6c48cbb195b6f07c056ec7` | 332.9 | 752 |
| 51 | Original reset | [original_reset_control_s51_8f7ba858](../runs/original_reset_control_s51_8f7ba858/manifest.json) | `bac4e56d37e000f24761f5aabbe444ae015358c9` | `02e7cf7b5b305679505592f89302f4c9626b2a77` | 334.6 | 794 |
| 51 | Position/velocity reset | [position_velocity_reset_s51_461198aa](../runs/position_velocity_reset_s51_461198aa/manifest.json) | `481b41bd99634415469d0b5f139ddcfafc96cfba` | `48e8de55061636213a84c316a8e68eb7bc5c66ff` | 313.0 | 811 |
| 52 | Original reset | [original_reset_control_s52_ac975278](../runs/original_reset_control_s52_ac975278/manifest.json) | `4c5a48069a46ee2d9eb9c9029ce095c188103e31` | `fceef7930ad3e4438db1c48c4b3cff567932bada` | 313.6 | 788 |
| 52 | Position/velocity reset | [position_velocity_reset_s52_b355df9e](../runs/position_velocity_reset_s52_b355df9e/manifest.json) | `28601f836a78fab1b9b62ce9c23258a66210b0bd` | `c71d1996f750fa96ee6b1cb57875789fc697e2d9` | 302.0 | 761 |
| 53 | Original reset | [original_reset_control_s53_24981d5e](../runs/original_reset_control_s53_24981d5e/manifest.json) | `90088e00fd2a64dc9920e96464ce1b66d2b87105` | `90fa33e302a8e539068e18ffa71fe2aabe5b47a2` | 277.4 | 762 |
| 53 | Position/velocity reset | [position_velocity_reset_s53_b655ad16](../runs/position_velocity_reset_s53_b655ad16/manifest.json) | `8ae01a48c4d4cd4c1e1e6a897719fe8f8c69c603` | `420e079d111f0a1de6bb1af9096ae45a9f41cea4` | 294.5 | 778 |
| 54 | Original reset | [original_reset_control_s54_4dfa6d5c](../runs/original_reset_control_s54_4dfa6d5c/manifest.json) | `4072cfcd6bc441483b0285f33747ee429389f573` | `aa3dff088ad4d97ae9c651805edcb1bf0222e12a` | 282.6 | 873 |
| 54 | Position/velocity reset | [position_velocity_reset_s54_63df286b](../runs/position_velocity_reset_s54_63df286b/manifest.json) | `a9527d57d57acb3cee58f9ddb1962f7c1d23fba3` | `8439c8da6707563429fded333b207178c21727aa` | 276.3 | 849 |

The ten verified jobs collected **1,515,520 transitions** and logged **7,940 completed training episodes**. Every job produced 37 post-update diagnostic records and paired checkpoints at updates 13 and 37. The update-37 archive and final alias matched in policy parameters and optimizer state.

## Final fixed-budget replay

Each controller replays the same states. PPO percentages are means over the five seeds. LQR supplies one deterministic reference trajectory per state. The 15-state selection reference is shown for context.

| Suite | States | Original pass | Position/velocity pass | LQR pass | Original survival | Position/velocity survival | LQR survival |
|---|---:|---:|---:|---:|---:|---:|---:|
| 15-state selection reference | 15 | 80.0% | 60.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Stage 2 compatibility | 36 | 79.4% | 60.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| Stage 3 nominal | 32 | 61.2% | 50.6% | 100.0% | 100.0% | 100.0% | 100.0% |
| Stage 3 stress | 32 | 28.8% | 23.8% | 62.5% | 98.8% | 100.0% | 100.0% |
| Stage 3 combined | 64 | 45.0% | 37.2% | 81.25% | 99.4% | 100.0% | 100.0% |
| Stage 4 recovery | 72 | 31.7% | 27.8% | 72.2% | 100.0% | 100.0% | 100.0% |

### Paired recovery effects by seed

| Seed | Original pass | Position/velocity pass | All states Δ (pp) | Inward Δ (pp) | Outward Δ (pp) | Stage 3 combined Δ (pp) |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 18.06% | 44.44% | +26.39 | +41.67 | +11.11 | +20.31 |
| 51 | 37.50% | 38.89% | +1.39 | +2.78 | +0.00 | +6.25 |
| 52 | 0.00% | 0.00% | +0.00 | +0.00 | +0.00 | +3.12 |
| 53 | 50.00% | 55.56% | +5.56 | +11.11 | +0.00 | +0.00 |
| 54 | 52.78% | 0.00% | -52.78 | -88.89 | -16.67 | -68.75 |

| Endpoint | Mean paired Δ (pp) | Between-seed SD (pp) | 95% paired t interval (pp) | Exact two-sided sign-flip p |
|---|---:|---:|---:|---:|
| Recovery, primary | -3.89 | 29.32 | [-40.30, +32.52] | 1.0000 |
| Recovery, inward | -6.67 | 48.85 | [-67.33, +53.99] | 1.0000 |
| Recovery, outward | -1.11 | 9.94 | [-13.45, +11.23] | 1.0000 |
| Stage 3 combined | -7.81 | 34.94 | [-51.19, +35.57] | 1.0000 |

The between-seed SD of the primary pass rate was 22.38 pp for original reset and 26.06 pp for position/velocity reset. With five pairs, the smallest possible two-sided exact sign-flip p-value is 0.0625. Secondary uncertainty is descriptive and includes no multiplicity adjustment.

### Physical metrics and failure modes

Peak |X| includes the initial state. Final |X| is measured at the last available step. Position RMS uses the observed trajectory plus time zero. Pitch RMS uses the last 250 control samples, or all observed samples when the episode is shorter than 2.5 s. RMS metrics are equal-episode root means square. Saturation counts control samples where either applied wheel torque reaches 7.999 N·m. Unloading is any substep at or below 0.001 N. Unintended support means any torso or leg touch. Strict success also requires each wheel to stay at or above the 3.924 N final-window threshold and every final-window pitch sample to stay within ±1°.

| Suite | Controller | Mean / worst peak | Mean final | Position RMS | Pitch RMS | Wheel torque RMS | Saturation |
|---|---|---:|---:|---:|---:|---:|---:|
| 15-state selection reference | Original reset | 65.7 / 147.5 mm | 32.1 mm | 51.4 mm | 0.171° | 0.176 N·m | 0.000% |
| 15-state selection reference | Position/velocity reset | 120.4 / 287.1 mm | 84.7 mm | 101.6 mm | 0.400° | 0.178 N·m | 0.000% |
| 15-state selection reference | LQR | 37.0 / 61.5 mm | 21.0 mm | 33.3 mm | 0.008° | 0.135 N·m | 0.000% |
| Stage 2 compatibility | Original reset | 64.3 / 146.1 mm | 31.9 mm | 49.9 mm | 0.156° | 0.155 N·m | 0.000% |
| Stage 2 compatibility | Position/velocity reset | 120.0 / 285.9 mm | 84.8 mm | 99.9 mm | 0.394° | 0.158 N·m | 0.000% |
| Stage 2 compatibility | LQR | 38.8 / 79.8 mm | 21.1 mm | 36.2 mm | 0.008° | 0.115 N·m | 0.000% |
| Stage 3 nominal | Original reset | 89.6 / 226.1 mm | 34.5 mm | 64.8 mm | 0.290° | 0.158 N·m | 0.000% |
| Stage 3 nominal | Position/velocity reset | 136.5 / 315.7 mm | 85.7 mm | 106.6 mm | 0.434° | 0.166 N·m | 0.005% |
| Stage 3 nominal | LQR | 49.1 / 85.1 mm | 20.8 mm | 36.6 mm | 0.008° | 0.187 N·m | 0.000% |
| Stage 3 stress | Original reset | 282.1 / 2991.9 mm | 158.8 mm | 226.2 mm | 1.287° | 0.297 N·m | 0.030% |
| Stage 3 stress | Position/velocity reset | 201.1 / 544.2 mm | 93.8 mm | 146.9 mm | 0.602° | 0.262 N·m | 0.015% |
| Stage 3 stress | LQR | 95.6 / 170.3 mm | 43.0 mm | 73.7 mm | 0.010° | 0.355 N·m | 0.075% |
| Stage 3 combined | Original reset | 185.8 / 2991.9 mm | 96.7 mm | 166.3 mm | 0.933° | 0.238 N·m | 0.015% |
| Stage 3 combined | Position/velocity reset | 168.8 / 544.2 mm | 89.7 mm | 128.4 mm | 0.524° | 0.219 N·m | 0.010% |
| Stage 3 combined | LQR | 72.3 / 170.3 mm | 31.9 mm | 58.2 mm | 0.009° | 0.284 N·m | 0.037% |
| Stage 4 recovery | Original reset | 135.9 / 286.3 mm | 39.2 mm | 91.9 mm | 0.479° | 0.115 N·m | 0.000% |
| Stage 4 recovery | Position/velocity reset | 169.0 / 350.2 mm | 92.5 mm | 122.2 mm | 0.525° | 0.129 N·m | 0.000% |
| Stage 4 recovery | LQR | 81.8 / 160.6 mm | 37.0 mm | 63.3 mm | 0.009° | 0.236 N·m | 0.000% |

| Recovery subset | Controller | Pass | Survivors | >100 mm | Pitch gate failures | Unloaded | Low load in final window | Support | Invalid |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | Original reset | 114/360 | 360/360 | 246 | 45 | 0 | 0 | 0 | 0 |
| All | Position/velocity reset | 100/360 | 360/360 | 260 | 76 | 0 | 0 | 0 | 0 |
| All | LQR | 52/72 | 72/72 | 20 | 0 | 0 | 0 | 0 | 0 |
| Inward | Original reset | 94/180 | 180/180 | 86 | 18 | 0 | 0 | 0 | 0 |
| Inward | Position/velocity reset | 82/180 | 180/180 | 98 | 36 | 0 | 0 | 0 | 0 |
| Inward | LQR | 36/36 | 36/36 | 0 | 0 | 0 | 0 | 0 | 0 |
| Outward | Original reset | 20/180 | 180/180 | 160 | 27 | 0 | 0 | 0 | 0 |
| Outward | Position/velocity reset | 18/180 | 180/180 | 162 | 40 | 0 | 0 | 0 | 0 |
| Outward | LQR | 16/36 | 36/36 | 20 | 0 | 0 | 0 | 0 | 0 |

| Historical suite | Controller | Position failures | Unloaded | Low load in final window | Support | Invalid |
|---|---|---:|---:|---:|---:|---:|
| Stage 2 compatibility | Original reset | 37 | 0 | 0 | 0 | 0 |
| Stage 2 compatibility | Position/velocity reset | 72 | 0 | 0 | 0 | 0 |
| Stage 2 compatibility | LQR | 0 | 0 | 0 | 0 | 0 |
| Stage 3 nominal | Original reset | 62 | 0 | 0 | 0 | 0 |
| Stage 3 nominal | Position/velocity reset | 79 | 0 | 0 | 0 | 0 |
| Stage 3 nominal | LQR | 0 | 0 | 0 | 0 | 0 |
| Stage 3 stress | Original reset | 114 | 0 | 0 | 0 | 0 |
| Stage 3 stress | Position/velocity reset | 122 | 0 | 0 | 0 | 0 |
| Stage 3 stress | LQR | 12 | 2 | 0 | 0 | 0 |

## Training diagnostics

![Learning curves for all ten Stage 4 PPO runs](stage4/learning_curves.svg)

| Final diagnostic | Original range across seeds | Position/velocity range across seeds |
|---|---:|---:|
| Critic explained variance | 0.05608 to 0.9011 | -1.037e-05 to 0.951 |
| Approximate KL | 0.009931 to 0.02178 | 0.00497 to 0.0237 |
| PPO objective clipping | 0.05757 to 0.1103 | 0.03945 to 0.1276 |
| Value loss | 0.2663 to 1.509 | 0.07577 to 12.09 |
| Gaussian sample clipping | 0.06787 to 0.2332 | 0.0007324 to 0.2991 |
| Applied training-wheel saturation | 0.06787 to 0.2332 | 0.0007324 to 0.2991 |
| Rolling mean episode length | 491.1 to 500 | 488 to 500 |
| Rolling mean episode return | 328.9 to 431.6 | 141.7 to 452.9 |

## Recovery trajectories

![Position, pitch, and applied torque for matched inward/outward recovery states](stage4/recovery_trajectories.svg)

Each thin line is one PPO seed. The green line is the deterministic LQR reference. The 100 mm guides in the left column apply throughout the episode. The ±1° pitch band applies after 2.5 s. The curves end where an episode terminates.


## Interpretation and recommended next milestone

**The joint reset expansion did not establish a reliable improvement.**
On the independent suite, the mean strict pass rate was 31.7% for the
original reset and 27.8% for the position/velocity reset. The paired
effect was −3.89 percentage points, with a 95% interval from −40.30 to
+32.52. Three seeds improved, one tied, and one declined. Seed 50
gained 19 passes and seed 54 lost 38. These are five independent
training pairs on a fixed set of starts. The uncertainty describes
training-seed variation on that set.

All 792 independent replays survived five seconds. Every strict
failure exceeded the 100 mm position cap. Late pitch violations
overlapped with position failures in 45 original-reset trials and 76
position/velocity-reset trials. The enriched arm also had more trials
ending beyond 100 mm (133/360 versus 72/360). In seed 54 it settled
near X = −260 mm on average, with all 72 trials failing position and
all passing the pitch and load gates. In seed 52, the original model
ended near X = −111 mm on average. In the same seed, the enriched
model failed the final pitch gate on 71/72 starts and failed the
position gate on all 72. These cases show distinct forms of failed
position regulation at the fixed budget.

Outward braking remained the hardest condition. The original and
enriched PPO models passed 20/180 and 18/180 outward trials,
respectively. Both had zero passes among the 120 outward trials per
arm starting at 0.20 or 0.29 m/s. LQR passed 16/36 outward and 36/36
inward starts. Its 20 position failures all returned inside the cap
by the end of the episode. On outward starts, mean peak position
error was 162.8 mm for original PPO, 187.4 mm for enriched PPO, and
106.1 mm for LQR. No controller saturated a wheel or lost wheel
support on the independent grid. LQR used higher applied wheel
torque RMS and maintained lower pitch RMS.

The historical suites gave a consistent picture for strict pass rate.
On Stage 3 stress, the enriched arm reduced average peak position
error from 282.1 to 201.1 mm and removed the two early tilt terminations
observed in the original arm, both in seed 50. It still reduced the
fraction clearing the 100 mm cap from 28.8% to 23.8%. Large-excursion
reduction and threshold success measure different parts of the
trajectory distribution. Training return and critic diagnostics also
varied by seed and reflect the respective reset distributions.

The next milestone should use a matched, fixed-budget ablation of
signed position resets and longitudinal-velocity resets, holding
pitch and pitch-rate sampling fixed across those arms. Use additional
training seed pairs to narrow the interval, and freeze a new
confirmation grid with inward/outward splits. Include peak excursion,
end-of-episode position bias, and time spent beyond the cap to
distinguish early braking from persistent offset. Retain LQR on the
same initial states. Stage 4 bundled position, velocity and
pitch-rate variation, so it estimates the joint effect of those
choices on this MuJoCo model.

## Reproduction and evidence

The ten Stage 4 runs were newly completed. The Stage 2 and 3 records
were recovered and verified. The final replay generated 2,057 graded
episodes across all suites and 792 independent trajectories, with zero
invalid episodes. The common LQR reproduced its historical pass counts.
The analysis, manifests and model artifacts are local to this checkout.

- [Runner ledger and child log paths](../runs/stage4_execution.aiy_vriq/summary.json)
- [Per-state evidence, checkpoints and optimizer diagnostics](../runs/stage4_execution.aiy_vriq/evaluation/evaluation.json)
- [Paired analysis data](../runs/stage4_execution.aiy_vriq/evaluation/analysis.json)
- [Independent trajectories at 100 Hz](../runs/stage4_execution.aiy_vriq/evaluation/recovery_traces.jsonl.gz)
- [Evidence and evaluator SHA-256 inventory](../runs/stage4_execution.aiy_vriq/evaluation/evidence.sha256)

From the repository root, the runner's default command verifies and
lists its inventory. The replay commands write into a fresh review
directory.

```bash
unset PYTHONPATH
export MUJOCO_GL=disable PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv-rl/bin/python -m scripts.run_stage4

review=$(mktemp -d /tmp/wlstage4-review.XXXXXX)
.venv-rl/bin/python -m docs.stage4.evaluate \
  runs/stage4_execution.aiy_vriq/summary.json "$review/replay"
.venv-rl/bin/python -m docs.stage4.summarize \
  "$review/replay/evaluation.json" "$review/analysis.json" > "$review/results.md"
.venv-rl/bin/python -m docs.stage4.plots "$review/replay" "$review"
```
