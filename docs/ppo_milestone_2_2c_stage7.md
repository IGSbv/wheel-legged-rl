# Milestone 2.2C Stage 7 — Testing learned LQR cancellation

## Stage 6 audit and diagnosis

Commit `02ab35f6bd488bc9c38457e7d15a7086652ac5d3` preserves the Stage 6
source, tests, report, figures and frozen suite. The six run manifests,
archive hashes, selected checkpoints, optimizer counters and final aliases
passed audit. Existing README and Stage 3 changes were outside this commit.
[Stage 6 audit](../runs/stage7_stage6_audit.jTSNF3/inventory.log) ·
[Optimizers and aliases](../runs/stage7_stage6_audit.jTSNF3/optimizer.log) ·
[Prior report](ppo_milestone_2_2c_stage6.md)

Stage 6 LQR passed 60/80. R1 passed 74.6% across three seeds, with one
gain and two losses against LQR. R2 passed 8.8%, gained zero and lost 159
LQR successes, including all 48 nominal cases. The R2 final-window
normalized LQR/residual dot product ranged from −0.999994 to −0.999901.
Combined torque was only 0.022–0.029 N·m RMS. Large signed position offsets
persisted with balance maintained.

### Original reward and behavior

The alive bonus is 1 per cycle. State costs use the post-step state.
The pitch, pitch-rate and X terms are `20 θ²`, `0.05 θ̇²` and `2 X²`.
The wheel-speed cost is `0.1 tanh²(mean wheel rate / 10)`. Mean wheel
rate is a proxy for rolling speed. There is no direct torso velocity
cost. Effort and slew use the normalized **combined** command
`a = clip(τ_LQR + δ, −8, 8) / 8`, with costs `0.01 a²` and
`0.05(a − a_prev)²`. None of these terms reads measured motor force.
The motor force equals the clipped command in verified traces.
The legacy termination penalty is retained.

With the previous combined command near zero, opposing a restoring
command can lower both explicit costs. Persistent residual action can
hold the combined command near zero and make the combined slew term
small. The raw observation contains all inputs to the common LQR law
(pitch, pitch rate, X, X velocity and mean wheel rate) plus posture
and previous combined command. It supplies the physical inputs for
inferring restoring demand, while the learner must infer the law.

| Stage 6 R2 seed | 15-state pass counts at updates 2, 4, 6, 8, 10, 12, 13 | Final Gaussian clip fraction |
|---|---|---:|
| 60 | 15, 15, 15, 15, 12, 6, 3 | 30.7% |
| 61 | 15, 11, 6, 3, 6, 0, 0 | 29.5% |
| 62 | 15, 15, 15, 15, 15, 15, 3 | 27.8% |

Stochastic training maintained a mean episode length of 500, while
deterministic selection performance declined. At seed 62 the threshold
failure became obvious only at update 13, with selection peak X rising
from 83 to 135 mm. The other seeds degraded over several checkpoints.
Final policy standard deviations were about 0.87–0.90 before clipping.
Position cost rose from the first to the last update in all seeds.
The smaller combined-action terms and near-complete survival during
stochastic collection did not establish position recovery.

### Fixed-state effort comparison and coefficient

Using the archived command, baseline and previous combined command on
the same recorded state, compare the explicit costs with those for
zero residual. The table reports only samples where the proposed gate
is on and the residual opposes LQR. Archived pre-step pitch comes from
the preceding sample. Its rate is estimated by a backward difference.

| Seed | Eligible opposition, full / final 2.5 s | Median original effort plus slew saving | Median proposed penalty | Median original position cost |
|---|---:|---:|---:|---:|
| 60 | 56.6% / 82.0% | 0.000410 | 0.000892 | 0.02415 |
| 61 | 68.3% / 92.2% | 0.001012 | 0.002199 | 0.04005 |
| 62 | 43.6% / 57.5% | 0.000350 | 0.000760 | 0.02287 |

For a zero previous command and an opposing correction of magnitude
`d` without saturation, the explicit saving is at most
`0.06 × 2|τ_LQR|d / 8² = 0.001875|τ_LQR|d`. Select coefficient
**0.002** and reference torque **1 N·m**. The added cost exceeded the
explicit saving on every gated opposing archive sample. The largest
observed cost was 0.003884 and the bound for commands in this pilot is
0.032 per cycle. These values are small relative to the alive bonus of 1
and the median gated position costs. The penalty can exceed the tiny
pitch cost around trim. This comparison holds physical costs fixed
and does not establish a closed-loop cause.
[Archive diagnosis and optimizer histories](../runs/stage7_preflight.UOoIra/diagnosis.json)

In a separate one-cycle audit, replay every eighth archived start and
branch at cycles 250, 375 and 499 when the exact pre-command gate is
active with opposition. Clone MuJoCo integration data, including solver
warm-start state, and preserve previous-command bookkeeping. Compare
the recorded action and zero residual from that identical state.
There were 29, 30 and 21 branches at seeds 60, 61 and 62. Median
one-cycle original reward advantages for the recorded action were
0.001227, 0.002958 and 0.001144. The corresponding state-dependent
remainders after subtracting the effort-plus-slew advantage were
0.000810, 0.001946 and 0.000772. The 0.002 regularizer reversed none
of these total one-cycle preferences. We retained this coefficient
to test removal of the explicit effort-and-slew advantage within
the gate while leaving the original physical-state terms intact.
The branches establish a localized reward comparison.
[Exact one-cycle diagnostic](../runs/stage7_preflight.UOoIra/branch_probe.json)

## Frozen intervention and six-job protocol

For both arms, `δ = 2 clip(a_PPO, −1, 1)` N·m per wheel. The same
physical command clips the sum of LQR and the bounded requested
correction to ±8 N·m per wheel. The control law, hip and knee posture,
physical model, 100 Hz controller and 500 Hz physics, raw observations,
factorized Stage 5 D reset distribution, PPO settings and five-second
strict grader are shared. Arm B changes the reward.

`c = 0.002 g(s) max(0, −τ_LQR × δ) / (1 N·m)²`.

Arm A (`R2_original_objective`) uses the exact Stage 6 R2 reward. Arm B
(`R2_opposition_regularized`) subtracts `c`. The pre-command gate is
one exactly when all conditions hold and zero otherwise.

- |X| ≥ 50 mm, with |torso X velocity| ≤ 0.08 m/s.
- |Pitch| ≤ 1° and |pitch rate| ≤ 0.15 rad/s.
- |LQR torque| ≥ 0.10 N·m and `X × τ_LQR > 0`.

Positive wheel torque initially drives signed torso X velocity negative
at trim, so the last test identifies the restoring sign near balance.
The speed and attitude thresholds focus the intervention on sustained
off-target states and exclude aggressive transients in which opposition
can be useful. A stationary off-target robot still pays the original
position cost. A hard gate can change which states the optimizer visits,
so the analysis reports gate occupancy separately from conditional
torque cancellation and retains a fixed physical success rule.

Both arms train from scratch at seeds 63, 64 and 65. Every job requests
50,000 transitions and completes 53,248 actual transitions and 13 PPO
updates. The production total is 319,488 transitions and 78 updates.
Each update collects four 1,024-step rollouts and performs ten optimizer
epochs. Both arms use the same two 64-unit layers, learning rate 0.0003
and PPO clip range 0.2. Every periodic archive and the original physical
ranking on the 15-state selection set is retained. Primary replay uses
update 13 only.

The primary comparison is Arm B minus Arm A strict success, paired
within training seed. Direct LQR supplies per-state gain and regression
bins. A decision to expand requires positive net success versus LQR,
nominal preservation, and convincing outward improvement across seeds.
The published confidence intervals use training seed as the independent
unit. Three seeds make this exploratory.

## Frozen confirmation suite

The independent suite contains 80 distinct generalized states with both
X signs and zero pitch rate. There are 16 nominal states and 16 in each
direction-by-intensity recovery stratum. Position and rolling speed are
crossed within each recovery stratum.

| Stratum | Absolute X | Absolute rolling speed | Pitch |
|---|---:|---:|---:|
| Nominal | 14 mm | 0 or 0.045 m/s inward | ±0.8°, ±1.6° |
| Moderate, each direction | 38, 67 mm | 0.140, 0.205 m/s | ±2.4° |
| Stress, each direction | 77, 91 mm | 0.268, 0.318 m/s | ±5.1° |

All starts passed hard joint, finite-coordinate, zero longitudinal slip,
wheel loading and unintended-contact checks. Initial wheel loads ranged
from 39.517 to 51.229 N and maximum penetration was 0.576 mm. The state
SHA-256 is `67f39406d0ed38109838f020a5c9232690e366d9049027310ceccca838215b28`.
The bundle includes the model and generator digests and the archived
Stage 6 source commit. The 80 generalized states have zero exact overlaps with the Stage 2–6
frozen states. Earlier suites and the 15-state selection table keep their
original bytes. Confirmation states are used for physical
validation, zero-residual parity and final replay. The coefficient was
locked using the Stage 6 archive before generating these states.
[Frozen Stage 7 states](../rl/configs/stage7_confirmation_v1.json)

## Release decision and source provenance

**GO.** The corrected release passed 71 physics tests and 169 RL tests,
including 15 Stage 7 cases. Tests covered the disabled reward, zero residual,
finite penalty, opposition and gate boundaries, torque clipping, exact
LQR replay, historical R2 replay, and public reward/model metadata checks.
The independent review identified a missing model-digest requirement in
public Stage 7 replay. The corrected code requires a well-formed digest
and checks it against the actual archive. The reviewer verified the fix,
torque signs, requested and realized torque accounting, and the shadow and
actual reward paths. The full gate was rerun on the corrected source.

| Parity comparison | Starts | Cycles per mode | Direct LQR strict passes |
|---|---:|---:|---:|
| Historical selection | 15 | 7,500 | 15 |
| Frozen Stage 6 | 80 | 40,000 | 60 |
| Frozen Stage 7 | 80 | 40,000 | 58 |
| **Total** | **175** | **87,500** | |

Both zero-residual modes matched direct LQR exactly in starting generalized
coordinates, trajectories, actual actuator force, controller timing, contact and
load traces, termination, and grading. Disabled R2 matched the Stage 6 source
over 60 seeded resets and 2,100 driven cycles, with exact rewards. Five archived
checkpoint trajectories per Stage 6 R2 seed additionally matched all 7,500
recorded controller cycles.

The seed-111 smoke verified 4,096 transitions, one optimizer update, 136 active
deductions, artifact pairing and physical selection. Its public reload graded
15 valid successes with zero invalid records on the historical selection suite.
The dry run enumerated exactly six jobs. Effective configuration comparison
found one difference, the reward mode. The host had 8 visible CPUs, 13 GiB
available memory and 891 GiB free disk at release. The pilot uses the existing
CPU virtual environments.

| Reproducibility record | Digest |
|---|---|
| Production source SHA-1 | `4c13a51fd5211ca4c4a7cfb33ab3940f408aa376` |
| Preliminary source SHA-1 before digest check | `90300ceaec93f938008670faab8d6ad2da51963d` |
| MJCF model SHA-1 | `d02d7cb752932885ad48cf8edb38c6b4ddd80252` |
| Base YAML SHA-256 | `a84a064863d4426881a433f66525344493317376960a455553f9a94b567ee06a` |
| Arm A effective configuration SHA-256 | `15a01340fff6c5406c26e9cc7d70a3cd3fb12fdc79243a2b6c89171ff55a6880` |
| Arm B effective configuration SHA-256 | `136ae1b13ad7f44f09e228b9d44a974b8313dc70512499b2b72d1c615741a6d3` |
| Frozen opposition specification SHA-256 | `764e9f597c935a17a1091e3903e2f2fbd7894e8da02ce2efddae775bb8d5ef98` |
| Historical selection SHA-1 | `422e236993ee4f59d888e3f02414619d5bc37899` |
| Frozen Stage 6 states SHA-256 | `7ff6b9707965d04690ad48d1476ad9c83b79a30a327c5f6317984cf3ea29b6e2` |

The underlying controller, model, original reward formula and success grader
keep their historical source. The Stage 7 source changes are grouped below.

- The balance environment subtracts the versioned cost after the original
  reward. The penalty uses the requested bounded correction and does not
  alter the torque path. [Environment](../rl/envs/wheel_legged_balance.py) ·
  [Cost and gate](../rl/opposition.py)
- The trainer validates the frozen protocol before allocating a run. Reward
  telemetry records gate occupancy, shadow cost and actual deduction. The
  public evaluator checks reward configuration and the paired model digest.
  [Trainer](../rl/train_ppo.py) · [Protocol and recorder](../rl/stage7.py) ·
  [Public replay](../rl/evaluate.py)
- The runner binds release proofs and verifies the six job manifests, exact
  budgets, seeded reset logs and physical and reward traces.
  [Runner](../scripts/run_stage7.py) · [Suite generator](../scripts/freeze_stage7_suite.py) ·
  [Suite validator](../rl/stage7_suite.py) · [Regression tests](../tests/test_stage7.py)
- The archive diagnosis and parity tools independently compare the historical
  and current paths. The final evaluator replays each update-13 policy once
  per frozen start. [Diagnosis](stage7/diagnose.py) · [Branches](stage7/branch_probe.py) ·
  [Parity](stage7/validation.py) · [Final replay](stage7/evaluate.py)

[GO record and evidence digests](../runs/stage7_release.zpJCDz/release.json) ·
[Physics](../runs/stage7_release.zpJCDz/physics.log) ·
[RL](../runs/stage7_release.zpJCDz/rl.log) ·
[Parity](../runs/stage7_release.zpJCDz/parity.json) ·
[Six-job dry run](../runs/stage7_release.zpJCDz/dry_run.log) ·
[Smoke](../runs/stage7_release.zpJCDz/smoke.log) ·
[Public replay](../runs/stage7_release.zpJCDz/public_replay.json) ·
[Per-file release digests](../runs/stage7_release.zpJCDz/source.sha256)

## Six fixed-budget job results

| Seed | Arm | Manifest | Strict | Recovered LQR failures | Lost LQR successes | Net vs LQR | Nominal lost | Moderate outward gain / loss | Stress outward pass |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 63 | A · Original | [R2_original_objective_s63_851df4e8](../runs/stage7_models/R2_original_objective_s63_851df4e8/manifest.json) | 58/80 | 0/22 | 0/58 | +0 | 0 | 0 / 0 | 0/16 |
| 63 | B · Regularized | [R2_opposition_regularized_s63_51594830](../runs/stage7_models/R2_opposition_regularized_s63_51594830/manifest.json) | 58/80 | 0/22 | 0/58 | +0 | 0 | 0 / 0 | 0/16 |
| 64 | A · Original | [R2_original_objective_s64_341abe97](../runs/stage7_models/R2_original_objective_s64_341abe97/manifest.json) | 52/80 | 0/22 | 6/58 | -6 | 0 | 0 / 6 | 0/16 |
| 64 | B · Regularized | [R2_opposition_regularized_s64_710a56c4](../runs/stage7_models/R2_opposition_regularized_s64_710a56c4/manifest.json) | 52/80 | 0/22 | 6/58 | -6 | 0 | 0 / 6 | 0/16 |
| 65 | A · Original | [R2_original_objective_s65_1151ef0b](../runs/stage7_models/R2_original_objective_s65_1151ef0b/manifest.json) | 57/80 | 0/22 | 1/58 | -1 | 0 | 0 / 1 | 0/16 |
| 65 | B · Regularized | [R2_opposition_regularized_s65_9cbf21a5](../runs/stage7_models/R2_opposition_regularized_s65_9cbf21a5/manifest.json) | 57/80 | 0/22 | 1/58 | -1 | 0 | 0 / 1 | 0/16 |

Direct LQR passed **58/80**. Gain and loss denominators are the paired LQR-failure and LQR-success sets, respectively. The results below use final checkpoints. Best checkpoints and their period-by-period physical ranking are retained in each run. They were selected on the existing 15 states.

| Seed | Arm | Update-13 model SHA-1 | Training episodes | Stage 6 replay pass | Selection replay pass | Best update on selection |
|---:|---|---|---:|---:|---:|---:|
| 63 | A · Original | `abd910093f558f85b07d047d5a9dbcce171aa060` | 104 | 59/80 | 15/15 | [6](../runs/stage7_models/R2_original_objective_s63_851df4e8/selection_report.json) |
| 63 | B · Regularized | `362083c492c8be27c7a16fd5835135f250076c62` | 104 | 59/80 | 15/15 | [6](../runs/stage7_models/R2_opposition_regularized_s63_51594830/selection_report.json) |
| 64 | A · Original | `57d40f2770bffc6c7ec4da4b117c786584a9260a` | 104 | 52/80 | 12/15 | [2](../runs/stage7_models/R2_original_objective_s64_341abe97/selection_report.json) |
| 64 | B · Regularized | `05bdfa767058e36e5db69fed15520908cb93a686` | 104 | 52/80 | 12/15 | [2](../runs/stage7_models/R2_opposition_regularized_s64_710a56c4/selection_report.json) |
| 65 | A · Original | `6799bc737e174e7c914bed7e813cc0e3530a3ff8` | 104 | 58/80 | 15/15 | [2](../runs/stage7_models/R2_original_objective_s65_1151ef0b/selection_report.json) |
| 65 | B · Regularized | `0e0232931b1ba27c7ba3eb5cb5bdef6fcd0f9bb5` | 104 | 58/80 | 15/15 | [2](../runs/stage7_models/R2_opposition_regularized_s65_9cbf21a5/selection_report.json) |

### Primary paired effect and preservation by subset

| Subset | LQR | A counts at 63, 64, 65 | B counts at 63, 64, 65 | B−A mean (pp) | Seed SD (pp) | 95% t interval (pp) |
|---|---:|---|---|---:|---:|---:|
| All | 58/80 | 58, 52, 57 | 58, 52, 57 | +0.00 | 0.00 | [+0.00, +0.00] |
| Nominal | 16/16 | 16, 16, 16 | 16, 16, 16 | +0.00 | 0.00 | [+0.00, +0.00] |
| Inward | 32/32 | 32, 32, 32 | 32, 32, 32 | +0.00 | 0.00 | [+0.00, +0.00] |
| Outward | 10/32 | 10, 4, 9 | 10, 4, 9 | +0.00 | 0.00 | [+0.00, +0.00] |
| Moderate outward | 10/16 | 10, 4, 9 | 10, 4, 9 | +0.00 | 0.00 | [+0.00, +0.00] |
| Stress outward | 0/16 | 0, 0, 0 | 0, 0, 0 | +0.00 | 0.00 | [+0.00, +0.00] |

Primary per-seed B−A changes were **+0.00, +0.00, +0.00 percentage points** in seed order. Intervals use three paired training seeds and two degrees of freedom. They are exploratory and the subset intervals are descriptive.

### Physical behavior on the confirmation states

| Seed | Arm | Survived | Peak abs. X mean / max (mm) | Extra outward X (mm) | Final X signed / abs. (mm) | Late X bias signed / abs. (mm) | X RMS (mm) | Pitch late RMS / max (°) | Time >100 mm (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| — | LQR | 80/80 | 79.1 / 179.2 | 21.7 | -1.1 / 32.7 | -0.8 / 38.4 | 64.3 | 0.009 / 8.08 | 0.83 |
| 63 | A · Original | 80/80 | 83.4 / 186.5 | 24.9 | -29.0 / 44.9 | -22.7 / 46.3 | 66.8 | 0.014 / 7.67 | 0.86 |
| 63 | B · Regularized | 80/80 | 83.2 / 185.9 | 24.7 | -28.8 / 44.8 | -22.6 / 46.2 | 66.7 | 0.014 / 7.75 | 0.86 |
| 64 | A · Original | 80/80 | 102.7 / 205.9 | 37.3 | -70.1 / 73.6 | -54.5 / 67.6 | 81.1 | 0.024 / 6.51 | 1.17 |
| 64 | B · Regularized | 80/80 | 101.3 / 205.3 | 36.4 | -67.3 / 71.1 | -52.4 / 65.9 | 79.9 | 0.024 / 6.52 | 1.16 |
| 65 | A · Original | 80/80 | 81.5 / 188.1 | 24.1 | +13.0 / 38.6 | +10.0 / 42.4 | 66.2 | 0.007 / 7.27 | 0.86 |
| 65 | B · Regularized | 80/80 | 81.5 / 188.6 | 24.1 | +11.6 / 37.6 | +8.9 / 41.8 | 65.9 | 0.008 / 7.23 | 0.85 |

Extra outward X is the largest increase projected along the initial X sign. Late metrics use the last 250 observed controller cycles. Signed averages can hide opposite-signed offsets. Time outside uses the observed 10 ms samples and excludes unobserved time after termination.

| Seed | Arm | LQR RMS | Requested RMS | Realized RMS | Applied RMS | Raw residual / combined clipping | Physical saturation | Unload / low load / body support / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| — | LQR | 0.258 | 0.000 | 0.000 | 0.258 | — | 0.040% | 0 / 0 / 0 / 0 |
| 63 | A · Original | 0.296 | 0.161 | 0.161 | 0.244 | 0.00% / 0.00% | 0.000% | 0 / 0 / 0 / 0 |
| 63 | B · Regularized | 0.295 | 0.156 | 0.156 | 0.246 | 0.00% / 0.00% | 0.000% | 0 / 0 / 0 / 0 |
| 64 | A · Original | 0.505 | 0.454 | 0.454 | 0.211 | 0.00% / 0.00% | 0.000% | 0 / 0 / 0 / 0 |
| 64 | B · Regularized | 0.494 | 0.443 | 0.443 | 0.211 | 0.00% / 0.00% | 0.000% | 0 / 0 / 0 / 0 |
| 65 | A · Original | 0.295 | 0.166 | 0.166 | 0.247 | 0.00% / 0.00% | 0.000% | 0 / 0 / 0 / 0 |
| 65 | B · Regularized | 0.296 | 0.168 | 0.168 | 0.245 | 0.00% / 0.00% | 0.000% | 0 / 0 / 0 / 0 |

Torque RMS is in N·m per wheel, with LQR evaluated on each policy's visited states. Realized correction is applied actuator torque minus that baseline. Saturation counts measured torque at or above 7.999 N·m. Contact flags count episodes. Clipping telemetry applies to the residual-control path.

### Outward braking

| Seed | Arm | Strict | First-cycle braking (mm/s) | Additional outward X (mm) | Speed events | Median observed (s) | Capped mean (s) | Outside (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| — | LQR | 10/32 | +24.45 | 53.9 | 32/32 | 0.43 | 0.43 | 2.07 |
| 63 | A · Original | 10/32 | +23.17 | 57.1 | 32/32 | 0.44 | 0.45 | 2.16 |
| 63 | B · Regularized | 10/32 | +23.47 | 56.6 | 32/32 | 0.44 | 0.45 | 2.15 |
| 64 | A · Original | 4/32 | +17.38 | 74.2 | 32/32 | 0.57 | 0.57 | 2.92 |
| 64 | B · Regularized | 4/32 | +17.36 | 73.3 | 32/32 | 0.58 | 0.57 | 2.90 |
| 65 | A · Original | 9/32 | +23.11 | 58.6 | 32/32 | 0.45 | 0.45 | 2.14 |
| 65 | B · Regularized | 9/32 | +23.00 | 58.9 | 32/32 | 0.45 | 0.45 | 2.11 |

Positive first-cycle braking means a decrease in speed along the initial direction. A recovery event occurs once projected torso speed is at most 0.020 m/s, including a reversal. The capped mean assigns five seconds to misses.

### LQR cancellation and reward magnitude

| Seed | Arm | Gate full / late | Opposition full / late | Applied deduction full / late | Dot full / late (N·m)² | Cosine full / late | Realized cancellation full / late |
|---:|---|---:|---:|---:|---:|---:|---:|
| — | LQR | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | +0.0 / +0.0 | — / — | — / — |
| 63 | A · Original | 15.0% / 19.2% | 15.0% / 19.2% | 0.0% / 0.0% | -1079.6 / -442.9 | -0.5678 / -0.9979 | 99.2% / 99.1% |
| 63 | B · Regularized | 15.6% / 19.6% | 15.6% / 19.6% | 15.6% / 19.6% | -1014.0 / -435.6 | -0.5523 / -0.9978 | 99.4% / 99.5% |
| 64 | A · Original | 37.8% / 58.4% | 37.8% / 58.4% | 0.0% / 0.0% | -8331.2 / -2827.8 | -0.9087 / -0.9998 | 96.7% / 96.5% |
| 64 | B · Regularized | 36.1% / 55.9% | 36.1% / 55.9% | 36.1% / 55.9% | -7909.2 / -2606.4 | -0.9042 / -0.9997 | 96.8% / 96.5% |
| 65 | A · Original | 1.7% / 0.0% | 1.7% / 0.0% | 0.0% / 0.0% | -1070.3 / -111.6 | -0.5473 / -0.9880 | 95.5% / — |
| 65 | B · Regularized | 1.0% / 0.0% | 1.0% / 0.0% | 1.0% / 0.0% | -1112.6 / -89.1 | -0.5589 / -0.9851 | 95.3% / — |

The dot product sums LQR torque times the bounded requested residual across observed cycles. The cosine normalizes this sum by the two torque-vector norms. Gate and activation percentages use all observed samples in each window. Conditional cancellation divides the realized opposing torque, capped at the LQR demand on each gated cycle, by summed absolute gated LQR demand. It is undefined without gated demand. The two policies can visit different gated states.

| Seed | Arm | Alive | Pitch | Pitch rate | Position | Wheel speed | Effort | Slew | Opposition | Shadow cost | Total |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | LQR | +1.000000 | -0.008905 | -0.001118 | -0.008259 | -0.000748 | -0.000010 | -0.000045 | +0.000000 | 0.000000 | +0.980915 |
| 63 | A · Original | +1.000000 | -0.008515 | -0.000964 | -0.008914 | -0.000727 | -0.000009 | -0.000041 | +0.000000 | 0.000004 | +0.980830 |
| 63 | B · Regularized | +1.000000 | -0.008579 | -0.000983 | -0.008886 | -0.000733 | -0.000009 | -0.000042 | -0.000004 | 0.000004 | +0.980764 |
| 64 | A · Original | +1.000000 | -0.006824 | -0.000706 | -0.013150 | -0.000658 | -0.000007 | -0.000028 | +0.000000 | 0.000087 | +0.978628 |
| 64 | B · Regularized | +1.000000 | -0.006819 | -0.000710 | -0.012783 | -0.000656 | -0.000007 | -0.000028 | -0.000074 | 0.000074 | +0.978924 |
| 65 | A · Original | +1.000000 | -0.008764 | -0.000867 | -0.008753 | -0.000733 | -0.000010 | -0.000043 | +0.000000 | 0.000000 | +0.980829 |
| 65 | B · Regularized | +1.000000 | -0.008741 | -0.000855 | -0.008681 | -0.000732 | -0.000009 | -0.000043 | -0.000000 | 0.000000 | +0.980938 |

Reward components are means over observed confirmation cycles before the terminal adjustment. Raw traces keep the terminal adjustment separately. Shadow cost applies the same frozen equation in both arms and deducts it only in Arm B.

### Strict failure modes

| Seed | Arm | Strict failures | Exceeded 100 mm | Pitch failure | Early end | Unload | Body support | Position was the sole failed gate |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| — | LQR | 22 | 22 | 0 | 0 | 0 | 0 | 22 |
| 63 | A · Original | 22 | 22 | 0 | 0 | 0 | 0 | 22 |
| 63 | B · Regularized | 22 | 22 | 0 | 0 | 0 | 0 | 22 |
| 64 | A · Original | 28 | 28 | 0 | 0 | 0 | 0 | 28 |
| 64 | B · Regularized | 28 | 28 | 0 | 0 | 0 | 0 | 28 |
| 65 | A · Original | 23 | 23 | 0 | 0 | 0 | 0 | 23 |
| 65 | B · Regularized | 23 | 23 | 0 | 0 | 0 | 0 | 23 |

Failure flags can overlap.

## Learning diagnostics and artifact verification

![Per-update training, policy and optimizer diagnostics](stage7/optimizer.svg)

![Per-update position, pitch, effort, slew and opposition reward](stage7/reward_components.svg)

![Physical success at archived updates on the selection suite](stage7/selection.svg)

![Position and torque on one moderate and one stress-outward start](stage7/recovery_trace.svg)

The two illustrated outward cases were picked by starting condition before final replay. The first two rows show position and speed for all six policies. The bottom two rows show the LQR, requested residual and applied torque for seed 64 in each arm.

Verified 560 confirmation traces against exact stored initial states and per-cycle torque and reward identities. All 1225 final replay episodes were valid, including historical replay. Each fixed-budget model and optimizer matched its final checkpoint alias. All 42 archived update sidecars were checked for their model digest, mode, seed and update. The independent reviewer checked all 54 archive and alias pairs, including each selected-best copy. The runner verified the full training logs and physical selection ledgers.

[Six-job execution ledger](../runs/stage7_execution.gkp5aerf/summary.json) · [Final replay and all optimizer diagnostics](../runs/stage7_execution.gkp5aerf/evaluation/evaluation.json) · [Per-state gain and loss IDs and seed contrasts](../runs/stage7_execution.gkp5aerf/analysis.json) · [Artifact checksums](../runs/stage7_execution.gkp5aerf/evidence.sha256)

[WSL2 runtime versions](../runs/stage7_execution.gkp5aerf/environment.txt) · [Frozen replay source digests](../runs/stage7_execution.gkp5aerf/replay_source.sha256)

## Interpretation and limitations

Both PPO arms passed **167/240 (69.6%)** and direct LQR passed
**58/80 (72.5%)**. The arms agreed on every strict verdict within each
seed. The paired B−A differences were **0.00, 0.00 and 0.00 percentage
points**. The t interval collapses to [0.00, 0.00] from the zero
observed variance of these three threshold counts. This provides no
equivalence bound on unseen training seeds. The exact paired
sign-flip p-value is 1.00.

Regularized R2 recovered **zero** LQR-failing starts and lost **seven**
LQR successes across the three seeds. Its seedwise differences against
LQR were 0.00, −7.50 and −1.25 pp, with a mean of −2.92 pp, a seed
SD of 4.02 pp and a 95% t interval of [−12.90, +7.07] pp. Both PPO arms
preserved all nominal and inward passes. Every lost LQR success was
moderate outward, and LQR and both arms passed zero stress-outward
starts. All 560 confirmation episodes completed five seconds. Every
strict failure was solely a position violation. No PPO replay saturated
an actuator. Direct LQR had 16 saturated controller cycles. There was
no wheel unloading, unintended body support or invalid evidence.

The regularizer did not meaningfully reduce realized opposing torque
during late restoring demand. Late gated cancellation changed from
99.09% to 99.49% at seed 63 and from 96.49% to 96.48% at seed 64.
Seed 65 visited no gated states in the late window in either arm. At
seeds 63, 64 and 65 the penalty was active on 15.6%, 36.1% and 1.0%
of full-window cycles in Arm B. Gate exposure and conditional
cancellation describe different aspects of the closed-loop behavior.

Regularization shifted some continuous metrics. Across seeds the
absolute late X bias decreased by 0.07, 1.68 and 0.63 mm, while Arm B
remained above LQR's 38.4 mm on all three seeds. Arm B changed first-cycle
outward braking by +0.31, −0.02 and −0.11 mm/s and additional outward
excursion by −0.50, −0.86 and +0.28 mm. All seeds in both arms reached the
velocity tolerance on every outward start, while initial braking and
additional outward excursion were worse than direct LQR. These were
changes within the same strict-success sets.

The one-cycle archive branches isolated the immediate explicit effort
incentive and a separate contribution from evolved physical state.
The pilot shows the effect of adding this bounded cost at one training
dose. It leaves the broader closed-loop cause of cancellation unresolved.
Final-policy behavior depends on the visited states, and the gate excludes
fast outward transients. Inference is exploratory with three seeds and
one fixed budget. These MuJoCo results provide no formal stability or
hardware assurance.

The independent reviewer regraded all 560 saved confirmation trajectories
and replicated the paired counts, gains and losses, and the realized
cancellation metrics directly from the traces.

## Recommendation

**E. Retain LQR and move toward reference-command tracking without
claiming improved recovery.** LQR preserved the full nominal and inward
sets and recovered more moderate outward starts. This gated penalty
produced no new successes and left substantial cancellation at seeds
with late restoring demand. The stress-outward envelope remains a
separate unresolved control problem.
