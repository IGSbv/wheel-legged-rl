# Milestone 2.3B Stage 9A — Command-conditioned LQR imitation

## Checkpoint plan

- [x] Verify and preserve Stage 8.1. Audit the teacher's information and signs.
- [x] Freeze signed profile partitions, collect demonstrations, and verify replay and isolation.
- [x] Select the supervised budget on validation data and train seeds 66–68.
- [x] Gate the saved models offline, then run autonomous MuJoCo evaluation.
- [x] Independently reconcile the results, plots, hashes and research decision.

Stage 8.1 is pinned at `45d80b0fe695589334edfa34fb6daf678ce0576b`.
All 162 Stage 8.1 and 77 Stage 8 artifact checksums passed before
implementation. Stage 8.1 passed ten original and twelve independent
profiles, with 4.55 s settling in the known braking case. Source,
configurations, trained historical models, test and evaluation records,
and unrelated working-tree changes were preserved.
[Stage 8.1 report](lqr_reference_tracking_stage8_1.md) ·
[Artifact audit](../runs/stage9a_audit.AbnZBEFI/stage8_1.log)

## Hypothesis and information design

A small learned wheel policy may reproduce the teacher on unseen feasible
command sequences. Offline action accuracy and autonomous physical
tracking are separate outcomes. The teacher uses the unchanged planar
environment, ±8 N·m symmetric wheel action at 100 Hz, 500 Hz physics and
hip/knee posture controller.

The saved pre-action observation has ten entries in legacy order.
They are pitch (rad), pitch rate (rad/s), torso world X (m), world X
velocity (m/s), mean wheel spin (rad/s), mean hip position error (rad),
mean hip rate (rad/s), mean knee position error (rad), mean knee rate
(rad/s) and previous normalized wheel action. Only the first five enter
the teacher's wheel law. Its position, velocity and spin feedback follow
the active position and speed reference. Acceleration shapes the reference
trajectory and has no direct feedforward term. The added hold term depends
on position error, the current reference-only blend, and the published
0.12 N·m cap with added gain 2.24 N·m/m.

| Student feature, in order | Unit | Fixed scaling denominator |
|---|---|---:|
| Pitch | rad | 0.04 |
| Pitch rate | rad/s | 0.50 |
| X minus current reference X | m | 0.05 |
| X velocity minus current reference velocity | m/s | 0.10 |
| Mean wheel spin minus torso X velocity divided by wheel radius | rad/s | 0.80 |
| Current hold blend times position error bounded at ±0.12/2.24 | m | 0.04 |

The wheel feature is a rolling discrepancy. It need not equal contact-point
slip during pitch or posture motion. Together with velocity error it
reconstructs the teacher's reference-relative wheel-spin term. The last
coordinate supplies the mode-dependent information without a labeled
action or any teacher gains as neural weights. The bound is published
teacher geometry in error space. The teacher is affine in these
engineered coordinates before actuator clipping, up to float32 rounding.
This pilot therefore tests learned coefficients and autonomous behavior
with teacher-informed coordinates. It does not test discovery of the
control law from an unstructured observation.

A separate reference-only clock advances the hold blend using the
previous interval's mode and whether motion has occurred. The same
features can be computed at deployment time from current state and
commands. The raw demonstration also stores the currently active
command, hold target, acceleration and mode for audit. These fields,
future commands, future states, outcomes and teacher actions are
excluded from the student forward pass.

The student is a bias-free 6→64→64→1 MLP with LeakyReLU hidden layers.
It takes the odd component `(f(z) − f(−z))/2` to preserve zero command
at zero tracking error and support signed motion. All weights are
learned. MSE fits the normalized teacher wheel command, 1 unit per
8 N·m. Output is clamped once to [−1,1] before entering the unchanged
environment. The only autonomous wheel action is this student output.

## Frozen demonstrations and split isolation

The collector uses the validated Stage 8.1 simulation route. A control
record contains the pre-action physical observation, current reference
and exact blend, normalized wheel command and its N·m equivalent. It
also stores both measured wheel torques, qpos/qvel at the adjoining
sample boundaries, command segment and phase, clock, contact/load
evidence and a stable trajectory ID. The label is the command returned
for that same observation before stepping MuJoCo.

The protocol fixed 48 training, 16 validation and 16 independent final
trajectories. Each partition has equal counts per category and both signs
in each movement category. Categories are stationary hold, cruise, stop,
reversal, position move-and-hold, return to origin, pitch disturbance and
velocity disturbance. Signed command schedules remain in the 0.15 m/s
and 0.12 m/s² Stage 8.1 reference envelope. Duration variations preserve
the required terminal dwell. The three partitions have disjoint names,
seeds, complete initial coordinates and ordered command schedules.
Their exact generalized starts and schedules are also disjoint from the
22 historical Stage 8.1 tracking episodes.

| Causal command phase | Training ticks | Validation ticks |
|---|---:|---:|
| Stationary | 6,012 | 2,516 |
| Ramp | 4,309 | 1,458 |
| Cruise | 20,043 | 6,613 |
| Braking | 5,257 | 1,798 |
| Reversal | 1,205 | 413 |
| Hold entry | 2,100 | 700 |
| Hold | 38,795 | 12,936 |
| **Total** | **77,721** | **26,434** |

The loss weights each tick by training-set reciprocal phase frequency,
normalized so the average sample weight is one. Each complete optimization
epoch has the same weight mass across all seven phases. The optimizer
visits every sample once in each epoch. This gives short transitions
substantial influence without duplicating any samples. All 104,155 labels
were reassembled from their raw tracks and checked against the exact
teacher control and observations. Sixteen complete replays, one per
category in each data split, regenerated identical evidence. The
independent audit also reproduced torque from the six saved features
with less than 3.3 × 10⁻⁷ N·m maximum discrepancy across the two splits.

| Fingerprint | Digest |
|---|---|
| Frozen Stage 9A protocol SHA-256 | `a783370108186725638b31abc19beaa7696052b5f78c23a7b7d0ddac7315f3a6` |
| Demonstration dataset SHA-256 | `4a707b9f2e722c4089c9c77ef13f948d1d73bc2269d3bb196ce20f8d228f07e0` |
| Collector and causal source SHA-256 | `fcf0983ed36bf64793b9b28ced6f2d447e911ef7000fc595e295a0a8855feb59` |
| Training source SHA-1 | `ef4c66f7db75bf3a2bc71778af2bae4b14335579` |
| Unchanged MJCF SHA-1 | `d02d7cb752932885ad48cf8edb38c6b4ddd80252` |

The full Stage 8.1 tracking acceptance dictionary and each planned
horizon were frozen with the novel profiles before optimization. The
confirmation partition supplied neither training nor validation labels.

[Frozen signed protocol](stage9a/protocol_v1.json) ·
[Dataset inventory and array fingerprints](../runs/stage9a_pilot.1cXS4pvZ/dataset/manifest.json) ·
[Deep pre-action audit](../runs/stage9a_pilot.1cXS4pvZ/dataset_audit.json)

## Supervised budget and offline acceptance

The PyTorch CPU student has 4,544 trainable weights. The three
learners use distinct initializations and shuffle streams. They
share the fixed feature scales, phase weighting, batch size 2,048,
Adam learning rate 0.003 and cosine schedule toward 0.000015 over
64 epochs. The input scales are engineering constants and there are
no fitted normalization statistics.

A separate seed-65 run used training and validation only. At the
predeclared budgets of 24, 40 and 64, its validation-selected
checkpoints had 0.969, 0.720 and 0.644 mN·m RMSE. The 24-epoch
budget first met the convergence rule of 8 mN·m global and near-zero
RMSE and 20 mN·m transition RMSE. Seeds 66–68 each ran 24 epochs
under the same schedule. The chosen checkpoint minimizes validation
phase-macro RMSE. Every epoch and initial model, optimizer state,
loss, learning rate and validation breakdown was retained.

| Seed | Selected epoch | MAE (mN·m) | RMSE (mN·m) | 95th percentile abs. error (mN·m) | Meaningful signs correct | Raw clipping |
|---:|---:|---:|---:|---:|---:|---:|
| 66 | 24 | 0.545 | 0.750 | 1.336 | 100% | 0% |
| 67 | 22 | 0.499 | 0.844 | 1.535 | 100% | 0% |
| 68 | 24 | 0.472 | 0.738 | 1.481 | 100% | 0% |

| Validation phase | Seed 66 RMSE (mN·m) | Seed 67 RMSE (mN·m) | Seed 68 RMSE (mN·m) |
|---|---:|---:|---:|
| Stationary | 0.982 | 1.264 | 0.976 |
| Ramp | 0.911 | 0.794 | 1.156 |
| Cruise | 0.784 | 1.068 | 0.837 |
| Braking | 1.068 | 1.249 | 1.046 |
| Reversal | 0.785 | 0.826 | 0.871 |
| Hold entry | 0.816 | 0.943 | 0.883 |
| Hold | 0.583 | 0.453 | 0.448 |

The offline gate required RMSE at most 20 mN·m, 95th percentile at most
33 mN·m, near-zero RMSE at most 15 mN·m, each critical transition RMSE
at most 40 mN·m, meaningful sign agreement at least 98.5% at or above
0.05 N·m teacher magnitude, and no more than 0.1% raw clipping.
All three checkpoints passed reload, scales, deterministic inference
and metadata checks. The independent reviewer implemented a NumPy
forward pass and matched all validation statistics within 10⁻⁷ N·m.
The detailed record includes command-category errors, signed bias,
near-rest error, output and teacher quantiles, and every checkpoint hash.

[Development budget](../runs/stage9a_pilot.1cXS4pvZ/optimizer_probe/budget.json) ·
[Seed 66 manifest](../runs/stage9a_pilot.1cXS4pvZ/students/seed_66/manifest.json) ·
[Seed 67 manifest](../runs/stage9a_pilot.1cXS4pvZ/students/seed_67/manifest.json) ·
[Seed 68 manifest](../runs/stage9a_pilot.1cXS4pvZ/students/seed_68/manifest.json) ·
[Offline gate and action metrics](../runs/stage9a_pilot.1cXS4pvZ/students/offline.json)

## Closed-loop protocol and decision rule

Evaluate the pinned teacher and each selected checkpoint with identical
predeclared starts and schedules. Include the 16 held-out validation
tracks, both historical Stage 8.1 sets of 10 and 12, and the 16 novel
confirmations. Validation rollouts are supporting outcomes because that
partition participated in offline checkpoint selection. New confirmation
never influences checkpoint choice.

The original persistent stop criteria and physical grader are unchanged.
A student is ready for the next research experiment only if all three
seeds retain the teacher's strict passing set on the historical and new
confirmation suites, with physically valid complete episodes. Intermediate
teacher comparisons are diagnostic. A separate offline replay calculates
what the teacher would do at the student's saved states, after the
autonomous trajectory ends. This measures same-state imitation error and
possible distribution shift without influencing the applied action.

### Regression and preflight evidence

The complete test run passed 71 physics and 214 RL tests, including nine
new Stage 9A tests. They cover action/label alignment, causal mode flags
and blend, phase weighting, split isolation, normalization, clipping,
checkpoint binding, reproducible autonomous action and corrupted trace
rejection. The exact historical stationary teacher comparison covered
239 starts and 119,500 intervals. The four stationary success counts
remain 15/15, 48/64, 60/80 and 58/80, with zero differences in the
paired traces. The teacher also reproduced all 22 archived Stage 8.1
moving-reference trajectories exactly during final evaluation.

[Closed-loop preflight](../runs/stage9a_pilot.1cXS4pvZ/release.json) ·
[Physics tests](../runs/stage9a_pilot.1cXS4pvZ/physics.log) ·
[RL tests](../runs/stage9a_pilot.1cXS4pvZ/rl.log) ·
[Stationary teacher parity](../runs/stage9a_pilot.1cXS4pvZ/parity.json) ·
[Dataset collector](../scripts/stage9a_data.py) ·
[Student and inputs](../controllers/command_imitation.py) ·
[Supervised training](../scripts/stage9a_train.py) ·
[Autonomous evaluator](stage9a/evaluate.py)

## Autonomous MuJoCo evaluation

| Suite | Controller | Strict pass | Full horizon | Teacher passes lost | X RMS mean / peak max (mm) | V RMS mean / peak max (mm/s) |
|---|---|---:|---:|---|---:|---:|
| validation | [Teacher](../runs/stage9a_pilot.1cXS4pvZ/evaluation/teacher/results.json) | 16/16 | 16/16 | — | 12.50 / 52.89 | 9.67 / 45.36 |
| validation | [Seed 66](../runs/stage9a_pilot.1cXS4pvZ/evaluation/seed_66/results.json) | 16/16 | 16/16 | — | 12.51 / 52.92 | 9.68 / 45.36 |
| validation | [Seed 67](../runs/stage9a_pilot.1cXS4pvZ/evaluation/seed_67/results.json) | 16/16 | 16/16 | — | 12.48 / 52.81 | 9.67 / 45.36 |
| validation | [Seed 68](../runs/stage9a_pilot.1cXS4pvZ/evaluation/seed_68/results.json) | 16/16 | 16/16 | — | 12.50 / 52.83 | 9.67 / 45.36 |
| historical regression | [Teacher](../runs/stage9a_pilot.1cXS4pvZ/evaluation/teacher/results.json) | 10/10 | 10/10 | — | 13.87 / 61.81 | 9.88 / 55.61 |
| historical regression | [Seed 66](../runs/stage9a_pilot.1cXS4pvZ/evaluation/seed_66/results.json) | 10/10 | 10/10 | — | 13.88 / 61.92 | 9.89 / 55.65 |
| historical regression | [Seed 67](../runs/stage9a_pilot.1cXS4pvZ/evaluation/seed_67/results.json) | 10/10 | 10/10 | — | 13.84 / 61.78 | 9.87 / 55.62 |
| historical regression | [Seed 68](../runs/stage9a_pilot.1cXS4pvZ/evaluation/seed_68/results.json) | 10/10 | 10/10 | — | 13.86 / 61.81 | 9.88 / 55.64 |
| historical confirmation | [Teacher](../runs/stage9a_pilot.1cXS4pvZ/evaluation/teacher/results.json) | 12/12 | 12/12 | — | 13.49 / 58.60 | 10.16 / 54.77 |
| historical confirmation | [Seed 66](../runs/stage9a_pilot.1cXS4pvZ/evaluation/seed_66/results.json) | 12/12 | 12/12 | — | 13.50 / 58.70 | 10.17 / 54.80 |
| historical confirmation | [Seed 67](../runs/stage9a_pilot.1cXS4pvZ/evaluation/seed_67/results.json) | 12/12 | 12/12 | — | 13.47 / 58.57 | 10.15 / 54.78 |
| historical confirmation | [Seed 68](../runs/stage9a_pilot.1cXS4pvZ/evaluation/seed_68/results.json) | 12/12 | 12/12 | — | 13.49 / 58.59 | 10.16 / 54.80 |
| confirmation | [Teacher](../runs/stage9a_pilot.1cXS4pvZ/evaluation/teacher/results.json) | 16/16 | 16/16 | — | 12.05 / 45.59 | 9.36 / 42.41 |
| confirmation | [Seed 66](../runs/stage9a_pilot.1cXS4pvZ/evaluation/seed_66/results.json) | 16/16 | 16/16 | — | 12.06 / 45.60 | 9.37 / 42.41 |
| confirmation | [Seed 67](../runs/stage9a_pilot.1cXS4pvZ/evaluation/seed_67/results.json) | 16/16 | 16/16 | — | 12.04 / 45.49 | 9.36 / 42.41 |
| confirmation | [Seed 68](../runs/stage9a_pilot.1cXS4pvZ/evaluation/seed_68/results.json) | 16/16 | 16/16 | — | 12.05 / 45.55 | 9.36 / 42.41 |

Reported RMS means average episode RMS values. Peak maxima take the maximum across profiles. The result files link every score to its compressed raw trajectory.

### Independent confirmation physical and stopping outcomes

| Controller | Longest speed / joint settle (s) | Max overshoot (mm) | Max reversal lag (s) | Final pitch RMS mean / peak max (°) | Applied torque RMS mean / peak max (N·m) | Min wheel load (N) | Sat. / unload / contact / invalid |
|---|---:|---:|---:|---:|---:|---:|---:|
| Teacher | 0.20 / 4.40 | 29.11 | 0.23 | 0.007 / 1.87 | 0.050 / 1.527 | 36.60 | 0 / 0 / 0 / 0 |
| Seed 66 | 0.20 / 4.39 | 29.16 | 0.23 | 0.007 / 1.87 | 0.050 / 1.529 | 36.60 | 0 / 0 / 0 / 0 |
| Seed 67 | 0.20 / 4.40 | 29.03 | 0.23 | 0.007 / 1.87 | 0.050 / 1.536 | 36.58 | 0 / 0 / 0 / 0 |
| Seed 68 | 0.20 / 4.39 | 29.15 | 0.23 | 0.007 / 1.87 | 0.050 / 1.535 | 36.58 | 0 / 0 / 0 / 0 |

### Independent outcomes by state

| Frozen profile | Teacher / 66 / 67 / 68 | X RMS by policy (mm) | Joint settling by policy (s) | Final X error by policy (mm) |
|---|---|---|---|---|
| confirmation_stationary_00 | PASS/PASS/PASS/PASS | 2.49/2.50/2.50/2.48 | 0.00/0.00/0.00/0.00 | -0.50/-0.49/-0.50/-0.46 |
| confirmation_stationary_01 | PASS/PASS/PASS/PASS | 3.02/3.04/3.02/3.01 | 0.00/0.00/0.00/0.00 | -0.82/-0.80/-0.81/-0.80 |
| confirmation_cruise_00 | PASS/PASS/PASS/PASS | 9.31/9.30/9.31/9.31 | —/—/—/— | 10.50/10.46/10.45/10.52 |
| confirmation_cruise_01 | PASS/PASS/PASS/PASS | 10.01/10.01/9.97/10.00 | —/—/—/— | -11.83/-11.82/-11.64/-11.80 |
| confirmation_stop_00 | PASS/PASS/PASS/PASS | 14.45/14.47/14.43/14.46 | 4.16/4.18/4.16/4.17 | 0.54/0.47/0.59/0.59 |
| confirmation_stop_01 | PASS/PASS/PASS/PASS | 11.00/10.99/10.98/10.98 | 3.64/3.63/3.63/3.62 | -1.50/-1.36/-1.53/-1.42 |
| confirmation_reversal_00 | PASS/PASS/PASS/PASS | 17.89/17.90/17.85/17.88 | 0.93/0.92/0.96/0.93 | -0.39/-0.21/-0.46/-0.24 |
| confirmation_reversal_01 | PASS/PASS/PASS/PASS | 17.93/17.94/17.89/17.92 | 2.32/2.35/2.33/2.34 | -0.60/-0.66/-0.50/-0.58 |
| confirmation_position_hold_00 | PASS/PASS/PASS/PASS | 12.53/12.55/12.52/12.54 | 3.14/3.15/3.14/3.15 | -1.32/-1.43/-1.29/-1.35 |
| confirmation_position_hold_01 | PASS/PASS/PASS/PASS | 12.98/12.98/12.97/12.97 | 3.69/3.68/3.68/3.68 | -0.70/-0.52/-0.74/-0.56 |
| confirmation_return_origin_00 | PASS/PASS/PASS/PASS | 13.79/13.79/13.78/13.79 | 2.38+3.41/2.40+3.41/2.38+3.40/2.39+3.40 | -1.29/-1.14/-1.31/-1.19 |
| confirmation_return_origin_01 | PASS/PASS/PASS/PASS | 15.02/15.02/15.00/15.02 | 3.81+2.88/3.80+2.90/3.82+2.88/3.80+2.89 | -0.44/-0.51/-0.34/-0.41 |
| confirmation_pitch_disturbance_00 | PASS/PASS/PASS/PASS | 11.09/11.10/11.08/11.12 | 3.76/3.77/3.76/3.78 | -0.20/-0.27/-0.10/-0.14 |
| confirmation_pitch_disturbance_01 | PASS/PASS/PASS/PASS | 11.96/11.95/11.93/11.93 | 4.33/4.33/4.33/4.31 | -1.83/-1.70/-1.85/-1.75 |
| confirmation_velocity_disturbance_00 | PASS/PASS/PASS/PASS | 14.67/14.70/14.64/14.68 | 3.36/3.36/3.35/3.37 | -0.38/-0.46/-0.29/-0.34 |
| confirmation_velocity_disturbance_01 | PASS/PASS/PASS/PASS | 14.70/14.70/14.68/14.68 | 4.40/4.39/4.40/4.39 | -1.99/-1.86/-2.01/-1.92 |

Multi-target position trajectories show one settle time per hold, joined by +. The final X error is signed. The raw result records preserve every per-profile metric and failure reason.

### Same-state teacher comparisons on student trajectories

| Seed | Validation closed-loop RMSE (mN·m) | Confirmation RMSE (mN·m) | Braking / reversal / hold-entry confirmation RMSE (mN·m) | Signed low hold torque bias (mN·m) | Best transition lag (ticks) |
|---:|---:|---:|---:|---:|---:|
| 66 | 0.793 | 0.783 | 0.944/0.864/1.033 | -0.393 | 0 |
| 67 | 0.842 | 0.792 | 1.114/0.948/0.810 | 0.224 | 0 |
| 68 | 0.753 | 0.692 | 0.921/0.822/0.896 | -0.086 | 0 |

Low hold torque bias projects student-minus-teacher error along the teacher's command sign for hold magnitudes from 0.005 to 0.05 N·m. The lag scan offsets sample alignment by up to 100 ms around transitions. It is a diagnostic of waveform alignment.

## Learning and tracking curves

![Validation action learning curves](stage9a/learning.svg)

![brake to stop comparison](stage9a/brake_to_stop.svg)

![confirmation stop 00 comparison](stage9a/confirmation_stop_00.svg)

![confirmation reversal 01 comparison](stage9a/confirmation_reversal_01.svg)

![confirmation return origin 00 comparison](stage9a/confirmation_return_origin_00.svg)


## Interpretation and limitations

All three students reproduced the teacher's strict passing set. Each
completed 54 of 54 profiles across the four suites, with 16 of 16
independent passes per seed. No teacher-successful profiles were lost
in any partition. All 216 trajectories were physically valid and
completed their declared horizons. There was no raw neural clipping,
actuator saturation, wheel unloading or unintended torso/leg support.
The independent reviewer reconciled all 351,024 control intervals,
including a separate NumPy check of the neural command at every student
tick and the equality of that command with measured wheel torque.

In the original braking profile, the teacher settled at 4.55 s and the
students at 4.56, 4.55 and 4.56 s. All four entered the sustained speed
band at 0.16 s after hold. The slowest independent stop settled in
4.39–4.40 s across students, with peak overshoot 29.03–29.16 mm. Maximum
independent reversal lag remained 0.23 s for every controller. Both
independent return-to-origin profiles finished within 1.32 mm of target
for every student. These results are inside the earlier stationary,
movement, contact and settling limits.

The largest observed paired differences across all suites were
0.096 mm in per-profile position RMS, 0.126 mm in peak position error and
0.04 s in joint settling. There was no material degradation in the
validated behaviors. Neither braking nor reversal showed a lost strict
pass. In the independent closed-loop evaluation, same-state action RMSE
was 0.692–0.792 mN·m, comparable to teacher-distribution held-out
errors. The low hold-torque signed errors differed in sign between
seeds. Alignment was best at zero lag for every seed and suite. This
supports reproduction of low hold torques and transition behavior
without substantial observed error amplification.

This pilot provides deterministic MuJoCo evidence at three initializations
and a finite set of command profiles. It benefits from fixed physical
coordinates that make the teacher's command nearly linear, and from a
shared deterministic planner. It does not establish performance after
removing those coordinates, increasing the disturbance envelope, adding
sensor noise, changing dynamics or transferring to hardware. The
closed-loop records support the tested task, with no claim about
generalization to every feasible command or disturbance.

[Full evaluation matrix and trace inventory](../runs/stage9a_pilot.1cXS4pvZ/evaluation/summary.json) ·
[Aggregated results and diagnostics](../runs/stage9a_pilot.1cXS4pvZ/analysis.json) ·
[Release decision](../runs/stage9a_pilot.1cXS4pvZ/decision.json) ·
[Checksums](../runs/stage9a_pilot.1cXS4pvZ/evidence.sha256)

## Reproduction

Use the recorded source and the existing WSL2 virtual environments.
The commands below create a new experiment directory. Regenerating
data reproduces canonical trajectory contents and arrays. Manifest
hashes also bind the compressed archive bytes, which carry compression
headers. The last evaluation command uses the saved dataset and saved
model bindings from the completed experiment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=disable PYTHONNOUSERSITE=1
unset PYTHONPATH
repro=$(mktemp -d runs/stage9a_repro.XXXXXXXX)
.venv-rl/bin/python -m scripts.stage9a_data collect "$repro/dataset"
.venv-rl/bin/python -m scripts.stage9a_data audit "$repro/dataset" --audit-output "$repro/audit.json"
.venv-rl/bin/python -m scripts.stage9a_train develop \
  "$repro/dataset" "$repro/audit.json" "$repro/optimizer_probe"
.venv-rl/bin/python -m scripts.stage9a_train pilot \
  "$repro/dataset" "$repro/audit.json" "$repro/students" --development "$repro/optimizer_probe"
.venv-rl/bin/python -m docs.stage9a.teacher_audit "$repro/parity.json"
scripts/test.sh tests/test_robot.py tests/test_collision_clearance.py tests/test_balance_readiness.py
scripts/test_rl.sh tests/test_stage4.py tests/test_stage5.py tests/test_stage6.py tests/test_stage7.py \
  tests/test_stage8.py tests/test_stage8_1.py tests/test_stage9a.py
saved=runs/stage9a_pilot.1cXS4pvZ
.venv-rl/bin/python -m docs.stage9a.evaluate "$saved/dataset" "$saved/students" \
  "$repro/evaluation" --release "$saved/release.json"
sha256sum -c "$saved/evidence.sha256"
```

## Recommendation

**A. Behavior cloning is sufficiently reliable to justify PPO
fine-tuning on commanded tracking.** The justification is confined to
a controlled simulator study initialized from this supervised policy
and judged against the same classical control baseline. The teacher
remains the comparison controller.
