# Milestone 2.3D Stage 9D — Targeted startup-hold imitation

**GO for the tested startup-hold envelope.** All three autonomous
students recovered both known holds, retained all 32 independent H-expert
successes, and reproduced all 54 historical BC trajectories per seed.

## Checkpoint plan

- [x] Preserve Stage 9C and confirm the historical evidence and frozen BC identities.
- [x] Reproduce the feature ambiguity and freeze physically initialized, disjoint partitions.
- [x] Collect and audit same-state expert labels and select the supervised budget on development evidence.
- [x] Train three corrections, verify exact inactive parity and all regression gates.
- [x] Evaluate the sealed checkpoints and reconcile the physical evidence independently.

The selective Stage 9C checkpoint is d95b53c. All 162 Stage 8.1,
472 Stage 9A, 1,345 Stage 9B and 567 Stage 9C archive digests matched.
The installed read-only review-agent skill was used. A MuJoCo-specific
skill was absent from the available catalogue and installed paths checked.
The existing WSL2 MuJoCo setup and test wrappers remain in place. New
experimental source is isolated under this versioned namespace so the
historical legacy source hash remains intact.

[Stage 9C expert report](recovery_feasibility_stage9c.md) ·
[Stage 9C demonstration specification](stage9c/hold_demonstration_spec.md) ·
[Stage 9A frozen BC](command_imitation_stage9a.md) ·
[Stage 9B evidence](command_ppo_finetuning_stage9b.md) ·
[Stage 8.1 original reference controller](lqr_reference_tracking_stage8_1.md) ·
[Rechecked historical archives](../runs/stage9d_hold.3Uh2sAfS/historical_audit.txt)

## Verified information and torque contract

The teacher is the unchanged Stage 9C H-only controller with cap
0.170 N·m. It arms once at the first tracked observation if the current
reference is holding and the absolute relative X error formed from
the actual float observation is strictly greater than 34 mm.
The blend is zero on that first action, rises linearly over 0.40 s and
is permanently cleared before the first nonholding action. The old
post-motion Stage 8.1 hold blend remains separate. The student implements
this deterministic state machine using the validated threshold and
duration. Causal inputs include the current reference mode and clock, and
the stored startup instant. No command schedule enters the predictor.

H computes P = clip(14 eX, ±0.170 N·m) and an inward speed target
−0.055 P. Its additional requested torque per wheel is the startup
blend multiplied by clip(P − 2.24 eX + 24(v + 0.055 P), ±0.36 N·m).
This follows the actual H source and unchanged physical actuator
mapping. It is a speed-regulated restoring law for startup hold.

An exact six-feature alias has vector [0, 0, 0.0625, 0, 0, 0].
A fully armed stationary hold requires +0.3944 N·m. A steady moving
reference at +0.140625 m/s with the same error state and wheel speed
1.5625 rad/s requires +0.1400 N·m. The seventh input is the unitless
current startup blend in [0,1]. With the additional feature, the
seven-coordinate expression reconstructed the archived applied H force to
within 2.98×10⁻⁸ N·m across all 7,826 active prior demonstration ticks.
The shifted wheel speed is wheel-spin discrepancy + velocity error/0.09.
The old post-motion supplement is 2.24 times the sixth feature. With
positive startup blend the reference is stationary, so actual torso
velocity equals the fourth feature. These identities determine the
active H torque and corresponding seed-specific label to runtime
numerical precision. Float32 rounding of translated world coordinates
does not require bitwise equality of a reconstructed formula.
Actual training labels always use measured and exactly paired actions.

| Input in order | Physical meaning | Scale |
|---|---|---:|
| Pitch | rad | 0.04 |
| Pitch rate | rad/s | 0.50 |
| Position error | actual minus reference (m) | 0.05 |
| Speed error | actual minus reference (m/s) | 0.10 |
| Rolling discrepancy | wheel rad/s minus actual m/s divided by 0.09 m | 0.80 |
| Old hold feature | Stage 8.1 blend times bounded position error (m) | 0.04 |
| Startup hold blend | causal current ramp scalar | 1.00 |

[Exact alias and reconstruction evidence](../runs/stage9d_hold.3Uh2sAfS/feature_audit.json) ·
[Frozen H controller](stage9c/controller.py) ·
[Student and causal startup state](stage9d/controller.py)

## Learned correction and bound

Each student runs its pinned Stage 9A actor as originally implemented.
When startup blend is zero, the wrapper returns that actor's exact
single-state float32 action before running any learned correction.
The BC weights are never optimized. When startup blend is positive,
the wrapper adds the correction in N·m to the scalar BC wheel action
and clips the total to ±8 N·m before the symmetric actuator interface.

The 422-parameter correction module uses a trainable clipped-X basis
with free amplitude and knee plus learned linear X and V terms and a
learned intermediate cap. Its output is multiplied by the exact
startup blend. A signed 7→16→16→1 SiLU trim is bounded by 0.14 N·m
and multiplied by min(1, 40 × blend). The two outputs are added and
clipped to ±0.40 N·m. The trim picks up the residual disagreement
of the frozen BC actor on displaced starts, and reaches its allowed
envelope by the first positive blend tick. Sign reflection negates
the six physical features and keeps the control-mode feature fixed.
The construction preserves zero correction at zero features and
allows continuous interpolation within an active startup. The
network is initialized with approximate physical scales and fits
all its trainable coefficients from paired supervised data. The
validated H gains and H torque do not enter the deployed wheel path.

The expanded archive measured paired target peaks of
0.304210 / 0.292245 / 0.295717 N·m for the three seed mappings, a
0.297 N·m maximum active H supplement and a 1.256 N·m maximum
applied wheel torque, leaving at least 6.744 N·m of observed actuator
headroom. Every target is within the absolute 0.40 N·m cap.
A single ±0.40 × blend envelope would exclude 368 / 220 / 93
otherwise valid labels, primarily during initial ramp. In particular,
the paired target can include a larger same-state BC approximation
gap even when H has only begun its ramp. No labels were clipped to
hide a ramp error. The 0.14 N·m trim covers the observed maximum
0.103 N·m same-state BC discrepancy in these data. Physical
headroom in the tested trajectories does not imply a stability bound
outside this operating envelope.

## Frozen collection, labels and training

Training and validation use 8 and 2 examples per signed family,
respectively. Families cover initially stationary, modest inward
and outward velocity, near-threshold activation, departure into
commanded movement, and nominal preservation. The frozen 32 cases
include 16 signed recovery and 16 signed preservation profiles.
They vary hold time, initial state, command timing and distance.
Physical initialization checks wheel load, geometry, hard joint
limits and consistent rolling. The original 7.50 s settling deadline
and full physical grader are unchanged.

Initial qpos/qvel pairs and entire command schedules are disjoint within
and across all new partitions and from the historical, known failure,
prior confirmation and old demonstration pools. A mechanical tick-shift
rule resolves schedule collisions during freezing without simulation
feedback. Whole trajectories belong to exactly one split. The four
Stage 9C demonstrations were used for the information and bound audit
only. The Stage 9B known holds, Stage 9C independent holds and the new
32-case set never influence checkpoint selection. There are 96 successful
new training and 24 successful new validation trajectories. All attempts
passed and are retained.

For each state, the unchanged H controller drove the physical
actuation. The collector replayed each exact pre-action observation
and current reference to verify H's command and both applied torques
and to compute all three frozen BC torques through the scalar runtime
inference path. An active target is H applied torque minus frozen
BC applied torque from that same observation. H requested and applied
wheel torque agreed in the observed unsaturated data. Inactive targets
are exactly zero, by design. Recorded H action, applied contact
outcomes, future commands and future state never enter the features.

Training contains 162,646 controller ticks (116,632 active).
Validation contains 38,879 (28,086 active). The supervised loss
weights each phase total rather than using sample count as its weight.

| Phase | Train ticks | Validation ticks | Loss weight |
|---|---:|---:|---:|
| Inactive | 46,014 | 10,793 | 0 |
| Ramp | 3,120 | 780 | 0.25 |
| Engaged, absolute X error ≥34 mm | 13,341 | 3,526 | 0.19 |
| Engaged, intermediate error | 19,176 | 4,795 | 0.15 |
| Near target, absolute X error ≤12 mm | 80,355 | 18,825 | 0.24 |
| Last 40 active ticks before a movement command | 640 | 160 | 0.17 |

The offline departure tag is used only to weight and report training
labels. It is not an input or a predictor. The matched seeds 72, 73 and 74
use BC 66, 67 and 68. Only the correction parameters are optimized using
CPU Adam with 2,048-tick batches and a cosine schedule from initial
0.002 to 0.00036. A separate supervised development convergence probe
selected the earliest late milestone within 5% of the best validation
weighted MSE. Epoch 30 qualified, so each production seed trained 30
epochs and 1,710 Adam updates. The validation rank uses phase-weighted
MSE, with departure RMSE and epoch as tie-breakers. Selected and final
checkpoints are both epoch 30 for all seeds. All planned snapshots,
optimizer states, BC hashes and feature scales are archived.

[Dataset and split hashes](../runs/stage9d_hold.3Uh2sAfS/dataset/manifest.json) ·
[Frozen profiles and exact starts](stage9d/protocol_v1.json) ·
[Independent full dataset audit](../runs/stage9d_hold.3Uh2sAfS/independent_dataset_review.txt) ·
[Budget calculation](../runs/stage9d_hold.3Uh2sAfS/budget.json) ·
[Training ledger](../runs/stage9d_hold.3Uh2sAfS/training/summary.json)

## Physical evaluation and preservation gate

All 71 physics and 238 RL/controls tests passed, including eight
new Stage 9D regressions. The regressions cover exact zero correction,
sign reflection, finite clipped actuation, label pairing and the
causal latch. Changing a future command leaves the prior wheel command,
qpos/qvel, loads and contacts bit-exact. The original MJCF and the
100 Hz wheel command and 500 Hz physics timing are unchanged.
The short autonomous smoke used a fixed 250-cycle approval horizon
on a held-out development start, to verify actual bounded actuation
and the contact witness. It does not measure final settling.

The autonomous comparison includes original Stage 8.1 LQR, all three
frozen BC actors, the verified H expert and three separately seeded
corrections. Original archived baseline traces are reused only after
identity and physical grade verification. H shadow evaluations on the
student's observed states run after the autonomous physical rollout
has been recorded. The comparison helps diagnose imitation errors
and has no route to the executed wheel action. Release requires no
loss of the mapped BC's strict successes, both known failures
recovered, full independently paired H retention, strict improvement
in both signs and complete physical validity.

[Physics log](../runs/stage9d_hold.3Uh2sAfS/physics.log) ·
[RL log](../runs/stage9d_hold.3Uh2sAfS/rl.log) ·
[Exact preservation and smoke evidence](../runs/stage9d_hold.3Uh2sAfS/preservation/summary.json) ·
[Preflight proof](../runs/stage9d_hold.3Uh2sAfS/release.json)

## Supervised checkpoint results

| Seed | Selected epoch | Active MAE / RMSE / P95 (mN·m) | Ramp RMSE | Near-target RMSE | Departure RMSE | Active sign agreement | Residual clips |
|---|---:|---:|---:|---:|---:|---:|---:|
| [72](../runs/stage9d_hold.3Uh2sAfS/training/seed_72/manifest.json) | 30 | 1.435 / 2.278 / 4.265 | 6.979 | 0.967 | 0.878 | 99.15% | 0 |
| [73](../runs/stage9d_hold.3Uh2sAfS/training/seed_73/manifest.json) | 30 | 0.886 / 1.387 / 2.788 | 4.470 | 0.754 | 0.520 | 99.56% | 0 |
| [74](../runs/stage9d_hold.3Uh2sAfS/training/seed_74/manifest.json) | 30 | 1.026 / 1.832 / 2.468 | 5.070 | 0.997 | 1.073 | 98.61% | 0 |

Sign agreement excludes |target| below 0.5 mN·m. The manifest retains every phase, epoch loss, full checkpoint and optimizer hash.

## Autonomous physical comparison

| Controller | Development | Historical | Stage 9B preservation | Stage 9C nominal | Known holds | Stage 9C holds | New preservation | New hold | H successes retained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original LQR | 4/24 | 54/54 | 16/16 | 12/12 | 0/2 | 0/12 | 16/16 | 1/16 | 17/32 |
| H expert | 24/24 | 54/54 | 16/16 | 12/12 | 2/2 | 12/12 | 16/16 | 16/16 | 32/32 |
| BC 66 | 4/24 | 54/54 | 16/16 | 12/12 | 0/2 | 0/12 | 16/16 | 1/16 | 17/32 |
| BC 67 | 5/24 | 54/54 | 16/16 | 12/12 | 0/2 | 0/12 | 16/16 | 2/16 | 18/32 |
| BC 68 | 4/24 | 54/54 | 16/16 | 12/12 | 0/2 | 0/12 | 16/16 | 1/16 | 17/32 |
| Student 72 | 24/24 | 54/54 | 16/16 | 12/12 | 2/2 | 12/12 | 16/16 | 16/16 | 32/32 |
| Student 73 | 24/24 | 54/54 | 16/16 | 12/12 | 2/2 | 12/12 | 16/16 | 16/16 | 32/32 |
| Student 74 | 24/24 | 54/54 | 16/16 | 12/12 | 2/2 | 12/12 | 16/16 | 16/16 | 32/32 |

### Known hold settling

| Controller | Positive speed/joint settle (s) | Negative speed/joint settle (s) | Positive/negative position RMS (mm) |
|---|---:|---:|---:|
| Original LQR | 0.44 / 13.56 | 0.37 / 15.67 | 31.13 / 32.50 |
| H expert | 0.35 / 6.49 | 0.33 / 6.65 | 25.57 / 25.90 |
| BC 66 | 0.43 / 13.96 | 0.37 / 16.07 | 31.62 / 32.99 |
| BC 67 | 0.43 / 13.38 | 0.35 / 15.33 | 31.00 / 32.31 |
| BC 68 | 0.42 / 13.64 | 0.35 / 15.80 | 31.22 / 32.62 |
| Student 72 | 0.34 / 6.47 | 0.32 / 6.62 | 25.52 / 25.83 |
| Student 73 | 0.34 / 6.50 | 0.33 / 6.66 | 25.58 / 25.90 |
| Student 74 | 0.35 / 6.50 | 0.33 / 6.67 | 25.60 / 25.94 |

### Independent hold metrics

| Controller | RMS X mean / peak (mm) | RMS V mean / peak (mm/s) | Joint settle range (s) | Pitch peak (°) | Peak wheel torque (N·m) | Minimum load (N) |
|---|---:|---:|---:|---:|---:|---:|
| Original LQR | 25.77 / 70.95 | 5.76 / 66.03 | 3.19–12.90 | 1.782 | 1.139 | 37.04 |
| H expert | 19.20 / 70.24 | 6.97 / 66.03 | 1.10–5.40 | 1.825 | 1.139 | 37.04 |
| BC 66 | 26.14 / 70.97 | 5.73 / 66.03 | 3.28–13.25 | 1.779 | 1.094 | 37.14 |
| BC 67 | 25.60 / 70.98 | 5.78 / 66.03 | 3.14–12.58 | 1.776 | 1.099 | 37.13 |
| BC 68 | 25.83 / 70.91 | 5.75 / 66.03 | 3.21–13.02 | 1.787 | 1.011 | 37.32 |
| Student 72 | 19.18 / 70.25 | 6.97 / 66.03 | 1.11–5.37 | 1.824 | 1.094 | 37.14 |
| Student 73 | 19.20 / 70.25 | 6.96 / 66.03 | 1.09–5.41 | 1.822 | 1.099 | 37.13 |
| Student 74 | 19.19 / 70.25 | 6.97 / 66.03 | 1.10–5.42 | 1.824 | 1.011 | 37.32 |

Settling range includes reported persistent events, including post-movement holds and eventual entries after the deadline.

### Independent strict outcomes by maneuver

| Maneuver | Cases | LQR | H expert | BC 66 | BC 67 | BC 68 | Student 72 | Student 73 | Student 74 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Startup hold | 12 | 1 | 12 | 1 | 2 | 1 | 12 | 12 | 12 |
| Startup, then movement | 4 | 0 | 4 | 0 | 0 | 0 | 4 | 4 | 4 |
| Normal hold | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| Cruise, then brake | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| Direction reversal | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| Return to target | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |

The raw ledger retains individual braking overshoot, persistent hold, cruise and reversal metrics within each profile.

## Final preservation evidence

All three students reproduced their own frozen BC actor exactly across
54 Stage 9A profiles and 87,756 cycles each. This includes feature inputs,
symmetric applied torque, reference and simulation clocks, generalized
states, end-cycle and substep contact evidence and grade. Across all
246 preflight preservation replays there were 240 exact full matches
and six intentionally active replays. The latter were the signed
Stage 9B inward-command starts for each seed. Their startup latch
first became active at 0.01 s and cleared before the action at
0.18 s when the movement command arrived. Their inactive prefixes were exact and the maximum pointwise
X departures were 0.59–0.73 mm. All six kept their strict pass. The
new nominal confirmation profiles were also full exact matches to the
mapped BC actors. The independent reviewer compared 490,704 inactive
cycles across the applicable cases.

[Preflight tape index](../runs/stage9d_hold.3Uh2sAfS/preservation/summary.json) ·
[Intentional active-latch trajectory differences](../runs/stage9d_hold.3Uh2sAfS/intentional_preservation_differences.json)

## Scientific finding

**GO for simulated startup-hold recovery in the tested envelope.**
All three students recovered both Stage 9B holds under the unchanged
7.50-second gate. The signed times were 6.47/6.62, 6.50/6.66 and
6.50/6.67 s. They also passed all 12 Stage 9C holds and retained
all 32 H successes on the independent Stage 9D set, including
16 recovery and 16 preservation cases. There were 15, 14 and 15
new strict passes over their respective frozen BC actors, including
both position signs in each seed. No mapped BC successes were lost.
The H expert itself passed every independent case. These are
paired deterministic tests, with three independently initialized
corrections. The fixed profiles are not population replications.

The first persistent joint settling on independent startup profiles
was 1.44–5.40 s for H and 1.43–5.37, 1.44–5.41 and 1.44–5.42 s
for the three students. That range uses the first hold per profile
and keeps subsequent brakes separate. Some profiles began their
scored hold after the actual robot had already reached its persistent
speed band. The original and learned policies survive both known
long holds. Recovery is demonstrated by the new position-deadline
passes, not by survival. Average independent hold X RMS for the
learned students is 19.18–19.20 mm, close to H's 19.20 mm. The
speed-regulated approach has higher mean velocity RMS in this group
than the slowly returning original baseline, while meeting the
persistent speed criteria.

No strict imitation failures occurred. Offline action disagreement
was largest in the first 0.40 s of startup, where unusual initial
states make the frozen BC approximation gap largest. The closed-loop
same-state H audit found worst independent active episode RMSE of
3.889, 2.112 and 3.793 mN·m for seeds 72–74. All active-state checks
used the student-driven physical states and causal H as a
post-trajectory shadow. The fully coupled trajectory tests did not
show an accumulating correction error sufficient to lose a success.
The reported agreement bounds apply to these states, disturbances
and command schedules. They provide no evidence about the much
harder original outward drift conditions.

| Student | Peak learned correction (N·m) | Peak applied torque (N·m) | Peak pitch (°) | Min wheel load (N) | Physical faults |
|---|---:|---:|---:|---:|---:|
| 72 | 0.314 | 3.789 | 3.52 | 32.35 | 0 |
| 73 | 0.296 | 3.753 | 3.52 | 32.42 | 0 |
| 74 | 0.308 | 3.775 | 3.52 | 32.38 | 0 |

All student trajectories completed with zero learned residual clips,
total actuator saturation, unloading, unintended body support and
invalid evidence. The complete per-profile metrics preserve signed
final position bias, peak excursion, persistent velocity and joint
settling, measured torque and pitch-rate metrics, and observation,
force, contact and clock witnesses.

## Runtime and independent reconciliation

The maximum per-episode policy p99 for seeds 72–74 was
1.411, 1.675 and 1.304 ms. Under concurrent trace generation there
were 20, 23 and 27 wall-clock calls above 10 ms, with maxima of
353.7, 187.7 and 195.2 ms. Clock and all five physics substeps
advance in exact simulated order. A separate serial recorded-state
benchmark on the two signed diagnostic trajectories per student
measured a worst p99 of 1.111 ms and a worst call of 9.402 ms,
with no wall-clock calls above 10 ms in those six timing probes.
This supplements the concurrent data and does not erase the
official outliers or establish hard real-time deployment.

The historical artifacts lacked inference telemetry on 288 rows.
A separate predictor-only benchmark used their exact saved causal
observations, verified every archived torque and recorded a timing
entry for each such row. It advances no physics. The archive index
identifies recorded simulation timing and the separately measured
history timings. Their hardware and concurrency contexts can differ.

The final artifact-only review reconciled 1,216 controller/profile
entries, including 432 immutable archive references and 784 new
autonomous trajectories. It independently regraded 2,104,024
control cycles and checked 6,794,720 new 500 Hz substeps, the same
physical rules, exact case pairings, source and model fingerprints,
and all reported per-seed retention and physical faults. The
archive-wide checks confirm the Stage 8.1, 9A, 9B and 9C bytes remain
unchanged. All 309 tests passed.

[All paired metrics and full trajectory inventory](../runs/stage9d_hold.3Uh2sAfS/evaluation/summary.json) ·
[Paired analysis](../runs/stage9d_hold.3Uh2sAfS/analysis.json) ·
[Supplemental baseline inference timing](../runs/stage9d_hold.3Uh2sAfS/archived_baseline_timing.json) ·
[Serial student timing](../runs/stage9d_hold.3Uh2sAfS/serial_student_timing.json) ·
[Independent final review](../runs/stage9d_hold.3Uh2sAfS/independent_final_review.txt) ·
[Reproducible archive-only reviewer](../runs/stage9d_hold.3Uh2sAfS/read_only_audit.py) ·
[Release decision](../runs/stage9d_hold.3Uh2sAfS/decision.json)

## Curves

![Validation correction error by phase and seed](stage9d/figures/learning.svg)

![Independent startup-hold passes](stage9d/figures/independent_hold_passes.svg)

![Positive known hold, torque and settling](stage9d/figures/known_hold_positive.svg)

![Negative known hold, torque and settling](stage9d/figures/known_hold_negative.svg)

![Independent startup hold followed by movement](stage9d/figures/hold_then_move.svg)

## Fingerprints and reproduction

| Item | Digest |
|---|---|
| Selective Stage 9C Git checkpoint | `d95b53c` |
| Full frozen protocol SHA-256 | `a9cec61b0e9d04860c5e4028ec759146889211fe421668379f8ce0d6c24f3496` |
| Training partition SHA-256 | `01516e364b588a341ac1b6b8b810b8f56168ab0e625f210a0754788c03a49480` |
| Validation partition SHA-256 | `9330ac718f7cfc317499bbb78f97b5300ace9b59dc33af6a943ab3a4e8cb88db` |
| Independent partition SHA-256 | `94c20a339552062577f335e10261728e1462fc37732d3b9a1932ebe7a2504deb` |
| Original MJCF SHA-1 | `d02d7cb752932885ad48cf8edb38c6b4ddd80252` |

[Source, dataset and six model hashes](../runs/stage9d_hold.3Uh2sAfS/fingerprints.json) ·
[Runtime environment](../runs/stage9d_hold.3Uh2sAfS/environment.txt) ·
[Final evidence checksums](../runs/stage9d_hold.3Uh2sAfS/evidence.sha256)

Verify the archived study from the repository root in WSL2.

~~~bash
set -euo pipefail
r=runs/stage9d_hold.3Uh2sAfS
sha256sum -c "$r/evidence.sha256"
scripts/test.sh tests/test_robot.py tests/test_collision_clearance.py tests/test_balance_readiness.py
export PYTHONNOUSERSITE=1 MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH
scripts/test_rl.sh tests/test_stage{4,5,6,7,8,8_1,9a,9b,9c,9d}.py
PYTHONPATH=. .venv-rl/bin/python "$r/read_only_audit.py" "$r"
~~~

Collection and supervised reproduction use the frozen existing protocol
and fresh result directories. The validation-only training probe seals
the budget before the three production seeds.

~~~bash
fresh=$(mktemp -d runs/stage9d_reproduction.XXXXXXXX)
.venv-rl/bin/python -m docs.stage9d.audit "$fresh/feature_audit.json"
.venv-rl/bin/python -m docs.stage9d.collect "$fresh/dataset"
.venv-rl/bin/python -m docs.stage9d.train probe "$fresh"
.venv-rl/bin/python -m docs.stage9d.train production "$fresh"
~~~

The physical evaluator takes the prepared run directory. Its preflight
mode checks the full test and review artifacts and writes fresh
preservation evidence. Release mode seals this evidence and the model
identities before evaluate mode opens the independent suite.

## Recommendation

**A. The targeted hold-recovery neural student is ready for further
independent robustness testing.** Keep the frozen BC backbone, causal
startup gate and tested hold-only scope in that comparison. The
observed latency tail leaves hard real-time deployment unverified.
