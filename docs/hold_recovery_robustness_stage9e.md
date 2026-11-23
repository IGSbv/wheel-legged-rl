# Milestone 2.3E Stage 9E — Startup-hold robustness and inference timing

**Clean and matched 10 ms simulation preservation passed.** Each frozen
student matched H at 46/48 clean cases. Velocity noise, two-cycle
delay and torso mismatch exposed limits shared with the expert.
Controlled CPU timing recorded occasional 10 ms deadline misses.

## Checkpoint plan

- [x] Verify and selectively checkpoint Stage 9D with the original source, frozen models and all prescribed evidence.
- [x] Freeze the independent case and perturbation matrix and verify gate boundary semantics.
- [x] Pass all tests and reproduce the historical policy and nominal Stage 9D trajectories exactly.
- [x] Evaluate the clean independent suite, then the frozen one-factor and combined observation experiments.
- [x] Run the serial and controlled-load timing study and independently reconcile the result.

Stage 9D is preserved at Git checkpoint 4e0bb04. All 162 Stage 8.1,
472 Stage 9A, 1,345 Stage 9B, 567 Stage 9C and 1,110 Stage 9D checksum
entries passed. The new validation source is isolated under the
Stage 9E namespace. The installed read-only review-agent skill was
used with independent reviewers. The existing WSL2 environments
supply MuJoCo, PyTorch and the project regression tests.

## Hypotheses

The frozen students should preserve their original trajectories when
the measurement and plant adapters are disabled. New in-envelope
recoveries should retain H expert successes in both directions.
Observation corruption and lag may expose sensitivity in the
learned and classical feedback laws. A one-time threshold decision
may be sensitive to the first noisy position sample. Model mass
mismatch may reduce the shared recovery margin without changing
sensor calibration. The 100 Hz inference budget is assessed
separately from simulated physical recovery.

[Stage 9D report and trained checkpoint provenance](targeted_hold_imitation_stage9d.md) ·
[Stage 9C classical H expert](recovery_feasibility_stage9c.md) ·
[Stage 9A frozen BC](command_imitation_stage9a.md) ·
[Stage 8.1 original LQR](lqr_reference_tracking_stage8_1.md) ·
[Complete historical checksum pass](../runs/stage9e_robustness.Qocg9IeB/historical_audit.log) ·
[Frozen actor/checkpoint identity audit](../runs/stage9e_robustness.Qocg9IeB/stage9d_checkpoint_audit.json)

## Frozen profiles and comparison contract

The independent experiment has 48 profiles, with 24 in each sign.
It covers 16 stationary off-target holds, eight startup holds followed
by movement, eight startup-threshold cases, eight tracking and braking
cases and eight reversal, return or disturbed tracking cases. Off-target
holds vary position and include measured-support starts with stationary,
inward and outward axle motion. Initialization uses the unchanged
planar rolling Jacobian for wheel speed and modest signed pitch-rate
disturbances. Every qpos/qvel and complete command schedule is disjoint
from archived training, validation, confirmation and demonstration
sets used in Stages 9A–9D. The historical suites and negative cases
remain in their original versions.

The threshold block fixes pitch, pitch rate, axle velocity and horizon
for the three indefinitely held comparisons. Exactly representable
world X positions are translated so the measured relative offset is
33.6, 34.0 or 34.4 mm on each side. The controller's widened float32
observation minus reference at the exact setting has the very same
binary magnitude as its 34 mm entry constant. It arms only for a strict
greater-than comparison. The disjoint stationary command schedules
reaffirm an already held reference at slightly differing times, which
affects the grade's time origin. The two additional early-departure
cases begin above threshold and deliver a moving command during the
0.40 s ramp. They have no infeasible early hold-deadline command.
The pre-review freeze is archived. It was tightened to match threshold
kinematics before any controller outcome was simulated.

| Block | Controller scope | Cases and conditions | Physical evaluations |
|---|---|---|---:|
| Exact preservation | Frozen Stage 9D 72–74 | Each seed's 54 Stage 9A and 32 Stage 9D cases | 258 |
| Clean confirmation | Stage 8.1 LQR, BC 66–68, H, and students 72–74 | All 48 new cases | 384 |
| Negative control | Same eight controllers | Both known Stage 9B outward-drift failures | 16 |
| Single-signal sensitivity | H and students 72–74 | Six cases, five individual signals, one prescribed tape | 120 |
| Combined sensor noise | Same four controllers | 24 paired cases, mild and higher, two prescribed tapes per level | 384 |
| Measurement delay | Same four controllers | 24 paired cases, 10 and 20 ms | 192 |
| Torso density mismatch | Same four controllers | 24 paired cases, −5% and +5% | 192 |

The frozen total is 1,546 closed-loop episodes. This uses a compact
one-factor design around the 24-case subset. Sensitivity compared with
the H expert is measured in every perturbed case. Original LQR and
the matched BC seeds provide context for the clean and negative-control
blocks. The protocol requires clean completion before the single-signal
block and then the combined, delay and plant blocks. No mode or
condition is selected from the results.

| Evidence | Digest |
|---|---|
| Full frozen protocol SHA-256 | bbe7cc6eeaee031a33aa7719b37522457bde1ca708c061b727fa2156fd946185 |
| Independent case inventory SHA-256 | f8b9f7614a52c5bec3e3175c1cce369d822f25fc56688cc945058d06604a81fb |
| Original MJCF SHA-1 | d02d7cb752932885ad48cf8edb38c6b4ddd80252 |
| Canonical compiled plant SHA-256 | e6c5f70fa6933ada33eb7b2823f3592e617714172c58610b36978b5f1717f364 |
| Torso −5% compiled plant SHA-256 | cd106dd5171e2a5b40a88b846ed203eeadaa9bb7f190b270ba4fb88584b5f6c9 |
| Torso +5% compiled plant SHA-256 | ce0d9a5f92a9c311014bc5542fd30f94853bb3348f4f67842af4379dafb7c504 |

[Versioned cases, seeds and settings](stage9e/protocol_v1.json) ·
[Pre-review freeze archived before physical execution](../runs/stage9e_robustness.Qocg9IeB/protocol_pre_review.json)

Nominal preservation requires exact archived trajectories and no clean
loss of previously successful nominal tracking in the new matched cases.
The independent recovery comparison reports H and neural successes
separately and tests both signs and each frozen model individually.
Perturbation sensitivity is graded by paired strict loss and change
in physical errors under the original, unchanged criteria. Finite
timing results report each measured deadline miss and make a separate
decision from simulated recovery. Neither a clean pass nor a 20 ms
stress failure alone establishes a deployment conclusion.

## Measurement, delay and plant injection

The observation adapter operates once on the original float32 output of
the environment before feature construction. The five corrupted fields
are pitch, angular pitch rate, X, X velocity and wheel angular velocity.
The frozen controller derives rolling discrepancy and tracking coordinates
from those same measured fields, including the one noisy velocity value.
The true generalized state, true observations, actuator and ground-force
traces remain separate and the historical grader uses those true values.

| Independent Gaussian signal SD | Mild | Higher |
|---|---:|---:|
| Pitch | 0.05° | 0.15° |
| Pitch rate | 0.005 rad/s | 0.015 rad/s |
| X | 1 mm | 3 mm |
| X velocity | 2 mm/s | 5 mm/s |
| Wheel angular velocity | 0.02 rad/s | 0.06 rad/s |

These are physically interpretable synthetic perturbations, without a
hardware-sensor calibration claim. The corresponding wheel circumferential
speed scales are 1.8 and 5.4 mm/s at nominal 90 mm radius. For each profile
and noise seed, a fixed PCG64 standardized tape is shared by all
controllers. It is shared between the two combined levels and with the
matching single-axis setting. The full-horizon tape is fingerprinted,
including any unused remainder of an early failure. Combined runs use
951341 and 951349 and isolated-axis runs use 951341. Gaussian samples are
independent over the measured coordinates and ticks. The perturbation is
bounded by the original observation clipping, rather than double-applied
to the processed neural features.

Delay selects the physical sensor fields from cycle max(0, current
cycle minus delay). Reset measurement fills prehistory. The last
applied action echo remains current. The reference scheduler consumes
a command only on its arrival tick and the controller gate uses that
live reference and current clock. With clean initial sensors the delay
does not change the first latch decision by construction. It can change
subsequent torque, pitch and position. The 20 ms case is exploratory.

The plant-only variant scales torso mass and all three principal moments
proportionally, with fixed COM, preserving a uniform density adjustment.
Torso mass is 4.75 or 5.25 kg instead of 5.00 kg. The whole model mass
changes by ±3.125% from 8.00 kg. A fresh MjModel holds each variant
and MuJoCo recomputes compiled constants. The canonical source and
physical actuator, geometry, posture and friction parameters are
unchanged. The controller retains its original wheel radius and
normalization. The exact frozen qpos/qvel are assigned under each
variant and the actual variant support load is recomputed and authenticated.
All 48 prepared starts were independently checked under all three
model conditions and were physically valid at initialization. Other
contact and geometry variations are outside the tested envelope.

[Observation adapters and physical witnesses](stage9e/simulation.py) ·
[Execution and evidence binding](stage9e/execute.py)

## Timing protocol

The benchmark uses the unchanged scalar CPU actions of each frozen
student, on the two archived signed known-hold input sequences. Exact
action equality is checked on every timing sample. There are 6,000
measured calls plus 600 warmup calls per student, mode and condition.
The network path takes prepared six- and seven-coordinate inputs and
includes the scalar BC and correction outputs and torque conversion.
The full path includes observation features, current reference and
causal gate, both networks and command clipping. The simulation path
additionally performs the real MuJoCo control step and advances the
reference. Trace parsing, plotting, rendering and writing are outside
the timed call. Both monotonic wall time and process CPU time are
recorded per call.

Each serial and load benchmark starts in a separate process, then
measures initial construction separately from first inactive and
first active calls. Thirty-two repeat samples construct a new
controller instance per seed with the Python/PyTorch process and
correction checkpoint cache already initialized. For the load
benchmark two configured busy-loop worker processes pin to the same
logical CPU as the one-thread benchmark where affinity is available.
The condition deliberately stresses scheduling. The saved affinity,
thread, memory and load metadata describe the samples.
No finite measurement is interpreted as a certified worst-case
latency bound.

[Benchmark source](stage9e/timing.py)

## Regression gate and zero-perturbation parity

All 71 physics and 248 RL tests passed, including ten added tests for
the immutable protocol, independent Gaussian tapes, causal FIFO,
command clock, exact 34 mm gate, no retrigger, scoped in-memory
variation, true-grade isolation, corrupted-start and latch rejection,
zero-change trace parity and strict deadline aggregation. Existing
regressions also test the neural correction and exact actuator clamp.

With the Stage 9E adapter disabled, each frozen student reproduced
its 54 Stage 9A profiles (87,756 cycles) and 32 Stage 9D independent
profiles exactly. The 258 replays cover 432,792 control cycles.
Every examined raw feature, observation, reference, qpos/qvel, force,
bilateral substep load and termination flag equals the corresponding
Stage 9D trajectory. The 162 historical inactive paths never armed.
Both observation and command clocks agree exactly. The complete tests,
previous checkpoint and source pairing were authenticated before
independent or perturbed physical cases were opened.

[Exact parity ledger](../runs/stage9e_robustness.Qocg9IeB/parity/summary.json) ·
[Physics test log](../runs/stage9e_robustness.Qocg9IeB/physics.log) ·
[RL test log](../runs/stage9e_robustness.Qocg9IeB/rl.log) ·
[Independent preflight review](../runs/stage9e_robustness.Qocg9IeB/independent_preflight_review.txt) ·
[Stage 9E released runtime source and frozen evidence](../runs/stage9e_robustness.Qocg9IeB/release.json)

## Clean recovery and the 34 mm boundary

H and all three students passed 46/48 new clean cases. Each
retained all 46 H successes, including all 24 signed startup-hold
and departure cases, with 12/12 in each direction. The original
LQR and BC 66/67/68 passed 22, 22, 23 and 22 cases. Student seeds
72–74 added 24, 23 and 24 strict passes relative to the paired
BCs. All earlier and new clean nominal successes were preserved.
All 48 cases survived for each controller. No clean student had
saturation, unloading, unintended support or invalid evidence.

The only H and student clean failures were the negative 33.6 mm
and exact negative 34.0 mm holds. They stayed unarmed and missed
the 7.50 s deadline. H settled in 8.27/8.35 s, while seed 73
settled in 8.03/8.10 s. Positive below/exact H holds still passed
in 6.66/6.73 s. At 34.4 mm both signs armed and settled promptly.
The signed H times from the scored stop command were 1.16 and
1.14 s. The paired loop with seed 73 gave the same rounded times.
The roughly one-tick spacing between reaffirmed stationary commands
within each sign is small relative to this change. The discontinuity
belongs to the shared startup-latch decision, with directional
differences in the original inactive balance response. No student
lost an H-successful threshold case.

The first positive blend is exactly one control tick after arming.
The two moving commands cleared the active latch before their
wheel commands at 0.23/0.25 s. The maximum blend immediately
before the exit was 0.55/0.60. No eligible case retriggered after
movement; inactive paths kept the frozen baseline. The higher
position acceleration after the enter decision remains visible
in the signed tracking plots.

Neither known outward-drift negative control passed for any
controller. Those 16 outcomes are grouped separately from the
new hold and preservation claims.

[All 400 clean and negative-control records](../runs/stage9e_robustness.Qocg9IeB/clean/summary.json)

## Single-signal diagnostics

The four controllers each scored 6/6 under pitch, pitch rate,
position and wheel-speed noise in the prescribed isolated cases.
Longitudinal velocity noise alone reduced each to 4/6. The same
two signed moving-start hold profiles failed for H and all three
students, every time with the original `stop_speed` clause. The
gate stayed armed and the full trajectories survived. The first
one-second persistent speed rule, rather than the 7.50 s position
rule, identified this loss.

For these two H trajectories, persistent speed entry changed from
0.00 s on both clean holds to 2.36/2.74 s, while persistent joint
settling stayed around 3 s. Applied torque-step RMS rose from
0.0183/0.0182 to 0.210/0.206 N·m. Seed 73 gave a corresponding
0.0189/0.0188 to 0.203/0.199 N·m increase and entered the speed
band at 2.36/2.29 s under noise. Both pitch peaks stayed below
1.72°. This matched single-channel comparison points to sensitivity
of the shared restoring loop to velocity estimation. It separates
that effect from any first-sample X latch flip in this subset.

[All 120 single-signal comparisons](../runs/stage9e_robustness.Qocg9IeB/single/summary.json)

## Example of different failure mechanisms

The unchanged grader requires ≤90 mm peak X error, ≤40 mm X RMS,
≤25 mm/s velocity RMS, and ≤5° peak pitch. It also applies the
original final-window balance and pitch checks, ≥25 N bilateral
substep load, ≤1% saturation, 10 mm and 10 mm/s joint tolerance,
1.0 s persistent speed and 7.50 s joint deadlines, a 5 mm/s final
speed bound, and the original hold, overshoot, cruise and reversal
criteria as applicable.

In the paired positive stationary case 01, seed 73 passed cleanly
with persistent speed entry at 0.00 s from the scored hold. Mild
and higher combined noise delayed it to 1.59 and 2.62 s. In both
runs the strict failure was speed settling. One cycle of delay
retained the pass and the 2.25 s joint result. At 20 ms this same
case survived all 1,513 steps, but 419 cycles saturated, minimum
load fell to 15.12 N, and no persistent joint hold was established.
The physical trace also violated the original late-window pitch
criterion. H showed the same qualitative loss at 20 ms.

For the identical case, reducing torso density shifted seed 73's
joint entry from 2.25 to 2.67 s with a pass. Increasing density
sped up joint entry to 1.94 s yet delayed persistent speed entry
to 1.86 s, losing the strict pass. The final signed X error also
shifted from −0.06 mm to +1.29 and −1.29 mm in the two variants.
The new body model can change speed margin independently of
position convergence or contact integrity.

## Combined observation noise, feedback delay and plant mismatch

The two combined-noise tapes give 48 attempts per controller and
level. Mild noise produced 20/48 H passes and 22/21/19 passes for
students 72/73/74. Higher noise gave 13/48 for H and 12/10/15 for
the students. Against paired clean results, the mild student losses
were 25/26/28 and the higher-noise losses 32/35/29, accounting
separately for newly passing cases. Most failures involved the
persistent speed clause, despite relatively small changes in average
position RMS. There was no wheel saturation, unloading or lost
survival under either noise level. The speed sensitivity appears in
both expert and neural feedback and was isolated independently in
the velocity-only tests.

The noisy first-sample gate changed 6/48 decisions at the mild level
and 9/48 at the higher level, equally for H and all three students
with common tapes. These changes were confined to near-threshold
profiles. Mild noise armed four clean-unarmed and disarmed two
clean-armed cases. Higher noise armed four and disarmed five. For
example, the exact negative boundary failed clean and the two mild
measurements −34.087 and −34.415 mm armed it. Both mild replays of
that case passed for each controller. Both higher-noise draws also
armed it and lost the strict pass. Gate state alone therefore cannot
explain the noise-related failure. The four single-axis position
comparisons use the prescribed six-case subset and one tape, so
their zero flips do not establish threshold robustness.

For 10 ms, all four controllers passed 22/24. Each retained every
paired clean success and still missed the same two clean threshold
cases. The mean X RMS shifts were all below 0.09 mm in magnitude,
with no latch changes. At exploratory 20 ms, H passed 8/24 and the
students passed 8/7/8. All full trajectories survived. In H and
seed 73, 14 episodes each fell below the bilateral load minimum and
contained sustained wheel saturation, totaling 4,633 and 5,851
saturated cycles. Worst bilateral loads were 16.32 and 14.63 N.
Seeds 72 and 74 had no saturation or sub-25 N event, yet both
lost 14 clean passes, largely through hold and speed settling.
Their mean X RMS increases were 0.46 and 0.95 mm, versus
5.56 mm for seed 73 and 1.49 mm for H. The maximum extra peak X error
at 20 ms was 1.39 mm across students. Torque-step RMS increased by a
mean 0.40/2.11/1.04 N·m for seeds 72/73/74 at 20 ms, versus
about 0.003–0.004 N·m at 10 ms. The three seeds are
consistent on clean and one-cycle tests, while showing different
physical failure modes at two cycles. These fixed models and
cases do not support a population significance claim or a new
choice of trained checkpoint.

Torso −5% yielded H/student passes of 10/10/10/11 of 24. Torso
+5% gave 7/7/7/10. There were no latch changes or initialization
failures. The cases kept bilateral support and zero saturation.
Hold and persistent speed were the main losses, with no uniform
benefit from adding or removing mass. Across both variants mean X
RMS increased about 1.0–1.3 mm for all four models. The shared
degradation matters inside this modest torso-density mismatch.
It does not characterize independent wheel-radius, friction or
actuator variations.

All 888 stress rows were validly initialized and completed the
physical horizon. The recorded lower-load and saturation cases
remain strict failures with authentic evidence. Physical survival
therefore does not imply acceptable recovery. The clean and matched one-cycle results support a condition-specific
simulation GO. The noise and mass experiments show
that a broad perturbation-robustness claim is unwarranted.

[Complete paired perturbation ledger](../runs/stage9e_robustness.Qocg9IeB/paired/summary.json)

## Clean independent physical comparison

| Controller | Strict / 48 | Survived | Hold / departure (+/−) | Threshold / 8 | Tracking / disturbance | H successes retained | Mean X RMS / peak (mm) | Mean V RMS / peak (mm/s) | Min load (N) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LQR | 22 | 48 | 1/0 | 5 | 8/8 | 22 | 20.76 / 72.56 | 7.28 / 84.70 | 34.57 |
| H expert | 46 | 48 | 12/12 | 6 | 8/8 | 46 | 17.30 / 71.80 | 7.83 / 84.70 | 34.57 |
| BC 66 | 22 | 48 | 1/0 | 5 | 8/8 | 22 | 21.00 / 72.57 | 7.26 / 84.70 | 34.57 |
| BC 67 | 23 | 48 | 2/0 | 5 | 8/8 | 23 | 20.67 / 72.59 | 7.29 / 84.70 | 34.67 |
| BC 68 | 22 | 48 | 1/0 | 5 | 8/8 | 22 | 20.80 / 72.51 | 7.28 / 84.70 | 34.48 |
| 72 | 46 | 48 | 12/12 | 6 | 8/8 | 46 | 17.33 / 71.81 | 7.83 / 84.70 | 34.57 |
| 73 | 46 | 48 | 12/12 | 6 | 8/8 | 46 | 17.29 / 71.81 | 7.83 / 84.70 | 34.67 |
| 74 | 46 | 48 | 12/12 | 6 | 8/8 | 46 | 17.31 / 71.81 | 7.83 / 84.70 | 34.48 |

Each sign has 12 hold/departure cases, and tracking and disturbance each have eight profiles.

## Perturbation effects relative to matched clean trials

| Condition | Controller | Strict / valid | Survived | Losses / gains | Latch flips | Mean Δ X RMS (mm) | Mean Δ first joint hold (s) | Peak pitch (°) | Min load (N) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| noise_pitch | H expert | 6/6 | 6 | 0/0 | 0 | -0.040 | +0.002 | 2.151 | 34.58 |
| noise_pitch | 72 | 6/6 | 6 | 0/0 | 0 | -0.025 | +0.005 | 2.151 | 34.59 |
| noise_pitch | 73 | 6/6 | 6 | 0/0 | 0 | -0.023 | +0.002 | 2.151 | 34.69 |
| noise_pitch | 74 | 6/6 | 6 | 0/0 | 0 | -0.080 | -0.003 | 2.151 | 34.50 |
| noise_rate | H expert | 6/6 | 6 | 0/0 | 0 | -0.000 | +0.000 | 2.151 | 34.57 |
| noise_rate | 72 | 6/6 | 6 | 0/0 | 0 | -0.001 | +0.000 | 2.151 | 34.57 |
| noise_rate | 73 | 6/6 | 6 | 0/0 | 0 | +0.002 | +0.002 | 2.151 | 34.67 |
| noise_rate | 74 | 6/6 | 6 | 0/0 | 0 | -0.004 | +0.000 | 2.151 | 34.48 |
| noise_position | H expert | 6/6 | 6 | 0/0 | 0 | -0.003 | +0.003 | 2.151 | 34.56 |
| noise_position | 72 | 6/6 | 6 | 0/0 | 0 | -0.004 | +0.000 | 2.151 | 34.57 |
| noise_position | 73 | 6/6 | 6 | 0/0 | 0 | -0.001 | +0.003 | 2.151 | 34.67 |
| noise_position | 74 | 6/6 | 6 | 0/0 | 0 | -0.002 | +0.003 | 2.151 | 34.48 |
| noise_velocity | H expert | 4/6 | 6 | 2/0 | 0 | -0.024 | +0.023 | 2.151 | 34.48 |
| noise_velocity | 72 | 4/6 | 6 | 2/0 | 0 | +0.061 | +0.032 | 2.151 | 34.49 |
| noise_velocity | 73 | 4/6 | 6 | 2/0 | 0 | +0.024 | +0.042 | 2.151 | 34.58 |
| noise_velocity | 74 | 4/6 | 6 | 2/0 | 0 | -0.069 | +0.005 | 2.151 | 34.40 |
| noise_wheel | H expert | 6/6 | 6 | 0/0 | 0 | +0.002 | +0.002 | 2.151 | 34.58 |
| noise_wheel | 72 | 6/6 | 6 | 0/0 | 0 | +0.002 | +0.000 | 2.151 | 34.59 |
| noise_wheel | 73 | 6/6 | 6 | 0/0 | 0 | +0.006 | +0.000 | 2.151 | 34.70 |
| noise_wheel | 74 | 6/6 | 6 | 0/0 | 0 | -0.014 | -0.002 | 2.151 | 34.50 |
| combined_mild | H expert | 20/48 | 48 | 27/3 | 6 | -0.227 | -0.183 | 2.151 | 34.39 |
| combined_mild | 72 | 22/48 | 48 | 25/3 | 6 | -0.184 | -0.154 | 2.151 | 34.40 |
| combined_mild | 73 | 21/48 | 48 | 26/3 | 6 | -0.191 | -0.119 | 2.151 | 34.48 |
| combined_mild | 74 | 19/48 | 48 | 28/3 | 6 | -0.312 | -0.261 | 2.151 | 34.31 |
| combined_high | H expert | 13/48 | 48 | 31/0 | 9 | +0.068 | +0.201 | 2.151 | 33.94 |
| combined_high | 72 | 12/48 | 48 | 32/0 | 9 | +0.307 | +0.380 | 2.151 | 33.97 |
| combined_high | 73 | 10/48 | 48 | 35/1 | 9 | +0.451 | +0.537 | 2.151 | 33.78 |
| combined_high | 74 | 15/48 | 48 | 29/0 | 9 | -0.242 | -0.116 | 2.151 | 34.04 |
| delay_10ms | H expert | 22/24 | 24 | 0/0 | 0 | -0.078 | -0.008 | 2.151 | 33.18 |
| delay_10ms | 72 | 22/24 | 24 | 0/0 | 0 | -0.076 | -0.008 | 2.151 | 33.34 |
| delay_10ms | 73 | 22/24 | 24 | 0/0 | 0 | -0.076 | -0.007 | 2.151 | 32.93 |
| delay_10ms | 74 | 22/24 | 24 | 0/0 | 0 | -0.084 | -0.009 | 2.151 | 33.23 |
| delay_20ms | H expert | 8/24 | 24 | 14/0 | 0 | +1.492 | +0.060 | 2.815 | 16.32 |
| delay_20ms | 72 | 8/24 | 24 | 14/0 | 0 | +0.462 | +0.326 | 2.151 | 32.54 |
| delay_20ms | 73 | 7/24 | 24 | 15/0 | 0 | +5.560 | +0.204 | 2.898 | 14.63 |
| delay_20ms | 74 | 8/24 | 24 | 14/0 | 0 | +0.951 | +0.011 | 2.151 | 26.45 |
| torso_minus_5pct | H expert | 10/24 | 24 | 12/0 | 0 | +1.065 | +0.441 | 2.151 | 33.91 |
| torso_minus_5pct | 72 | 10/24 | 24 | 12/0 | 0 | +1.018 | +0.462 | 2.151 | 33.91 |
| torso_minus_5pct | 73 | 10/24 | 24 | 12/0 | 0 | +1.022 | +0.469 | 2.151 | 34.01 |
| torso_minus_5pct | 74 | 11/24 | 24 | 11/0 | 0 | +1.010 | +0.346 | 2.151 | 33.83 |
| torso_plus_5pct | H expert | 7/24 | 24 | 15/0 | 0 | +1.260 | +0.442 | 2.151 | 35.20 |
| torso_plus_5pct | 72 | 7/24 | 24 | 15/0 | 0 | +1.196 | +0.455 | 2.151 | 35.21 |
| torso_plus_5pct | 73 | 7/24 | 24 | 15/0 | 0 | +1.227 | +0.494 | 2.151 | 35.31 |
| torso_plus_5pct | 74 | 10/24 | 24 | 12/0 | 0 | +1.210 | +0.692 | 2.151 | 35.12 |

Continuous differences use full-horizon clean/perturbed pairs. The settling column uses pairs with a recorded persistent first hold in both conditions. Failed trials stay in the strict and survival denominators.

## Threshold trace semantics

| Case | Controller | Measured initial X (mm) | Armed at first tick | First positive blend (s) | Blend exit (s) | Max blend | First joint hold (s) | Strict |
|---|---|---:|---|---:|---:|---:|---:|---|
| stage9e_threshold_positive_01 | H expert | +33.600 | False | — | — | 0.000 | 6.66 | PASS |
| stage9e_threshold_positive_01 | 72 | +33.600 | False | — | — | 0.000 | 6.87 | PASS |
| stage9e_threshold_positive_01 | 73 | +33.600 | False | — | — | 0.000 | 6.56 | PASS |
| stage9e_threshold_positive_01 | 74 | +33.600 | False | — | — | 0.000 | 6.71 | PASS |
| stage9e_threshold_positive_02 | H expert | +34.000 | False | — | — | 0.000 | 6.73 | PASS |
| stage9e_threshold_positive_02 | 72 | +34.000 | False | — | — | 0.000 | 6.94 | PASS |
| stage9e_threshold_positive_02 | 73 | +34.000 | False | — | — | 0.000 | 6.62 | PASS |
| stage9e_threshold_positive_02 | 74 | +34.000 | False | — | — | 0.000 | 6.78 | PASS |
| stage9e_threshold_positive_03 | H expert | +34.400 | True | 0.01 | — | 1.000 | 1.16 | PASS |
| stage9e_threshold_positive_03 | 72 | +34.400 | True | 0.01 | — | 1.000 | 1.17 | PASS |
| stage9e_threshold_positive_03 | 73 | +34.400 | True | 0.01 | — | 1.000 | 1.16 | PASS |
| stage9e_threshold_positive_03 | 74 | +34.400 | True | 0.01 | — | 1.000 | 1.16 | PASS |
| stage9e_threshold_positive_04 | H expert | +34.400 | True | 0.01 | 0.23 | 0.550 | 4.82 | PASS |
| stage9e_threshold_positive_04 | 72 | +34.400 | True | 0.01 | 0.23 | 0.550 | 4.90 | PASS |
| stage9e_threshold_positive_04 | 73 | +34.400 | True | 0.01 | 0.23 | 0.550 | 4.87 | PASS |
| stage9e_threshold_positive_04 | 74 | +34.400 | True | 0.01 | 0.23 | 0.550 | 4.84 | PASS |
| stage9e_threshold_negative_01 | H expert | -33.600 | False | — | — | 0.000 | 8.27 | FAIL |
| stage9e_threshold_negative_01 | 72 | -33.600 | False | — | — | 0.000 | 8.45 | FAIL |
| stage9e_threshold_negative_01 | 73 | -33.600 | False | — | — | 0.000 | 8.03 | FAIL |
| stage9e_threshold_negative_01 | 74 | -33.600 | False | — | — | 0.000 | 8.35 | FAIL |
| stage9e_threshold_negative_02 | H expert | -34.000 | False | — | — | 0.000 | 8.35 | FAIL |
| stage9e_threshold_negative_02 | 72 | -34.000 | False | — | — | 0.000 | 8.53 | FAIL |
| stage9e_threshold_negative_02 | 73 | -34.000 | False | — | — | 0.000 | 8.10 | FAIL |
| stage9e_threshold_negative_02 | 74 | -34.000 | False | — | — | 0.000 | 8.43 | FAIL |
| stage9e_threshold_negative_03 | H expert | -34.400 | True | 0.01 | — | 1.000 | 1.14 | PASS |
| stage9e_threshold_negative_03 | 72 | -34.400 | True | 0.01 | — | 1.000 | 1.15 | PASS |
| stage9e_threshold_negative_03 | 73 | -34.400 | True | 0.01 | — | 1.000 | 1.14 | PASS |
| stage9e_threshold_negative_03 | 74 | -34.400 | True | 0.01 | — | 1.000 | 1.14 | PASS |
| stage9e_threshold_negative_04 | H expert | -34.400 | True | 0.01 | 0.25 | 0.600 | 5.52 | PASS |
| stage9e_threshold_negative_04 | 72 | -34.400 | True | 0.01 | 0.25 | 0.600 | 5.58 | PASS |
| stage9e_threshold_negative_04 | 73 | -34.400 | True | 0.01 | 0.25 | 0.600 | 5.56 | PASS |
| stage9e_threshold_negative_04 | 74 | -34.400 | True | 0.01 | 0.25 | 0.600 | 5.51 | PASS |

## Sampled wall-clock warm timing

| Condition | Student | Path | N | p50 (ms) | p90 | p99 | p99.9 | Maximum | >5 ms | >10 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| serial | 72 | network | 6000 | 0.240 | 0.352 | 0.640 | 1.556 | 3.383 | 0 | 0 |
| serial | 72 | full | 6000 | 0.327 | 0.554 | 0.977 | 2.245 | 11.215 | 3 | 2 |
| serial | 72 | simulation | 6000 | 0.904 | 1.298 | 2.149 | 5.157 | 44.937 | 7 | 2 |
| serial | 73 | network | 6000 | 0.251 | 0.439 | 0.988 | 2.538 | 6.503 | 1 | 0 |
| serial | 73 | full | 6000 | 0.311 | 0.536 | 1.144 | 2.377 | 4.662 | 0 | 0 |
| serial | 73 | simulation | 6000 | 0.942 | 1.523 | 2.732 | 6.509 | 12.303 | 12 | 4 |
| serial | 74 | network | 6000 | 0.266 | 0.459 | 1.042 | 2.875 | 5.174 | 1 | 0 |
| serial | 74 | full | 6000 | 0.313 | 0.494 | 1.094 | 2.168 | 3.435 | 0 | 0 |
| serial | 74 | simulation | 6000 | 0.834 | 1.119 | 1.923 | 2.988 | 5.157 | 1 | 0 |
| load | 72 | network | 6000 | 0.245 | 0.385 | 0.706 | 1.491 | 1.896 | 0 | 0 |
| load | 72 | full | 6000 | 0.315 | 0.501 | 1.135 | 8.147 | 10.883 | 7 | 3 |
| load | 72 | simulation | 6000 | 0.972 | 1.468 | 9.628 | 14.940 | 23.221 | 101 | 37 |
| load | 73 | network | 6000 | 0.268 | 0.493 | 1.095 | 5.794 | 22.225 | 7 | 5 |
| load | 73 | full | 6000 | 0.308 | 0.462 | 0.983 | 2.017 | 10.269 | 4 | 1 |
| load | 73 | simulation | 6000 | 0.879 | 1.280 | 9.346 | 10.651 | 27.651 | 78 | 22 |
| load | 74 | network | 6000 | 0.227 | 0.354 | 0.708 | 1.340 | 2.704 | 0 | 0 |
| load | 74 | full | 6000 | 0.297 | 0.450 | 0.912 | 2.146 | 9.548 | 6 | 0 |
| load | 74 | simulation | 6000 | 0.852 | 1.148 | 4.903 | 9.992 | 11.394 | 60 | 6 |

### Fresh-controller timing in initialized Python

| Condition | Student | Construction p50 / max (ms) | Inactive first p50 / max (ms) | Active first p50 / max (ms) | Active first >10 ms |
|---|---|---:|---:|---:|---:|
| serial | 72 | 3.071 / 7.469 | 0.199 / 0.359 | 0.375 / 0.527 | 0 |
| serial | 73 | 2.943 / 7.399 | 0.210 / 0.610 | 0.368 / 1.056 | 0 |
| serial | 74 | 3.307 / 4.818 | 0.234 / 0.539 | 0.384 / 0.761 | 0 |
| load | 72 | 11.227 / 12.080 | 0.244 / 0.409 | 0.381 / 1.512 | 0 |
| load | 73 | 11.594 / 16.261 | 0.298 / 0.576 | 0.429 / 2.448 | 0 |
| load | 74 | 10.946 / 14.892 | 0.202 / 0.375 | 0.328 / 0.556 | 0 |

## Timing findings

All 108,000 warm timed calls reproduced the archived scalar actions.
The benchmark ran on the same pinned logical CPU 0 on an AMD Ryzen
7 7840HS under WSL2, with PyTorch intra/inter-op threads 1/1 and
all three BLAS environment variables set to one. The loaded
benchmark verified that both busy-loop workers shared CPU 0.
Recorded process RSS ranged from about 697 to 777 MiB at the
benchmark snapshots. Warmup elapsed time, including per-path setup,
was 0.17–0.74 s serial and 0.50–1.87 s under load. Background
load averages, peak RSS and every timing array are archived.

In the warm network-only path all 18,000 serial calls met 10 ms.
Under load seed 73 had five network-path misses. The full-controller
warm p99 was 0.91–1.14 ms by seed and condition, with important
tail exceptions.

| Setup | Seed 72 misses / max | Seed 73 misses / max | Seed 74 misses / max |
|---|---:|---:|---:|
| Serial full controller | 2 / 11.215 ms | 0 / 4.662 ms | 0 / 3.435 ms |
| Loaded full controller | 3 / 10.883 ms | 1 / 10.269 ms | 0 / 9.548 ms |
| Serial end-to-end simulation | 2 / 44.937 ms | 4 / 12.303 ms | 0 / 5.157 ms |
| Loaded end-to-end simulation | 37 / 23.221 ms | 22 / 27.651 ms | 6 / 11.394 ms |

Each cell has 6,000 warm calls. Serial seed 72 had two full-call
process-CPU observations above 10 ms. Conversely all loaded
full-call misses had process-CPU time below 10 ms. The paired
clocks suggest that contention contributed to the loaded tail.
The serial CPU measurements show that scheduling alone does
not explain every delay in the tested software path.

Across 32 newly constructed actor instances per seed and condition,
first-active-call maxima ranged from 0.527 to 2.448 ms. This is a
cold-instance measurement inside an initialized runtime. Setup,
which includes actor construction and checkpoint operations, is
recorded separately and reached 16.261 ms under load. The first
actor setup within each process also has its own separate record.
These observations describe the CPU software path and workload
tested. The full controller did not meet the sampled 10 ms
deadline on every call, and the finite data establish no
hardware-deployment or hard real-time assurance.

[Raw serial timing and machine context](../runs/stage9e_robustness.Qocg9IeB/timing_serial/summary.json) ·
[Raw loaded timing and worker affinity](../runs/stage9e_robustness.Qocg9IeB/timing_load/summary.json)

## Figures

![Strict success in the paired perturbation conditions](stage9e/figures/perturbation_success.svg)

![Position, speed, pitch, load and learned torque with paired perturbations](stage9e/figures/paired_hold_response.svg)

![Clean activation on the positive side of the threshold](stage9e/figures/threshold_positive.svg)

![Clean activation on the negative side of the threshold](stage9e/figures/threshold_negative.svg)

![Measured serial and loaded latency distributions](stage9e/figures/timing_percentiles.svg)

![Worst measured full controller calls and associated CPU time](stage9e/figures/timing_worst_full.svg)

## Independent verification and decisions

The independent review authenticated all 1,546 physical traces,
2,798,200 controller cycles and 13,991,000 physical substeps.
It regraded truth with the unchanged grader, checked every frozen
actual start and deterministic sensor tape, verified causal delayed
indices and controller-time reference, re-evaluated the startup
activation and exit, and reconciled measured torque, clipping,
contact and all three compiled plant identities. No rollout or
initialization record was invalid. All stress failures are preserved.
The separate timing audit recomputed percentiles, deadline counts,
CPU affinity and input identity for every warm and cold array.

| Decision item | Result |
|---|---|
| Exact nominal preservation | GO. All 258 trajectories matched and historical strict outcomes were unchanged. |
| Independent clean recovery | GO in the tested startup-hold region. Each student retained all 46 clean H successes. Two dormant negative boundary cases missed settling for H and students. |
| Isolated one-cycle delay | GO for the matched subset. All four preserved the 22 clean successes. |
| Broad perturbation robustness | Unestablished. Velocity and combined noise, 20 ms delay and ±5% torso density reduced strict success. |
| 100 Hz sampled CPU deadline | Misses observed in serial and loaded full-control and simulation timing. Hard real-time unverified. |

[Regraded physical audit](../runs/stage9e_robustness.Qocg9IeB/independent_physical.log) ·
[Recomputed timing audit](../runs/stage9e_robustness.Qocg9IeB/independent_timing.log) ·
[Physical auditor](../runs/stage9e_robustness.Qocg9IeB/read_only_physical_audit.py) ·
[Timing auditor](../runs/stage9e_robustness.Qocg9IeB/read_only_timing_audit.py) ·
[Full machine-readable analysis](../runs/stage9e_robustness.Qocg9IeB/analysis.json) ·
[Machine-readable decision](../runs/stage9e_robustness.Qocg9IeB/decision.json)

## Provenance and reproduction

The release source contract binds the Stage 9E profile generator,
measurement/physics wrapper, executable stage and timing drivers, and
the new tests. The frozen bundle separately hashes the inherited Stage
9D/9C controllers and parity code, the original observation/actuation,
rolling initialization, planner and physical grader. Evidence outside
the execution contract, including the reports, raw traces, statistics,
review and figures, is covered by the run-wide SHA-256 inventory.

From the WSL2 repository root, verify the archived study without
changing the controller or simulating new evaluation cases.

~~~bash
set -euo pipefail
r=runs/stage9e_robustness.Qocg9IeB
sha256sum -c "$r/evidence.sha256"
scripts/test.sh tests/test_robot.py tests/test_collision_clearance.py tests/test_balance_readiness.py
export PYTHONNOUSERSITE=1 MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH
scripts/test_rl.sh tests/test_stage{4,5,6,7,8,8_1,9a,9b,9c,9d,9e}.py
PYTHONPATH=. .venv-rl/bin/python "$r/read_only_physical_audit.py" "$r"
PYTHONPATH=. .venv-rl/bin/python "$r/read_only_timing_audit.py" "$r"
~~~

The physical entry point is `.venv-rl/bin/python -m docs.stage9e.execute`.
Its modes are `parity RUN`, `release RUN`, `clean RUN`, `single RUN`
and `paired RUN`, in that order. The archived run already contains the
results. A reproduction uses a new run directory and fresh log and
review proofs before sealing that run. The CPU timing uses
`.venv-rl/bin/python -m docs.stage9e.timing serial RUN` and
`.venv-rl/bin/python -m docs.stage9e.timing load RUN`, with the shared
frozen input sequences. The report stage recomputes all timing tables
from the stored raw samples.

[Environment and resource context](../runs/stage9e_robustness.Qocg9IeB/environment.txt) ·
[Complete evidence hashes](../runs/stage9e_robustness.Qocg9IeB/evidence.sha256)

## Recommendation

**B. Improve observation filtering or latency handling in a separately
controlled milestone.** Prioritize longitudinal velocity estimation and
measure its speed-settling benefit and delay cost independently. The
same velocity-only losses occur across H and all three students with
unchanged latch state, and exploratory 20 ms delays expose additional
dynamic and load-margin failures. Retain the current checkpoints as
paired controls.
