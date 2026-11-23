# Milestone 2.3C Stage 9C — Physics-constrained recovery feasibility

**Hold-only demonstrator GO.** The causal hold controller recovered both
known off-target holds and all 12 independent hold cases under the original
limits, preserving all 54 historical tracking passes. No tested controller
or offline torque tape strictly recovered the two known outward starts.

## Checkpoint plan

- [x] Preserve Stage 8.1, Stage 9A and Stage 9B checksums and selectively checkpoint Stage 9B.
- [x] Reconstruct the four failures at 100 Hz with exact 500 Hz replay witnesses and sample the local dynamics.
- [x] Run bounded offline feasibility searches and freeze the independent cases before causal candidate selection.
- [x] Compare isolated hold and outward laws on development cases and verify the release gates.
- [x] Run official autonomous recovery and historical preservation, then independently reconcile the evidence.
- [x] Determine demonstration readiness and archive authenticated examples only for a qualifying controller.

The selective Stage 9B checkpoint is 8f31e5d. The existing archive
inventories verified 162 Stage 8.1, 472 Stage 9A and 1,345 Stage 9B
entries before this implementation. The existing LQR, BC checkpoints,
MJCF, posture controller, reference generator, and Stage 8 and Stage
9B graders are preserved.

The read-only review-agent skill was available and used for the independent
controls and evidence reviews. A MuJoCo Python skill was absent from the
discoverable session catalog and the installed paths checked. The study
used the existing WSL2 virtual environments, MuJoCo helpers and original
test wrappers. The plan above serves as the experiment checkpoint record.

[Stage 8.1 verification](lqr_reference_tracking_stage8_1.md) ·
[Stage 9A verification](command_imitation_stage9a.md) ·
[Stage 9B report](command_ppo_finetuning_stage9b.md) ·
[Stage 9B prior art](stage9b/prior_art_comparison.md) ·
[Stage 8.1 checksum audit](../runs/stage9c_recovery.RjFaYovq/stage8_1_audit.log) ·
[Stage 9A checksum audit](../runs/stage9c_recovery.RjFaYovq/stage9a_audit.log) ·
[Stage 9B checksum audit](../runs/stage9c_recovery.RjFaYovq/stage9b_audit.log)

## Reconstructed failures

The reconstructed Stage 8.1 traces reproduce the archived Stage 9B
teacher's complete controller states, commands, forces, load aggregates and
termination exactly. The archive had saved contact extrema per controller
cycle. The read-only tap now also preserves the five individual physics
substeps and the full generalized state and measured force at each substep
for each diagnostic trajectory. Each run starts from the recorded qpos
and qvel and is continuous for its full horizon. The detailed JSON files
contain exact initial coordinates, wheel speed, pitch and pitch rate,
active reference, hold mode, observed supplemental torque, decomposed
baseline torque and measured bilateral forces. The official grader still
samples X at 100 Hz.

| LQR diagnostic | First physical/graded 90 mm breach (s) | Pre-command peak and arrival X error (mm) | Full | Speed/joint settle from final hold (s) | Available peak torque headroom (N·m) |
|---|---:|---:|---|---:|---:|
| Positive outward drift | 0.112 / 0.120 | +119.597 / +117.261 | 122.457 mm peak at 1.57 s | 0.27 / 3.99 | 2.420 |
| Negative outward drift | 0.112 / 0.120 | −119.910 / −117.657 | 123.212 mm peak at 1.57 s | 0.27 / 4.80 | 2.420 |
| Positive off-target hold | — | +72.831 / +72.709 | Missed joint deadline at 7.98 s | 0.44 / 13.56 | 6.887 |
| Negative off-target hold | — | −72.960 / −72.817 | Missed joint deadline at 7.99 s | 0.37 / 15.67 | 6.887 |

Both outward starts were 74 mm from their target, 169 mm/s outward
and pitched outward 2.82°. The live reference held its initial target
until the counter-command at 0.740 s. The torque at the positive start
was +5.580 N·m per wheel from pitch +1.932, position +0.166, velocity
+4.421 and wheel spin −0.939 N·m. Pitch rate and the hold supplement
contributed zero. The negative start reverses each sign. At arrival the
original robot was moving inward at 17.7/17.3 mm/s. The moving reference
still increased the relative-error peak by 2.86/3.30 mm after arrival.
Any controller that leaves the original pre-command torque prefix
unchanged has already exceeded the peak limit. Causal feedback can
respond to the existing error and outward motion from the first tick.
The RMS metric is computed over the full horizon and has no separate
causal failure timestamp.

A measured signed 0.1 N·m wheel pulse at warmed trim changed torso
velocity by about ∓0.50 mm/s and pitch rate by about ∓0.0134 rad/s in
10 ms, while wheel speed changed in the same direction as the applied
wheel torque. This verifies the braking sign in this robot and the
coupling to torso pitch. The 16 mm remaining position margin at 0.169 m/s
corresponds to a constant-deceleration scale of 0.893 m/s². That is close
to g tan 5° ≈ 0.858 m/s². These are load and pitch scales for comparison,
with no claim that they bound the transient model.

The off-target holds began with about ±57.5 mm of relative error. The
zero-speed commands arrived at 0.48 and 0.49 s. They reaffirmed the
existing static reference and set no moving phase. The Stage 8.1 blend
and supplement remained exactly zero because that controller requires
prior reference motion. The first speed-band entries at 0.35/0.36 s
were transient. Persistent entry occurred at 0.92/0.86 s and first joint
entry at 14.04/16.16 s. At the deadline the signed errors were
+26.67/−29.15 mm. By the end they were −0.29/−3.65 mm. At 3 s on the
positive case the +0.1173 N·m position contribution was opposed by
−0.1772 N·m from velocity and +0.0376 N·m from wheel spin. The early
error envelope decayed at −0.132/−0.121 s⁻¹, close to the −0.115 s⁻¹
sampled mode of the warmed original hold. The evidence supports a slow
near-balanced position mode with insufficient restoring feedback for
this deadline. Torque saturation, hold clipping, a ramp delay and a
moving hold target did not occur. The measured convergence gives no
reason to add an integrator for these cases.

[Full reconstructed traces and event times](../runs/stage9c_recovery.RjFaYovq/diagnosis/summary.json) ·
[Warmed MuJoCo matrices and signed input probes](../runs/stage9c_recovery.RjFaYovq/local_modes.json)

## Bounded noncausal feasibility

The offline solver uses the existing MuJoCo wheel and posture path.
For outward motion it optimizes fifteen 40 ms common torque corrections
over the original feedback. The objective minimizes the pre-arrival
sampled X peak plus 0.1 times the magnitude at arrival. Each correction
is bounded to ±3 N·m and total authority remains ±8 N·m per wheel.
SLSQP uses the known first command tick and checks the original
substep pitch, bilateral load and physical contact evidence. It targets
4.99° pitch, 25.01 N minimum load and 7.99 N·m peak torque during
optimization. The final physical admissibility screen uses the original
limits. The best three qualifying prefixes run through the unchanged
full command sequence. The full comparison ranks strict verdict and
physical validity before errors. Each SLSQP search allows 18 iterations
and 360 distinct prefix trials. A 12-trial grid searches the off-target
hold using bounded restoring torque and speed damping. The selected
action sequence for each case is then replayed as an open-loop tape that
ignores the current robot observation. All resulting states and commands
match the search witness exactly.

| Offline case | Best strict | Peak/RMS X (mm) | Joint hold (s) | Peak pitch (°) | Peak torque (N·m) | Min wheel load (N) | Status and wall time |
|---|---|---:|---:|---:|---:|---:|---|
| Positive outward | FAIL | 105.28 / 33.88 | 0.22 | 4.991 | 7.992 | 26.83 | Iteration cap, 315 prefix trials + 3 full, 21.5 s |
| Negative outward | FAIL | 105.48 / 34.75 | 0.22 | 4.998 | 7.967 | 25.01 | Iteration cap, 319 prefix trials + 3 full, 22.1 s |
| Positive hold | PASS | 71.85 / 25.50 | 6.45 | 2.118 | 1.113 | 37.25 | 12 full trials, 22.3 s |
| Negative hold | PASS | 71.95 / 25.83 | 6.61 | 2.114 | 1.113 | 36.53 | 12 full trials, 22.0 s |

Both held tasks have strict physical witnesses. The best outward tapes
meet the RMS criterion and fail the 90 mm peak criterion. The pitch
and load constraints are close to active, with a substantial improvement
over original tracking. The bounded search did not establish outward
feasibility. Its parameterization, numerical constraints and iteration
limits leave the true reachable set unresolved. These tapes are
noncausal experiments and supply no deployable policy or imitation data.
[Optimizer status, trials, and exact tape traces](../runs/stage9c_recovery.RjFaYovq/offline/summary.json)

## Causal interventions and development selection

Both new controllers receive the current observation and instantaneous
reference only. The simulator owns the command schedule and delivers
each command once it arrives. A regression test varies future commands
under identical initial conditions and verifies bit-exact
pre-arrival actions, states, forces and contacts. The original
reference trajectory and posture controller are unchanged. The
recovery supplement is represented by an equivalent internal X-feedback
offset so the established motor path clips the sum at ±8 N·m per wheel.
The physical grader uses the original, unshifted reference.

**H** latches on an initially stationary reference with absolute X error
above 34 mm. The 0.40 s causal ramp starts on that observation and the
startup mode ends on the first moving reference. Near-target and
post-motion hold remain on the original law. Its active correction is

- P = clamp(14 eX, ±0.170 N·m).
- Desired torso speed = −0.055 P in m/s.
- Additional wheel torque = ramp × clamp(P − 2.24 eX +
  24 × (actual speed − desired speed), ±0.36 N·m).

The rate scale follows the ratio of the measured slow X mode to the
legacy 2.24 N·m/m position gain. At large error the target inward speed
is bounded at 9.35 mm/s, leaving margin under the 10 mm/s persistent
speed band. At small error P becomes linear. The warmed sampled MuJoCo
matrix with fully active gain gives X decay −0.802 s⁻¹ and the next
pitch-coupled mode −2.834 s⁻¹. The original rates are
−0.115 and −2.832 s⁻¹. A second finite-difference scale reproduced
both rates within 0.0002 s⁻¹. These local, unsaturated modes do not
describe the capped large-error response. A simple larger proportional
hold gain brought X RMS down in development and failed the persistent
speed gate. The selected speed-regulated variant passed all six
targeted development holds.

**O** latches at the first steady-reference observation if absolute
relative X is at least 35 mm, relative speed is outward and its
magnitude is at least 80 mm/s. The latch clears when absolute X error
reaches 16 mm. It uses positive outward relative speed in a stopping
risk proxy, absolute X plus outward speed squared divided by
0.90 m/s². Risk weight ramps from zero at 60 mm to one at 90 mm.
The final moderate brake combines 4 N·m per m/s of escaping speed,
an 8 N·m/m position contribution tapered by outward speed, and a
7 N·m/m restoring term past 16 mm. The sum is capped at 1.25 N·m
before applying its signed pitch taper. The taper reduces positive
braking demand as signed pitch approaches −4.8°, with full authority
above −4.0°. It uses current pitch only. No solver or future command
information is consumed online. The signed correction can be active
before any counter-command. H can also intervene during that
stationary interval, and its contribution is measured separately.

Candidate preference was maximum strict targeted passes while retaining
all baseline development passes and the pitch/load limits, then minimum
mean targeted X RMS and peak. The five H variants passed 0/6, 4/6, 5/6,
6/6 and 6/6 for proportional and caps 0.147, 0.157, 0.165 and 0.170 N·m.
The selected cap had the lowest mean X RMS among strict leaders
(22.19 mm). Each of the four O variants passed 2/6, versus baseline
1/6. Mean targeted RMS improved from 48.20 mm with velocity feedback to
44.81, 33.66 and 29.45 mm as the new position terms were introduced.
Every eligible isolated arm retained the six nominal development
cases. No confirmation case was simulated to choose these settings.
[Development trials and deterministic rank](../runs/stage9c_recovery.RjFaYovq/development/summary.json) ·
[Controller source](stage9c/controller.py)

## Independent protocol and implementation gates

The frozen Stage 9C suite has 36 cases, twelve each of outward, hold and
preservation, with six starts in each sign per stratum. It includes
new outward velocities from 0.109 to 0.164 m/s, new counter-command
delays, off-target reference stops, both commanded directions, reversal,
holding and return. Its development partition contains 18 distinct
starts. Physical initialization verifies qpos/qvel, wheel loads, joint
limits and consistent wheel rolling speed. The primary contract is the
unchanged Stage 8 tracking grader, including 90/40 mm peak/RMS X, 25 mm/s
velocity RMS, 5° substep peak pitch, 25 N per-wheel minimum, ≤1%
physical saturation, 10 mm and 10 mm/s terminal bands, 1.0 s speed and
7.50 s joint deadlines, 50 mm stop overshoot, reversal checks and final
full-horizon physical balance. The release criterion also requires
preserving every original teacher strict pass and zero saturation,
unloading, unintended support or invalid evidence over the new policy's
official matrix. A class must gain both known signs and independent
strict successes in both directions.

| Item | Verified result |
|---|---|
| Frozen suite SHA-256 | `94ead9c80049f5482754f31160372c2d235ddd50ca5d26d57c82f21d1437ba06` |
| Unchanged model SHA-1 | `d02d7cb752932885ad48cf8edb38c6b4ddd80252` |
| Selected configuration SHA-256 | `0164a15fe013b47be0c2ba2bcb6b4f4d05145367f093ab8af5f8ced9b42dd76f` |
| Original stationary parity | 239 states / 119,500 cycles, bit-exact commands, dynamics, contacts and verdicts |
| Regression | 71 physics and 230 RL/controls tests passed, including eight new Stage 9C tests |
| Independent preflight | GO, verified action signs, unchanged reference, actuator clipping and causal latching |

The initial test run exposed the legacy global source digest's deliberate
inclusion of new files under the controller directory. The earlier
failure log is preserved. The experimental Stage 9C controller now
lives with its Stage 9C runner and evidence source, preserving the
Stage 9B fingerprint exactly. Its digest is included separately in
the Stage 9C release proof. The complete suites passed after this
change. An offline ranking helper now distinguishes zero-second
settling from a missing value. The archived solver source is retained
and no evaluated search trial had a zero settle, so ranking was unchanged.

[Immutable suite and historical dependencies](stage9c/confirmation_v1.json) ·
[Preflight proof and source digests](../runs/stage9c_recovery.RjFaYovq/release.json) ·
[Independent preflight review](../runs/stage9c_recovery.RjFaYovq/independent_preflight_review.txt) ·
[Stationary replay](../runs/stage9c_recovery.RjFaYovq/stationary_parity.json) ·
[Physics tests](../runs/stage9c_recovery.RjFaYovq/physics.log) ·
[Initial source-scope test evidence](../runs/stage9c_recovery.RjFaYovq/rl_initial_source_scope_failure.log) ·
[Final RL tests](../runs/stage9c_recovery.RjFaYovq/rl.log)

## Fixed candidate comparison

| Controller | Development | Stage 9A historical | Other Stage 9B | Known holds | Known outward | New preservation | New hold | New outward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| teacher | 7/18 | 54/54 | 16/16 | 0/2 | 0/2 | 12/12 | 0/12 | 1/12 |
| bc_66 | 7/18 | 54/54 | 16/16 | 0/2 | 0/2 | 12/12 | 0/12 | 1/12 |
| hold | 14/18 | 54/54 | 16/16 | 2/2 | 0/2 | 12/12 | 12/12 | 2/12 |
| outward | 8/18 | 54/54 | 16/16 | 0/2 | 0/2 | 12/12 | 0/12 | 6/12 |

## Diagnostic-case physical results

| Case | Policy | Verdict | Peak/RMS X (mm) | Pre/post arrival peak (mm) | Time outside 90 mm (s) | Speed/joint settling (s) | Pitch RMS/peak (°) | Torque RMS/peak (N·m) | Min load (N) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| recovery_outward_drift_positive | [teacher](../runs/stage9b_pilot.Hbssbd0m/evaluation/teacher/stage9b/recovery_outward_drift_positive.json.gz) | FAIL | 122.46/58.64 | 119.60/122.46 | 3.67 | 0.27/3.99 | 0.57/4.31 | 0.154/5.580 | 31.49 |
| recovery_outward_drift_positive | [bc_66](../runs/stage9b_pilot.Hbssbd0m/evaluation/bc_66/stage9b/recovery_outward_drift_positive.json.gz) | FAIL | 122.74/58.95 | 119.80/122.74 | 3.70 | 0.25/4.23 | 0.57/4.29 | 0.154/5.646 | 31.50 |
| recovery_outward_drift_positive | [hold](../runs/stage9c_recovery.RjFaYovq/evaluation/hold/diagnostics/recovery_outward_drift_positive.json.gz) | FAIL | 120.56/57.59 | 117.59/120.56 | 3.55 | 0.27/3.86 | 0.60/4.46 | 0.155/5.580 | 31.50 |
| recovery_outward_drift_positive | [outward](../runs/stage9c_recovery.RjFaYovq/evaluation/outward/diagnostics/recovery_outward_drift_positive.json.gz) | FAIL | 110.43/34.28 | 110.43/98.55 | 0.85 | 0.20/1.46 | 0.64/5.01 | 0.190/6.830 | 29.14 |
| recovery_outward_drift_positive | [offline](../runs/stage9c_recovery.RjFaYovq/offline/recovery_outward_drift_positive.json.gz) | FAIL | 105.28/33.88 | 105.28/73.12 | 0.46 | 0.22/0.22 | 0.84/4.99 | 0.248/7.992 | 26.83 |
| recovery_long_offtarget_hold_positive | [teacher](../runs/stage9b_pilot.Hbssbd0m/evaluation/teacher/stage9b/recovery_long_offtarget_hold_positive.json.gz) | FAIL | 72.83/31.13 | 72.83/72.71 | 0.00 | 0.44/13.56 | 0.22/2.04 | 0.033/1.113 | 37.26 |
| recovery_long_offtarget_hold_positive | [bc_66](../runs/stage9b_pilot.Hbssbd0m/evaluation/bc_66/stage9b/recovery_long_offtarget_hold_positive.json.gz) | FAIL | 72.89/31.62 | 72.89/72.77 | 0.00 | 0.43/13.96 | 0.22/2.03 | 0.033/1.068 | 37.43 |
| recovery_long_offtarget_hold_positive | [hold](../runs/stage9c_recovery.RjFaYovq/evaluation/hold/diagnostics/recovery_long_offtarget_hold_positive.json.gz) | PASS | 71.85/25.57 | 71.85/71.21 | 0.00 | 0.35/6.49 | 0.24/2.12 | 0.034/1.113 | 37.25 |
| recovery_long_offtarget_hold_positive | [outward](../runs/stage9c_recovery.RjFaYovq/evaluation/outward/diagnostics/recovery_long_offtarget_hold_positive.json.gz) | FAIL | 69.92/19.43 | 69.92/67.86 | 0.00 | 2.08/7.14 | 0.27/2.50 | 0.042/1.481 | 36.52 |
| recovery_long_offtarget_hold_positive | [offline](../runs/stage9c_recovery.RjFaYovq/offline/recovery_long_offtarget_hold_positive.json.gz) | PASS | 71.85/25.50 | 71.85/71.21 | 0.00 | 0.35/6.45 | 0.24/2.12 | 0.034/1.113 | 37.25 |
| recovery_outward_drift_negative | [teacher](../runs/stage9b_pilot.Hbssbd0m/evaluation/teacher/stage9b/recovery_outward_drift_negative.json.gz) | FAIL | 123.21/59.64 | 119.91/123.21 | 3.78 | 0.27/4.80 | 0.57/4.30 | 0.153/5.580 | 29.35 |
| recovery_outward_drift_negative | [bc_66](../runs/stage9b_pilot.Hbssbd0m/evaluation/bc_66/stage9b/recovery_outward_drift_negative.json.gz) | FAIL | 123.46/59.94 | 120.10/123.46 | 3.82 | 0.24/5.01 | 0.57/4.28 | 0.154/5.646 | 29.26 |
| recovery_outward_drift_negative | [hold](../runs/stage9c_recovery.RjFaYovq/evaluation/hold/diagnostics/recovery_outward_drift_negative.json.gz) | FAIL | 121.18/58.53 | 117.87/121.18 | 3.66 | 0.27/4.66 | 0.60/4.45 | 0.155/5.580 | 29.35 |
| recovery_outward_drift_negative | [outward](../runs/stage9c_recovery.RjFaYovq/evaluation/outward/diagnostics/recovery_outward_drift_negative.json.gz) | FAIL | 110.70/34.50 | 110.70/99.03 | 0.87 | 0.20/0.85 | 0.64/4.95 | 0.188/6.830 | 27.13 |
| recovery_outward_drift_negative | [offline](../runs/stage9c_recovery.RjFaYovq/offline/recovery_outward_drift_negative.json.gz) | FAIL | 105.48/34.75 | 105.48/73.86 | 0.46 | 0.22/0.22 | 0.84/5.00 | 0.249/7.967 | 25.01 |
| recovery_long_offtarget_hold_negative | [teacher](../runs/stage9b_pilot.Hbssbd0m/evaluation/teacher/stage9b/recovery_long_offtarget_hold_negative.json.gz) | FAIL | 72.96/32.50 | 72.96/72.82 | 0.00 | 0.37/15.67 | 0.22/2.04 | 0.033/1.113 | 36.53 |
| recovery_long_offtarget_hold_negative | [bc_66](../runs/stage9b_pilot.Hbssbd0m/evaluation/bc_66/stage9b/recovery_long_offtarget_hold_negative.json.gz) | FAIL | 73.01/32.99 | 73.01/72.88 | 0.00 | 0.37/16.07 | 0.22/2.03 | 0.032/1.068 | 36.65 |
| recovery_long_offtarget_hold_negative | [hold](../runs/stage9c_recovery.RjFaYovq/evaluation/hold/diagnostics/recovery_long_offtarget_hold_negative.json.gz) | PASS | 71.95/25.90 | 71.95/71.24 | 0.00 | 0.33/6.65 | 0.24/2.11 | 0.034/1.113 | 36.53 |
| recovery_long_offtarget_hold_negative | [outward](../runs/stage9c_recovery.RjFaYovq/evaluation/outward/diagnostics/recovery_long_offtarget_hold_negative.json.gz) | FAIL | 70.00/19.96 | 70.00/67.79 | 0.00 | 2.04/8.26 | 0.27/2.49 | 0.042/1.481 | 35.53 |
| recovery_long_offtarget_hold_negative | [offline](../runs/stage9c_recovery.RjFaYovq/offline/recovery_long_offtarget_hold_negative.json.gz) | PASS | 71.95/25.83 | 71.95/71.24 | 0.00 | 0.33/6.61 | 0.24/2.11 | 0.034/1.113 | 36.53 |

## Release findings and limits

**Hold-only demonstrator GO.** H passed both known off-target holds
under the original criteria, in 6.49 s and 6.65 s from the scored hold
boundaries. LQR took 13.56 s and 15.67 s. H's persistent speed entries
for those cases were 0.35 and 0.33 s. H passed all twelve independent
holds with joint settling from 2.92 to 6.35 s, versus 0/12 and 9.08 to
15.35 s for LQR. The new hold boundaries arrive later than the known
diagnostics and the new cases span different initial errors. All twelve
were already in their persistent speed band at the scored hold boundary.
Mean independent hold X RMS fell from 27.42 to 21.05 mm.
H retained each of the 54 historical tracking passes, 16 other Stage 9B
passes and all twelve new nominal preservation passes. Across its
128 paired cases its peak pitch was 4.462° or less, peak wheel torque
5.605 N·m or less and minimum load 29.34 N or more. All trajectories
completed and had zero saturation, unloading, unintended support or
invalid evidence.

Both causal candidate paths also reproduced all 54 historical teacher
trajectories exactly, through qpos/qvel, reference, control and actuator
forces. Of the additional 16 successful Stage 9B cases, only the two
inward-command recovery trajectories changed. Their maximum pointwise
actual X differences were 0.702 mm for H and 34.146 mm for O. All
four changed replays still passed strict grading.

O passed six of twelve fresh outward cases, versus one for LQR,
gaining strict passes in both directions while preserving the original
successful cases. On the known outward diagnostics, the causal
peak fell from 122.46/123.21 to 110.43/110.70 mm and RMS fell from
58.64/59.64 to 34.28/34.50 mm. Both known cases still breached the
90 mm envelope. Positive outward peak pitch was 5.0096°, slightly
above the strict 5° cap. This was the only pitch-limit exception
across O's 128 cases. O remained above the wheel-load minimum.
Its latch also activates on some low-speed off-target holds and
can violate the persistent speed rule. The outward arm fails the
demonstrator gate, so a combined controller was not released or
evaluated. Disturbances near the milder confirmation range provide
evidence for targeted classical improvements. Reachability of the
two harder original outward cases remains unestablished.

The control-only timing on the current WSL2 CPU recorded a worst
per-episode p99 of 195 µs for H and 196 µs for O. The slowest recorded
calls were 9.405 ms and 4.790 ms, with zero calls above the 10 ms
control period in the official matrix. The traces verify the exact
100/500 Hz simulation clocks independently of wall time. These
measurements do not cover robot I/O or certify hard real-time hardware
deployment.

All 512 policy/profile records reconcile, comprising 364 new autonomous
replays and 148 immutable historical teacher/BC traces. The read-only
review regraded all 907,032 control cycles and checked all 3,286,200
new physics substeps against aggregate controls, bilateral loads, pitch,
contact and clock. It verified each gain and the complete loss inventory,
artifact release bindings and every demonstration action. Per-case
metrics, including signed errors, speed, oscillation-relevant torque,
overshoot, reversal, pitch, support, saturation, invalid evidence and
the underlying traces, are available in the machine-readable ledger.

[Complete 512-row metrics and trace ledger](../runs/stage9c_recovery.RjFaYovq/evaluation/summary.json) ·
[Paired outcome and gain/loss summary](../runs/stage9c_recovery.RjFaYovq/analysis.json) ·
[Independent final audit](../runs/stage9c_recovery.RjFaYovq/independent_final_review.txt) ·
[Exact audit script](../runs/stage9c_recovery.RjFaYovq/read_only_audit.py)

## Physical trajectories

The outward plots show the first 2.25 s, including the peak and arrival.
The hold plots show the complete horizons. The torque decomposition
panel shows pitch, pitch rate, X, velocity, wheel spin and the original
hold supplement. The raw files retain complete trajectories.

![Positive outward braking and reference error](stage9c/figures/recovery_outward_drift_positive.svg)

![Negative outward braking and reference error](stage9c/figures/recovery_outward_drift_negative.svg)

![Positive off-target hold convergence](stage9c/figures/recovery_long_offtarget_hold_positive.svg)

![Negative off-target hold convergence](stage9c/figures/recovery_long_offtarget_hold_negative.svg)

## Demonstration readiness

After the hold gate passed, four fresh demonstration-only MuJoCo
trajectories were collected and independently verified. All four
strictly passed, with joint settling between 3.59 and 5.10 s and
7,830 correctly aligned pre-action samples. The originals include
qpos/qvel, current reference, internal hold state, normalized action,
actual bilateral torque, contact witnesses, and complete verdicts.
The existing six-input BC interface is ambiguous for H. The
versioned specification adds the current startup-hold blend and
documents an exact six-feature alias whose outputs differ by
0.2544 N·m. The confirmation data stayed outside demonstration
generation. No neural policy was trained.

[Hold demonstration specification](stage9c/hold_demonstration_spec.md) ·
[Four demonstration manifests and attempt evidence](../runs/stage9c_recovery.RjFaYovq/demonstration_examples/manifest.json)

## Reproduction

Run from the repository root in WSL2. The checksum and regrade commands
verify the saved evidence without launching new experiments. The
development, diagnosis, and offline commands create new directories.

~~~bash
set -euo pipefail
r=runs/stage9c_recovery.RjFaYovq
sha256sum -c "$r/evidence.sha256"
scripts/test.sh tests/test_robot.py tests/test_collision_clearance.py tests/test_balance_readiness.py
export PYTHONNOUSERSITE=1 MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH
scripts/test_rl.sh tests/test_stage{4,5,6,7,8,8_1,9a,9b,9c}.py
PYTHONPATH=. .venv-rl/bin/python "$r/read_only_audit.py" "$r"
fresh=$(mktemp -d runs/stage9c_reproduction.XXXXXXXX)
.venv-rl/bin/python -m docs.stage8.parity "$fresh/parity.json"
.venv-rl/bin/python -m docs.stage9c.diagnose "$fresh/diagnosis"
.venv-rl/bin/python -m docs.stage9c.offline "$fresh/offline"
.venv-rl/bin/python -m docs.stage9c.local_modes "$fresh/local_modes.json"
.venv-rl/bin/python -m docs.stage9c.candidates "$fresh/development"
~~~

The final evaluation entry point was
`python -m docs.stage9c.evaluate evaluate RUN` after
`python -m docs.stage9c.evaluate release RUN` authenticated the
tests, source, protocol and review for that run. The official scoring
directories and demonstration directory require new paths.
[Machine-readable decision](../runs/stage9c_recovery.RjFaYovq/decision.json) ·
[Complete evidence hashes](../runs/stage9c_recovery.RjFaYovq/evidence.sha256) ·
[Runtime environment](../runs/stage9c_recovery.RjFaYovq/environment.txt)

## Recommendation

**A. A physically successful recovery expert is ready for targeted
behavior cloning.** Limit the claim and the future learning scope to
startup off-target holds with the additional causal blend input.
The difficult outward conditions remain outside the demonstrated
recovery envelope.
