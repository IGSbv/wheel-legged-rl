# Milestone 2.3A Stage 8.1 — Stop-and-hold position settling

## Checkpoint plan

- [x] Audit and checkpoint Stage 8, including its frozen NO-GO.
- [x] Reconstruct the failed stop and identify the slow mode before changing feedback.
- [x] Compare bounded hold-feedback candidates on separate development cases.
- [x] Freeze the controller and independent confirmation. Verify exact legacy parity and regressions.
- [x] Replay both frozen suites, independently reconcile evidence and make a release decision.

Stage 8 source and report are checkpointed at
`c4c5823c97d3729360bb2dff8cfc086467169b7f`. All 77 Stage 8 evidence
digests and all 372 Stage 7 evidence digests passed. Stage 8's 9/10
NO-GO, frozen profiles, reports, plots, telemetry and test artifacts
retain their original bytes. The checkpoint excludes pre-existing
README, Stage 3 and local lock-file changes.
[Stage 8 NO-GO report](lqr_reference_tracking_stage8.md) ·
[Stage 8 audit](../runs/stage8_1_diagnosis.huTDuym5/stage8_audit.log) ·
[Stage 7 audit](../runs/stage8_1_diagnosis.huTDuym5/stage7_audit.log)

## Root cause before correction

From the original archive, the unchanged grader reproduced the failed
stop and its complete timing. At 5.35 s the reference entered braking
from +0.142 m/s and computed a hold target of 0.741700 m using the intended
commanded-state stopping-distance formula. Reference velocity reached
zero and the hold began at 6.54 s. From then through the final sample,
reference X stayed exactly at the target and both reference velocity and
acceleration stayed zero.

| Event | Time (s) | Signed X error (mm) | Velocity error (mm/s) |
|---|---:|---:|---:|
| Stop requested | 5.35 | −3.99 | +4.83 |
| Reference arrives at hold | 6.54 | +28.78 | +26.62 |
| Persistent speed band | 6.70 | +31.64 | +9.95 |
| Frozen position deadline | 14.04 | +10.36 | −1.95 |
| Persistent joint band | 14.23 | +9.99 | −1.91 |
| Final sample | 15.30 | +8.07 | −1.69 |

The historical metric uses inclusive position and speed bounds of 10 mm
and 10 mm/s. It starts at the first holding sample and takes the sample
after the last violation through the next command or end, with a
minimum sustained tail of 0.50 s. Thus the speed result was 0.16 s
and the joint result 7.69 s against the 7.50 s deadline. The reference
was regenerated exactly, the recorded timing agreed with MuJoCo, and
the archived commands were reproduced from the original feedback at
each tick. The largest adjacent torque change within 50 ms of the
reference transition was 0.0172 N·m. The trace showed no clipping,
unloading or unintended support.

At the deadline, the torque contributions in N·m per wheel were
+0.02320 from X, −0.05098 from longitudinal velocity, +0.00597 from
pitch, approximately zero from pitch rate and +0.01083 from wheel
spin. They sum to −0.01098, equal to measured actuator torque at
recorded precision. The terms use the repository's signed wheel
convention. Positive motor torque initially accelerates the torso
toward negative X near trim. The opposing velocity term as the robot
moves back toward the target is the expected damping response. The
7.69 s result reflects slowly decaying position error after successful
braking. The target, transition, clocks, physical headroom and persistent
settling detector do not account for the excess time. The log-linear
position-error fit from 9 to 14 s gives −0.1630 s⁻¹, a 6.13 s decay
time. There was no evidence of persistent steady-state bias that
justifies position integral action.

A central-difference linearization of the 100 Hz closed-loop map used
all 24 MuJoCo tangent position and velocity coordinates, the original
posture loop and five physical substeps. The trim was warmed for 200
cycles. Each perturbation reconstructed the contact state from the
warmed generalized coordinates and velocities. Wheel-angle and other
neutral coordinates were separated
from the decaying modes. Perturbations of 10⁻⁶ and 10⁻⁵ gave consistent
translation rates. The first-cycle cold nominal state made the
eigenvalues sensitive to contact state, so the cold probe is archived
as diagnostic context only. The warmed model's rate magnitude is
smaller than the late moving trace's measured value. Both indicate a
slow X mode well separated from the next pitch-coupled mode.
This local model predicts direction and relative changes, with no
claim of exact settling times or global stability.

| Added X gain (N·m/m) | Slow X rate (s⁻¹) | X-mode decay time (s) |
|---:|---:|---:|
| 0 | −0.1149 | 8.70 |
| 0.56 | −0.1447 | 6.91 |
| 1.12 | −0.1748 | 5.72 |
| 2.24 | −0.2367 | 4.23 |

![Archived stop and torque decomposition](stage8_1/diagnosis.svg)

[Reconstructed trace](../runs/stage8_1_diagnosis.huTDuym5/warmed/reconstructed.json.gz) ·
[Local matrices and archive snapshots](../runs/stage8_1_diagnosis.huTDuym5/warmed/diagnosis.json) ·
[Cold initial probe](../runs/stage8_1_diagnosis.huTDuym5/diagnosis.json)

## Candidate protocol

Evaluate the existing tracker and each analytically screened gain on the
same ten separate development profiles. Only the extra X gain varies.
The correction is proportional to position error and fades in after a
moving reference reaches hold. It also fades out after motion resumes,
so changing reference mode adds no instantaneous torque step. The
proposed blend duration is 0.50 s and the per-wheel correction cap is
0.12 N·m. The same final ±8 N·m clipping remains in the existing policy.
There is no integral state or feedforward change.

Select the smallest candidate that passes every development profile,
keeps every commanded hold within 6.25 s after hold onset and preserves
all speed, load, reversal and safety acceptance rules. The tightening
here is a development margin. Both final suites use the original
7.50 s deadline and the original scoring code.

## Selected correction and development evidence

Apply `τ_add = b × clip(2.24 × (X − x_ref), −0.12, +0.12)` N·m
per wheel and clip the sum with the unchanged ±8 N·m actuator command
limit. At full blend and within the supplement cap, the effective
hold X gain is 4.48 N·m/m. The undisturbed original LQR is called
directly when the policy receives no reference. The adapter also
keeps the original behavior for a designated hold before movement.

The blend `b` advances at two per second using the preceding
controller interval's reference mode and stays between zero and one.
The first hold sample starts with its previous blend. In the usual
unblended arrival that is exactly zero. On release, the old blend
is carried through the release sample and fades over at most 0.50 s.
This keeps the additional torque continuous when the same X and
reference are considered on either side of the mode switch. The
planner and its fixed target remain unchanged. The implementation
evaluates an internal shifted position error to reuse the original
policy and its clipping on the sum. An opposing correction applied
to a raw +8.06 N·m command produced +7.94 N·m in an explicit unit test.

The warmed local map predicts the X pole moving from approximately
0.99885 to 0.99764 per controller cycle, while the next pitch-coupled
decay rate remains about −2.832 s⁻¹. The increase therefore acts on
the slow mode in the local model. The development comparison verifies
the closed-loop effect with actual MuJoCo trajectories.

| Added gain (N·m/m) | Acceptable profiles | Longest joint settle (s) | Meets 6.25 s development margin |
|---:|---:|---:|---|
| 0 | 8/10 | 9.28 | No |
| 0.56 | 9/10 | 7.65 | No |
| 1.12 | 10/10 | 6.51 | No |
| 2.24 | 10/10 | 5.04 | Yes |

| Separate development profile | Original joint settle (s) | Selected joint settle (s) | Selected peak pitch (°) | Selected peak torque (N·m) |
|---|---:|---:|---:|---:|
| Forward stop | 6.65 | 3.99 | 1.00 | 0.548 |
| Reverse stop | 9.28 | 5.04 | 1.01 | 0.514 |
| Short position move | 0.21 | 0.20 | 1.03 | 0.240 |
| Long position move | 7.69 | 4.23 | 1.02 | 0.308 |
| Forward-to-reverse then stop | 5.61 | 3.17 | 1.04 | 0.377 |
| Reverse-to-forward then stop | 2.73 | 1.81 | 1.04 | 0.377 |
| Out and return to origin | 3.82 / 4.22 | 2.43 / 2.96 | 1.03 | 0.425 |
| Pitch disturbance during travel | — | — | 2.45 | 2.276 |
| Velocity disturbance during travel | — | — | 1.48 | 0.272 |
| Initial stationary hold | 0.00 | 0.00 | 0.42 | 0.283 |

The original development controller missed the joint time on the
reverse stop and long move. Candidate 0.56 still missed it on the
reverse stop. There were no safety-gate failures among the 40 trials.
The selected development supplement peaked at 0.071 N·m and its
largest adjacent change was 0.0015 N·m per wheel. Independent review
rederived the blend, actuated torque, pitch, contact and settling metrics
from all 64,700 saved development control intervals. The selected gain
came solely from the separate development profiles.

[Development selection and individual trial digests](../runs/stage8_1_release.uhYHORhB/development/selection.json) ·
[Development raw traces and metrics](../runs/stage8_1_release.uhYHORhB/development/)

## Frozen evaluation and release checks

The original Stage 8 regression uses the ten original qpos/qvel starts,
command sequences, acceptance dictionary and byte-identical Python
grader. The known failed verdict is included as a regression case.
Its rerun measures correction of the known defect. The independent
suite uses twelve new physical starts and schedules, with signed slow
and fast stops, short and long position approaches, both reversal signs,
return from negative X, pitch and velocity disturbances, and initial
hold. Speed changes give different ramp durations with the same
0.12 m/s² reference bound. Both use the 7.50 s position deadline and all
other original limits, including the original per-profile horizon,
clearance, contact, load and pitch rules. Stage 8.1 also stops its
replay process on evidence corruption or unexpected physical behavior.

Before official evaluation, the reviewers identified missing final
pitch/quaternion reconciliation and development selection-to-results
binding. These guards were corrected. The first bundle was archived.
After rerunning development, the new source-bound bundle was compared
to it for exact equality of scenarios, initial generalized conditions,
acceptance limits and selected settings. Only provenance was refreshed
before any official profile was simulated. A separate reviewer verified
that incorrect gain, pitch, wheel load and substep data are now rejected.

| Provenance | Digest |
|---|---|
| Stage 8.1 source SHA-1 | `d6bc08d8f08b6c3500a3319f5f4861a4de54c9d9` |
| MuJoCo model SHA-1 | `d02d7cb752932885ad48cf8edb38c6b4ddd80252` |
| Original Stage 8 canonical suite SHA-256 | `414f203ab5a4583372dc27937296da0fced39d692f0e11c1941ecf2c1cdbcd35` |
| Original scoring source SHA-256 | `a7a6b918f24aa3af7afb09d0541f6ee01564ffcda849b86326c1913806983194` |
| Selection record SHA-256 | `c93ba2b840d8f1f25c15b952558cce6e299b4ef22bd60056f31e99b2112c345d` |
| Independent suite SHA-256 | `87d146ae488a70d68be85559a6cbd85f87b8986a4bf48e729ef2576678c223d3` |

[Bounded hold adapter](../controllers/hold_position_tracking.py) ·
[Evaluation and evidence verifier](../scripts/run_stage8_1.py) ·
[Added regressions](../tests/test_stage8_1.py) ·
[Independent frozen suite](stage8_1/confirmation_v1.json) ·
[First bundle retained for provenance](../runs/stage8_1_release.jgyPLU07/confirmation_pre_review.json)

### Exact stationary parity and regression tests

The revised adapter was called through its actual no-reference path.
The comparison checked per-cycle qpos, qvel, features, actuator
commands and forces, clock, contact geometry and distances, substep
load evidence, termination, rewards and verdicts against the historic
LQR path. Available archived trajectory or summary fields were
also matched in all four groups.

| Legacy stationary suite | Starts | Exact compared cycles | Strict successes in each path |
|---|---:|---:|---:|
| Historical selection | 15 | 7,500 | 15 |
| Stage 5 confirmation | 64 | 32,000 | 48 |
| Stage 6 recovery | 80 | 40,000 | 60 |
| Stage 7 confirmation | 80 | 40,000 | 58 |
| **Total** | **239** | **119,500** | **181** |

The existing physics suite passed 71 tests. The full RL suite
passed 205, including 13 focused Stage 8.1 tests. They covered
zero-command and fixed target semantics, transition continuity,
signed motion and stopping, exact legacy behavior, saturation
after summation, observation, final pitch and load corruption,
determinism and immutable Stage 8 acceptance. Neither historical
LQR nor any PPO source was changed.

[Preflight GO proof](../runs/stage8_1_release.uhYHORhB/release.json) ·
[Stationary parity](../runs/stage8_1_release.uhYHORhB/parity.json) ·
[Physics log](../runs/stage8_1_release.uhYHORhB/physics.log) ·
[RL log](../runs/stage8_1_release.uhYHORhB/rl.log)

## Original ten-profile regression

| Profile | Pass | X RMS / peak (mm) | V RMS / peak (mm/s) | Final X / V error (mm, mm/s) | Peak pitch (°) | Applied torque RMS / peak (N·m) | Min load L / R (N) | Sat. / unload / contact / invalid |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [designated_hold](../runs/stage8_1_release.uhYHORhB/regression/designated_hold.json.gz) | PASS | 4.5 / 6.7 | 1.2 / 5.3 | -2.01 / +0.50 | 0.65 | 0.022 / 0.456 | 38.41 / 38.41 | 0 / 0 / 0 / 0 |
| [gentle_ramp](../runs/stage8_1_release.uhYHORhB/regression/gentle_ramp.json.gz) | PASS | 5.8 / 11.9 | 6.6 / 28.7 | +1.94 / +1.63 | 0.94 | 0.046 / 0.240 | 39.00 / 39.00 | 0 / 0 / 0 / 0 |
| [forward_cruise](../runs/stage8_1_release.uhYHORhB/regression/forward_cruise.json.gz) | PASS | 15.5 / 31.6 | 10.7 / 30.4 | +9.12 / +3.41 | 1.06 | 0.097 / 0.377 | 38.58 / 38.58 | 0 / 0 / 0 / 0 |
| [brake_to_stop](../runs/stage8_1_release.uhYHORhB/regression/brake_to_stop.json.gz) | PASS | 16.1 / 32.2 | 11.3 / 33.0 | +1.60 / -1.16 | 1.00 | 0.061 / 0.548 | 38.56 / 38.55 | 0 / 0 / 0 / 0 |
| [negative_cruise](../runs/stage8_1_release.uhYHORhB/regression/negative_cruise.json.gz) | PASS | 15.6 / 32.2 | 10.7 / 28.6 | -11.74 / -3.74 | 1.01 | 0.099 / 0.480 | 38.66 / 38.66 | 0 / 0 / 0 / 0 |
| [direction_reversal](../runs/stage8_1_release.uhYHORhB/regression/direction_reversal.json.gz) | PASS | 25.4 / 61.8 | 14.2 / 36.3 | -1.52 / +0.64 | 1.05 | 0.075 / 0.308 | 38.73 / 38.73 | 0 / 0 / 0 / 0 |
| [travel_stop_hold](../runs/stage8_1_release.uhYHORhB/regression/travel_stop_hold.json.gz) | PASS | 12.0 / 26.8 | 9.3 / 31.3 | +0.54 / -0.91 | 1.03 | 0.051 / 0.617 | 38.51 / 38.51 | 0 / 0 / 0 / 0 |
| [return_to_origin](../runs/stage8_1_release.uhYHORhB/regression/return_to_origin.json.gz) | PASS | 15.2 / 32.1 | 13.2 / 35.3 | -1.77 / +0.69 | 1.03 | 0.056 / 0.240 | 38.88 / 38.88 | 0 / 0 / 0 / 0 |
| [moving_pitch_disturbance](../runs/stage8_1_release.uhYHORhB/regression/moving_pitch_disturbance.json.gz) | PASS | 10.7 / 19.8 | 8.8 / 34.0 | -19.81 / -2.09 | 2.80 | 0.124 / 2.619 | 34.78 / 34.78 | 0 / 0 / 0 / 0 |
| [speed_disturbance](../runs/stage8_1_release.uhYHORhB/regression/speed_disturbance.json.gz) | PASS | 17.9 / 37.1 | 12.8 / 55.6 | -10.64 / -2.89 | 1.68 | 0.104 / 1.838 | 37.01 / 37.01 | 0 / 0 / 0 / 0 |

### Stops and position approaches

| Profile | Target (m) | Reference hold (s) | Speed / joint settle (s after hold) | Old joint settle (s) | Overshoot (mm) | Hold final X / abs. speed error (mm, mm/s) |
|---|---:|---:|---:|---:|---:|---:|
| designated_hold | 0.041 | 0.00 | 0.00 / 0.00 | 0.00 | 0.0 | -2.01 / 0.50 |
| brake_to_stop | 0.742 | 6.54 | 0.16 / 4.55 | 7.69 | 32.2 | 1.60 / 1.16 |
| direction_reversal | 0.223 | 13.64 | 0.19 / 1.54 | 2.47 | 13.6 | -1.52 / 0.64 |
| travel_stop_hold | 0.672 | 7.40 | 0.18 / 3.85 | 6.39 | 26.8 | 0.54 / 0.91 |
| return_to_origin | 0.465 | 4.45 | 0.18 / 2.89 | 4.64 | 20.7 | 1.98 / 1.25 |
| return_to_origin | 0.000 | 15.60 | 0.19 / 3.50 | 5.25 | 22.1 | -1.77 / 0.69 |

Profiles without a commanded hold have no settling time. Final errors in the first table are signed and referenced to the same-time trajectory. A position-approach episode can have two separate hold targets and interval ends.

### Reversals

| Profile | Switch (s) | Reference / actual arrival (s) | Lag (s) |
|---|---:|---:|---:|
| direction_reversal | 6.45 | 1.31 / 1.52 | 0.21 |

[Complete scored metrics](../runs/stage8_1_release.uhYHORhB/regression/results.json)

### Change from the archived Stage 8 result

| Profile | Pass Old → New | Δ X RMS / peak (mm) | Δ V RMS / peak (mm/s) | Δ peak pitch (°) | Δ max torque (N·m) | Exact pre-correction cycles |
|---|---|---:|---:|---:|---:|---:|
| designated_hold | PASS → PASS | +0.0 / +0.0 | +0.0 / +0.0 | +0.000 | +0.000 | 700 |
| gentle_ramp | PASS → PASS | +0.0 / +0.0 | +0.0 / +0.0 | +0.000 | +0.000 | 700 |
| forward_cruise | PASS → PASS | +0.0 / +0.0 | +0.0 / +0.0 | +0.000 | +0.000 | 900 |
| brake_to_stop | FAIL → PASS | -2.4 / -0.1 | +0.2 / +0.0 | +0.000 | +0.000 | 655 |
| negative_cruise | PASS → PASS | +0.0 / +0.0 | +0.0 / +0.0 | +0.000 | +0.000 | 910 |
| direction_reversal | PASS → PASS | -0.2 / +0.0 | +0.0 / +0.0 | +0.000 | +0.000 | 1365 |
| travel_stop_hold | PASS → PASS | -2.0 / -0.1 | +0.2 / +0.0 | +0.000 | +0.000 | 741 |
| return_to_origin | PASS → PASS | -1.6 / -3.7 | +0.1 / -0.3 | +0.000 | +0.000 | 446 |
| moving_pitch_disturbance | PASS → PASS | +0.0 / +0.0 | +0.0 / +0.0 | +0.000 | +0.000 | 1000 |
| speed_disturbance | PASS → PASS | +0.0 / +0.0 | +0.0 / +0.0 | +0.000 | +0.000 | 1050 |

Each old reference series and the corresponding initial states matched exactly. Physics states and controls also matched through the first nonzero hold supplement. When the supplement stayed zero the entire trace matched.

## Independent confirmation

| Profile | Pass | X RMS / peak (mm) | V RMS / peak (mm/s) | Final X / V error (mm, mm/s) | Peak pitch (°) | Applied torque RMS / peak (N·m) | Min load L / R (N) | Sat. / unload / contact / invalid |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [short_forward_stop](../runs/stage8_1_release.uhYHORhB/confirmation/short_forward_stop.json.gz) | PASS | 10.6 / 22.3 | 9.5 / 32.0 | -0.79 / -0.60 | 1.03 | 0.043 / 0.199 | 38.97 / 38.97 | 0 / 0 / 0 / 0 |
| [fast_forward_stop](../runs/stage8_1_release.uhYHORhB/confirmation/fast_forward_stop.json.gz) | PASS | 14.5 / 31.5 | 10.3 / 32.9 | -0.71 / -0.61 | 1.00 | 0.056 / 0.630 | 38.44 / 38.44 | 0 / 0 / 0 / 0 |
| [short_reverse_stop](../runs/stage8_1_release.uhYHORhB/confirmation/short_reverse_stop.json.gz) | PASS | 10.5 / 21.1 | 9.2 / 32.2 | -1.03 / +0.52 | 1.01 | 0.041 / 0.226 | 39.02 / 39.02 | 0 / 0 / 0 / 0 |
| [fast_reverse_stop](../runs/stage8_1_release.uhYHORhB/confirmation/fast_reverse_stop.json.gz) | PASS | 14.9 / 32.4 | 10.3 / 33.2 | -1.14 / +0.55 | 1.01 | 0.055 / 0.589 | 38.14 / 38.14 | 0 / 0 / 0 / 0 |
| [short_position_hold](../runs/stage8_1_release.uhYHORhB/confirmation/short_position_hold.json.gz) | PASS | 5.1 / 20.5 | 10.6 / 35.4 | +0.56 / +0.14 | 1.05 | 0.033 / 0.260 | 38.98 / 38.98 | 0 / 0 / 0 / 0 |
| [long_position_hold](../runs/stage8_1_release.uhYHORhB/confirmation/long_position_hold.json.gz) | PASS | 13.1 / 32.7 | 10.7 / 34.6 | -2.24 / -0.25 | 1.02 | 0.049 / 0.432 | 38.47 / 38.47 | 0 / 0 / 0 / 0 |
| [forward_reverse_stop](../runs/stage8_1_release.uhYHORhB/confirmation/forward_reverse_stop.json.gz) | PASS | 22.8 / 58.6 | 13.2 / 35.7 | -0.32 / +0.35 | 1.02 | 0.068 / 0.212 | 39.04 / 39.04 | 0 / 0 / 0 / 0 |
| [reverse_forward_stop](../runs/stage8_1_release.uhYHORhB/confirmation/reverse_forward_stop.json.gz) | PASS | 22.3 / 57.1 | 13.1 / 35.3 | -1.19 / -0.50 | 1.01 | 0.066 / 0.185 | 39.01 / 39.01 | 0 / 0 / 0 / 0 |
| [return_from_negative](../runs/stage8_1_release.uhYHORhB/confirmation/return_from_negative.json.gz) | PASS | 14.1 / 33.9 | 12.4 / 35.3 | -1.90 / -0.33 | 1.02 | 0.051 / 0.174 | 39.13 / 39.13 | 0 / 0 / 0 / 0 |
| [pitch_disturbed_brake](../runs/stage8_1_release.uhYHORhB/confirmation/pitch_disturbed_brake.json.gz) | PASS | 14.4 / 32.6 | 10.0 / 33.4 | -1.33 / +0.59 | 2.67 | 0.061 / 1.190 | 37.61 / 37.61 | 0 / 0 / 0 / 0 |
| [velocity_disturbed_brake](../runs/stage8_1_release.uhYHORhB/confirmation/velocity_disturbed_brake.json.gz) | PASS | 14.9 / 35.8 | 11.4 / 54.8 | -1.46 / -0.44 | 1.66 | 0.067 / 1.715 | 35.81 / 35.81 | 0 / 0 / 0 / 0 |
| [initial_hold](../runs/stage8_1_release.uhYHORhB/confirmation/initial_hold.json.gz) | PASS | 4.7 / 7.5 | 1.1 / 4.8 | -1.56 / +0.45 | 0.59 | 0.019 / 0.418 | 38.49 / 38.49 | 0 / 0 / 0 / 0 |

### Stops and position approaches

| Profile | Target (m) | Reference hold (s) | Speed / joint settle (s after hold) | Old joint settle (s) | Overshoot (mm) | Hold final X / abs. speed error (mm, mm/s) |
|---|---:|---:|---:|---:|---:|---:|
| short_forward_stop | 0.450 | 5.49 | 0.19 / 2.58 | — | 19.1 | -0.79 / 0.60 |
| fast_forward_stop | 0.717 | 6.43 | 0.17 / 4.46 | — | 31.5 | -0.71 / 0.61 |
| short_reverse_stop | -0.387 | 5.34 | 0.19 / 2.99 | — | 19.5 | -1.03 / 0.52 |
| fast_reverse_stop | -0.726 | 6.18 | 0.17 / 5.06 | — | 32.4 | -1.14 / 0.55 |
| short_position_hold | -0.092 | 1.63 | 0.21 / 0.21 | — | 4.4 | 0.56 / 0.14 |
| long_position_hold | 0.523 | 5.07 | 0.18 / 3.34 | — | 23.4 | -2.24 / 0.25 |
| forward_reverse_stop | 0.229 | 13.20 | 0.20 / 1.09 | — | 12.1 | -0.32 / 0.35 |
| reverse_forward_stop | -0.037 | 12.90 | 0.19 / 1.42 | — | 13.8 | -1.19 / 0.50 |
| return_from_negative | -0.429 | 4.32 | 0.18 / 3.43 | — | 21.8 | -3.46 / 1.10 |
| return_from_negative | 0.000 | 15.59 | 0.19 / 2.39 | — | 18.1 | -1.90 / 0.33 |
| pitch_disturbed_brake | -0.794 | 7.60 | 0.17 / 5.08 | — | 32.6 | -1.33 / 0.59 |
| velocity_disturbed_brake | 0.705 | 7.18 | 0.18 / 2.98 | — | 21.2 | -1.46 / 0.44 |
| initial_hold | -0.032 | 0.00 | 0.00 / 0.00 | — | 0.0 | -1.56 / 0.45 |

Profiles without a commanded hold have no settling time. Final errors in the first table are signed and referenced to the same-time trajectory. A position-approach episode can have two separate hold targets and interval ends.

### Reversals

| Profile | Switch (s) | Reference / actual arrival (s) | Lag (s) |
|---|---:|---:|---:|
| forward_reverse_stop | 6.13 | 1.28 / 1.49 | 0.21 |
| reverse_forward_stop | 5.73 | 1.14 / 1.35 | 0.21 |

[Complete scored metrics](../runs/stage8_1_release.uhYHORhB/confirmation/results.json)

## Tracking curves

![Original and revised stop comparison](stage8_1/brake_comparison.svg)

![Independent fast reverse stop](stage8_1/fast_reverse_stop.svg)

![Independent return from negative X](stage8_1/return_from_negative.svg)

![Independent forward-to-reverse braking](stage8_1/forward_reverse_stop.svg)


## Assessment and decision

**GO within the tested MuJoCo tracking envelope.** The known
stop failure now meets the unchanged deadline. All ten original
profiles and all twelve independent confirmation profiles passed.
The independent read-only reviews reconciled 34,525 saved control
intervals, the signed and clipped torque, physical conditions and
the sustained tolerance windows.

The original braking profile kept the 0.741700 m hold target and the
6.54 s reference hold onset. Its speed settling stayed at 0.16 s,
and joint settling improved from 7.69 s to **4.55 s**, 2.95 s
inside the original deadline. Overshoot was 32.21 mm versus
32.28 mm. Final position bias improved from +8.07 to +1.60 mm.
Final speed magnitude improved from 1.69 to 1.16 mm/s.
The correction first acted at tick 655. Every prior state and
control matched the original run exactly. The applied correction
peaked at 0.0702 N·m in this profile, with an adjacent change at
most 0.00149 N·m.

The nine previously passing profiles retained their passes. Across
all ten profiles, every saved reference and 8,467 pre-correction
intervals agreed exactly. Six complete trajectories remained
identical. The other four improved position RMS and had small
increases in velocity RMS of 0.02 to 0.20 mm/s, consistent with
stronger motion back toward the hold target. The original
pitch peaks, wheel torque peaks and minimum wheel loads were
unchanged across the ten profiles. The pre-hold reversal
response stayed 0.21 s behind the reference.

On independent confirmation, the longest joint settle was 5.08 s,
the longest speed settle 0.21 s and the greatest stop overshoot
32.59 mm. Maximum position errors were 22.85 mm RMS and
58.60 mm peak. Both reversal directions crossed the signed
speed threshold 0.21 s after the corresponding reference.
The minimum substep load was 35.81 N, maximum torso pitch 2.67°
and maximum applied wheel torque 1.715 N·m per wheel. The
largest observed hold supplement was 0.0713 N·m with an adjacent
change of 0.00151 N·m. All 22 profiles completed their horizons
without saturation, unloading, unintended contact or invalid
physical evidence. The new profiles support performance on
the tested signed commands and perturbations. This evidence
does not establish hardware performance or stability outside
that envelope.

[Machine-readable release decision](../runs/stage8_1_release.uhYHORhB/decision.json) ·
[Complete evidence digests](../runs/stage8_1_release.uhYHORhB/evidence.sha256)

## Reproduction

Use the recorded Stage 8.1 source and the existing virtual environments.
The release record binds the frozen inputs and archived passing preflight.
The commands below write new files. The independent suite provided in
the report is already frozen.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=disable PYTHONNOUSERSITE=1
unset PYTHONPATH
repro=$(mktemp -d runs/stage8_1_repro.XXXXXXXX)
mkdir "$repro/diagnosis" "$repro/figures"
.venv-rl/bin/python -m docs.stage8_1.diagnose "$repro/diagnosis" \
  --plot "$repro/figures/diagnosis.svg"
.venv-rl/bin/python -m scripts.run_stage8_1 develop "$repro/development"
.venv-rl/bin/python -m docs.stage8_1.parity "$repro/development/selection.json" "$repro/parity.json"
scripts/test.sh tests/test_robot.py tests/test_collision_clearance.py tests/test_balance_readiness.py
scripts/test_rl.sh tests/test_stage4.py tests/test_stage5.py tests/test_stage6.py tests/test_stage7.py \
  tests/test_stage8.py tests/test_stage8_1.py
proof=runs/stage8_1_release.uhYHORhB/release.json
.venv-rl/bin/python -m scripts.run_stage8_1 regression "$repro/regression" --release "$proof"
.venv-rl/bin/python -m scripts.run_stage8_1 confirm "$repro/confirmation" --release "$proof"
.venv-rl/bin/python -m docs.stage8_1.report "$repro" "$repro/tables.md" --figures "$repro/figures"
sha256sum -c runs/stage8_1_release.uhYHORhB/evidence.sha256
```
