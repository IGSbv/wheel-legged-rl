# Milestone 2.3A Stage 8 — LQR reference-command tracking

Stage 7 is pinned at `f61df467cb1fdaa8705d2e82b9a9089d0edd7518`.
All 372 Stage 7 evidence digests passed before implementation. The
checkpoint includes Stage 7 source, tests, suite and report. Historical
models, replay data and unrelated working-tree changes were preserved.
[Stage 7 report](ppo_milestone_2_2c_stage7.md) ·
[Historical checksum verification](../runs/stage8_development.sOTya3x0/stage7_audit.log)

## Checkpoint plan

- [x] A. Confirm dynamics, implement the reference and test continuous commands.
- [x] B. Check stationary parity and physically validate low-speed forward travel.
- [x] C. Verify bounded travel, braking, holding and reverse travel.
- [x] D. Verify reversal, return and disturbed starts.
- [x] E. Freeze confirmation, run release tests, evaluate and review the evidence.

## Formulation before implementation

The historical experiment baseline is the symmetric `LQRPolicy`
adapter. It differs from the standalone posture and balance demo's per-wheel
spin damping. The unchanged simulation environment uses the existing
hip/knee trim feedforward and posture PD, a symmetric wheel action and
five 2 ms physics steps per 10 ms update. Wheel motors have gear 1 and
unit torque scaling, with the command and force ranges both ±8 N·m.

The first five observations are centered torso pitch θ in radians, pitch
rate in rad/s, signed torso X in metres, its world-X rate in m/s and mean
relative wheel spin ω in rad/s. Both wheel hinges are +Y and wheel radius
is 0.09 m. Six grounded rolling probes at ±0.05, ±0.10 and ±0.15 m/s
confirmed ω ≈ v/R and the sign of each wheel. A +0.5 N·m trim pulse
initially moved the torso in negative X by 2.81 mm/s over one controller
cycle and produced −0.0133° pitch. The −0.5 N·m pulse gave +2.78 mm/s
and +0.0134°. This coupled reaction explains why an instantaneous
acceleration sign cannot be inferred just from the wheel-spin sign.

The validated wheel law is
`39.25 θ + 0.28 θ̇ + 2.24 X + 26.16 v − 0.5 ω` N·m per wheel before
clipping. Tracking retains these gains, with
`(X, v, ω) → (X−x_ref, v−v_ref, ω−v_ref/R)`.
Pitch and pitch-rate references remain zero. Wheel-spin feedback regulates
deviation from rolling speed and would otherwise oppose steady travel.
The moving reference assumes near-planar, rolling contact and the same
nominal posture. This is a local kinematic shift of the existing feedback
law. Acceleration enters the reference trajectory and has no direct
torque feedforward. When the tracker is called without a reference it
passes the input directly to the historical stationary policy.

In 18 preliminary MuJoCo speed ramps, signed commands ±0.05, ±0.10 and
±0.15 m/s were crossed with reference accelerations 0.12, 0.24 and
0.48 m/s². All survived seven seconds. At 0.12 m/s² the worst peak
position error was 31.3 mm, pitch about 1.02°, minimum wheel load
39.23 N and per-wheel peak torque 0.174 N·m. The two faster ramps
increased pitch and velocity error, especially at 0.15 m/s. These
results support beginning with a 0.15 m/s speed cap and 0.12 m/s²
absolute reference acceleration. This is a tested task range. The
probes did not identify the maximum physical speed or acceleration.
[Sign and ramp probes](../runs/stage8_development.sOTya3x0/feasibility.json)

## Implementation and command semantics

The optional `LongitudinalReference` advances on integer controller ticks
at 100 Hz. Its constant-acceleration phases are sampled analytically,
including phases that end between ticks. Each change preserves reference
position and velocity. Acceleration is piecewise constant and bounded,
with step changes at phase boundaries. A signed speed command ramps to
its target and integrates it during cruise. An initial hold can be
placed at a designated global X. A zero-speed command brakes the current
reference into the fixed hold position
`x_hold = x_ref + v_ref × |v_ref| / (2 a_limit)`,
where all quantities are evaluated when the command is issued. The hold
target depends on the commanded state and stays fixed during braking
and settling. The measured X and speed are compared against it.

A position command builds a triangular or trapezoidal speed profile
under the same limits. When the reference is moving away or cannot stop
before the target, it first uses the bounded braking phase and then
plans the remaining displacement. An opposing speed command crosses
through zero as part of the same bounded ramp. The adapter shifts only
the established position, longitudinal velocity and wheel-spin inputs
before calling the existing clipped policy.

The Stage 8 runner uses the unchanged MuJoCo environment and the
historical contact and termination detection. It compares X against
the same-time reference while retaining global X separately. The old
100 mm stationary criterion remains in the unchanged grader and its
original callers. For tracking, the grader receives position error
and the declared tracking horizon in this separate evaluation path.
The trace saves time zero plus every controller boundary, the full
generalized states, both applied wheel forces, all actuator controls
and forces, and the substep pitch, load and contact evidence. Traces
are rejected if their saved reference differs from regeneration from
the declared commands, or if state, torque and timestamp fields
disagree. The independent reviewer reproduced corrupt traces that
passed the first implementation, verified the correction, and
reviewed stop semantics and signs.

[Reference generator and tracker](../controllers/reference_tracking.py) ·
[Runner and tracking metrics](../scripts/run_stage8.py) ·
[Parity verifier](stage8/parity.py) · [Regression tests](../tests/test_stage8.py)

## Stationary equivalence

The optional adapter's legacy mode was compared against a fresh
historical `LQRPolicy` call on every start in all four suites.
The current paths were exactly equal in initial qpos/qvel, every
cycle's complete generalized state, actuator commands and measured
forces, timing, reward, contact geometry and distance, substep-load
summaries, termination and strict verdicts. The verifier also compared
the available recorded historical trace fields directly, including
X, velocity, pitch, wheel effort and substep loads for Stages 5–7.
The historical 15-state record retained summaries, which matched
exactly, and live parity checked its complete trajectories.

| Historical suite | Starts | Compared cycles per path | Original and legacy-route successes |
|---|---:|---:|---:|
| Original selection | 15 | 7,500 | 15 |
| Stage 5 confirmation | 64 | 32,000 | 48 |
| Stage 6 recovery | 80 | 40,000 | 60 |
| Stage 7 confirmation | 80 | 40,000 | 58 |
| **Total** | **239** | **119,500** | **181** |

[Current parity proof](../runs/stage8_release.D9a6vYCr/parity.json)

## Progressive development

| Checkpoint | Profile | Peak X error (mm) | Velocity RMS error (mm/s) | Peak pitch (°) | Peak torque (N·m) |
|---|---|---:|---:|---:|---:|
| B | +0.05 m/s ramp and cruise | 11.7 | 6.2 | 0.90 | 0.115 |
| C | +0.15 m/s sustained | 31.3 | 11.1 | 1.02 | 0.174 |
| C | +0.13 m/s then brake | 27.7 | 11.3 | 1.02 | 0.163 |
| C | −0.12 m/s sustained | 25.4 | 9.9 | 1.01 | 0.158 |
| C | +0.10 m/s then hold | 25.0 | 9.2 | 1.02 | 0.147 |
| D | +0.15 to −0.15 m/s then stop | 63.3 | 14.3 | 1.02 | 0.176 |
| D | Reach 0.48 m and return to origin | 36.7 | 13.1 | 1.02 | 0.175 |
| D | 3° pitch while rolling | 15.7 | 8.9 | 3.00 | 2.879 |
| D | Opposing −0.047 m/s initial speed | 40.0 | 14.2 | 1.83 | 2.065 |

The first C trials missed a provisional five-second tight-position
settling target. Both stayed below 10 mm/s within 0.17–0.18 s of the
reference arriving at hold. The position bias took 5.88–6.51 s to
enter the 10 mm band and stay there. Measured overshoot was at most
27.4 mm and minimum load exceeded 39.22 N. The near-zero speed and
available actuator headroom point to slow longitudinal correction
after braking. The controller and ramp were retained. Before freezing
confirmation, the gate was split into a one-second speed criterion
and a 7.5-second tight-position criterion, with a separate final speed
limit. The early failure evidence was preserved. In D the actual
reversal reached the new signed threshold at 1.55 s, 0.21 s after
the reference. The final return error was −5.7 mm.

[First C trials](../runs/stage8_development.sOTya3x0/checkpoint_C/results.json) ·
[Reviewed B](../runs/stage8_release.D9a6vYCr/development_B/results.json) ·
[Reviewed C](../runs/stage8_release.D9a6vYCr/development_C/results.json) ·
[Reviewed D](../runs/stage8_release.D9a6vYCr/development_D/results.json)

## Frozen protocol and acceptance criteria

The ten independent profiles varied command speeds, switch times,
target positions and initial qpos/qvel from development. Each of the
ten starts is unique, grounded and validated for joint limits, wheel
loads, rolling slip and unwanted support before replay. Initial loads
were 39.30–42.63 N per wheel. The suite froze both the run schedules
and all numerical thresholds before replay.

| Frozen profile | Schedule |
|---|---|
| Designated hold | Hold X = 0.041 m |
| Gentle ramp | +0.055 m/s from 0.35 s |
| Forward cruise | +0.145 m/s |
| Brake to stop | +0.142 m/s, stop at 5.35 s |
| Negative cruise | −0.150 m/s from 0.15 s |
| Direction reversal | +0.147 m/s, −0.148 at 6.45 s, stop at 12.40 s |
| Travel stop hold | +0.102 m/s from 0.25 s, stop at 6.55 s |
| Return to origin | +0.465 m at 0.10 s, return to 0 m at 11.25 s |
| Moving pitch disturbance | −0.125 m/s from −2.8° and −0.034 m/s |
| Speed disturbance | −0.116 m/s from +0.041 m/s |

The predeclared 40 mm RMS and 90 mm peak position-error limits give
margin above the measured development maximums of 25.6 and 63.3 mm
while preserving a sub-100 mm tracking bound. Velocity RMS must stay
within 25 mm/s overall and 20 mm/s within each designated cruise window.
The five-degree transient pitch bound, 25 N minimum wheel load and
1% actuator saturation limit protect the tested contact and torque
margin. The established final-window ±1° pitch and 5% weight-per-wheel
load gates remain active, as do timing, survival and contact checks.

For stops and target approaches, the overshoot cap is 50 mm. Speed
must stay within 10 mm/s within 1.0 s of reference hold and end at
or below 5 mm/s. Position and speed must both remain within 10 mm
and 10 mm/s by 7.5 s after hold. Settlement is confirmed for at
least 0.50 s and must persist to the next command or the end. The
direction-reversal lag cap is 0.75 s from the reference crossing of
10 mm/s in the new direction. These thresholds describe a gentle
planar-motion task; the remaining position bias limits faster
repositioning.

| Provenance item | Digest |
|---|---|
| Stage 8 source SHA-1 | `24439469bbed229eb7f84aaee26535a9eda5a64f` |
| MuJoCo model SHA-1 | `d02d7cb752932885ad48cf8edb38c6b4ddd80252` |
| Confirmation bundle SHA-256 | `414f203ab5a4583372dc27937296da0fced39d692f0e11c1941ecf2c1cdbcd35` |

**Release gate GO.** On the corrected source, 71 physics tests and
192 RL tests passed, including 23 Stage 8 tests. The new coverage
tested integration across tick boundaries, stop-target generation,
reversal, moving observation signs, clipping, deterministic runs,
support, metadata pairing and corrupted trace rejection. The runner's
release proof required the current stationary parity, both regression
logs and all nine current development cases.

[Frozen cases and criteria](stage8/confirmation_v1.json) ·
[GO proof](../runs/stage8_release.D9a6vYCr/release.json) ·
[Physics tests](../runs/stage8_release.D9a6vYCr/physics.log) ·
[RL tests](../runs/stage8_release.D9a6vYCr/rl.log)

## Frozen confirmation results

| Profile | Result | Time (s) | X RMS / peak error (mm) | Velocity RMS error (mm/s) | Absolute global X (m) | Peak speed (m/s) | Pitch RMS / peak (°) | Applied torque RMS / peak (N·m) | Minimum L/R load (N) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [designated hold](../runs/stage8_release.D9a6vYCr/confirmation/designated_hold.json.gz) | PASS | 7.00 | 4.5 / 6.7 | 1.2 | 0.039 | 0.005 | 0.07 / 0.65 | 0.022 / 0.456 | 38.41 / 38.41 |
| [gentle ramp](../runs/stage8_release.D9a6vYCr/confirmation/gentle_ramp.json.gz) | PASS | 7.00 | 5.8 / 11.9 | 6.6 | 0.343 | 0.059 | 0.21 / 0.94 | 0.046 / 0.240 | 39.00 / 39.00 |
| [forward cruise](../runs/stage8_release.D9a6vYCr/confirmation/forward_cruise.json.gz) | PASS | 9.00 | 15.5 / 31.6 | 10.7 | 1.245 | 0.154 | 0.35 / 1.06 | 0.097 / 0.377 | 38.58 / 38.58 |
| [brake to stop](../runs/stage8_release.D9a6vYCr/confirmation/brake_to_stop.json.gz) | FAIL | 15.30 | 18.5 / 32.3 | 11.1 | 0.774 | 0.150 | 0.36 / 1.00 | 0.061 / 0.548 | 38.56 / 38.55 |
| [negative cruise](../runs/stage8_release.D9a6vYCr/confirmation/negative_cruise.json.gz) | PASS | 9.10 | 15.6 / 32.2 | 10.7 | 1.237 | 0.160 | 0.35 / 1.01 | 0.099 / 0.480 | 38.66 / 38.66 |
| [direction reversal](../runs/stage8_release.D9a6vYCr/confirmation/direction_reversal.json.gz) | PASS | 21.20 | 25.6 / 61.8 | 14.2 | 0.958 | 0.161 | 0.46 / 1.05 | 0.075 / 0.308 | 38.73 / 38.73 |
| [travel stop hold](../runs/stage8_release.D9a6vYCr/confirmation/travel_stop_hold.json.gz) | PASS | 16.50 | 14.0 / 26.9 | 9.1 | 0.699 | 0.109 | 0.29 / 1.03 | 0.051 / 0.617 | 38.51 / 38.51 |
| [return to origin](../runs/stage8_release.D9a6vYCr/confirmation/return_to_origin.json.gz) | PASS | 24.75 | 16.8 / 35.9 | 13.1 | 0.486 | 0.160 | 0.42 / 1.03 | 0.056 / 0.240 | 38.88 / 38.88 |
| [moving pitch disturbance](../runs/stage8_release.D9a6vYCr/confirmation/moving_pitch_disturbance.json.gz) | PASS | 10.00 | 10.7 / 19.8 | 8.8 | 1.190 | 0.132 | 0.32 / 2.80 | 0.124 / 2.619 | 34.78 / 34.78 |
| [speed disturbance](../runs/stage8_release.D9a6vYCr/confirmation/speed_disturbance.json.gz) | PASS | 10.50 | 17.9 / 37.1 | 12.8 | 1.200 | 0.125 | 0.40 / 1.68 | 0.104 / 1.838 | 37.01 / 37.01 |

Each profile links to its complete raw trace. Absolute global X is the maximum absolute position.
The X error is relative to the same-tick commanded position.

### Sustained speed

| Profile | Command (m/s) | Mean measured (m/s) | RMS error (mm/s) |
|---|---:|---:|---:|
| gentle ramp | +0.055 | +0.057 | 1.8 |
| forward cruise | +0.145 | +0.149 | 3.8 |
| negative cruise | -0.150 | -0.154 | 4.2 |
| direction reversal | -0.148 | -0.157 | 9.3 |
| moving pitch disturbance | -0.125 | -0.127 | 2.3 |
| speed disturbance | -0.116 | -0.119 | 3.3 |

### Stop, position approach and hold

| Profile | Hold target (m) | Hold begins (s) | Speed settles after hold (s) | Position and speed settle after hold (s) | Overshoot (mm) | Final X error (mm) | Final speed error (mm/s) | Peak braking (m/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| designated hold | 0.041 | 0.00 | 0.00 | 0.00 | 0.0 | -2.0 | 0.5 | — |
| brake to stop | 0.742 | 6.54 | 0.16 | 7.69 | 32.3 | 8.1 | 1.7 | 0.130 |
| direction reversal | 0.223 | 13.64 | 0.20 | 2.47 | 13.7 | -4.5 | 0.8 | 0.131 |
| travel stop hold | 0.672 | 7.40 | 0.18 | 6.39 | 26.9 | 5.6 | 1.4 | 0.130 |
| return to origin | 0.465 | 4.45 | 0.19 | 4.64 | 20.8 | 6.4 | 1.5 | 0.131 |
| return to origin | 0.000 | 15.60 | 0.19 | 5.25 | 19.5 | -5.5 | 0.9 | 0.131 |

Settling requires the signal to stay inside the band until the next command or the final sample.
The confirmed tail must last at least 0.50 s. Overshoot is measured along the commanded approach from
the command tick through the final sample of that segment.

### Direction reversal

| Profile | Command switch (s) | Measured velocity at switch (m/s) | Reference reversal arrival (s) | Actual reversal arrival (s) | Lag (s) |
|---|---:|---:|---:|---:|---:|
| direction reversal | 6.45 | 0.152 | 1.31 | 1.52 | 0.21 |

Reversal arrival is elapsed time after the switch until the new signed speed reaches 10 mm/s.
The raw traces preserve full generalized coordinates, measured actuator forces and contact flags.

### Trajectory plots

![Brake to stop position, velocity, pitch, torque and loads](stage8/brake_to_stop.svg)

![Direction reversal position, velocity, pitch, torque and loads](stage8/direction_reversal.svg)

![Return to origin position, velocity, pitch, torque and loads](stage8/return_to_origin.svg)

![Moving pitch disturbance position, velocity, pitch, torque and loads](stage8/moving_pitch_disturbance.svg)

Confirmation totals were 0 saturated controller cycles, 0 unloading cycles, 0 profiles with unintended ground contact and 0 early terminations.
All 10 machine-readable traces reconciled with their frozen state, schedule and recorded metrics.
[Full machine-readable metrics](../runs/stage8_release.D9a6vYCr/confirmation/results.json)


## Confirmation decision and failure diagnosis

**NO-GO.** Nine of ten scenarios met the frozen acceptance criteria.
All 13,035 controller cycles were valid. The independent reviewer
recomputed the verdicts and hold, reversal, motion and physical metrics
from the saved traces. The release-blocking outcome is confined to the
`brake_to_stop` position-settling criterion.

At the 5.35 s stop command, the reference computed a hold target of
0.74170 m. At 6.54 s the reference reached zero speed, with the robot
28.78 mm ahead of the target and still moving at +26.62 mm/s. The robot
entered the sustained speed band 0.16 s later, or 1.35 s after the stop
command. Its 32.28 mm overshoot was within the 50 mm limit. At the 7.50 s
position deadline the remaining error was +10.36 mm and speed was
−1.95 mm/s. The robot entered the joint band at 7.69 s after hold,
missing the deadline by 0.19 s. It finished 8.07 mm ahead of the
target at −1.69 mm/s.

At the deadline, pitch was +0.009°, applied torque was −0.011 N·m
per wheel and minimum left wheel load was 39.24 N. The measured
response was a slow position correction after braking, with substantial
actuator and contact margin. Neither unloading nor torque saturation
appeared in the failing trace.

The confirmation verified sustained forward and reverse travel,
direction reversal and a return ending 5.54 mm from the origin.
It covered commands from −0.150 to +0.147 m/s, with a +0.150 m/s
development cruise. The highest measured speed was 0.161 m/s.
Maximum absolute global X was 1.245 m, maximum longitudinal span
was 1.261 m and maximum cumulative travel was 1.741 m.
Maximum overall RMS X error was 25.6 mm, maximum peak X error
61.8 mm and maximum RMS speed error 14.2 mm/s.

Maximum body-pitch excursion was 2.8°, greatest applied wheel torque
2.619 N·m per wheel and the lowest substep wheel load 34.78 N. Minimum
torque headroom was 5.38 N·m. Reference acceleration was bounded by
0.12 m/s². Measured braking demand in movement-to-hold cases was
0.130–0.131 m/s². The 1.030 m/s² peak actual acceleration occurred
while correcting the initial pitch disturbance. These are measured
bounds for the tested profiles. They do not estimate the maximum
physical envelope or establish formal stability.

[Frozen confirmation decision](../runs/stage8_release.D9a6vYCr/decision.json) ·
[Artifact digests](../runs/stage8_release.D9a6vYCr/evidence.sha256)

## Reproduction

Use the Stage 8 source fingerprint above and the existing virtual
environments. These commands write fresh artifacts. The frozen
confirmation bundle and the archived GO proof bind the original
profiles, acceptance criteria and reviewed source. The confirmation
command returns status 1 when it reproduces the reported NO-GO.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=disable PYTHONNOUSERSITE=1
unset PYTHONPATH
repro=$(mktemp -d runs/stage8_repro.XXXXXXXX)
scripts/test.sh tests/test_robot.py tests/test_collision_clearance.py tests/test_balance_readiness.py
scripts/test_rl.sh tests/test_stage4.py tests/test_stage5.py tests/test_stage6.py tests/test_stage7.py tests/test_stage8.py
.venv-rl/bin/python -m docs.stage8.parity "$repro/parity.json"
for phase in B C D; do
  .venv-rl/bin/python -m scripts.run_stage8 develop "$repro/dev_$phase" --checkpoint "$phase"
done
.venv-rl/bin/python -m scripts.run_stage8 confirm "$repro/confirmation" \
  --release runs/stage8_release.D9a6vYCr/release.json
mkdir "$repro/figures"
.venv-rl/bin/python -m docs.stage8.report "$repro/confirmation" "$repro/tables.md" \
  --figures "$repro/figures"
sha256sum -c runs/stage8_release.D9a6vYCr/evidence.sha256
```

## Recommendation

**A. Improve classical reference tracking.** Prioritize the slow
position correction after a commanded stop. Carry forward the exact
stationary path and the frozen Stage 8 evidence when designing the
next verification protocol.
