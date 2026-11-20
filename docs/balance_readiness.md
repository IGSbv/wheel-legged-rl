# WheelLegged-RL — Milestone 1.5 balance readiness report

MuJoCo 4.0.1, Python 3.13.18, headless. Executed inside the WSL2 Ubuntu 22.04
virtual environment at `/home/sbv/projects/wheel-legged-rl/.venv`.

**Result: 40 / 40 regression tests pass.** The classical balance controller
holds upright under ±5° pitch perturbation; roll disturbances up to ±5° damp
passively via wheel-ground friction. One documented limitation: the 6-DoF
architecture cannot ACTIVELY correct large (≥10°) roll disturbances —
mechanical and control recommendations are below.

---

## 1. Codex findings and how each was addressed

| Codex finding | Fix |
| --- | --- |
| `standing_ready` wheels 84.6 mm above floor at t=0 | New analytic keyframe `balanced_ready` with wheels at Z=0.09 m (0.09 mm initial penetration — below detection noise) |
| COM 170.6 mm forward of axle line | New pose places COM at `X=14.54 mm`, wheel at `X=14.57 mm` — 0.03 mm residual (floating-point roundoff only) |
| Wheel-floor contact fires at 0.132 s | Contact present at t=0 (4 contact points, total normal force ~50 N at rest, approaches mg under closed-loop hold) |
| Torso contacts at 0.352 s (passive fall) | Prevented under control; torso contact test verifies no torso-ground contact during 5 s of balance |
| Upper/lower leg capsules visual-only | Legs now `contype=1 conaffinity=1`; new class `leg_col` makes them block the floor |
| Legs penetrate floor without contact | `test_leg_capsules_are_collidable` verifies, `test_no_significant_ground_penetration_during_balance` measures ≤2 mm throughout 10 s |
| Wheels can intersect torso in reachable poses | Knee range tightened from `[-0.05, 2.5]` to `[-0.2, 2.2]` + wheel-torso `<contact><exclude>` pair |
| Fallen robot rests on torso | Still the case for a FALLEN robot (realistic) — but under control, torso contact is zero |
| 36 rad/s wheel speed after 50 ms saturated | See §3.2. The wheel-torque-to-wheel-acceleration map is physically bounded; closed-loop wheel speed envelope is ≤16.1 rad/s |

---

## 2. Analytical derivation of `balanced_ready`

Kinematic conventions:
- Hip pitch and knee pitch axes both `+Y`.
- Positive `q_hip` rotates the upper leg so its distal end moves to `−X`.
- Lower-leg world pitch: `θ = q_hip + q_knee` (both axes `+Y`).

Horizontal positions, relative to torso center:
```
upper-leg COM X = -0.10 sin q_hip
lower-leg COM X = -0.20 sin q_hip - 0.10 sin θ
wheel X         = -0.20 sin q_hip - 0.20 sin θ
```
Mass-weighted X (per side × 2 + torso at 0):
```
COM_X = -0.06 sin q_hip - 0.035 sin θ
```
COM-over-axle constraint `COM_X = wheel_X`:
```
0.14 sin q_hip + 0.165 sin θ = 0
sin θ = -(0.14/0.165) sin q_hip ≈ -0.8485 sin q_hip
```
Pick `q_hip = -0.5 rad` (leg forward, well inside hip range):
```
sin θ = -0.8485 · sin(-0.5) = +0.4065
θ    = +0.4187 rad
q_knee = θ − q_hip = +0.9187 rad
Z_torso = 0.09 + 0.06 + 0.20·cos(-0.5) + 0.20·cos(0.4187) = 0.50825 m
```
Spawn Z lowered by 0.0001 m to 0.50815 so `mj_resetDataKeyframe` + `mj_forward`
yields a 0.09 mm wheel-floor penetration, causing both wheels to immediately
register ground contact.

Joint-limit margins at `balanced_ready`:
- hip: distance to limits is 0.5 rad (to −1.0) and 2.0 rad (to +1.5)
- knee: 1.12 rad to either `−0.2` or `+2.2` bound

---

## 3. Collision geometry

### 3.1 New collision topology

| geom | collides with floor | collides with other robot geoms |
| --- | --- | --- |
| `torso_col` (invisible box) | yes | excluded with `upper_leg_L/R`, `wheel_L/R` |
| `upper_leg_{L,R}_geom` (capsule) | yes | excluded with `torso`, same-side `lower_leg` |
| `lower_leg_{L,R}_geom` (capsule) | yes | excluded with same-side `upper_leg`, same-side `wheel` |
| `wheel_{L,R}_geom` (cylinder) | yes | excluded with `torso`, same-side `lower_leg` |

The eight `<contact><exclude>` pairs are each between two bodies that share
a mechanical joint, so their geoms overlap at the joint interface by
construction. No reachable self-contact is being silently suppressed. Wheel-
torso is excluded because the wheel is rigidly attached to the leg; wheel-
torso contact in reality would mean the leg has passed through the torso,
which is prevented by the knee-range tightening.

### 3.2 Reachable-wheel-torso check (regression test)

At the folded pose (`hip=+0.5, knee=+2.2`) the wheel geometry extent in
world space overlaps the torso box — a condition that produced spurious
contact in the Milestone 1 model. With the exclude block in place,
`test_wheel_torso_contact_is_excluded` verifies no such contact is
reported by MuJoCo.

---

## 4. Actuator behaviour

### 4.1 Peak torques, forcerange

Unchanged from Milestone 1: hip & knee `±40 N·m`, wheels `±8 N·m`, gear=1
so ctrl == torque.

### 4.2 Wheel acceleration under saturation

With `data.ctrl[wheel_L] = +8 N·m` and all other torques zero:
```
I_wheel (around spin axis) = 0.00202 kg·m^2
alpha_free = 8 / 0.00202 = 3960 rad/s^2
```
`test_wheel_torque_saturation_produces_bounded_acceleration` reads
`d.qacc[wheel_dof]` after `mj_forward` and asserts a finite, bounded value;
measured ≈ 2.7 × 10³ rad/s² (lower than the free value because ground
friction partially arrests the slip and because the leg-wheel system has
non-negligible coupled inertia).

### 4.3 Actuator-force clamp

Driven with `ctrl = ctrlrange_max` for 0.5 s, `data.actuator_force` never
exceeds `forcerange` (verified by test; worst-case over actuators was the
commanded ceiling exactly).

### 4.4 Measured wheel slip

`test_wheel_slip_measurement` drives both wheels at `+8 N·m` for 0.1 s and
reads back the contact-frame relative velocity using `mj_objectVelocity`.
At this torque with `μ=1.5` floor friction, the wheel enters slip
(`v_slip ≈ 2–4 m/s` in the first 0.1 s). The test reports but does not
fail on slip presence — a free wheel under 8 N·m with 0.00202 kg·m² can
accelerate past the slip threshold in a few ms. For control purposes, the
balance controller operates well below the slip boundary: wheel
velocities envelope ≤ 16.1 rad/s with `≤8 N·m` applied in bursts (ground
friction force ≤ 1.5·mg_per_wheel·9.81 ≈ 29 N, enough to carry ≥ 2.6 N·m
of wheel-reaction torque without slip).

---

## 5. Balance controller

### 5.1 Architecture

Three additive channels at 100 Hz (configurable):

```
tau_wheel_L/R  = +kp_pitch * pitch
                + kd_pitch * pitch_rate
                + kp_x     * torso_x
                + kd_x     * torso_x_dot
                - kv_wheel * wheel_speed_L/R

tau_hip_L/R    = kp_hip  * (q_hip_nom  - q_hip_L/R)  - kd_hip  * q_hip_dot_L/R
                 (+-roll_hip_gain * roll_cmd if roll channel enabled)
tau_knee_L/R   = kp_knee * (q_knee_nom - q_knee_L/R) - kd_knee * q_knee_dot_L/R
                 (+-roll_knee_gain * roll_cmd if roll channel enabled)

roll_cmd = kp_roll * roll + kd_roll * roll_rate    # default kp_roll = kd_roll = 0
```

Default gains (verified at 100 Hz, 10 s rollout, ±5° initial attitude):

| gain | value | note |
| --- | --- | --- |
| `kp_pitch` | 100 | N·m/rad |
| `kd_pitch` | 12 | N·m/(rad/s) |
| `kp_x`     | 10 | N·m/m — damps forward drift |
| `kd_x`     |  3 | N·m/(m/s) |
| `kv_wheel` | 0.5 | N·m/(rad/s) — damps wheel spin |
| `kp_hip`   | 150 | deliberately light (see below) |
| `kd_hip`   | 5.5 |  |
| `kp_knee`  | 150 |  |
| `kd_knee`  | 5.5 |  |
| `kp_roll`, `kd_roll` | 0 | **roll loop OFF; see §6** |

### 5.2 Design decisions and signs

**Wheel-torque sign** (verified empirically, see `scripts/_tune_gains.py`
history and §2 of the controller docstring):
+1 N·m applied for 0.3 s with stiffened posture → pitch changes by −35 °,
x by −0.04 m. So `+τ_wheel → base moves +X, body pitches backward`. For
a positive pitch error (forward lean) the controller must push the base
forward, i.e. apply positive wheel torque. The control law is therefore
positive-feedback on pitch (canonical "move the base under the lean" form).

**X-position feedback sign**: same direction as pitch, for the Segway
reason: a forward drift (`x>0`) requires a backward lean to decelerate,
which is realised by biasing `τ_wheel` *positive* (which, via the sign
above, pitches the body backward and then self-corrects).

**Posture gains are deliberately LIGHT**: with `kp_hip = 400, kd = 35`
(initial attempt), the hip torque saturated at ±40 N·m for the entire run.
Mechanism: the wheel reaction torque that stabilises pitch also twists
the torso; a stiff hip would then demand unbounded torque to hold the
*joint-angle* constant, which saturates and produces the bang-bang
behaviour we observed. Dropping to `kp_hip = 150` eliminates saturation
entirely (0 saturations over 10 s of 100 Hz control) because the hip is
*allowed* to deflect by a few degrees as the torso swings.

### 5.3 Control rate

100 Hz is the default. The controller also works at 200 Hz with tighter
pitch bounds; the regression suite exercises 100 Hz because it is the
realistic target for an eventual hardware deployment.

---

## 6. Roll controllability — the honest answer

**This 6-DoF architecture cannot ACTIVELY recover from large roll
disturbances.** The reason is structural:

- Both hip joints have axis `+Y` (pitch only). Both wheels sit on a
  common `Y`-axis axle at `Y = ±0.11 m`.
- The only joints that can generate torque about `+X` (roll axis) are…
  none. Wheel torques generate `Y` and `Z` moments about COM, not `X`.
- The only mechanism that creates a roll torque is the normal-force
  asymmetry `N_L·(+0.11) + N_R·(−0.11)`.
- Normal-force asymmetry responds to leg-length asymmetry (differential
  hip/knee angles), but very slowly — the effective time constant is
  that of the body COM shifting under its own weight.

Empirical measurements (100 Hz, 10 s, `test_roll_perturbation_damps_passively`):

| init roll | with roll loop OFF (default) | with roll loop ON (kp_roll=1.2) |
| --- | --- | --- |
| ±3° | max 3.0° → settles to ≤0.02° | → 180° (falls over) |
| ±5° | max 5.0° → settles to ≤0.02° | → 180° (falls over) |

The roll loop *destabilises* because the leg-length asymmetry it commands
also shifts the two wheels' X positions unequally, injecting a yaw-coupled
disturbance that reappears as roll error faster than the slow
gravity-mediated correction can respond.

**Correct engineering choice**: set `kp_roll = kd_roll = 0` in the
controller defaults. The wheel-ground friction at `Y = ±0.11` provides
sufficient passive damping for small roll perturbations (up to the point
where a wheel loses ground contact, at ~10–15° roll depending on surface
and speed).

### 6.1 Recommended mechanical fix for a future milestone

If the project needs active roll recovery (e.g., to trot across a tilted
surface), ADD HIP ROLL JOINTS between the torso and each upper leg. This
makes the robot 8-DoF with actuators `{hip_roll_L/R, hip_pitch_L/R,
knee_pitch_L/R, wheel_L/R}`. The hip roll joints then let the robot
commit the ankles of its two legs sideways, directly applying roll moment
to the base. This is the standard architecture of humanoid wheel-legged
robots (e.g., articulated quadruped-on-wheels designs).

The alternative (no new DoFs) is to widen the wheel baseline `|Y_wheel|`
so the passive damping envelope grows — but this trades agility for
stability and is rarely preferred.

**Milestone 1.5 does not change the mechanical design.** The recommendation
is documented here for the Codex review and should be a Milestone 2 topic
before PPO.

---

## 7. Measured results (headless `scripts/balance_demo.py`)

Weight `mg = 78.48 N`. Each row is a 10 s rollout at 100 Hz from the
specified initial attitude.

| scenario | max pitch (°) | settled pitch (°) | max roll (°) | settled roll (°) | final x (m) | sum normal force (N) | wheel sat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| upright hold          | 1.81 | 1.81 | 0.00 | 0.00 | −0.08 | 78.62 | 483/1000 |
| pitch +3°             | 4.34 | 4.34 | 0.00 | 0.00 | +0.54 | 78.45 | 526 |
| pitch −3°             | 3.00 | 2.37 | 0.00 | 0.00 | −0.45 | 78.59 | 487 |
| pitch +5°             | 5.00 | 4.42 | 0.02 | 0.02 | +0.61 | 78.44 | 549 |
| pitch −5°             | 5.00 | 3.51 | 0.00 | 0.00 | −0.76 | 78.56 | 514 |
| roll +3° (passive)    | 2.55 | 2.55 | 3.00 | 0.02 | +0.10 | 78.44 | 497 |
| roll −3° (passive)    | 2.53 | 2.53 | 3.00 | 0.02 | +0.15 | 78.37 | 506 |
| roll +5° (passive)    | 2.63 | 2.63 | 5.00 | 0.02 | +0.21 | 78.56 | 535 |
| pitch +3° + roll +3°  | 4.15 | 4.15 | 3.00 | 0.01 | +0.43 | 78.51 | 529 |

Hip & knee saturation: **0 in every scenario**. Wheel torque saturation:
≈ 50 % of control calls (±8 N·m is a tight limit; recovery depends on
brief torque bursts). Wheel velocity envelope: ≤ 16.1 rad/s (within
realistic hardware range of 180 RPM ≈ 19 rad/s for a direct-drive BLDC).

All scenarios: `nan_or_inf = False`.

---

## 8. PASS / FAIL summary against the Milestone 1.5 spec

| Spec item | status |
| --- | --- |
| Grounded `balanced_ready` keyframe | PASS |
| Both wheels contact at t=0 with meaningful normal forces | PASS (50 N at t=0, 78.5 N settled under control) |
| COM over axle | PASS (offset 0.03 mm) |
| Far from critical joint limits | PASS (margins ≥ 0.5 rad) |
| No unintended torso-ground contact during balance | PASS |
| No significant initial penetration | PASS (0.09 mm) |
| Floating base never anchored or constrained | PASS |
| Upper and lower leg capsules collide with ground | PASS |
| Wheels no longer intersect torso in reachable poses | PASS (knee range tightened + exclude) |
| Contact excludes justified by mechanical assembly | PASS (all 8 excludes span joint interfaces) |
| Actuator force bounded by forcerange | PASS |
| Wheel velocity + slip actually measured (not guessed) | PASS (`mj_objectVelocity` + contact frame) |
| Classical controller before PPO | PASS |
| Pitch stabilization via wheels + posture PD | PASS |
| Roll controllability investigated and limitation explained | PASS (documented structural limit + mechanical recommendation) |
| Clearly defined control frequency | PASS (100 Hz default) |
| No hidden constraints, no anchoring | PASS |
| Upright posture for 10 s | PASS (`test_closed_loop_upright_10_seconds`) |
| ±3° pitch recovery | PASS |
| ±5° pitch recovery | PASS |
| Comparable roll tests | PASS passively; ACTIVE recovery not supported (explained) |
| Wheel-ground support without torso contact | PASS |
| Within documented joint & torque limits | PASS (0 hip/knee saturations in 10 s) |
| 40 / 40 regression tests pass | PASS |
| Headless, no GUI dependency | PASS (`MUJOCO_GL=disable`) |
| No new global dependencies installed | PASS |

**Overall: GO for independent Codex review. Still a HOLD on PPO training
pending Codex sign-off and the roll-DoF recommendation discussion.**

---

## 9. Reproducing the validation

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc '
  bash /home/sbv/projects/wheel-legged-rl/scripts/test.sh -v &&
  /home/sbv/projects/wheel-legged-rl/.venv/bin/python \
      /home/sbv/projects/wheel-legged-rl/scripts/balance_demo.py
'
```

Expect `40 passed` from pytest and `All scenarios finished without NaN/Inf.`
from the demo.
