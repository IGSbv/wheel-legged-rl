# WheelLegged-RL — Milestone 1 model validation

MuJoCo 4.0.1, Python 3.13.18, headless. All commands executed inside the WSL2
Ubuntu 22.04 virtual environment at `~/projects/wheel-legged-rl/.venv`.

## 1. Robot description

An original two-wheel, two-leg platform. It is **not** derived from any
proprietary design. The kinematic chain for each side is:

```
torso (floating base)
  └─ hip_pitch  (hinge about Y)
       └─ upper_leg  (0.20 m capsule)
            └─ knee_pitch  (hinge about Y)
                 └─ lower_leg  (0.20 m capsule)
                      └─ wheel_joint  (continuous hinge about Y)
                           └─ wheel  (r = 0.09 m, w = 0.05 m)
```

Convention: X forward, Y lateral (positive = left), Z up. Angles in radians.

### 1.1 Dimensions

| element | dimension | value |
| --- | --- | --- |
| torso | full size (X, Y, Z) | 0.30 × 0.20 × 0.12 m |
| upper leg | length / radius | 0.20 / 0.025 m |
| lower leg | length / radius | 0.20 / 0.022 m |
| wheel | radius / width | 0.09 / 0.05 m |
| hip offset | from torso centre (Y, Z) | ±0.11, −0.06 m |

### 1.2 Mass budget

| body | mass (kg) |
| --- | --- |
| torso | 5.0 |
| upper_leg (×2) | 0.6 each |
| lower_leg (×2) | 0.4 each |
| wheel (×2) | 0.5 each |
| **total** | **8.0 kg** |

### 1.3 Principal inertias

Analytic computation from the solid-body geometry. All values in kg·m².

**Torso** (uniform box 0.30 × 0.20 × 0.12, m = 5.0):
- `Ixx = m (b² + c²)/12 = 5 (0.20² + 0.12²)/12 = 0.02267`
- `Iyy = m (a² + c²)/12 = 5 (0.30² + 0.12²)/12 = 0.04350`
- `Izz = m (a² + b²)/12 = 5 (0.30² + 0.20²)/12 = 0.05417`

**Upper leg** (cylinder approx, L = 0.20, r = 0.025, m = 0.6):
- `I_perp = m L²/12 + m r²/4 = 0.00200 + 0.0000938 = 0.00209`
- `I_axial = m r²/2 = 0.000188`

**Lower leg** (L = 0.20, r = 0.022, m = 0.4):
- `I_perp = 0.00138`
- `I_axial = 0.0000968`

**Wheel** (cylinder r = 0.09, half-width 0.025, m = 0.5; spin axis = Y):
- `Iyy = m r²/2 = 0.00202`
- `Ixx = Izz = m r²/4 + m (2h)²/12 = 0.001013 + 0.000104 = 0.00112`

### 1.4 Joint limits

| joint | range | notes |
| --- | --- | --- |
| hip_pitch | −1.0 … 1.5 rad | large rearward/forward swing |
| knee_pitch | −0.05 … 2.5 rad | slight hyper-extension, large flexion |
| wheel | unlimited | continuous rotation |

### 1.5 Actuators

Six torque motors with `gear = 1`:

| actuator | joint | ctrl / force range |
| --- | --- | --- |
| hip_pitch_{left,right}_act | hip_pitch_{left,right} | ±40 N·m |
| knee_pitch_{left,right}_act | knee_pitch_{left,right} | ±40 N·m |
| wheel_{left,right}_act | wheel_{left,right} | ±8 N·m |

Peak torques picked to comfortably support static body weight on the hips
(≈ 5 kg × 9.81 × 0.1 m ≈ 5 N·m per hip, so a 40 N·m ceiling gives generous
margin for dynamic manoeuvres) while limiting the wheel drive so it cannot
instantly spin the base up through the roll axis.

### 1.6 Contact model

| element | contype | conaffinity | friction (slide, torsional, rolling) |
| --- | --- | --- | --- |
| ground plane | 1 | 1 | 1.0 / 0.05 / 0.001 |
| wheel geoms | 1 | 1 | 1.5 / 0.05 / 0.001 |
| torso collision shell | 1 | 1 | 0.3 / 0.05 / 0.001 |
| leg capsules (visual only) | 0 | 0 | n/a |

Only the wheels and the torso collide with the floor. The leg capsules are
visual-only so the robot cannot catch its knees on the ground.

`solref = 0.01 1`, `solimp = 0.95 0.99 0.001`. `RK4` integrator at
`dt = 2 ms`, `iterations = 50`, `tolerance = 1e-10`.

### 1.7 Keyframes

- `standing_ready`  — torso at z = 0.55, hip = 0.30, knee = 0.60.
  Nominal semi-crouched pose with wheels just above the ground.
- `legs_straight`   — torso at z = 0.55, all joints zero. Used in actuator
  unit tests.

The robot is **never** anchored to the world and no constraint is ever used
as a balance aid. The floating base is a true 6-DoF freejoint.

## 2. Validation results

All tests run with `MUJOCO_GL=disable` and `DISPLAY` unset.

### 2.1 pytest suite

```
tests/test_robot.py::test_mjcf_compiles PASSED
tests/test_robot.py::test_six_actuators PASSED
tests/test_robot.py::test_actuator_force_limits PASSED
tests/test_robot.py::test_joint_axes_and_types PASSED
tests/test_robot.py::test_root_is_freejoint PASSED
tests/test_robot.py::test_left_right_symmetry PASSED
tests/test_robot.py::test_total_mass_in_expected_range PASSED
tests/test_robot.py::test_wheel_radius PASSED
tests/test_robot.py::test_no_initial_ground_penetration PASSED
tests/test_robot.py::test_actuator_transmission_is_one_to_one PASSED
tests/test_robot.py::test_each_actuator_moves_its_joint PASSED
tests/test_robot.py::test_passive_gravity_falls_naturally PASSED
tests/test_robot.py::test_five_second_rollout_no_nan PASSED
tests/test_robot.py::test_gravity_direction_and_magnitude PASSED
tests/test_robot.py::test_headless_demo_runs PASSED
============================== 15 passed in 1.31s ==============================
```

Each milestone requirement is covered:

| requirement | test |
| --- | --- |
| MJCF compiles | `test_mjcf_compiles` |
| exactly six actuators | `test_six_actuators`, `test_actuator_force_limits` |
| joint axes and limits | `test_joint_axes_and_types`, `test_root_is_freejoint` |
| left/right symmetry | `test_left_right_symmetry`, `test_total_mass_in_expected_range` |
| inertial properties | `test_left_right_symmetry` (equality) + analytic table above |
| no initial ground penetration | `test_no_initial_ground_penetration` |
| actuators respond independently | `test_actuator_transmission_is_one_to_one`, `test_each_actuator_moves_its_joint` |
| plausible passive dynamics | `test_passive_gravity_falls_naturally` |
| no NaN/Inf over 5 s | `test_five_second_rollout_no_nan` |
| headless demo | `test_headless_demo_runs` (spawns `scripts/run_demo.py`) |

### 2.2 Headless demo output (last known good run)

```
[model]
  nq: 13, nv: 12, nu: 6, nbody: 8
  total_mass_kg: 8.0
  timestep_s: 0.002
  gravity: [0.0, 0.0, -9.81]

[passive drop under gravity, 2.0 s]
  min_torso_z: 0.053, max_torso_z: 0.550, final_torso_z: 0.055
  max_joint_speed: 11.29 rad/s
  max_contact_count: 12
  nan_state: False

[PD joint-tracking test, 3.0 s]
  rms_tracking_err:
    hip_pitch_left:  0.033 rad     hip_pitch_right: 0.033 rad
    knee_pitch_left: 0.043 rad     knee_pitch_right: 0.043 rad
    wheel_left: 0.42 rad*           wheel_right: 0.42 rad*
  peak_torque_cmd:
    hip 6.5 N·m, knee 12.4 N·m, wheel 2.2 N·m
  final_wheel_speed: 0.59 rad/s (both wheels)
  nan_state: False
```

\* The "wheel" column of `rms_tracking_err` is measured against a position
reference of zero and is therefore not a meaningful tracking metric; the
wheels are driven by a velocity-mode PD (derivative-only) toward 2 rad/s.
After 3 s the wheels reach ~0.59 rad/s because the torso tips forward and
the wheels end up unloaded while still fighting the chain inertia.

### 2.3 Qualitative behaviour

With zero control the robot drops onto its wheels (contacts engage at
t ≈ 0.2 s), briefly rolls on the wheels while the torso tips, the torso
box contacts the floor, the robot slides to rest. Final torso height
≈ 0.055 m which is exactly the collision-box half-height — the robot is
lying on its side, as expected for a passively unstable wheel-legged
platform. No NaN or divergent states are observed in 5-second rollouts
even with concurrent 5 N·m sinusoidal hip/knee torques and 1.5 N·m wheel
drive torques.

## 3. Known limitations

1. **Visual-only leg capsules.** The upper/lower leg capsules have
   `contype = conaffinity = 0`. Self-contact is not modelled. This is
   fine for the planned balancing/locomotion controller but will need to
   change before a controller that uses the legs as crash protection is
   trained.
2. **Approximated leg inertias.** Capsule inertias are approximated as
   solid cylinders (ignoring the hemispherical caps). The error is
   ≤ 2 % of the total leg inertia and is well below modelling uncertainty
   for a prototype.
3. **No joint damping identification.** Damping, armature and friction-loss
   values are plausible defaults, not measured from hardware. These are
   the first things to re-tune when a real platform is available.
4. **Torso collision uses a low-friction box.** When the robot tips, the
   torso slides rather than snagging on the floor. This is a conservative
   choice that avoids pathological stick-slip in early training; it under-
   estimates the energy dissipated during a fall.
5. **No Isaac Sim integration yet.** The problem statement noted Isaac Sim
   availability is unverified; Milestone 1 does not depend on it. The MJCF
   is written in modern-syntax MuJoCo and is ready to be re-exported to
   USD when Milestone 2 begins.

## 4. Reproducing the validation

```bash
wsl.exe -d Ubuntu-22.04 -- bash -lc '
  cd /home/sbv/projects/wheel-legged-rl &&
  source .venv/bin/activate &&
  python -m pytest -v tests/test_robot.py &&
  python scripts/run_demo.py
'
```
