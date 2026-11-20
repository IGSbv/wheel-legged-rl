# WheelLegged-RL — equilibrium analysis (Milestone 1.6)

## 1. Why Milestone 1.5's `balanced_ready` was not a dynamic equilibrium

Milestone 1.5 solved the COM-over-axle constraint analytically, giving
`q_hip = -0.5 rad, q_knee = +0.9187 rad, z_torso = 0.50815 m`. This is a
necessary but not sufficient condition for static equilibrium. Independent
Codex audit measured the residual accelerations at that pose with zero
actuator torque:

| dof | residual |
| --- | --- |
| `z_ddot`     | −4.48  m/s²  |
| `pitch_ddot` | −11.41 rad/s² |
| `knee_ddot`  | +44.03 rad/s² |

The knee collapse dominated and started the pitch cascade; the robot fell
backward even with COM over the axle. Two pieces are missing from
Milestone 1.5:

1. **Contact penetration mismatch.** With soft contacts (`solref = 0.01 1`),
   the normal force is a linear function of penetration. At 0.09 mm
   penetration MuJoCo produced ~50 N of support — but the robot weighs
   78.48 N. The 28.48 N deficit was being absorbed as `z_ddot`.
2. **No gravity feedforward on the bent knee.** The lower-leg + wheel
   together exert ~2.6 Nm of gravitational torque about the knee joint,
   driving knee flexion toward its upper limit; the PD loop has to work
   against this pull every cycle.

## 2. Milestone 1.6 solution: Newton trim on `(z_torso, τ_hip, τ_knee)`

The three unknowns are solved simultaneously to drive the three dominant
residuals to zero: `qacc[z], qacc[pitch], qacc[knee_L]`. Implementation is
in `scripts/equilibrium_probe.py`.

Residual function (per iteration):

```python
def residuals(z, tau_hip, tau_knee):
    reset to balanced_ready keyframe
    set qpos[2] = z                     # torso height
    set ctrl[hip_L/R]  = tau_hip        # symmetric by construction
    set ctrl[knee_L/R] = tau_knee
    set ctrl[wheel_L/R] = 0
    set qvel[:] = 0
    mj_forward
    return [qacc[2], qacc[4], qacc[knee_L]]
```

Numerical Jacobian via central finite differences (`eps=1e-4`); Newton step
with box projection into `(z∈[0.49,0.52], τ∈[-40,40])`.

### 2.1 Converged trim

| parameter | value |
| --- | --- |
| `z_torso`            | **0.508020032191973 m** |
| `τ_hip_FF`           | **−0.001332656511847 Nm** |
| `τ_knee_FF`          | **−2.633223492765318 Nm** |
| residual |qacc|      | 6.69 × 10⁻⁹ |
| wheel penetration    | 0.220 mm (both wheels) |
| normal force per wheel | 39.24 N (= mg/2 to 4 decimals) |

### 2.2 Full qacc at the trim

| dof | qacc with FF applied | qacc without FF (Milestone 1.5 state) |
| --- | --- | --- |
| x       | −9.5 × 10⁻⁴ m/s²    | −0.234 m/s² |
| y       | +2.3 × 10⁻⁴ m/s²    | +0.000 m/s² |
| z       | **−5.6 × 10⁻¹⁰ m/s²** | **−4.476 m/s²** |
| roll    | −5.1 × 10⁻⁴ rad/s²  | −0.001 rad/s² |
| pitch   | **−2.7 × 10⁻⁹ rad/s²**| **−11.410 rad/s²** |
| yaw     | −1.4 × 10⁻⁵ rad/s²  | +0.000 rad/s² |
| hip_L   | −3.1 × 10⁻³ rad/s²  | −9.334 rad/s² |
| knee_L  | **+6.1 × 10⁻⁹ rad/s²**| **+44.027 rad/s²** |
| wheel_L | +3.6 × 10⁻³ rad/s²  | −24.241 rad/s² |

The dominant dofs improved by **4–10 orders of magnitude**. The small
remaining residuals on the off-axis dofs (x, roll, hip, wheel) are
numerical, well inside MuJoCo's contact-solver noise floor, and settle to
zero under the balance controller.

### 2.3 Why `τ_hip_FF` is near zero

With COM aligned over the wheel axle in X, the gravitational moment about
the hip is zero at the trim pose. Numerical residual `−1.3 mNm` is the
contact-solver float-precision tail.

### 2.4 Why `τ_knee_FF` is −2.63 Nm

At `q_knee = +0.9187 rad`, the lower leg (0.4 kg) and wheel (0.5 kg)
hang at an offset below and slightly forward of the knee joint. Gravity's
moment about the knee hinge is non-zero, pulling the knee further
flexed. The feedforward torque pushes the knee extension direction with
exactly enough torque to cancel this moment. Sign: `τ_knee < 0` because
our MJCF convention has positive `q_knee` as flexion; counter-moment is
negative.

## 3. LQR pitch controller design

With the trim fixed, we linearise the plant and solve a standard
continuous-time LQR.

### 3.1 Reduced 4-state model

State `s = [x, pitch, x_dot, pitch_dot]`. Input `u` = common wheel torque
(both wheels equally). Posture (hip, knee) is assumed held perfectly at
nominal — a reasonable approximation given the LQR delivers <0.01 deg
pitch error.

Finite-difference derivative of `qacc` with respect to each of `(x,
pitch, x_dot, pitch_dot)` yields the A matrix; derivative w.r.t. `u` for
`(x_ddot, pitch_ddot)` gives B:

```
A = [[  0.00,    0.00,    1.00,     0.00 ],
     [  0.00,    0.00,    0.00,     1.00 ],
     [  0.00,    6.58,   10.40,    -3.34 ],
     [  0.00, -202.71,  343.91,  -125.05 ]]

B = [[ 0.00 ],
     [ 0.00 ],
     [-0.57 ],
     [-7.37 ]]
```

Open-loop eigenvalues:

| pole | interpretation |
| --- | --- |
| 0.0           | position integrator (undriven x) |
| −113.86       | fast damped mode (friction + armature) |
| −6.60         | stable damped mode |
| **+5.81**     | **inverted-pendulum mode (unstable)** |

### 3.2 LQR gain selection

```
Q = diag([5.0, 100.0, 0.5, 20.0])   # heavy penalty on pitch
R = [[1.0]]
```

Solving the continuous-time Algebraic Riccati Equation via
`scipy.linalg.solve_continuous_are`:

```
K = [-2.236, -39.246, -26.162, -0.277]
```

Translated into our controller's gain convention
(`τ_wheel = +kp_pitch*pitch + kd_pitch*pitch_dot + kp_x*x + kd_x*x_dot - kv_wheel*ω_wheel`):

| gain | value |
| --- | --- |
| `kp_pitch` | +39.25 Nm/rad |
| `kd_pitch` | +0.28 Nm/(rad/s) |
| `kp_x`     | +2.24 Nm/m |
| `kd_x`     | +26.16 Nm/(m/s) |
| `kv_wheel` | 0.5 Nm/(rad/s) |

### 3.3 Why `kd_pitch` is tiny

LQR puts most of the damping effort in the `x_dot` channel (`kd_x = 26.16`)
because pitch rate `pitch_dot` is already strongly coupled to body
acceleration through the pendulum dynamics. A large `kd_pitch` would
inject phase lead that destabilises the discrete-time loop at 100 Hz; the
LQR solution confirms experimentally that a small `kd_pitch` is correct.

The Milestone 1.5 hand-tuned gains (`kp_pitch=100, kd_pitch=12, kp_x=10,
kd_x=3`) were heuristic and did not reflect the plant eigenstructure.

## 4. Closed-loop performance

Measured over 10 s at 100 Hz, with the rotation-about-axle perturbation:

| initial pitch | peak \|pitch\| | settled \|pitch\| (last 5 s) | final x | min Fn per wheel (settled) | wheel saturation (after 1 s) |
| --- | --- | --- | --- | --- | --- |
| 0°  | 0.03° | 0.01° | +4 mm   | 39.24 N | 0.00% |
| +3° | 3.00° | 0.01° | +29 mm  | 39.24 N | 0.00% |
| −3° | 3.00° | 0.01° | +30 mm  | 39.24 N | 0.00% |
| +5° | 5.00° | 0.01° | +49 mm  | 39.24 N | 0.00% |
| −5° | 5.00° | 0.01° | +51 mm  | 39.24 N | 0.00% |

Highlights:
- **No overshoot** — peak |pitch| equals the initial perturbation.
- Settled pitch ≤ 0.01° — well inside the ±1° acceptance.
- Max X drift ≤ 51 mm (disturbed target was < 200 mm).
- Min per-wheel normal force 39.24 N = 50% of weight (target was ≥5%).
- Wheel saturation after 1 s is **0.00%** (Milestone 1.5 was ~55%).

Peak wheel torque applied: ≤ 2.1 Nm (out of ±8 Nm ceiling).

## 5. Reproducibility

```bash
# Equilibrium probe (JSON output)
.venv/bin/python scripts/equilibrium_probe.py
.venv/bin/python scripts/equilibrium_probe.py --json

# Full balance demo across 9 scenarios + CSV logs
.venv/bin/python scripts/balance_demo.py

# Regression suite
bash scripts/test.sh -v
```
