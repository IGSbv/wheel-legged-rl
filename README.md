# WheelLegged-RL

Reinforcement-learning sandbox for an original two-wheel, two-leg robot.
This repository tracks the project from the physics model (Milestone 1)
through policy learning. **This commit contains Milestones 1 and 1.5.**
PPO training is deliberately NOT started yet — it will begin after
independent Codex review of Milestone 1.5 (balance readiness).

## Status

| milestone | status |
| --- | --- |
| 1. Physics model, headless demo, validation suite | ✅ complete |
| 1.5. Grounded keyframe, leg collision, balance controller, 40-test battery | ✅ complete |
| 2. Gym-style environment, observations/actions, rewards | ⏳ not started |
| 3. PPO training loop + domain randomisation | ⏳ not started |
| 4. Isaac Sim parity (optional) | ⏳ not started |

See [`docs/model_validation.md`](docs/model_validation.md) for Milestone 1
physics details, and [`docs/balance_readiness.md`](docs/balance_readiness.md)
for the Milestone 1.5 PASS/FAIL report and roll-controllability analysis.

## Robot at a glance

- Floating-base torso (0.30 × 0.20 × 0.12 m, 5.0 kg) with a 6-DoF freejoint.
- Symmetric two-leg articulation: hip pitch → upper leg (0.20 m) → knee
  pitch → lower leg (0.20 m) → wheel joint → wheel (r = 0.09 m).
- Six torque actuators total: hip pitch L/R (±40 N·m), knee pitch L/R
  (±40 N·m), wheel drive L/R (±8 N·m).
- Joint ranges: hip `[−1.0, +1.5]` rad, knee `[−0.2, +2.2]` rad, wheels free.
- Convention: X forward, Y lateral (positive = left), Z up. Radians throughout.
- MuJoCo 4.0.1, dt = 2 ms, `implicitfast` integrator, no viewer/GL required.
- All leg capsules, torso, and wheels collide with the floor. Self-contacts
  between joint-connected bodies are excluded (eight pairs, all justified).

The robot is intentionally passively unstable: wheel-legged locomotion is
the learning problem, so the base is a true freejoint and never anchored
to the world. Milestone 1.5 adds a classical balance controller that holds
upright at the analytic `balanced_ready` pose for 10 s and recovers from
±5° pitch perturbations.

## Repository layout

```
models/wheel_legged.xml              MJCF model (physics + visuals + keyframes)
controllers/balance_controller.py    Classical pitch + x + posture controller (100 Hz default)
scripts/run_demo.py                  Milestone 1 headless demo: passive drop + PD
scripts/balance_demo.py              Milestone 1.5 headless balance demo + 9 scenarios
scripts/test.sh                      Pytest wrapper isolating the project from ROS 2 env
tests/test_robot.py                  Milestone 1 model tests (15)
tests/test_balance_readiness.py      Milestone 1.5 tests (25): grounded reset, COM alignment,
                                     wheel normal forces, self-collision, saturation, slip,
                                     closed-loop 10 s, ±5° pitch/roll perturbations, repro
docs/model_validation.md             Milestone 1 physics docs
docs/balance_readiness.md            Milestone 1.5 PASS/FAIL report + mechanical recommendation
README.md                            This file
```

## System

| component | version |
| --- | --- |
| Host | Windows 11 |
| Dev shell | WSL2 Ubuntu 22.04 |
| Python | 3.13.18 (uv-managed venv at `.venv`) |
| MuJoCo | 4.0.1 |
| NumPy | 2.2.6 |
| pytest | 9.2.0 |

Hardware: AMD Ryzen 7 7840HS, NVIDIA RTX 4060 Laptop 8 GB, 16 GB RAM.

## Running the validation

The test wrapper `scripts/test.sh` resolves the repo root from its own path,
clears `PYTHONPATH` (to drop ROS 2 Humble's Python 3.10 site-packages, which
otherwise poisons pytest plugin discovery), forces `MUJOCO_GL=disable`, and
forwards all arguments to pytest. It preserves pytest's exit code.

From inside WSL:

```bash
# Run from anywhere - the wrapper finds its own repo root.
~/projects/wheel-legged-rl/scripts/test.sh -v
~/projects/wheel-legged-rl/scripts/test.sh -v -k balance        # args forwarded

# Milestone 1 headless demo (passive drop + PD joint tracking).
~/projects/wheel-legged-rl/.venv/bin/python ~/projects/wheel-legged-rl/scripts/run_demo.py

# Milestone 1.5 headless balance demo (9 scenarios, 10 s each).
~/projects/wheel-legged-rl/.venv/bin/python ~/projects/wheel-legged-rl/scripts/balance_demo.py
```

From Windows PowerShell:

```powershell
wsl.exe -d Ubuntu-22.04 -- bash -lc 'bash /home/sbv/projects/wheel-legged-rl/scripts/test.sh -v'
wsl.exe -d Ubuntu-22.04 -- bash -lc 'cd /home/sbv/projects/wheel-legged-rl && .venv/bin/python scripts/balance_demo.py'
```

### Why the wrapper?

If your interactive shell sources `/opt/ros/humble/setup.bash` (as a ROS 2
dev environment does), `PYTHONPATH` includes
`/opt/ros/humble/lib/python3.10/site-packages`. pytest walks every
directory on `sys.path` looking for entry-point plugins and will try to
load ROS's `launch_testing`, which transitively imports `yaml` from the
*system* Python 3.10 - and fails if system-level `python3-yaml` is not
installed. `scripts/test.sh` drops `PYTHONPATH` only for the pytest
process; it does not modify your shell, ROS 2 configuration, or anything
global.

Latest result: **40 / 40 pytest cases pass** (15 Milestone 1 + 25 Milestone 1.5).
Balance demo exits 0 across 9 scenarios with no NaN/Inf. Settled total normal
force across both wheels = 78.5 N = mg exactly. Hip/knee never saturate.

## Milestone 1.5 performance (10 s rollout, 100 Hz control)

| scenario | max pitch (°) | settled pitch (°) | max roll (°) | settled roll (°) |
| --- | --- | --- | --- | --- |
| upright hold           | 1.81 | 1.81 | 0.00 | 0.00 |
| pitch ±5° recovery     | ≤5.00 | ≤4.42 | 0.02 | 0.02 |
| roll ±5° (passive damp)| ≤2.63 | ≤2.63 | 5.00 | 0.02 |

**Limitation**: the 6-DoF architecture has no roll-axis actuator. Large roll
disturbances (≥10°) cannot be ACTIVELY recovered. Wheel-ground friction
damps small disturbances passively (<5°). See `docs/balance_readiness.md`
§6 for the mechanical recommendation (add hip-roll joints → 8-DoF).

## What's deliberately NOT here

- PPO (or any RL algorithm). Milestones 1 and 1.5 are physics + classical control only.
- Gym / Gymnasium environment wrapper.
- Reward functions.
- Domain randomisation.
- Isaac Sim / USD export.

These are planned for later milestones.

## License

Private project. Model is original and not derived from any proprietary design.
