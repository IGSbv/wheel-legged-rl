# WheelLegged-RL

Reinforcement-learning sandbox for an original two-wheel, two-leg robot.
This repository tracks the project from the physics model (Milestone 1)
through policy learning. **This commit contains Milestones 1, 1.5, and
1.6.** PPO training is deliberately NOT started yet — it will begin
after independent Codex review of Milestone 1.6.

## Status

| milestone | status |
| --- | --- |
| 1. Physics model, headless demo, validation suite | ✅ complete |
| 1.5. Grounded keyframe, leg collision, balance controller | ✅ complete |
| 1.6. True dynamic equilibrium, LQR controller, 71-test battery | ✅ complete |
| 2. Gym-style environment, observations/actions, rewards | ⏳ not started |
| 3. PPO training loop + domain randomisation | ⏳ not started |
| 4. Isaac Sim parity (optional) | ⏳ not started |

Docs:
- [`docs/model_validation.md`](docs/model_validation.md) — Milestone 1 physics
- [`docs/equilibrium_analysis.md`](docs/equilibrium_analysis.md) — Milestone 1.6 equilibrium derivation + LQR design
- [`docs/balance_readiness.md`](docs/balance_readiness.md) — Milestone 1.6 PASS/FAIL report

Git checkpoint tag: `milestone-1.5-baseline` (commit `9cc047d`).

## Robot at a glance

- Floating-base torso (0.30 × 0.20 × 0.12 m, 5.0 kg) with a 6-DoF freejoint.
- Symmetric two-leg articulation: hip pitch → upper leg (0.20 m) → knee
  pitch → lower leg (0.20 m) → wheel joint → wheel (r = 0.09 m).
- Six torque actuators total: hip pitch L/R (±40 N·m), knee pitch L/R
  (±40 N·m), wheel drive L/R (±8 N·m).
- Joint ranges: hip `[−1.0, +1.5]` rad, knee `[−0.2, +1.6]` rad (Milestone 1.6
  tightened from `[-0.2, +2.2]` to eliminate wheel-torso self-intersection).
- Convention: X forward, Y lateral (positive = left), Z up. Radians throughout.
- MuJoCo 4.0.1, dt = 2 ms, `implicitfast` integrator, no viewer/GL required.
- All leg capsules, torso, and wheels collide with the floor. Self-contacts
  between **joint-connected** bodies are excluded (six pairs); Milestone 1.6
  removed the two unjustified torso↔wheel excludes.

The robot is intentionally passively unstable: wheel-legged locomotion is
the learning problem, so the base is a true freejoint and never anchored
to the world. Milestone 1.6 includes a Newton-solved true dynamic
equilibrium (residuals O(1e-9) rad/s²) and an LQR pitch controller that
keeps settled pitch error within ±0.01° for ±5° disturbances, with 0%
wheel saturation after the initial transient.

## Repository layout

```
models/wheel_legged.xml              MJCF model (physics + visuals + keyframes)
controllers/balance_controller.py    LQR + feedforward pitch/posture controller (100 Hz default)
scripts/run_demo.py                  Milestone 1 headless demo: passive drop + PD
scripts/balance_demo.py              Milestone 1.6 balance demo: 9 scenarios, CSV logs
scripts/equilibrium_probe.py         Newton equilibrium solver + measurement probe (Milestone 1.6)
scripts/test.sh                      Pytest wrapper isolating the project from ROS 2 env
tests/test_robot.py                  Milestone 1 model tests (15)
tests/test_balance_readiness.py      Milestone 1.6 balance tests (43): equilibrium, perturbation
                                     recovery, slip, drift, saturation, passive-vs-control
tests/test_collision_clearance.py    Milestone 1.6 clearance tests (13): envelope sweep, excludes
docs/model_validation.md             Milestone 1 physics docs
docs/equilibrium_analysis.md         Milestone 1.6 equilibrium + LQR derivation
docs/balance_readiness.md            Milestone 1.6 PASS/FAIL report
runs/balance_demo/*.csv              Per-step CSV logs from the balance demo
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
| scipy | 1.18.1 (local venv only; used for LQR via `solve_continuous_are`) |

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

Latest result: **71 / 71 pytest cases pass** (15 model + 43 balance + 13 clearance).
Balance demo: **ALL SCENARIO TARGETS PASS** across 9 scenarios. Settled total
normal force = 78.48 N = mg exactly.

## Milestone 1.6 performance (10 s rollout, 100 Hz control)

| scenario | peak pitch | settled pitch | drift | min Fn per wheel | sat after 1 s |
| --- | --- | --- | --- | --- | --- |
| upright hold         | 0.03° | 0.01° |  4 mm | 39.24 N | 0.00% |
| pitch ±5° recovery   | 5.00° | 0.01° | 51 mm | 39.24 N | 0.00% |
| roll ±5° (passive)   | 5.00° | 0.01° |  4 mm | 39.24 N | 0.00% |

All targets (§8 of the Milestone 1.6 spec) met by a comfortable margin.

**Previously flagged limitation disproven**: Milestone 1.5 claimed the
6-DoF chain was roll-uncontrollable. Milestone 1.6 measured that
**differential knee torque is a strong roll input** (roll/yaw authority
ratio ≈ 1.88). In closed loop the passive wheel-ground friction already
handles ±5° roll perturbations, so the active roll loop stays off by
default; the gains are kept in `BalanceGains` for Milestone 2 dynamic
maneuvers. See `docs/balance_readiness.md` §1.6 for the measured
authority table.

## What's deliberately NOT here

- PPO (or any RL algorithm). Milestones 1 and 1.5 are physics + classical control only.
- Gym / Gymnasium environment wrapper.
- Reward functions.
- Domain randomisation.
- Isaac Sim / USD export.

These are planned for later milestones.

## License

Private project. Model is original and not derived from any proprietary design.
