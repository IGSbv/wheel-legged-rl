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
| 2.1. First PPO pilot (planar pitch, 50 k steps, 20 env tests) | ✅ complete |
| 2.2A. Pipeline correction + experimental readiness (111 tests, env v2) | ✅ complete |
| 2.2A.1. Experimental integrity release gates (140 tests) | ✅ complete |
| 2.2A.2. End-to-end release integration (169 tests, real training→selection→reload) | ✅ complete |
| 2.2A.3. Final release-path corrections (188 tests, executable runner) | ✅ complete |
| 2.2A.4. Production release hardening (202 tests, portable best, Stage 1 guard) | ✅ complete |
| 2.2B Stage 1. 12-job 50 k ablation (4 arms × 3 seeds × 50 000 steps) | ✅ complete |
| 2.2B Stage 2. 150 k follow-up on promising arms | ⏳ not started |
| 3. Full locomotion / disturbance curriculum | ⏳ not started |
| 4. Isaac Sim parity (optional) | ⏳ not started |

Docs:
- [`docs/model_validation.md`](docs/model_validation.md) — Milestone 1 physics
- [`docs/equilibrium_analysis.md`](docs/equilibrium_analysis.md) — Milestone 1.6 equilibrium derivation + LQR design
- [`docs/balance_readiness.md`](docs/balance_readiness.md) — Milestone 1.6 PASS/FAIL report
- [`docs/ppo_milestone_2_1.md`](docs/ppo_milestone_2_1.md) — Milestone 2.1 first PPO pilot vs LQR
- [`docs/ppo_milestone_2_2a.md`](docs/ppo_milestone_2_2a.md) — Milestone 2.2A pipeline-correction report
- [`docs/ppo_milestone_2_2a_1.md`](docs/ppo_milestone_2_2a_1.md) — Milestone 2.2A.1 experimental-integrity release gates
- [`docs/ppo_milestone_2_2a_2.md`](docs/ppo_milestone_2_2a_2.md) — Milestone 2.2A.2 end-to-end integration
- [`docs/ppo_milestone_2_2a_3.md`](docs/ppo_milestone_2_2a_3.md) — Milestone 2.2A.3 final release-path corrections
- [`docs/ppo_milestone_2_2a_4.md`](docs/ppo_milestone_2_2a_4.md) — Milestone 2.2A.4 production release hardening
- [`docs/ppo_milestone_2_2b_stage1.md`](docs/ppo_milestone_2_2b_stage1.md) — Milestone 2.2B Stage 1 results (12-job PPO ablation)

Git tags: `milestone-1.5-baseline` (9cc047d), `milestone-1.6-baseline` (60742a4), `milestone-2.1-baseline` (af4d76c), `milestone-2.2a-baseline` (a93e553), `milestone-2.2a.1-baseline` (85b00fc), `milestone-2.2a.2-baseline` (b4fca14), `milestone-2.2a.3-baseline` (3cb9236), `milestone-2.2a.4-baseline` (fe29340).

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
controllers/balance_controller.py    LQR + feedforward pitch/posture controller (100 Hz)
rl/envs/wheel_legged_balance.py      Gymnasium env (v1 legacy / v2 corrected)
rl/policies/lqr_policy.py            LQR baseline wrapped as an SB3-style policy
rl/rewards.py                        Weighted reward (original + revised variants)
rl/normalization.py                  Fixed-engineering observation scaling
rl/success_criteria.py               STRICT physical grader + VALID/INVALID verdict + sim-time cross-check
rl/heldout_suite.py                  Versioned 15-state v2 + 5-state v1 legacy adapter
rl/heldout_rollout.py                Shared helper to record full EpisodeTrace (raises RolloutDataCorruptError)
rl/checkpoint_selection.py           Reward-invariant physical ranking (demotes non-finite metrics)
rl/checkpoint_metadata.py            Per-checkpoint metadata + pairing enforcement
rl/manifest.py                       Run manifest + status machine
rl/provenance.py                     Git SHA + dirty flag + source hash + MJCF hash
rl/run_experiment.py                 Executable experiment runner (--dry-run, --run-arm, --run-stage)
rl/train_ppo.py                      POST-UPDATE loop, portable best, authoritative metadata
rl/evaluate.py                       Metadata-authoritative evaluator with --counterfactual escape
rl/configs/ppo_balance.yaml          Default PPO + env + reward configuration
rl/configs/experiments_2_2b.yaml     Single-factor 2.2B experiment matrix (4 arms × 3 seeds × 3 budgets)
scripts/run_demo.py                  Milestone 1 headless demo: passive drop + PD
scripts/balance_demo.py              Milestone 1.6 balance demo: 9 scenarios, CSV logs
scripts/equilibrium_probe.py         Newton equilibrium solver + measurement probe
scripts/benchmark_rl.py              RL env throughput benchmark
scripts/test.sh                      Pytest wrapper for the main .venv
scripts/test_rl.sh                   Pytest wrapper for the .venv-rl
tests/test_robot.py                  Milestone 1 model tests (15)
tests/test_balance_readiness.py      Milestone 1.6 balance tests (43)
tests/test_collision_clearance.py    Milestone 1.6 clearance tests (13)
tests/test_rl_environment.py         Milestone 2.1 RL-env tests (20)
tests/test_rl_milestone_2_2a.py      Milestone 2.2A regression tests (20)
tests/test_rl_milestone_2_2a_1.py    Milestone 2.2A.1 release-gate tests (29)
tests/test_rl_milestone_2_2a_2.py    Milestone 2.2A.2 end-to-end + regression (29)
tests/test_rl_milestone_2_2a_3.py    Milestone 2.2A.3 final release-path (19)
tests/test_rl_milestone_2_2a_4.py    Milestone 2.2A.4 production hardening (14)
docs/model_validation.md             Milestone 1 physics docs
docs/equilibrium_analysis.md         Milestone 1.6 equilibrium + LQR derivation
docs/balance_readiness.md            Milestone 1.6 PASS/FAIL report
docs/ppo_milestone_2_1.md            Milestone 2.1 PPO pilot + LQR comparison report
docs/ppo_milestone_2_2a.md           Milestone 2.2A correction report + 2.2B plan
docs/ppo_milestone_2_2a_1.md         Milestone 2.2A.1 release-gate report
docs/ppo_milestone_2_2a_2.md         Milestone 2.2A.2 end-to-end integration report
docs/ppo_milestone_2_2a_3.md         Milestone 2.2A.3 final release-path report
docs/ppo_milestone_2_2a_4.md         Milestone 2.2A.4 production hardening report
docs/ppo_milestone_2_2b_stage1.md    Milestone 2.2B Stage 1 results + ablation verdicts
runs/balance_demo/*.csv              Per-step CSV logs from the balance demo
runs/pilot_*/                        PPO training artifacts (gitignored)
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

**Stage 1 executed (Milestone 2.2B)**: 12 jobs (4 arms × 3 seeds × 50 000
requested) completed in 23.4 min wall, 638 976 total transitions,
156 total optimizer updates, no infrastructure failure. LQR reference
on the fixed 15-state suite: 100 % pass, 62 mm peak x, 0.008 ° RMS
pitch. Best Stage 1 PPO checkpoint
(`normalized_obs_only_s44`, post_update_00012): 60 % pass, 132 mm peak
x, 0.136 ° RMS pitch. Verdict: `normalized_obs_only` is PROMISING for
Stage 2; `bounded_terminal_only` and `control_original` are
INCONCLUSIVE at 50 k; `reduced_exploration_only` is NOT PROMISING at
this budget. See `docs/ppo_milestone_2_2b_stage1.md`. (Prior release
history below.) Milestone 2.2A.4
closed the final four production release defects: all-invalid training now
sets manifest FAILED and exits nonzero (preserving diagnostics and
preventing a fake best artifact); `--run-stage 1 --stage all` is rejected
pre-dispatch; portable best bundles use relative `vec_normalize_path`
in metadata so the entire directory can be relocated; and runner
artifact directories are UUID-suffixed with `mkdir(exist_ok=False)` to
prevent log collisions. **GO for Stage 1**. See
`docs/ppo_milestone_2_2a_4.md`. (Milestone 2.2A.3 history below.) Milestone 2.2A.3
closes the last release-path defects: the strict physical grader now
distinguishes `VALID_SUCCESS` / `VALID_FAILURE` / `INVALID_EVIDENCE`,
cross-checks MuJoCo `data.time` against the trace's claimed duration,
and raises `RolloutDataCorruptError` instead of a silent `KeyError`
when info fields are missing. Checkpoint metadata is authoritative for
evaluation configuration; the public evaluator raises
`FaithfulReplayViolation` on any CLI/YAML conflict, with an explicit
`--counterfactual` escape hatch for cross-reward research. `best/` is
self-contained: metadata is rewritten to local paths and SHA-1s are
recomputed, so deleting the source checkpoint does not break reload.
The experiment runner's `--run-arm/--run-seed/--run-budget` and
`--run-stage 1` modes execute jobs with explicit `--total-timesteps`
forwarding; the trainer never relies on `--pilot`'s 50 k default.
Provenance now records `git_sha + git_dirty + source_hash + mjcf_hash`
in every manifest. **PASS — GO for Stage 1.** See `docs/ppo_milestone_2_2a_3.md`.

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
