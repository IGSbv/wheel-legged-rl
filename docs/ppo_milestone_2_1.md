# WheelLegged-RL — Milestone 2.1 PPO pilot report

**First reinforcement-learning experiment: planar pitch balancing only,
symmetric wheel torque, single-action continuous PPO on CPU.**

Scope strictly follows the Milestone 2.1 brief: 2 ms sim timestep, 100 Hz
action rate, five physics steps per action, hip/knee posture held by the
validated Milestone 1.6 controller, no walking / roll control / rough terrain.

**Outcome: 50 k-step PPO pilot trains cleanly (no NaN, 100% survival at
all tested ±5° perturbations) but is substantially worse than the LQR
baseline (settled pitch 1° vs 0.01°, drift 2 m vs 57 mm, reward per step
negative vs +1).** PPO has learned to stay up but not to stay put. The
pilot has plenty of headroom - 50 k steps is a smoke+pilot budget, not a
training budget. Recommendation at the end of this document.

---

## 1. Tests

| suite | result |
| --- | --- |
| `scripts/test.sh` (main venv)          | **71 passed, 1 skipped** (RL test file skipped due to gymnasium not in main venv — expected) |
| `scripts/test_rl.sh` (RL venv)         | **20 passed** |

Total Milestone 1.x + 2.1 tests passing: **91**. No regressions.

## 2. Gymnasium environment validation

`gymnasium.utils.env_checker.check_env` passes. Observation space is a
`Box` of shape `(10,)` with `float32`; action space is `Box((1,), float32)`
in `[-1, +1]`.

Policy frequency: **100.0 Hz** (`sim_steps_per_action == 5`, sim timestep
2 ms). Symmetric action mapping verified: `action = +1` sets
`ctrl[wheel_left_act] = ctrl[wheel_right_act] = +8.0 Nm` (both wheels).

Reset grounds both wheels at every tested initial pitch in `[-5°, +5°]`
(contact-consistent rotation about the wheel contact line at
`x = 0.01457, z = 0`, not the axle itself — rotating about the axle would
lift the wheels off because the axle is offset from the body centerline).

## 3. Observations and actions

### Observation (10-dim, float32)

| idx | symbol | units | notes |
| --- | --- | --- | --- |
| 0 | `pitch` | rad | body-Y Euler, centered on trim |
| 1 | `pitch_rate` | rad/s | world-frame ωy |
| 2 | `x` | m | torso forward position |
| 3 | `x_dot` | m/s | |
| 4 | mean wheel vel | rad/s | `(wL+wR)/2` |
| 5 | hip err | rad | `(hipL+hipR)/2 − Q_HIP_NOM` |
| 6 | hip vel | rad/s | `(hipL_dot + hipR_dot)/2` |
| 7 | knee err | rad | `(kneeL+kneeR)/2 − Q_KNEE_NOM` |
| 8 | knee vel | rad/s | |
| 9 | previous action | [-1, +1] | clamped |

### Action (1-dim, float32)

Single continuous scalar in `[-1, +1]`. Mapped to wheel torque as
`τ_wheel = a · 8.0 Nm` and applied **identically** to both wheels.

Hip/knee torques are produced by the Milestone 1.6 `BalanceController`
posture+feedforward PD (unchanged); only the wheel channel is overridden
by the policy. This is the "standalone learned wheel torque" experiment
described in the brief; residual PPO is NOT implemented here (see §10).

## 4. Reward components

| component | weight | formula | default |
| --- | --- | --- | --- |
| `alive`        | `w_alive`       | `+w · 1` per step | 1.0 |
| `pitch`        | `w_pitch`       | `−w · pitch²` (rad²) | 20.0 |
| `pitch_rate`   | `w_pitch_rate`  | `−w · pitch_rate²` | 0.05 |
| `position`     | `w_position`    | `−w · x²` (m²) | 2.0 |
| `wheel_speed`  | `w_wheel_speed` | `−w · (scale·tanh(v/scale))²` | 0.001 |
| `action`       | `w_action`      | `−w · action²` | 0.01 |
| `action_osc`   | `w_action_osc`  | `−w · (a − a_prev)²` | 0.05 |

The total reward on every step is the sum of all components. On
termination the agent forfeits the remaining alive bonus:
`total_reward -= 1.0 * (max_episode_steps - current_step)`. This is a
large penalty (hundreds of units) that strongly discourages falling,
without needing an extra fall-penalty hyperparameter.

Terminations (per `rl/rewards.py`):

- tilt from vertical > 20° (fall)
- torso collision geom touches the floor (body support)
- any hip/knee joint outside `[limit − 0.1 rad, limit + 0.1 rad]`
- both wheels off the ground for > 10 consecutive control cycles
  (≥ 0.1 s)  — Codex noted brief unloadings during successful recoveries
  on the LQR controller; the 10-cycle window tolerates those.

Truncation: `step_idx >= 500` (5 s at 100 Hz).

## 5. PPO configuration and dependencies

### Dependencies (separate venv `.venv-rl`, keeps `.venv` pristine)

| package | version | notes |
| --- | --- | --- |
| Python                | 3.13.18 | same as main venv |
| mujoco                | 4.0.1  | pinned to match main |
| gymnasium             | 1.4.0  | |
| stable-baselines3     | 2.9.2  | |
| torch                 | 2.15.0 | CUDA-13 build (not used; CPU training) |
| scipy                 | 1.18.1 | for LQR baseline reload |
| numpy                 | 2.5.5  | |
| pyyaml, psutil, pytest| …      | tooling |

### PPO hyperparameters (`rl/configs/ppo_balance.yaml`)

| key | value |
| --- | --- |
| policy                 | MlpPolicy, `net_arch=[64, 64]` |
| learning_rate          | 3e-4 |
| n_steps (per env)      | 1024 |
| batch_size             | 64 |
| n_epochs               | 10 |
| gamma                  | 0.99 |
| gae_lambda             | 0.95 |
| clip_range             | 0.2 |
| ent_coef               | 0.0 |
| vf_coef                | 0.5 |
| max_grad_norm          | 0.5 |
| device                 | `cpu` (benchmarked faster than GPU for this MLP) |
| n_envs                 | 4 (DummyVecEnv) |
| smoke_total_timesteps  | 10 000 |
| pilot_total_timesteps  | 50 000 |

Seeds: `seed_train = 42`, `seed_eval = 123` (disjoint).

## 6. Benchmark (hardware & throughput)

Machine: Ryzen 7 7840HS (8 logical cores), 16 GB RAM, RTX 4060 Laptop
(CUDA available, unused). Values from `scripts/benchmark_rl.py`.

### Random-policy vectorised rollout (10 000 steps aggregated)

| n_envs | wall s | steps/s | per-env | CPU % | RSS MB |
| --- | --- | --- | --- | --- | --- |
| 1  | 3.24 | 3083  | 3083 | 25.2 | 586 |
| 4  | 2.97 | 3371  | 843  | 25.3 | 591 |
| 8  | 2.79 | 3589  | 449  | 25.5 | 600 |
| 16 | 2.89 | 3465  | 217  | 26.1 | 613 |

Per-env throughput drops roughly as `1/n_envs` under DummyVecEnv (Python
GIL + MuJoCo serialisation). Aggregate throughput plateaus near 3500
steps/s at 8 envs.

### Full PPO iteration (1024 steps per env, MLP [64,64], CPU)

| n_envs | wall s | steps/s | ΔRSS MB |
| --- | --- | --- | --- |
| 1 | 2.79 | 367  | 87 |
| 4 | 4.05 | 1013 |  0 |
| 8 | 7.38 | 1111 |  0 |

n_envs=4 chosen for the pilot: within 10% of the 8-env peak while
delivering more frequent gradient updates per wall-second.

**GPU: not used.** PyTorch sees CUDA but CPU is faster at this MLP
size (measured empirically — forcing `device=cuda` adds ~50 ms per
inference call for transfer overhead on a tiny net).

RAM / VRAM: < 1 GB RSS, 0 MB VRAM (CPU device). Well inside budget.

## 7. Training (actual steps, actual curves)

### Smoke test (10 000 steps)

| metric | value |
| --- | --- |
| wall seconds          | 15.9 s |
| steps / s             | 627.4 |
| nan/inf params        | 0 |
| ep_rew_mean (last)    | −446 |
| ep_len_mean (last)    | 45.9 |

No NaN/Inf. Final episode length ~46 steps = 0.46 s before termination
(mostly tilt > 20°). Expected for 10 k steps.

### Pilot (50 000 steps)

| metric | value |
| --- | --- |
| wall seconds          | 60.3 s |
| steps / s             | 829.8 |
| nan/inf params        | 0 |
| ep_rew_mean (last)    | −412 |
| ep_len_mean (last)    | 291 (vs 46 at smoke end) |
| value_loss (last)     | 636 (down from 2.1e4 early) |
| explained_variance    | 0.132 |

Episode length rose from 46 → 291 over 50 k steps: the policy has clearly
learned to **stay up longer** but does not yet survive the full 500-step
episode on average. explained_variance is low — the value function has
limited predictive power at this budget.

Checkpoints saved every 10 000 steps under
`runs/pilot_<ts>/checkpoints/`.

## 8. Per-scenario evaluation (5 episodes each, deterministic PPO, seed 123)

Same env interface, same initial conditions, same seeds for both
policies. The LQR is the Milestone 1.6 `BalanceController` with its wheel
channel exposed as a numpy policy through
`rl.policies.LQRPolicy`.

| policy | init (°) | survive % | max \|p\| (°) | settled \|p\| (°) | drift (m) | τ_max (Nm) | sat % | min Fn (N) | torso contact | reward / step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LQR | −5.0 | 100 | 4.95 | 0.00 | 0.057 | 3.52 | 0.0 | 39.24 | — | +0.993 |
| LQR | −3.0 | 100 | 2.97 | 0.00 | 0.034 | 2.11 | 0.0 | 39.24 | — | +0.997 |
| LQR | +0.0 | 100 | 0.01 | 0.01 | 0.003 | 0.01 | 0.0 | 39.24 | — | +1.000 |
| LQR | +3.0 | 100 | 2.96 | 0.01 | 0.034 | 2.11 | 0.0 | 39.24 | — | +0.998 |
| LQR | +5.0 | 100 | 4.92 | 0.01 | 0.057 | 3.52 | 0.0 | 39.24 | — | +0.993 |
| **PPO** | −5.0 | **100** | 5.01 | **1.54** | **2.427** | 2.17 | 0.0 | 39.24 | — | **−2.156** |
| **PPO** | −3.0 | **100** | 3.00 | **1.19** | **2.231** | 1.73 | 0.0 | 39.24 | — | **−1.556** |
| **PPO** | +0.0 | **100** | 2.15 | **1.04** | **1.580** | 1.57 | 0.0 | 39.24 | — | **−0.065** |
| **PPO** | +3.0 | **100** | 2.98 | 0.81 | 1.653 | 0.89 | 0.0 | 39.24 | — | **−0.370** |
| **PPO** | +5.0 | **100** | 4.97 | **1.31** | **1.891** | 1.28 | 0.0 | 39.24 | — | **−0.920** |

### Observations

- **PPO survives 100% of episodes** at every tested initial pitch,
  including ±5°. The agent has learned the fundamental stability task.
- **PPO settles at ≈1° pitch error**; LQR settles at < 0.02°.
- **PPO drifts by 1.6–2.4 m**; LQR drifts by < 0.06 m. The policy
  has not internalised the x-penalty yet — 50 k steps is simply not
  enough.
- Wheel torque never saturates for either policy on these scenarios.
- No torso-floor contact in any evaluation episode (both wheels remain
  loaded throughout, mean/min per-wheel Fn ≈ 39.24 N = mg/2).
- Reward per step: LQR ≈ +0.99, PPO ≈ −0.9 (pure-upright) to −2.2
  (large perturbation). PPO is paying for its x-drift through the
  position cost.

## 9. Quantitative comparison with LQR

Across all 5 scenarios × 5 episodes = 25 episodes per policy:

| metric | LQR mean | PPO mean | winner |
| --- | --- | --- | --- |
| survival rate              | 100% | 100% | tie |
| settled \|pitch\| (deg)    | 0.00 | 1.18 | **LQR** (100× tighter) |
| drift (m)                  | 0.037 | 1.96 | **LQR** (53× smaller) |
| peak wheel torque (Nm)     | 2.25 | 1.53 | PPO uses less |
| wheel-sat fraction         | 0.00% | 0.00% | tie |
| min per-wheel Fn (N)       | 39.24 | 39.24 | tie |
| reward per step            | +0.996 | −1.01 | **LQR** |

**Conclusion**: the 50 k-step PPO pilot IS a working wheel-torque
controller — it keeps the robot upright across the full perturbation
range — but it is a significantly WORSE controller than the LQR baseline
on the metrics that matter (pitch tracking and x drift). The shortfall
is primarily on x-regulation: PPO lets the robot drift until the
position cost grows large enough to compete with the alive bonus, then
oscillates around a non-zero x.

## 10. Limitations and recommended next steps

### 10.1 Known limitations of this milestone

1. **Only 50 k steps.** PPO benchmarks on this family of tasks typically
   require 0.5–2 M steps to reach LQR-level performance. The pilot
   budget was chosen to prove the pipeline, not to fully train.
2. **x-penalty not yet calibrated against value function.** With
   `w_position = 2.0` the policy still drifts; either the weight needs
   raising or a longer training budget is needed.
3. **Standalone wheel-torque only.** Residual PPO on top of LQR is NOT
   implemented in this milestone. It would be a separate experiment
   per the brief ("Never describe residual PPO performance as
   independent learned balancing").
4. **CPU only.** With this tiny MLP and a 100 Hz step, CPU is faster.
   GPU would win only with a very wide net or many parallel envs; the
   next milestone should benchmark this if the policy architecture
   grows.
5. **No domain randomisation.** Planar flat floor, fixed mass, exact
   trim. Sim-to-real deployment is not in scope.
6. **Single seed per policy.** Spec allows this for a pilot, but a full
   training run should sweep seeds to report variance.

### 10.2 Recommended next experiments (Milestone 2.2 candidates)

- **Scale training to 500 k steps** with the same hyperparameters;
  measure settled pitch and drift against the LQR reference every
  50 k steps. If PPO closes the gap: continue; if not: diagnose
  reward balance.
- **Residual PPO**: `τ_wheel = τ_LQR + policy_output · scale`, with the
  policy bounded to e.g. ±2 Nm. Keep an unmodified LQR-only control run
  as the zero-residual reference in the same evaluation table.
- **Increase `w_position`** to 10 or add an explicit `|x| > threshold`
  terminal penalty; rerun.
- **Observation normalization** via `VecNormalize` — the current obs
  has values up to 60 (wheel vel); unnormalized input is known to slow
  PPO convergence significantly.

## 11. Reproducing the pilot

```bash
# 1. Install RL venv (one-off)
cd /home/sbv/projects/wheel-legged-rl
/home/sbv/.local/bin/uv venv --python 3.13 .venv-rl
/home/sbv/.local/bin/uv pip install --python .venv-rl/bin/python --native-tls \
    mujoco==4.0.1 gymnasium stable-baselines3 torch pyyaml psutil pytest scipy tensorboard

# 2. Run tests
bash scripts/test.sh                     # 71 main-venv tests (1 file skipped)
bash scripts/test_rl.sh                  # 20 RL-venv tests

# 3. Benchmark
.venv-rl/bin/python scripts/benchmark_rl.py

# 4. Smoke test (10 k steps, ~16 s)
.venv-rl/bin/python -m rl.train_ppo --smoke

# 5. Pilot (50 k steps, ~60 s)
.venv-rl/bin/python -m rl.train_ppo --pilot

# 6. Evaluate PPO vs LQR
.venv-rl/bin/python -m rl.evaluate --model runs/pilot_<timestamp>/model_final.zip
```

Each `runs/*/` directory contains `model_final.zip`, per-step checkpoints,
`monitor.csv`, `summary.json`, and a TensorBoard log subdir.

## 12. Git state

```
60742a4 milestone-1.6: dynamic equilibrium + LQR controller (71/71 tests)
        (tag: milestone-1.6-baseline)
9cc047d milestone-1.5: physics + classical balance controller (40/40 tests)
        (tag: milestone-1.5-baseline)
```

Milestone 2.1 changes are uncommitted. They should be reviewed before
committing because they introduce the `.venv-rl` dependency and the
first machine-learning artifact in the repository.
