# Stage 9B — Teacher-anchored PPO for commanded tracking

**Pilot complete. PPO expansion NO-GO.** All six fine-tuned policies
retained 54/54 historical passes and matched frozen BC and LQR at 16/20
independent passes. Scratch passed 0/20 in each of three seeds. Anchoring
met the preservation criterion and showed zero of three improvements
at the predeclared recovery threshold. Keep the frozen Stage 9A BC
controller.

## Checkpoint plan

- [x] Audit external actual source and preserve the Stage 9A baseline.
- [x] Implement matched command tasks, PPO and deterministic transfer.
- [x] Freeze the independent suite and pass reward, exploration, update-zero and smoke gates.
- [x] Execute nine CPU-only jobs under a fixed pilot budget.
- [x] Evaluate fixed-budget controllers, reconcile evidence and decide whether PPO improves physical tracking.

The Stage 9A checkpoint is `b5c95f8fdae8dceb0efde6e16373ffb7cd6cdabd`.
All 472 Stage 9A artifact digests passed and all three selected archives
were loaded and verified before adding new source. Their starting epochs
are 24, 22 and 24 for seeds 66, 67 and 68. Unrelated workspace changes
were left outside the checkpoint. Historical controller, MJCF, feature
code, grading and experiment files retain their archived bytes.
[Stage 9A report](command_imitation_stage9a.md) ·
[Source comparison and adoption matrix](stage9b/prior_art_comparison.md) ·
[Checksum audit](../runs/stage9b_audit.BTosvrM4/stage9a.log) ·
[BC checkpoint inventory](../runs/stage9b_audit.BTosvrM4/checkpoints.json)

The protocol tests actor initialization and a single imitation regularizer
under the same command-relative objective. BC anchored PPO and BC standard
PPO load the exact corresponding odd-symmetric Stage 9A actor. Scratch
PPO starts from the same architecture's independent random weights. Each
matched seed shares its newly initialized critic and its exogenously
scheduled task contexts. The physical actor sees only the six unchanged
features, with fixed engineering scales. Its deterministic action uses
the same scalar inference and physical bounds as Stage 9A.

## Matched design and primary decision

| Arm | Starting actor | Critic and Adam | Imitation loss |
|---|---|---|---|
| BC anchored PPO | BC 66, 67 or 68 mapped to PPO 69, 70 or 71 | Fresh and matched within seed | Fixed anchor |
| BC standard PPO | Same pinned BC actor | Fresh and matched within seed | Zero |
| Scratch PPO | Random, same exact actor architecture | Fresh and matched within seed | Zero |

Both networks see the same six causal coordinates and fixed engineering
scales. The actor is the preserved bias-free odd 6→64→64→1 LeakyReLU
model. The critic is a separately seeded 6→64→64→1 tanh MLP. No
controller observations, XML, posture, wheel mapping or reference
generator changed. Independent evaluation uses the 100 Hz and 500 Hz
simulation contract with direct learned action.

| Actor input in deployment order | Definition | Fixed divisor |
|---|---|---:|
| Pitch | Torso pitch (rad) | 0.04 rad |
| Pitch rate | Torso pitch rate (rad/s) | 0.50 rad/s |
| Position error | World X minus reference X (m) | 0.05 m |
| Velocity error | World X velocity minus reference velocity (m/s) | 0.10 m/s |
| Rolling discrepancy | Wheel speed minus torso velocity divided by the 0.09 m wheel radius (rad/s) | 0.80 rad/s |
| Bounded hold error | Position error clipped to the Stage 8.1 hold supplement envelope and multiplied by the current causal blend (m) | 0.04 m |

The blend advances using the reference clock and the preceding hold flag.
The actor shares the resulting signed features and fixed scales across all
arms. Its output is half the difference between the unmodified network
evaluated at the normalized state and at its negation. This gives exact
odd symmetry and zero torque at zero features.

The rollout unit is 1,024 ticks × four CPU environments. Each of the nine
jobs requests 50,000 transitions and completes 13 × 4,096 = 53,248.
Each update has four full optimizer epochs with minibatches of 256,
or 64 Adam steps. The actor/critic initial learning rates are 2e−6 and
3e−4, declining linearly to half at update 13. GAE uses γ=0.99 and
λ=0.95. The clipped ratio width is 0.20, value coefficient 0.50 and
joint gradient norm cap 0.50. There is no entropy incentive with fixed
exploration. The fixed budget is 479,232 transitions and 117 updates.
Every update is archived. Updates 1, 5, 9 and 13 are ranked on eight
distinct Stage 9A validation trajectories using strict passes, survival,
position RMS and velocity RMS. Fixed update 13 is the primary policy.

A fixed timeline assigns every environment eight 1,664-tick slots.
The four serially stepped environments collectively allocate exactly 6,656 transitions to
each of eight task categories. Cases come from the Stage 9A training
partition and include both signed directions. If a physical failure
ends an attempt, its record is preserved and the same slot starts
again. The slot clock advances independently of policy performance.
All arms thus receive identical task allocations, while failed
attempts can change the fraction of phases they reach within a slot.
There is no adaptive change to the command mixture or reset states.

For expansion, the anchored arm must preserve every teacher-successful
preservation case and historical strict pass, with complete physical
evidence. An improvement must be visible in at least two paired seeds,
through an additional strict recovery pass or at least 2 mm lower
mean recovery X RMS on shared full-horizon cases versus matched frozen
BC. The 2 mm threshold is one fifth of the established hold band.
Anchoring must also improve physical retention or recovery against
unanchored transfer to support a claim that the regularizer helps.
Training return cannot meet this criterion by itself.

## Latent action, value target and anchor

At each policy call, the raw actor output is μ in normalized action
units. The training policy samples a real latent
`z ∼ Normal(μ, σ²)` and emits
`a = float32(clip(z, −1, 1))`. Applied symmetric torque is
`8a N·m` per wheel. The MDP action for PPO is the retained real
latent. The deterministic physics adapter clips it. This optimizes
expected physical reward over latent samples and never evaluates an
unbounded density on a clipped observation. Near the limits, the
physical distribution has boundary masses. The logged density and
entropy describe the latent law. With fixed variance, entropy is
constant with respect to the actor.

The buffer retains float64 z, collection μ and log density before
clipping. The stable equal-variance log ratio uses
`d × (z−μ_old)/σ − d²/2`, where `d=(μ−μ_old)/σ`.
The critic bootstraps the actual pre-reset successor at a time limit,
zeros that term on a physical failure, and stops GAE recursion
at either boundary. Deterministic inference follows the original
single-state Stage 9A action path, including float32 clipping.
It avoids batch-versus-vector numerical differences in the exact
physical parity comparison.

The anchored arm adds one loss,
`λ_BC × mean(((μ_current − μ_BC) × 8)²)`.
The loss is in raw mean torque-equivalent N·m², so an out-of-range
mean still has a restoring gradient. The separate reported physical
drift clips both means. The pinned BC network is frozen and never
enters the rollout action. λ_BC is chosen from a fixed candidate
grid using the unit-anchor gradient and PPO gradient after a single
development update. The target gradient-norm ratio is one half.
This regularizer is separate from the environment reward.

## Command-relative physical reward

Each cycle scores the real torso against the same-time reference
boundary. The positive terms are 0.60 × exp(−(e_x/0.055 m)²)
and 0.60 × exp(−(e_v/0.065 m/s)²). There is no independent
alive bonus or global-X penalty. Other continuous terms use a
bounded quadratic `q/(1+q)` with the scales and negative weights
below.

| Cost | Scale | Weight |
|---|---:|---:|
| Pitch | 3° | 0.35 |
| Pitch rate | 0.50 rad/s | 0.05 |
| Applied symmetric wheel torque | 1 N·m | 0.002 |
| Wheel torque difference from last cycle | 0.25 N·m | 0.003 |
| Bilateral support shortfall | 25 N per wheel | 0.25 times clipped shortfall fraction |
| Unintended body support | Present this cycle | 1.00 |
| Physical termination | This cycle | 8.00 |

The reward uses neither wheel spin as progress nor an action-dependent
teacher torque reference. Torque penalties are small relative to
position and speed tracking. Reward tests compare stall, coasting,
offset, fall and motion in the wrong direction at matched states.
A separate physical counterfactual compares a useful corrective
policy and zero command on a common prefix from the same pitch
disturbance. This checks consequences of torque through dynamics,
since a same-state effort term alone would favor less torque.

## Frozen independent protocol

The primary Stage 9B matrix contains 20 cases with equal preservation
and recovery strata and both signs. Preservation spans initial hold,
cruise, braking, reversal and return. Recovery includes outward
drift before a counter-command, larger rolling-velocity disturbances,
stronger braking, pitch-disturbed reversal and a long off-target
hold. Each start is physically validated for loads, slip and joint
limits. The bundle contains full qpos/qvel, all commands, private
horizons and the unchanged Stage 8 tracking thresholds. Its exact
states and ordered command schedules are disjoint from Stage 9A
training, validation and historical evaluation cases. Independent
case construction and acceptance are sealed before any production
gradient update. The 54 accompanying historical profiles are
preservation evidence, including the eight validation cases used
to rank secondary checkpoints. Only the 20 Stage 9B profiles are
independent confirmation. The independent cases are excluded from exploration,
anchor calibration and checkpoint selection.

## Development calibration and verified preflight

The exploration probe used both signed variants from each Stage 9A
validation category with matched Gaussian draws. All 16 BC episodes
retained their development passes in each trial.

| Latent std in physical units (N·m) | Realized exploratory torque RMS (N·m) | Max additional peak X error (mm) | Passes |
|---:|---:|---:|---:|
| 0.0125 | 0.01247 | 0.38 | 16/16 |
| 0.0250 | 0.02493 | 1.05 | 16/16 |
| 0.0500 | 0.04986 | 1.78 | 16/16 |

The frozen rule selects the lowest level with at least 0.020 N·m
realized RMS, all strict passes and at most 5 mm additional peak
position error. This selected 0.025 N·m, or σ=0.003125 normalized.
The development gradient measurement projected λ=444.27 N·m⁻²
to reach the target half-gradient ratio. Its nearest candidate
on the predeclared grid was the upper bound of 300 N·m⁻².
That gives approximately 0.338 of the standard probe's PPO actor
gradient norm, short of the 0.5 target. The fixed value was used
for every anchored seed.

The matched reward review returned 1.200 versus 0.620 for tracking
and stalling, 1.184 versus 0.241 for braking and coasting, and
1.200 versus 0.600 for correct and old-direction reversal. Upright
and falling scored 1.200 versus −8.144. Settled and offset scored
1.200 versus 0.748. The physical corrective policy earned 54.53
versus 9.08 for zero action across the shared 48-cycle pitch-disturbance
prefix. These are local tests of the reward, distinct from comparative
training performance.

| Preflight gate | Result |
|---|---|
| Full physics tests | 71 passed |
| Full RL tests | 222 passed, including eight Stage 9B tests |
| Actor transfer | Both BC arms at all three seeds matched all 54 archived autonomous profiles exactly |
| Exact trajectory parity | 87,756 cycles per BC checkpoint, 526,536 total |
| Force and clock synchronization | Archived state, reference, six features, normalized command, torque and strict verdicts exactly match |
| Update-zero critic/optimizer | Fresh matched critic and empty Adam state in each arm |
| Smoke coverage | One 4,096-transition update and 64 actual Adam steps in each arm |
| Gaussian audit | Independent density calculation, raw-sample clipping and measured torque agree |
| Smoke mean latent KL | Anchored 0.000270, standard 0.000400, scratch 0.001972 |
| Smoke physical results | Zero BC terminations, 79 scratch terminations with valid evidence |

The first smoke and recipe are retained separately. The release review
tightened source and recipe binding, included the signed probe coverage
and reran the resulting gate. The original frozen scenarios, exact
starts, task exposure and acceptance thresholds were verified unchanged
before production. The separate critic and scratch initialization were
reconstructed independently. The independent reviewer checked the
latent PPO surrogate and GAE masks, physically scaled anchor gradient
isolation, and exact weight and optimizer evidence. The two warm
smoke arms produced bitwise-identical collection buffers before their
distinct loss updates.

| Fingerprint | Digest |
|---|---|
| Stage 9B runtime source SHA-1 | `88784b462cf008bf0b8afcd1001de0227efe0a1b` |
| Frozen protocol SHA-256 | `0dba4f53c8040e59e2dae0ded47c7d4ef8954a40590c68ce733f3de258f9aeb2` |
| Unchanged MJCF SHA-1 | `d02d7cb752932885ad48cf8edb38c6b4ddd80252` |
| Stage 9A demonstration dataset SHA-256 | `4a707b9f2e722c4089c9c77ef13f948d1d73bc2269d3bb196ce20f8d228f07e0` |
| Stage 9A profile protocol SHA-256 | `a783370108186725638b31abc19beaa7696052b5f78c23a7b7d0ddac7315f3a6` |

[Stage 9B frozen suite and task slots](stage9b/confirmation_v1.json) ·
[Earlier bundle before proof hardening](../runs/stage9b_pilot.ahYAGSm2/confirmation_pre_review.json) ·
[Reward review](../runs/stage9b_pilot.Hbssbd0m/reward.json) ·
[Noise probes](../runs/stage9b_pilot.Hbssbd0m/probe/noise.json) ·
[Anchor calibration](../runs/stage9b_pilot.Hbssbd0m/probe/anchor_scale_probe/manifest.json) ·
[Exact BC parity](../runs/stage9b_pilot.Hbssbd0m/parity.json) ·
[Smoke audit](../runs/stage9b_pilot.Hbssbd0m/smoke_audit.json) ·
[Physics tests](../runs/stage9b_pilot.Hbssbd0m/physics.log) ·
[RL tests](../runs/stage9b_pilot.Hbssbd0m/rl.log) ·
[Release proof](../runs/stage9b_pilot.Hbssbd0m/release.json) ·
[WSL2 runtime versions](../runs/stage9b_pilot.Hbssbd0m/environment.txt) ·
[Actor, critic and action mathematics](../rl/stage9b.py) ·
[Production runner](../scripts/run_stage9b.py) ·
[Autonomous evaluator](stage9b/evaluate.py)

## Fixed-budget physical outcomes

| Controller | Historical 54 | Independent 20 | Preservation | Recovery | Independent survival | LQR gains | LQR losses |
|---|---:|---:|---:|---:|---:|---|---|
| [teacher](../runs/stage9b_pilot.Hbssbd0m/evaluation/teacher/results.json) | 54/54 | 16/20 | 10/10 | 6/10 | 20/20 | — | — |
| [bc_66](../runs/stage9b_pilot.Hbssbd0m/evaluation/bc_66/results.json) | 54/54 | 16/20 | 10/10 | 6/10 | 20/20 | — | — |
| [bc_67](../runs/stage9b_pilot.Hbssbd0m/evaluation/bc_67/results.json) | 54/54 | 16/20 | 10/10 | 6/10 | 20/20 | — | — |
| [bc_68](../runs/stage9b_pilot.Hbssbd0m/evaluation/bc_68/results.json) | 54/54 | 16/20 | 10/10 | 6/10 | 20/20 | — | — |
| [BC_ANCHORED_PPO_s69](../runs/stage9b_pilot.Hbssbd0m/evaluation/BC_ANCHORED_PPO_s69/results.json) | 54/54 | 16/20 | 10/10 | 6/10 | 20/20 | — | — |
| [BC_STANDARD_PPO_s69](../runs/stage9b_pilot.Hbssbd0m/evaluation/BC_STANDARD_PPO_s69/results.json) | 54/54 | 16/20 | 10/10 | 6/10 | 20/20 | — | — |
| [SCRATCH_PPO_s69](../runs/stage9b_pilot.Hbssbd0m/evaluation/SCRATCH_PPO_s69/results.json) | 0/54 | 0/20 | 0/10 | 0/10 | 0/20 | — | preserve_cruise_negative, preserve_cruise_positive, preserve_hold_negative, preserve_hold_positive, preserve_return_negative, preserve_return_positive, preserve_reverse_negative, preserve_reverse_positive, preserve_stop_negative, preserve_stop_positive, recovery_brake_negative, recovery_brake_positive, recovery_disturbed_reverse_negative, recovery_disturbed_reverse_positive, recovery_inward_command_negative, recovery_inward_command_positive |
| [BC_ANCHORED_PPO_s70](../runs/stage9b_pilot.Hbssbd0m/evaluation/BC_ANCHORED_PPO_s70/results.json) | 54/54 | 16/20 | 10/10 | 6/10 | 20/20 | — | — |
| [BC_STANDARD_PPO_s70](../runs/stage9b_pilot.Hbssbd0m/evaluation/BC_STANDARD_PPO_s70/results.json) | 54/54 | 16/20 | 10/10 | 6/10 | 20/20 | — | — |
| [SCRATCH_PPO_s70](../runs/stage9b_pilot.Hbssbd0m/evaluation/SCRATCH_PPO_s70/results.json) | 0/54 | 0/20 | 0/10 | 0/10 | 2/20 | — | preserve_cruise_negative, preserve_cruise_positive, preserve_hold_negative, preserve_hold_positive, preserve_return_negative, preserve_return_positive, preserve_reverse_negative, preserve_reverse_positive, preserve_stop_negative, preserve_stop_positive, recovery_brake_negative, recovery_brake_positive, recovery_disturbed_reverse_negative, recovery_disturbed_reverse_positive, recovery_inward_command_negative, recovery_inward_command_positive |
| [BC_ANCHORED_PPO_s71](../runs/stage9b_pilot.Hbssbd0m/evaluation/BC_ANCHORED_PPO_s71/results.json) | 54/54 | 16/20 | 10/10 | 6/10 | 20/20 | — | — |
| [BC_STANDARD_PPO_s71](../runs/stage9b_pilot.Hbssbd0m/evaluation/BC_STANDARD_PPO_s71/results.json) | 54/54 | 16/20 | 10/10 | 6/10 | 20/20 | — | — |
| [SCRATCH_PPO_s71](../runs/stage9b_pilot.Hbssbd0m/evaluation/SCRATCH_PPO_s71/results.json) | 0/54 | 0/20 | 0/10 | 0/10 | 0/20 | — | preserve_cruise_negative, preserve_cruise_positive, preserve_hold_negative, preserve_hold_positive, preserve_return_negative, preserve_return_positive, preserve_reverse_negative, preserve_reverse_positive, preserve_stop_negative, preserve_stop_positive, recovery_brake_negative, recovery_brake_positive, recovery_disturbed_reverse_negative, recovery_disturbed_reverse_positive, recovery_inward_command_negative, recovery_inward_command_positive |

### Independent physical metrics

| Controller | X RMS mean / peak (mm) | V RMS mean / peak (mm/s) | Final X bias mean (mm) | Pitch final RMS / peak (°) | Wheel RMS / torque-change RMS (N·m) | Min load (N) | Sat. / unload / support / invalid |
|---|---:|---:|---:|---:|---:|---:|---:|
| teacher | 24.2 / 123.2 | 11.9 / 169.0 | -1.2 | 0.01 / 4.31 | 0.075 / 0.046 | 29.35 | 0 / 0 / 0 / 0 |
| bc_66 | 24.3 / 123.5 | 11.9 / 169.0 | -1.2 | 0.01 / 4.29 | 0.075 / 0.046 | 29.26 | 0 / 0 / 0 / 0 |
| bc_67 | 24.1 / 123.3 | 11.9 / 169.0 | -1.2 | 0.01 / 4.31 | 0.074 / 0.046 | 29.86 | 0 / 0 / 0 / 0 |
| bc_68 | 24.2 / 122.7 | 11.9 / 169.0 | -1.2 | 0.01 / 4.31 | 0.075 / 0.046 | 29.28 | 0 / 0 / 0 / 0 |
| BC_ANCHORED_PPO_s69 | 24.4 / 123.8 | 11.9 / 169.0 | -1.2 | 0.01 / 4.28 | 0.074 / 0.046 | 29.26 | 0 / 0 / 0 / 0 |
| BC_STANDARD_PPO_s69 | 25.2 / 125.8 | 11.9 / 169.0 | -1.3 | 0.01 / 4.24 | 0.074 / 0.046 | 29.27 | 0 / 0 / 0 / 0 |
| SCRATCH_PPO_s69 | 70.7 / 545.3 | 206.6 / 1190.0 | -0.1 | 8.04 / 23.11 | 0.803 / 0.078 | 0.00 | 0 / 73 / 0 / 0 |
| BC_ANCHORED_PPO_s70 | 24.2 / 123.6 | 11.9 / 169.0 | -1.2 | 0.01 / 4.30 | 0.074 / 0.046 | 29.87 | 0 / 0 / 0 / 0 |
| BC_STANDARD_PPO_s70 | 24.1 / 123.3 | 11.9 / 169.0 | -1.2 | 0.01 / 4.30 | 0.074 / 0.046 | 29.86 | 0 / 0 / 0 / 0 |
| SCRATCH_PPO_s70 | 369.5 / 1641.0 | 319.9 / 1532.9 | +137.9 | 4.99 / 22.05 | 0.482 / 0.049 | 0.00 | 0 / 32 / 0 / 0 |
| BC_ANCHORED_PPO_s71 | 24.2 / 122.8 | 11.9 / 169.0 | -1.2 | 0.01 / 4.31 | 0.075 / 0.046 | 29.28 | 0 / 0 / 0 / 0 |
| BC_STANDARD_PPO_s71 | 23.9 / 122.1 | 11.9 / 169.0 | -1.2 | 0.01 / 4.33 | 0.075 / 0.046 | 29.28 | 0 / 0 / 0 / 0 |
| SCRATCH_PPO_s71 | 57.4 / 154.5 | 235.8 / 609.4 | +0.4 | 8.45 / 20.93 | 0.211 / 0.037 | 31.88 | 0 / 0 / 0 / 0 |

RMS averages include valid observed portions of early terminations. Their shorter durations affect comparability. The seed-paired X contrast below uses full-horizon matches. Peak values are episode maxima and bilateral load is the lowest measured substep load.

### Stopping, reversal and physical retention relative to BC

| Arm / seed | New passes vs BC | Lost BC passes | Max speed / joint settling (s) | Unsettled holds | Max overshoot (mm) | Max reversal lag (s) | Worse joint settling / reversal (>0.10 s) |
|---|---|---|---:|---:|---:|---:|---:|
| Anchored 69 | — | — | 0.42 / 16.28 | 0 | 32.15 | 0.21 | 4 / 0 |
| Standard 69 | — | — | 0.26 / 18.19 | 0 | 31.89 | 0.22 | 7 / 0 |
| Scratch 69 | — | preserve_cruise_negative, preserve_cruise_positive, preserve_hold_negative, preserve_hold_positive, preserve_return_negative, preserve_return_positive, preserve_reverse_negative, preserve_reverse_positive, preserve_stop_negative, preserve_stop_positive, recovery_brake_negative, recovery_brake_positive, recovery_disturbed_reverse_negative, recovery_disturbed_reverse_positive, recovery_inward_command_negative, recovery_inward_command_positive | — / — | 4 | 0.00 | — | 4 / 0 |
| Anchored 70 | — | — | 0.40 / 15.55 | 0 | 32.06 | 0.21 | 4 / 0 |
| Standard 70 | — | — | 0.43 / 15.22 | 0 | 32.13 | 0.21 | 0 / 0 |
| Scratch 70 | — | preserve_cruise_negative, preserve_cruise_positive, preserve_hold_negative, preserve_hold_positive, preserve_return_negative, preserve_return_positive, preserve_reverse_negative, preserve_reverse_positive, preserve_stop_negative, preserve_stop_positive, recovery_brake_negative, recovery_brake_positive, recovery_disturbed_reverse_negative, recovery_disturbed_reverse_positive, recovery_inward_command_negative, recovery_inward_command_positive | — / — | 9 | 1480.12 | — | 9 / 2 |
| Anchored 71 | — | — | 0.41 / 15.91 | 0 | 32.15 | 0.21 | 1 / 0 |
| Standard 71 | — | — | 0.44 / 15.45 | 0 | 32.18 | 0.21 | 1 / 0 |
| Scratch 71 | — | preserve_cruise_negative, preserve_cruise_positive, preserve_hold_negative, preserve_hold_positive, preserve_return_negative, preserve_return_positive, preserve_reverse_negative, preserve_reverse_positive, preserve_stop_negative, preserve_stop_positive, recovery_brake_negative, recovery_brake_positive, recovery_disturbed_reverse_negative, recovery_disturbed_reverse_positive, recovery_inward_command_negative, recovery_inward_command_positive | — / — | 4 | 0.00 | — | 4 / 0 |

An early termination can prevent a scheduled hold or reversal from starting. Those failed cases are retained in the strict and survival columns. Interval maxima use observed events, and matched lag counts use recorded corresponding events.

## Paired training-seed contrasts

| Suite | Contrast | Strict changes, 69 / 70 / 71 (pp) | Mean [95% t interval] (pp) | Common-full X RMS gain by seed (mm) | Mean [95% t interval] (mm) | Shared full-horizon counts |
|---|---|---:|---:|---:|---:|---:|
| stage9b | anchored – BC | +0.00 / +0.00 / +0.00 | +0.00 [+0.00, +0.00] | -0.13 / -0.12 / -0.01 | -0.09 [-0.24, +0.07] | 20 / 20 / 20 |
| stage9b | standard – BC | +0.00 / +0.00 / +0.00 | +0.00 [+0.00, +0.00] | -0.90 / -0.00 / +0.23 | -0.22 [-1.71, +1.26] | 20 / 20 / 20 |
| stage9b | anchored – standard | +0.00 / +0.00 / +0.00 | +0.00 [+0.00, +0.00] | +0.77 / -0.12 / -0.25 | +0.14 [-1.24, +1.51] | 20 / 20 / 20 |
| stage9b | standard – scratch | +80.00 / +80.00 / +80.00 | +80.00 [+80.00, +80.00] | — / +165.43 / — | — | 0 / 2 / 0 |
| stage9b | anchored – LQR | +0.00 / +0.00 / +0.00 | +0.00 [+0.00, +0.00] | -0.21 / -0.04 / -0.01 | -0.09 [-0.36, +0.18] | 20 / 20 / 20 |
| stage9b | standard – LQR | +0.00 / +0.00 / +0.00 | +0.00 [+0.00, +0.00] | -0.98 / +0.08 / +0.24 | -0.22 [-1.87, +1.42] | 20 / 20 / 20 |
| stage9b | scratch – LQR | -80.00 / -80.00 / -80.00 | -80.00 [-80.00, -80.00] | — / -165.44 / — | — | 0 / 2 / 0 |
| stage9b | BC – LQR | +0.00 / +0.00 / +0.00 | +0.00 [+0.00, +0.00] | -0.08 / +0.08 / +0.01 | +0.00 [-0.20, +0.20] | 20 / 20 / 20 |
| recovery | anchored – BC | +0.00 / +0.00 / +0.00 | +0.00 [+0.00, +0.00] | -0.20 / -0.19 / -0.05 | -0.15 [-0.36, +0.06] | 10 / 10 / 10 |
| recovery | standard – BC | +0.00 / +0.00 / +0.00 | +0.00 [+0.00, +0.00] | -1.53 / +0.02 / +0.35 | -0.38 [-2.88, +2.11] | 10 / 10 / 10 |
| recovery | anchored – standard | +0.00 / +0.00 / +0.00 | +0.00 [+0.00, +0.00] | +1.32 / -0.21 / -0.40 | +0.24 [-2.11, +2.59] | 10 / 10 / 10 |
| recovery | standard – scratch | +60.00 / +60.00 / +60.00 | +60.00 [+60.00, +60.00] | — / — / — | — | 0 / 0 / 0 |
| recovery | anchored – LQR | +0.00 / +0.00 / +0.00 | +0.00 [+0.00, +0.00] | -0.36 / -0.05 / -0.04 | -0.15 [-0.59, +0.29] | 10 / 10 / 10 |
| recovery | standard – LQR | +0.00 / +0.00 / +0.00 | +0.00 [+0.00, +0.00] | -1.68 / +0.16 / +0.36 | -0.39 [-3.18, +2.40] | 10 / 10 / 10 |
| recovery | scratch – LQR | -60.00 / -60.00 / -60.00 | -60.00 [-60.00, -60.00] | — / — / — | — | 0 / 0 / 0 |
| recovery | BC – LQR | +0.00 / +0.00 / +0.00 | +0.00 [+0.00, +0.00] | -0.15 / +0.14 / +0.01 | -0.00 [-0.36, +0.36] | 10 / 10 / 10 |

The independent experimental unit is the training seed. Positive continuous gains indicate lower X RMS for the first controller. Intervals use two degrees of freedom. Zero-width sample intervals occur when all three paired differences coincide and give no population equivalence bound. Common-full subsets vary when policies terminate. Three seeds make these descriptive and exploratory.

## PPO diagnostics

| Arm / seed | Manifest | Reward update 1 / 13 | Final BC drift rollout / common (N·m) | Max exact latent KL | Final entropy (nats) | Training failures | Latent clip / saturation | Best development update |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Anchored 69 | [Manifest](../runs/stage9b_pilot.Hbssbd0m/production/BC_ANCHORED_PPO_s69/manifest.json) | 1.157 / 1.133 | 0.0008 / 0.0008 | 0.00092 | -4.349 | 0 | 0 / 0 | 9 |
| Standard 69 | [Manifest](../runs/stage9b_pilot.Hbssbd0m/production/BC_STANDARD_PPO_s69/manifest.json) | 1.157 / 1.131 | 0.0052 / 0.0046 | 0.00187 | -4.349 | 0 | 0 / 0 | 1 |
| Scratch 69 | [Manifest](../runs/stage9b_pilot.Hbssbd0m/production/SCRATCH_PPO_s69/manifest.json) | 0.312 / 0.455 | 5.5678 / 0.2142 | 0.00304 | -4.349 | 911 | 0 / 0 | 13 |
| Anchored 70 | [Manifest](../runs/stage9b_pilot.Hbssbd0m/production/BC_ANCHORED_PPO_s70/manifest.json) | 1.157 / 1.134 | 0.0008 / 0.0008 | 0.00070 | -4.349 | 0 | 0 / 0 | 5 |
| Standard 70 | [Manifest](../runs/stage9b_pilot.Hbssbd0m/production/BC_STANDARD_PPO_s70/manifest.json) | 1.157 / 1.134 | 0.0006 / 0.0007 | 0.00114 | -4.349 | 0 | 0 / 0 | 9 |
| Scratch 70 | [Manifest](../runs/stage9b_pilot.Hbssbd0m/production/SCRATCH_PPO_s70/manifest.json) | 0.420 / 0.323 | 4.3112 / 0.0532 | 0.00485 | -4.349 | 55 | 0 / 0 | 1 |
| Anchored 71 | [Manifest](../runs/stage9b_pilot.Hbssbd0m/production/BC_ANCHORED_PPO_s71/manifest.json) | 1.156 / 1.132 | 0.0006 / 0.0007 | 0.00035 | -4.349 | 0 | 0 / 0 | 9 |
| Standard 71 | [Manifest](../runs/stage9b_pilot.Hbssbd0m/production/BC_STANDARD_PPO_s71/manifest.json) | 1.156 / 1.133 | 0.0019 / 0.0021 | 0.00050 | -4.349 | 0 | 0 / 0 | 13 |
| Scratch 71 | [Manifest](../runs/stage9b_pilot.Hbssbd0m/production/SCRATCH_PPO_s71/manifest.json) | 0.384 / 0.509 | 4.7763 / 0.0686 | 0.00683 | -4.349 | 611 | 0 / 0 | 5 |

Entropy describes the real Gaussian latent. Reward uses training transitions. BC drift is reported separately on the corresponding collected states and on 26,434 common archived BC validation states. The archived best selection does not replace any final policy.

## Tracking and learning figures

![PPO training and entropy curves](stage9b/training.svg)

![Final training reward and policy drift versus physical outcomes](stage9b/physical_relationships.svg)

![preserve stop positive](stage9b/preserve_stop_positive.svg)

![preserve reverse negative](stage9b/preserve_reverse_negative.svg)

![recovery outward drift positive](stage9b/recovery_outward_drift_positive.svg)

## Failure modes and interpretation

LQR, all three frozen BC actors and all six fine-tuned actors passed
the same 16 independent profiles. They each passed all ten
preservation profiles and all 54 historical profiles. All ten
controllers survived all 20 independent episodes, with zero
saturation, wheel unloading, unintended support and invalid evidence.
Both warm arms retained every teacher-successful case. Neither arm
added a strict recovery pass.

- Both outward-drift cases exceeded the 90 mm peak and 40 mm RMS
  position-error limits. The LQR peaks were 122.46 and 123.21 mm,
  and its X RMS errors were 58.64 and 59.64 mm for positive and
  negative starts, respectively. These starts combined a 74 mm offset
  with 169 mm/s outward initial velocity and issued the counter-command
  at 0.74 s. Across the warm policies, the early excursion exceeded
  the limits despite full-horizon balance.
- Both long off-target holds missed the 7.50 s joint settling limit.
  LQR entered the speed band in 0.44 and 0.37 s, but reached persistent
  joint settling only after 13.56 and 15.67 s. All warm controllers
  eventually settled inside the horizon on both profiles. Early
  low velocity and eventual convergence coexist with strict
  position-settling failures.
- Anchoring reduced BC torque drift on common validation states for
  seeds 69 and 71. Seed 70 showed a slightly larger drift with the
  anchor. Seed 69's anchored policy improved mean recovery X RMS by
  1.32 mm relative to standard PPO and worsened it by 0.20 mm relative
  to frozen BC. The other two anchored seeds did slightly worse than
  standard PPO on recovery X RMS. No warm policy lengthened a
  corresponding reversal lag by more than 0.10 s. Some holds slowed
  without changing strict outcomes. Standard PPO seed 69 added 0.26
  and 0.39 s to the positive and negative preservation stops and
  2.12 s to the negative long hold.
- Scratch retained zero teacher passes. Across the independent suite,
  58 of its 60 episodes terminated at the 20° tilt guard and
  both full-horizon episodes failed tracking. Its training recorded
  911, 55 and 611 valid failure terminations over the three seeds.
  Two seeds increased mean training reward from update 1 to 13.
  Both finished at 0/8 on the secondary development grader and
  0/20 on independent strict evaluation. The training windows
  contain different scheduled task phases, which also affects the
  comparison of raw mean reward. Scratch instability was observed
  with zero recorded actuator saturation in this pilot.

The 80-percentage-point gap between standard transfer and scratch
occurred in all three seeds. The fixed precision-oriented
exploration and learning rates, limited budget, and scope of the
training tasks constrain that result. With three seeds, statistical
equivalence, the effects of longer training and the performance
under broader exploration remain open. The physically feasible
recovery starts expose a shortcoming of the tested controllers.
Achievability under these commands and limits remains unverified.

## Evidence reconciliation

Nine production jobs completed in sequence with 479,232 transitions,
117 full rollout updates and 7,488 Adam minibatch steps. Every
transition archive, initial/final/best model and optimizer state was
verified. The first production rollout matched bit-for-bit between
the two BC arms in each seed, before either arm received its first
distinct actor update. Exact exogenous task exposure was verified
after training. The physical matrix contains 962 records, of which
216 are unchanged historical baseline traces. The remaining 746
are autonomous new replays. All 260 independent traces were
authenticated and regraded against the frozen starts, horizons
and existing physical decision code.

The read-only controls and probability reviews independently verified
the stored latent density, actuator mapping, GAE masks and anchor
gradient isolation. A separate transfer review verified the six pinned
BC actor copies and matched fresh critics, and identified the
source-binding and optimizer-evidence changes completed before GO.
The read-only production review reconciled all 117 rollouts against
the RNG, probability, force, reward and optimizer evidence. It also
audited all 962 physical records and 1,311,835 actuated cycles,
computed the primary seed contrasts from the saved results and
independently identified the same four warm-policy failures. Project
controller, physics, baseline experiment and grading files are
unchanged from the Stage 9A checkpoint.

| Added source | Responsibility |
|---|---|
| `rl/stage9b.py` | Exact Stage 9A actor, fresh critic, latent density, PPO objective, command stream and reward |
| `scripts/run_stage9b.py` | Frozen suite, smoke, nine-run sequential training, checkpoint and telemetry collection |
| `docs/stage9b/preflight.py` | Update-zero physical replay, independent smoke audit and immutable preflight checks |
| `docs/stage9b/evaluate.py` | Autonomous physical replay and source, trace and checkpoint identity checks |
| `docs/stage9b/report.py` | Artifact-only regrading, paired summaries and figures |
| `tests/test_stage9b.py` | Behavioral, distribution, optimizer, evidence and parity regressions |

[Production ledger](../runs/stage9b_pilot.Hbssbd0m/production/summary.json) ·
[Training log](../runs/stage9b_pilot.Hbssbd0m/production.log) ·
[Matched first-rollout equality](../runs/stage9b_pilot.Hbssbd0m/first_rollout_parity.json) ·
[Evaluation index](../runs/stage9b_pilot.Hbssbd0m/evaluation/summary.json) ·
[Machine-readable aggregate and paired analysis](../runs/stage9b_pilot.Hbssbd0m/analysis.json) ·
[Decision record](../runs/stage9b_pilot.Hbssbd0m/decision.json) ·
[Evidence checksums](../runs/stage9b_pilot.Hbssbd0m/evidence.sha256)

## Reproduction

The WSL2 runs used the two existing virtual environments, with the
headless MuJoCo adapter and one BLAS and Torch CPU thread. The commands
below verify the archived result without retraining or selecting
checkpoints again. Run them from the repository root.

```bash
set -euo pipefail
p=runs/stage9b_pilot.Hbssbd0m
sha256sum -c "$p/evidence.sha256"
sha256sum -c runs/stage9a_pilot.1cXS4pvZ/evidence.sha256
scripts/test.sh tests/test_robot.py tests/test_collision_clearance.py tests/test_balance_readiness.py
scripts/test_rl.sh tests/test_stage{4,5,6,7,8,8_1,9a,9b}.py
env -u PYTHONPATH PYTHONNOUSERSITE=1 MUJOCO_GL=disable \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv-rl/bin/python - "$p" <<'PY'
import sys
from pathlib import Path
from docs.stage9b.evaluate import verify_training
from docs.stage9b.preflight import verify_release
from docs.stage9b.report import load_results
from rl import stage9b
from scripts.run_stage8_1 import read
from scripts.run_stage9b import load_bundle
stage9b.configure(0)
root = Path(sys.argv[1])
release = read(root / "release.json")
verify_release(release, root / "zero", load_bundle())
assert len(verify_training(root / "production", release)) == 9
controllers, audit_count = load_results(root)
assert len(controllers) == 13 and audit_count == 260
print("Verified nine training ledgers and regraded all 260 independent traces")
PY
```

The production entry point was
`scripts.run_stage9b production <new-run-dir> --recipe <verified-release.json> --zero <update-zero-dir>`
under the same CPU environment. Standalone physical replay uses
`docs.stage9b.evaluate <experiment-dir> <new-output-dir>`.
Both expect fresh output directories. The original training and evaluation
directories remain archived.

## Research decision

**C. Retain behavior cloning and investigate targeted recovery
demonstrations.** First verify that a demonstrator can recover the
outward-start and off-target hold cases or new instances of the same
failure classes. The current teacher's failures cannot supply successful
recovery labels. The verified nominal controller remains frozen.
