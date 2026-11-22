# Milestone 2.2C Stage 6 — Bounded LQR-residual PPO pilot

## Stage 5 preservation and engineering plan

Commit `fb6563051e6ba6b85e61b50e4e4eda8657d5b18e` preserves the Stage 5
source, frozen confirmation set, tests, report and figures. The audit
verified all 20 completed manifests, the update 13 and 37 archive
pairing, optimizer counters, final aliases and evidence checksums.
The existing README and Stage 3 working changes were excluded.
[Stage 5 inventory](../runs/stage6_stage5_audit.zfn7bR/stage5_inventory.log) ·
[Optimizer audit](../runs/stage6_stage5_audit.zfn7bR/stage5_optimizers.log) ·
[Evidence hash check](../runs/stage6_stage5_audit.zfn7bR/stage5_evidence.log)

1. Add a bounded correction at the existing symmetric wheel command
   slots. Keep the same feedforward and PD posture path, robot model,
   torque limits and control rates.
2. Compare direct LQR and forced-zero residual replay at both envelopes.
   Check time-zero state, every control cycle, contact evidence and the
   strict grading outcome. Gate production on exact parity, suite
   integrity, regression tests and a checkpoint reload smoke.
3. Run six fresh sequential CPU jobs. Evaluate update 13 against the
   paired LQR state outcomes. Retain checkpoints selected by the
   established 15-state ranking as secondary evidence.

## Control and protocol

The MuJoCo `balanced_ready` keyframe supplies the reference posture.
The 100 Hz control cycle writes a common wheel command, then holds it
through five 2 ms physics steps. Each wheel motor uses gear +1 and an
8 N·m control and force limit. The direct LQR replay policy computes
the common torque from raw float32 pitch, pitch rate, X, longitudinal
speed and mean wheel rate. Its output is divided by 8, clipped to the
action box and represented as float32. Stage 6 converts that exact
baseline output back to N·m, adds the learned correction and clips the
sum to the existing actuator command limits. Hip and knee outputs
continue to come from the original posture controller.

```mermaid
flowchart LR
    Obs[Raw physical observation] --> LQR[Validated common LQR torque]
    Obs --> PPO[PPO residual action]
    PPO --> Bound[Residual limit per wheel]
    LQR --> Sum[Sum and actuator clip]
    Bound --> Sum
    Sum --> Wheels[Same command on both wheels]
    Posture[Existing posture controller] --> Legs[Hip and knee actuators]
```

One PPO output controls both wheels. For amplitude `r`, its correction
is `r * clip(action, -1, 1)` N·m per wheel. The raw state feedback
remains ten-dimensional and the previous-action slot holds the final
normalized common wheel command. The original quadratic position and
pitch costs, wheel-speed cost, alive term and termination logic are
shared. The original effort and oscillation terms use the normalized
combined command so that they have the same physical scale in both
arms. The strict success evaluator retains the historical 100 mm
position envelope and final-window pitch and load gates.

Both arms use the frozen Stage 5 D training reset profile. It adds a
uniform position offset from −60 to +60 mm in 20 mm increments to the
historical pitched pose and independently draws rolling speed from
−0.24 to +0.24 m/s in 0.08 m/s increments. Each active factor gives
its seven values equal mass. Pitch is uniform over ±3° and pitch rate
is zero. This exposes both arms to recovery starts during the pilot.
The held-out comparator always replays its prescribed initial state.

| Arm | Residual cap per wheel | Seeds | Requested / actual transitions | Completed updates |
|---|---:|---|---:|---:|
| R1 | ±0.5 N·m | 60–62 | 50,000 / 53,248 each | 13 |
| R2 | ±2.0 N·m | 60–62 | 50,000 / 53,248 each | 13 |

The pilot uses 319,488 transitions and 78 PPO updates in total. Raw
observations, PPO configuration and checkpoint selection match the
validated base configuration. The two training arms differ only in
residual amplitude. The primary endpoint is strict success at the
fixed budget. For each seed, count newly successful states among LQR
failures and newly failed states among LQR successes. Report net
change, the nominal and outward subsets, and between-seed variability.
For an expansion recommendation, require a positive overall and outward
net in every seed and preservation of all nominal and selection-suite
successes. This is a pilot decision rule for the fixed data.


## Frozen evaluation suite and physical checks

The new suite contains 80 distinct starts with full generalized positions
and velocities. Its canonical state-table SHA-256 is
`7ff6b9707965d04690ad48d1476ad9c83b79a30a327c5f6317984cf3ea29b6e2`.

| Stratum | Starts | Absolute X | Absolute rolling speed | Pitch |
|---|---:|---:|---:|---:|
| Nominal | 16 | 12 mm | 0 or 0.035 m/s inward | ±0.6°, ±1.8° |
| Moderate inward | 16 | 34, 62 mm | 0.130, 0.195 m/s | ±2.2° |
| Moderate outward | 16 | 34, 62 mm | 0.130, 0.195 m/s | ±2.2° |
| Stress inward | 16 | 75, 88 mm | 0.255, 0.305 m/s | ±4.9° |
| Stress outward | 16 | 75, 88 mm | 0.255, 0.305 m/s | ±4.9° |

Both X signs are represented. All states have zero pitch rate and
rolling-consistent wheel speeds. Physical validation checked hard joint
limits, finite coordinates, distinctness from prior evaluation sets,
per-wheel support, and unintended contact. Initial normal loads ranged
from **39.389 to 50.252 N** per wheel. Maximum contact penetration was
**0.548 mm**. The training sampler was checked in 637 combinations,
with initial wheel loads of 39.051–43.323 N and a maximum initial |X|
of 86.608 mm. Stage 2 through 5 and the original selection table were
kept at their recorded fingerprints. Figure starts
`moderate_26` and `stress_74` were selected before PPO replay.
[Frozen states](../rl/configs/stage6_recovery_v1.json) ·
[Dry-run and physical validation](../runs/stage6_release.q2N9Ta/dry_run.log)

### Authority and sign

Envelope selection used the archived Stage 5 direct LQR records.
On moderate outward starts, first-cycle |LQR torque| ranged from
0.338 to 5.497 N·m, with 0.412 N·m RMS over the first second.
On stress outward starts the range was 1.227–8.000 N·m, with
0.776 N·m RMS over the first second. Eight of 16 stress outward
starts were initially at the actuator limit. Out of 1,600 stress
outward samples in the first second, eight had below 0.5 N·m of
same-sign headroom and nine had below 2.0 N·m. Both proposed
amplitudes therefore give distinct authority over most observed
cycles, with limited room to add same-sign torque during some
critical initial cycles. The simulator tests confirmed that both
motors realize the requested sign. At trim, positive applied torque
initially reduces signed torso X velocity, and negative torque
initially increases it. This is a local measurement.
[Archived authority evidence](../runs/stage6_release.q2N9Ta/authority.json)

### Mandatory zero-residual equivalence

Each paired replay starts from identical generalized coordinates.
At each 10 ms cycle, the check compares qpos, qvel, all actuator
controls and forces, time, observation, reward, contact geometry and
distance records, end-of-cycle loads, substep load minima and contact
flags, termination fields, and the grader's outcome. The normalized
input action is distinct by design between the direct and residual
path. The combined control action and physical traces match exactly.
Comparisons used exact array and scalar equality at both ±0.5 and
±2.0 N·m envelopes with a forced-zero policy.

| Suite | Starts | LQR strict passes | Control cycles per envelope |
|---|---:|---:|---:|
| Original selection | 15 | 15 | 7,500 |
| Stage 5 confirmation | 64 | 48 | 32,000 |
| Stage 4 recovery | 72 | 52 | 36,000 |
| Stage 3 nominal | 32 | 32 | 16,000 |
| Stage 3 representative stress | 8 | 4 | 4,000 |
| Stage 6 new suite | 80 | 60 | 40,000 |

The release verified **271 starts and 135,500 matched cycles per
envelope**, with a maximum difference of zero in the compared
physical and timing fields. The historical LQR pass counts were
reproduced. The new suite subsequently serves as the primary
comparison. [Parity results by state](../runs/stage6_release.q2N9Ta/parity.json)

## Release gate — GO

Production was held at NO-GO while the independent read-only review
findings were addressed.
The raw trainer could omit the evidence gate, and a checkpoint
sidecar with only the Stage 6 protocol marker could fall through to
direct actions. The corrected trainer validates parity for a smoke
or the full GO evidence for production before creating a run
directory. The public evaluator rejects malformed Stage 6 sidecars.
The independent reviewer rechecked both fixes and the raw-action
capture path. The original preflight files and smoke were retained,
and the release checks were repeated on the corrected source.

The final **71 physics and 154 RL tests passed**, including eight
Stage 6 tests. The dry-run listed six fresh jobs with matching
non-amplitude settings. A separate one-update R2 smoke at seed 110
logged 4,096 raw and applied samples, verified the optimizer and
checkpoint pairing, and reloaded in public evaluation. The public
baseline passed 15/15 with zero invalid episodes. Training used the
existing WSL2 CPU environment and one OpenMP, MKL and OpenBLAS thread
per child.

| Provenance | Fingerprint |
|---|---|
| Stage 6 training source SHA-1 | `670a91188163740c6039ceca020a269de54354fd` |
| MuJoCo model SHA-1 | `d02d7cb752932885ad48cf8edb38c6b4ddd80252` |
| Base PPO YAML SHA-256 | `a84a064863d4426881a433f66525344493317376960a455553f9a94b567ee06a` |
| Original 15-state selection SHA-1 | `422e236993ee4f59d888e3f02414619d5bc37899` |
| Stage 5 confirmation SHA-256 | `695696edd4c767c3174c74ea73be74777a08e7f5a7f220dce83f02c920acbac8` |
| R1 resolved configuration SHA-256 | `90a1b70fd20059973d4ef9c7b7b04906a9d08c28af490207a86365f8f03d71c7` |
| R2 resolved configuration SHA-256 | `8aef600210275bab8adb5bdc18d38b20fb36b19404c7a791ec8e728030887c5f` |

[Physics tests](../runs/stage6_release.q2N9Ta/physics.log) ·
[RL tests](../runs/stage6_release.q2N9Ta/rl.log) ·
[Smoke and reload](../runs/stage6_release.q2N9Ta/smoke.log) ·
[Initial preflight record](../runs/stage6_preflight.GXkQ1m/smoke_dispatch.log) ·
[GO evidence](../runs/stage6_release.q2N9Ta/release.json) ·
[Per-file source hashes](../runs/stage6_release.q2N9Ta/source_files.sha256)

## Fixed-budget pilot results

| Seed | Arm | Manifest | Strict pass | New passes on LQR failures | Lost LQR passes | Net Δ | Nominal losses | Outward gain / loss | Selected best update / pass |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 60 | R1 | [R1_s60_0eef3dd0](../runs/stage6_models/R1_s60_0eef3dd0/manifest.json) | 59/80 | 0/20 | 1/60 | -1 | 0 | 0 / 1 | 6 / 60/80 |
| 60 | R2 | [R2_s60_54aa91de](../runs/stage6_models/R2_s60_54aa91de/manifest.json) | 6/80 | 0/20 | 54/60 | -54 | 16 | 0 / 8 | 6 / 60/80 |
| 61 | R1 | [R1_s61_cf493037](../runs/stage6_models/R1_s61_cf493037/manifest.json) | 61/80 | 1/20 | 0/60 | +1 | 0 | 1 / 0 | 2 / 61/80 |
| 61 | R2 | [R2_s61_8792d5ab](../runs/stage6_models/R2_s61_8792d5ab/manifest.json) | 0/80 | 0/20 | 60/60 | -60 | 16 | 0 / 12 | 2 / 56/80 |
| 62 | R1 | [R1_s62_e2d266b8](../runs/stage6_models/R1_s62_e2d266b8/manifest.json) | 59/80 | 0/20 | 1/60 | -1 | 0 | 0 / 1 | 2 / 60/80 |
| 62 | R2 | [R2_s62_28527abc](../runs/stage6_models/R2_s62_28527abc/manifest.json) | 15/80 | 0/20 | 45/60 | -45 | 16 | 0 / 11 | 2 / 61/80 |

Direct LQR passed **60/80**. New passes use the LQR-failing states as their denominator. Lost passes use the states LQR passed. The net column is gains minus losses. Selected-best results use the checkpoint chosen on the 15-state suite.

| Seed | Arm | Saved update-13 SHA-1 | Training episodes | Selection-suite pass / losses | Stage 5 confirmation net |
|---:|---|---|---:|---:|---:|
| 60 | R1 | `5b98ac7f808a36bf622befba79a025f9a3c39df7` | 104 | 15/15 / 0 | +0 |
| 60 | R2 | `37453b161d9d17d29570c6cbba40b6eb331a3dea` | 104 | 3/15 / 12 | -40 |
| 61 | R1 | `4f09c6d85306d38971c251171025d7930020c83f` | 104 | 15/15 / 0 | +0 |
| 61 | R2 | `844abc8d44758bf6da31606604758b1c78dc5c56` | 104 | 0/15 / 15 | -48 |
| 62 | R1 | `b64f93799f35827ff49e47934ee615ad62ab127e` | 104 | 15/15 / 0 | -1 |
| 62 | R2 | `d086a2479d8ab9ff02b87210634a4de5c1176aa8` | 104 | 3/15 / 12 | -33 |

| Arm | Final rolling episode return | Approximate KL | Gaussian action clip | Training LQR / residual / applied torque RMS (N·m) |
|---|---:|---:|---:|---:|
| R1 | 494–495 | 0.00151–0.00186 | 31.1–33% | 0.314–0.326 / 0.356–0.361 / 0.453–0.485 |
| R2 | 486–489 | 0.00243–0.00404 | 27.8–30.7% | 1–1.11 / 1.39–1.42 / 1.56–1.68 |

Training cells are ranges across the three seeds at update 13.

### Paired recovery effects

| Subset | LQR pass | R1 seed nets | R1 mean net / SD | R2 seed nets | R2 mean net / SD |
|---|---:|---|---:|---|---:|
| All | 60/80 | -1, +1, -1 | -0.42 / 1.44 pp | -54, -60, -45 | -66.25 / 9.44 pp |
| Nominal | 16/16 | +0, +0, +0 | +0.00 / 0.00 pp | -16, -16, -16 | -100.00 / 0.00 pp |
| Inward | 32/32 | +0, +0, +0 | +0.00 / 0.00 pp | -30, -32, -18 | -83.33 / 23.66 pp |
| Outward | 12/32 | -1, +1, -1 | -1.04 / 3.61 pp | -8, -12, -11 | -32.29 / 6.51 pp |
| Moderate outward | 12/16 | -1, +1, -1 | -2.08 / 7.22 pp | -8, -12, -11 | -64.58 / 13.01 pp |
| Stress outward | 0/16 | +0, +0, +0 | +0.00 / 0.00 pp | +0, +0, +0 | +0.00 / 0.00 pp |

| Primary arm | Mean difference (pp) | Between-seed SD (pp) | 95% paired t interval (pp) |
|---|---:|---:|---:|
| R1 | -0.42 | 1.44 | [-4.00, +3.17] |
| R2 | -66.25 | 9.44 | [-89.69, -42.81] |

Seed nets are ordered 60, 61, 62. Percentages use the number of states in that subset. The intervals use the three training seeds with two degrees of freedom. State replays within a seed are repeated measurements on a fixed grid. The small seed count limits inference.

### Individual physical outcomes

| Seed | Arm | Survived | Mean / max peak X | Mean outward addition | Final signed / abs. X | Signed final-window bias | Position RMS | Pitch RMS / max | Outside 100 mm |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| — | LQR | 80/80 | 74.8 / 172.5 mm | 20.6 mm | -1.0 / 30.9 mm | -0.8 mm | 61.3 mm | 0.009° / 7.74° | 0.73 s |
| 60 | R1 | 80/80 | 77.6 / 174.9 mm | 22.7 mm | -22.3 / 39.4 mm | -17.3 mm | 62.1 mm | 0.013° / 7.61° | 0.73 s |
| 60 | R2 | 80/80 | 142.6 / 219.3 mm | 62.0 mm | -127.4 / 127.4 mm | -99.7 mm | 103.7 mm | 0.043° / 5.65° | 1.97 s |
| 61 | R1 | 80/80 | 78.4 / 174.7 mm | 22.9 mm | +27.9 / 43.7 mm | +21.8 mm | 63.8 mm | 0.006° / 7.76° | 0.77 s |
| 61 | R2 | 80/80 | 197.1 / 303.2 mm | 94.1 mm | +192.3 / 192.3 mm | +149.4 mm | 132.6 mm | 0.025° / 7.78° | 2.70 s |
| 62 | R1 | 80/80 | 76.7 / 174.9 mm | 22.4 mm | -13.4 / 34.4 mm | -10.4 mm | 62.0 mm | 0.012° / 7.69° | 0.74 s |
| 62 | R2 | 80/80 | 134.1 / 223.9 mm | 55.9 mm | -108.4 / 108.4 mm | -86.5 mm | 102.1 mm | 0.086° / 5.79° | 2.10 s |

Additional outward excursion uses signed X along the start offset. Absolute peak includes excursions on either side. Final-window quantities use up to the last 250 observed samples. Time beyond the cap counts the observed 10 ms samples. Early termination shortens that window.

| Seed | Arm | LQR term RMS | Requested residual RMS | Realized correction RMS | Actual applied RMS | Network / sum clipping | Actuator saturation | Wheel unload / support / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| — | LQR | 0.248 | 0.000 | 0.000 | 0.248 N·m | 0.00% / 0.00% | 0.040% | 0 / 0 / 0 |
| 60 | R1 | 0.271 | 0.117 | 0.117 | 0.242 N·m | 0.00% / 0.00% | 0.000% | 0 / 0 / 0 |
| 60 | R2 | 0.810 | 0.771 | 0.771 | 0.186 N·m | 1.29% / 0.00% | 0.000% | 0 / 0 / 0 |
| 61 | R1 | 0.292 | 0.149 | 0.149 | 0.244 N·m | 0.00% / 0.02% | 0.020% | 0 / 0 / 0 |
| 61 | R2 | 1.078 | 1.023 | 1.023 | 0.237 N·m | 0.00% / 0.02% | 0.020% | 0 / 0 / 0 |
| 62 | R1 | 0.259 | 0.105 | 0.105 | 0.237 N·m | 0.92% / 0.00% | 0.000% | 0 / 0 / 0 |
| 62 | R2 | 0.882 | 0.849 | 0.849 | 0.198 N·m | 2.67% / 0.00% | 0.000% | 0 / 0 / 0 |

Torque columns use N·m per wheel. The baseline term for a residual policy is LQR evaluated on that policy's visited state. Realized correction is measured actuator torque minus this baseline term. Saturation uses measured force and the 7.999 N·m reporting threshold.

### Outward braking

| Seed | Arm | Pass | First-cycle speed drop | Mean additional outward X | Speed reached or reversed | Median time among events | Capped recovery time | Time outside | Residual sign with X / speed |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| — | LQR | 12/32 | +23.76 mm/s | 51.2 mm | 32/32 | 0.42 s | 0.42 s | 1.81 s | — / — |
| 60 | R1 | 11/32 | +22.45 mm/s | 52.8 mm | 32/32 | 0.43 s | 0.44 s | 1.83 s | 49.2% / 47.3% |
| 60 | R2 | 4/32 | +14.70 mm/s | 98.4 mm | 32/32 | 0.67 s | 0.78 s | 2.89 s | 28.7% / 3.1% |
| 61 | R1 | 13/32 | +23.39 mm/s | 51.9 mm | 32/32 | 0.42 s | 0.43 s | 1.94 s | 49.9% / 46.6% |
| 61 | R2 | 0/32 | +20.49 mm/s | 125.2 mm | 19/32 | 0.38 s | 2.66 s | 2.90 s | 24.7% / 4.3% |
| 62 | R1 | 11/32 | +21.11 mm/s | 54.2 mm | 32/32 | 0.46 s | 0.46 s | 1.85 s | 48.7% / 44.5% |
| 62 | R2 | 1/32 | +12.89 mm/s | 100.4 mm | 32/32 | 0.99 s | 1.05 s | 3.20 s | 39.9% / 17.6% |

A positive first-cycle speed drop means early braking. Speed recovery is the first projected torso speed below or equal to 0.020 m/s, including reversals. The capped timing assigns five seconds to misses. Residual sign columns count a positive signed product on each observed cycle. The measured velocity change supplies the physical braking evidence.

![Position, longitudinal velocity and pitch on two outward starts](stage6/recovery_trajectories.svg)

![Torque decomposition at seed 61](stage6/torque_decomposition.svg)

## Reproducibility and limitations

The final replay includes 1,113 graded episodes and 560 stored primary trajectories. Selected-best policies added 480 replays. For a selected update-13 alias, the corresponding final records serve both roles. The original LQR comparator reproduced the preflight state-by-state outcomes. The analysis verified the torque identity, all stored initial generalized states, the state-by-state gain/loss identity, and the final checkpoint aliases. All accepted trajectories had valid evidence.

- [Sequential pilot ledger and child logs](../runs/stage6_execution.qdbo463m/summary.json)
- [Per-state results and optimizer diagnostics](../runs/stage6_execution.qdbo463m/evaluation/evaluation.json)
- [Gain and regression state IDs and seed-level statistics](../runs/stage6_execution.qdbo463m/evaluation/paired_analysis.json)
- [Replay, figure and report SHA-256 inventory](../runs/stage6_execution.qdbo463m/evaluation/evidence.sha256)

From the repository root with the existing WSL2 RL environment:

```bash
unset PYTHONPATH
export MUJOCO_GL=disable PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv-rl/bin/python -m scripts.run_stage6
review=$(mktemp -d /tmp/wlstage6-review.XXXXXX)
.venv-rl/bin/python -m docs.stage6.evaluate runs/stage6_execution.qdbo463m/summary.json "$review/replay"
```

The action limits bound the command contribution on this fixed MuJoCo model. The three-seed results apply to the chosen reward, resets, gains and observation timing. Hardware transfer, model uncertainty, and the closed-loop region of attraction remain unmeasured.

## Interpretation and recommendation

**R1** gained one moderate-outward success and lost two LQR successes
across the three seeds. It preserved all nominal and 15-state selection
successes. It increased mean outward excursion in all three seeds and
rescued none of the stress-outward starts. The point estimate remains
close to LQR and the seed interval includes both losses and gains.

**R2** gained zero LQR failures and lost 159 LQR successes across the
three seeds, including all 48 nominal trials. Early checkpoints selected
on the unchanged 15-state suite scored 56–61/80 on the new suite, while
the fixed-budget checkpoints scored 0–15/80. Every primary episode
survived, and all 280 strict PPO failures crossed the position cap.
Torque saturation, wheel unloading and contact events cannot account
for the R2 nominal regressions observed here.

Across the final 2.5 seconds of each R2 policy's 80 primary trajectories,
the normalized dot product of the LQR and requested residual torque
series was below −0.9999 in every seed. This calculation uses
`sum(LQR × residual) / sqrt(sum(LQR²) × sum(residual²))` without centering.
The baseline terms were 0.696–1.062 N·m RMS, while the combined applied
torque was 0.022–0.029 N·m RMS. The opposing terms accompanied large
persistent signed X offsets. This describes the visited trajectories
and leaves the cause of the learned cancellation open.

The next controlled test should change the objective to penalize
persistent residual cancellation during settled balance, holding the
action envelope fixed within the comparison. Measure whether the
change preserves LQR's nominal restoring response and improves
outward excursion on fresh frozen states.

**B. Revise the residual objective or action envelope.**
