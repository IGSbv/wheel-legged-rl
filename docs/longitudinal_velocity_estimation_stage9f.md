# Milestone 2.3F Stage 9F — Causal longitudinal velocity estimation

## Checkpoint plan

- [x] Authenticate and selectively checkpoint Stage 9E.
- [x] Reproduce the two known noisy-velocity failures using the original tapes.
- [x] Freeze the estimation candidates and confirmation criteria.
- [x] Validate the raw bypass and execute matched development.
- [x] Seal the development selection, run independent confirmation, and verify the physical traces and timing.

## Historical preservation

Stage 9E source and reports are preserved at Git checkpoint `4cec74e`. The audit verified all 1,601 Stage 9E files and all 1,110 Stage 9D files listed in their checksum manifests. The experiment loads the original Stage 9D correction checkpoints for seeds 72–74 and their paired Stage 9A backbones 66–68. The checkpoint audit records the per-model hashes. The canonical MJCF digest is `d02d7cb752932885ad48cf8edb38c6b4ddd80252` (SHA-1). The compiled nominal model SHA-256 is `e6c5f70fa6933ada33eb7b2823f3592e617714172c58610b36978b5f1717f364`.

The comparison uses the frozen H expert and all three frozen students. Controller gains, 34 mm latch, model, torque limits, physical grading and model weights were unchanged. Stage 9F source lives in its own namespace outside the historical source hash roots. The original WSL2 environments were retained. The four controllers were paired on starts, commands and noise. The three seeds represent separate trained controllers. Evaluated trajectories and noise tapes are repeated conditions for each seed.

[Stage 9E robustness report](hold_recovery_robustness_stage9e.md) · [Stage 9D frozen actor report](targeted_hold_imitation_stage9d.md) · [Stage 9C H expert](recovery_feasibility_stage9c.md) · [Stage 9A frozen BC backbones](command_imitation_stage9a.md)

## Reconstruction of the two signed failures

For `stage9e_hold_positive_02` and `stage9e_hold_negative_02`, all four controllers reproduced the archived clean and velocity-only 2 mm/s noise runs exactly apart from wall-clock timing. All eight clean runs passed. All eight noisy runs failed only the persistent stop-speed deadline. The latch state was unchanged. The noise was applied to the measured longitudinal-velocity channel at 100 Hz. The physical grader evaluated true MuJoCo position, velocity and the five underlying 500 Hz substeps.

On the archived noisy trajectories, the full-tape noise RMS was 2.018 and 1.944 mm/s for the positive and negative starts. Lag-one correlations were −0.008 and −0.044. The H expert's same-state shadow comparison yielded a 49.69–49.79 N·m/(m/s) effective gain across the full runs, and 50.16 N·m/(m/s) during the scored, fully activated hold. The two terms were +26.16 in baseline velocity feedback and +24.00 in the active startup damping. For students 72, 73 and 74 the scored gains were 44.44/44.50, 48.72/48.80 and 44.21/44.13 N·m/(m/s) respectively. Their base and learned correction both responded to the same noise. The exact shadow torque replay used the recorded pre-action state and reference and changed only the velocity measurement. This isolates immediate feedback propagation on recorded states.

In the two H trajectories, full-episode wheel-torque-step RMS rose from 0.0183/0.0182 to 0.2099/0.2061 N·m. The student's noisy range was approximately 0.173–0.203 N·m. Noise also increased the true pitch fluctuation in the 10–50 Hz band to approximately 0.0043–0.0048° RMS. Peak pitch changed by roughly 0.004–0.010°. In the three seconds following the one-second speed deadline, H's true speed peaked at 10.762/10.378 mm/s with 14/6 out-of-band samples, compared with 9.292/9.075 mm/s and zero such samples in clean trials. The noisy true persistent-speed times across H and the three students were 2.29–2.74 s, compared with zero for the clean runs. True joint position/speed settled at 2.90–2.99 s in the noisy runs, within the separate 7.50 s deadline. The recorded late true-speed excursions, small pitch oscillations, and strong immediate torque response explain the strict stop-speed failure with balance intact. The comparison does not identify a hardware sensor noise distribution.

[Reconstruction index](../runs/stage9f_estimation.4YngIktc/diagnosis/summary.json)

## Estimation adapter and analytical trade-off

At each 10 ms control tick, the Stage 9E measurement interface first resolves the causal delay buffer and adds the designated noise exactly once. Stage 9F optionally replaces only measured torso longitudinal velocity in observation index 3. Both neural channels, velocity tracking error and wheel-spin discrepancy, receive that same estimate through the unchanged feature builder. The H expert receives it in both baseline LQR and active hold damping. Wheel rate, position, pitch, pitch rate and reference commands remain independently available through the original inputs. In delay tests, the measurement comes from the previous tick, with the episode's first measurement reused at startup. The controller clock and reference continue at the current tick.

The adapter initializes to the first available measurement even when noisy. It stores one scalar accumulator, resets at episode boundaries and remains continuous through command changes. The accumulator is double precision, and only the input sent into the frozen action path is cast to the original float32. In raw mode the adapter returns the original controller factory. Filtered clean tests exercise the full estimator and its delay. No run uses future measurements or true state to initialize the estimator.

For the exponential estimator, let `alpha = 1 − exp(−dt/tau)` and `r = 1 − alpha`. The recurrence is `v_hat[k] = alpha·v[k] + r·v_hat[k−1]`. A unit step from the settled prior state produces `1 − r^(k+1)`. A one-tick disturbance produces `alpha·r^k`. Under independent white input noise the steady noise RMS ratio is `sqrt(alpha/(2−alpha))`, and the first-difference RMS ratio is `alpha/sqrt(2−alpha)`. The low-frequency group delay is `dt·r/alpha`. The steady error on a ramp of slope `a` is `−a·dt·r/alpha`.

| Estimator | Alpha | Noise RMS ratio | Noise-step RMS ratio | Low-frequency lag | First ≥90% step | Error at 0.1 m/s² |
|---|---:|---:|---:|---:|---:|---:|
| R, raw | 1.000000 | 1.000 | 1.000 | 0 ms | 0 ms | 0 mm/s |
| E5 | 0.864665 | 0.873 | 0.812 | 1.57 ms | 10 ms | −0.16 mm/s |
| E10 | 0.632121 | 0.680 | 0.541 | 5.82 ms | 20 ms | −0.58 mm/s |
| E20 | 0.393469 | 0.495 | 0.310 | 15.41 ms | 40 ms | −1.54 mm/s |

The step clock starts at the first changed sample. With 10 ms timestamp delay the low-frequency delay totals approximately 11.57, 15.82 and 25.41 ms, respectively. These estimates describe the input channel. Closed-loop braking and genuine velocity sign changes are evaluated from simulated motion.

Applying the estimators to the archived H input-noise sequences during the scored hold gave 1.749/1.659, 1.362/1.265 and 0.993/0.888 mm/s (positive/negative) compared with 2.006/1.915 mm/s raw. Applying the same recurrence to the clean recordings gave peak estimator lag errors of 0.898/0.884, 2.442/2.404 and 4.025/3.963 mm/s. These are fixed-trace estimates. The new rollouts independently test whether the resulting torque changes improve strict physical outcomes.

## Frozen protocol and decision rules

The development matrix used 10 new cases, five per sign covering startup hold, near-threshold startup, hold departure, braking and disturbance/reversal. Each ran clean and with 2 or 5 mm/s velocity-only noise. Six also ran at 10 ms delay. The two Stage 9E diagnostic profiles ran separately on original tape 951341. The matrix had 608 total runs across R, E5, E10, E20 and H/72/73/74. The new development tape was 966301.

Qualification required no instantaneous physical regression, no clean strict losses, at least one net strict gain on new noisy cases in at least two learned seeds, and gains on both signed recovery starts. The ranking put delayed losses first, then new-case strict gains, persistent-speed passes, and torque-step RMS using a 0.005 N·m tie bucket. The smaller time constant wins a remaining tie. The two prior failures cannot qualify an arm.

The independent split was frozen with full qpos/qvel, schedules, horizons, source fingerprints and unchanged physical thresholds before development. Its 32 new cases comprise 12 signed startup holds, eight departures, six braking cases and six reversal, return or disturbance cases. All 32 run clean. A fixed subset of 16 received each of two noise levels on independent tapes 966401 and 966419 and a separate clean 10 ms delay. This totals 112 trials per controller per method. A qualified nominee and R would receive 896 trials, followed by 370 filtered historical trials. With no nominee the released branch retains 448 independent raw trials. Starts and complete schedules are disjoint across both new splits and the recorded prior cases. The protocol retains all names and noise memberships.

Confirmation requires at least three net strict gains across 64 noisy pairs in at least two learned seeds, a nonnegative third seed, gains in both signed directions, and preservation of clean and historical passes and physical evidence. For unconditional GO, the paired 10 ms setting must also retain its historical and independent passes and physical constraints. A 20 ms delay remains archived exploratory context, separate from increased filter lag at 10 ms.

[Full frozen profiles, applicability, gates and fingerprints](stage9f/protocol_v1.json)

## Verification and source review

The 71 physics tests and 258 RL tests passed, including 10 Stage 9F tests. Raw bypass across 258 archived comparisons reproduced time, initial state, generalized trajectories, true and measured observations, actions, torque, contacts, substeps and strict verdict exactly.

Independent preflight reviewed the filter sign, units, scalar initialization, causal input split, whole-episode resets, unchanged physical grader, matched tapes, ranking and timing design. Independent evidence review found a Stage 9F summary key collision. The diagnostic estimate of reversal lag shared the legacy grader's `reversals` key. The source correction assigns it to `estimator_reversal_delays`. The original traces and summaries were retained. The corrected source/protocol was sealed with the same cases, schedules, all methods, ranking rules and criteria. Development and parity were independently regraded from the preserved physical traces before release of selection. Results below use the corrected summaries.

[Preflight review](../runs/stage9f_estimation.4YngIktc/independent_preflight_review.txt)

The corrected protocol fingerprint is `da40b41a16ada3304606a9a2c5aac4a720503e2a313118fd1fa1051bc04ae939`. Regrading verified 432,792 parity and 1,143,744 development control intervals plus all five physics substeps per interval. The independent ledger comparison found the original estimator diagnostic value intact in all 866 rows. It restored nonempty original physical reversal records in 33 parity and 128 development rows. All other fields, including strict verdicts, reconciled.

[Original and corrected evidence identities](../runs/stage9f_estimation.4YngIktc/reconciled_v2/summary_revision.json) · [Regrade transcript](../runs/stage9f_estimation.4YngIktc/summary_regrade.log)

## Development outcome

**No estimator was nominated.** Across all 608 trials, all four methods produced the same strict verdict for each matched controller, scenario, noise level and tape. Each controller scored 10/10 clean, 6/10 at each noise level, 6/6 at 10 ms delay and 0/2 on the two original Stage 9E diagnostic cases, under every estimator. Both signed hold and hold-to-movement development profiles missed only the persistent speed deadline under velocity noise. Both near-threshold, both braking and both disturbance profiles passed at each level. No approach changed latch activation or caused reactivation. All runs completed without actuator saturation, unloading, unintended contact or invalid evidence.

| Method | Clean | 2 mm/s noise | 5 mm/s noise | Clean 10 ms | Known noisy holds | Live estimate RMS at 2 / 5 mm/s | Torque-step RMS at 2 / 5 mm/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| R | 40/40 | 24/40 | 24/40 | 24/24 | 0/8 | 1.980 / 4.949 mm/s | 0.1442 / 0.3630 N·m |
| E5 | 40/40 | 24/40 | 24/40 | 24/24 | 0/8 | 1.732 / 4.331 mm/s | 0.1142 / 0.2860 N·m |
| E10 | 40/40 | 24/40 | 24/40 | 24/24 | 0/8 | 1.387 / 3.443 mm/s | 0.0743 / 0.1827 N·m |
| E20 | 40/40 | 24/40 | 24/40 | 24/24 | 0/8 | 1.162 / 2.644 mm/s | 0.0435 / 0.1017 N·m |

Reported continuous aggregates are means of per-trajectory RMS values. The same pattern appeared at high frequency. At 5 mm/s noise, mean 10–50 Hz torque-step RMS fell from 0.3622 to 0.0993 N·m for E20. Mean absolute live estimation error fell from 3.951 to 2.108 mm/s. Signed mean bias stayed close to zero under those tapes (0.0202–0.0209 mm/s). The minimum development wheel load was 33.85 N and peak pitch was 2.123°. The physical balance and contact gates were preserved during the development tests.

The table below records actual persistent speed-settling time for the two known holds. The 1.00 s deadline applies to each case independently.

| Controller | Positive R | Positive E5 | Positive E10 | Positive E20 | Negative R | Negative E5 | Negative E10 | Negative E20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H | 2.36 | 2.36 | 2.31 | 2.33 | 2.74 | 2.74 | 2.29 | 2.12 |
| 72 | 2.30 | 2.30 | 2.30 | 2.32 | 2.74 | 2.29 | 2.12 | 2.12 |
| 73 | 2.36 | 2.30 | 2.32 | 2.33 | 2.29 | 2.29 | 2.12 | 2.12 |
| 74 | 2.36 | 2.36 | 2.32 | 2.33 | 2.74 | 2.74 | 2.29 | 2.12 |

E20 lowered mean torque-step RMS from 0.190 to 0.055 N·m in those holds. Negative-start speed settling improved by up to 0.62 s. The earliest filtered persistent-speed settling was still 2.12 s. E5 added less delay but also produced less noise attenuation. E10's intermediate settings yielded the same pass/fail pattern. This is evidence of reduced measurement error and actuation oscillation without a strict recovery benefit. The recorded noise was broadband without evidence of isolated outliers that would justify an innovation clamp. No additional estimator was added.

### Delay safety and motion

The four distinct settings of raw instantaneous, filtered instantaneous, raw delayed and filtered delayed all ran in development. For the eight actual reversal crossings in each clean development condition, the estimate crossed a sustained 5 mm/s signed threshold 0 ms after true speed with R and E5, 10 ms with E10, and 10–20 ms with E20. With the 10 ms measurement buffer those differences were respectively 10, 10, 20 and 20–30 ms. These are estimator-to-live-state lags on each method's own trajectory. The historical grader retains its own physical reversal measurement.

Mean live estimation RMS in the delayed condition rose from 0.467 mm/s for R to 0.532, 0.705 and 1.086 mm/s for E5/E10/E20. During clean braking the corresponding mean error was 0, 0.147, 0.548 and 1.462 mm/s. In the delayed trials it was 0.941, 1.089, 1.495 and 2.420 mm/s. This shows compounding lag on genuine motion despite 24/24 matched development passes. No filtered 10 ms operating configuration was released. The prior Stage 9E exploratory 20 ms result remains a separate finding. H retained 8/24 strict passes and learned seeds 7–8/24.

[Development ledger](../runs/stage9f_estimation.4YngIktc/reconciled_v2/development/summary.json) · [Sealed selection](../runs/stage9f_estimation.4YngIktc/reconciled_v2/selection.json)

## Independent raw-baseline confirmation

The no-nominee branch executed all 448 predeclared independent runs. H and each student passed every clean profile and every matched clean 10 ms profile. Both noise tapes and both noise levels reproduced the signed stop-speed failure class. The independent matrix contains only R because no candidate reached the development gate. It establishes the frozen controller's baseline robustness and supplies no comparative estimate of a filter effect on unseen starts.

| Controller | Clean | 2 mm/s across both tapes | 5 mm/s across both tapes | Clean 10 ms | Total |
|---|---:|---:|---:|---:|---:|
| H | 32/32 | 12/32 | 12/32 | 16/16 | 72/112 |
| Student 72 | 32/32 | 12/32 | 12/32 | 16/16 | 72/112 |
| Student 73 | 32/32 | 12/32 | 12/32 | 16/16 | 72/112 |
| Student 74 | 32/32 | 12/32 | 12/32 | 16/16 | 72/112 |

There were 160 strict failures, all tagged `stop_speed`. Each controller missed 20 of 32 trials at each noise level. The recovery-specific 1.00 s deadline and 10 mm/s band were evaluated independently from the 7.50 s joint position/speed deadline. The original exact bypass gate covers all 54 Stage 9A profiles and all 32 Stage 9D independent profiles for each of the students. The conditional 370-trial filtered historical evaluation was therefore not triggered. Stage 9E's 10 ms records remain preserved as archived crossover evidence.

[Independent per-trial ledger, including every failure](../runs/stage9f_estimation.4YngIktc/reconciled_v2/confirmation/summary.json)

The failures were shared exactly across the H expert and all three learned seeds, in both directions and on both tapes. Per noise level across controllers, startup holds accounted for 48 failures and hold-to-movement profiles for 32. The noisy braking and reversal cases passed. Across all 448 trials, the minimum left/right wheel loads were 33.075/33.071 N, peak pitch was 2.177°, peak position-reference error was 70.420 mm and peak physical wheel torque was 2.609 N·m. The largest bounded neural correction was 0.400 N·m. Every trial ran to its full horizon. There were no saturation cycles, unloading, unintended support or invalid-evidence rows.

| Independent condition | Mean position RMS | Mean velocity RMS | Mean pitch RMS | Mean applied torque RMS | Mean torque-step RMS |
|---|---:|---:|---:|---:|---:|
| Clean | 17.82 mm | 8.69 mm/s | 0.253° | 0.0395 N·m | 0.0130 N·m |
| 2 mm/s noise | 19.45 mm | 9.02 mm/s | 0.275° | 0.1011 N·m | 0.1454 N·m |
| 5 mm/s noise | 19.61 mm | 9.10 mm/s | 0.283° | 0.2298 N·m | 0.3661 N·m |
| Clean 10 ms | 19.17 mm | 8.76 mm/s | 0.273° | 0.0506 N·m | 0.0215 N·m |

Coverage differs between clean and perturbation groups. These are descriptive averages over their frozen memberships. The paired comparisons use the same starting state, reference and input tape within a condition. The ledger retains full per-profile settling, position, velocity, actuation and contact metrics.

## Runtime and timing cost

Each timing block used 4,000 measured calls after 400 warmup calls. The scalar estimator was timed separately for E5/E10/E20. The full `predict` path was timed for raw and illustrative E5 for H and all three frozen students. E5 is the minimum nontrivial example and was not nominated. The full path includes observation adaptation, feature construction, latch update, inference and normalized action return. Physics, witness telemetry, serialization, rendering and model loading were outside the window. Both signs of the original noisy hold input corpus were replayed. Timed actions were checked at each call against the corresponding reproduced action.

The WSL2 AMD Ryzen 7 7840HS benchmark pinned execution to logical CPU 0, with one Torch intra-op, one inter-op and one BLAS thread. The loaded condition added two CPU-bound processes pinned to CPU 0. Peak resident memory was about 799 MiB. Raw wall and process times are available in the separate benchmark bundles. All estimator-only wall measurements include instrumentation overhead.

### Full controller wall time

| Load | Controller | Method | p50 ms | p99 ms | p99.9 ms | Max ms | >5 ms | >10 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| serial | H | R | 0.027 | 0.080 | 0.173 | 0.387 | 0 | 0 |
| serial | H | E5 | 0.028 | 0.118 | 0.351 | 0.678 | 0 | 0 |
| serial | 72 | R | 0.327 | 1.132 | 2.558 | 2.849 | 0 | 0 |
| serial | 72 | E5 | 0.314 | 0.933 | 2.360 | 11.911 | 1 | 1 |
| serial | 73 | R | 0.323 | 0.975 | 2.734 | 7.210 | 1 | 0 |
| serial | 73 | E5 | 0.307 | 0.834 | 2.052 | 5.517 | 1 | 0 |
| serial | 74 | R | 0.313 | 0.949 | 2.788 | 7.061 | 2 | 0 |
| serial | 74 | E5 | 0.329 | 0.935 | 3.216 | 6.364 | 2 | 0 |
| load | H | R | 0.027 | 0.133 | 0.253 | 0.342 | 0 | 0 |
| load | H | E5 | 0.028 | 0.156 | 0.331 | 1.437 | 0 | 0 |
| load | 72 | R | 0.355 | 1.444 | 10.596 | 15.013 | 12 | 7 |
| load | 72 | E5 | 0.350 | 1.331 | 10.543 | 12.006 | 7 | 6 |
| load | 73 | R | 0.344 | 1.340 | 10.416 | 23.140 | 9 | 7 |
| load | 73 | E5 | 0.341 | 1.056 | 5.369 | 33.787 | 5 | 3 |
| load | 74 | R | 0.338 | 1.287 | 9.787 | 11.757 | 11 | 2 |
| load | 74 | E5 | 0.350 | 1.359 | 10.141 | 11.887 | 10 | 6 |

### Scalar estimator wall time

| Load | Method | p50 µs | p99 µs | p99.9 µs | Max µs | >10 ms |
|---|---|---:|---:|---:|---:|---:|
| serial | E5 | 0.415 | 1.717 | 4.780 | 8.968 | 0 |
| serial | E10 | 0.415 | 1.089 | 1.559 | 11.737 | 0 |
| serial | E20 | 0.434 | 1.476 | 6.959 | 10.869 | 0 |
| load | E5 | 0.461 | 2.046 | 12.935 | 136.123 | 0 |
| load | E10 | 0.406 | 1.272 | 6.885 | 37.515 | 0 |
| load | E20 | 0.507 | 1.475 | 10.731 | 15.854 | 0 |

The scalar estimator was sub-microsecond at the median and recorded zero calls above 10 ms. The H full-call median increased by about 1.1 µs with E5 in both conditions. The separately run student blocks showed variation in both directions at the median. Under serial execution, one E5 call for seed 72 missed 10 ms. Under contention the student paths recorded 16 raw and 15 E5 deadline misses over 12,000 calls per method, including a maximum of 33.787 ms. Those finite samples do not establish a timing fix or a hard real-time bound.

[Serial timings, raw sample manifests and resource record](../runs/stage9f_estimation.4YngIktc/reconciled_v2/timing_serial/summary.json) · [Loaded timings and same-core process record](../runs/stage9f_estimation.4YngIktc/reconciled_v2/timing_load/summary.json)

## Figures and machine-readable results

- [True, measured and estimated velocity for both known noisy holds](../runs/stage9f_estimation.4YngIktc/reconciled_v2/figures/signed_velocity.svg)
- [Position/reference, torque-step oscillation and physical wheel loads](../runs/stage9f_estimation.4YngIktc/reconciled_v2/figures/hold_torque.svg)
- [Per-controller true persistent-speed settling against the frozen band](../runs/stage9f_estimation.4YngIktc/reconciled_v2/figures/persistent_speed.svg)
- [Physical reversal and braking estimation error](../runs/stage9f_estimation.4YngIktc/reconciled_v2/figures/reversal_lag.svg)
- [Strict noise success per controller and phase](../runs/stage9f_estimation.4YngIktc/reconciled_v2/figures/strict_success.svg)
- [Full-call serial and loaded latency distributions](../runs/stage9f_estimation.4YngIktc/reconciled_v2/figures/timing.svg)
- [Paired counts, continuous-error summaries, and physical extremes](../runs/stage9f_estimation.4YngIktc/reconciled_v2/report_metrics.json)

Every run ledger links to compressed per-tick true generalized state, reference, noisy measurement, actual estimator input and output, and the applied action. The contact evidence schema records all physical substeps with timestamp, bilateral force, pitch/tilt, actuator torque and contact flags, and records full qpos/qvel at 100 Hz. The diagnostic NPZ arrays also retain wheel speed, time-aligned torque components and power spectra.

## Independent final reconciliation

The read-only audit verified 1,314 trial records and 2,462,000 control ticks with 12,310,000 physical substeps. It regraded all 448 confirmation trials, matched all 258 parity trajectories exactly to the archived controls and regraded all 608 development trials including the 456 filtered trials. The independent reconstruction checked raw observation and estimator histories, exact contact and torque witnesses, latch timing, deterministic H torque across all applicable ticks and 4,189 loaded student actor output spot checks. Every run completed without physical invalidity or corruption. The timing reviewer also independently recomputed the distribution quantiles, CPU affinity and 10 ms deadline predicates from saved arrays. The corrected summary field names and measurement-to-physical-grade boundary reconciled.

[Read-only reviewer report](../runs/stage9f_estimation.4YngIktc/reconciled_v2/independent_review.5rVJyQg3/review.md) · [Independent physical audit](../runs/stage9f_estimation.4YngIktc/reconciled_v2/independent_review.5rVJyQg3/physical.log) · [Independent timing audit](../runs/stage9f_estimation.4YngIktc/reconciled_v2/independent_review.5rVJyQg3/timing.log) · [Final Stage 9D and 9E checksum verification](../runs/stage9f_estimation.4YngIktc/reconciled_v2/historical_final_audit.log)

## Reproduction

Run from `/home/sbv/projects/wheel-legged-rl` with the archived models and the frozen protocol JSON in place. This sequence regrades the existing evidence without rerunning physics.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=runs/stage9f_estimation.4YngIktc
released="$root/reconciled_v2"
sha256sum -c "$root/evidence.sha256"
.venv-rl/bin/python -m docs.stage9f.audit "$released" parity development confirmation preservation
```

For a fresh run of the final source and protocol, copy the authenticated preflight inputs into a new directory. The experiment software reconstructs the original tape cases and exact raw bypass before release. Existing traces and manifests remain intact. Timing and serialization hashes can differ across new executions.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
released=runs/stage9f_estimation.4YngIktc/reconciled_v2
run=$(mktemp -d runs/stage9f_replay.XXXXXXXX)
for name in physics.log rl.log physics.exit rl.exit historical_audit.log independent_preflight_review.txt; do
  cp "$released/$name" "$run/$name"
done
.venv-rl/bin/python -m docs.stage9f.diagnosis "$run/diagnosis"
for phase in parity release development selection confirmation preservation; do
  .venv-rl/bin/python -m docs.stage9f.execute "$phase" "$run"
done
.venv-rl/bin/python -m docs.stage9f.timing serial "$run"
.venv-rl/bin/python -m docs.stage9f.timing load "$run"
.venv-rl/bin/python -m docs.stage9f.report "$run"
.venv-rl/bin/python -m docs.stage9f.audit "$run" parity development confirmation preservation
```

[Final physics test output](../runs/stage9f_estimation.4YngIktc/reconciled_v2/physics_final.log) · [Final RL test output](../runs/stage9f_estimation.4YngIktc/reconciled_v2/rl_final.log) · [Model identities](../runs/stage9f_estimation.4YngIktc/reconciled_v2/stage9d_checkpoint_audit.json) · [Evidence checksums](../runs/stage9f_estimation.4YngIktc/evidence.sha256)

## Limitations

The study covers the frozen recovery starts, velocity-only noise tapes and fixed timestamp offsets. Noise amplitudes are experimental choices. They are not a calibrated hardware noise model. A time constant with improved continuous metrics did not meet the strict nomination threshold. There is consequently no independent filtered effect estimate or full filtered historical preservation result. The observed 20 ms degradation comes from the earlier Stage 9E study. Neither the development delay passes nor the measured scalar cost establish stability at greater delays or a hardware timing guarantee. The fixed three learned seeds support paired controller characterization inside these cases.

## Release decision

**NO-GO for adopting a velocity estimator.** The required new strict gains were zero in both signs and all learned seeds for every screened estimator. Every known noisy hold remained a strict failure despite much smoother applied torque. The original frozen controller remains the reference. The noisy persistent-speed limitation remains documented. [Machine-readable release decision](../runs/stage9f_estimation.4YngIktc/reconciled_v2/decision.json)

**Recommendation E.** Preserve the frozen Stage 9D neural controller. None of the three estimators improved strict recovery enough to qualify for independent filtered testing.
