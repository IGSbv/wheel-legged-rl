# Milestone 2.3G Stage 9G — Noise-robust startup-hold speed regulation

## Checkpoint plan

- [x] Verify and selectively checkpoint Stage 9F.
- [x] Reconstruct the signed noisy failures and measure the warmed 100 Hz dynamics.
- [x] Define isolated treatments and freeze the development and independent cases.
- [x] Pass regression and exact historical replay, then select on development.
- [x] Apply the historical release gate and run the independent frozen references.
- [x] Regrade physical evidence independently and reconcile the release decision.

## Preservation and provenance

The selective Stage 9F checkpoint is `76e2f53`. The existing Stage 9F manifest verified all 1,434 entries, including the corrected `reconciled_v2` ledger and its independent review. Its protocol fingerprint is `da40b41a16ada3304606a9a2c5aac4a720503e2a313118fd1fa1051bc04ae939`. The independent reviewer also compared all 866 pre-correction and corrected parity/development rows, confirming that the repaired reversal field changed no strict verdict. The three archived Stage 9D policies and paired Stage 9A backbones were authenticated through the original release checker. The experimental code lives under `docs/stage9g/`. The historical controller, posture, MJCF, raw policies, evaluation code and frozen thresholds retain their original identities.

The installed review-agent skill is used for read-only review. The existing WSL2 virtual environments supply MuJoCo and the project's test wrappers. The checkpoint list records the plan for the available interface.

[Stage 9F estimation report](longitudinal_velocity_estimation_stage9f.md) · [Stage 9E robustness report](hold_recovery_robustness_stage9e.md) · [Stage 9C H expert](recovery_feasibility_stage9c.md) · [Stage 9D frozen students](targeted_hold_imitation_stage9d.md) · [Stage 9F checksum verification](../runs/stage9g_control.AJROpIZ2/stage9f_audit.log)

## Root cause and physical distance budget

At every tick the controller receives the raw float32 measurement after perturbation or timestamp buffering. The grader uses the true MuJoCo state. For the Stage 9E known positive and negative cases, the archived H expert armed from `±40.7 mm` of initial position error. The strict hold started at the scheduled zero-speed command, 2.00/2.10 s. All reported hold durations in the table are relative to that boundary.

| Signed H case | Position at scored hold | Distance to 10 mm band | Required mean over 7.50 s | True mean inward first second | Late peak speed and minimum margin | Persistent speed | Joint position and speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Positive, clean | +37.13 mm | 27.13 mm | 3.62 mm/s | 9.293 mm/s | 9.292 mm/s, +0.708 mm/s | 0.00 s | 2.93 s |
| Negative, clean | −36.70 mm | 26.70 mm | 3.56 mm/s | 9.077 mm/s | 9.075 mm/s, +0.925 mm/s | 0.00 s | 2.95 s |
| Positive, 2 mm/s noise | +37.129 mm | 27.129 mm | 3.617 mm/s | 9.171 mm/s | 10.762 mm/s, −0.762 mm/s | 2.36 s | 2.97 s |
| Negative, 2 mm/s noise | −36.404 mm | 26.404 mm | 3.521 mm/s | 9.007 mm/s | 10.378 mm/s, −0.378 mm/s | 2.74 s | 2.92 s |

The noise-driven 14/6 late speed excursions all preceded entry into the position band on the known pair. The torque-step RMS during scored position convergence was 0.183/0.193 N·m, and after position entry it was 0.217/0.206 N·m while true speed stayed within the band. That separates visible command oscillation from the strict physical loss. Peak pitch remained 1.713/1.715°, with bilateral load minima above 36.79 N. The original desired speed was 9.35 mm/s, leaving 0.65 mm/s of nominal setpoint margin. Actual speed and target speed differ because of coupled dynamics.

The 40 archived Stage 9F independent noisy H failures include 24 stationary holds and 16 hold-to-motion trials. At the scored hold boundary, the net travel required was 14.58–41.60 mm for holds and 35.86–47.44 mm for departures. The bare mean speed requirement was thus 1.94–5.55 mm/s and 4.78–6.33 mm/s, respectively. The latter gives a real motivation to check position settling before accepting the smallest cap. First-second actual mean inward speed reached about 9.89 mm/s. Peak true late speed reached about 14.98 mm/s at 5 mm/s feedback noise. Every archived strict loss was a speed failure. Some Stage 9F speed excursions also occurred after position first entered tolerance. The distance arithmetic bounds average travel and omits acceleration, undershoot and settling.

[Authenticated signed-trace reconstruction and numerical model](../runs/stage9g_control.AJROpIZ2/root_cause.json)

## Control signs and warmed dynamics

At a held reference, define `e = x_measured − x_ref`, `P = clip(14e, ±0.170)`, and `v_H = −0.055P`. The existing H supplement is `b·clip(P − 2.24e + 24(v_measured − v_H), ±0.36)` per wheel. It is combined with the original LQR and the separate Stage 8.1 hold supplement before the physical ±8 N·m wheel limit. The Stage 8.1 supplement is zero during initial startup hold. Positive symmetric command drives negative longitudinal velocity. A warm 10 ms central difference near the origin measured −5.586 mm/s of one-step velocity change and −0.000893 rad of pitch change per positive N·m on each wheel.

At full activation with the supplement unclipped, the same-state velocity derivative is `26.16 + 24 = 50.16 N·m/(m/s)`. The setpoint shaping leaves both terms in place. The original active inner position slope is 32.48 N·m/m, while the large-error plateau has zero local position derivative. For a capped target the new intermediate slope is 14 N·m/m between target clipping and P clipping. The target leaves clipping at 8.44/9.74/11.04 mm for V65/V75/V85, below the 12.14 mm P cutoff. The original inner slope returns near zero. When the supplementary torque clips, the local position and velocity feedback slopes revert to the baseline LQR terms. The one-time latch still uses the strict measured-error threshold `|e| > 34 mm` and linear 0.40 s ramp.

The tangent model finite-differences a warmed 10 ms MuJoCo cycle in generalized displacement and velocity, with the original nominal model and posture. At the zero-error warm point the position pole is 0.99201 with −0.802/s decay and the slower pitch-coupled real pole is 0.97206 with −2.834/s decay. The oscillatory pitch-coupled pair has about 1.21 Hz frequency and −3.28/s decay. A 50 mm reference offset probes the clipped restoring plateau as an affine frozen point. The near-neutral translation pole represents the absence of local X restoring slope on the plateau. A sagittal pair decays at about −3.56/s with 1.23 Hz frequency. These are local measurements about two feedback branches.

The direct measurement-to-torque derivative was 50.16 N·m/(m/s) in both probes. At the 50 mm point the closed-loop noise-to-speed magnitude was about 0.35 at 10 Hz and 0.286 at 20 Hz. The corresponding noise-to-torque gains were about 41 and 60 N·m/(m/s). The pitch gain from injected wheel torque was about 0.00366 and 0.00106 rad/N·m at those frequencies. The independently linearized plateau predicts about 8.95 mm/s of inward speed for R and about 7.40/7.95/8.49 mm/s for V65/V75/V85 under the same approximation. There is a stable local pitch response and substantial direct high-frequency torque response. Real noisy speed then crosses a tight band while upright. Delay and strong-feedback sensitivity are separately tested in matched trajectories.

## Isolated experimental designs

R is the original H class. V65, V75 and V85 leave `P` and all feedback gains fixed and replace only the internal restoring target with `clip(v_H, ±0.0065/0.0075/0.0085 m/s)`. The full-activation restoring offset at the position plateau is `|P| + 24|v_target|`, which changes from 0.3944 N·m to 0.326/0.350/0.374 N·m. These caps govern the target passed to the feedback law. MuJoCo supplies actual speed in both the model verification and rollout grading. The signed action is exactly historical wherever the startup supplement is inactive or unchanged.

The contingent G law gives a continuous, piecewise smooth recovery target. Its cap grows from 6.5 to 7.5 mm/s across 37–65 mm of current absolute measured error with a cubic smoothstep and flat endpoint slopes. Target clipping retains the inner-law kink near the target. It reads neither future commands nor scoring times. It is authorized only if all fixed caps are ineligible and development demonstrates competing joint-position and speed outcomes. Damping adjustment remains outside the first comparison. The independent local model predicted only a small change in nominal plateau speed for startup damping of 20 or 18 instead of 24 with the original target, while direct gain and dynamic feedback both change.

## Frozen cases and gates

The final protocol SHA-256 is `36a57ad23a00129eb64d383c07ec589535540e50b1f1d190458be0ca89635995`. There are 48 new starts, disjoint in full initial generalized coordinates and independently disjoint in complete schedules from all historical Stage 9A–9F records. The 16 development cases cover four holds and two departures per sign, plus signed braking and disturbed reversal. Independent cases include 12 holds, eight departures, six braking cases, and six reversal, return or disturbance cases. The standalone holds declare unchanged-position commands at the planned ticks. This yields the same held references and grading boundary as a zero-speed command, while producing a distinct complete schedule. All startup scoring windows allow the original 7.50 s plus at least 0.50 s of persistence.

The fixed-cap sweep comprises 256 new trials and 40 known diagnostics for 296 total. Development tape seed 977121 is distinct from confirmation tapes 977321 and 977359. The old diagnostic tapes and profiles remain development-only. A controller has 112 independent trials including all 32 clean cases, 16 cases at each noise SD on both tapes, and the same 16 with clean 10 ms delay. Noise is applied only to measured longitudinal velocity. Buffer delay supplies sample `max(0,k−1)` at tick `k` and the current causal command remains live. The frozen H controllers and all three existing neural students use the same starts and paired tapes. That is 560 confirmations if a candidate qualifies.

Development requires at least four net strict gains among the 24 noisy startup-recovery pairs, with gains in both signs, no lost baseline success, no joint-settle misses, and no unacceptable physical margin change. Among otherwise eligible methods, rank by strict gains, the smaller signed gain count, fewer late physical speed excursions, then the smallest target change. Independent confirmation applies the same preservation checks and asks for four additional strict passes within 64 matched noisy comparisons, of which 40 are startup-recovery trials. Gains must occur in both signs. Prespecified maximum matched deterioration is 0.30° peak pitch, 0.40 N·m peak wheel torque or 3 N minimum wheel load. Each case still uses the full original physical grader, including the original hold, braking and tracking deadlines, pitch, contact and saturation checks. These requirements apply alongside zero physical invalidity and historical preservation.

[Full frozen protocol, limits and model fingerprint](stage9g/protocol_v1.json)

## Development and nomination

All 296 fixed-arm trials ran in canonical MuJoCo. The fixed-cap sweep reproduced the noisy speed failure and isolated a strict recovery gain at 2 mm/s. The 5 mm/s condition retained the original four non-startup passes with every fixed cap. The primary counts below exclude already exposed Stage 9E and Stage 9F diagnostic profiles.

| Controller | Clean | 2 mm/s | 5 mm/s | Clean 10 ms | Signed new recovery gains | Late speed excursions removed |
|---|---:|---:|---:|---:|---:|---:|
| R | 16/16 | 5/16 | 4/16 | 16/16 | — | — |
| V65 | 16/16 | 15/16 | 4/16 | 16/16 | +5 positive, +5 negative | 778 |
| V75 | 16/16 | 13/16 | 4/16 | 16/16 | +4 positive, +4 negative | 621 |
| V85 | 16/16 | 6/16 | 4/16 | 16/16 | +1 positive, +0 negative | 398 |

The sealed rank nominated V65. It introduced zero strict losses in development. Its worst required joint hold settled in 7.00 s versus 5.57 s for original H over the same new-case cohort. The largest matched increase in peak torque was 0.050 N·m, the greatest drop in minimum wheel load was 0.093 N, and peak pitch showed zero matched increase. There were no invalid records, actuator saturation, unloading, unintended support or falls. V75 also met the development threshold and ranked second on signed strict gains. No replacement nomination was made after the historical gate. The contingency for G did not trigger and D was outside the executed study.

In the known signed Stage 9E 2 mm/s pair, V65 moved both trajectories from strict failure to strict pass. True persistent speed settled immediately at the scored hold boundary in both, while joint settling changed from 2.97/2.92 s to 3.93/3.89 s. Minimum late speed margin improved from −0.762/−0.378 to +0.883/+1.022 mm/s. Full-episode torque-step RMS remained about 0.210/0.206 N·m in both arms. The treatment improved true speed margin with the strong instantaneous noise gain still present. The 5 mm/s results show that target shaping alone did not remove the stronger disturbance.

[Sealed development ledger](../runs/stage9g_control.AJROpIZ2/development/summary.json) · [Nomination and signed ranking](../runs/stage9g_control.AJROpIZ2/nomination.json)

## Historical replay and the blocked release

All 448 requested baseline replays matched their historical trajectories in their supported witness schemas. They covered the original 54 Stage 9A profiles for H, LQR and all three BC backbones, 12 Stage 9C hold and 12 nominal profiles, 32 Stage 9D independent profiles, 50 Stage 9E clean/negative-control and 24 delayed cases, and 32 Stage 9F clean and 16 delayed cases. The original clocks and grades were preserved, including 442 strict passes and six known baseline failures. Among these, 232 are H traces and 216 are LQR or BC traces.

Before nomination, the review explicitly added the two known lengthy Stage 9B holds which the Stage 9C expert had recovered. Their source and exact schedule were frozen separately under SHA-256 `b819b3c0388c8c392163342edea9edc81c3c3b66be928e1c52d5e7ad3e718b49`. This preserves proven recovery conditions that demand longer inward travel than the new development suite. It did not change the candidate grid, nomination order or independent profiles.

| Classical H on archived long hold | Speed R | Speed V65 | Joint R | Joint V65 | Strict result |
|---|---:|---:|---:|---:|---|
| Positive | 0.35 s | 0.28 s | 6.49 s | 7.80 s | Pass → fail |
| Negative | 0.33 s | 0.27 s | 6.65 s | 8.03 s | Pass → fail |

At the scored hold boundary, V65 still needed 61.276/61.314 mm of inward travel, equivalent to 8.170/8.175 mm/s over the deadline. Actual travel by 7.50 s was 59.048/57.395 mm, leaving +12.229/−13.920 mm to the target. Original H reached +4.161/−4.948 mm at the same deadline. V65's post-deadline true-speed slack improved from +0.343/+0.570 to +1.896/+2.124 mm/s. Pitch peaks, maximum torque and minimum wheel loads were identical within each signed pair. Both V65 failures were due to slower position correction with the speed criterion satisfied. This is the physical release blocker.

The initial long-hold authentication encountered a recorder-schema discrepancy. The newer general archive records nine fields per physics substep and the Stage 9C diagnostic recorder captured 12. Both original H routes were replayed with all 12 fields and matched archived state, commands, controls, contacts, and physical grades exactly. The raw four compact trials and the mismatch record are preserved. Both V65 outcomes were regraded from the first saved trials.

The nominated controller stopped at this essential preservation gate. The remaining 232 candidate historical trials and the independent V65 trials were withheld. Original H and the frozen neural references remained eligible for the unaffected independent characterization.

[Historical replay ledger](../runs/stage9g_control.AJROpIZ2/historical/summary.json) · [Long-hold freeze](../runs/stage9g_control.AJROpIZ2/long_hold_gate.json) · [Signed preserved attempts and detailed baseline parity](../runs/stage9g_control.AJROpIZ2/long_hold/summary.json) · [Preservation decision](../runs/stage9g_control.AJROpIZ2/long_hold_gate_result.json)

## Independent frozen-reference results

The new independent suite was run for original H and the three frozen neural students, with 112 matches per reference controller. V65 was excluded by the preservation gate. These 448 trials characterize the baseline and do not estimate an independent treatment effect.

| Frozen controller | Clean | 2 mm/s | 5 mm/s | Clean 10 ms | Total strict passes |
|---|---:|---:|---:|---:|---:|
| H | 32/32 | 13/32 | 12/32 | 16/16 | 73/112 |
| Student 72 | 32/32 | 13/32 | 12/32 | 16/16 | 73/112 |
| Student 73 | 32/32 | 13/32 | 12/32 | 16/16 | 73/112 |
| Student 74 | 32/32 | 13/32 | 12/32 | 16/16 | 73/112 |

The same 156 strict failures all arose from persistent true-speed settling in the startup holds and departures. Braking and disturbed-motion cases passed at both noise levels. The two tapes yielded a 19/32 failure count per controller at 2 mm/s and 20/32 at 5 mm/s. Verdicts agreed case by case across the four references. Every episode completed. There was no actuator saturation, unloading, unintended support or invalid evidence. Peak pitch was 1.879°, peak physical wheel torque 2.623 N·m, and minimum left/right wheel loads 33.219/33.216 N. The peak position error was 68.613 mm. The per-trial records include true and measured generalized observations, reference and action clock, every substep contact and torque witness, and the unchanged physical verdict. The explicit restoring-speed diagnostic applies to the classical H routes.

[Independent baseline ledger and raw traces](../runs/stage9g_control.AJROpIZ2/baseline_confirmation/summary.json)

## Classical control timing

For each of R and V65, 4,000 warmed calls were measured under both serial and same-core load. Both signed noisy H input histories were replayed without advancing the plant within the timed call. Timed actions matched precomputed deterministic actions on the same input sequences. The serial condition pinned one controller process to logical CPU 0 with one Torch intra-op, inter-op and BLAS thread on the existing AMD Ryzen 7 7840HS WSL2 machine. The load condition pinned two arithmetic workers to the same core. The measured window includes the predictor and control-law overhead. It excludes MuJoCo integration, telemetry serialization and model loading.

| CPU condition | Controller | p50 µs | p99 µs | p99.9 µs | Maximum µs | >5 ms | >10 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Serial | R | 29.429 | 96.037 | 243.177 | 434.099 | 0 | 0 |
| Serial | V65 | 37.245 | 168.738 | 507.129 | 970.776 | 0 | 0 |
| Same-core load | R | 29.593 | 143.421 | 419.179 | 806.385 | 0 | 0 |
| Same-core load | V65 | 35.797 | 169.926 | 384.433 | 9,568.067 | 1 | 0 |

Median V65 overhead was 7.82 µs serial and 6.20 µs under load. At the worst loaded V65 wall-clock observation the process spent 1.816 ms on CPU. The checkpointed neural timings remain in Stage 9F and the Stage 9G per-trial ledgers. These finite software samples support cost comparison under the stated conditions.

[Serial timings and raw samples](../runs/stage9g_control.AJROpIZ2/timing_serial/summary.json) · [Loaded timings and raw samples](../runs/stage9g_control.AJROpIZ2/timing_load/summary.json)

## Regression, fingerprints and figures

The full physics suite passed 71 tests. The full RL suite passed 267, including nine Stage 9G tests. The nine Stage 9G tests were rerun after the preflight ledger/tape corrections. Stage 9C through Stage 9F checksum manifests passed again after the experiment. The canonical MJCF SHA-1 is `d02d7cb752932885ad48cf8edb38c6b4ddd80252` and the compiled model SHA-256 is `e6c5f70fa6933ada33eb7b2823f3592e617714172c58610b36978b5f1717f364`. The protocol records every relevant source file and archive digest. The checkpoint audit binds students 72–74 to their original backbones 66–68.

The preflight reviewer identified a development tape label and incomplete ledger validation. Both were corrected before any candidate simulations. The new fingerprint sealed the same cases, tapes, grader and law, with only the execution source hash changing. The 448 saved original-controller trajectories were authenticated under the corrected ledger envelope without altering their raw files.

[Physics suite](../runs/stage9g_control.AJROpIZ2/physics.log) · [RL suite](../runs/stage9g_control.AJROpIZ2/rl.log) · [Final targeted tests](../runs/stage9g_control.AJROpIZ2/targeted_final.log) · [Original archives rechecked](../runs/stage9g_control.AJROpIZ2/historical_final_audit.log) · [Frozen neural checkpoint identities](../runs/stage9g_control.AJROpIZ2/stage9d_checkpoint_audit.json) · [Historical metadata revision](../runs/stage9g_control.AJROpIZ2/historical_ledger_revision.json)

- [True speed and desired restoring target near the scored velocity band](../runs/stage9g_control.AJROpIZ2/figures/late_speed.svg)
- [Signed noisy trajectories, position band, torque, pitch and wheel loads](../runs/stage9g_control.AJROpIZ2/figures/known_noisy_holds.svg)
- [Speed-margin and position-convergence trade-off](../runs/stage9g_control.AJROpIZ2/figures/speed_position_tradeoff.svg)
- [Original H versus V65 on the two historical regressions](../runs/stage9g_control.AJROpIZ2/figures/long_hold_preservation.svg)
- [Paired strict development outcomes](../runs/stage9g_control.AJROpIZ2/figures/development_strict.svg)
- [Independent frozen-reference outcomes](../runs/stage9g_control.AJROpIZ2/figures/confirmation_strict.svg)
- [Machine-readable summary](../runs/stage9g_control.AJROpIZ2/report_metrics.json)

## Independent evidence review

The independent reviewer authenticated and regraded all 1,196 primary traces, covering 2,280,910 controller ticks and 11,404,550 physical substeps. The review independently regenerated the raw sensor tapes and delayed observations, reconstructed signed H actions from measured state, verified drive and contact witnesses, and reproduced every verdict and signed gain. It also verified all 448 exact archival paths and both supplemental detailed original H paths. V65 changed 4,424 action ticks across the two long holds. The maximum trajectory X difference was 10.393 mm and peak same-timestamp torque difference 0.0411 N·m. All 16,000 timing samples and the sampled deadline counts also reconciled. The independent evidence gate passed. The controller preservation gate failed for the two position deadlines reported above.

[Read-only reviewer report](../runs/stage9g_control.AJROpIZ2/read_only_review.yDaOrUB3/review.md) · [Independent physical regrade](../runs/stage9g_control.AJROpIZ2/read_only_review.yDaOrUB3/physical.log) · [Independent timing regrade](../runs/stage9g_control.AJROpIZ2/read_only_review.yDaOrUB3/timing.log) · [Machine-readable release decision](../runs/stage9g_control.AJROpIZ2/decision.json) · [Final evidence checksums](../runs/stage9g_control.AJROpIZ2/evidence.sha256)

## Reproduction

Use the repository root and its existing WSL2 virtual environments. The following commands authenticate and regrade the completed run without simulating new candidate trials.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run=runs/stage9g_control.AJROpIZ2
sha256sum -c "$run/evidence.sha256"
.venv-rl/bin/python -c 'from docs.stage9g import protocol; print(protocol.load()["sha256"])'
PYTHONPATH=. .venv-rl/bin/python "$run/read_only_review.yDaOrUB3/physical_audit.py" baseline_confirmation long_hold historical development
.venv-rl/bin/python "$run/read_only_review.yDaOrUB3/timing_audit.py"
```

For a fresh isolated repeat, reserve a new directory with `mktemp -d runs/stage9g_replay.XXXXXXXX`, record the tests and the historical audit in the preflight logs, and use `docs.stage9g.diagnostics`, then the `historical`, `development` and `pick` commands from `docs.stage9g.execute`. Copy the reviewed `preflight_review.md` for the exact same frozen source. Freeze the archived long-hold inputs with `docs.stage9g.long_hold_preservation freeze`. The `docs.stage9g.reconcile_long --collect` path records compact attempts and detailed R parity directly. The baseline-only confirmation command requires the independently documented NO-GO gate. Collision-safe outputs prevent overwriting these saved results.

## Scientific limitations

The candidate's strict gains were measured against one new development noise tape and known diagnostics. Its independent gain remains unmeasured after the historical losses. The 5 mm/s failures persisted in the development sweep. Slowing an already distance-limited hold can lose the joint deadline even when the measured true-speed margin increases. The current tests isolate one observation channel and one measurement-cycle offset, separately. These results concern the frozen MuJoCo plant and the tested ranges. The tangent dynamics characterize local behavior and the software latency results are finite measurements.

## Release decision

**NO-GO for a replacement H expert.** V65 passed the development nomination gate and increased true speed margin on mild-noise cases in both directions. It lost both established long-hold successes at the unchanged 7.50 s joint-settling deadline. V65 was excluded from independent confirmation. The original H expert and Stage 9D checkpoints remain the validated controllers. No demonstration specification was produced.

**Recommendation B.** A useful control improvement exists but requires further robustness replication. A separately frozen study should bring the long-hold distance requirement into the development gate before assessing the mild-noise gain on unseen starts.
