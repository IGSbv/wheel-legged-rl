# Stage 9C startup-hold demonstrator specification, version 1

The approved expert is the isolated rate-regulated H controller with
the 0.170 N·m position cap. The authority granted here covers startup
off-target holds and uses the existing symmetric ±8 N·m wheel interface,
100 Hz control and unchanged 500 Hz posture/physical loop. The outgoing
actuator command is generated autonomously by H. The O controller and
noncausal optimizer tapes are outside the approved demonstration source.

The post-gate pilot contains four distinct signed starts and command
schedules, all strictly passing. The starts and full schedules are
disjoint from the historical, diagnostic, development, and independent
cases and the Stage 9A training partition. The evidence contains no
future train/validation split and is too small to measure retrospective
student quality. A future corpus should version the scenario matrix,
hash the expert source and settings, preserve both signs and retain
whole-trajectory grouping through fit and validation. Keep the frozen
Stage 9C independent cases out of the corpus and model selection.

At tick k record the pre-action observation, qpos/qvel, current causal
reference, the expert's startup state and blend, six Stage 9A features,
normalized action, and actual per-wheel torque. The observed physical
fields for the five following substeps are outcomes associated with
the action, excluded from model inputs. Include initial-state and
command provenance, timing, checksum, contact outcomes and complete
strict grading. Preserve failed attempts as separate analysis evidence.
Each accepted example must replay the timing and reproduce the action
given the recorded causal state. Discovery of a failed attempt must
leave its verdict and original trace available.

The original six features alone are insufficient. Starting from
identical six feature values [0, 0, 0.0625, 0, 0, 0], an armed static
hold at time 0.40 s and a matched steady travel state require +0.3944
and +0.1400 N·m respectively. The traveling case has equal actual and
reference speed 0.140625 m/s and wheel speed 1.5625 rad/s. Its rolling
discrepancy is zero, and both cases have legacy blend zero. For the
isolated H law append the expert's current startup-hold blend, a
unitless scalar in [0,1] that vanishes outside the active mode. When
the blend is positive the reference is stationary, so the existing
velocity-error feature supplies the actual velocity used by H. Keep
the current reference and latch auxiliary fields in the audit trace.
This proposal describes sufficient inputs for this feedback law,
with no claim about future neural tracking quality.

[Post-gate protocol](../../runs/stage9c_recovery.RjFaYovq/demonstration_examples/protocol.json) ·
[Manifest with per-attempt metrics and aligned examples](../../runs/stage9c_recovery.RjFaYovq/demonstration_examples/manifest.json) ·
[Expert implementation](controller.py)
