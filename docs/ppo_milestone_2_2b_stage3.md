# Milestone 2.2B Stage 3 — Replication and robustness

## Protocol frozen before training

Stage 2 source checkpoint is `d47fe8c`. Historical training and evaluation
artifacts remain at their original paths. Stage 3 adds five matched seeds
(45–49) to the two existing arms, for ten fresh jobs requesting 150,000
transitions apiece. All settings affecting learning stay fixed. The only
arm difference is fixed engineering observation scaling. The trainer saves
post-update checkpoints at 53,248 and 151,552 transitions. Per-environment
SB3 Monitor CSVs preserve individual episode returns and lengths.

The original 15-state selection suite remains the sole selection criterion.
The 36-state Stage 2 suite is a compatibility check. Stage 3 uses the new
64-state robustness suite for its primary comparison. Its frozen canonical
state-table SHA-256 is
`e961a96afe7b124750f866ba1da8978251da883d983ec8d20948245cb99dd2a4`.
The model, reward, action timing, and physical success grader are unchanged.
The exact qpos, qvel and labels are in
[stage3_robustness_v1.json](../rl/configs/stage3_robustness_v1.json).

| 32-state group | Pitch | Absolute initial torso X | Pitch rate | Wheel axle longitudinal speed | Target tread slip |
|---|---|---|---|---|---|
| Nominal | ±2°, ±4° | ±35 mm | ±0.12 rad/s | ±0.12 m/s | 0 |
| Stress | ±5°, ±6° | ±65 mm | ±0.28 rad/s | ±0.26 m/s | ±0.025 m/s, sign of pitch rate |

Each pitch crosses both position, pitch-rate and speed signs. The velocity
construction sets axle vertical velocity to zero and uses the wheel point
Jacobian to initialize rolling or the prescribed small slip. Initial wheel
loads were 40.56–46.25 N for nominal and 48.15–56.48 N for stress, with
maximum contact penetration of 0.439 and 0.712 mm respectively. All states
were finite, inside joint limits and supported by both wheels without body
contact. Nominal is moderate within the validated planar model, although its
velocity starts are outside PPO's training reset distribution. Stress is
a stronger out-of-distribution challenge. Both groups use the same physical
thresholds and remain separate in analysis.

The primary comparison uses final checkpoints at 151,552 transitions, paired
by training seed. The five new pairs are the replication cohort. All eight
pairs provide a combined descriptive estimate. The 32-state nominal and
stress rates are reported separately, with equal weighting in the combined
64-state rate. Stage 2 policies, new policies and LQR are evaluated only
after all new training and selection decisions are frozen. The robustness
outcomes cannot feed back into selection, reset definitions or hyperparameters.
