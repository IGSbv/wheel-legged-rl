# Stage 9B prior-art comparison

The audited trees were read in temporary WSL checkouts. Source code, models,
assets and experiment configurations stayed in those checkouts. The comparison
below records implemented behavior and separates it from repository claims.

## A. Wheel-Legged-Gym

Commit `c354431e5633eb98d9663fa3fbe444201d2de383`, BSD-3-Clause. The
base configuration runs 4,096 Isaac Gym environments with 48 policy steps per
rollout, 5 ms simulation steps, decimation 2 and 20 s episodes. The 27-input
current actor features include angular velocity, projected gravity, the
velocity/yaw/height command, joint state and previous actions. A learned
5-frame history encoder regresses a three-dimensional velocity latent. It is
velocity estimation rather than action imitation. An asymmetric critic sees
ground-truth velocity and other simulator variables. The actor and critic are
ELU MLPs of 128×64×32 and 256×128×64, with initial std 0.5, adaptive
1e−3 LR, target KL 0.005, clip 0.2, five epochs and four minibatches.
[Base config and optimizer](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/c354431e5633eb98d9663fa3fbe444201d2de383/wheel_legged_gym/envs/base/legged_robot_config.py)

The runtime rescales physical terms, uses joint PD or virtual-model leg
control and clips effort after mapping the six actions. Velocity and yaw
tracking use exponential errors. Height, posture, contacts, effort, action
rate and jerk also enter the objective. Command and terrain curricula use
training reward summaries at reset. The visible player and zero-action
environment checks do not implement independent checkpoint acceptance.
Its simulated actuators, history encoder and privileged critic require
different infrastructure from our six-feature, one-N·m-scaled-output actor.
[Runtime, buffers and commands](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/c354431e5633eb98d9663fa3fbe444201d2de383/wheel_legged_gym/envs/base/legged_robot.py)

## B. Wheel-Legged-Lab

Commit `e61bfe1fb05aac638ba33e41f91b4eddf3c3c1e7`. The root license
is Apache-2.0 and Isaac Lab-derived files retain BSD-3-Clause SPDX notices.
The flat task has 4,096 environments, 48 steps per rollout and a 100 Hz
controller. Active observation terms include base velocities, gravity,
velocity/yaw/height commands, actual and virtual-leg state, wheels and
previous actions. The six normalized virtual-model actions set swing,
length and wheel speed per side before effort clipping. Its 256×128×64
ELU actor and critic use normalization and an initial Gaussian std of 0.3.
The RSL-RL configuration lists adaptive 3e−4 LR, KL 0.01 and clip 0.2.
[Environment and controls](https://github.com/zyicome/Wheel-Legged-Lab/blob/e61bfe1fb05aac638ba33e41f91b4eddf3c3c1e7/source/wheel_legged_robot/wheel_legged_robot/tasks/manager_based/wheel_legged_robot/wheel_legged_flat_env_cfg.py) ·
[PPO configuration](https://github.com/zyicome/Wheel-Legged-Lab/blob/e61bfe1fb05aac638ba33e41f91b4eddf3c3c1e7/source/wheel_legged_robot/wheel_legged_robot/tasks/manager_based/wheel_legged_robot/agents/rsl_rl_ppo_cfg.py)

The staged runner implements flat locomotion, recovery, terrain and jumping,
using minimum iterations and consecutive rolling training-metric passes.
The flat gates include task-specific command coverage, tracking, joint
margin and saturation. It preserves checkpoints and stops on exhaustion.
Weight-only transfer leaves optimizer and iterations fresh, while full
continuation loads runner state. The weight-only path transfers actor and
critic. It does not establish a BC action parity claim. Adopt the staged
release process and failure preservation, with independent evaluation and
new critic initialization for our attribution.
[Gate definitions](https://github.com/zyicome/Wheel-Legged-Lab/blob/e61bfe1fb05aac638ba33e41f91b4eddf3c3c1e7/scripts/rsl_rl/staged_training_config.json) ·
[Transfer and stage logic](https://github.com/zyicome/Wheel-Legged-Lab/blob/e61bfe1fb05aac638ba33e41f91b4eddf3c3c1e7/scripts/rsl_rl/train.py)

## C. mybotV1

Commit `60b417f2e424ecfbb66b0c7ae93f8117c43f6b44`. The examined tree
has no license text. ROS package metadata says BSD without a variant.
MuJoCo balance uses 69 observations with history, separate ±20 N·m wheel
commands, fixed legs, ±0.05 rad initial tilt and zero velocity. Its alive,
tilt, XY drift, yaw and effort objective is stationary. Navigation uses
117 inputs and ten actions including leg position targets, randomized
0.8–2 m goals and terms for progress, directional speed, heading and goal
proximity. Arrival evaluation counts a single radius crossing. The
later settle task adds deceleration and a close/slow target latch, with
different dwell criteria. Its separate LQR handoff is a hybrid policy.
[Balance](https://github.com/MickyasTA/mybotV1-DRL-BASED/blob/60b417f2e424ecfbb66b0c7ae93f8117c43f6b44/src/urdf_and_meshes_of_the_robot/scripts/balance_env_mujoco.py) ·
[Navigation and settling](https://github.com/MickyasTA/mybotV1-DRL-BASED/blob/60b417f2e424ecfbb66b0c7ae93f8117c43f6b44/src/urdf_and_meshes_of_the_robot/scripts/nav_env_mujoco.py) ·
[Arrival evaluator](https://github.com/MickyasTA/mybotV1-DRL-BASED/blob/60b417f2e424ecfbb66b0c7ae93f8117c43f6b44/src/urdf_and_meshes_of_the_robot/scripts/nav_eval.py)

Its separate 64×64 tanh actor/critic optimizes PPO/GAE with a learnable
Gaussian, running scales and parallel MuJoCo collection. The parallel
default is 24 workers ×128 steps. It preserves the terminal observation
for timeout bootstrapping and ranks best by rolling training return.
Adopt explicit post-arrival hold metrics and correct timeout handling.
Its CPU use supports benchmarking locally, without transferring worker
counts, sensor dimensions, task thresholds or reward coefficients.
[PPO](https://github.com/MickyasTA/mybotV1-DRL-BASED/blob/60b417f2e424ecfbb66b0c7ae93f8117c43f6b44/src/urdf_and_meshes_of_the_robot/scripts/ppo_balance.py) ·
[Parallel collection](https://github.com/MickyasTA/mybotV1-DRL-BASED/blob/60b417f2e424ecfbb66b0c7ae93f8117c43f6b44/src/urdf_and_meshes_of_the_robot/scripts/ppo_parallel.py)

## D. B2W-RL

Commit `ad82b971bf69a84170f027035c1e2e3bf97e4ef9`. No license file was
found. The Isaac Lab hybrid task for the mechanically different roughly
60 kg B2-W concatenates 40 inputs including velocities, gravity, leg
positions/velocities, wheel speeds and command. It combines 12 leg
position and four wheel-velocity actions with scales 0.5 rad and
10 rad/s. Planar body-velocity and yaw exponential rewards use 0.25
scales. Wheel-engagement reward is proportional to commanded speed
times mean absolute wheel rotation, even when this rotation does not
produce torso travel. The action-rate, orientation and standstill terms
are separated. The CUDA RSL-RL config defaults to 2,048 environments,
24 steps, 512×256×128 ELU networks, std 1.0, five epochs, four minibatches,
adaptive 1e−3 LR and KL 0.01.
[Reward, observation and actions](https://github.com/LauraMQuiros/b2w-rl/blob/ad82b971bf69a84170f027035c1e2e3bf97e4ef9/b2w_hybrid_env.py) ·
[Optimizer configuration](https://github.com/LauraMQuiros/b2w-rl/blob/ad82b971bf69a84170f027035c1e2e3bf97e4ef9/train_b2w_hybrid.py)

## E. Stable-Baselines3

Checked the official guidance and release v2.9.2 at
`0cdcd200deef06b9ad0af72f6ddfb07c06c6df39`, MIT. The guidance
recommends continuous-action normalization, custom-environment checks,
separate deterministic test environments, multiple seeds and careful
handling of truncation. The actual on-policy collector stores the
sampled Gaussian latent and old log probability while passing a separate
clipped action to its Box environment. Truncated transitions bootstrap
from the terminal observation. PPO computes the clipped ratio from the
stored sample. This precedent supports explicit latent accounting with an
unchanged physical action adapter. Our actor/anchor and telemetry extend
the objective without importing an incompatible default policy.
[Official guidance](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html) ·
[Immutable collector](https://github.com/DLR-RM/stable-baselines3/blob/0cdcd200deef06b9ad0af72f6ddfb07c06c6df39/stable_baselines3/common/on_policy_algorithm.py) ·
[Immutable PPO objective](https://github.com/DLR-RM/stable-baselines3/blob/0cdcd200deef06b9ad0af72f6ddfb07c06c6df39/stable_baselines3/ppo/ppo.py)

## Decision matrix

| Technique | Decision | Stage 9B application |
|---|---|---|
| Command-relative actual body tracking, A and D | ADAPT | Use torso X and world X speed relative to the unchanged moving reference, with measured local scales. |
| Position hold and deceleration distinction, C | ADOPT | Preserve the planner's target and grade speed, overshoot and persistent settling separately. |
| Weight-only transfer and stage gates, B | ADAPT | Require exact BC actor parity, fresh critic/optimizer, and production gates bound to intact evidence. |
| Timeout bootstrap and separated deterministic evaluation, C and E | ADOPT | Bootstrap only genuine time limits and use frozen independent physical suites. |
| Latent Gaussian scoring with separate Box adapter, C and E | ADAPT | Preserve real samples and density, use a measured fixed narrow noise and report physical clipping. |
| Large GPU populations, Isaac assets, VMC targets, D and A/B | REJECT | Keep four local MuJoCo environments, a scalar torque command and unchanged model. |
| Wheel-motion proxy for successful travel, D | REJECT | Judge torso translation, speed and wheel loading. |
| Adaptive per-arm command or terrain curriculum, A and B | DEFER | Freeze matched task exposure for this first comparison. |
| Privileged critic, velocity encoder and extra histories, A/B | DEFER | Use the shared six causal physical coordinates. |
| Return-only checkpoint ranking and proximity crossing, C | REJECT | Rank secondary checkpoints on separate physical development cases, retain fixed-budget primary. |
| Online LQR handoff, C | REJECT | All learned trajectories are autonomous with direct neural actuation. |
| New normalization fitted during PPO, B/C | REJECT | Preserve the BC engineering scales exactly. |
