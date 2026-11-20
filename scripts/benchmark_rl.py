"""Benchmark RL env throughput and resource usage.

Measures:
  * sim steps per wall-clock second for 1, 4, 8, 16 DummyVecEnv parallel
    environments (random action baseline + SB3 PPO rollout baseline),
  * CPU %, process RSS (MB), optional GPU VRAM (MB).

No model training; this exists to pick the n_envs used in training.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil

os.environ.setdefault("MUJOCO_GL", "disable")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rl.envs import WheelLeggedBalanceEnv

# Optional imports
try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    _HAS_SB3 = True
except Exception:
    _HAS_SB3 = False


def _gpu_mb():
    if not _HAS_TORCH or not torch.cuda.is_available():
        return None
    return torch.cuda.memory_allocated() / 1024**2


def _rss_mb():
    return psutil.Process().memory_info().rss / 1024**2


def benchmark_env(n_envs: int, n_sim_steps_total: int = 10000):
    """Random-action vectorised rollout; returns steps/sec per env and aggregate."""
    def make():
        return WheelLeggedBalanceEnv()

    if _HAS_SB3:
        vec = DummyVecEnv([make for _ in range(n_envs)])
    else:
        raise RuntimeError("stable-baselines3 required for benchmark")

    obs = vec.reset()
    steps_per_env = n_sim_steps_total // n_envs
    actions = np.zeros((n_envs, 1), dtype=np.float32)

    cpu_start = psutil.cpu_percent(interval=None)
    t0 = time.perf_counter()
    rss_before = _rss_mb()
    gpu_before = _gpu_mb()

    for _ in range(steps_per_env):
        # random policy
        actions = np.random.uniform(-1.0, 1.0, size=(n_envs, 1)).astype(np.float32)
        obs, rew, dones, infos = vec.step(actions)

    t1 = time.perf_counter()
    cpu_end = psutil.cpu_percent(interval=None)
    rss_after = _rss_mb()
    gpu_after = _gpu_mb()

    total_steps = steps_per_env * n_envs
    wall = t1 - t0
    steps_per_s = total_steps / wall
    per_env = steps_per_s / n_envs

    vec.close()

    return dict(
        n_envs=n_envs,
        total_steps=total_steps,
        wall_s=wall,
        steps_per_s=steps_per_s,
        steps_per_s_per_env=per_env,
        cpu_pct=max(cpu_start, cpu_end),
        rss_mb_delta=rss_after - rss_before,
        rss_mb_after=rss_after,
        gpu_mb_delta=(gpu_after - gpu_before) if gpu_before is not None else None,
    )


def benchmark_ppo_rollout(n_envs: int, n_steps: int = 1024):
    """Full PPO rollout (collection + update) for one iteration on CPU."""
    def make():
        return WheelLeggedBalanceEnv()
    vec = DummyVecEnv([make for _ in range(n_envs)])
    model = PPO(
        "MlpPolicy", vec,
        policy_kwargs=dict(net_arch=[64, 64]),
        n_steps=n_steps,
        batch_size=64,
        learning_rate=3e-4,
        verbose=0,
        device="cpu",
    )
    rss_before = _rss_mb()
    t0 = time.perf_counter()
    model.learn(total_timesteps=n_envs * n_steps, progress_bar=False)
    t1 = time.perf_counter()
    rss_after = _rss_mb()
    vec.close()
    return dict(
        n_envs=n_envs,
        total_steps=n_envs * n_steps,
        wall_s=t1 - t0,
        steps_per_s=n_envs * n_steps / (t1 - t0),
        rss_mb=rss_after - rss_before,
    )


def main():
    print("=" * 72)
    print(f"WheelLegged-RL RL benchmark")
    print(f"CPU logical cores: {psutil.cpu_count()}")
    print(f"system RAM (GB): {psutil.virtual_memory().total / 1e9:.1f}")
    if _HAS_TORCH:
        print(f"torch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  device: {torch.cuda.get_device_name(0)}")
    print("=" * 72)

    print("\nRandom-policy vectorised rollout (10000 sim steps total per config):")
    print(f"{'n_envs':>6s} {'wall s':>8s} {'steps/s':>10s} {'per env':>10s} {'cpu %':>7s} {'RSS MB':>8s}")
    results = []
    for n in [1, 4, 8, 16]:
        try:
            r = benchmark_env(n, 10000)
            results.append(r)
            print(f"{n:>6d} {r['wall_s']:>8.3f} {r['steps_per_s']:>10.1f} "
                  f"{r['steps_per_s_per_env']:>10.1f} {r['cpu_pct']:>7.1f} {r['rss_mb_after']:>8.0f}")
        except Exception as e:
            print(f"  {n} envs FAILED: {e}")

    best = max(results, key=lambda r: r["steps_per_s"])
    print(f"\nBest random-rollout throughput: n_envs={best['n_envs']} @ {best['steps_per_s']:.1f} steps/s")

    print("\nFull PPO training iteration (1024 steps/env, MLP [64,64], CPU):")
    print(f"{'n_envs':>6s} {'wall s':>8s} {'steps/s':>10s} {'RSS +MB':>9s}")
    for n in [1, 4, 8]:
        try:
            r = benchmark_ppo_rollout(n, n_steps=1024)
            print(f"{n:>6d} {r['wall_s']:>8.3f} {r['steps_per_s']:>10.1f} {r['rss_mb']:>9.0f}")
        except Exception as e:
            print(f"  {n} envs PPO FAILED: {e}")


if __name__ == "__main__":
    main()
