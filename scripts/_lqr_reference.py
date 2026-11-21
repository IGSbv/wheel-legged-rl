"""Evaluate LQR on the fixed 15-state held-out suite for Stage 1 reference."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from pathlib import Path
from rl.envs import WheelLeggedBalanceEnv
from rl.policies import LQRPolicy
from controllers.balance_controller import BalanceGains
from rl.heldout_suite import heldout_v2_states, HELDOUT_SUITE_V2_FINGERPRINT
from rl.heldout_rollout import run_heldout_episode
from rl.success_criteria import evaluate_episode, VERDICT_SUCCESS

REPO = Path("/home/sbv/projects/wheel-legged-rl")

env = WheelLeggedBalanceEnv()
lqr = LQRPolicy(gains=BalanceGains())
def policy(obs):
    return np.asarray(lqr.predict(obs), dtype=np.float32)

t0 = time.perf_counter()
results = []
for state in heldout_v2_states():
    roll = run_heldout_episode(env, state, policy)
    res = evaluate_episode(roll.trace)
    results.append({
        "state_name": state.name,
        "init_pitch_deg": state.init_pitch_deg,
        "init_pitch_rate_rad_s": state.init_pitch_rate_rad_s,
        "init_x_offset_m": state.init_x_offset_m,
        "passed": res.passed, "verdict": res.verdict, "reasons": res.reasons,
        "n_steps": roll.n_steps,
        "terminated": roll.terminated, "truncated": roll.truncated,
        "total_reward": roll.total_env_reward,
        "peak_x_m": roll.peak_x_m,
        "rms_pitch_window_deg": roll.rms_pitch_window_deg,
        "rms_actuator_force_Nm": roll.rms_actuator_force_Nm,
    })
wall = time.perf_counter() - t0

# Aggregate
n = len(results)
passes = sum(1 for r in results if r["passed"])
agg = {
    "fingerprint": HELDOUT_SUITE_V2_FINGERPRINT,
    "n_episodes": n,
    "pass_rate": passes / n,
    "peak_x_m_max": max(r["peak_x_m"] for r in results),
    "peak_x_m_mean": float(np.mean([r["peak_x_m"] for r in results])),
    "rms_pitch_window_deg_rms": float(np.sqrt(np.mean([r["rms_pitch_window_deg"]**2 for r in results]))),
    "rms_actuator_force_Nm_rms": float(np.sqrt(np.mean([r["rms_actuator_force_Nm"]**2 for r in results]))),
    "wall_seconds": wall,
    "per_state_summary": [
        {"name": r["state_name"], "passed": r["passed"], "verdict": r["verdict"],
         "n_steps": r["n_steps"],
         "peak_x_m": r["peak_x_m"],
         "rms_pitch_window_deg": r["rms_pitch_window_deg"],
         "rms_actuator_force_Nm": r["rms_actuator_force_Nm"]}
        for r in results
    ],
}
out = REPO / "runs" / "stage1_lqr_reference.json"
out.write_text(json.dumps(agg, indent=2, default=str))

print(f"LQR reference on 15-state v2 suite:")
print(f"  pass_rate       = {passes}/{n} ({passes/n*100:.1f}%)")
print(f"  peak_x_max      = {agg['peak_x_m_max']*1000:.1f} mm")
print(f"  rms_pitch_win   = {agg['rms_pitch_window_deg_rms']:.4f} deg")
print(f"  rms_applied_tau = {agg['rms_actuator_force_Nm_rms']:.4f} Nm")
print(f"  wall            = {wall:.1f} s")
print(f"saved to {out}")
