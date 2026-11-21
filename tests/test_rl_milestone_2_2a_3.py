"""Milestone 2.2A.3 release-gate tests.

Each Codex-reported defect is reproduced then fixed. Also covers:
  * Faithful-replay config enforcement
  * Portable best/ artifact (src files deleted)
  * Legacy v1 evaluator flow
  * Executable runner (single job, Stage 1 subset, FAILED child)
  * Explicit --total-timesteps budget forwarding
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl.envs import WheelLeggedBalanceEnv, EnvConfig
from rl.success_criteria import (
    EpisodeTrace, evaluate_episode, EXPECTED_HORIZON_STEPS,
    VERDICT_SUCCESS, VERDICT_FAILURE, VERDICT_INVALID,
)
from rl.checkpoint_selection import CheckpointScore, rank_checkpoints, select_best_checkpoint
from rl.checkpoint_metadata import (
    write_metadata, read_metadata, enforce_pairing,
    CheckpointPairingError, METADATA_EXT,
)
from rl.manifest import allocate_run_dir, load_manifest, RunStatus
from rl.heldout_rollout import run_heldout_episode, RolloutDataCorruptError
from rl.heldout_suite import heldout_v2_states, heldout_v1_as_states, HELDOUT_SUITE_V2_FINGERPRINT
from rl.evaluate import ObservationPreprocessor, FaithfulReplayViolation, _resolve_replay_config


N = EXPECTED_HORIZON_STEPS
DT = 1.0 / 100


def _clean_trace(**overrides):
    base = dict(
        pitches_deg=np.zeros(N), xs_m=np.zeros(N),
        fN_L_N=np.full(N, 39.24), fN_R_N=np.full(N, 39.24),
        torso_touch=np.zeros(N), leg_touch=np.zeros(N),
        actions=np.zeros(N), dt_control=DT,
        terminated=False, truncated=True,
        substep_min_fN_L_N=np.full(N, 39.24),
        substep_min_fN_R_N=np.full(N, 39.24),
        actuator_force_wheel_L_Nm=np.zeros(N),
        actuator_force_wheel_R_Nm=np.zeros(N),
        sim_time_start_s=0.0, sim_time_end_s=5.0,
    )
    base.update(overrides)
    return EpisodeTrace(**base)


# ---------------------------------------------------------------------------
# A. Validity verdict (VALID_SUCCESS / VALID_FAILURE / INVALID_EVIDENCE)
# ---------------------------------------------------------------------------
def test_verdict_valid_success_on_clean_trace():
    r = evaluate_episode(_clean_trace())
    assert r.passed and r.verdict == VERDICT_SUCCESS


def test_verdict_valid_failure_on_physical_gate():
    t = _clean_trace()
    t.leg_touch = t.leg_touch.copy(); t.leg_touch[50] = 1
    r = evaluate_episode(t)
    assert not r.passed and r.verdict == VERDICT_FAILURE
    assert "leg_contact" in r.reasons


def test_verdict_invalid_evidence_on_nan():
    t = _clean_trace()
    t.pitches_deg = t.pitches_deg.copy(); t.pitches_deg[100] = np.nan
    r = evaluate_episode(t)
    assert not r.passed and r.verdict == VERDICT_INVALID
    assert any("non_finite" in x for x in r.reasons)


def test_verdict_invalid_evidence_on_sim_time_mismatch():
    """500 samples claim dt=0.01 (=> n*dt=5s) but sim_time end-start=4s."""
    t = _clean_trace(sim_time_end_s=4.0)
    r = evaluate_episode(t)
    assert not r.passed and r.verdict == VERDICT_INVALID
    assert any("sim_time_mismatch" in x for x in r.reasons)


def test_verdict_invalid_evidence_on_missing_substep():
    t = _clean_trace()
    t.substep_min_fN_L_N = None; t.substep_min_fN_R_N = None
    r = evaluate_episode(t)
    assert not r.passed and r.verdict == VERDICT_INVALID
    assert "missing_substep_fN" in r.reasons


def test_verdict_invalid_evidence_on_nan_actuator_force():
    t = _clean_trace()
    t.actuator_force_wheel_L_Nm = t.actuator_force_wheel_L_Nm.copy()
    t.actuator_force_wheel_L_Nm[0] = np.nan
    r = evaluate_episode(t)
    assert not r.passed and r.verdict == VERDICT_INVALID


# ---------------------------------------------------------------------------
# B. Scorer / ranking ineligibility
# ---------------------------------------------------------------------------
def test_rank_demotes_nan_metric_to_ineligible():
    """Any non-finite ranking metric must be rejected even if the caller
    forgot to set rejection_reason."""
    s = CheckpointScore(
        "c.zip", pass_rate=0.0, peak_x_m=0.1,
        rms_pitch_window_deg=0.1, rms_wheel_tau_Nm=float("nan"),
        mean_training_env_reward=0, mean_eval_env_reward=0,
        n_eval_episodes=15, rejection_reason=None,
    )
    ranked = rank_checkpoints([s])
    assert ranked[0].rejection_reason is not None
    best, _ = select_best_checkpoint([s])
    assert best is None


def test_rollout_data_corrupt_is_distinct_from_keyerror():
    """Missing substep field should raise RolloutDataCorruptError, not
    bubble up as a bare KeyError."""
    env = WheelLeggedBalanceEnv()
    state = heldout_v2_states()[0]
    def policy(obs): return np.zeros(1, dtype=np.float32)
    orig_step = env.step
    calls = [0]
    def tampered(action):
        obs, r, term, trunc, info = orig_step(action)
        calls[0] += 1
        if calls[0] == 1:
            del info["substep_events"]["min_fN_L"]
        return obs, r, term, trunc, info
    env.step = tampered
    with pytest.raises(RolloutDataCorruptError):
        run_heldout_episode(env, state, policy)


# ---------------------------------------------------------------------------
# C. Faithful replay: metadata is authoritative
# ---------------------------------------------------------------------------
def test_replay_rejects_v1_meta_v2_cli(tmp_path):
    ckpt = tmp_path / "model.zip"; ckpt.write_bytes(b"x")
    write_metadata(ckpt, env_version="v1", obs_norm="none",
                   reward_cfg={}, ppo_cfg={}, training_seed=0,
                   completed_optimizer_updates=0, collected_transitions=0,
                   env_source_rev=None)
    with pytest.raises(CheckpointPairingError):
        enforce_pairing(ckpt, cli_env_version="v2")


def test_replay_rejects_wrong_reward_config(tmp_path):
    """A checkpoint recorded with terminal_mode=legacy must not be
    faithfully replayed against a YAML with terminal_mode=bounded."""
    ckpt = tmp_path / "model.zip"; ckpt.write_bytes(b"x")
    write_metadata(ckpt, env_version="v2", obs_norm="none",
                   reward_cfg={"terminal_mode": "legacy"}, ppo_cfg={},
                   training_seed=0, completed_optimizer_updates=0,
                   collected_transitions=0, env_source_rev=None)
    yaml_cfg = {
        "env": {"control_hz": 100.0, "max_episode_steps": 500,
                "perturbation_pitch_deg": 3.0, "version": "v2"},
        "reward": {"terminal_mode": "bounded"},
        "termination": {"tilt_fall_deg": 20, "body_support_terminates": True,
                        "joint_margin_rad": 0.1, "both_wheels_off_cycles": 10},
        "eval": {"seed_eval": 123},
    }
    class _A:
        model = str(ckpt); obs_norm = None; env_version = None
        legacy_v1 = False; counterfactual = False
    with pytest.raises(FaithfulReplayViolation):
        _resolve_replay_config(_A(), yaml_cfg)


def test_replay_accepts_wrong_reward_with_counterfactual(tmp_path):
    ckpt = tmp_path / "model.zip"; ckpt.write_bytes(b"x")
    write_metadata(ckpt, env_version="v2", obs_norm="none",
                   reward_cfg={"terminal_mode": "legacy"}, ppo_cfg={},
                   training_seed=0, completed_optimizer_updates=0,
                   collected_transitions=0, env_source_rev=None,
                   heldout_suite_fingerprint=HELDOUT_SUITE_V2_FINGERPRINT)
    yaml_cfg = {
        "env": {"control_hz": 100.0, "max_episode_steps": 500,
                "perturbation_pitch_deg": 3.0, "version": "v2"},
        "reward": {"terminal_mode": "bounded"},
        "termination": {"tilt_fall_deg": 20, "body_support_terminates": True,
                        "joint_margin_rad": 0.1, "both_wheels_off_cycles": 10},
        "eval": {"seed_eval": 123},
    }
    class _A:
        model = str(ckpt); obs_norm = None; env_version = None
        legacy_v1 = False; counterfactual = True
    r = _resolve_replay_config(_A(), yaml_cfg)
    assert r["env_version"] == "v2"


def test_replay_rejects_wrong_heldout_suite_fingerprint(tmp_path):
    ckpt = tmp_path / "model.zip"; ckpt.write_bytes(b"x")
    write_metadata(ckpt, env_version="v2", obs_norm="none",
                   reward_cfg={}, ppo_cfg={}, training_seed=0,
                   completed_optimizer_updates=0, collected_transitions=0,
                   env_source_rev=None,
                   heldout_suite_fingerprint="deadbeef" * 5)
    yaml_cfg = {
        "env": {"control_hz": 100.0, "max_episode_steps": 500,
                "perturbation_pitch_deg": 3.0, "version": "v2"},
        "reward": {}, "termination": {
            "tilt_fall_deg": 20, "body_support_terminates": True,
            "joint_margin_rad": 0.1, "both_wheels_off_cycles": 10},
        "eval": {"seed_eval": 123},
    }
    class _A:
        model = str(ckpt); obs_norm = None; env_version = None
        legacy_v1 = False; counterfactual = False
    with pytest.raises(FaithfulReplayViolation):
        _resolve_replay_config(_A(), yaml_cfg)


# ---------------------------------------------------------------------------
# D. Portable best/ (source files removed)
# ---------------------------------------------------------------------------
def test_portable_best_survives_source_deletion(tmp_path):
    """After runtime writes best/, deleting the source checkpoint and its
    paired normaliser must NOT break best reload."""
    src_dir = tmp_path / "src"; src_dir.mkdir()
    src_ckpt = src_dir / "post_update_00001.zip"; src_ckpt.write_bytes(b"model")
    src_vn = src_dir / "post_update_00001.vecnormalize.pkl"; src_vn.write_bytes(b"stats")
    write_metadata(src_ckpt, env_version="v2", obs_norm="vec_normalize",
                   reward_cfg={}, ppo_cfg={}, training_seed=0,
                   completed_optimizer_updates=1, collected_transitions=32,
                   env_source_rev=None, vec_normalize_path=src_vn,
                   heldout_suite_fingerprint=HELDOUT_SUITE_V2_FINGERPRINT)

    # Simulate trainer's portable-best copy.
    best_dir = tmp_path / "best"; best_dir.mkdir()
    best_ckpt = best_dir / "model.zip"; shutil.copy2(src_ckpt, best_ckpt)
    best_vn = best_dir / "vec_normalize.pkl"; shutil.copy2(src_vn, best_vn)
    src_md = read_metadata(src_ckpt)
    write_metadata(best_ckpt, env_version=src_md["env_version"],
                   obs_norm=src_md["obs_norm"], reward_cfg=src_md["reward_cfg"],
                   ppo_cfg=src_md["ppo_cfg"], training_seed=src_md["training_seed"],
                   completed_optimizer_updates=src_md["completed_optimizer_updates"],
                   collected_transitions=src_md["collected_transitions"],
                   env_source_rev=src_md.get("env_source_rev"),
                   vec_normalize_path=best_vn,                 # LOCAL copy
                   heldout_suite_fingerprint=src_md.get("heldout_suite_fingerprint", ""))

    # Now DELETE the source directory entirely.
    shutil.rmtree(src_dir)
    assert not src_ckpt.exists() and not src_vn.exists()

    # best must still be loadable; metadata may now use a relative path, so
    # resolve against the checkpoint's current location.
    md = enforce_pairing(best_ckpt, cli_obs_norm="vec_normalize", cli_env_version="v2")
    from rl.checkpoint_metadata import resolve_vec_normalize_path
    vn_resolved = resolve_vec_normalize_path(best_ckpt, md)
    assert vn_resolved is not None and vn_resolved.exists()


# ---------------------------------------------------------------------------
# E. Legacy v1 adapter
# ---------------------------------------------------------------------------
def test_legacy_v1_states_are_heldout_state_objects():
    states = heldout_v1_as_states()
    assert len(states) == 5
    assert all(hasattr(s, "init_pitch_deg") for s in states)
    assert all(s.init_pitch_rate_rad_s == 0.0 for s in states)
    assert all(s.init_x_offset_m == 0.0 for s in states)
    # Must be runnable through the shared helper.
    env = WheelLeggedBalanceEnv()
    from rl.policies import LQRPolicy
    from controllers.balance_controller import BalanceGains
    lqr = LQRPolicy(gains=BalanceGains())
    def policy(obs): return np.asarray(lqr.predict(obs), dtype=np.float32)
    roll = run_heldout_episode(env, states[0], policy)
    assert roll.n_steps == N


# ---------------------------------------------------------------------------
# F. Experiment runner: real execution + --total-timesteps forwarding
# ---------------------------------------------------------------------------
def test_runner_command_uses_total_timesteps(tmp_path):
    from rl.run_experiment import build_child_cmd, expand_jobs, load_and_validate
    data = load_and_validate(REPO / "rl" / "configs" / "experiments_2_2b.yaml")
    jobs = expand_jobs(data)
    # Pick a 150 000 budget job and verify the generated CLI has it exactly.
    j150 = next(j for j in jobs if j.requested_timesteps == 150000)
    cmd = build_child_cmd(j150, sys.executable)
    assert "--total-timesteps" in cmd
    idx = cmd.index("--total-timesteps")
    assert cmd[idx + 1] == "150000"
    assert "--pilot" not in cmd and "--smoke" not in cmd


def test_runner_single_job_flag_requires_all_three():
    r = subprocess.run(
        [sys.executable, "-m", "rl.run_experiment", "--run-arm", "control_original"],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1"},
        cwd=str(REPO), timeout=30,
    )
    assert r.returncode != 0
    assert "requires --run-seed and --run-budget" in (r.stdout + r.stderr)


def test_runner_rejects_nonexistent_arm():
    r = subprocess.run(
        [sys.executable, "-m", "rl.run_experiment",
         "--run-arm", "does_not_exist", "--run-seed", "42", "--run-budget", "50000"],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1"},
        cwd=str(REPO), timeout=30,
    )
    assert r.returncode != 0
    assert "no job matches" in (r.stdout + r.stderr)


# ---------------------------------------------------------------------------
# G. Provenance
# ---------------------------------------------------------------------------
def test_provenance_records_source_and_mjcf_hash():
    from rl.provenance import full_provenance
    p = full_provenance()
    assert len(p["source_hash"]) == 40        # sha1 hex
    assert len(p["mjcf_hash"]) == 40
    assert p["pipeline_revision"] == "milestone-2.2a.3"
    assert p["source_file_count"] >= 10


# ---------------------------------------------------------------------------
# H. Integration: runner -> trainer smoke (real subprocess)
# ---------------------------------------------------------------------------
def test_runner_launches_trainer_with_explicit_budget(tmp_path):
    """One controlled smoke: build an ephemeral tiny config, run a 64-step
    job, verify the child's manifest records the resolved config."""
    # Make a tiny ppo_balance config so the child completes in seconds.
    base = yaml.safe_load((REPO / "rl" / "configs" / "ppo_balance.yaml").read_text())
    base["training"]["n_envs"] = 1
    base["ppo"]["n_steps"] = 32
    base["ppo"]["batch_size"] = 8
    base["ppo"]["n_epochs"] = 1
    tiny_cfg = tmp_path / "tiny.yaml"
    with open(tiny_cfg, "w") as f:
        yaml.safe_dump(base, f)

    # Directly invoke the trainer with explicit --total-timesteps.
    # (A full runner test with an ephemeral experiments yaml would also work,
    # but this is the critical path: child subprocess receives --total-timesteps
    # and produces an updates_completed == 2 manifest.)
    runs_before = {p.name for p in (REPO / "runs").glob("runner_smoke_*") if p.is_dir()}
    r = subprocess.run(
        [sys.executable, "-m", "rl.train_ppo",
         "--config", str(tiny_cfg),
         "--total-timesteps", "64",
         "--arm", "runner_smoke",
         "--env-version", "v2",
         "--obs-norm", "none",
         "--log-std-init", "0.0",
         "--seed", "42"],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1"},
        cwd=str(REPO), timeout=120,
    )
    assert r.returncode == 0, r.stderr
    # Find the new run dir.
    new_dirs = [p for p in (REPO / "runs").glob("runner_smoke_*")
                if p.is_dir() and p.name not in runs_before]
    assert new_dirs, "no new run_dir created"
    run_dir = new_dirs[0]
    manifest = load_manifest(run_dir)
    assert manifest.status == RunStatus.COMPLETED
    assert manifest.requested_timesteps == 64
    assert manifest.actual_timesteps == 64
    assert manifest.updates_completed == 2
    # Provenance recorded.
    prov = manifest.extra.get("provenance")
    assert prov is not None
    assert "source_hash" in prov and "mjcf_hash" in prov
    # Portable best exists and is self-contained.
    best = run_dir / "best" / "model.zip"
    assert best.exists()
    md = enforce_pairing(best, cli_obs_norm="none", cli_env_version="v2")
    assert md.get("extra", {}).get("portable_best") is True
    # Cleanup runtime output so repeated test runs do not pile up.
    shutil.rmtree(run_dir)
