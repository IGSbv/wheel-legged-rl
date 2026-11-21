import json

import numpy as np
import pytest
import torch
import yaml
from stable_baselines3 import PPO
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from rl.envs import WheelLeggedBalanceEnv
from rl.independent_test import load_suite, validate_suite
from rl.train_ppo import DEFAULT_CFG_PATH, PreClipActionLogger, _build_training_env
from scripts._collect_stage1 import checkpoint_scores


def test_frozen_states_are_grounded():
    suite = load_suite()
    assert len(suite["states"]) == 36
    assert validate_suite(WheelLeggedBalanceEnv(), suite)["min_load_N"] >= 3.924


def test_final_score_uses_artifact_and_completed_budget(tmp_path):
    final = tmp_path / "model_final.zip"
    final.touch()
    final.with_suffix(".zip.meta.json").write_text(json.dumps({
        "collected_transitions": 151552, "completed_optimizer_updates": 37,
    }))
    best = str(tmp_path / "post_update_00024.zip")
    selection = {"selected": best, "scores_ordered": [
        {"checkpoint_path": best, "pass_rate": 0.8},
        {"checkpoint_path": str(final), "pass_rate": 0.5},
        {"checkpoint_path": str(tmp_path / "post_update_00013.zip"), "pass_rate": 0.2},
    ]}
    manifest = {"actual_timesteps": 151552, "updates_completed": 37}
    assert [r["pass_rate"] for r in checkpoint_scores(tmp_path, manifest, selection)] == [0.8, 0.5]
    with pytest.raises(ValueError, match="completed budget"):
        checkpoint_scores(tmp_path, {**manifest, "updates_completed": 13}, selection)


def test_post_update_diagnostic_dump_preserves_ppo(tmp_path):
    class RecordingLogger(PreClipActionLogger):
        def __init__(self):
            super().__init__()
            self.samples = []

        def _on_step(self):
            self.samples.append(self.locals["actions"].copy())
            return super()._on_step()

    cfg = yaml.safe_load(DEFAULT_CFG_PATH.read_text())
    results = []
    for flush in (False, True):
        env = _build_training_env(cfg, 42, 1, "none")
        directory = tmp_path / str(flush)
        model = PPO("MlpPolicy", env, n_steps=16, batch_size=8, n_epochs=1,
                    seed=42, device="cpu", tensorboard_log=str(directory))
        callback = RecordingLogger()
        for update in range(2):
            model.learn(16, callback=callback, reset_num_timesteps=update == 0)
            if flush:
                model.logger.dump(step=model.num_timesteps)
        event = EventAccumulator(str(directory / "PPO_1")).Reload()
        tags = event.Tags()["scalars"]
        for key in ("explained_variance", "approx_kl", "value_loss", "policy_gradient_loss",
                    "clip_fraction", "entropy_loss"):
            tag = f"train/{key}"
            assert (tag in tags) == flush
            if flush:
                assert [v.step for v in event.Scalars(tag)] == [16, 32]
        for tag in ("reward/position_mean", "env/physical_sat_frac", "policy/gaussian_clip_frac"):
            assert [v.step for v in event.Scalars(tag)] == [16, 32]
        results.append((model, callback.samples, torch.get_rng_state(), np.random.get_state()))
        env.close()

    (old, old_actions, old_torch, old_numpy), (new, new_actions, new_torch, new_numpy) = results
    assert old.num_timesteps == new.num_timesteps == 32
    assert old._n_updates == new._n_updates == 2
    np.testing.assert_array_equal(old_actions, new_actions)
    np.testing.assert_array_equal(old_numpy[1], new_numpy[1])
    assert old_numpy[0] == new_numpy[0] and old_numpy[2:] == new_numpy[2:]
    assert torch.equal(old_torch, new_torch)
    for left, right in zip(old.policy.parameters(), new.policy.parameters(), strict=True):
        assert torch.equal(left, right)
    a, b = old.policy.optimizer.state_dict(), new.policy.optimizer.state_dict()
    assert a["param_groups"] == b["param_groups"]
    for index, state in a["state"].items():
        for key, value in state.items():
            assert torch.equal(value, b["state"][index][key])
