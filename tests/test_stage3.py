import subprocess
import sys
from collections import Counter

from rl.envs import WheelLeggedBalanceEnv
from rl.robustness_test import load_suite, validate_robustness


def test_stage3_frozen_states_have_support_and_consistent_velocities():
    suite = load_suite()
    assert len({tuple(r["qpos"] + r["qvel"]) for r in suite["states"]}) == 64
    assert set(validate_robustness(WheelLeggedBalanceEnv(), suite)) == {"nominal", "stress"}


def test_stage3_dispatch_is_matched_and_explicit():
    output = subprocess.check_output([sys.executable, "-m", "rl.run_experiment",
                                      "--run-stage", "3", "--dry-run"], text=True)
    commands = [line.split() for line in output.splitlines() if "-m rl.train_ppo" in line]
    assert len(commands) == 10
    pairs = Counter()
    for args in commands:
        def flag(name):
            return args[args.index(name) + 1]
        assert flag("--total-timesteps") == "150000"
        assert flag("--env-version") == "v2"
        assert "--require-valid-evidence" in args
        pairs[flag("--arm"), int(flag("--seed"))] += 1
    assert pairs == {(arm, seed): 1 for arm in ("control_original", "normalized_obs_only")
                     for seed in range(45, 50)}
