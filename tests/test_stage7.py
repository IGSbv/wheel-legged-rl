"""Stage 7 reward, grading parity and provenance regressions."""

import copy
from argparse import Namespace
import json

import mujoco
import numpy as np
import pytest
import yaml

from docs.stage4.evaluate import explicit_cases
from docs.stage7.validation import check_case
from rl import stage7, stage7_suite
from rl.checkpoint_metadata import write_metadata
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from rl.evaluate import FaithfulReplayViolation, _build_env_from_resolved, _resolve_replay_config
from rl.opposition import COEFFICIENT, ORIGINAL, REGULARIZED, opposition
from rl.reset_distribution import apply_rolling_state
from scripts import run_stage7


def test_penalty_is_zero_for_zero_or_aligned_residual_and_correctly_signed():
    assert opposition(.08,0.,0.,0.,.5,0.)==(True,0.)
    assert opposition(.08,0.,0.,0.,.5,.8)==(True,0.)
    assert opposition(.08,0.,0.,0.,.5,-.8)==(True,COEFFICIENT*.5*.8)
    assert opposition(-.08,0.,0.,0.,-.5,.8)==(True,COEFFICIENT*.5*.8)
    assert opposition(.08,0.,0.,0.,8.,-2.)==(True,.032)


@pytest.mark.parametrize("state", [
    (.049,0.,0.,0.,.2),(.05,.0801,0.,0.,.2),(.05,0.,.01746,0.,.2),
    (.05,0.,0.,.151,.2),(.05,0.,0.,0.,.099),(.05,0.,0.,0.,-.2),
])
def test_each_gate_exclusion(state):
    assert opposition(*state,-1.)==(False,0.)


def make_env(mode,x=.085,speed=0.):
    env=WheelLeggedBalanceEnv(EnvConfig(residual_limit_nm=2.,opposition_mode=mode))
    env.reset(seed=63,options={"init_pitch_rad":0.})
    apply_rolling_state(env.model,env.data,x,speed,0.)
    mujoco.mj_forward(env.model,env.data)
    return env


@pytest.mark.parametrize("action", [-.25,0.,.25])
def test_reward_only_changes_for_opposition(action):
    old,new=make_env(ORIGINAL),make_env(REGULARIZED)
    before=new._get_obs()
    a,b=old.step([action]),new.step([action])
    np.testing.assert_array_equal(a[0],b[0])
    np.testing.assert_array_equal(old.data.qpos,new.data.qpos)
    np.testing.assert_array_equal(old.data.qvel,new.data.qvel)
    np.testing.assert_array_equal(old.data.ctrl,new.data.ctrl)
    assert a[2:4]==b[2:4]
    assert "opposition" not in a[-1]["reward_components"]
    baseline=b[-1]["residual_control"]["lqr_nm"]
    p=opposition(float(before[2]),float(before[3]),float(before[0]),float(before[1]),baseline,2*action)[1]
    assert np.isfinite(b[1]) and b[1]==a[1]-p
    assert b[-1]["reward_components"].get("opposition",0.)==-p


def test_wheel_and_residual_clipping_remain_active():
    env=make_env(REGULARIZED,speed=.65)
    _,_,_,_,info=env.step([2.])
    assert info["residual_control"]["residual_nm"]==2.
    assert info["residual_control"]["total_was_clipped"]
    assert info["actuator_force_wheel_L"]==info["actuator_force_wheel_R"]==8.


def test_zero_residual_matches_lqr_on_recovery():
    check_case(explicit_cases(stage7_suite.load_suite())[74])


def test_frozen_config_fail_closed_for_unknown_reward_key_and_wrong_mode():
    arm=next(iter(stage7.ARMS))
    cfg=stage7.frozen_training_config(arm)
    assert len(set(stage7.JOBS))==6 and 6*stage7.ACTUAL==319488
    other=stage7.frozen_training_config(next(reversed(stage7.ARMS)))
    stripped=copy.deepcopy(cfg)
    assert stripped["reward"].pop("opposition_mode") != other["reward"].pop("opposition_mode")
    assert stripped==other
    cfg["reward"]["oppostion_mode"]="typo"
    with pytest.raises(ValueError,match="Invalid frozen stage7"):
        stage7.verify_training_config(arm,63,50_000,cfg,"stage7")
    with pytest.raises(ValueError,match="requires --stage7-evidence"):
        stage7.authorize_training(arm,63,50_000,stage7.frozen_training_config(arm),"stage7",None)


def test_metadata_reward_mode_tampering_and_replay(tmp_path):
    arm=next(reversed(stage7.ARMS))
    cfg=stage7.frozen_training_config(arm)
    payload=stage7.verify_training_config(arm,63,50_000,cfg,"stage7")
    ckpt=tmp_path/"model.zip"
    ckpt.write_bytes(b"paired fixture")
    meta=write_metadata(ckpt,env_version="v2",obs_norm="none",reward_cfg=cfg["reward"],ppo_cfg=cfg["ppo"],
                        training_seed=63,completed_optimizer_updates=13,collected_transitions=53248,
                        env_source_rev=None,extra=payload)
    base=yaml.safe_load(stage7.CONFIG.read_text())
    args=Namespace(model=ckpt,obs_norm=None,env_version=None,legacy_v1=False,counterfactual=False)
    ready=_build_env_from_resolved(_resolve_replay_config(args,base))
    assert ready.env_cfg.residual_limit_nm==2. and ready.env_cfg.opposition_mode==REGULARIZED
    for key,value in (("opposition_mode",ORIGINAL),("oppostion_typo",1),("w_position",3.)):
        bad=copy.deepcopy(base)
        bad["reward"][key]=value
        with pytest.raises(FaithfulReplayViolation):
            _resolve_replay_config(args,bad)
    metadata=json.loads(meta.read_text())
    missing_digest=dict(metadata)
    missing_digest.pop("model_sha1")
    meta.write_text(json.dumps(missing_digest))
    with pytest.raises(FaithfulReplayViolation,match="valid model SHA-1"):
        _resolve_replay_config(args,base)
    metadata["extra"]["opposition_mode"]=ORIGINAL
    meta.write_text(json.dumps(metadata))
    with pytest.raises(FaithfulReplayViolation):
        _resolve_replay_config(args,base)
    metadata["extra"]={"reset_protocol":"stage7"}
    meta.write_text(json.dumps(metadata))
    with pytest.raises(FaithfulReplayViolation):
        _resolve_replay_config(args,base)


def test_confirmation_hash_and_release_gate(tmp_path,monkeypatch):
    bundle=stage7_suite.load_suite()
    assert stage7_suite.validate_confirmation(WheelLeggedBalanceEnv(),bundle)["stress_outward"]==16
    path=tmp_path/"changed.json"
    bundle["states"][0]["qpos"][0]+=.001
    path.write_text(json.dumps(bundle))
    monkeypatch.setattr(stage7_suite,"PATH",path)
    with pytest.raises(ValueError,match="fingerprint"):
        stage7_suite.load_suite()
    release=tmp_path/"release.json"
    release.write_text(json.dumps({"decision":"NO-GO"}))
    with pytest.raises(ValueError,match="missing or stale"):
        run_stage7.require_release(release,{})
