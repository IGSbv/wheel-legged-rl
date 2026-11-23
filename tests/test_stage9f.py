"""Controlled measurement adapter, preserved physics and original recovery semantics."""

from math import exp
from copy import deepcopy

import numpy as np
import pytest

from controllers.reference_tracking import Reference
from docs.stage9e import protocol as prior,simulation
from docs.stage9f import estimator,execute,protocol
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from scripts import run_stage8 as phys


def ref(t=0.):
    return Reference(t,0.,0.,0.,0.,True)


def obs(v):
    return np.array([.013,.03,.05,v,1.,0.,0.,0.,0.,0.],dtype=np.float32)


def record(commands=None):
    p=phys.scenario("test_stage9f",270,commands or [(200,"speed",0.)],x=.047,pitch=-.5,speed=.015,reference_x=0.)
    env=WheelLeggedBalanceEnv(EnvConfig(max_episode_steps=p["steps"]))
    return {"profile":p,"seed":968901,"initial":prior.initialize(env,p,968901)}


def test_ema_one_step_causal_and_exact_initialization():
    e=estimator.VelocityEstimate(10)
    assert e.update(.2)==.2
    nxt=e.update(.3)
    assert nxt==pytest.approx(.3*(1-exp(-1))+.2*exp(-1))
    # No previous update or time-series lookahead can affect the saved prefix.
    alt=estimator.VelocityEstimate(10)
    assert [alt.update(x) for x in (.2,.3)]==[.2,nxt]
    e.reset()
    assert e.update(-.5)==-.5


def test_scope_and_raw_factory_identity():
    original=simulation.factory("expert",{})
    assert estimator.wrap(original,"R") is original
    with pytest.raises(ValueError,match="Unknown"):
        estimator.VelocityEstimate(13)


def test_estimated_slot_feeds_velocity_and_rolling_once():
    e=estimator.wrap(simulation.factory("expert",{}),"E10")(.09)
    first,second=obs(.08),obs(.02)
    copy=second.copy()
    e.predict(first,ref())
    e.predict(second,ref(.01))
    t=e.telemetry["velocity_estimation"]
    expected=np.asarray(t["actual_observation"],dtype=np.float32)
    np.testing.assert_array_equal(expected[np.arange(10)!=3],copy[np.arange(10)!=3])
    np.testing.assert_array_equal(second,copy)
    v=t["input_velocity_m_s"]
    assert v==pytest.approx(.02*(1.-exp(-1))+.08*exp(-1))
    assert t["feature_projection"][3]==np.float32(v)
    assert t["feature_projection"][4]==np.float32(float(copy[4])-v/.09)


def test_episode_reset_clears_original_clock_and_estimator():
    e=estimator.wrap(simulation.factory("expert",{}),"E5")(.09)
    e.predict(obs(.30),ref())
    e.predict(obs(-.04),ref(.2))
    e.reset()
    p=e.predict(obs(.01),ref())
    pristine=estimator.wrap(simulation.factory("expert",{}),"E5")(.09)
    q=pristine.predict(obs(.01),ref())
    np.testing.assert_array_equal(p,q)
    assert e.telemetry==pristine.telemetry


def test_noise_and_true_grade_isolated_with_estimator():
    r=record()
    rule=prior.setting("noise",noise=(0.,0.,0.,.002,0.),seeds=(6817,))
    m=estimator.wrap(simulation.factory("expert",{}),"E5")
    raw=simulation.simulator(r,"expert",m,rule,6817)
    assert any(c["measurement"][3]!=c["observation"][3] for c in raw["controls"])
    assert all(c["measurement"][:3]==c["observation"][:3] and
               c["measurement"][4:]==c["observation"][4:] for c in raw["controls"])
    execute.check_estimate(raw,"E5")
    grade=simulation.assess(raw,r)
    assert "reversals" in grade
    diagnostic = execute.estimate_metrics(raw, "E5")
    assert "reversals" not in diagnostic and "estimator_reversal_delays" in diagnostic
    bad=deepcopy(raw)
    bad["controls"][20]["recovery"]["velocity_estimation"]["state_m_s"]+=.001
    assert simulation.assess(bad,r)["passed"]==grade["passed"]
    with pytest.raises(ValueError,match="estimator state"):
        execute.check_estimate(bad,"E5")


def test_delayed_adapter_uses_actual_arrival_and_preserves_prefix():
    a,b=[record([(63,"speed",v)]) for v in (.084,-.085)]
    rule=prior.setting("delay",delay=1)
    m=estimator.wrap(simulation.factory("expert",{}),"E10")
    x,y=[simulation.simulator(r,"expert",m,rule,0) for r in (a,b)]
    assert x["controls"][:63]==y["controls"][:63]
    assert x["samples"][:63]==y["samples"][:63]
    for raw in (x,y):
        i=raw["controls"][63]
        assert i["source_tick"]==62 and i["recovery"]["hold_blend"]==0.
        assert raw["samples"][63]["reference"]["time_s"]==.63
        execute.check_estimate(raw,"E10")


def test_raw_bypass_physically_exact_and_enabled_gate_unchanged():
    r=record()
    raw=simulation.simulator(r,"expert",simulation.factory("expert",{}),prior.CLEAN,0)
    repeated=simulation.simulator(r,"expert",estimator.wrap(simulation.factory("expert",{}),"R"),prior.CLEAN,0)
    assert raw["controls"]==repeated["controls"] and raw["samples"]==repeated["samples"]
    filtered=simulation.simulator(r,"expert",estimator.wrap(simulation.factory("expert",{}),"E5"),prior.CLEAN,0)
    for a,b in zip(raw["controls"],filtered["controls"],strict=True):
        assert a["startup_armed"]==b["startup_armed"]
        assert a["recovery"]["hold_blend"]==b["recovery"]["hold_blend"]
        assert abs(b["left_nm"])<=8. and b["left_nm"]==b["right_nm"]
    execute.check_estimate(filtered,"E5")


def test_characteristics_use_sampled_age_and_ramp_bias():
    a=estimator.characteristics()
    assert [a[m]["first_90_percent_step_ms"] for m in ("E5","E10","E20")]==[10.,20.,40.]
    assert a["E5"]["white_noise_rms_ratio"]>a["E10"]["white_noise_rms_ratio"]>a["E20"]["white_noise_rms_ratio"]
    assert a["E20"]["low_frequency_group_delay_ms"]==pytest.approx(15.41494)
    assert a["E10"]["steady_ramp_error_mm_s"]==pytest.approx(-.5819767)


def test_frozen_protocol_ids_noise_pairs_and_matched_counts():
    b=protocol.load()
    assert len(b["payload"]["confirmation"])==32
    assert len(execute.expected("development",b))==608
    assert len(execute.expected("confirmation",b,"E5"))==896
    assert len(execute.historical("preservation","E5"))==370
    assert len(execute.historical("parity",None))==258
    assert not set(prior.NOISE_SEEDS)&set(protocol.CONF_TAPES)
    assert b["payload"]["selection"]["confirmation_min_net_gain_per_seed"]==3


def test_noise_tape_bytes_and_unchanged_wheel_measurement():
    env=WheelLeggedBalanceEnv()
    a=simulation.Measurements(env,protocol.RULE["velocity_2mm_s"],4,91,protocol.CONF_TAPES[0])
    b=simulation.Measurements(env,protocol.RULE["velocity_2mm_s"],4,91,protocol.CONF_TAPES[0])
    assert simulation.fingerprint(a.noise)==simulation.fingerprint(b.noise)
    row=obs(.06)
    p,_=a.get(row)
    q,_=b.get(row)
    np.testing.assert_array_equal(p,q)
    assert float(p[4])==float(row[4])
