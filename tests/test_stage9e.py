"""Physical-grade isolation and deterministic Stage 9E perturbation tests."""

import numpy as np
import pytest

from controllers.reference_tracking import Reference
from docs.stage9c import replay
from docs.stage9d.controller import StartupBlend
from docs.stage9e import protocol,simulation,execute
from rl.envs.wheel_legged_balance import EnvConfig, WheelLeggedBalanceEnv
from scripts import run_stage8 as phys


def env():
    return WheelLeggedBalanceEnv(EnvConfig(max_episode_steps=300))


def sample():
    p=phys.scenario("physical_test",265,[(240,"speed",0.)],x=.046,pitch=-.82,reference_x=0.)
    return {"profile":p,"seed":996424,"initial":protocol.initialize(env(),p,996424)}


def test_seeded_noise_changes_only_declared_observation_coordinates():
    e=env(); e.reset(seed=14)
    truth=e._get_obs(); original=truth.copy()
    before=e.data.qpos.copy()
    rule=protocol.setting("x",noise=(0.,0.,.002,0.,0.),seeds=(8,))
    x=simulation.Measurements(e,rule,9,14,8)
    y=simulation.Measurements(e,rule,9,14,8)
    a,_=x.get(truth); b,_=y.get(truth)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(a[[0,1,3,4,5,6,7,8,9]],truth[[0,1,3,4,5,6,7,8,9]])
    np.testing.assert_array_equal(e.data.qpos,before)
    np.testing.assert_array_equal(truth,original)
    assert a[2]!=truth[2] and simulation.fingerprint(x.noise)==simulation.fingerprint(y.noise)


def test_delay_selects_old_sensor_coordinates_with_live_echo():
    e=env()
    d=simulation.Measurements(e,protocol.setting("lag",delay=2),5,14,0)
    for i in range(5):
        x=np.full(10,i,dtype=np.float32)
        y,source=d.get(x)
        assert source==max(0,i-2) and y[9]==x[9]
        np.testing.assert_array_equal(y[:9],np.full(9,source))


def test_exact_threshold_and_one_time_activation():
    bundle=protocol.load()
    for r in bundle["payload"]["cases"]:
        p=r["profile"]
        if p["stratum"]!="threshold":
            continue
        e=env()
        protocol.initialize(e,p,r["seed"],r["initial"])
        truth=e._get_obs()
        ref=Reference(0.,p["initial_reference_x_m"],0.,0.,p["initial_reference_x_m"],True)
        q=StartupBlend()
        assert q.update(truth,ref)==0.
        wanted=p["index"]>=2
        assert (q.started is not None)==wanted
        if p["index"]==1:
            assert abs(float(truth[2])-ref.x_m)==.034
        depart=Reference(.21,ref.x_m,0.,.12,None,False)
        assert q.update(truth,depart)==0.
        assert q.update(truth,Reference(.30,0.,0.,0.,0.,True))==0.


def test_plant_modification_scope_and_unchanged_mjcf():
    e=env()
    baseline=simulation.set_plant(e,1.)
    assert baseline["canonical_sha256"]==baseline["variant_sha256"]
    changed=simulation.set_plant(e,1.05)
    assert changed["canonical_mjcf_sha1"]==baseline["canonical_mjcf_sha1"]
    assert changed["variant_sha256"]!=baseline["variant_sha256"]
    assert changed["torso_mass_kg"]==5.25
    np.testing.assert_allclose(changed["torso_inertia_kg_m2"],1.05*np.asarray(baseline["torso_inertia_kg_m2"]))
    assert simulation.set_plant(env(),1.)==baseline


def test_true_grader_isolated_from_controller_measurement():
    r=sample()
    make=simulation.factory("expert",{})
    rule=protocol.setting("noise",noise=protocol.MILD,seeds=(8,))
    raw=simulation.simulator(r,"expert",make,rule,8)
    clean=simulation.assess(raw,r)
    raw["controls"][2]["measurement"][2]+=.001
    assert replay.score(raw,r)["passed"]==clean["passed"]
    with pytest.raises(ValueError,match="measurement"):
        simulation.assess(raw,r)


def test_causal_commands_and_reference_clock_under_delay():
    r=sample()
    p=r["profile"]
    a={**r,"profile":{**p,"commands":[[61,"speed",.060]]}}
    b={**r,"profile":{**p,"commands":[[61,"speed",-.080]]}}
    rule=protocol.setting("delay",delay=1)
    traces=[simulation.simulator(x,"expert",simulation.factory("expert",{}),rule,0) for x in (a,b)]
    assert traces[0]["controls"][:61]==traces[1]["controls"][:61]
    assert traces[0]["samples"][:61]==traces[1]["samples"][:61]
    for tr in traces:
        assert tr["controls"][61]["source_tick"]==60
        assert tr["controls"][61]["recovery"]["hold_blend"]==0.
        assert tr["samples"][61]["reference"]["time_s"]==.61


def test_zero_adapter_trace_exact_on_physical_task():
    r=sample()
    maker=simulation.factory("expert",{})
    expected=replay.simulate(r,maker)
    actual=simulation.simulator(r,"expert",maker,protocol.CLEAN,0)
    assert actual["samples"]==expected["samples"]
    for newer,older in zip(actual["controls"],expected["controls"],strict=True):
        assert all(newer[k]==v for k,v in older.items())


def test_corrupted_variant_load_or_latch_cannot_self_certify():
    r=sample()
    raw=simulation.simulator(r,"expert",simulation.factory("expert",{}),protocol.CLEAN,0)
    raw["initial"]["wheel_load_n"][0]+=1.
    with pytest.raises(ValueError,match="initial state"):
        simulation.assess(raw,r)
    raw["initial"]["wheel_load_n"][0]-=1.
    raw["controls"][1]["startup_armed"]=False
    with pytest.raises(ValueError,match="latch"):
        simulation.assess(raw,r)


def test_frozen_case_keys_and_origin_contract():
    package=protocol.load()
    c=package["payload"]["contract"]
    assert (c["clean_evaluations"],c["perturbation_evaluations"],c["negative_evaluations"],
            c["parity_evaluations"])==(384,888,16,258)
    assert len({execute.task_key(x) for x in execute.expected("paired",package)})==888


def test_timing_statistics_use_strict_deadlines():
    a=simulation.timing_stats(np.array([0.,5000.,5001.,10000.,10001.]))
    assert a["above_5ms"]==3 and a["above_10ms"]==1
    assert a["median"]==5001 and a["maximum"]==10001 and a["samples"]==5
