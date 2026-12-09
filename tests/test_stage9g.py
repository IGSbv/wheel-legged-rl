"""Stage 9G control-law and study identity regression tests."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from controllers.reference_tracking import Reference
from docs.stage9c.controller import hold_terms
from docs.stage9e import simulation
from docs.stage9f.audit import replay_witness
from docs.stage9g import controller,execute,protocol
from scripts import run_stage8 as phys


def observation(x=.051,v=.023):
    values = np.zeros(10,dtype=np.float32)
    values[2:4] = x,v
    return values


def hold(time=0.):
    return Reference(time,0.,0.,0.,0.,True)


def test_target_sign_and_supplement_uses_raw_velocity_once():
    for sign in (-1.,1.):
        correction,target,position,request,old = controller.revised_terms("V65",sign*.05,sign*.001,.170,1.)
        assert target == -sign*.0065 and old == pytest.approx(-sign*.00935)
        assert position == sign*.170 and correction == request
        new,_,_,_,_ = controller.revised_terms("V65",sign*.05,sign*.002,.170,1.)
        assert new-correction == pytest.approx(sign*.024)
        assert request == pytest.approx(sign*(.170-2.24*.05+24.*(.001+.0065)))


def test_original_terms_and_physical_sign():
    for x in (-.055,-.004,.004,.055):
        for v in (-.03,.001,.03):
            got = controller.revised_terms("R",x,v,.170,.35)
            assert got[:2] == hold_terms(x,v,.170,.35)
    assert controller.revised_terms("V65",.05,0.,.170,1.)[0]>0.
    assert controller.revised_terms("V65",-.05,0.,.170,1.)[0]<0.


def test_governor_slope_is_smooth_at_plateaus_and_odd_restore():
    for boundary in (.037,.065):
        lo,mid,hi = [controller.speed_cap("G",boundary+d) for d in (-1e-7,0.,1e-7)]
        assert abs(mid-lo)<1e-10 and abs(hi-mid)<1e-10
    assert controller.speed_cap("G",.037)<controller.speed_cap("G",.051)<controller.speed_cap("G",.065)
    assert controller.speed_cap("G",-.051)==controller.speed_cap("G",.051)


def test_latch_original_threshold_reset_and_zero_change():
    nominal = controller.factory("R")(.09)
    candidate = controller.factory("V65")(.09)
    for i in range(100):
        np.testing.assert_array_equal(candidate.predict(observation(x=.03399),hold(i*.01)),
                                      nominal.predict(observation(x=.03399),hold(i*.01)))
    assert candidate.hold_started_s is None
    candidate.reset()
    candidate.predict(observation(x=.03401),hold())
    assert candidate.hold_started_s==0. and candidate.telemetry["hold_blend"]==0.
    candidate.predict(observation(x=.051),hold(.2))
    assert candidate.telemetry["hold_blend"]==.5
    a = candidate.predict(observation(x=.051),hold(.4))
    candidate.reset()
    candidate.predict(observation(x=.03401),hold())
    np.testing.assert_array_equal(a,candidate.predict(observation(x=.051),hold(.4)))


def test_on_arrival_and_reversal_exactly_reuses_original_path():
    a,b = [controller.factory(m)(.09) for m in ("R","G")]
    obs = observation()
    for t in (0.,.20,.40):
        for actor in (a,b):
            actor.predict(obs,hold(t))
    for i,speed in enumerate((.052,.10,-.094,-.02)):
        ref = Reference(.60+i*.1,.003,speed,.10,None,False)
        left,right = [actor.predict(obs,ref) for actor in (a,b)]
        np.testing.assert_array_equal(left,right)
        assert a.telemetry==b.telemetry and b.hold_started_s is None
    np.testing.assert_array_equal(a.predict(obs,hold(1.6)),b.predict(obs,hold(1.6)))


def test_future_commands_and_bounded_actuator():
    a,b = [controller.factory("V75")(.09) for _ in range(2)]
    for i in range(40):
        np.testing.assert_array_equal(a.predict(observation(),hold(i*.01)),
                                      b.predict(observation(),hold(i*.01)))
    for actor,ref in ((a,hold(.4)),(b,Reference(.4,0.,.01,.1,None,False))):
        obs = observation(1.,2.)
        obs[0]=1.
        assert abs(float(actor.predict(obs,ref)[0]))<=1.


def test_frozen_splits_tapes_model_and_matrix():
    b = protocol.load()
    assert len(execute.new_jobs("development",b,("R","V65","V75","V85")))==296
    assert len(execute.new_jobs("confirmation",b,("R","V65")))==560
    assert b["payload"]["acceptance"]==phys.ACCEPTANCE
    assert b["payload"]["model"]["canonical_sha256"]==b["payload"]["model"]["variant_sha256"]
    assert protocol.DEV_TAPE not in protocol.CONF_TAPES


def test_truth_noise_delay_separation_and_replay_integrity():
    bundle = protocol.load()
    r = bundle["payload"]["development"][1]
    profile = {**r["profile"],"steps":160}
    r = {**r,"profile":profile}
    make = controller.factory("V65")
    rule = protocol.RULES["noise_2mm_s"]
    raw = simulation.simulator(r,"expert",make,rule,protocol.DEV_TAPE)
    clean = simulation.simulator(r,"expert",make,protocol.RULES["clean"],0)
    assert raw["initial"]==clean["initial"]
    assert raw["controls"][0]["observation"]==clean["controls"][0]["observation"]
    assert raw["controls"][0]["measurement"][3]!=clean["controls"][0]["observation"][3]
    assert raw["samples"]!=clean["samples"]
    assert simulation.assess(raw,r)["passed"]==phys.tracking_metrics(raw)["passed"]
    execute.verify_action(raw,"expert","V65",make)
    replay_witness(raw)
    tampered = deepcopy(raw)
    tampered["controls"][40]["measurement"][3]+=.005
    with pytest.raises(ValueError):
        simulation.assess(tampered,r)
    with pytest.raises(ValueError):
        execute.verify_action(tampered,"expert","V65",make)
    delayed = simulation.simulator(r,"expert",make,protocol.RULES["delay_10ms"],0)
    assert [c["source_tick"] for c in delayed["controls"][:5]]==[0,0,1,2,3]
    assert delayed["samples"][3]["reference"]["time_s"]==.03


def test_position_and_speed_grade_are_independent():
    source = protocol.RUN_F/"diagnosis"/"summary.json"
    from scripts import run_stage8_1 as legacy
    d = next(r for r in legacy.read(source)["rows"] if r["controller"]=="expert" and r["condition"]=="noise_velocity")
    from scripts.stage9a_data import archive
    raw = archive(protocol.ROOT/d["trace"])
    metrics = phys.tracking_metrics(raw)
    assert metrics["reasons"]==["stop_speed"]
    assert metrics["holds"][0]["settle_after_hold_s"]<7.50
    assert metrics["holds"][0]["speed_settle_after_hold_s"]>1.
