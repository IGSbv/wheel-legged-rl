"""Causal recovery, physical actuation and immutable Stage 9C evidence."""

from copy import deepcopy

import numpy as np
import pytest

from controllers.command_imitation import feature_vector
from controllers.hold_position_tracking import HoldPositionLQR
from docs.stage9c.controller import RecoveryLQR, RecoverySettings, hold_terms
from controllers.reference_tracking import Reference
from docs.stage9c import protocol, replay
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy


def hold(t=0.):
    return Reference(t, 0., 0., 0., 0., True)


def obs(x=0., v=0., pitch=0.):
    state = np.zeros(10, dtype=np.float32)
    state[:5] = pitch, 0., x, v, v/.09
    return state


def test_legacy_stationary_path_and_inactive_tracking_are_exact():
    old = HoldPositionLQR(.09, 2.24)
    new = RecoveryLQR(.09, RecoverySettings(hold_cap_nm=.165, outward_speed_gain=4.))
    for t in range(20):
        state = obs(-.12+t*.01, v=.1, pitch=.18)
        np.testing.assert_array_equal(old.predict(state), new.predict(state))
    for t in range(50):
        ref = hold(t*.01)
        np.testing.assert_array_equal(old.predict(obs(.02),ref),new.predict(obs(.02),ref))


@pytest.mark.parametrize("sign", [1., -1.])
def test_hold_correction_and_outward_release_follow_physical_sign(sign):
    delta, speed = hold_terms(sign*.06, 0., .165, 1.)
    assert delta*sign > 0.
    assert speed == pytest.approx(-sign*.009075)
    old = HoldPositionLQR(.09, 2.24)
    new = RecoveryLQR(.09, RecoverySettings(outward_speed_gain=4.,outward_position_gain=8.))
    state = obs(sign*.074,sign*.169,sign*np.radians(2.82))
    a = new.predict(state,hold())
    assert a[0]*sign > old.predict(state,hold())[0]*sign > 0.
    assert -1. <= a[0] <= 1.
    assert new.telemetry["outward_latched"]
    settled = obs(sign*.015)
    np.testing.assert_array_equal(new.predict(settled,hold(.1)),old.predict(settled,hold(.1)))
    assert not new.telemetry["outward_latched"]


def test_alias_and_hold_ramp_are_causal():
    state = obs(.0625)
    other = obs(.0625,.140625)
    travel = Reference(.45,0.,.140625,0.,None,False)
    np.testing.assert_array_equal(feature_vector(state,hold(.45),0.),
                                  feature_vector(other,travel,0.))
    h = RecoveryLQR(.09,RecoverySettings(hold_cap_nm=.165))
    initial = h.predict(state,hold())
    assert h.telemetry["hold_blend"] == 0.
    later = h.predict(state,hold(.45))
    assert h.telemetry["hold_blend"] == 1. and later[0] > initial[0]
    h.predict(other,travel)
    assert h.telemetry["hold_blend"] == 0.
    h.predict(state,hold(.8))
    assert not h.telemetry["hold_active"]
    h.reset()
    np.testing.assert_array_equal(h.predict(state,hold()),initial)


def test_delayed_commands_cannot_change_action_prefix_or_start():
    a = phys.scenario("causal_a", 310, [(25,"speed",-.08)], x=.057,
                      pitch=2., speed=.137, reference_x=0.)
    b = {**a,"name":"causal_b","commands":[[25,"speed",.10]]}
    cases = legacy.freeze_records([a,b],934917)
    cfg = RecoverySettings(hold_cap_nm=.165,outward_speed_gain=4.,outward_latched_gain=4.)
    raw_a, raw_b = (replay.simulate(r,lambda radius:RecoveryLQR(radius,cfg),prefix=60) for r in cases)
    assert raw_a["initial"] == raw_b["initial"]
    assert raw_a["controls"][:25] == raw_b["controls"][:25]
    assert raw_a["samples"][:25] == raw_b["samples"][:25]
    assert raw_a["controls"][27:] != raw_b["controls"][27:]


def test_witness_rejects_substep_force_change_and_uses_immutable_grader():
    profile = phys.scenario("witness",280,[(34,"speed",0.)], x=.011, pitch=.32)
    record, = legacy.freeze_records([profile],934925)
    raw = replay.simulate(record,lambda r:HoldPositionLQR(r,2.24),detailed=True)
    assert replay.verify_witness(raw,record) == phys.tracking_metrics(raw,phys.ACCEPTANCE)
    broken = deepcopy(raw)
    broken["controls"][1]["substeps"][1][5] += .01
    with pytest.raises(ValueError, match="witness"):
        replay.verify_witness(broken,record)


def test_stage9c_confirmation_is_versioned_balanced_and_unchanged():
    doc = protocol.load()
    records = doc["payload"]["independent"]
    assert len(records) == 36
    assert len({tuple(r["initial"]["qpos"]+r["initial"]["qvel"]) for r in records}) == 36
    assert doc["payload"]["acceptance"] == phys.ACCEPTANCE
    for key in ("hold", "outward", "preservation"):
        x = [r["profile"]["start"]["x_m"] for r in records if r["profile"]["stratum"]==key]
        assert len(x) == 12 and sum(v>0. for v in x) == 6


def test_nonfinite_or_oversized_torque_is_rejected():
    profile = phys.scenario("witness",255,[], x=0.)
    record, = legacy.freeze_records([profile],934926)

    class Unsafe:
        def predict(self, _obs, _ref):
            return np.array([1.001],dtype=np.float32)

    with pytest.raises(ValueError, match="Invalid normalized"):
        replay.simulate(record,lambda _:Unsafe(),prefix=1)
