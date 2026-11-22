"""Stage 8.1 control, provenance, and evidence regressions."""

from copy import deepcopy
from dataclasses import replace
import gzip
import json

import numpy as np
import pytest

from controllers.hold_position_tracking import HoldPositionLQR, SUPPLEMENT_LIMIT_NM
from controllers.reference_tracking import LongitudinalReference, Reference, ReferenceLQR
from docs.stage8 import parity as historical
from docs.stage8_1.parity import check
from scripts import run_stage8 as base
from scripts import run_stage8_1 as stage


def obs(x=.05):
    result = np.zeros(10, dtype=np.float32)
    result[2] = x
    return result


def test_hold_blend_is_continuous_on_engage_and_release():
    tracker = HoldPositionLQR(.09, 1.12)
    previous = Reference(0., 0., .001, -.12, .0, False)
    arriving = Reference(.01, 0., 0., 0., 0., True)
    tracker.predict(obs(), previous)
    started = tracker.predict(obs(), arriving)
    assert tracker.blend == 0 and tracker.supplement_nm == 0
    np.testing.assert_array_equal(started, ReferenceLQR(.09).predict(obs(), arriving))
    peak = tracker.predict(obs(), replace(arriving, time_s=.51))
    assert tracker.blend == 1 and tracker.supplement_nm == pytest.approx(.056)
    leaving = Reference(.52, 0., 0., .12, None, False)
    np.testing.assert_array_equal(tracker.predict(obs(), leaving), peak)
    assert tracker.blend == 1
    tracker.predict(obs(), replace(leaving, time_s=.77))
    assert tracker.blend == pytest.approx(.5)
    tracker.predict(obs(), replace(leaving, time_s=1.02))
    assert tracker.blend == 0
    with pytest.raises(ValueError, match="backwards"):
        tracker.predict(obs(), previous)


@pytest.mark.parametrize("direction", (-1, 1))
def test_stop_target_immutable_and_transition_continuous(direction):
    planner = LongitudinalReference(-.017)
    tracker = HoldPositionLQR(.09, 1.12)
    planner.command_speed(direction*.107)
    for _ in range(188):
        tracker.predict(obs(), planner.sample)
        planner.advance()
    before = planner.sample
    planner.command_speed(0.)
    assert planner.sample.x_m == before.x_m and planner.sample.vx_m_s == before.vx_m_s
    expected = before.x_m + before.vx_m_s*abs(before.vx_m_s)/.24
    held = []
    for _ in range(300):
        reference = planner.sample
        tracker.predict(obs(), reference)
        assert reference.hold_x_m == pytest.approx(expected)
        if reference.holding:
            if not held:
                assert tracker.blend == 0.
            held.append(reference.x_m)
            assert reference.vx_m_s == reference.ax_m_s2 == 0.
        planner.advance()
    assert len(set(held)) == 1
    assert tracker.blend == 1


def test_legacy_and_initial_holds_ignore_gain():
    tracker = HoldPositionLQR(.09, 1.12)
    base_policy = ReferenceLQR(.09)
    for t in (0., .1, 1., 4.):
        ref = Reference(t, 0., 0., 0., 0., True)
        np.testing.assert_array_equal(tracker.predict(obs(), ref), base_policy.predict(obs(), ref))
        np.testing.assert_array_equal(tracker.predict(obs()), base_policy.predict(obs()))
        assert tracker.blend == tracker.supplement_nm == 0.


@pytest.mark.parametrize("direction", (-1, 1))
def test_supplement_is_bounded_and_total_is_clipped(direction):
    tracker = HoldPositionLQR(.09, 2.24)
    tracker.predict(obs(), Reference(0.,0.,.01,0.,None,False))
    tracker.predict(obs(), Reference(.01,0.,0.,0.,0.,True))
    holding = Reference(.51,0.,0.,0.,0.,True)
    observation = obs(direction*4.)
    observation[0] = direction*.5
    assert tracker.predict(observation, holding)[0] == direction
    assert tracker.supplement_nm == direction*SUPPLEMENT_LIMIT_NM


@pytest.mark.parametrize("direction", (-1, 1))
def test_seeded_symmetric_motion_and_hold(direction):
    p = base.scenario("signed", 1400, [(0,"speed",direction*.075),(350,"speed",0.)])
    record, = stage.freeze_records([p], 812001)
    a = stage.simulate(record, 1.12)
    assert stage.simulate(record, 1.12) == a
    end = a["samples"][-1]
    result = stage.metrics(a, record, 1.12, base.ACCEPTANCE)
    assert result["passed"]
    assert end["x_m"]*direction > .2
    assert result["holds"][0]["speed_settle_after_hold_s"] < 1.
    assert result["holds"][0]["settle_after_hold_s"] < 7.5
    assert result["unload_cycles"] == result["saturation_steps"] == 0
    assert min(result["min_left_n"], result["min_right_n"]) > 25


def test_new_observation_and_blend_evidence_fails_closed():
    p = base.scenario("tamper", 380, [(0,"speed",.05)])
    record, = stage.freeze_records([p], 812003)
    raw = stage.simulate(record, 1.12)
    for field, value in (("blend", .5), ("supplement_nm", .03), ("observation", [0.]*10),
                         ("action", 2.), ("left_nm",float("nan")), ("min_left_n",90.)):
        bad = deepcopy(raw)
        bad["controls"][20][field] = value
        with pytest.raises(ValueError, match="INVALID_EVIDENCE"):
            stage.metrics(bad, record, 1.12, base.ACCEPTANCE)
    raw["samples"][-1]["pitch_deg"] = 4.
    with pytest.raises(ValueError, match="INVALID_EVIDENCE"):
        stage.metrics(raw, record, 1.12, base.ACCEPTANCE)


def test_original_deadline_and_metric_unchanged():
    suite = stage.original_suite()
    acceptance = suite["payload"]["acceptance"]
    assert acceptance["settle_s_after_hold"] == 7.50
    assert acceptance["settle_dwell_s"] == .50
    with gzip.open(stage.ORIGINAL_ARCHIVE/"brake_to_stop.json.gz", "rt") as stream:
        result = base.tracking_metrics(json.load(stream), acceptance)
    assert result["reasons"] == ["hold_settle"]
    assert result["holds"][0]["speed_settle_after_hold_s"] == .16
    assert result["holds"][0]["settle_after_hold_s"] == pytest.approx(7.69)


def test_old_frozen_bundle_tampering_rejected(tmp_path, monkeypatch):
    old = stage.original_suite()
    old["payload"]["acceptance"]["settle_s_after_hold"] += .5
    old["sha256"] = base.canonical_digest(old["payload"])
    changed = tmp_path/"altered.json"
    changed.write_text(json.dumps(old))
    monkeypatch.setattr(stage,"ORIGINAL",changed)
    with pytest.raises(ValueError, match="changed"):
        stage.original_suite()


def test_stationary_physical_parity_uses_revised_adapter():
    row = historical.historical_groups()["selection15"][0]
    result = check((row, 1.12))
    assert result["cycles"] == 500 and result["pass"]



def test_opposing_supplement_is_added_before_clipping():
    tracker = HoldPositionLQR(.09, 2.24)
    observation = obs(-.12)
    observation[0] = (8.06-2.24*float(observation[2]))/39.25
    tracker.predict(observation, Reference(0.,0.,.01,0.,None,False))
    tracker.predict(observation, Reference(.01,0.,0.,0.,0.,True))
    ref = Reference(.51,0.,0.,0.,0.,True)
    assert float(ReferenceLQR(.09).predict(observation,ref)[0])*8 == 8.
    assert float(tracker.predict(observation,ref)[0])*8 == pytest.approx(7.94, abs=1e-6)
    assert tracker.supplement_nm == -.12
