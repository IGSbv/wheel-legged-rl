"""Reference timing, playback integrity and physical tracking regressions."""

from copy import deepcopy

import numpy as np
import pytest

from controllers.balance_controller import BalanceGains
from controllers.reference_tracking import CONTROL_DT_S as DT
from controllers.reference_tracking import LongitudinalReference, Reference, ReferenceLQR
from rl.policies import LQRPolicy
from scripts.run_stage8 import (ACCEPTANCE, canonical_digest, freeze, hold_check, load_confirmation, scenario,
                                simulate, tracking_metrics, validate_profile)


def samples(planner, count):
    return [planner.sample] + [planner.advance() for _ in range(count)]


def test_velocity_analytic_integration_off_grid():
    planner = LongitudinalReference(.03)
    planner.command_speed(.053)
    rows = samples(planner, 160)
    deadline = .053 / .12
    for i, row in enumerate(rows):
        t = i * DT
        ramp = min(t, deadline)
        assert row.time_s == t
        assert row.x_m == pytest.approx(.03 + .06*ramp**2 + .053 * (t-ramp))
        assert row.vx_m_s == pytest.approx(.12 * ramp)
    assert rows[-1].ax_m_s2 == 0.
    assert rows[-1].hold_x_m is None


@pytest.mark.parametrize("speed", [.103, -.103])
def test_stop_freezes_predicted_target(speed):
    planner = LongitudinalReference(-.017)
    planner.command_speed(speed)
    current = samples(planner, 175)[-1]
    planner.command_speed(0.)
    expected = current.x_m + speed*abs(speed)/.24
    assert planner.sample.x_m == current.x_m
    assert planner.sample.vx_m_s == current.vx_m_s
    assert planner.sample.hold_x_m == pytest.approx(expected)
    rows = samples(planner, 300)
    assert rows[-1].x_m == pytest.approx(expected)
    assert rows[-1].vx_m_s == 0 and rows[-1].holding
    held = [r.x_m for r in rows if r.holding]
    assert len(set(held)) == 1


def test_reversal_continuity_and_bounds():
    planner = LongitudinalReference()
    planner.command_speed(.15)
    initial = samples(planner, 173)[-1]
    planner.command_speed(-.15)
    assert planner.sample.x_m == initial.x_m and planner.sample.vx_m_s == initial.vx_m_s
    assert planner.sample.ax_m_s2 == -.12
    rows = samples(planner, 320)
    assert rows[125].vx_m_s == pytest.approx(0.)
    assert rows[250].vx_m_s == -.15
    assert max(abs(r.vx_m_s) for r in rows) <= .15 + 1e-12
    assert max(abs(r.ax_m_s2) for r in rows) <= .12
    assert rows[250].x_m == pytest.approx(initial.x_m)


@pytest.mark.parametrize("target", [0., .02, .51, -.41])
def test_position_approach_and_midflight_commands(target):
    planner = LongitudinalReference()
    planner.command_speed(.15)
    current = samples(planner, 125)[-1]
    planner.command_position(target)
    assert planner.sample.x_m == current.x_m and planner.sample.vx_m_s == current.vx_m_s
    rows = samples(planner, 1200)
    for old, new in zip(rows, rows[1:]):
        assert abs(new.x_m - old.x_m) <= .15 * DT + 1e-12
        assert abs(new.vx_m_s - old.vx_m_s) <= .12 * DT + 1e-12
    assert rows[-1].holding
    assert rows[-1].x_m == target and rows[-1].vx_m_s == 0.


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -.151, .151])
def test_rejects_impossible_speed(bad):
    with pytest.raises(ValueError):
        LongitudinalReference().command_speed(bad)


def test_reference_controller_offsets_preserve_units_and_clip():
    obs = np.array([.01, -.1, 0.25, .12, .12/.09, 0, 0, 0, 0, .3], dtype=np.float32)
    source = obs.copy()
    standalone = LQRPolicy(BalanceGains())
    tracking = ReferenceLQR(.09)
    target = Reference(0, .25, .12, .12, None, False)
    expected = obs.copy()
    expected[2:5] = 0.
    np.testing.assert_allclose(tracking.predict(obs, target), standalone.predict(expected), atol=1e-8, rtol=0)
    np.testing.assert_array_equal(tracking.predict(obs), standalone.predict(obs))
    np.testing.assert_array_equal(obs, source)
    assert tracking.predict(obs, Reference(0, -100., 0., 0., None, False))[0] == 1.
    assert tracking.predict(obs, Reference(0, +100., 0., 0., None, False))[0] == -1.
    with pytest.raises(ValueError, match="finite"):
        tracking.predict(obs, Reference(0, float("nan"), 0., 0., None, False))


@pytest.mark.parametrize("direction", [-1, 1])
def test_physical_drive_is_deterministic_and_keeps_support(direction):
    speed = direction * .075
    p = scenario("direction", 320, [(0, "speed", speed)], cruise=[250, 320, speed])
    a, b = simulate(p, 8123), simulate(p, 8123)
    assert a == b
    result = tracking_metrics(a)
    assert result["passed"], result["reasons"]
    assert direction * a["samples"][-1]["x_m"] > .1
    assert direction * a["samples"][-1]["vx_m_s"] > .05
    assert result["unload_cycles"] == 0
    assert min(result["min_left_n"], result["min_right_n"]) > 25
    assert result["torque_peak_nm"] < 8


def test_hold_metric_requires_remaining_dwell_and_directed_overshoot():
    x = np.full(100, .20)
    v = np.zeros(100)
    x[11] = .237
    x[20] = .215
    v[26] = .012
    result = hold_check(x, v, .20, 1, 10, 19, 90, ACCEPTANCE)
    assert result["directed_overshoot_m"] == pytest.approx(.037)
    assert result["settle_from_command_s"] == pytest.approx(.17)
    assert result["settle_after_hold_s"] == pytest.approx(.08)
    assert hold_check(x, v, .20, 1, 10, 19, 55, ACCEPTANCE)["settle_after_hold_s"] is None


def test_invalid_trace_has_no_verdict():
    raw = simulate(scenario("clip", 250), 3123)
    bad = deepcopy(raw)
    bad["controls"][3]["min_left_n"] = float("nan")
    with pytest.raises(ValueError, match="INVALID_EVIDENCE"):
        tracking_metrics(bad)
    raw["samples"].pop()
    with pytest.raises(ValueError, match="INVALID_EVIDENCE"):
        tracking_metrics(raw)


def test_fingerprint_and_configuration_pairing(tmp_path):
    import json

    path = tmp_path/"frozen.json"
    freeze(path)
    valid = load_confirmation(path)
    assert len(valid["payload"]["scenarios"]) == 10
    for field, value in (("controller", "wrong"), ("limits", {}), ("acceptance", {}), ("source_sha1", "0")):
        changed = deepcopy(valid)
        changed["payload"][field] = value
        changed["sha256"] = canonical_digest(changed["payload"])
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="mismatch"):
            load_confirmation(path)


def test_profile_requires_sorted_unique_in_range_command_times():
    with pytest.raises(ValueError, match="controller ticks"):
        validate_profile(scenario("duplicate", 500, [(1, "speed", .05), (1, "speed", 0.)]))



@pytest.mark.parametrize(("collection", "field", "index"), [
    ("samples", "qpos", 0), ("controls", "force", 2),
    ("samples", "reference", "x_m"), ("controls", "min_left_n", None),
])
def test_corrupt_evidence_is_rejected(collection, field, index):
    raw = simulate(scenario("tamper", 250), 9787)
    row = raw[collection][21]
    if index is None:
        del row[field]
    else:
        row[field][index] += .02
    with pytest.raises(ValueError, match="INVALID_EVIDENCE"):
        tracking_metrics(raw)
