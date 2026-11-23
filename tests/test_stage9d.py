"""Release regressions for Stage 9D supervised-only startup recovery."""

import numpy as np
import pytest
import torch

from controllers.reference_tracking import Reference
from docs.stage9c import replay
from docs.stage9d import audit, collect, protocol
from docs.stage9d.controller import BOUND_NM, CorrectionNet, RecoveryStudent, StartupBlend
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as legacy


def held(t, x_ref=0.):
    return Reference(t,x_ref,0.,0.,x_ref,True)


def observed(x):
    o=np.zeros(10,dtype=np.float32)
    o[2]=x
    return o


def test_alias_and_seven_feature_sufficiency():
    row=audit.alias()
    assert row["torque_gap_nm"]==pytest.approx(.2544,abs=1e-7)
    np.testing.assert_allclose(audit.estimate([*row["six_features"],1.]),row["held_nm"],atol=2e-7,rtol=0.)
    np.testing.assert_allclose(audit.estimate([*row["six_features"],0.]),row["moving_nm"],atol=2e-7,rtol=0.)


def test_startup_gate_latches_once_ramps_and_clears_before_action():
    x=observed(.065)
    mode=StartupBlend()
    assert mode.update(x,held(0.))==0.
    assert mode.update(x,held(.1))==.25
    assert mode.update(x,held(.4))==1.
    assert mode.update(x,Reference(.41,0.,0.,.12,None,False))==0.
    assert mode.update(x,held(.8))==0.
    near=StartupBlend()
    assert near.update(observed(.0339),held(0.))==0.
    assert near.update(x,held(.2))==0.
    threshold=StartupBlend()
    exact=np.zeros(10)
    exact[2]=.034
    assert threshold.update(exact,held(0.))==0.
    assert threshold.update(exact,held(.4))==0.


def test_odd_correction_and_hard_bound():
    m=CorrectionNet()
    x=torch.randn(51,7)
    x[:,6].uniform_()
    actual=m(x)
    reflected=m(x*m.reflection)
    torch.testing.assert_close(actual,-reflected,atol=0.,rtol=0.)
    assert torch.max(torch.abs(actual))<=BOUND_NM
    z=x.clone()
    z[:,6]=0.
    assert torch.count_nonzero(m(z))==0


def test_exact_inactive_bypass_does_not_evaluate_correction(monkeypatch):
    module=CorrectionNet()
    expert=RecoveryStudent(72,module)
    def forbidden(_):
        raise AssertionError("Inactive pass-through executed learned correction")
    monkeypatch.setattr(module,"requested",forbidden)
    o=observed(.020)
    for t in (0.,.01,.02):
        prediction=expert.predict(o,held(t))
        assert expert.telemetry["base_nm"]==8.*float(prediction[0])
        assert expert.telemetry["residual_nm"]==0.


def test_actuator_mapping_clips_residual_and_final_wheel_torque(monkeypatch):
    module=CorrectionNet()
    s=RecoveryStudent(72,module)
    def base(_):
        return np.array([.99],dtype=np.float32),.99
    monkeypatch.setattr(s.backbone,"command",base)
    monkeypatch.setattr(module,"requested",lambda _:torch.tensor(1.))
    assert float(s.predict(observed(.06),held(0.))[0])==float(np.float32(.99))
    assert float(s.predict(observed(.06),held(.01))[0])==1.
    assert s.telemetry["residual_clipped"] and s.telemetry["wheel_clipped"]
    assert s.telemetry["residual_nm"]==.40


def test_future_command_cannot_alter_prearrival_states_or_actions():
    a=phys.scenario("past_a",320,[(48,"speed",.074)],x=.055,pitch=-.9,speed=.048,reference_x=0.)
    b={**a,"name":"past_b","commands":[[48,"speed",-.096]]}
    rows=legacy.freeze_records([a,b],945800)
    module=CorrectionNet()
    r1,r2=(replay.simulate(r,lambda _:RecoveryStudent(72,module),prefix=80) for r in rows)
    assert r1["initial"]==r2["initial"]
    assert r1["controls"][:48]==r2["controls"][:48]
    assert r1["samples"][:48]==r2["samples"][:48]
    assert r1["controls"][55:]!=r2["controls"][55:]


def test_label_timing_zero_and_exact_applied_subtraction():
    a=phys.scenario("label",310,[(225,"speed",.055)],x=.046,pitch=-1.,speed=.042,reference_x=0.)
    r,=legacy.freeze_records([a],945821)
    raw=replay.simulate(r,collect.teacher,prefix=25)
    result=collect.label_trace(raw)
    assert not result["target_nm"][0].any()
    assert np.array_equal(result["expert_applied_nm"],[c["left_nm"] for c in raw["controls"]])
    np.testing.assert_array_equal(result["target_nm"][1:],
                  result["expert_applied_nm"][1:,None]-result["bc_applied_nm"][1:])
    raw["controls"][12]["left_nm"]+=.01
    with pytest.raises(ValueError,match="pre-action"):
        collect.label_trace(raw)


def test_frozen_partition_integrity_and_legacy_fingerprint():
    doc=protocol.load()
    parts=doc["payload"]["splits"]
    assert {s:len(r) for s,r in parts.items()}==protocol.SPLITS
    assert all(sum(r["profile"]["side"]=="positive" for r in records)*2==len(records) for records in parts.values())
    assert len(protocol.historical()["stage9b_preserved"])==16
