"""Stage 9A causal labels, policy, provenance and physical checks."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from controllers.command_imitation import ACTION_SCALE_NM, CommandMLP, ReferenceBlend, SCALE, StudentPolicy, feature_vector
from controllers.hold_position_tracking import HoldPositionLQR
from controllers.reference_tracking import LongitudinalReference, Reference
from docs.stage9a.evaluate import assess, autonomous
from scripts import run_stage8 as phys
from scripts import run_stage8_1 as teacher
from scripts import stage9a_data as data
from scripts import stage9a_train as train


def test_current_features_cover_teacher_action_and_hold_state():
    ref=LongitudinalReference()
    ref.command_speed(.114)
    clock=ReferenceBlend()
    expert=HoldPositionLQR(.09,2.24)
    rng=np.random.default_rng(900)
    for tick in range(420):
        if tick==170:
            ref.command_speed(0.)
        if tick==335:
            ref.command_speed(-.094)
        current=ref.sample
        o=np.asarray([.01,-.12,.34,.122,1.24,0.,0.,0.,0.,.1])+rng.normal(0.,.002,10)
        o=o.astype(np.float32)
        b=clock.update(current)
        feature=feature_vector(o,current,b)
        tau=float(expert.predict(o,current)[0])*ACTION_SCALE_NM
        prediction=np.clip(feature.astype(float)@[39.25,.28,2.24,26.16-.5/.09,-.5,2.24],-8.,8.)
        assert tau==pytest.approx(prediction,abs=2e-6)
        assert b==expert.blend
        unrelated=o.copy()
        unrelated[5:]=7.
        np.testing.assert_array_equal(feature,feature_vector(unrelated,current,b))
        ref.advance()


def test_hold_entry_and_exit_require_only_causal_ref():
    clock=ReferenceBlend()
    moving=Reference(0.,.1,.05,0.,None,False)
    hold=Reference(.01,.1,0.,0.,.1,True)
    assert clock.update(moving)==0.
    assert clock.update(hold)==0.
    assert clock.update(replace(hold,time_s=.26))==.5
    assert clock.update(replace(moving,time_s=.28))==pytest.approx(.54)
    assert clock.update(replace(moving,time_s=.30))==pytest.approx(.5)
    with pytest.raises(ValueError,match="backwards"):
        clock.update(hold)


def test_phase_balance_has_equal_total_weight_without_duplicates():
    phase=np.repeat(np.arange(len(data.PHASES)),[1,12,5,9,11,3,24]).astype(np.uint8)
    w=train.phase_weights(phase)
    assert len(w)==len(phase)
    np.testing.assert_allclose(np.bincount(phase,weights=w),len(phase)/len(data.PHASES),rtol=1e-6)


def test_frozen_split_cannot_share_state_or_schedule():
    split=data.load_protocol()["payload"]["splits"]
    for key in ("initial","profile"):
        duplicate=deepcopy(split)
        if key=="profile":
            duplicate["validation"][0][key]["commands"]=duplicate["train"][0][key]["commands"]
        else:
            duplicate["confirmation"][0][key]=duplicate["validation"][0][key]
        with pytest.raises(ValueError,match="Shared"):
            data.validate_splits(duplicate)


def test_preaction_label_reconstruction_and_mismatch():
    p=phys.scenario("signed",350,[(0,"speed",.08)],pitch=.61)
    record,=teacher.freeze_records([p],9191)
    trace=teacher.simulate(record,2.24)
    features,labels,_,audit=data.annotations(trace,teacher_commands=True)
    first=trace["controls"][0]
    np.testing.assert_array_equal(features[0],feature_vector(first["observation"],Reference(**trace["samples"][0]["reference"]),0.))
    assert labels[0]==first["action"]
    assert audit[0]["tick"]==0 and audit[0]["action_nm"]==first["left_nm"]
    corrupted=deepcopy(trace)
    corrupted["controls"][0]["action"]=corrupted["controls"][1]["action"]
    with pytest.raises(ValueError,match="alignment"):
        data.annotations(corrupted,teacher_commands=True)


def test_fixed_normalization_odd_sign_and_clip():
    net=CommandMLP()
    vector=torch.tensor(SCALE)
    torch.testing.assert_close(net(vector),(net.net(torch.ones(6))-net.net(-torch.ones(6))).squeeze()/2)
    actor=StudentPolicy(net)
    a,_=actor.command(vector.numpy())
    aa,_=actor.command(-vector.numpy())
    assert a[0]==-aa[0]
    for weight in net.parameters():
        with torch.no_grad():
            weight.fill_(1.)
    assert actor.command(vector.numpy())[0][0]==1.
    assert actor.command(-vector.numpy())[0][0]==-1.


def test_checkpoint_load_and_metadata_binding(tmp_path):
    train.configure(42)
    dataset={"sha256":"test","payload":{"protocol_sha256":"protocol","model_sha1":"mjcf"}}
    p=train.binding(dataset)
    model=CommandMLP()
    opt=torch.optim.Adam(model.parameters())
    start=train.save_epoch(tmp_path/"epoch_000.pt",model,opt,p,0,66)
    end=train.save_epoch(tmp_path/"epoch_001.pt",model,opt,p,1,66)
    manifest={"seed":66,"epochs":1,"initial_checkpoint_sha256":start,"provenance":p,"selected_epoch":1,
              "history":[{"epoch":1,"checkpoint":"epoch_001.pt","checkpoint_sha256":end,
                          "validation":{"macro_rmse_nm":.001}}]}
    phys.write_json(tmp_path/"manifest.json",manifest)
    restored,_=train.selected_model(tmp_path,dataset,expected_seed=66)
    v=np.array(SCALE,dtype=np.float32)
    np.testing.assert_array_equal(StudentPolicy(restored).command(v)[0],StudentPolicy(model).command(v)[0])
    wrong=deepcopy(dataset)
    wrong["sha256"]="different"
    with pytest.raises(ValueError,match="metadata mismatch"):
        train.selected_model(tmp_path,wrong,expected_seed=66)


def test_deterministic_autonomous_and_evidence_rejection():
    train.configure(66)
    net=CommandMLP()
    with torch.no_grad():
        for t in net.parameters():
            t.zero_()
    actor=StudentPolicy(net)
    record,=teacher.freeze_records([phys.scenario("rest",250)],9777)
    first=autonomous(record,actor)
    assert autonomous(record,actor)==first
    raw,_,shadow=assess(first,record,actor)
    assert raw["steps"]==len(first["controls"]) and shadow["student_raw_clip_ticks"]==0
    assert raw["invalid_evidence"]==0 and first["terminated"]
    changed=deepcopy(first)
    changed["controls"][5]["student_features"][0]=4.
    with pytest.raises(ValueError,match="INVALID_EVIDENCE"):
        assess(changed,record,actor)
    changed=deepcopy(first)
    changed["samples"][-1]["pitch_deg"]=4.
    with pytest.raises(ValueError,match="INVALID_EVIDENCE"):
        assess(changed,record,actor)


def test_historical_teacher_output_matches_archived_route():
    bundle,_=data.historical()
    record=next(row for row in bundle["payload"]["scenarios"] if row["profile"]["name"]=="brake_to_stop")
    raw=teacher.simulate(record,2.24)
    before=data.archive(data.OLDER/"regression/brake_to_stop.json.gz")
    assert raw==before
