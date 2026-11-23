"""Actor transfer, Gaussian PPO, physical reward, clock and checkpoint regressions."""

import numpy as np
import pytest
import torch
from scipy.stats import norm

from controllers.command_imitation import StudentPolicy, feature_vector
from controllers.reference_tracking import Reference
from rl import stage9b as s
from scripts.run_stage9b import snapshot, load_bundle


def test_bc_actor_transfer_and_fresh_matched_critic():
    copies=[s.initialize(arm,69) for arm in s.ARMS]
    source=s.bc_actor(66)
    for actor,critic,anchor,opt in copies:
        assert not opt.state and not any(p.requires_grad for p in anchor.parameters())
        assert all(torch.equal(t,copies[0][1].state_dict()[k]) for k,t in critic.state_dict().items())
    for actor,_,_,_ in copies[:2]:
        assert all(torch.equal(w,source.state_dict()[k]) for k,w in actor.state_dict().items())
        o=feature_vector(np.zeros(10),Reference(0.,.1,.1,0.,None,False),0.)
        np.testing.assert_array_equal(StudentPolicy(actor).command(o)[0],StudentPolicy(source).command(o)[0])
        torch.testing.assert_close(actor(torch.from_numpy(o)), -actor(-torch.from_numpy(o)))
        assert StudentPolicy(actor).command(np.zeros(6,dtype=np.float32))[0][0]==0
    assert any(not torch.equal(w,source.state_dict()[k]) for k,w in copies[2][0].state_dict().items())


def test_latent_gaussian_correct_at_tail_and_ppo_ratio():
    z=torch.tensor([-1.1,-.01,.01,1.2],dtype=torch.double)
    old=torch.tensor([-1.02,0.,0.,1.04],dtype=torch.double)
    sigma=.04
    mean=(old+.005).requires_grad_()
    lp=s.latent_logp(z,old,sigma)
    np.testing.assert_allclose(lp.numpy(),norm.logpdf(z.numpy(),old.numpy(),sigma),atol=1e-12)
    a=torch.tensor([1.,-1.,1.,-1.],dtype=torch.double)
    loss,ratio=s.policy_loss(mean,z,old,a,sigma)
    torch.testing.assert_close(ratio,(s.latent_logp(z,mean,sigma)-lp).exp())
    _,same=s.policy_loss(old,z,old,a,sigma)
    torch.testing.assert_close(same,torch.ones_like(same),atol=0,rtol=0)
    assert (lp!=s.latent_logp(z.clamp(-1,1),old,sigma))[[0,3]].all()
    loss.backward()
    assert mean.grad is not None and mean.grad.abs().sum()>0
    assert s.gaussian_entropy(sigma)==pytest.approx(norm.entropy(scale=sigma))


def test_anchor_physical_units_and_frozen_gradient():
    current=torch.tensor([.01,-.02],requires_grad=True)
    ref=torch.zeros(2,requires_grad=True)
    a=s.anchor_loss(current,ref)
    assert float(a.detach())==pytest.approx((.08**2+.16**2)/2)
    a.backward()
    assert ref.grad is None and current.grad.tolist()==pytest.approx([.64,-1.28])


def test_gae_time_limit_bootstrap_and_true_failure():
    rewards=np.array([[1.,1.],[2.,2.]])
    val=np.zeros_like(rewards)
    next_value=np.array([[5.,5.],[0.,0.]])
    term=np.array([[True,False],[False,False]])
    done=np.array([[True,True],[True,True]])
    advantage,ret=s.gae(rewards,val,next_value,term,done)
    np.testing.assert_allclose(advantage,[[1.,1.+s.CONFIG["gamma"]*5.],[2.,2.]])
    np.testing.assert_array_equal(advantage,ret)


def test_reward_uses_relative_state_and_physical_effort():
    kw=dict(x=.3,v=.1,pitch=0.,rate=0.,torque=.11,previous=.1,min_load=39.,contact=False,failed=False)
    target=Reference(0.,.3,.1,0.,None,False)
    a=s.score_reward(ref=target,**kw)
    b=s.score_reward(ref=Reference(0.,.8,.1,0.,None,False),**{**kw,"x":.8})
    assert a==b and a["effort"]<0 and a["slew"]<0 and a["position"]==.60
    c=s.score_reward(ref=target,**{**kw,"v":0.,"failed":True,"min_load":0.})
    assert c["velocity"]<a["velocity"] and c["terminal"]==-8. and c["support"]<0.


def test_fixed_matched_exposure_and_independent_resets():
    bundle=load_bundle()
    assert s.ACTUAL==53248 and len(bundle["payload"]["independent"])==20
    slots=s.training_slots()
    cats=[r["profile"]["category"] for rows in slots for r in rows]
    assert all(cats.count(label)*s.SLOT==6656 for label in set(cats))
    a,b=(s.TaskStream(v) for v in slots[:2])
    before=b.features.copy(),b.env.data.qpos.copy(),b.tick
    _,_,_,reward,row=a.step(np.float32(.1))
    assert row["force_nm"]==float(np.float32(.1))*8. and len(reward)==9
    np.testing.assert_array_equal(before[0],b.features)
    np.testing.assert_array_equal(before[1],b.env.data.qpos)
    assert b.tick==before[2]


def test_checkpoint_binding_and_optimizer(tmp_path):
    actor,critic,_,optimizer=s.initialize(s.ARMS[0],69)
    recipe={"protocol_sha256":"test","exploration_sd_nm":.025,"anchor_coefficient":30.}
    ident=s.actor_identity(s.ARMS[0],69,recipe)
    file=tmp_path/"initial.pt"
    snapshot(file,ident,0,actor,critic,optimizer)
    model,_,loaded,_=s.verify_checkpoint(file,ident,0)
    assert not loaded.state
    assert all(torch.equal(w,actor.state_dict()[k]) for k,w in model.state_dict().items())
    with pytest.raises(ValueError,match="identity"):
        s.verify_checkpoint(file,{**ident,"seed":71},0)



def test_original_mujoco_environment_contract():
    from stable_baselines3.common.env_checker import check_env
    check_env(s.WheelLeggedBalanceEnv(), warn=True)
