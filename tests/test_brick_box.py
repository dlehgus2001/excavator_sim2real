"""Physical-task contract checks; no simulator or training dependencies."""
import numpy as np
import pytest
from excavator_core import interface as I
from excavator_core.brick_box import (brick_corners,DepositTracker,RewardState,
    integrate_target,observation,episode_flags,supported,max_box_penetration)

Q = np.array([[1.,0,0,0]])
H = np.array([[.2,.1,.1]])
FAR = np.array([[0,0,3],[0,0,4]])


def test_corners_rotate():
    q = np.array([[np.cos(np.pi/4),0,0,np.sin(np.pi/4)]])
    c = brick_corners(np.zeros((1,3)),q,H)
    np.testing.assert_allclose(np.max(np.abs(c),axis=1),[[.1,.2,.1]],atol=1e-12)


def test_reset_overlap_uses_obb_axes():
    h=np.repeat(H,2,axis=0)
    q=np.repeat(Q,2,axis=0)
    assert max_box_penetration(brick_corners([[0,0,1],[.5,0,1]],q,h))==0
    assert max_box_penetration(brick_corners([[0,0,1],[.3,0,1]],q,h))==pytest.approx(.1)
    assert max_box_penetration(brick_corners([[0,0,1],[0,0,1.2]],q,h))==pytest.approx(0,abs=1e-12)


def tracker():
    t = DepositTracker([[7,3,.1]])
    t.update(np.array([[6.,3,1.2]]),Q,H,np.zeros((1,6)),FAR)
    return t


def tick(t,p=None,v=None,segment=FAR,q=Q):
    return t.update(np.array([[4,3,.1]]) if p is None else np.array([p]),q,H,
                    np.zeros((1,6)) if v is None else np.array([v]),segment)


def test_persistence_revocation_and_initial_exclusion():
    t = tracker()
    for _ in range(I.BB_SETTLE_STEPS-1):
        assert not tick(t)[0][0]
    assert tick(t)[0][0]
    assert not tick(t,p=[6,3,.1])[0][0]
    initial = DepositTracker([[4,3,.1]])
    initial.over_wall[:]=True
    for _ in range(20):
        assert not tick(initial)[0][0]


@pytest.mark.parametrize('p,v,segment',[
    ([5.3,3,.1],None,FAR),([4,3,.1],[.1,0,0,0,0,0],FAR),
    ([4,3,.1],None,np.array([[4,3,0],[4,3,1]])),
    ([4,3,.5],None,FAR),([4,3,.9],None,FAR),([4,3,-.1],None,FAR)])
def test_metric_rejects_corner_motion_bucket_hover_and_tunnel(p,v,segment):
    t = tracker()
    for _ in range(20):
        assert not tick(t,p,v,segment)[0][0]


def test_crossing_history_and_rotation():
    t = tracker()
    tick(t,p=[6,3,.1])
    assert not t.over_wall[0]
    for _ in range(20):
        assert not tick(t)[0][0]
    t = tracker()
    q=np.array([[np.cos(np.pi/8),0,0,np.sin(np.pi/8)]])
    for _ in range(20):
        assert not tick(t,p=[5.3,3,.1],q=q)[0][0]


def test_support_stack_requires_grounded_chain():
    c = brick_corners(np.array([[4,3,.1],[4,3,.3]]),np.repeat(Q,2,axis=0),np.repeat(H,2,axis=0))
    assert supported(c,np.zeros((2,6))).all()
    assert not supported(c+np.array([0,0,.5]),np.zeros((2,6))).any()


def reward(r,count=0,novel=False,phi=.5,action=None):
    return r.update(count,np.array([novel]),phi,np.zeros(4) if action is None else action,
                    np.zeros(4),np.zeros(4),np.zeros(4),[],None)[1]


def test_reward_no_oscillation_farming_and_novel_reset():
    r=RewardState()
    assert reward(r)['progress']==1
    assert reward(r,phi=.2)['progress']==0
    assert reward(r)['progress']==0
    assert reward(r,count=1,novel=True,phi=.1)['deposit']==10
    assert reward(r,count=0,phi=.1)['deposit']==-10
    assert reward(r,count=1,phi=.1)['deposit']==10
    assert reward(r,count=1,phi=.1)['progress']==0
    assert reward(r,count=1,phi=.2)['progress']==pytest.approx(.2)
    assert reward(r,count=0,phi=.1)['progress']==0
    assert reward(r,count=1,phi=.2)['progress']==0


def test_initial_potential_does_not_pay_free_progress():
    r=RewardState(initial_potential=.3)
    assert reward(r,phi=.3)['progress']==0
    assert reward(r,phi=.4)['progress']==pytest.approx(.2)


def test_action_bounds_and_antiwindup():
    q=np.array([-.5,.2,.9,0])
    t=integrate_target(np.ones(4)*10,q,np.ones(4)*100,1/60)
    assert np.all(t<=q+I.BB_TGT_LEAD+1e-12)
    assert np.all(t<=I.JLIM_HI)
    with pytest.raises(ValueError):
        integrate_target(q,q,[np.nan]*4,1/60)


def test_observation_order_padding_and_flags():
    q=np.array([-.5,.2,.9,0])
    obs=observation(q,np.zeros(4),q,np.zeros(4),np.zeros(4),np.zeros(3),0,np.zeros(3),
                    np.array([[1.,0,0]]),np.array([False]),0,0,0)
    assert obs.shape==(57,) and obs.dtype==np.float32 and np.isfinite(obs).all()
    np.testing.assert_array_equal(obs[29:32],[.125,0,0])
    np.testing.assert_array_equal(obs[32:53],np.zeros(21))
    assert episode_flags(0,600)==(False,True,None)
    assert episode_flags(1,600)==(True,False,'success')
    assert episode_flags(0,1,reachable=False)==(True,False,'no_reachable')
    assert episode_flags(0,1,finite=False)==(True,False,'nonfinite')
