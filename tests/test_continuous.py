"""Meaningful core contracts; no torch or Isaac runtime required."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from excavator_core import interface as I, kinematics as K, gridmap as G
from excavator_core import waypoints as W, motion as M, tracker as T, terrain_target as TT
from excavator_core.mission import Mission, Stage


def test_fk_batch_and_pitch():
    qs=np.random.default_rng(1).uniform(I.JLIM_LO,I.JLIM_HI,(100,4))
    geom=K.geom_from_scene([1.,2.,I.BASE_Z_V1])
    np.testing.assert_allclose(T.fk_batch(qs,geom),K.forward(qs,geom),atol=1e-9)
    for q in qs:
        np.testing.assert_allclose(T.fk_batch(q,geom)[0],K.arm_joint_positions(q,geom)[-1],atol=1e-9)
        assert abs(float(W.pitch_error_deg(W.bucket_pitch_deg(q,geom),I.CX_PITCH_OFFSET_DEG+np.degrees(sum(q[:3])))))<1e-9
    assert W.pitch_error_deg(179,-179)==2


def test_waypoint_wrap_carry_and_arrivals():
    geom=K.GEOM_V1
    a=K.cyl_to_world(4,np.radians(179),1.,geom)
    b=K.cyl_to_world(6,np.radians(-179),3.,geom)
    path=W.three_point_path(a,b,geom,'carry')
    axis=geom.base_xyz[:2]+geom.p_cab[:2]
    assert abs(np.linalg.norm(path[1,:2]-axis)-5)<1e-10
    assert path[1,2]==3
    assert path[1,0]<axis[0]-4.99
    ps=W.PathState(path)
    assert W.advance(ps,path[1])==1
    assert W.advance(ps,path[2])==1 and ps.done
    assert W.advance(ps,path[2])==0


def test_predig_reachable():
    g=W.predig_goal(np.array([4.,-3.,1.0]),K.GEOM_V1)
    _,res=K.inverse(g,target_pitch=np.radians(I.CX_PITCH_APPROACH_DEG-I.CX_PITCH_OFFSET_DEG))
    assert res<.05


def test_env_obs_limits_autoreset_and_zero():
    env=T.KinematicArmEnv(4,12)
    q=env.q.copy()
    obs,_,_,_=env.step(np.zeros((4,4)))
    assert obs.shape==(4,38) and np.isfinite(obs).all()
    np.testing.assert_array_equal(env.q,q)
    assert list(T.OBS_LAYOUT.values())[0][0]==0
    slices=list(T.OBS_LAYOUT.values())
    assert all(a[1]==b[0] for a,b in zip(slices,slices[1:])) and slices[-1][1]==38
    env.steps[:]=I.CX_EPISODE_STEPS-1
    _,r,done,infos=env.step(np.ones((4,4)))
    assert done.all() and np.isfinite(r).all()
    assert all(i['terminal_observation'].shape==(38,) for i in infos)
    for _ in range(40):
        env.step(np.ones((4,4)))
        assert np.all(env.q>=I.JLIM_LO) and np.all(env.q<=I.JLIM_HI)


def test_reward_deadzone_braking_bonus():
    d=np.array(I.CX_DEADZONE_POS)*1.1
    np.testing.assert_allclose(T.deadzone_cost(d*.5),1.)
    np.testing.assert_allclose(T.deadzone_cost(d),0.)
    np.testing.assert_allclose(T.deadzone_cost(np.zeros(4)),0.)
    q=np.array([-.5,.25,.9,0.]); tip=T.fk_batch(q)[0]
    ps=W.PathState(np.array([tip+[2,0,0],tip+[1,0,0],tip]),k=2,done=True)
    args=(q,np.ones(4)*.1,ps)
    _,a=T.reward(*args,'approach',np.ones(4),np.zeros(4),np.zeros(4),1,True)
    _,b=T.reward(*args,'carry',np.ones(4),np.zeros(4),np.zeros(4),1,True)
    assert a['stop']==0 and b['stop']<0
    assert a['bonus']==11 and a['progress']==2.5
    ps.k=1
    assert T.reward(*args,'carry',np.ones(4),np.zeros(4),np.zeros(4),0,False)[1]['stop']==0


def test_motion_handoff_watchdog_lead_and_authority():
    q=np.array([-.3,.2,.9,0.])
    m=M.MotionInterface(q,1/I.PHYSICS_HZ)
    m.handoff('MOVE',q,0)
    assert not m.command(np.ones(4),0,'DIG')
    m.command(np.ones(4),0,'MOVE')
    for i in range(I.CX_HANDOFF_ZERO_TICKS):
        target,info=m.tick(q,i/60)
        np.testing.assert_array_equal(target,q)
        assert info['zero'] and not info['rate'].any()
    assert m.tick(q,.04)[1]['rate'].any()
    assert not m.tick(q,.3)[1]['rate'].any()
    for i in range(50):
        m.command(np.ones(4),i,'MOVE'); target,_=m.tick(q,i)
        assert np.max(abs(target-q))<=I.CX_MAX_LEAD_RAD+1e-12
    np.testing.assert_array_equal(M.apply_deadzone(np.ones(4)*.07),np.zeros(4))
    np.testing.assert_allclose(M.rate_from_cmd(np.ones(4)),I.CX_RATE_MAX_POS)


def test_fixed_dig_stages_and_timeout():
    q=np.array([-.2,.1,.8,0.])
    skill=M.FixedDig(q,q)
    seen=[]; zero_holds=0
    for i in range(1000):
        a,done,stage=skill.step(q,i*.1)
        seen.append(stage)
        if stage.endswith('_hold'):
            zero_holds+=1
            assert not a.any()
        q=np.clip(q+M.rate_from_cmd(a)*.1,I.JLIM_LO,I.JLIM_HI)
        if done: break
    assert done and zero_holds>=3
    assert {'entry_hold','curl','lift'}<=set(seen)
    frozen=M.FixedDig(q+np.array([.2,0,0,0]),q)
    frozen.step(q,0); frozen.step(q,10.1)
    assert frozen.timeouts==['entry']


def test_chunk_requery_cap_and_inactive():
    class Policy:
        calls=0
        def predict_chunk(self,obs):
            self.calls+=1
            return np.ones((20,4))*.2
    policy=Policy(); chunk=M.ChunkExecutor(policy)
    for i in range(11): chunk.step(None)
    assert policy.calls==2
    for i in range(120): _,done=chunk.step(None)
    assert done and chunk.total==130
    policy.predict_chunk=lambda obs: np.zeros((20,4))
    assert M.ChunkExecutor(policy).step(None)[1]


def test_scheduler_all_transitions_and_failures():
    q=np.zeros(4); m=M.MotionInterface(q,.01); mission=Mission(m,q,select_window=2)
    for t,event,stage in [(1,'target_ready',Stage.MOVE),(2,'path_done',Stage.DIG),(3,'dig_done',Stage.CARRY),
                          (4,'path_done',Stage.DUMP),(5,'dump_done',Stage.DONE)]:
        assert mission.update(q,t,**{event:True})==stage
    assert mission.status=='ok' and len(m.handoffs)==6
    mission=Mission(m,q,select_window=1)
    assert mission.update(q,2)==Stage.DONE and mission.status=='no_target'
    mission=Mission(m,q); mission.update(q,0,target_ready=True)
    assert mission.update(q,31)==Stage.FAILED and mission.status=='move_timeout'


def cand(cell=(10,10),score=.6,z=1.):
    return TT.Candidate(np.array([*cell,z],float),cell,score,0,{})


def test_temporal_confirmation_margin_dropout_and_far_replacement():
    s=TT.TemporalTargetSelector()
    assert s.update([cand()]) is None and s.update([cand()]) is None
    original=s.update([cand()]).xyz.copy()
    for _ in range(4): s.update([cand((50,50),.65),cand()])
    np.testing.assert_array_equal(s.tracked.xyz,original)
    for _ in range(2): s.update([cand((50,50),.9),cand()])
    assert tuple(s.tracked.cell)==(10,10)
    assert s.update([cand((50,50),.9),cand()]).cell==(50,50)
    for _ in range(10): assert s.update([]) is not None
    assert s.update([]) is None


def test_terrain_latest_confidence_candidates_and_drop_exclusion():
    spec=G.GridSpec.centered([4,-3],6.,.2)
    xy=spec.cell_centers()
    height=np.maximum(0,1.8-.6*np.linalg.norm(xy-[4,-3],axis=2))
    pts=np.repeat(np.dstack([xy,height]).reshape(-1,3),4,axis=0)
    terrain=TT.TerrainMap(spec)
    for _ in range(5): terrain.add_points(pts)
    frame=terrain.frame(); stats={}
    cs=TT.candidates(frame,K.GEOM_V1,stats=stats)
    assert cs and stats['accepted']==len(cs)
    assert all(I.CX_SEL_SLOPE_DEG[0]<=c.feats['slope']<=I.CX_SEL_SLOPE_DEG[1] for c in cs)
    assert not TT.candidates(frame,K.GEOM_V1,drop_xy=[4,-3],drop_r=10.)
    s=TT.TemporalTargetSelector()
    outputs=[]; highest=[]; rng=np.random.default_rng(11)
    for _ in range(60):
        noisy=height+rng.normal(0,.05,height.shape)
        observed=rng.random(height.shape)>=.1
        scan=np.repeat(np.dstack([xy,noisy])[observed],4,axis=0)
        terrain.add_points(scan)
        f=terrain.frame()
        c=s.update(TT.candidates(f,K.GEOM_V1))
        outputs.append(None if c is None else c.xyz.copy())
        highest.append(TT.select_highest(f,K.GEOM_V1))
    jumps=lambda values: sum(np.linalg.norm(a[:2]-b[:2])>.1 for a,b in zip(values,values[1:]) if a is not None and b is not None)
    assert jumps(outputs)<=1 and jumps(highest)>=10
    assert sum(x is not None for x in outputs)/60>=.9
    for _ in range(5): terrain.add_points(pts)
    terrain.add_points(np.empty((0,3)))
    assert np.max(terrain.frame().conf)==.8


def test_numpy_mlp_hand_computation(tmp_path):
    data=dict(obs_mean=np.zeros(38),obs_var=np.ones(38),obs_eps=0.,obs_clip=10.,
              W0=np.ones((2,38))*.01,b0=np.array([.1,.2]),W1=np.eye(2),b1=np.zeros(2),
              W_mu=np.ones((4,2))*.1,b_mu=np.zeros(4))
    path=tmp_path/'policy.npz'; np.savez(path,**data)
    expected=.1*np.tanh(np.tanh(np.array([.48,.58]))).sum()
    np.testing.assert_allclose(T.MlpPolicy.from_npz(path).act(np.ones(38)),expected,atol=1e-7)
