"""Bounded physical error checks only. Never trains or claims learned scooping."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from excavator_core import interface as I
from excavator_core.brick_box import DepositTracker,brick_corners


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--headless',action='store_true')
    p.add_argument('--policy',choices=['zero','random','untrained','all'],default='all')
    p.add_argument('--smoke-count',type=int,default=None,help='explicit reduced count; default original 380')
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-wall-s',type=float,default=180)
    p.add_argument('--resume',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'runs/brick_box_smoke')
    return p


def model_hash(model):
    digest=hashlib.sha256()
    for key,tensor in sorted(model.policy.state_dict().items()):
        digest.update(key.encode()); digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def fence_audit(env):
    from pxr import UsdGeom,UsdPhysics,UsdShade
    stage=env.stage
    root=stage.GetPrimAtPath('/World/DropZone')
    walls=[p for p in root.GetChildren() if p.GetName().startswith('wall_')]
    assert len(walls)==48
    for k,p in enumerate(sorted(walls,key=lambda p:p.GetName())):
        ang=2*np.pi*k/48
        np.testing.assert_allclose(p.GetAttribute('xformOp:translate').Get(),[4+1.5*np.cos(ang),3+1.5*np.sin(ang),.4],atol=1e-6)
        np.testing.assert_allclose(p.GetAttribute('xformOp:scale').Get(),[2*np.pi*1.5/48*.6,.03,.4],atol=1e-6)
        q=p.GetAttribute('xformOp:orient').Get()
        np.testing.assert_allclose([q.GetReal(),*q.GetImaginary()],[np.cos((ang+np.pi/2)/2),0,0,np.sin((ang+np.pi/2)/2)],atol=1e-6)
        assert p.HasAPI(UsdPhysics.CollisionAPI) and not p.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not UsdShade.MaterialBindingAPI(p).GetDirectBindingRel('physics').GetTargets()
    pad=stage.GetPrimAtPath('/World/DropZone/pad')
    assert not pad.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdGeom.Cylinder(pad).GetRadiusAttr().Get()==1.5
    assert not stage.GetPrimAtPath('/World/Box')
    return dict(path=str(root.GetPath()),static_panels=len(walls),inner_apothem=I.BB_BOX_R_IN,wall_top=I.BB_BOX_WALL_TOP,pad_collider=False,new_box=False)


def physical_probes(env):
    """Explicit test fixtures teleport ONE existing brick, outside env.step."""
    env.reset(seed=42,options={'randomize':False})
    p,q,v=env.material_state()
    p[0]=[6,3,1.5]; q[0]=[1,0,0,0]; v[:]=0
    metric=DepositTracker(p)
    metric.update(p,q,env.half,v,env._state()['segment'])
    env.restore_material(p,q,v)
    p[0]=[4,3,1.5]
    env.restore_material(p,q,v)
    first_credit=None
    first_still=None
    for k in range(180):
        env._physics(1)
        if (k+1)%I.ACTION_REPEAT==0:
            s=env._state()
            credited,_=metric.update(s['p'],s['quat'],env.half,s['v'],s['segment'])
            if metric.streak[0]==1 and first_still is None:
                first_still=(k+1)//I.ACTION_REPEAT
            if credited[0] and first_credit is None:
                first_credit=(k+1)//I.ACTION_REPEAT
    p,q,v=env.material_state()
    assert first_credit is not None,'inside physical drop was not credited'
    assert first_credit-first_still>=I.BB_SETTLE_STEPS-1
    assert abs(p[0,2]-env.half[0,2])<I.BB_SUPPORT_TOL_M
    result=dict(drop_rest_z=float(p[0,2]),half_height=float(env.half[0,2]),first_still_control_step=first_still,first_credit_control_step=first_credit)
    inside=DepositTracker(p)
    for _ in range(I.BB_SETTLE_STEPS+1):
        assert not inside.update(p,q,env.half,v,env._state()['segment'])[0][0]
    result['initial_inside_excluded']=True
    p[0]=[4,3,I.BB_BOX_WALL_TOP+env.half[0,2]+.01]; v[0]=0
    for _ in range(I.BB_SETTLE_STEPS+1):
        assert not metric.update(p,q,env.half,v,env._state()['segment'])[0][0]
    result['held_above_rim_rejected']=True
    p[0]=[6,3,env.half[0,2]+.01]; q[0]=[1,0,0,0]; v[:]=0; v[0,0]=-2
    env.restore_material(p,q,v)
    min_x=10.; min_corner_x=10.; impact_speed=0.
    for _ in range(100):
        env._physics(1)
        p,q,v=env.material_state(); min_x=min(min_x,float(p[0,0]))
        leading=float(brick_corners(p[:1],q[:1],env.half[:1])[0,:,0].min())
        min_corner_x=min(min_corner_x,leading)
        if leading<5.6:
            impact_speed=max(impact_speed,float(abs(v[0,0])))
    outer_face=4+env.scene.args.drop_radius+.03
    assert min_corner_x>=outer_face-I.BB_MARGIN_M,'leading oriented corner crossed outer fence face'
    result.update(outside_probe_min_x=min_x,outside_probe_min_corner_x=min_corner_x,
                  outside_panel_outer_face_x=outer_face,launch_speed_m_s=2.,near_impact_speed_m_s=impact_speed,
                  outside_probe_final=p[0].tolist(),fence_blocked=True)
    env.reset(seed=42,options={'randomize':False})
    return result


def joint_response_probes(env):
    """Small feasible +/- commands in the original empty-ground start pose."""
    rows=[]
    for index,name in enumerate(I.JOINT_NAMES):
        for direction in (-1,1):
            env.reset(seed=42,options={'randomize':False})
            before=env._state()
            target_before=env.target.copy()
            action=np.zeros(4,np.float32); action[index]=direction*.2
            targets=[]; measured=[]
            for _ in range(4):
                _,_,terminated,truncated,info=env.step(action)
                assert not terminated and not truncated
                assert info['D_t']==0,'spontaneous deposit after stationary reset'
                targets.append(env.target.tolist()); measured.append(env._state()['q'].tolist())
            after=env._state()
            requested=float(env.target[index]-target_before[index])
            response=float(after['q'][index]-before['q'][index])
            tracking=float(env.target[index]-after['q'][index])
            assert direction*requested>1e-3,(name,'target saturated',requested)
            assert direction*response>=.5*abs(requested),(name,'weak/wrong response',requested,response)
            assert abs(tracking)<.05,(name,'tracking error',tracking)
            rows.append(dict(joint=name,dof_index=int(env.arm[index]),direction=direction,action=action.tolist(),
                             q_before=before['q'].tolist(),q_after=after['q'].tolist(),
                             target_before=target_before.tolist(),target_after=env.target.tolist(),
                             requested_target_displacement_rad=requested,measured_displacement_rad=response,
                             final_target_error_rad=tracking,effort=after['effort'].tolist(),effort_ok=after['effort_ok'],
                             limits_rad=[float(I.JLIM_LO[index]),float(I.JLIM_HI[index])],
                             nominal_displacement_rad=float(action[index]*I.BB_RATE_MAX[index]*4/I.CONTROL_HZ),
                             control_targets=targets,control_measured=measured))
    env.reset(seed=42,options={'randomize':False})
    return rows


def main(argv=None):
    args=parser().parse_args(argv)
    if not 1<=args.steps<=150:
        raise ValueError('--steps must be in [1,150]')
    args.out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    report=dict(status='starting',training=False,optimizer_steps=0,learned_success_claim=False,args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    def checkpoint_status(stage):
        report['stage']=stage
        (args.out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('Brick-box smoke: '+stage,flush=True)
    app=None
    try:
        from isaacsim import SimulationApp
        app=SimulationApp({'headless':args.headless})
        from sim_isaac.brick_box_env import BrickBoxEnv
        from learning.train_brick_box_ppo import config,make_model,save_pair,load_pair
        import torch
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_checker import check_env
        from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
        def forbidden(*a,**kw):
            raise AssertionError('training/backprop/optimizer execution forbidden in smoke')
        PPO.learn=forbidden; PPO.train=forbidden
        torch.optim.Adam.step=forbidden; torch.Tensor.backward=forbidden
        env=BrickBoxEnv(app,headless=args.headless,n_bricks=args.smoke_count,seed=args.seed,max_wall_s=max(1,args.max_wall_s-(time.monotonic()-started)))
        checkpoint_status('scene constructed and initially settled')
        report['fence']=fence_audit(env)
        check_env(env,warn=True,skip_render_check=True)
        report['check_env']=True
        checkpoint_status('check_env passed')
        report['probes']=physical_probes(env)
        checkpoint_status('physical fence and deposit probes passed')
        obs,reset_info=env.reset(seed=args.seed,options={'randomize':False})
        report['reset']=reset_info
        assert reset_info['reset_max_velocity']==0 and reset_info['reset_joint_velocity']==0
        # Distinguish real action response from merely changing a target.
        before=env._state()['q'].copy()
        for _ in range(4):
            env.step(np.full(4,.2,np.float32))
        response=np.abs(env._state()['q']-before)
        assert np.all(response>1e-4)
        report['nonzero_action_joint_response_rad']=response.tolist()
        report['isolated_joint_responses']=joint_response_probes(env)
        checkpoint_status('all four isolated +/- physical joint responses passed')
        raw=DummyVecEnv([lambda:env])
        norm=VecNormalize(raw,norm_obs=True,norm_reward=False,training=False)
        model=make_model(norm,args.seed)
        checkpoint=args.out/('init_'+str(time.time_ns()))
        if args.resume:
            model,norm,meta=load_pair(args.resume,raw,inference=True)
        else:
            meta=config(args.seed); meta['n_bricks']=env.n
            save_pair(model,norm,checkpoint,meta)
            original=model_hash(model)
            model,norm,meta=load_pair(checkpoint,raw,inference=True)
            assert model_hash(model)==original
            report['checkpoint']=str(checkpoint)
        before_hash=model_hash(model)
        norm_before=norm.obs_rms.mean.copy(),norm.obs_rms.var.copy(),norm.obs_rms.count
        rng=np.random.default_rng(args.seed)
        report['policies']={}
        max_drift=max_angle=0.
        policies=['zero','random','untrained'] if args.policy=='all' else [args.policy]
        for policy in policies:
            obs,info=env.reset(seed=args.seed)
            rewards=[]
            for k in range(args.steps):
                if k==args.steps//2:
                    obs,info=env.reset(seed=args.seed+1)
                    assert info['reset_max_velocity']==0 and info['reset_joint_velocity']==0
                if policy=='zero':
                    action=np.zeros(4,np.float32)
                elif policy=='random':
                    action=rng.uniform(-.25,.25,4).astype(np.float32)
                else:
                    with torch.no_grad():
                        action,_=model.predict(norm.normalize_obs(obs[None]),deterministic=True)
                    action=action[0]
                obs,reward,terminated,truncated,info=env.step(action)
                assert obs.shape==(57,) and obs.dtype==np.float32 and np.isfinite(obs).all()
                assert np.isfinite(reward) and all(np.isfinite(x) for x in info['reward_terms'].values())
                assert isinstance(terminated,bool) and isinstance(truncated,bool)
                max_drift=max(max_drift,info['base_drift_m']); max_angle=max(max_angle,info['base_drift_rad'])
                assert max(max_drift,max_angle)<I.BB_BASE_TOL
                rewards.append(reward)
                if terminated or truncated:
                    obs,_=env.reset(seed=args.seed+k+2)
            # Bounded end-of-smoke metric after the same physical hold.
            for _ in range(I.BB_FINAL_SETTLE//I.ACTION_REPEAT):
                env._physics(I.ACTION_REPEAT)
                s=env._state()
                env.metric.update(s['p'],s['quat'],env.half,s['v'],s['segment'])
            report['policies'][policy]=dict(steps=len(rewards),reward_sum=float(sum(rewards)),D_final=int(env.metric.deposited.sum()),last_info=info)
            checkpoint_status(policy+' inference passed')
        after_hash=model_hash(model)
        # Exercise the real timeout path and reset-after-done without waiting 60s.
        env.reset(seed=args.seed,options={'randomize':False})
        env.step_count=I.BB_EPISODE_STEPS-1
        _,_,terminated,truncated,timeout_info=env.step(np.zeros(4,np.float32))
        assert not terminated and truncated and timeout_info['D_final']==0
        try:
            env.step(np.zeros(4,np.float32))
        except RuntimeError:
            pass
        else:
            raise AssertionError('step after done must require reset')
        _,post_timeout=env.reset(seed=args.seed,options={'randomize':False})
        assert post_timeout['reset_max_velocity']==0
        report['forced_timeout_and_reset']=True
        assert before_hash==after_hash
        assert np.array_equal(norm_before[0],norm.obs_rms.mean) and np.array_equal(norm_before[1],norm.obs_rms.var) and norm_before[2]==norm.obs_rms.count
        report.update(model_hash_before=before_hash,model_hash_after=after_hash,normalization_unchanged=True,
                      num_timesteps=int(model.num_timesteps),base_max_drift_m=max_drift,base_max_drift_rad=max_angle,
                      lidar=env.lidar_status,lidar_error=env.lidar_error,status='passed')
        assert model.num_timesteps==0
        if not args.headless:
            try:
                import asyncio
                from omni.kit.viewport.utility import get_active_viewport,capture_viewport_to_file
                viewport_path=args.out/'viewport.png'
                capture=capture_viewport_to_file(get_active_viewport(),str(viewport_path))
                completion=asyncio.ensure_future(capture.wait_for_result())
                capture_deadline=time.monotonic()+5.
                while time.monotonic()<capture_deadline:
                    app.update()
                    if completion.done() and viewport_path.exists() and viewport_path.stat().st_size:
                        break
                if viewport_path.exists() and viewport_path.stat().st_size:
                    report['viewport']=str(viewport_path)
                else:
                    report['viewport']='unavailable: bounded capture did not produce a file'
            except Exception as exc:
                report['viewport']='unavailable: '+repr(exc)
        return 0
    except Exception as exc:
        report.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
        traceback.print_exc()
        return 1
    finally:
        report['elapsed_s']=time.monotonic()-started
        (args.out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2),flush=True)
        if app is not None:
            app.close()


if __name__=='__main__':
    sys.exit(main())
