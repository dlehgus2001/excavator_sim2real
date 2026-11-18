"""Bounded existing-brick-scene mission. PPO tracks; paper Fixed Dig substitutes ACT.

Always writes summary.json/log.npz, including Python failures. No persistent USD/config writes.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--headless',action='store_true')
    p.add_argument('--mode',choices=['cycle','tasks'],default='cycle')
    p.add_argument('--cycles',type=int,default=1)
    p.add_argument('--tracker',choices=['dls','ppo'],default='dls')
    p.add_argument('--policy',type=Path)
    p.add_argument('--dig',choices=['fixed','replay'],default='fixed')
    p.add_argument('--demo',type=Path)
    p.add_argument('--terrain',choices=['lidar','truth'],default='lidar')
    p.add_argument('--select-s',type=float,default=2.)
    p.add_argument('--n',type=int,default=380)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lidar-res',type=int,choices=[512,1024,2048],default=512)
    p.add_argument('--tasks-file',type=Path,default=Path('runs/tasks_P01-P10.json'))
    p.add_argument('--max-wall-min',type=float,default=20.)
    p.add_argument('--max-sim-s',type=float,default=120.,help='additional brief-smoke bound')
    p.add_argument('--out',type=Path,default=Path('runs')/('continuous_'+datetime.now().strftime('%Y%m%d_%H%M%S')))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    summary=dict(status='starting',tracker=args.tracker,terrain=args.terrain,mode=args.mode,
                 dig='paper Fixed Dig substitution (ACT absent)' if args.dig=='fixed' else 'recorded replay (not ACT)',
                 args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                 stages=[],selection=[],lidar_scans=[],tasks=[],E0=None,E1=None,E2=None,E3=None,E4=None,E5=None,E6=None)
    def save_status():
        summary['elapsed_wall_s']=time.monotonic()-started
        (args.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    save_status()
    app=None; logs={}; frames=[]; snapshots=[]
    try:
        from isaacsim import SimulationApp
        app=SimulationApp({'headless':args.headless})
        import numpy as np
        from _bootstrap import load_api,get_stage,USD_PATH,align_base_z,pin_base_to_world,set_arm_drive_gains,add_dome_light,apply_machine_mass
        from _boulder_scene import load_scene_helpers
        from excavator_core import interface as I,kinematics as K,lidar as LD
        from excavator_core.motion import MotionInterface,FixedDig,FixedDump,ChunkExecutor,ReplayChunkPolicy
        from excavator_core.mission import Mission,Stage,count_captured,count_delivered,in_zone
        from excavator_core.terrain_target import TerrainMap,TemporalTargetSelector,candidates
        from excavator_core.waypoints import PathState,three_point_path,predig_goal,dump_goal,advance,path_metrics,pitch_error_deg
        from excavator_core.tracker import DlsTracker,MlpPolicy,observation,fk_batch,pitch_target
        import isaacsim
        argv_before=list(sys.argv); app_class=isaacsim.SimulationApp
        scene=load_scene_helpers(app)
        summary['import_shim']=dict(same_app=scene.simulation_app is app,argv_restored=sys.argv==argv_before,
                                   app_class_restored=isaacsim.SimulationApp is app_class,main_called=False,
                                   default_bricks=scene.args.n,default_mount=scene.args.lidar_mount)
        assert all(summary['import_shim'][k] for k in ('same_app','argv_restored','app_class_restored'))
        api=load_api()
        world=api['World'](stage_units_in_meters=1.,physics_dt=1/I.PHYSICS_HZ,rendering_dt=1/I.PHYSICS_HZ)
        world.scene.add_default_ground_plane()
        world.get_physics_context().set_gravity(-abs(I.G_ACCEL))
        stage=get_stage(); add_dome_light(stage,intensity=scene.args.light)
        pp='/World/excavator'
        api['add_reference_to_stage'](usd_path=str(USD_PATH),prim_path=pp)
        align_base_z(stage,pp,pp+'/base_link',I.BASE_Z_V1)
        apply_machine_mass(stage,pp)
        pin_base_to_world(stage,pp+'/base_link')
        set_arm_drive_gains(stage,I.DRIVE_STIFFNESS,I.DRIVE_DAMPING,I.arm_max_torque(), I.arm_max_velocity())
        geom=K.geom_from_scene([0,0,I.BASE_Z_V1]); axis=LD.cab_origin(geom)
        defaults=scene.args
        drop=np.array([defaults.drop_x,defaults.drop_y])
        init_pos=np.empty((0,3)); bio=None; ouster=None
        if args.mode=='cycle':
            rep=defaults.layout_scale*2.4*defaults.brick_mult
            pile_scale=max(.05,rep*defaults.pack/2.6)
            init_pos=scene.make_pile(args.n,defaults.pile_x,defaults.pile_y,pile_scale,args.seed,
                                     base_r_factor=defaults.pile_spread,taper=defaults.pile_taper,z_step=1.5)
            mat=scene.make_brick_material(stage,static_friction=defaults.friction)
            scene.spawn_bricks(stage,init_pos,scene.random_quats(len(init_pos)),defaults.layout_scale,defaults.brick_mult,mat)
            scene.add_drop_zone(stage,*drop,defaults.drop_radius,wall_h=defaults.drop_wall_h)
            if args.terrain=='lidar':
                from sim_sensors import OusterSim
                sensor_pos,rot=LD.lidar_pose_fixed(geom)
                ouster=OusterSim('/World/os1_front',translation=sensor_pos,rot=rot,
                                 variant=I.lidar_isaac_variant(args.lidar_res,I.LIDAR_HZ),draw=not args.headless)
                scene.add_lidar_stand(sensor_pos)
                summary['lidar_settings']=dict(mount=I.LIDAR_MOUNT,position=sensor_pos.tolist(),
                                               pitch_deg=I.LIDAR_FRONT_PITCH_DEG,res=args.lidar_res,hz=I.LIDAR_HZ)
            if not args.headless:
                scene.set_start_view(np.array([defaults.pile_x,defaults.pile_y]),drop,axis[:2])
        robot=world.scene.add(api['Articulation'](prim_path=pp,name='excavator'))
        world.reset()
        if args.mode=='cycle':
            bio=scene.BoulderIO([f'/World/Boulders/b{i:03d}' for i in range(len(init_pos))])
        names=list(robot.dof_names)
        arm=[next(i for i,n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
        AA=api['ArticulationAction']
        full=np.asarray(robot.get_joint_positions()).ravel().copy()
        full[arm]=[*scene.START_ARM,np.arctan2(*(drop-axis[:2])[::-1])]
        robot.set_joint_positions(full)
        for _ in range(200):
            if time.monotonic()-started>args.max_wall_min*60:
                raise TimeoutError('wall limit during settle')
            robot.apply_action(AA(joint_positions=full)); world.step(render=not args.headless)
        initial=bio.positions().copy() if bio else None
        if initial is not None and not np.isfinite(initial).all():
            raise RuntimeError('BoulderIO returned nonfinite positions')
        tracker=MlpPolicy.from_npz(args.policy) if args.tracker=='ppo' else DlsTracker()
        if args.tracker=='ppo' and args.policy is None:
            raise ValueError('--policy is required for PPO')
        motion=MotionInterface(full[arm],1/I.PHYSICS_HZ)
        terrain=TerrainMap.for_machine(geom); selector=TemporalTargetSelector()
        mission=Mission(motion,full[arm],args.cycles,select_window=args.select_s)
        ps=None; skill=None; raw=np.zeros(4); previous=np.zeros(4); previous_tip=fk_batch(full[arm],geom)[0]
        cap_max=0; sim_step=0; task_index=0; selected=None; path_start_t=0.
        policy_steps=0; last_obs=np.zeros(38,np.float32); tracking_errors=[]
        warmup=10; resume_probe=False; gap_scans=0; model_q=full[arm].copy(); model_v=np.zeros(4); model_errors=[]
        tasks=json.loads(args.tasks_file.read_text(encoding='utf-8')) if args.mode=='tasks' else []
        def start_task(task,t):
            nonlocal ps,model_q,model_v,path_start_t,previous_tip
            full[arm]=task['q0']; robot.set_joint_positions(full)
            ps=PathState(np.array(task['wps'],float)); motion.handoff('MOVE',full[arm],t)
            mission.stage,mission.started=Stage.MOVE,t
            path_start_t=t; model_q=full[arm].copy(); model_v[:]=0
            previous_tip=fk_batch(full[arm],geom)[0]
        if tasks:
            start_task(tasks[0],0.)
        summary['status']='running'; save_status()
        while app.is_running():
            t=sim_step/I.PHYSICS_HZ
            if t>=args.max_sim_s or time.monotonic()-started>=args.max_wall_min*60:
                summary['status']='bounded_stop'; break
            q=np.asarray(robot.get_joint_positions()).ravel()[arm].copy()
            qd=np.asarray(robot.get_joint_velocities()).ravel()[arm].copy()
            if not np.isfinite(np.r_[q,qd]).all():
                raise RuntimeError('nonfinite articulation state')
            tip=fk_batch(q,geom)[0]
            tip_vel=(tip-previous_tip)*I.PHYSICS_HZ; previous_tip=tip.copy()
            old_stage=mission.stage
            events={}; cs=[]; stats={}
            if mission.stage==Stage.OBSERVE:
                if sim_step%I.ACTION_REPEAT==0 and warmup<=0:
                    if ouster:
                        scan=ouster.read(sensor_pos,t=t)
                        if scan is None:
                            terrain.add_points(np.empty((0,3)))
                            summary['lidar_scans'].append(dict(t=t,points=0,after_render_gap=resume_probe))
                        else:
                            pts,stats=terrain.add_scan(scan,q,geom)
                            summary['lidar_scans'].append(dict(t=t,points=len(scan),kept=len(pts),after_render_gap=resume_probe))
                            if resume_probe: gap_scans+=1
                            if not args.headless: ouster.show(pts,sensor_pos=sensor_pos)
                    else:
                        pos=bio.positions(); pos=pos[~in_zone(pos,drop=drop)]
                        terrain.add_points(pos+np.array([0,0,.15]))
                    frame=terrain.frame()
                    cs=candidates(frame,geom,drop_xy=drop,drop_r=defaults.drop_radius,stats=stats)
                    choice=selector.update(cs)
                    frames.append(dict(t=t,height=frame.height,count=frame.count,conf=frame.conf,
                                       origin=frame.spec.origin_xy,res=frame.spec.res_m,
                                       candidates=[dict(xyz=c.xyz.tolist(),cell=c.cell,score=c.score,feats=c.feats) for c in cs],stats=stats))
                    # Let the selection window accumulate evidence; accept at its end.
                    selected=choice
                    if t-mission.started>=max(0,args.select_s-1/I.CONTROL_HZ) and selected is not None:
                        goal=predig_goal(selected.xyz,geom)
                        ps=PathState(three_point_path(tip,goal,geom,'approach'))
                        pos=bio.positions(); valid=~in_zone(pos,drop=drop)
                        truth=pos[valid,:2].mean(0) if valid.any() else np.array([0.,0.])
                        dist=float(np.linalg.norm(selected.xyz[:2]-truth))
                        summary['selection'].append(dict(raw=selected.xyz.tolist(),executed=goal.tolist(),
                                                        frames=terrain.index,truth_centroid=truth.tolist(),truth_xy_error_m=dist,
                                                        within_pile_radius=dist<=pile_scale*defaults.pile_spread,
                                                        outside_drop=bool(np.linalg.norm(selected.xyz[:2]-drop)>defaults.drop_radius+I.CX_SEL_DROP_MARGIN_M)))
                        events['target_ready']=True
            elif mission.stage in (Stage.MOVE,Stage.CARRY):
                tracking_errors.append(float(np.max(np.abs(motion.q_target-q))))
                advance(ps,tip)
                if args.mode=='tasks' and (ps.done or t-path_start_t>=I.CX_MOVE_TIMEOUT_S):
                    summary['tasks'].append(dict(id=tasks[task_index]['id'],success=ps.done,tracking_s=t-path_start_t,
                                                 terminal_error_m=float(np.linalg.norm(tip-ps.wps[-1]))))
                    task_index+=1
                    if task_index>=len(tasks):
                        summary['status']='tasks_complete'; break
                    start_task(tasks[task_index],t); continue
                events['path_done']=ps.done
                if sim_step%I.CX_TRACKER_REPEAT==0:
                    mode=tasks[task_index]['mode'] if args.mode=='tasks' else ('approach' if mission.stage==Stage.MOVE else 'carry')
                    obs=observation(q,qd,tip_vel,ps,mode,(t-path_start_t)*I.CX_TRACKER_HZ,previous,geom)
                    if not np.isfinite(obs).all(): raise RuntimeError('nonfinite tracker observation')
                    raw=tracker.act(obs) if args.tracker=='ppo' else tracker.act(q,ps,mode,geom)
                    if not np.isfinite(raw).all(): raise RuntimeError('nonfinite tracker action')
                    last_obs=obs.copy(); policy_steps+=1
                    previous=raw.copy(); motion.command(raw,t,mission.stage.value)
            elif mission.stage==Stage.DIG and sim_step%I.ACTION_REPEAT==0:
                if args.dig=='fixed': raw,done,substage=skill.step(q,t)
                else: raw,done=skill.step(q); substage='replay'
                events['dig_done']=done; motion.command(raw,t,'DIG')
            elif mission.stage==Stage.DUMP and sim_step%I.ACTION_REPEAT==0:
                raw,done,substage=skill.step(q,t)
                events['dump_done']=done; motion.command(raw,t,'DUMP')
            if args.mode=='cycle':
                mission.update(q,t,**events)
                if mission.stage!=old_stage:
                    snapshots.append(dict(t=t,stage=mission.stage.value,positions=bio.positions().copy()))
                    if mission.stage in (Stage.MOVE,Stage.CARRY):
                        path_start_t=t; model_q=q.copy(); model_v[:]=0; previous[:]=0
                    if mission.stage==Stage.DIG:
                        entry=selected.xyz-np.array([0,0,I.CX_FD_PEN_M])
                        q_entry,res=K.inverse(entry,q0=q,target_pitch=np.radians(I.CX_PITCH_APPROACH_DEG-I.CX_PITCH_OFFSET_DEG),geom=geom)
                        summary['dig_entry_residual_m']=res
                        skill=FixedDig(q_entry,q) if args.dig=='fixed' else ChunkExecutor(ReplayChunkPolicy(args.demo))
                    elif mission.stage==Stage.CARRY:
                        if args.dig=='fixed': summary['dig_timeouts']=skill.timeouts
                        ps=PathState(three_point_path(tip,dump_goal(drop,geom),geom,'carry'))
                    elif mission.stage==Stage.DUMP: skill=FixedDump(q)
                    elif mission.stage==Stage.OBSERVE:
                        terrain.reset(); selector.reset(); selected=None; warmup=10; resume_probe=True
            target,mi=motion.tick(q,t)
            full[arm]=target; robot.apply_action(AA(joint_positions=full))
            rendering=not args.headless or mission.stage==Stage.OBSERVE
            world.step(render=rendering)
            warmup-=1
            if bio: cap_max=max(cap_max,count_captured(q,bio.positions(),geom))
            if mission.stage in (Stage.MOVE,Stage.CARRY):
                model_v+=(1-np.exp(-(1/I.PHYSICS_HZ)/I.CX_ACTUATOR_TAU_S))*(mi['rate']-model_v)
                trial=model_q+model_v/I.PHYSICS_HZ
                model_q=np.clip(trial,I.JLIM_LO,I.JLIM_HI)
                model_v[trial!=model_q]=0.
                actual_q=np.asarray(robot.get_joint_positions()).ravel()[arm]
                model_errors.append(float(np.linalg.norm(fk_batch(model_q,geom)[0]-fk_batch(actual_q,geom)[0])))
            if sim_step%I.CX_TRACKER_REPEAT==0:
                mode='carry' if mission.stage==Stage.CARRY else 'approach'
                m=path_metrics(tip,ps) if ps else dict(d_wp=0.,d_path=0.,progress_arc=0.)
                row=dict(t=t,stage=mission.stage.value,q=q,q_target=target,cmd=mi['cmd'],a_raw=raw,tip=tip,
                         wp_k=ps.k if ps else 0,d_wp=m['d_wp'],d_path=m['d_path'],
                         phi=I.CX_PITCH_OFFSET_DEG+np.degrees(sum(q[:3])),phi_target=pitch_target(mode),obs=last_obs.copy())
                for key,value in row.items(): logs.setdefault(key,[]).append(value)
            if mission.stage in (Stage.DONE,Stage.FAILED):
                summary['status']=mission.status; break
            sim_step+=1
        # Explicit renderer restart diagnostic even if the brief PPO smoke never finishes a path.
        if ouster:
            for _ in range(12): world.step(render=False)
            for _ in range(12): world.step(render=True)
            scan=ouster.read(sensor_pos,t=(sim_step+24)/I.PHYSICS_HZ)
            summary['lidar_resume_probe']=dict(render_off_steps=12,warmup_render_steps=12,points=0 if scan is None else len(scan))
        summary['sim_s']=sim_step/I.PHYSICS_HZ
        summary['tracker_steps']=policy_steps
        summary['tracker_observations_actions_finite']=True
        if args.mode=='tasks' and task_index<len(tasks):
            summary['tasks'].append(dict(id=tasks[task_index]['id'],success=False,bounded=True,
                                         tracking_s=summary['sim_s']-path_start_t,
                                         terminal_error_m=float(np.linalg.norm(fk_batch(np.asarray(robot.get_joint_positions()).ravel()[arm],geom)[0]-ps.wps[-1]))))
        summary['stages']=mission.history+[dict(stage=mission.stage.value,start=mission.started,end=summary['sim_s'],duration=summary['sim_s']-mission.started)]
        summary['handoffs']=motion.handoffs
        summary['captured_max']=cap_max
        summary['delivered_delta']=count_delivered(bio.positions(),initial,drop=drop) if bio else 0
        tracking=[np.max(np.abs(np.asarray(a)-b)) for a,b,s in zip(logs.get('q',[]),logs.get('q_target',[]),logs.get('stage',[])) if s in ('MOVE','CARRY')]
        # Distinguish sampled target-vs-measurement lead from attained dynamic tracking error.
        summary['E0']=dict(full_cycle=summary['status']=='ok',finite_states=True,visited=sorted(set(logs.get('stage',[]))))
        summary['E1']=dict(measured_max_tracking_rad=max(tracking_errors) if tracking_errors else None,
                           sampled_max_target_lead_rad=max(tracking) if tracking else None,threshold_rad=.05)
        summary['E2']=dict(nominal_model_tip_rms_m=float(np.sqrt(np.mean(np.square(model_errors)))) if model_errors else None,
                           final_tip_divergence_m=model_errors[-1] if model_errors else None)
        summary['E3']=dict(move_carry_completed=summary['status']=='ok',tasks=summary['tasks'])
        summary['E4']=summary['selection']
        summary['E5']=dict(captured_max=cap_max,heuristic_only=True,trained_scooping_claim=False)
        summary['E6']=dict(zero_confirmed=all(h['zero_ticks']==I.CX_HANDOFF_ZERO_TICKS for h in motion.handoffs if h['t_first_cmd'] is not None),handoffs=motion.handoffs)
        summary['status']='app_closed' if summary['status']=='running' else summary['status']
        return 0
    except Exception as exc:
        summary.update(status='error',exception=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
        traceback.print_exc()
        return 1
    finally:
        try:
            import numpy as np
            # Grids and metadata are explicit per-frame arrays, no pickled object payloads.
            arrays={k:np.asarray(v) for k,v in logs.items()}
            if frames:
                for key in ('height','count','conf'): arrays['terrain_'+key]=np.stack([f[key] for f in frames])
                arrays['terrain_t']=np.array([f['t'] for f in frames])
                arrays['terrain_origin']=frames[0]['origin']; arrays['terrain_res']=frames[0]['res']
                (args.out/'terrain_frames.json').write_text(json.dumps([{k:v for k,v in f.items() if k not in ('height','count','conf','origin')} for f in frames],indent=2),encoding='utf-8')
            if snapshots:
                arrays['snapshot_t']=np.array([s['t'] for s in snapshots])
                arrays['snapshot_stage']=np.array([s['stage'] for s in snapshots])
                arrays['snapshot_positions']=np.stack([s['positions'] for s in snapshots])
            np.savez_compressed(args.out/'log.npz',**arrays)
        finally:
            save_status()
            print(json.dumps(summary,indent=2),flush=True)
            if app is not None: app.close()


if __name__=='__main__':
    sys.exit(main())
