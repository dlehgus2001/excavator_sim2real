"""One real PhysX environment. Construct SimulationApp before this environment.

All four PPO actions directly drive the original articulation throughout a step.
Only reset restores poses. Material poses are privileged; LiDAR is info only.
"""
from pathlib import Path
import sys
import time
import numpy as np
import gymnasium as gym

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'sim_isaac'))
from excavator_core import interface as I, kinematics as K, lidar as LD
from excavator_core.brick_box import (DepositTracker, RewardState, brick_corners,
    segment_distance, integrate_target, observation, guiding_potential, episode_flags,max_box_penetration)


class BrickBoxEnv(gym.Env):
    metadata = {'render_modes':['human'], 'render_fps':int(I.CONTROL_HZ)}

    def __init__(self, simulation_app, headless=True, n_bricks=None, seed=42, max_wall_s=180.):
        super().__init__()
        self.app, self.headless = simulation_app,headless
        self.deadline = time.monotonic()+max_wall_s
        self.action_space = gym.spaces.Box(-1.,1.,(4,),np.float32)
        self.observation_space = gym.spaces.Box(-np.inf,np.inf,(I.BB_OBS_DIM,),np.float32)
        from _boulder_scene import load_scene_helpers
        from _bootstrap import (load_api, get_stage, USD_PATH, align_base_z,
                                pin_base_to_world, set_arm_drive_gains, add_dome_light, apply_machine_mass)
        from sim_sensors import ImuSim, OusterSim, read_joints
        self.read_joints = read_joints
        self.scene = s = load_scene_helpers(simulation_app)
        d = s.args
        self.api = load_api(verbose=False)
        self.world = self.api['World'](stage_units_in_meters=1.,physics_dt=1/I.PHYSICS_HZ,rendering_dt=1/I.PHYSICS_HZ)
        self.world.scene.add_default_ground_plane()
        self.world.get_physics_context().set_gravity(-abs(I.G_ACCEL))
        self.stage = stage = get_stage()
        add_dome_light(stage,intensity=d.light)
        self.pp = '/World/excavator'
        self.api['add_reference_to_stage'](usd_path=str(USD_PATH),prim_path=self.pp)
        align_base_z(stage,self.pp,self.pp+'/base_link',I.BASE_Z_V1)
        apply_machine_mass(stage,self.pp)
        pin_base_to_world(stage,self.pp+'/base_link')
        set_arm_drive_gains(stage,I.DRIVE_STIFFNESS,I.DRIVE_DAMPING,I.arm_max_torque(), I.arm_max_velocity())
        self.geom = K.geom_from_scene([0,0,I.BASE_Z_V1])
        self.axis = self.geom.base_xyz+self.geom.p_cab
        # Exactly the original non-randomized scene, except explicit smoke count.
        count = I.BB_N_BRICKS if n_bricks is None else int(n_bricks)
        if count<1:
            raise ValueError('n_bricks must be positive')
        pile_scale = max(.05,d.layout_scale*2.4*d.brick_mult*d.pack/2.6)
        p = s.make_pile(count,d.pile_x,d.pile_y,pile_scale,seed,base_r_factor=d.pile_spread,taper=d.pile_taper,z_step=1.5)
        mat = s.make_brick_material(stage,static_friction=d.friction)
        self.paths = s.spawn_bricks(stage,p,s.random_quats(len(p)),d.layout_scale,d.brick_mult,mat)
        self.n = len(p)
        self.half = np.array([stage.GetPrimAtPath(path).GetAttribute('xformOp:scale').Get() for path in self.paths],float)
        s.add_drop_zone(stage,d.drop_x,d.drop_y,d.drop_radius,wall_h=d.drop_wall_h)
        self.imu = ImuSim(self.pp+'/cab/imu')
        self.ouster = None
        self.lidar_status = 'unavailable'
        self.lidar_error = None
        self.sensor_pos, rot = LD.lidar_pose_fixed(self.geom)
        try:
            self.ouster = OusterSim('/World/os1_front',translation=self.sensor_pos,rot=rot,variant=I.LIDAR_ISAAC_VARIANT,draw=not headless)
            s.add_lidar_stand(self.sensor_pos)
        except Exception as exc:
            self.lidar_error = repr(exc)
        if not headless:
            s.set_start_view(np.array([d.pile_x,d.pile_y]),I.DROP_NOMINAL[:2],self.axis[:2])
        self.robot = self.world.scene.add(self.api['Articulation'](prim_path=self.pp,name='excavator'))
        self.world.reset()
        self.bio = s.BoulderIO(self.paths)
        if self.bio.view is None:
            raise RuntimeError('task requires working batch pose/velocity IO')
        # Explicit name ordering so half extents and snapshot IDs match PhysX.
        actual_paths = list(self.bio.view.prim_paths)
        self.order = np.array([actual_paths.index(path) for path in self.paths])
        self.inverse_order = np.argsort(self.order)
        self.base_index = self.robot._articulation_view.get_body_index('base_link')
        names = list(self.robot.dof_names)
        self.arm = [names.index(name+'_joint') for name in I.JOINT_NAMES]
        self.wheels = [i for i,name in enumerate(names) if name.startswith('wheel')]
        pile_v = np.array([d.pile_x,d.pile_y])-self.axis[:2]
        pile_az = np.arctan2(pile_v[1],pile_v[0])
        drop_az = np.arctan2(*(I.DROP_NOMINAL[:2]-self.axis[:2])[::-1])
        away = -1 if pile_az<drop_az else 1
        start_cab = np.clip(pile_az+away*(np.arctan2(pile_scale*d.pile_spread,np.linalg.norm(pile_v))+np.radians(d.start_clear_margin)),I.JLIM_LO[3],I.JLIM_HI[3])
        self.start_q = np.r_[s.START_ARM,start_cab]
        self.full = np.asarray(self.robot.get_joint_positions()).ravel().copy()
        self.full[self.arm] = self.start_q
        self.robot.set_joint_positions(self.full)
        self.target = self.start_q.copy()
        self._physics(I.BB_INITIAL_SETTLE)
        self.snapshot = tuple(x.copy() for x in self.material_state()[:2])
        self.base_reference = self._base_pose()
        self.active = False
        self.last_obs = np.zeros(I.BB_OBS_DIM,np.float32)

    def _physics(self, steps):
        for _ in range(steps):
            if time.monotonic()>self.deadline or not self.app.is_running():
                raise TimeoutError('bounded Isaac runtime expired or app closed')
            self.full[self.arm] = self.target
            self.robot.apply_action(self.api['ArticulationAction'](joint_positions=self.full))
            self.world.step(render=True)  # RTX remains live in headless mode too.

    def material_state(self):
        p,q = self.bio.view.get_world_poses()
        v = self.bio.view.get_velocities()
        return tuple(np.asarray(x).copy()[self.order] for x in (p,q,v))

    def restore_material(self, positions, quats, velocities=None):
        """Reset/probe hook only; never called by step."""
        v = np.zeros((self.n,6)) if velocities is None else np.asarray(velocities)
        self.bio.view.set_world_poses(np.asarray(positions,np.float32)[self.inverse_order],np.asarray(quats,np.float32)[self.inverse_order])
        self.bio.view.set_velocities(np.asarray(v,np.float32)[self.inverse_order])

    def base_drift(self):
        p,q = self._base_pose()
        p0,q0 = self.base_reference
        dot = abs(float(np.dot(q,q0)/(np.linalg.norm(q)*np.linalg.norm(q0))))
        return float(np.linalg.norm(p-p0)),float(2*np.arccos(np.clip(dot,0,1)))

    def _base_pose(self):
        # Read the existing articulation tensor view: making a second rigid
        # view for an articulation link is invalid in Isaac 6.2.
        pose = np.asarray(self.robot._articulation_view._physics_view.get_link_transforms())[0,self.base_index].astype(float)
        return pose[:3].copy(),pose[[6,3,4,5]].copy()  # tensor xyzw -> wxyz

    def _state(self):
        joints = self.read_joints(self.robot,self.arm,self.step_count/I.CONTROL_HZ)
        q,qd = joints.q,joints.qd
        p,quat,v = self.material_state()
        effort_ok = True
        try:
            effort = np.asarray(self.robot.get_measured_joint_efforts()).ravel()[self.arm]
            if not np.isfinite(effort).all():
                raise ValueError('nonfinite effort')
        except Exception:
            effort = np.zeros(4); effort_ok = False
        segment = K.arm_joint_positions(q,self.geom)[3:5]
        cavity = segment.mean(0)
        corners = brick_corners(p,quat,self.half)
        captured = (np.linalg.norm(p-cavity,axis=1)<I.BB_CAPTURE_R_M)&(p[:,2]>I.BB_LIFT_ORIGIN_M)
        escaped = (np.linalg.norm(p[:,:2]-self.axis[:2],axis=1)>I.BB_ESCAPE_R_M)|(p[:,2]<I.BB_ESCAPE_MIN_Z)
        drift,angle = self.base_drift()
        return dict(q=q,qd=qd,p=p,quat=quat,v=v,effort=effort,effort_ok=effort_ok,
                    segment=segment,cavity=cavity,corners=corners,captured=captured,escaped=escaped,drift=drift,angle=angle)

    def _observe(self,s):
        return observation(s['q'],s['qd'],self.target,s['effort'],self.reward_state.previous,s['cavity'],sum(s['q'][:3]),
                           self.geom.base_xyz,s['p'],self.metric.deposited,int(s['captured'].sum()),int(s['escaped'].sum()),self.step_count)

    def _info(self,s,terms=None,reason=None):
        if self.step_count%I.BB_LIDAR_READ_EVERY==0 and self.ouster:
            try:
                scan = self.ouster.read(self.sensor_pos,t=self.step_count/I.CONTROL_HZ)
                if scan is not None and len(scan)>0:
                    self.lidar_status = int(len(scan))
            except Exception as exc:
                self.lidar_error = repr(exc)
        try:
            imu = self.imu.read(self.step_count/I.CONTROL_HZ)
            imu_ok = bool(np.isfinite(imu.quat).all())
        except Exception:
            imu_ok = False
        weak = (np.linalg.norm(s['p'][:,:2]-I.DROP_NOMINAL[:2],axis=1)<self.scene.args.drop_radius)&(s['p'][:,2]<I.BB_BOX_WALL_TOP+.4)
        return dict(D_t=int(self.metric.deposited.sum()),D_final=None,in_bucket=int(s['captured'].sum()),escaped=int(s['escaped'].sum()),
                    reward_terms=terms or {},base_drift_m=s['drift'],base_drift_rad=s['angle'],max_brick_speed=float(np.linalg.norm(s['v'][:,:3],axis=1).max()),
                    lidar=self.lidar_status,lidar_error=self.lidar_error,lidar_prim=bool(self.stage.GetPrimAtPath('/World/os1_front')),
                    effort_ok=s['effort_ok'],imu_ok=imu_ok,privileged_obs=True,termination_reason=reason,
                    weak_delivered=int(np.sum(weak & ~self.metric.initial_inside)),n_bricks=self.n)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.step_count = 0
        self.reward_state = RewardState()
        reset_failures = []
        for attempt in range(I.BB_RESET_RETRIES+1):
            if attempt==I.BB_RESET_RETRIES:
                self.world.reset()
                self.bio.view.initialize()
                self.target = self.start_q.copy()
                self.full[self.arm] = self.target
                self.robot.set_joint_positions(self.full)
                self.robot.set_joint_velocities(np.zeros_like(self.full))
                self.restore_material(*self.snapshot)
                self._physics(I.BB_INITIAL_SETTLE)
                self.snapshot = tuple(x.copy() for x in self.material_state()[:2])
            p,quat = (x.copy() for x in self.snapshot)
            if options.get('randomize',True):
                yaw = self.np_random.uniform(-I.BB_RESET_YAW_RAD,I.BB_RESET_YAW_RAD)
                c,ss = np.cos(yaw),np.sin(yaw)
                rot = np.array([[c,-ss],[ss,c]])
                center = p[:,:2].mean(0)
                p[:,:2] = (p[:,:2]-center)@rot.T+center+self.np_random.uniform(-I.BB_RESET_SHIFT_M,I.BB_RESET_SHIFT_M,2)
                w,x,y,z = quat.T.copy(); a,b = np.cos(yaw/2),np.sin(yaw/2)
                quat = np.stack([a*w-b*z,a*x-b*y,a*y+b*x,a*z+b*w],axis=1)
                jitter = self.np_random.uniform(-1,1,4)*np.r_[np.full(3,I.BB_RESET_ARM_RAD),I.BB_RESET_CAB_RAD]
            else:
                jitter = np.zeros(4)
            self.target = np.clip(self.start_q+jitter,I.JLIM_LO,I.JLIM_HI)
            self.full[self.arm] = self.target
            self.robot.set_joint_positions(self.full)
            self.robot.set_joint_velocities(np.zeros_like(self.full))
            self.restore_material(p,quat)
            zero_before = float(np.abs(self.material_state()[2]).max())
            self._physics(I.BB_RESET_SETTLE)
            s = self._state()
            finite = all(np.isfinite(s[k]).all() for k in ('p','quat','v','q','qd'))
            prezero_speed = float(np.linalg.norm(s['v'][:,:3],axis=1).max())
            overlap = max_box_penetration(s['corners']) if finite else float('inf')
            valid = (finite and overlap<=I.BB_RESET_MAX_PENETRATION_M
                     and s['corners'][:,:,2].min()>=-I.BB_MARGIN_M
                     and np.all(np.linalg.norm(s['p'][:,:2]-I.DROP_NOMINAL[:2],axis=1)>I.BB_BOX_R_IN+I.BB_RESET_BOX_MARGIN_M)
                     and np.all(segment_distance(s['corners'],s['segment']).min(1)>I.BB_BUCKET_CLEAR_M)
                     and max(s['drift'],s['angle'])<I.BB_BASE_TOL)
            reset_failures.append(dict(attempt=attempt,finite=finite,
                speed=float(np.linalg.norm(s['v'][:,:3],axis=1).max()),
                max_penetration=overlap,min_corner_z=float(s['corners'][:,:,2].min()),
                min_box_radius=float(np.linalg.norm(s['p'][:,:2]-I.DROP_NOMINAL[:2],axis=1).min()),
                min_bucket_clearance=float(segment_distance(s['corners'],s['segment']).min()),
                base_drift=s['drift'],base_angle=s['angle']))
            if valid:
                # Stationary initialization, NOT evidence of static equilibrium.
                # This one-time reset write preserves every settled pose;
                # subsequent policy steps evolve freely under PhysX.
                self.bio.view.set_velocities(np.zeros((self.n,6),np.float32))
                self.robot.set_joint_velocities(np.zeros_like(self.full))
                s = self._state()
                self.target = s['q'].copy()
                self.metric = DepositTracker(s['p'])
                self.initial_rho = np.linalg.norm(s['p'][:,:2]-I.DROP_NOMINAL[:2],axis=1)
                self.initial_z = s['p'][:,2].copy()
                self.reward_state = RewardState(guiding_potential(s['cavity'],s['p'],s['corners'],s['captured'],
                            self.initial_rho,self.initial_z,~self.metric.deposited))
                self.active = True
                self.last_obs = self._observe(s)
                info = self._info(s)
                info.update(reset_attempt=attempt,reset_zero_velocity_before_settle=zero_before,
                            reset_prezero_max_speed=prezero_speed,reset_static_equilibrium_claim=False,
                            reset_max_penetration_m=overlap,
                            reset_max_velocity=float(np.abs(s['v']).max()),reset_joint_velocity=float(np.abs(s['qd']).max()))
                return self.last_obs.copy(),info
        raise RuntimeError(f'bounded reset validation failed: {reset_failures}')

    def step(self, action):
        if not self.active:
            raise RuntimeError('reset required before step or after episode end')
        action = np.asarray(action,float)
        if action.shape!=(4,) or not np.isfinite(action).all():
            raise ValueError('expected finite four-joint action')
        action = np.clip(action,-1,1)
        for _ in range(I.ACTION_REPEAT):
            q = np.asarray(self.robot.get_joint_positions()).ravel()[self.arm]
            self.target = integrate_target(self.target,q,action,1/I.PHYSICS_HZ)
            self._physics(1)
        self.step_count += 1
        s = self._state()
        finite = all(np.isfinite(s[k]).all() for k in ('p','quat','v','q','qd','effort'))
        novel = np.zeros(self.n,bool)
        if finite:
            _,novel = self.metric.update(s['p'],s['quat'],self.half,s['v'],s['segment'])
        reachable = bool(np.any(~s['escaped'] & ~self.metric.deposited))
        terminated,truncated,reason = episode_flags(int(self.metric.deposited.sum()),self.step_count,finite,s['segment'][1,2],s['drift'],reachable,s['angle'])
        # Terminal task metric after a physical hold. No pose writes or skills.
        if (terminated or truncated) and finite:
            for k in range(I.BB_FINAL_SETTLE):
                self._physics(1)
                if (k+1)%I.ACTION_REPEAT==0:
                    s = self._state()
                    _,fresh = self.metric.update(s['p'],s['quat'],self.half,s['v'],s['segment'])
                    novel |= fresh
            terminated,truncated,reason = episode_flags(int(self.metric.deposited.sum()),self.step_count,True,s['segment'][1,2],s['drift'],bool(np.any(~s['escaped'] & ~self.metric.deposited)),s['angle'])
            # A transient success revoked by settling resumes the episode.
        potential = guiding_potential(s['cavity'],s['p'],s['corners'],s['captured'],self.initial_rho,self.initial_z,~self.metric.deposited) if finite else 0.
        reward,terms = self.reward_state.update(int(self.metric.deposited.sum()),novel,potential,action,
                        np.nan_to_num(s['effort'],nan=0,posinf=0,neginf=0),np.nan_to_num(s['qd'],nan=0,posinf=0,neginf=0),
                        np.nan_to_num(self.target-s['q'],nan=0,posinf=0,neginf=0),np.flatnonzero(s['escaped']),reason)
        if finite:
            self.last_obs = self._observe(s)
        info = self._info(s,terms,reason)
        if terminated or truncated:
            info['D_final'] = int(self.metric.deposited.sum()); self.active = False
        return self.last_obs.copy(),reward,terminated,truncated,info

    def close(self):
        self.active = False  # caller owns SimulationApp shutdown
