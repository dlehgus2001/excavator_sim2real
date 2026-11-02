"""Numpy-only paper tracker: observations, Eq.2, actuator env, DLS and exported PPO."""
import numpy as np
from . import interface as I, kinematics as K
from .motion import q_to_u, shape_tracker_action, apply_deadzone, rate_from_cmd
from .waypoints import PathState, three_point_path, path_metrics, advance, pitch_error_deg

OBS_LAYOUT = dict(joint_pos=(0,3), joint_vel=(3,6), swing=(6,9), tip=(9,12),
                  tip_vel=(12,15), waypoint_errors=(15,24), path=(24,27), mode=(27,29),
                  time=(29,30), previous_action=(30,34), pitch=(34,38))


def fk_batch(q, geom=K.GEOM_V1):
    q = np.atleast_2d(q)
    local = np.broadcast_to(geom.p_boom, (len(q),3)).copy()
    angle = np.zeros(len(q))
    for j, p in enumerate((geom.p_stick, geom.p_bucket, geom.p_tip)):
        angle += q[:,j]
        c, s = np.cos(angle), np.sin(angle)
        local[:,0] += c*p[0]+s*p[2]
        local[:,1] += p[1]
        local[:,2] += -s*p[0]+c*p[2]
    c, s = np.cos(q[:,3]), np.sin(q[:,3])
    return np.stack([c*local[:,0]-s*local[:,1], s*local[:,0]+c*local[:,1],local[:,2]],axis=1)+geom.base_xyz+geom.p_cab


def pitch_target(mode):
    return I.CX_PITCH_CARRY_DEG if mode == 'carry' else I.CX_PITCH_APPROACH_DEG


def observation(q, qd, tip_vel, ps, mode, steps, previous_action, geom=K.GEOM_V1):
    tip = fk_batch(q, geom)[0]
    metrics = path_metrics(tip, ps)
    phi = I.CX_PITCH_OFFSET_DEG + np.degrees(np.sum(q[:3]))
    target = pitch_target(mode)
    origin = geom.base_xyz+geom.p_cab
    end = len(ps.wps)-1
    errors = (ps.wps[[ps.k,min(ps.k+1,end),end]]-tip).ravel()/I.CX_DIST_NORM_M
    return np.r_[q_to_u(q)[:3], qd[:3]/I.CX_RATE_MAX_POS[:3],
                 np.sin(q[3]),np.cos(q[3]),qd[3]/I.CX_RATE_MAX_POS[3],
                 (tip-origin)/I.CX_DIST_NORM_M, np.asarray(tip_vel)/I.CX_TIP_V_REF, errors,
                 metrics['progress_arc'],metrics['d_path']/I.CX_PATH_TUBE_M,float(metrics['terminal']),
                 float(mode=='approach'),float(mode=='carry'),steps/I.CX_EPISODE_STEPS,
                 previous_action,phi/180,target/180,float(pitch_error_deg(phi,target))/180,
                 np.degrees(np.sum(qd[:3]))/180].astype(np.float32)


def deadzone_cost(a_f):
    a = np.asarray(a_f)
    d = np.minimum(1.1*np.where(a>=0,I.CX_DEADZONE_POS,I.CX_DEADZONE_NEG),1.)
    z = np.abs(a)/d
    return np.where((z>0)&(z<1),4*z*(1-z),0.)


def reward(q, qd, ps, mode, a, a_prev, a_f, arrivals, newly_done, geom=K.GEOM_V1):
    w = I.CX_REWARD_W
    m = path_metrics(fk_batch(q,geom)[0],ps)
    phi = I.CX_PITCH_OFFSET_DEG+np.degrees(np.sum(q[:3]))
    v = qd[3]/I.CX_RATE_MAX_POS[3]
    stop = (max(1-m['d_wp']/I.CX_BRAKE_RADIUS_M,0)*(w['stop_v']*v*v+w['stop_va']*max(v*a[3],0)**2)
            if mode=='carry' and m['terminal'] else 0.)
    terms = dict(progress=w['progress']*arrivals/(len(ps.wps)-1),
                 dist=-w['dist']*m['d_wp']/I.CX_DIST_NORM_M,
                 path=-w['path']*max(m['d_path']/I.CX_PATH_TUBE_M-1,0),
                 pitch=-w['pitch']*abs(float(pitch_error_deg(phi,pitch_target(mode))))/180,
                 act=-w['dact']*float(np.mean((a-a_prev)**2))-w['mag']*float(np.mean(a*a))-w['step'],
                 dz=-w['dz']*float(np.sum(deadzone_cost(a_f))), stop=-stop,
                 bonus=w['wp_bonus']*arrivals+w['done_bonus']*newly_done)
    return float(sum(terms.values())), terms


class KinematicArmEnv:
    """Batched actuator/FK, independent paths and auto-reset; no simulator or ML deps."""
    def __init__(self, n_envs=1, seed=0, geom=K.GEOM_V1, episode_steps=I.CX_EPISODE_STEPS):
        self.n_envs, self.geom = n_envs, geom
        self.episode_steps = episode_steps
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((n_envs,4))
        self.qd = np.zeros_like(self.q)
        self.filtered = np.zeros_like(self.q)
        self.previous = np.zeros_like(self.q)
        self.tip_vel = np.zeros((n_envs,3))
        self.steps = np.zeros(n_envs,int)
        self.tau = np.zeros(n_envs)
        self.vscale = np.ones((n_envs,1))
        self.paths, self.modes = [None]*n_envs, [None]*n_envs
        self.returns = np.zeros(n_envs)
        self.reset()

    def _reset_one(self, i):
        mode = 'carry' if self.rng.integers(2) else 'approach'
        for _ in range(1000):
            start = self.rng.uniform(I.CX_SAFE_Q_LO,I.CX_SAFE_Q_HI)
            goal = self.rng.uniform(I.CX_SAFE_Q_LO,I.CX_SAFE_Q_HI)
            goal[2] = np.clip(np.radians(pitch_target(mode)-I.CX_PITCH_OFFSET_DEG)-goal[0]-goal[1],I.JLIM_LO[2],I.JLIM_HI[2])
            tips = fk_batch(np.array([start,goal]),self.geom)
            radius = np.linalg.norm(tips[:,:2]-(self.geom.base_xyz+self.geom.p_cab)[:2],axis=1)
            if np.all(tips[:,2]>.3) and np.all((radius>=I.CX_WORK_R_M[0])&(radius<=I.CX_WORK_R_M[1])):
                break
        else:
            raise RuntimeError('task rejection sampler exhausted')
        self.q[i], self.paths[i], self.modes[i] = start, PathState(three_point_path(*tips,self.geom,mode)), mode
        self.qd[i] = self.filtered[i] = self.previous[i] = 0.
        self.tip_vel[i] = 0.
        self.steps[i], self.returns[i] = 0, 0.
        self.tau[i] = self.rng.uniform(.05,.2)
        self.vscale[i] = self.rng.uniform(.9,1.1)

    def obs(self, i):
        return observation(self.q[i],self.qd[i],self.tip_vel[i],self.paths[i],self.modes[i],self.steps[i],self.previous[i],self.geom)

    def reset(self):
        for i in range(self.n_envs):
            self._reset_one(i)
        return np.stack([self.obs(i) for i in range(self.n_envs)])

    def step(self, actions):
        a = np.clip(np.asarray(actions,float),-1,1)
        if a.shape != self.q.shape or not np.isfinite(a).all():
            raise ValueError('actions must be finite (N,4)')
        old_tip = fk_batch(self.q,self.geom)
        self.filtered = shape_tracker_action(a,self.filtered)
        desired = rate_from_cmd(apply_deadzone(self.filtered))*self.vscale
        dt = 1/I.PHYSICS_HZ
        for _ in range(I.CX_TRACKER_REPEAT):
            self.qd += (1-np.exp(-dt/self.tau[:,None]))*(desired-self.qd)
            trial = self.q+self.qd*dt
            self.q = np.clip(trial,I.JLIM_LO,I.JLIM_HI)
            self.qd[trial != self.q] = 0.
        tips = fk_batch(self.q,self.geom)
        self.tip_vel = (tips-old_tip)*I.CX_TRACKER_HZ
        self.steps += 1
        rewards, dones, infos, obs = [], [], [], []
        for i, ps in enumerate(self.paths):
            arrivals = advance(ps,tips[i])
            r, terms = reward(self.q[i],self.qd[i],ps,self.modes[i],a[i],self.previous[i],self.filtered[i],arrivals,ps.done,self.geom)
            self.previous[i] = a[i]
            self.returns[i] += r
            done = ps.done or self.steps[i]>=self.episode_steps
            info = dict(success=ps.done, terms=terms)
            if done:
                info.update(terminal_observation=self.obs(i), **{'TimeLimit.truncated':not ps.done},
                            episode=dict(r=float(self.returns[i]),l=int(self.steps[i]),success=float(ps.done)))
                self._reset_one(i)
            rewards.append(r); dones.append(done); infos.append(info); obs.append(self.obs(i))
        return np.stack(obs), np.array(rewards,np.float32), np.array(dones), infos


class DlsTracker:
    def act(self, q, ps, mode, geom=K.GEOM_V1):
        tip = fk_batch(q,geom)[0]
        error = (ps.wps[ps.k]-tip)*I.CX_DLS_KP
        velocity = error*min(1.,I.CX_DLS_TIP_MAX/max(np.linalg.norm(error),1e-12))
        phi = I.CX_PITCH_OFFSET_DEG+np.degrees(np.sum(q[:3]))
        rate_phi = I.CX_DLS_PITCH_KP*np.radians(float(pitch_error_deg(phi,pitch_target(mode))))
        jac = np.empty((4,4))
        for j in range(4):
            qq = np.asarray(q).copy(); qq[j] += 1e-6
            jac[:3,j] = (fk_batch(qq,geom)[0]-tip)/1e-6
        jac[3] = [.3,.3,.3,0.]
        rates = np.linalg.solve(jac.T@jac+I.CX_DLS_DAMPING*np.eye(4),jac.T@np.r_[velocity,.3*rate_phi])
        return np.clip(rates/I.CX_RATE_MAX_POS,-1,1)


class MlpPolicy:
    def __init__(self, data):
        self.data = data

    @classmethod
    def from_npz(cls, path):
        with np.load(path,allow_pickle=False) as data:
            return cls({k:data[k] for k in data.files})

    def act(self, obs):
        d = self.data
        x = np.clip((np.asarray(obs)-d['obs_mean'])/np.sqrt(d['obs_var']+d['obs_eps']),-d['obs_clip'],d['obs_clip']).astype(np.float32)
        x = np.tanh(x@d['W0'].T+d['b0'])
        x = np.tanh(x@d['W1'].T+d['b1'])
        return np.clip(x@d['W_mu'].T+d['b_mu'],-1,1)
