"""Numpy-only privileged material-state contract for the physical brick task.

Quaternions are wxyz. No controller, phase machine, or simulator lives here.
"""
from dataclasses import dataclass
import numpy as np
from . import interface as I


@dataclass(frozen=True)
class BoxSpec:
    xy: tuple = tuple(I.DROP_NOMINAL[:2])
    radius: float = I.BB_BOX_R_IN
    wall_top: float = I.BB_BOX_WALL_TOP


def brick_corners(positions, quats, half):
    p, q, h = map(lambda x: np.asarray(x, float), (positions, quats, half))
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError('zero quaternion')
    q = q / norm
    w, x, y, z = q.T
    rot = np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                    2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                    2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], axis=1).reshape(-1,3,3)
    signs = np.array([[a,b,c] for a in (-1,1) for b in (-1,1) for c in (-1,1)])
    return p[:,None,:] + np.einsum('nij,nkj->nki',rot,h[:,None,:]*signs)


def segment_distance(points, segment):
    a, b = np.asarray(segment, float)
    d = b-a
    t = np.clip(np.sum((points-a)*d,axis=-1)/max(float(d@d),1e-12),0,1)
    return np.linalg.norm(points-a-t[...,None]*d,axis=-1)


def max_box_penetration(corners):
    """Pairwise OBB separating-axis penetration (m), excluding touching pairs.

    Only bounding-sphere candidates reach the 15-axis test. This validates reset
    snapshots without mistaking overlapping axis-aligned bounds for collisions.
    """
    c = np.asarray(corners,float)
    n = len(c)
    if n<2:
        return 0.
    centers = c.mean(1)
    edges = np.stack([c[:,4]-c[:,0],c[:,2]-c[:,0],c[:,1]-c[:,0]],axis=1)
    lengths = np.linalg.norm(edges,axis=2)
    axes = edges/np.maximum(lengths[:,:,None],1e-12)
    half = lengths/2
    radii = np.linalg.norm(half,axis=1)
    i,j = np.triu_indices(n,1)
    keep = np.linalg.norm(centers[i]-centers[j],axis=1)<radii[i]+radii[j]
    i,j = i[keep],j[keep]
    if not len(i):
        return 0.
    cross = np.cross(axes[i,:,None,:],axes[j,None,:,:]).reshape(-1,9,3)
    tests = np.concatenate([axes[i],axes[j],cross],axis=1)
    norms = np.linalg.norm(tests,axis=2)
    tests /= np.maximum(norms[:,:,None],1e-12)
    ra = np.sum(np.abs(np.einsum('nkd,nad->nka',tests,axes[i]))*half[i,None,:],axis=2)
    rb = np.sum(np.abs(np.einsum('nkd,nad->nka',tests,axes[j]))*half[j,None,:],axis=2)
    depth = ra+rb-np.abs(np.einsum('nkd,nd->nk',tests,centers[i]-centers[j]))
    depth[norms<1e-8]=np.inf
    penetration = np.maximum(depth.min(1),0)
    return float(penetration.max(initial=0))


def supported(corners, velocities):
    """Conservative support: ground or an overlapping, still supporting brick.

    Uses oriented vertices projected to an AABB for stacks; not a contact-force
    proof. Requiring a bottom vertex near the supporting top prevents hovering.
    """
    lo, hi = corners.min(1), corners.max(1)
    still = (np.linalg.norm(velocities[:,:3],axis=1)<I.BB_SPEED_M_S) & (np.linalg.norm(velocities[:,3:],axis=1)<I.BB_ANG_SPEED_RAD_S)
    out = (np.abs(lo[:,2]) <= I.BB_SUPPORT_TOL_M) & still
    for _ in range(len(lo)):
        old = out.copy()
        for i in np.flatnonzero(still & ~out):
            overlap = np.all(np.minimum(hi[i,:2],hi[:,:2])-np.maximum(lo[i,:2],lo[:,:2])>I.BB_MARGIN_M,axis=1)
            below = np.abs(lo[i,2]-hi[:,2])<=I.BB_SUPPORT_TOL_M
            out[i] = np.any(out & overlap & below)
        if np.array_equal(old,out):
            break
    return out


class DepositTracker:
    def __init__(self, positions, box=BoxSpec()):
        self.box = box
        self.initial_inside = np.linalg.norm(np.asarray(positions)[:,:2]-box.xy,axis=1)<box.radius
        n = len(positions)
        self.over_wall = np.zeros(n,bool)
        self.streak = np.zeros(n,int)
        self.deposited = np.zeros(n,bool)
        self.ever = np.zeros(n,bool)

    def update(self, positions, quats, half, velocities, bucket_segment):
        c = brick_corners(positions,quats,half)
        rho = np.linalg.norm(c[:,:,:2]-self.box.xy,axis=2).max(1)
        footprint = rho <= self.box.radius-I.BB_MARGIN_M
        # Keep the last outside-footprint height, rather than latching any high
        # visit forever (a subsequent low wall crossing must not count).
        self.over_wall[~footprint] = c[~footprint,:,2].min(1)>self.box.wall_top+I.BB_MARGIN_M
        v = np.asarray(velocities)
        valid = footprint & (np.asarray(positions)[:,2]<self.box.wall_top) & (c[:,:,2].min(1)>=-I.BB_MARGIN_M)
        valid &= supported(c,v)
        valid &= segment_distance(c,bucket_segment).min(1)>I.BB_BUCKET_CLEAR_M
        valid &= self.over_wall & ~self.initial_inside
        self.streak = np.where(valid,self.streak+1,0)
        self.deposited = self.streak>=I.BB_SETTLE_STEPS
        novel = self.deposited & ~self.ever
        self.ever |= self.deposited
        return self.deposited.copy(), novel


def integrate_target(target, measured, action, dt):
    action = np.asarray(action,float)
    if action.shape != (4,) or not np.isfinite(action).all():
        raise ValueError('action must be a finite (4,) vector')
    proposed = np.asarray(target)+np.clip(action,-1,1)*I.BB_RATE_MAX*dt
    # Intersect joint bounds with lead bounds even when measured q overshoots.
    measured = np.clip(measured,I.JLIM_LO,I.JLIM_HI)
    return np.clip(proposed,np.maximum(I.JLIM_LO,measured-I.BB_TGT_LEAD),np.minimum(I.JLIM_HI,measured+I.BB_TGT_LEAD))


def observation(q, qd, target, effort, previous, cavity, pitch, base, positions, deposited, in_bucket, escaped, step):
    q = np.asarray(q)
    near = np.asarray(positions)[~np.asarray(deposited)]-cavity
    near = near[np.argsort(np.linalg.norm(near,axis=1),kind='stable')[:I.BB_NEAREST]]
    padded = np.zeros((I.BB_NEAREST,3)); padded[:len(near)] = near/I.BB_OBS_DISTANCE_M
    n = max(len(positions),1)
    obs = np.r_[2*(q[:3]-I.JLIM_LO[:3])/(I.JLIM_HI[:3]-I.JLIM_LO[:3])-1,
                np.sin(q[3]),np.cos(q[3]),np.asarray(qd)/I.BB_RATE_MAX,
                # effort 는 고정 스케일(200 kN·m)로 나눈다 — 포화율이 아니다. 관절별 한계(I.arm_max_torque, 11-10)에선
                # 붐 1.5 · 스틱 1.2 · 버킷 0.55 까지 나온다. 관측 계약(BB_OBS_DIM)을 지키려고 스케일을 그대로 뒀다.
                (target-q)/I.BB_TGT_LEAD,np.asarray(effort)/I.DRIVE_MAX_FORCE,previous,
                (cavity-base)/I.BB_OBS_DISTANCE_M,np.sin(pitch),np.cos(pitch),
                (I.DROP_NOMINAL-cavity)/I.BB_OBS_DISTANCE_M,padded.ravel(),
                in_bucket/n,np.sum(deposited)/n,escaped/n,step/I.BB_EPISODE_STEPS]
    if obs.shape != (I.BB_OBS_DIM,) or not np.isfinite(obs).all():
        raise ValueError('invalid observation')
    return obs.astype(np.float32)


def guiding_potential(cavity, positions, corners, captured, initial_rho, initial_z=None, eligible=None):
    if eligible is not None:
        positions,corners,captured,initial_rho = [np.asarray(x)[eligible] for x in (positions,corners,captured,initial_rho)]
        if initial_z is not None:
            initial_z = np.asarray(initial_z)[eligible]
    if not len(positions):
        return 0.
    reach = .3*(1-np.clip(np.linalg.norm(positions-cavity,axis=1).min()/I.BB_REACH_SCALE_M,0,1))
    rho = np.linalg.norm(positions[:,:2]-I.DROP_NOMINAL[:2],axis=1)
    origin = I.BB_LIFT_ORIGIN_M if initial_z is None else initial_z
    lift = .3*np.clip((positions[:,2]-origin)/I.BB_LIFT_SCALE_M,0,1)
    carry = .4*np.clip(1-rho/np.maximum(initial_rho,I.BB_MARGIN_M),0,1)*(corners[:,:,2].min(1)>I.BB_BOX_WALL_TOP)
    return float(reach+np.max(np.where(captured,lift+carry,0),initial=0))


class RewardState:
    def __init__(self, initial_potential=0.):
        self.previous_count = 0
        self.best = float(initial_potential)
        self.previous = np.zeros(4)
        self.escaped = set()
        self.bonus_paid = False

    def update(self, count, novel, potential, action, effort, qd, lead, escaped, reason):
        w = I.BB_REWARD_W
        terms = dict(deposit=w['deposit']*(count-self.previous_count),
                     progress=w['progress']*max(0.,potential-self.best),
                     action=-w['action']*float(np.sum(action**2)),
                     smooth=-w['smooth']*float(np.sum((action-self.previous)**2)),
                     time=-w['time'],energy=-w['energy']*float(np.sum(np.abs(effort*qd))),
                     stall=-w['stall']*float(np.sum(np.maximum(np.abs(lead)/I.BB_TGT_LEAD-.5,0)**2)),
                     escaped=-w['escaped']*len(set(escaped)-self.escaped),terminal=0.)
        self.best = max(self.best,potential)
        # A cycle can restart shaping only on a first-ever deposit; remove and
        # replace cannot reset the shaping budget.
        if np.any(novel):
            self.best = potential
        self.escaped |= set(escaped)
        if reason=='success' and not self.bonus_paid:
            terms['terminal'] = w['success']; self.bonus_paid = True
        elif reason in ('nonfinite','base_drift'):
            terms['terminal'] = -w['failure']
        elif reason=='underground':
            terms['terminal'] = -w['underground']
        self.previous_count, self.previous = count,np.asarray(action).copy()
        return float(sum(terms.values())),terms


def episode_flags(count, step, finite=True, tip_z=0., base_drift=0., reachable=True, base_angle=0.):
    reason = ('nonfinite' if not finite else 'base_drift' if max(base_drift,base_angle)>I.BB_BASE_TOL
              else 'underground' if tip_z<I.BB_TIP_MIN_Z else 'success' if count>=I.BB_GOAL_COUNT
              else 'no_reachable' if not reachable else None)
    return bool(reason),bool(reason is None and step>=I.BB_EPISODE_STEPS),reason
