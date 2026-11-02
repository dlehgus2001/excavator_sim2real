"""Paper three-point references; joint-space adaptation of bucket pitch."""
from dataclasses import dataclass
import numpy as np
from . import interface as I, kinematics as K


def pitch_error_deg(cur, tgt):
    e = (np.asarray(tgt) - cur + 180.) % 360. - 180.
    return np.where(e == -180., 180., e)


def bucket_pitch_deg(q, geom=K.GEOM_V1):
    chain = K.arm_joint_positions(q, geom)
    v = chain[4] - chain[3]
    horizontal = v[0] * np.cos(q[3]) + v[1] * np.sin(q[3])
    return float(np.degrees(np.arctan2(-v[2], horizontal)))


def predig_goal(target_xyz, geom, dr=I.CX_PREDIG_DR_M, dz=I.CX_PREDIG_DZ_M,
                r_lim=I.CX_WORK_R_M):
    axis = geom.base_xyz + geom.p_cab
    d = np.asarray(target_xyz)[:2] - axis[:2]
    theta = np.arctan2(d[1], d[0])
    r = np.clip(np.linalg.norm(d) + dr, *r_lim)
    for _ in range(21):
        goal = K.cyl_to_world(r, theta, target_xyz[2] + dz, geom)
        _, residual = K.inverse(goal, target_pitch=np.radians(I.CX_PITCH_APPROACH_DEG - I.CX_PITCH_OFFSET_DEG), geom=geom)
        if residual <= .05:
            return goal
        r = max(r_lim[0], r - .1)
    raise ValueError('pre-dig goal unreachable at approach pitch')


def dump_goal(drop_xy, geom, z=I.CX_DUMP_Z_M):
    return np.array([*drop_xy, z], float)


def three_point_path(p_start, p_end, geom, mode):
    axis = geom.base_xyz[:2] + geom.p_cab[:2]
    a, b = np.asarray(p_start), np.asarray(p_end)
    ra, rb = np.linalg.norm(a[:2]-axis), np.linalg.norm(b[:2]-axis)
    ta, tb = np.arctan2(*(a[:2]-axis)[::-1]), np.arctan2(*(b[:2]-axis)[::-1])
    tm = ta + float(pitch_error_deg(np.degrees(ta), np.degrees(tb))) * np.pi / 360.
    z = .5 * (a[2] + b[2])
    mid = K.cyl_to_world(.5*(ra+rb), tm, max(z,b[2]) if mode == 'carry' else z, geom)
    return np.array([a, mid, b])


@dataclass
class PathState:
    wps: np.ndarray
    k: int = 1
    done: bool = False


def path_metrics(tip, ps):
    starts, delta = ps.wps[:-1], np.diff(ps.wps, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    f = np.clip(np.sum((tip-starts)*delta, axis=1) / np.maximum(lengths**2, 1e-16), 0., 1.)
    distances = np.linalg.norm(tip-(starts+f[:,None]*delta), axis=1)
    j = np.argmin(distances)
    arc = (np.sum(lengths[:j]) + f[j]*lengths[j]) / max(np.sum(lengths), 1e-12)
    return dict(d_wp=float(np.linalg.norm(tip-ps.wps[ps.k])), d_path=float(distances[j]),
                progress_arc=float(arc), terminal=ps.k == len(ps.wps)-1)


def advance(ps, tip, tol_mid=I.CX_WP_TOL_MID_M, tol_end=I.CX_WP_TOL_END_M):
    count = 0
    while not ps.done:
        final = ps.k == len(ps.wps)-1
        if np.linalg.norm(tip-ps.wps[ps.k]) > (tol_end if final else tol_mid):
            break
        count += 1
        if final:
            ps.done = True
        else:
            ps.k += 1
    return count
