"""Pure mission scheduler (paper Eq.4) and existing brick reporting heuristics."""
from enum import Enum
import numpy as np
from . import interface as I, kinematics as K


class Stage(str,Enum):
    OBSERVE='OBSERVE'
    MOVE='MOVE'
    DIG='DIG'
    CARRY='CARRY'
    DUMP='DUMP'
    DONE='DONE'
    FAILED='FAILED'


class Mission:
    def __init__(self, motion, q, cycles=1, select_window=I.CX_SELECT_WINDOW_S, retry_s=0.):
        self.motion, self.cycles, self.select_window, self.retry_s = motion, cycles, select_window, retry_s
        self.stage, self.started, self.completed = Stage.OBSERVE, 0., 0
        self.status, self.history = 'running', []
        self.motion.handoff(self.stage.value,q,0.)

    def transition(self, stage, q, t):
        self.history.append(dict(stage=self.stage.value,start=self.started,end=t,duration=t-self.started))
        self.stage, self.started = stage,t
        self.motion.handoff(stage.value,q,t)

    def update(self, q, t, **events):
        s = self.stage
        next_stage = None
        if s==Stage.OBSERVE:
            if events.get('target_ready'):
                next_stage = Stage.MOVE
            elif events.get('timeout') or t-self.started>=self.select_window+self.retry_s:
                next_stage,self.status = Stage.DONE,'no_target'
        elif s in (Stage.MOVE,Stage.CARRY):
            if events.get('path_done'):
                next_stage = Stage.DIG if s==Stage.MOVE else Stage.DUMP
            elif events.get('timeout') or t-self.started>=I.CX_MOVE_TIMEOUT_S:
                next_stage,self.status = Stage.FAILED,'move_timeout'
        elif s==Stage.DIG and events.get('dig_done'):
            next_stage = Stage.CARRY
        elif s==Stage.DUMP and events.get('dump_done'):
            self.completed += 1
            next_stage = Stage.DONE if self.completed>=self.cycles else Stage.OBSERVE
            if next_stage==Stage.DONE:
                self.status = 'ok'
        if next_stage is not None:
            self.transition(next_stage,q,t)
        return self.stage


def bucket_cavity(q, geom=K.GEOM_V1):
    chain = K.arm_joint_positions(q,geom)
    return .5*(chain[3]+chain[4])


def count_captured(q, pos, geom=K.GEOM_V1, cap_radius=1.4):
    if pos is None:
        return 0
    d = np.linalg.norm(pos-bucket_cavity(q,geom),axis=1)
    return int(np.sum((d<cap_radius)&(pos[:,2]>.25)&np.isfinite(d)))


def in_zone(pos, drop=(4.,3.), r=1.5, wall_h=.8):
    pos = np.asarray(pos)
    d = np.linalg.norm(pos[:,:2]-drop,axis=1)
    return (d<r)&(pos[:,2]<wall_h+.4)&np.isfinite(pos).all(1)


def count_delivered(pos, base=None, **kwargs):
    if pos is None:
        return 0
    mask = in_zone(pos,**kwargs)
    if base is not None:
        mask &= ~in_zone(base,**kwargs)
    return int(mask.sum())
