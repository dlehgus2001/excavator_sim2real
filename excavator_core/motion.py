"""Shared deployment/training action semantics. Dig is Fixed Dig, NOT ACT."""
import numpy as np
from . import interface as I


def q_to_u(q):
    # cab 은 연속 회전이라 한 바퀴(±π) 대표 범위로 정규화한다 (I.JLIM_*_NOMINAL)
    return 2*(np.asarray(q)-I.JLIM_LO_NOMINAL)/(I.JLIM_HI_NOMINAL-I.JLIM_LO_NOMINAL)-1


def u_to_q(u):
    return I.JLIM_LO_NOMINAL + (np.asarray(u)+1)*.5*(I.JLIM_HI_NOMINAL-I.JLIM_LO_NOMINAL)


def shape_tracker_action(a, a_f_prev, alpha=I.CX_ACTION_FILTER_ALPHA):
    return alpha*np.asarray(a_f_prev)+(1-alpha)*np.clip(a, -1., 1.)


def apply_deadzone(a, dz_pos=I.CX_DEADZONE_POS, dz_neg=I.CX_DEADZONE_NEG):
    a = np.asarray(a)
    return np.where(np.abs(a) < np.where(a >= 0, dz_pos, dz_neg), 0., a)


def rate_from_cmd(a, vmax_pos=I.CX_RATE_MAX_POS, vmax_neg=I.CX_RATE_MAX_NEG):
    a = np.clip(a, -1., 1.)
    return a*np.where(a >= 0, vmax_pos, vmax_neg)


class MotionInterface:
    def __init__(self, q_meas0, dt_ctrl):
        self.q_target = np.asarray(q_meas0, float).copy()
        self.dt = dt_ctrl
        self.source = None
        self.a = np.zeros(4)
        self.filtered = np.zeros(4)
        self.last_cmd = -np.inf
        self.zero_ticks = 0
        self.handoffs = []
        self.rejections = []
        self.filter_pending = False

    def handoff(self, source, q_meas, t):
        self.source = source
        self.q_target = np.asarray(q_meas).copy()
        self.a[:] = self.filtered[:] = 0.
        self.last_cmd = -np.inf
        self.zero_ticks = I.CX_HANDOFF_ZERO_TICKS
        self.filter_pending = False
        self.handoffs.append(dict(source=source, t_revoke=float(t), t_first_cmd=None, zero_ticks=0))

    def command(self, a, t, source):
        if source != self.source:
            self.rejections.append(dict(t=t, source=source))
            return False
        if not np.isfinite(a).all():
            raise ValueError('nonfinite command')
        self.a = np.clip(a, -1., 1.)
        self.filter_pending = True
        self.last_cmd = t
        return True

    def tick(self, q_meas, t):
        zero = self.zero_ticks > 0
        watchdog = t-self.last_cmd > I.CX_WATCHDOG_S
        if zero or watchdog:
            cmd = np.zeros(4)
            self.filtered[:] = 0.
            if zero:
                self.zero_ticks -= 1
                self.q_target = np.asarray(q_meas).copy()
                self.handoffs[-1]['zero_ticks'] += 1
        else:
            if self.filter_pending:
                self.filtered = (shape_tracker_action(self.a, self.filtered)
                                 if self.source in ('MOVE','CARRY','tracker') else self.a.copy())
                self.filter_pending = False
            cmd = apply_deadzone(self.filtered)
            if self.handoffs and self.handoffs[-1]['t_first_cmd'] is None:
                self.handoffs[-1]['t_first_cmd'] = float(t)
        rate = rate_from_cmd(cmd)
        self.q_target = np.clip(self.q_target+rate*self.dt, I.JLIM_LO, I.JLIM_HI)
        self.q_target = np.clip(self.q_target, np.asarray(q_meas)-I.CX_MAX_LEAD_RAD,
                                np.asarray(q_meas)+I.CX_MAX_LEAD_RAD)
        self.q_target = np.clip(self.q_target, I.JLIM_LO, I.JLIM_HI)
        return self.q_target.copy(), dict(cmd=cmd.copy(), rate=rate, zero=zero, watchdog=watchdog)


class FixedDig:
    """Paper Fixed Dig controller form; I-17 joint-space targets substitute ACT."""
    def __init__(self, q_entry, q_now):
        entry = np.clip(q_entry, I.JLIM_LO, I.JLIM_HI)
        curl = entry.copy()
        curl[1] += I.CX_FD_PULL_RAD
        curl[2] = I.CX_FD_CURL_BUCKET_RAD
        lift = curl.copy()
        lift[0] -= I.CX_FD_LIFT_RAD
        self.targets = [q_to_u(np.clip(q,I.JLIM_LO,I.JLIM_HI)) for q in (entry,curl,lift)]
        self.axes = [(0,1,2),(1,2),(0,)]
        self.names = ['entry','curl','lift']
        self.index = 0
        self.started = None
        self.hold_until = None
        self.timeouts = []

    def step(self, q_meas, t):
        if self.index >= len(self.targets):
            return np.zeros(4), True, 'done'
        if self.started is None:
            self.started = t
        name = self.names[self.index]
        if self.hold_until is not None:
            if t+1e-10 >= self.hold_until:
                self.index += 1
                self.started = t
                self.hold_until = None
            return np.zeros(4), self.index >= len(self.targets), name+'_hold'
        error = self.targets[self.index]-q_to_u(q_meas)
        active = np.zeros(4, bool)
        active[list(self.axes[self.index])] = True
        active &= np.abs(error)>I.CX_FD_TOL
        timeout = t-self.started >= I.CX_FD_TIMEOUT_S
        if not active.any() or timeout:
            if timeout:
                self.timeouts.append(name)
            self.hold_until = t+I.CX_FD_HOLD_S
            return np.zeros(4), False, name+'_hold'
        return np.where(active, np.sign(error)*I.CX_FD_SPEED, 0.), False, name


class FixedDump(FixedDig):
    def __init__(self, q_now):
        super().__init__(q_now, q_now)
        q = np.asarray(q_now).copy()
        q[2] = I.CX_DUMP_BUCKET_RAD
        self.targets = [q_to_u(q)]
        self.axes = [(2,)]
        self.names = ['dump']

    def step(self, q_meas, t):
        a, done, stage = super().step(q_meas, t)
        if self.hold_until is not None and not hasattr(self, '_extended'):
            self.hold_until = t+I.CX_DUMP_HOLD_S
            self._extended = True
        return a, done, stage


class ChunkExecutor:
    """ACT execution contract only; accepts a user-supplied chunk policy."""
    def __init__(self, policy):
        self.policy, self.chunk, self.total, self.index = policy, None, 0, 0
        self.done = False

    def step(self, obs):
        if self.done or self.total >= I.CX_ACT_CAP:
            self.done = True
            return np.zeros(4), True
        if self.chunk is None or self.index >= I.CX_ACT_L:
            self.chunk = np.asarray(self.policy.predict_chunk(obs), float)
            if self.chunk.shape != (I.CX_ACT_H, 4) or not np.isfinite(self.chunk).all():
                raise ValueError('chunk must be finite (20,4)')
            self.index = 0
            if np.max(np.abs(self.chunk)) < I.CX_ACT_INACTIVE:
                self.done = True
                return np.zeros(4), True
        a = np.clip(self.chunk[self.index], -1., 1.)
        self.index += 1
        self.total += 1
        return a, False


class ReplayChunkPolicy:
    """Optional recorded absolute joint targets converted to rate commands; not ACT."""
    def __init__(self, path):
        with np.load(path) as data:
            q = data['acts']
        self.actions = np.clip(np.diff(q, axis=0)/I.CONTROL_DT/np.asarray(I.CX_RATE_MAX_POS),-1,1)
        self.index = 0

    def predict_chunk(self, obs):
        chunk = np.zeros((I.CX_ACT_H,4))
        part = self.actions[self.index:self.index+I.CX_ACT_H]
        chunk[:len(part)] = part
        self.index += I.CX_ACT_L
        return chunk
