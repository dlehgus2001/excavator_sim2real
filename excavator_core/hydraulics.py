"""
hydraulics.py — 실기 모형(Fumotec PC-490 1:14.5)의 **실측 유압 응답 모델** (순수 numpy, Jetson·시뮬·학습 환경 공용).

Jetson 시스템 식별(2026-11-19, 공중 동작, interface.REAL_HYD) 그대로:

    v = 1차지연_τ( f(u(t − delay)) ),   f(u) = k⁺(u − d⁺) (u > d⁺) · k⁻(u + d⁻) (u < −d⁻) · 0

- u = 송신기 정규화 명령(±1 = ±100 %, 붐은 중립 오프셋을 뺀 값), 부호 + = 붐 내림 / 암 접기 / 버킷 접기 (URDF + 방향).
- 붐·암 v 는 관절 °/s. 버킷 v 는 엔코더(링크) °/s 이고 관절 속도 = dq/dx · v (q = calib_poly(x)). 엔코더 유효 범위
  밖(관절 끝 근처)은 범위 끝의 dq/dx 를 쓴다.
- 붐과 암을 같이 움직이면 암 × 0.82 · 붐 × 0.98 (유량 분배).

`RealValveModel` = 명령 u → 관절 속도. `MeasuredValves` = 텔레옵용: 키(레버 −1/0/+1) → u(행동 범위 끝) → 위 모델 →
soil_mpm.TeleopValves 의 목표 적분·windup·한계 쿠션·릴리프. 선회 기본값은 interface.REAL_SWING_USED, swing=False 로 잠금.
"""
from __future__ import annotations

import numpy as np

from . import interface as I
from .soil_mpm import TeleopValves

ARM = ("boom", "stick", "bucket")


def static_map(u, p: dict):
    """f(u): 정상 상태 속도 (붐·암 관절 °/s, 버킷 엔코더 °/s). 데드존 안은 0."""
    u = np.asarray(u, float)
    return np.where(u > p["d_pos"], p["k_pos"] * (u - p["d_pos"]),
                    np.where(u < -p["d_neg"], p["k_neg"] * (u + p["d_neg"]), 0.0))


class BucketCalib:
    """버킷 엔코더 x(deg) ↔ 관절각 q(deg): q = polyval(calib_poly, x). 유효 범위 [x_lo, x_hi] 밖은 끝 기울기로 직선 연장."""

    def __init__(self, p: dict = I.REAL_HYD["bucket"]):
        self.c = np.asarray(p["calib_poly"], float)
        self.dc = np.polyder(self.c)
        self.x_lo, self.x_hi = p["enc_valid_deg"]
        self.q_lo, self.q_hi = np.polyval(self.c, self.x_lo), np.polyval(self.c, self.x_hi)
        xs = np.linspace(self.x_lo, self.x_hi, 2001)
        if np.any(np.polyval(self.dc, xs) <= 0):
            raise ValueError("버킷 보정식이 유효 범위에서 단조 증가가 아니다")
        self._xs, self._qs = xs, np.polyval(self.c, xs)

    def q_of_x(self, x):
        x = np.asarray(x, float)
        s_lo, s_hi = np.polyval(self.dc, self.x_lo), np.polyval(self.dc, self.x_hi)
        return np.where(x < self.x_lo, self.q_lo + s_lo * (x - self.x_lo),
                        np.where(x > self.x_hi, self.q_hi + s_hi * (x - self.x_hi), np.polyval(self.c, x)))

    def x_of_q(self, q):
        q = np.asarray(q, float)
        s_lo, s_hi = np.polyval(self.dc, self.x_lo), np.polyval(self.dc, self.x_hi)
        return np.where(q < self.q_lo, self.x_lo + (q - self.q_lo) / s_lo,
                        np.where(q > self.q_hi, self.x_hi + (q - self.q_hi) / s_hi, np.interp(q, self._qs, self._xs)))

    def dq_dx(self, q):
        """관절각 q(deg) 에서 dq/dx (관절 °/엔코더 °). 유효 범위 밖은 끝 값."""
        x = np.clip(self.x_of_q(q), self.x_lo, self.x_hi)
        return np.polyval(self.dc, x)


class RealValveModel:
    """명령 u [boom, stick, bucket] → 관절 속도 rad/s (실측 지연 · 1 차 지연 · 데드존 · 방향별 이득 · 동시 조작)."""

    def __init__(self, dt: float, params: dict = I.REAL_HYD, coupling: dict = I.REAL_HYD_COUPLING):
        self.dt = float(dt)
        self.p = [params[n] for n in ARM]
        self.coupling = coupling
        self.calib = BucketCalib(params["bucket"])
        if not (self.dt > 0):
            raise ValueError("valve period must be positive")
        self._lo, self._hi = np.array([I.REAL_VALVE_U_RANGE[n] for n in ARM]).T
        self._cols = np.arange(len(ARM))
        self._map = {key: np.array([p[key] for p in self.p]) for key in ("k_pos", "k_neg", "d_pos", "d_neg")}
        delay = np.array([p["delay_s"] for p in self.p]) / self.dt
        self.n_hist = int(np.ceil(delay.max())) + 2
        # Commands are held between samples. Within one physics step each
        # delayed channel changes at most once. Split there, apply the
        # deadzone to each *actual* input, then integrate the first-order lag.
        # Interpolating a step command first can suppress a short pulse.
        tau = np.array([p["tau_s"] for p in self.p], float)
        cuts = np.unique(np.r_[0., delay % 1., 1.])
        self._intervals = []
        for start, end in zip(cuts[:-1], cuts[1:]):
            period = (end - start) * self.dt
            ids = np.ceil(delay - (start + end) * .5).astype(int)
            alpha = -np.expm1(-period / np.maximum(1.e-15, tau))
            self._intervals.append((ids, period, alpha, tau * alpha))
        self.reset()

    def reset(self):
        self.hist = np.zeros((self.n_hist, 3))          # hist[0] = 지금 u, hist[k] = k step 전
        self.v = np.zeros(3)                            # 1 차 지연 출력 (붐·암 관절 °/s, 버킷 엔코더 °/s)

    def delayed(self) -> np.ndarray:
        """한 스텝에 걸친 관절별 지연 명령의 평균. 계측용."""
        out = np.empty(3)
        for j, p in enumerate(self.p):
            s = p["delay_s"] / self.dt
            k0 = int(np.floor(s))
            f = s - k0
            out[j] = (1 - f) * self.hist[k0, j] + f * self.hist[min(k0 + 1, self.n_hist - 1), j]
        return out

    def _advance(self, u) -> np.ndarray:
        self.hist[1:] = self.hist[:-1]
        self.hist[0] = np.clip(u, self._lo, self._hi)
        displacement = np.zeros(3)
        for rows, period, alpha, integral in self._intervals:
            f = static_map(self.hist[rows, self._cols], self._map)
            if f[0] != 0. and f[1] != 0.:               # 한 펌프에서 두 밸브로 유량 분배
                f[0] *= self.coupling["boom_with_stick"]
                f[1] *= self.coupling["stick_with_boom"]
            change = f - self.v
            displacement += period * f - integral * change
            self.v += alpha * change
        return displacement

    def step(self, u, q) -> np.ndarray:
        """한 스텝 진행한 끝 시점의 속도(rad/s). q는 버킷 링크비를 계산할 때 쓴다."""
        self._advance(u)
        qd = self.v.copy()
        qd[2] *= self.calib.dq_dx(np.degrees(q[2]))
        return np.radians(qd)

    def mean_rate(self, u, q) -> np.ndarray:
        """한 스텝을 진행하고 목표 적분에 쓸 그 구간의 평균 관절 속도(rad/s)를 반환한다."""
        delta = self._advance(u)
        # Integrate the bucket in encoder space. The slope of the linkage
        # can change appreciably within a single 60 Hz command interval.
        x = self.calib.x_of_q(np.degrees(q[2]))
        delta[2] = self.calib.q_of_x(x + delta[2]) - self.calib.q_of_x(x)
        return np.radians(delta) / self.dt


def lever_to_u(lever) -> np.ndarray:
    """키보드 레버 −1/0/+1 [3] → 송신기 스틱을 끝까지 민 u (행동 범위 끝)."""
    lever = np.asarray(lever, float)
    return np.array([lever[j] * (I.REAL_VALVE_U_RANGE[n][1] if lever[j] > 0 else -I.REAL_VALVE_U_RANGE[n][0])
                     for j, n in enumerate(ARM)])


class MeasuredValves(TeleopValves):
    """TeleopValves 의 스풀 대신 실측 유압 모델로 관절 속도를 낸다 (붐·암·버킷). 선회는 swing=True 일 때만 예전 스풀로."""

    def __init__(self, q, dt: float = 1 / I.PHYSICS_HZ, swing: bool = I.REAL_SWING_USED, **kw):
        self.hyd = RealValveModel(dt)
        self.swing = swing
        self.v_max = np.array([I.REAL_JOINT_MAX_VELOCITY[n] for n in I.JOINT_NAMES])
        self.u = np.zeros(3)
        super().__init__(q, rate_max=self.v_max, dt=dt, **kw)

    def reset(self, q):
        self.hyd.reset()
        self.u = np.zeros(3)
        return super().reset(q)

    def _open_rate(self, lever, q) -> np.ndarray:
        lever = np.asarray(lever, float).copy()
        if not self.swing:
            lever[3] = 0.0
        v = super()._open_rate(lever, q)                # 선회만 예전 스풀 (팔 세 관절은 아래에서 덮어쓴다)
        self.u = lever_to_u(lever[:3])
        v[:3] = np.clip(self.hyd.step(self.u, np.asarray(q, float)[:3]), -self.v_max[:3], self.v_max[:3])
        return v


# [SIM] Cut and trench. Linearised joint inertias at the initial pose (kg m²)
# from the original five bodies via the parallel axis theorem. Keep the
# measured arm limits and stiffness. A single damper for all axes leaves
# the high-inertia boom and slew almost undamped.
_ARM_INERTIA = np.array([.595, .090, .0083])
_SLEW_RATED = 131.6e3 * I.REAL_TORQUE_SCALE
_SLEW_TAU = .165
# [SIM] Separate rated torque, short acceleration and peak holding/braking
# effort. The scale model's actual slewing motor has not been instrumented.
_SLEW_ACCEL_TORQUE = 1.2 * _SLEW_RATED
WORKSITE_STIFFNESS = np.array([I.REAL_DRIVE_STIFFNESS] * 3 + [880.])
WORKSITE_DAMPING = np.r_[2. * .67 * np.sqrt(_ARM_INERTIA * I.REAL_DRIVE_STIFFNESS), 45.]
WORKSITE_TORQUE = np.array([I.REAL_JOINT_MAX_TORQUE[n] for n in ARM] + [2.5 * _SLEW_RATED])


class WorksiteValves(MeasuredValves):
    """절토·터파기용 위치·속도 목표. 팔은 실측 밸브, 선회는 별도 감속 모터로 계산한다."""

    def __init__(self, q, dt: float = 1 / I.PHYSICS_HZ, swing: bool = I.REAL_SWING_USED):
        lo, hi = np.array([I.REAL_JOINT_LIMITS[n] for n in I.JOINT_NAMES]).T
        stall = I.TELEOP_STALL_FRACTION * WORKSITE_TORQUE
        stall[3] = _SLEW_RATED
        super().__init__(q, dt=dt, swing=swing, stall_torque=stall, stiffness=WORKSITE_STIFFNESS, lo=lo, hi=hi)
        h = dt / _SLEW_TAU
        self._decay = np.exp(-h)
        self._speed_mean = (1. - self._decay) / h

    def reset(self, q):
        self._last_slew = float(q[3])
        self.velocity = np.zeros(4)
        return super().reset(q)

    def _slew_rate(self, lever):
        # Exact step and interval mean of two equal first-order stages.
        # Preserve the angle of short taps, including the braking tail.
        cmd = self.v_max[3] * lever if self.swing else 0.
        a, b = self.spool[3] - cmd, self.rate[3] - cmd
        self.spool[3] = cmd + self._decay * a
        self.rate[3] = cmd + self._decay * (b + a * self.dt / _SLEW_TAU)
        return cmd + self._speed_mean * b + (self._speed_mean - self._decay) * a

    def step(self, lever, q_measured, tau_soil=None) -> np.ndarray:
        lever = np.clip(np.asarray(lever, float), -1., 1.)
        q = np.asarray(q_measured, float)
        self.u = lever_to_u(lever[:3])
        self.intent[:3] = self.hyd.mean_rate(self.u, q)
        self.intent[3] = self._slew_rate(lever[3])
        np.clip(self.intent, -self.v_max, self.v_max, out=self.intent)

        # The free-air calibration already includes the weight of the arm.
        # Apply orifice flow reduction only for additional opposing loads.
        tau = np.zeros(4) if tau_soil is None else np.asarray(tau_soil, float)
        direction = np.sign(self.intent)
        pressure = np.maximum(0., -tau * direction) / self.stall_torque
        flow = np.sqrt(np.maximum(0., 1. - pressure))
        # Measure compression *before* advancing the setpoint. Leave normal
        # gravity sag alone and blend to zero flow near pressure relief.
        dev = self.target - q
        ratio = dev[:3] * direction[:3] / self.relief_dev[:3]
        headroom = np.clip((1. - ratio) / .33, 0., 1.)
        headroom = headroom ** 2 * (3. - 2. * headroom)
        flow[:3] = np.minimum(flow[:3], headroom)
        self.stalled = (flow <= 0.) & (self.intent != 0.)
        self.velocity = self.intent * flow
        cushion = 2. * I.TELEOP_VALVE_TAU_S
        np.clip(self.velocity, (self.lo - self.target) / cushion, (self.hi - self.target) / cushion,
                out=self.velocity)

        # A closed valve holds the trapped volume. Bleed only excess
        # pressure. Do not inject a velocity impulse at release or reversal.
        excess = dev - np.clip(dev, -self.relief_dev, self.relief_dev)
        self.target[:3] -= self.k_relief * excess[:3]
        # Torque-limited tracking during the turn. At rest keep the brake
        # reference relative to the chassis, also during differential drive.
        if abs(self.rate[3]) >= .0005 or (self.swing and lever[3] != 0.):
            self.target[3] -= excess[3]
        # The velocity term can otherwise demand peak brake torque all
        # the time when the bucket is wedged against a bank or hard floor.
        # Estimate spring + damper effort at the current measured speed.
        # Limit motoring only, leaving the brake free to absorb reversals.
        speed = (q[3] - self._last_slew) / self.dt
        self._last_slew = float(q[3])
        kp = WORKSITE_STIFFNESS[3]
        gain = WORKSITE_DAMPING[3] + kp * self.dt
        v = self.velocity[3]
        demand = kp * (self.target[3] - q[3]) + gain * (v - speed)
        excess_torque = max(0., np.sign(v) * demand - _SLEW_ACCEL_TORQUE)
        self.velocity[3] -= np.sign(v) * min(abs(v), excess_torque / gain)
        self.target += self.velocity * self.dt
        np.clip(self.target, self.lo, self.hi, out=self.target)
        return self.target.copy()
