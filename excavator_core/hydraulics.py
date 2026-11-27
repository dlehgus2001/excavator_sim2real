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
        self.alpha = np.array([1 - np.exp(-self.dt / p["tau_s"]) if p["tau_s"] > 0 else 1.0 for p in self.p])
        self.n_hist = int(np.ceil(max(p["delay_s"] for p in self.p) / self.dt)) + 2
        self.reset()

    def reset(self):
        self.hist = np.zeros((self.n_hist, 3))          # hist[0] = 지금 u, hist[k] = k step 전
        self.v = np.zeros(3)                            # 1 차 지연 출력 (붐·암 관절 °/s, 버킷 엔코더 °/s)

    def delayed(self) -> np.ndarray:
        """관절별 u(t − delay) — step 사이는 선형 보간."""
        out = np.empty(3)
        for j, p in enumerate(self.p):
            s = p["delay_s"] / self.dt
            k0 = int(np.floor(s))
            f = s - k0
            out[j] = (1 - f) * self.hist[k0, j] + f * self.hist[min(k0 + 1, self.n_hist - 1), j]
        return out

    def step(self, u, q) -> np.ndarray:
        """u [3] (행동 범위로 자른다), q [3] 관절각 rad (버킷 링크비용) → 관절 속도 rad/s [3]."""
        u = np.array([np.clip(u[j], *I.REAL_VALVE_U_RANGE[n]) for j, n in enumerate(ARM)])
        self.hist = np.roll(self.hist, 1, axis=0)
        self.hist[0] = u
        ud = self.delayed()
        f = np.array([static_map(ud[j], p) for j, p in enumerate(self.p)], float)
        boom_on = f[0] != 0.0
        stick_on = f[1] != 0.0
        if boom_on and stick_on:                        # 유량 분배 (펌프 하나)
            f[0] *= self.coupling["boom_with_stick"]
            f[1] *= self.coupling["stick_with_boom"]
        self.v += self.alpha * (f - self.v)
        qd = self.v.copy()
        qd[2] *= self.calib.dq_dx(np.degrees(q[2]))     # 엔코더 °/s → 버킷 관절 °/s
        return np.radians(qd)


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
