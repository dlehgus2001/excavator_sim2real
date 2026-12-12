"""
travel.py — 무한궤도 주행 명령 (순수 파이썬 + numpy). 실기 모형 텔레옵 이동 모드(Tab)용.

절토·터파기는 step_tracks(left, right, …)로, 평지는 step(fwd, turn, …)으로
같은 속도·가속 한계를 적용한다. 실제 지면 반력은 sim 쪽에서 계산한다.
  - 흙 위에서는 soil_grid.tracks가 좌우 궤도의 접지부와 둥근 끝에서 높이와 경사를 읽는다.
  - 평지에서는 track_pads(하부에 고정된 접지판 링크)에 PhysX 표면 속도(PhysxSurfaceVelocityAPI)를 건다.
두 경우 모두 접지 하중에 따라 구동력이 제한되어 들린 궤도는 밀 수 없다.
평지용 표면 속도는 world 수평(궤도 앞 방향의 수평 성분)으로 준다 — 로컬 x 로 주면 차체가 숙을 때 법선 성분이 생겨 접촉을
밀어내거나 누르는 목표가 된다(검토 11-20). 그래서 지금은 평평한 지면 전용.

좌표: base_link (x 앞, y 왼쪽, z 위). 왼쪽 궤도 = +y.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .interface import (REAL_TRACK_CENTER_X_M, REAL_TRACK_GAUGE_M, REAL_TRACK_HEIGHT_M, REAL_TRACK_LENGTH_M,
                        REAL_TRACK_PAD_DROP_M, REAL_TRACK_PAD_END_LIFT_M, REAL_TRACK_PAD_MASS_KG,
                        REAL_TRACK_PAD_SLAB_THICK_M, REAL_TRACK_SHOE_WIDTH_M, REAL_TRACK_SURFACE_VELOCITY_SIGN,
                        REAL_TRAVEL_MIN_HEADING_HORIZ, REAL_TRAVEL_RAMP_S, REAL_TRAVEL_SPEED_MPS,
                        REAL_TRAVEL_TURN_FRACTION)

TRACK_NAMES = ("left", "right")


@dataclass(frozen=True)
class TrackPad:
    """궤도 하나의 접지판 (모두 base_link 좌표 / 접지판 원점 기준).
    origin = 접지판 링크 원점(궤도 중심선, 바닥 높이 z 0). 콜라이더 셋:
      - 바닥판 상자 (slab_center, slab_size): 평평한 바닥(반원 중심 사이) × 슈 폭, 바닥 z = −drop. 평지에서 차체를 받친다.
      - 앞뒤 끝 조각 (end_hulls): 옆모습 1/4 원(반경 end_radius = 궤도 반경 + drop, 바닥 → 궤도 중간 높이 z = r)을 슈 폭으로
        민 볼록 조각, END_LIFT 만큼 올려 평지에선 안 닿는다 — 차체가 숙거나 들리면 하부 메시의 둥근 끝보다 먼저 닿는다.
    시행착오(11-20 Isaac): 바닥판만 → ≈ 20° 넘게 숙으면 하부 메시 끝이 먼저 닿아 구동이 안 걸림(검토). 끝을 원기둥 통째로 →
    위끝(2r + drop)이 상부 바닥을 뚫어 상부와 부딪혀 선회 토크가 한계의 34 배. 옆모습 아래 절반을 볼록 껍질 하나로 → 평지
    제자리 선회가 20 → 8 °/s 로 느려지고 뒤로 8.7 cm/s 끌렸다(바닥 근처 호 꼭짓점 접촉). 그래서 바닥판 + 올린 끝 조각."""
    name: str
    origin: np.ndarray
    slab_center: np.ndarray
    slab_size: np.ndarray
    end_centers: tuple
    end_radius: float
    width: float
    mass: float

    END_LIFT = REAL_TRACK_PAD_END_LIFT_M                 # 끝 조각을 바닥판보다 올리는 양 (m)

    def end_hulls(self, n_arc: int = 12) -> list[np.ndarray]:
        """앞·뒤 끝 조각 볼록 꼭짓점 [(2·(n_arc + 1), 3)] × 2 (접지판 원점 기준) — 1/4 원 호 + 원 중심, × y ±폭/2."""
        R, out = self.end_radius, []
        for c, (a0, a1) in zip(self.end_centers, ((1.5 * np.pi, 2 * np.pi), (np.pi, 1.5 * np.pi))):
            a = np.linspace(a0, a1, n_arc)
            xz = np.r_[np.c_[c[0] + R * np.cos(a), c[2] + R * np.sin(a)], [[c[0], c[2]]]]
            xz[:, 1] += self.END_LIFT
            out.append(np.vstack([np.c_[xz[:, 0], np.full(len(xz), y), xz[:, 1]] for y in (-self.width / 2, self.width / 2)]))
        return out

    def inertia(self) -> np.ndarray:
        """자기 질량중심(com) 기준 관성 [3,3] — 바닥판 + 끝을 덮는 외곽 상자 근사.
        (0.1 kg 라 실제 모양과의 차이는 기계 전체에 비해 무시할 만하다. 핵심은 하부에서 같은 값을 빼 전체가 맞는 것.)"""
        L = self.slab_size[0] + 2 * self.end_radius
        w, h = self.width, self.slab_size[2]
        m = self.mass
        return np.diag([m / 12 * (w * w + h * h), m / 12 * (L * L + h * h), m / 12 * (L * L + w * w)])

    @property
    def com(self) -> np.ndarray:
        """질량중심 (base_link 좌표) = 바닥판 중심."""
        return self.origin + self.slab_center


def track_pads(drop: float = REAL_TRACK_PAD_DROP_M, mass: float = REAL_TRACK_PAD_MASS_KG,
               slab_thick: float = REAL_TRACK_PAD_SLAB_THICK_M) -> list[TrackPad]:
    """좌우 궤도 접지판 (TRACK_NAMES 순). 바닥판 = track_contact_points 앞뒤 끝 사이 × 슈 폭(두께 slab_thick, 바닥 −drop),
    끝 = 반경 (궤도 높이/2 + drop)."""
    r = REAL_TRACK_HEIGHT_M / 2
    lf = REAL_TRACK_LENGTH_M - 2 * r                     # 평평한 바닥 길이 (반원 중심 사이)
    out = []
    for name, side in zip(TRACK_NAMES, (+1, -1)):
        origin = np.array([REAL_TRACK_CENTER_X_M, side * REAL_TRACK_GAUGE_M / 2, 0.0])
        slab_c = np.array([0.0, 0.0, -drop + slab_thick / 2])
        slab_s = np.array([lf, REAL_TRACK_SHOE_WIDTH_M, slab_thick])
        ends = (np.array([lf / 2, 0.0, r]), np.array([-lf / 2, 0.0, r]))
        out.append(TrackPad(name, origin, slab_c, slab_s, ends, r + drop, REAL_TRACK_SHOE_WIDTH_M, float(mass)))
    return out


def _shift(I_c, m, d):
    """질량중심 기준 관성 → 질량중심에서 d 떨어진 점 기준 (평행축)."""
    d = np.asarray(d, float)
    return I_c + m * (d @ d * np.eye(3) - np.outer(d, d))


def split_pad_mass(mass: float, com, inertia, pads: list[TrackPad]):
    """하부 링크(질량 mass · 질량중심 com · 그 기준 관성 [3,3], base_link 좌표)에서 접지판 질량을 떼어 낸 하부 링크
    (질량, 질량중심, 그 기준 관성) — 하부 + 접지판들의 질량·무게중심·관성이 처음 하부와 같다."""
    com = np.asarray(com, float)
    I0 = np.asarray(inertia, float)
    m_p = sum(p.mass for p in pads)
    m_b = mass - m_p
    if m_b <= 0:
        raise ValueError("접지판이 하부보다 무겁다")
    c_b = (mass * com - sum(p.mass * p.com for p in pads)) / m_b
    I_b_at_com = I0 - sum(_shift(p.inertia(), p.mass, p.com - com) for p in pads)   # 처음 질량중심 기준
    I_b = I_b_at_com - m_b * ((c_b - com) @ (c_b - com) * np.eye(3) - np.outer(c_b - com, c_b - com))
    return m_b, c_b, I_b


def track_targets(fwd: float, turn: float, speed: float, turn_fraction: float = REAL_TRAVEL_TURN_FRACTION) -> np.ndarray:
    """키 → (왼쪽, 오른쪽) 궤도 목표 속도 m/s. turn + = 왼쪽으로 돈다(오른쪽 궤도가 빠르다).

    앞뒤만: 두 궤도 ±speed. 좌우만: 제자리 선회(서로 반대로 turn_fraction × speed). 같이 누르면 한쪽 궤도가 다른 쪽보다
    빠른 완만한 선회 — 큰 쪽이 speed 를 넘지 않게 함께 줄인다."""
    f = float(np.clip(fwd, -1.0, 1.0))
    r = float(np.clip(turn, -1.0, 1.0)) * float(turn_fraction)
    lr = np.array([f - r, f + r])
    m = np.abs(lr).max()
    if m > 1.0:
        lr /= m
    return lr * float(speed)


class TrackDrive:
    """좌우 궤도 속도 상태 + 가속 한계. `step()` 을 물리 step 마다(주행 키가 없을 때도 0 으로) 부른다."""

    def __init__(self, speeds=REAL_TRAVEL_SPEED_MPS, ramp_s: float = REAL_TRAVEL_RAMP_S,
                 gauge: float = REAL_TRACK_GAUGE_M, turn_fraction: float = REAL_TRAVEL_TURN_FRACTION):
        self.speeds = tuple(float(s) for s in speeds)          # (Lo, Hi)
        self.accel = max(self.speeds) / max(float(ramp_s), 1e-6)   # m/s²
        self.gauge, self.turn_fraction = float(gauge), float(turn_fraction)
        self.v = np.zeros(2)                                    # (왼쪽, 오른쪽) 궤도 속도 m/s
        self.odometer_m = 0.0                                   # 명령한 궤도 중심 이동 거리 (실제 미끄럼 포함 안 함)

    def reset(self) -> None:
        self.v[:] = 0.0

    def step(self, fwd: float, turn: float, fast: bool, dt: float) -> np.ndarray:
        tgt = track_targets(fwd, turn, self.speeds[1 if fast else 0], self.turn_fraction)
        return self._advance(tgt, dt)

    def step_tracks(self, left: float, right: float, fast: bool, dt: float) -> np.ndarray:
        """독립 주행 레버 두 개. 기존 속도·가속 한계와 좌우 부호를 그대로 쓴다."""
        command = np.clip(np.array([left, right], float), -1.0, 1.0)
        return self._advance(command * self.speeds[1 if fast else 0], dt)

    def _advance(self, tgt, dt):
        self.v += np.clip(tgt - self.v, -self.accel * dt, self.accel * dt)
        self.odometer_m += abs(self.body_twist()[0]) * float(dt)
        return self.v.copy()

    @property
    def moving(self) -> bool:
        return bool(np.abs(self.v).max() > 1e-6)

    def body_twist(self) -> tuple[float, float]:
        """미끄럼 없는 차동 구동이면 (전진 m/s, 요 rad/s, + = 왼쪽). 실제 선회는 옆 끌림 마찰로 이보다 느리다."""
        vl, vr = self.v
        return 0.5 * (vl + vr), (vr - vl) / self.gauge

    def surface_velocities(self, R_base) -> np.ndarray:
        """접지판(TRACK_NAMES 순)의 표면 선속도 [2, 3] m/s, **world** — 궤도 앞 방향(base x 축)의 수평 성분 × 궤도 속도.
        차체가 거의 서 있으면(앞 방향 수평 성분 < REAL_TRAVEL_MIN_HEADING_HORIZ) 0 — 그때 궤도는 지면을 굴릴 수 없다."""
        x = np.asarray(R_base, float).reshape(3, 3)[:, 0].copy()
        x[2] = 0.0
        n = np.linalg.norm(x)
        if n < REAL_TRAVEL_MIN_HEADING_HORIZ:
            return np.zeros((2, 3))
        h = x / n
        return REAL_TRACK_SURFACE_VELOCITY_SIGN * self.v[:, None] * h[None, :]
