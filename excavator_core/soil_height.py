"""
soil_height.py — 실기 모형용 **간단한 흙**: 높이맵(메시로 덮는다) + 경험식 (순수 파이썬 + numpy).

MPM(soil_mpm) 처럼 흙 속 응력을 풀지 않는다. 흙은 1 cm 격자의 표면 높이 h 하나이고, 버킷과는 아래 셋으로만 주고받는다:

  깎기    버킷 옆모습(core real_shape 의 다각형 + 날끝)이 지나간 자리의 흙을 버킷 아랫면까지 걷어 낸다. 입이 움직이는
          쪽을 보면 버킷에 들고(용량까지), 아니면(등으로 밀기·넘침) 버킷 앞으로 밀려 쌓인다. 원지반을 깎으면 토량환산계수
          L 배로 부푼다. 입이 아래를 보면 담을 수 있는 양이 줄어 입술 아래로 쏟아진다.
  저항    McKyes(1985) 2 차원 쐐기식(기본 굴삭 방정식, FEE): F = w (γ d² N_γ + c d N_c + q d N_q), 파괴면 각 β 는 F 최소.
          d = 버킷 가장 낮은 점이 앞·뒤 흙 높이(움직이는 쪽에 무게)보다 내려간 깊이, ρ = 날(버킷 바닥판) 경사각.
          힘 = 접선 저항 F_t = P sin(ρ+δ)(쐐기식의 진행 방향 성분)를 움직임 반대로 + 법선 ψ F_t 를 흙 밖으로
          (굴착 저항 관례, ψ = REAL_SOIL_NORMAL_RATIO). 버킷을 들어 올리는 성분엔 저항이 없다.
          담긴 흙의 무게는 따로(하중 중심에 m g).
  안식각  이웃 셀과의 경사가 tan(안식각)을 넘으면 넘친 높이의 절반을 낮은 쪽으로 옮긴다(열 침식식, 부피 보존).
          바닥(floor, 파낼 수 없는 층) 아래로는 안 내려가고, 버킷이 차지한 칸 위로는 흘러들지 않는다.

좌표: world z 위, 격자 [i, j] = (x_i, y_j) 셀 중심. 버킷 자세는 버킷 링크(핀) world (R, p) — 링크 좌표 x = 날끝 쪽, z = 등 쪽.
상수는 interface.REAL_SOIL_* · REAL_CUT_SITE · REAL_TRENCH_SITE.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import interface as I

G = 9.81


# ─────────────────────────────────────────────────────────────────────
#  흙 재료 · 쐐기식
# ─────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class SoilParams:
    density: float                 # 자연 상태 밀도 kg/m³
    cohesion_pa: float             # 점착력 c
    friction_deg: float            # 내부마찰각 φ
    repose_deg: float              # 안식각
    swell: float                   # 토량환산계수 L (흐트러진 / 자연)
    wall_friction_deg: float = I.REAL_SOIL_WALL_FRICTION_DEG   # 흙–강판 δ
    name: str = ""

    @staticmethod
    def from_name(name: str = "default") -> "SoilParams":
        key = (name or "default").lower()
        if key not in I.REAL_SOIL_MATERIALS:
            raise ValueError(f"unknown soil {name!r}; choose one of {tuple(I.REAL_SOIL_MATERIALS)}")
        return SoilParams(name=key, **I.REAL_SOIL_MATERIALS[key])

    @property
    def loose_density(self) -> float:
        return self.density / self.swell

    @property
    def stand_height(self) -> float:
        """자립고 Hc = 4c/γ · tan(45° + φ/2) (Rankine/Terzaghi 연직 굴착 한계 높이). 원지반 벽이 이보다 낮으면 연직으로 선다."""
        return 4 * self.cohesion_pa / (self.density * G) * np.tan(np.radians(45.0 + self.friction_deg / 2))


def fee_blade_force(depth: float, width: float, rake_rad: float, p: SoilParams, surcharge_pa: float = 0.0,
                    n_beta: int = 161) -> tuple[float, float]:
    """McKyes 2 차원 쐐기: 깊이 d·폭 w·경사 ρ(수평에서 잰 날 면 각, 90° = 연직)의 날을 수평으로 밀 때 날이 흙에 주는 힘 P (N)
    와 그때의 파괴면 각 β (rad). P 는 날 법선에서 δ 기운 방향 = (진행 방향 sin(ρ+δ), 위 cos(ρ+δ)).

    쐐기(날 면 · 파괴면 · 지표면 삼각형)의 힘 평형을 β 마다 풀고 P 가 가장 작은 β 를 고른다:
      무게 W = γ w d² (cot ρ + cot β) / 2, 파괴면 점착 C = c w d / sin β, 덧하중 Q = q w d (cot ρ + cot β),
      파괴면 반력 R(법선에서 φ), 날 반력 P(법선에서 δ).  흙–강판 부착력은 0 으로 둔다.
    """
    d = float(depth)
    if d <= 0.0 or width <= 0.0:
        return 0.0, float("nan")
    rho = float(rake_rad)
    phi, delta = np.radians(p.friction_deg), np.radians(p.wall_friction_deg)
    gamma = p.density * G
    beta = np.radians(np.linspace(1.0, 89.0, n_beta))
    span = 1.0 / np.tan(rho) + 1.0 / np.tan(beta)                 # (cot ρ + cot β) — 쐐기 윗변 / d
    W = 0.5 * gamma * width * d * d * span
    Q = surcharge_pa * width * d * span
    C = p.cohesion_pa * width * d / np.sin(beta)
    # 평형: P (sin(ρ+δ), cos(ρ+δ)) + R (−sin(β+φ), cos(β+φ)) + C (−cos β, −sin β) + (0, −W − Q) = 0
    kx, kz = C * np.cos(beta), C * np.sin(beta) + W + Q
    det = np.sin(rho + delta + beta + phi)
    P = (kx * np.cos(beta + phi) + kz * np.sin(beta + phi)) / det
    R = (np.sin(rho + delta) * kz - np.cos(rho + delta) * kx) / det
    ok = (span > 0) & (det > 1e-6) & (R >= 0) & (P >= 0)
    if not ok.any():
        return 0.0, float("nan")
    k = int(np.argmin(np.where(ok, P, np.inf)))
    return float(P[k]), float(beta[k])


def rankine_passive(depth: float, width: float, p: SoilParams) -> float:
    """매끈한 연직 벽의 Rankine 수동토압 합력 (검산용): w (γ d² Kp / 2 + 2 c d √Kp), Kp = tan²(45° + φ/2)."""
    kp = np.tan(np.radians(45.0 + p.friction_deg / 2)) ** 2
    return width * (0.5 * p.density * G * depth ** 2 * kp + 2 * p.cohesion_pa * depth * np.sqrt(kp))


# ─────────────────────────────────────────────────────────────────────
#  높이맵
# ─────────────────────────────────────────────────────────────────────
_NB = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


@dataclass
class HeightField:
    """h: 표면 높이 [nx, ny], floor: 파낼 수 없는 층 높이, loose: 표면의 흐트러진 흙 두께(다시 깎아도 안 부푼다)."""
    x0: float
    y0: float
    res: float
    h: np.ndarray
    floor: np.ndarray
    loose: np.ndarray = None
    dirty: list | None = None          # 안식각 완화가 필요한 창 [i0, i1, j0, j1] (None = 안정)
    version: int = 0                   # 표면이 바뀔 때마다 +1 (메시 다시 쓰기 판단)

    def __post_init__(self):
        if self.loose is None:
            self.loose = np.zeros_like(self.h)

    @staticmethod
    def flat(extent=I.REAL_SOIL_EXTENT_M, res: float = I.REAL_SOIL_RES_M, z: float = 0.0, floor: float = 0.0):
        (xa, xb), (ya, yb) = extent
        nx, ny = int(round((xb - xa) / res)), int(round((yb - ya) / res))
        return HeightField(xa, ya, res, np.full((nx, ny), z, float), np.full((nx, ny), floor, float))

    def copy(self) -> "HeightField":
        return HeightField(self.x0, self.y0, self.res, self.h.copy(), self.floor.copy(), self.loose.copy(),
                           None if self.dirty is None else list(self.dirty), self.version)

    @property
    def shape(self):
        return self.h.shape

    @property
    def cell_area(self) -> float:
        return self.res * self.res

    def xs(self):
        return self.x0 + (np.arange(self.shape[0]) + 0.5) * self.res

    def ys(self):
        return self.y0 + (np.arange(self.shape[1]) + 0.5) * self.res

    def centers(self):
        X, Y = np.meshgrid(self.xs(), self.ys(), indexing="ij")
        return X, Y

    def volume(self, ref: float | np.ndarray = 0.0) -> float:
        """기준면 위 흙 부피 (기준면 아래 구덩이는 음수)."""
        return float(((self.h - ref) * self.cell_area).sum())

    def index(self, x, y):
        return (np.floor((np.asarray(x) - self.x0) / self.res).astype(int),
                np.floor((np.asarray(y) - self.y0) / self.res).astype(int))

    def height_at(self, x, y) -> np.ndarray:
        i, j = self.index(x, y)
        i, j = np.clip(i, 0, self.shape[0] - 1), np.clip(j, 0, self.shape[1] - 1)
        return self.h[i, j]

    def mark_dirty(self, i0, i1, j0, j1, pad: int = 2, bump: bool = True):
        nx, ny = self.shape
        box = [max(0, i0 - pad), min(nx, i1 + pad), max(0, j0 - pad), min(ny, j1 + pad)]
        if self.dirty is None:
            self.dirty = box
        else:
            d = self.dirty
            self.dirty = [min(d[0], box[0]), max(d[1], box[1]), min(d[2], box[2]), max(d[3], box[3])]
        if bump:
            self.version += 1

    def max_slope(self) -> float:
        """이웃 8 칸과의 경사 최대 (tan) — 바닥에 막혀 생긴 경사는 뺀다 (검사용)."""
        h, fl = self.h, self.floor
        out = 0.0
        for di, dj in _NB:
            dist = self.res * np.hypot(di, dj)
            a = h[max(di, 0):h.shape[0] + min(di, 0), max(dj, 0):h.shape[1] + min(dj, 0)]
            b = h[max(-di, 0):h.shape[0] + min(-di, 0), max(-dj, 0):h.shape[1] + min(-dj, 0)]
            fa = fl[max(di, 0):h.shape[0] + min(di, 0), max(dj, 0):h.shape[1] + min(dj, 0)]
            movable = a - fa > 1e-9                      # 높은 쪽에 흘러내릴 흙이 있어야 경사로 센다
            s = np.where(movable, (a - b) / dist, 0.0)
            out = max(out, float(s.max()))
        return out


def relax(f: HeightField, tan_repose: float, iters: int = 1, cap: np.ndarray | None = None,
          window: list | None = None, stand_height: float = 0.0) -> float:
    """안식각 완화(열 침식식). 경사 > tan_repose 인 이웃 쌍에서 넘친 높이의 절반을 낮은 쪽으로 옮긴다(넘친 이웃들에 넘친
    만큼 비례 배분). 내보내는 양 ≤ h − floor, 받는 칸은 cap(버킷 아랫면) 을 넘지 않게 줄인다(부피 보존). 흐트러진 흙부터
    내보내고 옮겨 간 흙은 흐트러진 흙이 된다. window = [i0, i1, j0, j1] (None = f.dirty, 그것도 없으면 아무것도 안 한다).
    원지반(흐트러지지 않은 흙)은 이웃보다 안식각 경사 + stand_height(자립고) 넘게 높을 때만 무너진다 — 그 아래 벽은 선다.
    흐트러진 흙(loose)은 늘 안식각으로 흘러내린다.
    반환: 옮긴 부피 m³. 아무것도 안 옮기면 f.dirty = None."""
    win = f.dirty if window is None else window
    if win is None:
        return 0.0
    nx, ny = f.shape
    moved_total = 0.0
    for _ in range(iters):
        i0, i1, j0, j1 = max(0, win[0] - 1), min(nx, win[1] + 1), max(0, win[2] - 1), min(ny, win[3] + 1)
        h = f.h[i0:i1, j0:j1]
        fl = f.floor[i0:i1, j0:j1]
        lo = f.loose[i0:i1, j0:j1]
        cp = None if cap is None else cap[i0:i1, j0:j1]
        H = np.pad(h, 1, constant_values=np.inf)           # 창 밖으로는 안 보낸다 (edge 패딩은 대각선으로 샜다)
        ex = []
        collapse = np.zeros(h.shape, bool)                  # 원지반 벽이 자립고를 넘었다
        for di, dj in _NB:
            dist = f.res * np.hypot(di, dj)
            hn = H[1 + di:1 + di + h.shape[0], 1 + dj:1 + dj + h.shape[1]]
            e = h - hn - tan_repose * dist
            ex.append(np.maximum(e, 0.0))
            collapse |= e - lo > stand_height
        ex = np.stack(ex)                                   # [8, a, b] 넘친 높이
        tot = ex.sum(0)
        movable = np.where(collapse, h - fl, np.minimum(lo, h - fl))
        out = np.minimum(0.5 * ex.max(0), np.maximum(movable, 0.0))   # 내보낼 높이
        share = np.where(tot > 0, ex / np.where(tot > 0, tot, 1.0), 0.0)
        flux = share * out                                  # [8] 이웃 k 로 보내는 높이
        if cp is not None:
            inflow = np.zeros_like(h)
            for k, (di, dj) in enumerate(_NB):
                _shift_add(inflow, flux[k], di, dj)
            room = np.maximum(cp - h, 0.0)
            scale = np.where(inflow > room, room / np.where(inflow > 0, inflow, 1.0), 1.0)
            for k, (di, dj) in enumerate(_NB):
                flux[k] *= _shift_get(scale, di, dj)        # 받는 칸의 축소율
        sent = flux.sum(0)
        inflow = np.zeros_like(h)
        for k, (di, dj) in enumerate(_NB):
            _shift_add(inflow, flux[k], di, dj)
        if sent.max(initial=0.0) < 1e-7:
            f.dirty = None if window is None else f.dirty
            return moved_total
        from_loose = np.minimum(sent, lo)
        lo -= from_loose
        lo += inflow
        h += inflow - sent
        moved_total += float(sent.sum()) * f.cell_area
        active = np.argwhere((sent > 1e-7) | (inflow > 1e-7))      # 받은 칸도 — 다음엔 그 칸이 창 밖으로 흘릴 수 있다
        a0, b0 = active.min(0)
        a1, b1 = active.max(0) + 1
        win = [i0 + a0 - 1, i0 + a1 + 1, j0 + b0 - 1, j0 + b1 + 1]
        f.version += 1
    if window is None:
        f.dirty = [max(0, win[0]), min(nx, win[1]), max(0, win[2]), min(ny, win[3])]
    return moved_total


def _shift_add(dst, src, di, dj):
    """dst[i+di, j+dj] += src[i, j] (경계 밖은 버림)."""
    a, b = src.shape
    dst[max(di, 0):a + min(di, 0), max(dj, 0):b + min(dj, 0)] += src[max(-di, 0):a + min(-di, 0),
                                                                     max(-dj, 0):b + min(-dj, 0)]


def _shift_get(arr, di, dj):
    """out[i, j] = arr[i+di, j+dj] (경계 밖은 1)."""
    out = np.ones_like(arr)
    a, b = arr.shape
    out[max(-di, 0):a + min(-di, 0), max(-dj, 0):b + min(-dj, 0)] = arr[max(di, 0):a + min(di, 0),
                                                                         max(dj, 0):b + min(dj, 0)]
    return out


# ─────────────────────────────────────────────────────────────────────
#  작업장 (절토 · 터파기)
# ─────────────────────────────────────────────────────────────────────
@dataclass
class Site:
    kind: str                                   # "cut" | "trench"
    field: HeightField
    rigid_floor_z: float                        # PhysX 바닥 상자 윗면 (파낼 수 없는 층)
    pad: tuple | None = None                    # ((x0, x1), (y0, y1)) 굴착기 밑 단단한 바닥 (윗면 z = 0)
    target: tuple | None = None                 # ((x0, x1), (y0, y1), depth) 터파기 목표
    box: "DumpBox | None" = None                # 흙을 쏟는 덤프 상자 (터파기)
    h0: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        if self.h0 is None:
            self.h0 = self.field.h.copy()

    @property
    def blocked(self) -> np.ndarray:
        """높이맵에서 흙이 들어갈 수 없는 칸 (덤프 상자 바닥·벽 자리) [nx, ny] bool."""
        if self.box is None:
            return np.zeros(self.field.shape, bool)
        return self.box.footprint_mask(self.field)

    def reset(self):
        self.field.h[:] = self.h0
        self.field.loose[:] = 0.0
        self.field.dirty = None
        self.field.version += 1
        if self.box is not None:
            self.box.reset()

    def _mask(self, xr, yr):
        X, Y = self.field.centers()
        return (X >= xr[0]) & (X < xr[1]) & (Y >= yr[0]) & (Y < yr[1])

    def progress(self) -> dict:
        """판정 지표. 터파기: 목표 안 평균 깊이·목표 깊이까지 파낸 부피 비율(done ≤ 1)·바닥 고르기(표준편차)·목표보다
        깊게 판 부피(overdig_target_m3)·범위 밖을 판 부피. 절토: 지반(z = 0) 위 남은 더미 부피·지반 아래로 판 부피
        (below_grade_m3, 목표면 z 0 보다 깊게 = 과굴착)."""
        f = self.field
        if self.kind == "trench":
            (xr, yr, depth) = self.target
            m = self._mask(xr, yr)
            dig = np.clip(-f.h[m], 0.0, None)
            vol = float(np.minimum(dig, depth).sum() * f.cell_area)
            target_vol = float(m.sum() * f.cell_area * depth)
            outside = (~m) & (f.floor < -1e-9)
            return dict(mean_depth_m=float(dig.mean()), min_depth_m=float(dig.min()), max_depth_m=float(dig.max()),
                        floor_std_m=float(dig.std()), dug_m3=vol, target_m3=target_vol, done=vol / target_vol,
                        overdig_target_m3=float(np.clip(dig - depth, 0.0, None).sum() * f.cell_area),
                        overdig_outside_m3=float(np.clip(-f.h[outside], 0, None).sum() * f.cell_area),
                        **self._box_progress())
        above = np.clip(f.h - 0.0, 0.0, None)
        v0 = float(np.clip(self.h0, 0.0, None).sum() * f.cell_area)
        return dict(pile_m3=float(above.sum() * f.cell_area), pile0_m3=v0,
                    pile_max_h_m=float(f.h.max()),
                    below_grade_m3=float(np.clip(-f.h, 0.0, None).sum() * f.cell_area), **self._box_progress())

    def _box_progress(self) -> dict:
        b = self.box
        if b is None:
            return {}
        return dict(box_m3=b.volume(), box_capacity_m3=b.capacity, box_overflow_m3=b.overflow_m3,
                    trucks=b.trucks, shipped_m3=b.shipped_m3)


class DumpBox:
    """흙을 쏟는 덤프 상자 — 덤프트럭 적재함 모양의 위가 열린 직사각형 상자(트럭은 없다), 지면 위 고정.

    **상자 좌표**(u = 긴 변, v = 폭, 원점 = 상자 가운데): world 에서 yaw 만큼 돈다. 11-21 부터 긴 변이 선회축에서 뻗는
    반경 방향(방위 = yaw) — 선회해 쏟는 팔 방향과 일직선(트럭이 굴착기 쪽으로 후진해 선 자세: 뒷문 = 굴착기 쪽 −u, 높은 앞 벽·
    차양 = 먼 쪽 +u). self.x · self.y · outer 는 **상자 좌표** 범위, world 점은 to_local / to_world 로 바꾼다.

    상자 안 흙은 자기 높이맵(상자 좌표 안치수, 1 cm 칸 — 벽 = 칸 경계라 돌아가 있어도 정확히 막힌다)에 쌓인다: 버킷이 상자
    안쪽 위에서 쏟으면 여기로(_deposit 과 같은 원·한 step 상한), 안식각 완화는 상자 칸 안에서만(벽 = 창 경계). 벽에 붙은 칸이
    그 벽 위끝보다 높아지면 넘친 만큼 벽 너머 바깥 흙(본 높이맵)으로 떨어진다(overflow) — 가운데는 벽보다 높게 수북이 쌓일 수
    있다(적재함의 고봉). 본 높이맵에서 칸 중심이 상자 바깥 테두리 안인 칸은 막는다(Site.blocked: 단단한 바닥 + 안식각 완화·
    밀린 흙·쏟은 흙이 못 들어간다 — 돌아간 상자면 계단 모양이지만 상자 안 흙과는 따로라 새지 않는다).
    버킷은 상자 안 흙을 깎지 못한다(쏟기 전용) — 상자 벽·바닥은 PhysX 콜라이더라 부딪힌다."""

    SIDES = ("back", "front", "right", "left")      # −u(뒷문), +u(앞 = 높은 벽), −v, +v

    def __init__(self, x, y, floor_z: float, rim_z: float, wall: float, front_extra_h: float = 0.0,
                 canopy: float = 0.0, res: float = I.REAL_SOIL_RES_M, origin=(0.0, 0.0), yaw: float = 0.0):
        self.x, self.y = (float(x[0]), float(x[1])), (float(y[0]), float(y[1]))
        self.origin = np.array([float(origin[0]), float(origin[1])])
        self.yaw = float(yaw)
        self._c, self._s = float(np.cos(self.yaw)), float(np.sin(self.yaw))
        self.floor_z, self.rim_z, self.wall = float(floor_z), float(rim_z), float(wall)
        self.front_extra_h, self.canopy = float(front_extra_h), float(canopy)
        nx = int(round((self.x[1] - self.x[0]) / res))
        ny = int(round((self.y[1] - self.y[0]) / res))
        self.field = HeightField(self.x[0], self.y[0], res, np.full((nx, ny), self.floor_z),
                                 np.full((nx, ny), self.floor_z))
        self.overflow_m3 = 0.0
        self.trucks = 0                                   # 실어 보낸 트럭 수 (swap)
        self.shipped_m3 = 0.0                             # 실어 보낸 흙 (흐트러진 부피)

    @staticmethod
    def real(c: dict = I.REAL_DUMP_BOX, res: float = I.REAL_SOIL_RES_M) -> "DumpBox":
        """I.REAL_DUMP_BOX: 방위·반경의 점이 가운데, 긴 변(u)은 그 방위(반경 방향, 앞 = 바깥), 안치수 길이 × 폭, 바닥판 위 높이."""
        a = np.radians(c["azimuth_deg"])
        hl, hw = c["inner_len"] / 2, c["inner_w"] / 2
        return DumpBox((-hl, hl), (-hw, hw), floor_z=c["floor_t"], rim_z=c["floor_t"] + c["inner_h"],
                       wall=c["wall"], front_extra_h=c["front_extra_h"], canopy=c["canopy"], res=res,
                       origin=(c["radius"] * np.cos(a), c["radius"] * np.sin(a)),
                       yaw=np.radians(c["azimuth_deg"] + c["yaw_offset_deg"]))

    # ── 좌표 ──
    def to_local(self, x, y):
        """world (x, y) → 상자 (u, v)."""
        dx, dy = np.asarray(x, float) - self.origin[0], np.asarray(y, float) - self.origin[1]
        return self._c * dx + self._s * dy, -self._s * dx + self._c * dy

    def to_world(self, u, v):
        """상자 (u, v) → world (x, y)."""
        u, v = np.asarray(u, float), np.asarray(v, float)
        return self.origin[0] + self._c * u - self._s * v, self.origin[1] + self._s * u + self._c * v

    @property
    def axis(self) -> np.ndarray:
        """긴 변(+u = 앞) world 방향."""
        return np.array([self._c, self._s])

    def reset(self):
        f = self.field
        f.h[:] = self.floor_z
        f.loose[:] = 0.0
        f.dirty = None
        f.version += 1
        self.overflow_m3 = 0.0
        self.trucks = 0
        self.shipped_m3 = 0.0

    def swap(self) -> float:
        """트럭 교대: 실린 흙을 싣고 떠나고 빈 적재함이 같은 자리에 선다. 반환: 실어 보낸 부피 m³ (비었으면 0, 안 센다)."""
        v = self.volume()
        if v <= 1e-9:
            return 0.0
        f = self.field
        f.h[:] = self.floor_z
        f.loose[:] = 0.0
        f.dirty = None
        f.version += 1
        self.trucks += 1
        self.shipped_m3 += v
        return v

    @property
    def center(self) -> np.ndarray:
        """안쪽 가운데 world (x, y)."""
        return np.array(self.to_world(sum(self.x) / 2, sum(self.y) / 2), float)

    @property
    def outer(self):
        """바깥 테두리 ((u0, u1), (v0, v1)) 상자 좌표 — 벽 포함."""
        w = self.wall
        return (self.x[0] - w, self.x[1] + w), (self.y[0] - w, self.y[1] + w)

    def outer_corners(self) -> np.ndarray:
        """바깥 테두리 네 모서리 world [4, 2] (반시계)."""
        (ua, ub), (va, vb) = self.outer
        u, v = np.array([ua, ub, ub, ua]), np.array([va, va, vb, vb])
        return np.stack(self.to_world(u, v), 1)

    @property
    def capacity(self) -> float:
        """벽 위끝(옆·뒤 벽)까지 평평하게 채운 부피 m³."""
        return (self.x[1] - self.x[0]) * (self.y[1] - self.y[0]) * (self.rim_z - self.floor_z)

    def rim(self, side: str) -> float:
        return self.rim_z + (self.front_extra_h if side == "front" else 0.0)

    def volume(self) -> float:
        """상자 안 흙 (흐트러진 부피 m³)."""
        return self.field.volume(ref=self.floor_z)

    def contains(self, x, y) -> bool:
        """world (x, y) 가 안치수 안."""
        u, v = self.to_local(x, y)
        return bool(self.x[0] <= u < self.x[1] and self.y[0] <= v < self.y[1])

    def outer_distance(self, x, y, margin: float = 0.0) -> np.ndarray:
        """world 점에서 바깥 테두리(+ margin)까지 수평 거리 (안이면 0)."""
        u, v = self.to_local(x, y)
        (ua, ub), (va, vb) = self.outer
        du = np.maximum(np.maximum(ua - margin - u, u - ub - margin), 0.0)
        dv = np.maximum(np.maximum(va - margin - v, v - vb - margin), 0.0)
        return np.hypot(du, dv)

    def footprint_mask(self, f: HeightField) -> np.ndarray:
        """본 높이맵 f 에서 상자(바닥·벽)가 덮는 칸 — 칸 중심이 바깥 테두리 안."""
        U, V = self.to_local(*f.centers())
        (ua, ub), (va, vb) = self.outer
        return (U > ua) & (U < ub) & (V > va) & (V < vb)

    def disk_max(self, x, y, r) -> float:
        f = self.field
        u, v = self.to_local(x, y)
        U, V = f.centers()
        m = np.hypot(U - u, V - v) <= r
        return float(f.h[m].max()) if m.any() else -np.inf

    def deposit(self, x, y, vol) -> float:
        """world (x, y) 둘레 원(REAL_SOIL_SPILL_R_M, 상자 칸 안만)에 흐트러진 흙을 쌓는다 — BucketSoil._deposit 과 같은 규칙
        (한 step 한 칸 REAL_SOIL_SPILL_MAX_RISE_M 상한). 쌓은 부피를 돌려준다."""
        f = self.field
        r = I.REAL_SOIL_SPILL_R_M
        u, v = self.to_local(x, y)
        U, V = f.centers()
        w = np.clip(1.0 - np.hypot(U - u, V - v) / r, 0.0, None)
        if w.sum() <= 0:                                  # 원이 칸 중심을 하나도 못 덮으면 가장 가까운 칸
            i, j = np.unravel_index(np.argmin(np.hypot(U - u, V - v)), U.shape)
            w[i, j] = 1.0
        vol = min(vol, I.REAL_SOIL_SPILL_MAX_RISE_M * f.cell_area * w.sum() / w.max())
        dh = vol / f.cell_area * w / w.sum()
        f.h += dh
        f.loose += dh
        f.mark_dirty(0, f.shape[0], 0, f.shape[1])
        return vol

    def relax(self, tan_repose: float, iters: int = I.REAL_SOIL_RELAX_ITERS) -> list:
        """상자 안 안식각 완화(창 = 상자 칸, 벽 밖으로는 안 흐른다) 뒤 벽 위끝을 넘은 가장자리 칸의 흙을 벽 너머로.
        반환: [(x, y, 부피), ...] world — 벽 바깥 면에서 한 칸 떨어진 점(본 높이맵이 받는다; 돌아간 상자의 계단 모양 막힌
        칸도 칸 중심이 테두리에서 res/√2 안이라 한 칸 떨어지면 늘 막히지 않은 칸)."""
        f = self.field
        relax(f, tan_repose, iters, stand_height=0.0)
        out = []
        res = f.res
        xs, ys = f.xs(), f.ys()
        off = self.wall + res
        for side, sl, pts in (
                ("back", (0, slice(None)), lambda: np.c_[np.full(len(ys), self.x[0] - off), ys]),
                ("front", (-1, slice(None)), lambda: np.c_[np.full(len(ys), self.x[1] + off), ys]),
                ("right", (slice(None), 0), lambda: np.c_[xs, np.full(len(xs), self.y[0] - off)]),
                ("left", (slice(None), -1), lambda: np.c_[xs, np.full(len(xs), self.y[1] + off)])):
            h = f.h[sl]
            ex = np.maximum(h - self.rim(side), 0.0)
            if ex.max(initial=0.0) <= 1e-9:
                continue
            h -= ex                                       # 넘친 흙은 흐트러진 흙
            lo = f.loose[sl]
            lo -= np.minimum(ex, lo)
            P = pts()
            Wx, Wy = self.to_world(P[:, 0], P[:, 1])
            for k in np.flatnonzero(ex > 1e-9):
                out.append((float(Wx[k]), float(Wy[k]), float(ex[k] * f.cell_area)))
            f.version += 1
            f.mark_dirty(0, f.shape[0], 0, f.shape[1], bump=False)
        self.overflow_m3 += sum(v for _, _, v in out)
        return out


def _dig_ground(extent, res):
    """작업장 공통 땅(REAL_SITE_GROUND): 평지 z = 0, depth 까지 흙(그 아래 단단), 굴착기 밑 pad·덤프 상자 밑은 단단."""
    g = I.REAL_SITE_GROUND
    f = HeightField.flat(extent, res, 0.0, -g["depth"])
    X, Y = f.centers()
    pad = (tuple(g["pad_x"]), (-g["pad_half_width"], g["pad_half_width"]))
    on_pad = (X >= pad[0][0]) & (X < pad[0][1]) & (Y >= pad[1][0]) & (Y < pad[1][1])
    f.floor[on_pad] = 0.0
    box = DumpBox.real(res=res)
    f.floor[box.footprint_mask(f)] = 0.0                        # 상자 밑은 못 판다 (상자가 지면 위에 놓여 있다)
    return f, pad, box


def make_site(kind: str, extent=I.REAL_SOIL_EXTENT_M, res: float = I.REAL_SOIL_RES_M) -> Site:
    """두 작업장 모두 땅 = REAL_SITE_GROUND(z 0 아래 depth 까지 흙, 굴착기 밑 pad·상자 밑 단단, 11-25).
    절토(cut): 그 위 굴착기 앞에 흙 더미(REAL_CUT_SITE), 목표면 = 원지반 z 0.
    터파기(trench): 평지, 목표 범위(REAL_TRENCH_SITE)를 target_depth 까지."""
    if kind == "cut":
        c = I.REAL_CUT_SITE
        f, pad, box = _dig_ground(extent, res)
        X, Y = f.centers()
        run = c["height"] / np.tan(np.radians(c["slope_deg"]))
        x_crest = c["toe_x"] + run
        # 위: 둥근 직사각형 (x_crest ~ x_crest + top_len, |y| ≤ 반폭, 모서리 반경 = 반폭) 까지의 거리 → 경사
        hw = c["top_half_width"]
        cx0, cx1 = x_crest + hw, x_crest + c["top_len"] - hw
        cx1 = max(cx0, cx1)
        dx = np.clip(X, cx0, cx1)
        dist = np.hypot(X - dx, Y) - hw                         # 위 가장자리에서 밖으로 잰 거리 (안은 음수)
        pile = np.clip(c["height"] - np.tan(np.radians(c["slope_deg"])) * np.maximum(dist, 0.0), 0.0, c["height"])
        # 덤프 상자(왼쪽 45°, 긴 변 반경 방향): 더미 발치 가장자리가 상자 자리에 걸치면 상자 테두리에서 같은 경사로 걷어낸다
        #   (더미가 상자를 둘러싸 서지 않게 — 상자 둘레도 32° 라 처음부터 안정)
        f.h[:] = np.minimum(pile, np.tan(np.radians(c["slope_deg"])) * box.outer_distance(X, Y))
        return Site("cut", f, rigid_floor_z=-I.REAL_SITE_GROUND["depth"], pad=pad, box=box)
    if kind == "trench":
        c = I.REAL_TRENCH_SITE
        f, pad, box = _dig_ground(extent, res)
        target = (tuple(c["target_x"]), (-c["target_half_width"], c["target_half_width"]), c["target_depth"])
        return Site("trench", f, rigid_floor_z=-I.REAL_SITE_GROUND["depth"], pad=pad, target=target, box=box)
    raise ValueError(f"unknown site {kind!r}; choose 'cut' or 'trench'")


def load_heightmap_site(path) -> Site:
    """Load a numeric terrain NPZ in machine/world coordinates (no robot changes).

    Required: height_m[nx,ny], x0_m, y0_m, resolution_m, floor_z_m.
    Unlike recorder captures, terrain artifacts never need pickle support.
    """
    with np.load(path, allow_pickle=False) as data:
        h = np.array(data["height_m"], dtype=float, copy=True)
        x0, y0, res, floor = (float(data[k]) for k in
                             ("x0_m", "y0_m", "resolution_m", "floor_z_m"))
    if h.ndim != 2 or min(h.shape) < 2 or not np.isfinite(h).all():
        raise ValueError("height_m must be a finite 2D grid with at least 2 cells per axis")
    if not np.isfinite([x0, y0, res, floor]).all() or res <= 0:
        raise ValueError("terrain coordinates/floor must be finite and resolution positive")
    if np.any(h < floor):
        raise ValueError("terrain surface is below its rigid floor")
    f = HeightField(x0, y0, res, h, np.full_like(h, floor))
    return Site("heightmap", f, rigid_floor_z=floor)


# ─────────────────────────────────────────────────────────────────────
#  버킷 형상 (버킷 링크 좌표 x 날끝 쪽 · z 등 쪽)
# ─────────────────────────────────────────────────────────────────────
def bucket_polygon() -> np.ndarray:
    """깎기에 쓰는 버킷 옆모습 (x, z): 날끝 + 등 외곽(날 밑 → 힌지 → 윗날) + 입 테두리. real_shape.bucket_side_profile 과 같은 선."""
    back = np.asarray(I.REAL_BUCKET_BACK, float)
    mouth = np.asarray(I.REAL_BUCKET_MOUTH, float)
    return np.vstack([[I.REAL_TIP_LEN_M, 0.0], back, mouth[1:-1]])


def _polygon_area_centroid(P):
    x, z = P[:, 0], P[:, 1]
    x1, z1 = np.roll(x, -1), np.roll(z, -1)
    cr = x * z1 - x1 * z
    a = cr.sum() / 2
    return abs(a), np.array([((x + x1) * cr).sum(), ((z + z1) * cr).sum()]) / (6 * a)


@dataclass(frozen=True)
class BucketGeom:
    poly: np.ndarray            # (n, 2) 링크 좌표 (x, z)
    width: float                # 깎는 폭
    capacity: float             # 평적 용량 m³ (흐트러진 흙, 입 = 두 입 가장자리를 잇는 면까지)
    load_center: np.ndarray     # (x, z) 담긴 흙 무게중심
    blade_dir: np.ndarray       # (x, z) 날끝에서 버킷 안쪽 바닥판을 따라가는 방향 (날 면)
    mouth_normal: np.ndarray    # (x, z) 입이 열린 쪽 (바깥) 법선
    lip: np.ndarray             # (2, 2) 입 가장자리 두 점 (날 밑, 윗날)
    inner_width: float = 0.0    # 안쪽 폭 (입 직사각형의 짧은 변)

    @property
    def mouth_len(self) -> float:
        """입 직사각형의 긴 변 = 두 입 가장자리 사이 (옆모습)."""
        return float(np.linalg.norm(self.lip[1] - self.lip[0]))

    def heap_volume(self, tan_repose: float) -> float:
        """고봉(산적) 더미 부피: 입 직사각형(mouth_len × inner_width) 위에 경사 tan_repose 로 쌓은 모임지붕
        V = tan · b²(3a − b)/12 (a ≥ b). ISO 7451 · SAE J296 산적 용량은 경사 1:1(= tan 1) 로 정한다 — 여기선 흙의
        안식각을 쓴다(건조 33° 는 덜, 축축 45° 는 1:1 과 같다)."""
        a, w = self.mouth_len, self.inner_width
        a, w = max(a, w), min(a, w)
        return float(tan_repose * w * w * (3 * a - w) / 12)

    @staticmethod
    def real() -> "BucketGeom":
        poly = bucket_polygon()
        area, cen = _polygon_area_centroid(poly)
        inner_w = I.REAL_BUCKET_WIDTH_M - 2 * I.REAL_BUCKET_PLATE_M
        tip = np.array([I.REAL_TIP_LEN_M, 0.0])
        back = np.asarray(I.REAL_BUCKET_BACK, float)
        blade = back[2] - tip
        e_base, upper = back[0], back[-1]
        chord = e_base - upper
        n = np.array([chord[1], -chord[0]]) / np.linalg.norm(chord)
        if np.dot(n, cen - upper) > 0:                  # 바깥(무게중심 반대)으로
            n = -n
        return BucketGeom(poly, I.REAL_BUCKET_WIDTH_M, area * inner_w, cen, blade / np.linalg.norm(blade), n,
                          np.array([e_base, upper]), inner_w)


def _to_world(R, p, xz):
    xz = np.atleast_2d(xz)
    return p + xz[:, :1] * R[:, 0] + xz[:, 1:2] * R[:, 2]


# ─────────────────────────────────────────────────────────────────────
#  버킷–흙 상호작용
# ─────────────────────────────────────────────────────────────────────
@dataclass
class SoilContact:
    """한 step 결과 (world). 버킷 링크에 거는 힘 두 개: 절삭 저항(cut_force @ cut_point), 담긴 흙 무게(load_force @ load_point)."""
    cut_force: np.ndarray
    cut_point: np.ndarray
    load_force: np.ndarray
    load_point: np.ndarray
    depth_m: float = 0.0
    rake_deg: float = float("nan")
    fee_n: float = 0.0
    taken_m3: float = 0.0          # 이번 step 에 버킷에 든 흙 (흐트러진 부피)
    pushed_m3: float = 0.0         # 버킷 앞으로 밀린 흙
    spilled_m3: float = 0.0        # 쏟은 흙
    clearance_m: float = float("inf")   # 버킷 아랫면 − 그 밑 흙 (≤ REAL_SOIL_CONTACT_TOL_M 면 접촉)

    def wrenches(self):
        return [(self.cut_point, self.cut_force), (self.load_point, self.load_force)]


class BucketSoil:
    """높이맵 하나와 버킷 하나. 매 물리 step `step(R, p, v_cmd, dt)` — R, p = 버킷 링크 world 자세(실측), v_cmd = 명령한
    날끝 속도 world (관절 목표의 FK 차분 — 실측 속도로 힘 방향을 정하면 힘 ↔ 속도 되먹임이 생긴다)."""

    def __init__(self, site: Site, params: SoilParams, bucket: BucketGeom | None = None):
        self.site, self.f = site, site.field
        self.p = params
        self.b = BucketGeom.real() if bucket is None else bucket
        self.load = 0.0                                  # 담긴 흙 (흐트러진 부피 m³)
        self.force = np.zeros(3)                         # 저역통과한 절삭 저항
        self.blocked = site.blocked                      # 덤프 상자 자리 — 흙이 못 들어간다
        self.cap0 = np.where(self.blocked, self.f.h, np.inf)   # 늘 있는 상한 (상자 자리 = 지금 높이 → 받을 자리 0)
        self.cap = self.cap0.copy()                      # + 버킷이 차지한 칸의 아랫면 (안식각 완화가 못 넘는다)
        self._cap_box = None
        self.totals = dict(cut_bank_m3=0.0, cut_loose_m3=0.0, swell_m3=0.0, taken_m3=0.0, pushed_m3=0.0,
                           spilled_m3=0.0, boxed_m3=0.0, box_overflow_m3=0.0)
        self.last = None
        self._prev_pose = None                           # 지난 step 버킷 자세 (실측 버킷 점 속도 → 소산 조건)
        self.v_point = np.zeros(3)
        self.acc = np.zeros(3)                           # 담긴 흙 무게중심의 가속도 (저역통과, world) — 겉보기 중력
        self._lc_prev = None                             # (지난 위치, 지난 속도)

    @property
    def heap_capacity(self) -> float:
        """고봉 부분 최대 부피 (입 위, 지금 흙의 안식각)."""
        return self.b.heap_volume(float(np.tan(np.radians(self.p.repose_deg))))

    @property
    def heaped_capacity(self) -> float:
        """산적 용량 = 평적 + 고봉 (11-25 사용자 "실제로는 흙이 버킷 위로도 쌓인다")."""
        return self.b.capacity + self.heap_capacity

    def _track_acc(self, lc, dt):
        """담긴 흙 무게중심 위치를 두 번 차분 → 1 차 저역통과(REAL_SOIL_ACC_TAU_S), 크기 상한 REAL_SOIL_ACC_MAX_G × g."""
        if self._lc_prev is None:
            self._lc_prev = (lc.copy(), None)
            return
        p0, v0 = self._lc_prev
        v = (lc - p0) / dt
        if v0 is not None:
            a = (v - v0) / dt
            n = float(np.linalg.norm(a))
            amax = I.REAL_SOIL_ACC_MAX_G * G
            if n > amax:
                a *= amax / n
            self.acc += (a - self.acc) * (dt / (I.REAL_SOIL_ACC_TAU_S + dt))
        self._lc_prev = (lc.copy(), v)

    def set_params(self, params: SoilParams):
        self.p = params
        self.f.dirty = [0, self.f.shape[0], 0, self.f.shape[1]]     # 안식각·자립고가 바뀌면 늘 전체를 다시 본다
        if self.site.box is not None:
            bf = self.site.box.field
            bf.dirty = [0, bf.shape[0], 0, bf.shape[1]]

    def reset(self):
        self.site.reset()
        self.load, self.force[:] = 0.0, 0.0
        self._prev_pose = None
        self.acc[:] = 0.0
        self._lc_prev = None
        self.cap[:] = self.cap0
        for k in self.totals:
            self.totals[k] = 0.0

    @property
    def load_mass(self) -> float:
        return self.load * self.p.loose_density

    def invariant(self) -> float:
        """부피 장부: 높이맵 + 버킷 + 덤프 상자(+ 실어 보낸 흙) − 부푼 양(Σ (L − 1) × 깎은 원지반) = 처음 높이맵 (부동소수 오차만큼만)."""
        b = self.site.box
        box = 0.0 if b is None else b.volume() + b.shipped_m3      # 실어 보낸 흙도 장부에 (트럭 교대)
        return self.f.volume() + self.load + box - self.totals["swell_m3"]

    # ── 기하: 버킷 옆모습을 팔 평면 (s, z) 로 ──
    def _section(self, R, p):
        ay = R[:, 1]
        ah = np.cross(ay, [0.0, 0.0, 1.0])
        n = np.linalg.norm(ah)
        ah = ah / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
        Pw = _to_world(R, p, self.b.poly)
        s = (Pw - p) @ ah
        return Pw, s, Pw[:, 2], ah, ay

    def _window(self, Pw, ay, margin):
        hw = self.b.width / 2
        pts = np.vstack([Pw + hw * ay, Pw - hw * ay])
        i0, j0 = self.f.index(pts[:, 0].min() - margin, pts[:, 1].min() - margin)
        i1, j1 = self.f.index(pts[:, 0].max() + margin, pts[:, 1].max() + margin)
        nx, ny = self.f.shape
        i0, i1, j0, j1 = max(0, int(i0)), min(nx, int(i1) + 1), max(0, int(j0)), min(ny, int(j1) + 1)
        return i0, i1, j0, j1

    @staticmethod
    def _envelope(s_poly, z_poly, s_cells):
        """세로선 s = s_cells 와 다각형 교점의 z 최소·최대 (교점 없으면 nan)."""
        s1, z1 = s_poly, z_poly
        s2, z2 = np.roll(s_poly, -1), np.roll(z_poly, -1)
        sc = s_cells[:, None]
        lo_s, hi_s = np.minimum(s1, s2), np.maximum(s1, s2)
        hit = (sc >= lo_s) & (sc < hi_s) & (hi_s - lo_s > 1e-12)
        t = (sc - s1) / np.where(np.abs(s2 - s1) > 1e-12, s2 - s1, 1.0)
        z = z1 + t * (z2 - z1)
        zlo = np.where(hit, z, np.inf).min(1)
        zhi = np.where(hit, z, -np.inf).max(1)
        none = ~hit.any(1)
        zlo[none], zhi[none] = np.nan, np.nan
        return zlo, zhi

    def _mouth_intake(self, R, p, dt: float, h_ref: float) -> float:
        """이번 step 입으로 들 수 있는 흙 부피 (m³). 입(두 입 가장자리 lip 사이 직사각형)을 입 선 위 5 점(각 1/5 길이)으로 나눠
        점마다 [잠겼나 × 날끝이 앞서는 비율 × 입 법선 방향 속도⁺] × 조각 넓이 × dt 를 더한다 (12-10 — 입 가운데 한 점 속도로
        재면 버킷 말기에서 날끝 쪽(빠른 쪽)이 담는 몫을 30 % 남짓 덜 셌다).
          잠김 = 점이 둘레 흙 높이 h_ref(절삭 깊이 기준면 — 버킷 앞·뒤 고리, 깎이지 않은 흙) 아래. 버킷 발자국 안은 이미
                 아랫면까지 깎여 있어 그 자리 높이론 못 잰다.
          속도 = 지난 step 과 이번 자세의 같은 버킷 점 차분 (레버 의도가 아니라 실제로 움직인 만큼). 단 **핀(버킷 링크 원점)이
                 아래로 가는 몫은 뺀다** — 붐·암으로 찍어 누르기로는 안 담긴다 (12-10 사용자 선택 B "꾹 누르면 흙이 들어온다":
                 날끝을 40° 숙여 누르는 관입으로 학습 정책이 흙의 45 % 를 담았다). 버킷 말기(핀 둘레 회전)는 그대로 — 말기
                 처음에 날끝이 아래·안쪽으로 깎아 드는 것은 담긴다.
          날끝 앞섬 = 그 점 속도 중 날끝 방향(−blade_dir) 성분 비율 — 흙은 날이 바닥판 방향으로 나아가며 깎은 조각이 바닥판을
                 타고 든다."""
        b = self.b
        if self._prev_pose is None or dt <= 0 or not np.isfinite(h_ref):
            return 0.0
        lip = np.asarray(b.lip, float)
        ts = np.linspace(0.0, 1.0, 5)[:, None]
        xz = (1 - ts) * lip[0] + ts * lip[1]
        loc = np.stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]], 1)
        pts = loc @ R.T + p
        imm = pts[:, 2] < h_ref
        if not imm.any():
            return 0.0
        Rp, pp = self._prev_pose
        v_pin = (p - pp) / dt
        v = (pts - (loc @ Rp.T + pp)) / dt - v_pin + np.array([v_pin[0], v_pin[1], max(float(v_pin[2]), 0.0)])
        n = b.mouth_normal[0] * R[:, 0] + b.mouth_normal[1] * R[:, 2]
        edge = -(b.blade_dir[0] * R[:, 0] + b.blade_dir[1] * R[:, 2])
        sp = np.linalg.norm(v, axis=1)
        lead = np.where(sp > 1e-9, np.maximum(v @ edge, 0.0) / np.maximum(sp, 1e-9), 0.0)
        flux = np.maximum(v @ n, 0.0) * lead * imm
        return float(b.mouth_len / len(loc) * b.inner_width * flux.sum() * dt)

    def step(self, R, p, v_cmd, dt: float) -> SoilContact:
        R, p, v = np.asarray(R, float), np.asarray(p, float), np.asarray(v_cmd, float)
        f, b = self.f, self.b
        Pw, s_poly, z_poly, ah, ay = self._section(R, p)
        ring = I.REAL_SOIL_RING_M
        i0, i1, j0, j1 = self._window(Pw, ay, max(ring, I.REAL_SOIL_PUSH_R_M) + 2 * f.res)
        # 지난 step 의 버킷 자리 해제 — 막혀 있던 흙이 바로 흐르게 그 자리를 완화 대상으로 (Astra 검토 5)
        if self._cap_box is not None:
            a0, a1, c0, c1 = self._cap_box
            self.cap[a0:a1, c0:c1] = self.cap0[a0:a1, c0:c1]
            f.mark_dirty(a0, a1, c0, c1, bump=False)
            self._cap_box = None
        load_center = _to_world(R, p, b.load_center)[0]
        self._track_acc(load_center, dt)
        load_force = np.array([0.0, 0.0, -self.load_mass * G])
        res = SoilContact(np.zeros(3), Pw[np.argmin(z_poly)].copy(), load_force, load_center)
        if i1 <= i0 or j1 <= j0:                         # 높이맵 밖 — 흙이 없으니 저항도 없다
            self.force[:] = 0.0
            self._spill(R, p, dt, res, carved=False)
            self._prev_pose = (R.copy(), p.copy())
            self.last = res
            return res
        X, Y = np.meshgrid(f.xs()[i0:i1], f.ys()[j0:j1], indexing="ij")
        rel = np.stack([X - p[0], Y - p[1]], -1)
        s_c = rel @ ah[:2]
        y_c = rel @ ay[:2]
        strip = np.abs(y_c) <= b.width / 2
        zlo = np.full(X.shape, np.nan)
        zhi = np.full(X.shape, np.nan)
        if strip.any():
            zl, zh = self._envelope(s_poly, z_poly, s_c[strip])
            zlo[strip], zhi[strip] = zl, zh
        inside = strip & np.isfinite(zlo)
        h = f.h[i0:i1, j0:j1]
        # ── 절삭 깊이 기준면: 버킷 앞·뒤(팔 방향) ring 안의 흙 높이, 움직이는 쪽에 무게 ──
        speed = float(np.linalg.norm(v))
        u = v / speed if speed > 1e-9 else np.zeros(3)
        u_plane = u - np.dot(u, ay) * ay
        fs = float(np.dot(u, ah))                         # 팔 방향 수평 성분 (+ = 앞, 굴착기에서 멀어짐)
        smin, smax = s_poly.min(), s_poly.max()
        front = strip & (s_c > smax) & (s_c <= smax + ring)
        back = strip & (s_c < smin) & (s_c >= smin - ring)
        k_low = int(np.argmin(z_poly))
        z_edge = float(z_poly[k_low])
        hs, ws = [], []
        for m, wgt in ((front, 1 + I.REAL_SOIL_AHEAD_WEIGHT * max(0.0, fs)),
                       (back, 1 + I.REAL_SOIL_AHEAD_WEIGHT * max(0.0, -fs))):
            if m.any():
                hs.append(float(h[m].mean()))
                ws.append(wgt)
        under = inside & (h > zlo)                        # 버킷이 흙에 묻힌 칸 (깎기 전)
        occ_now = inside                                  # 버킷 세로 띠 전체 — 밀린 흙·쏟은 흙을 여기 쌓지 않는다
        if under.any():                                   # 버킷 바로 밑 흙도 기준면 후보 (처음 닿을 때)
            hs.append(float(h[under].max()))
            ws.append(1.0)
        h_ref = float(np.average(hs, weights=ws)) if hs else -np.inf
        depth = float(np.clip(h_ref - z_edge, 0.0, I.REAL_SOIL_MAX_DEPTH_M)) if np.isfinite(h_ref) else 0.0
        res.depth_m = depth
        # ── 실측 작용점 속도 (최저 꼭짓점, 지난·이번 자세의 같은 버킷 점) ──
        v_pt = np.zeros(3)
        if self._prev_pose is not None and dt > 0:
            loc = np.array([b.poly[k_low][0], 0.0, b.poly[k_low][1]])
            Rp, pp = self._prev_pose
            v_pt = ((R @ loc + p) - (Rp @ loc + pp)) / dt
        self.v_point = v_pt
        intake = self._mouth_intake(R, p, dt, h_ref)       # 이번 step 입으로 들 수 있는 부피
        # ── 접촉: 버킷 아랫면과 그 밑 흙(깎기 전)의 틈. 틈이 있으면 주변 흙이 깊어도 힘이 없다 (Astra 검토 2: 빈 구덩이
        #    위 3 cm 에서 위로 72 N 이 걸렸다) ──
        clearance = float(np.min(zlo[inside] - h[inside])) if inside.any() else np.inf
        # 접촉 무게: 틈 ≤ tol 이면 1, tol + band 에서 0 (사이는 직선). 켜고 끄면 차체가 살짝 들릴 때마다 힘이 0 ↔ 최대로 뛰었다.
        tol, band = I.REAL_SOIL_CONTACT_TOL_M, I.REAL_SOIL_CONTACT_BAND_M
        contact_w = float(np.clip(1.0 - (clearance - tol) / band, 0.0, 1.0)) if np.isfinite(clearance) else 0.0
        in_contact = contact_w > 0.0
        res.clearance_m = clearance
        # ── 움직임 방향: 레버 의도(흙 반력으로 줄이기 전 유량). 레버가 안 미는데(또는 들어 올리는데) 접촉한 버킷이 흙 속으로
        #    떨어지면(차체가 내려앉을 때) 실측 속도로 받친다 (Astra 검토 2: 중립에서 떨어지면 저항 없이 깎였다) ──
        # 레버 중립일 때만: 레버가 날끝을 올리는 중(버킷 말기)에도 켜면 아래로 도는 뒤꿈치를 받쳐 ρ 110° 쐐기식이 위로 89 N
        # 을 걸어 차체가 5° 들렸다(11-20 사이클 v5).
        passive = in_contact and speed < 1e-3 and float(v_pt[2]) < -I.REAL_SOIL_PASSIVE_V_M_S
        if passive:                                       # 받침은 연직으로만 (실측 속도의 옆·앞뒤 잡음이 힘이 되지 않게)
            speed = float(-v_pt[2])
            u = np.array([0.0, 0.0, -1.0])
            u_plane = u - np.dot(u, ay) * ay
        F_new = np.zeros(3)
        sp = float(np.linalg.norm(u_plane))
        if in_contact and depth > 0 and sp > 1e-6:
            up = u_plane / sp
            # 흙 밖 법선 n̂: 팔 평면 안에서 진행 방향에 수직, 위(+z) 쪽. 연직으로 움직이면 날 면이 있는 쪽.
            t_pl = (b.blade_dir[0] * R[:, 0] + b.blade_dir[1] * R[:, 2])       # 바닥판 방향 world (팔 평면 안)
            nrm = np.cross(ay, up)
            if nrm[2] < -1e-6 or (abs(nrm[2]) <= 1e-6 and np.dot(nrm, t_pl) < 0):
                nrm = -nrm
            # 날 경사각 ρ: 쐐기식의 날은 날끝에서 뒤(−진행)·위(n̂)로 뻗는다 → 바닥판 방향 t = −cos ρ 진행 + sin ρ n̂.
            #   90° = 연직 날, 90° 넘으면 등(뒤판)으로 미는 쪽, 0° 근처·음수 = 판이 진행선을 따라 미끄러짐(→ 하한).
            #   (앞을 보는 판 면의 법선으로 정하면 판이 진행선과 나란할 때 면이 뒤집혀 175° 가 나왔다.)
            rho = float(np.arctan2(np.dot(nrm, t_pl), -np.dot(up, t_pl)))
            rho = float(np.clip(rho, *np.radians(I.REAL_SOIL_RAKE_CLIP_DEG)))
            if passive:
                rho = min(rho, np.pi / 2)                 # 받침은 연직 날(수동토압) 이하 — 뒤판으로 미는 110° 쐐기는 쓰지 않는다
            P, _ = fee_blade_force(depth, b.width, rho, self.p)
            dlt = np.radians(self.p.wall_friction_deg)
            lift = max(0.0, float(up[2]))                 # 들어 올리는 성분엔 저항 없음
            scale = (speed / (speed + I.REAL_SOIL_SPEED_EPS_M_S)) * (1.0 - lift) * sp
            # 방향은 굴착 저항 관례(Fedorov·Zelenin): 접선 F_t = 쐐기식의 진행 방향 성분 P sin(ρ+δ) 를 움직임 반대로,
            # 법선 F_n = ψ F_t 를 흙 밖으로. 쐐기식의 연직 성분(P cos(ρ+δ))을 그대로 쓰면 바닥판이 수평에 가까울 때
            # 날 면의 '위' 가 뒤집혀 F_n 이 F_t 의 2.4 배로 위를 향했다 → 19 kg 모형의 앞이 들리고 밀렸다(11-20 GUI).
            F_t = P * np.sin(rho + dlt) * scale
            F_new = -F_t * up + I.REAL_SOIL_NORMAL_RATIO * F_t * nrm
            res.rake_deg, res.fee_n = float(np.degrees(rho)), P
        # 옆으로(선회) 미는 성분: 옆판을 연직 날(ρ 90°)로, 폭 = 버킷 길이. 팔 평면 성분이 없어도 건다 (Astra 검토 6).
        #   선회를 실제로 명령할 때만(|옆 성분| > REAL_SOIL_LATERAL_MIN) — 옆판 계수가 커서, 차체가 기울며 생기는 측정 축
        #   어긋남(옆 성분 ≈ 0.05)에도 ±39 N 이 걸려 덜컹거렸다(11-20 누르기 v4).
        lat = float(np.dot(u, ay)) if not passive else 0.0
        if in_contact and depth > 0 and abs(lat) > I.REAL_SOIL_LATERAL_MIN:
            P_lat, _ = fee_blade_force(depth, float(s_poly.max() - s_poly.min()), np.pi / 2, self.p)
            F_new += -np.sign(lat) * P_lat * abs(lat) * (speed / (speed + I.REAL_SOIL_SPEED_EPS_M_S)) * ay
        if in_contact:
            self.force += I.REAL_SOIL_FORCE_ALPHA * (contact_w * F_new - self.force)
        else:
            self.force[:] = 0.0                            # 떨어지면 거른 힘도 지운다 (다시 닿을 때 묵은 힘이 튀지 않게)
        # 소산 조건: 흙 저항은 반력이라 버킷을 밀어낼 수 없다(양의 일 금지). 실측 작용점 속도 쪽 성분을 깎는다:
        #   F − w (F·v̂)⁺ v̂, w = min(1, |v| / v_ref) → |v| ≥ v_ref 면 일률 ≤ 0. 없으면 정지 토크에서도 깊이로 정한 힘이
        #   버킷을 계속 밀어 차체 앞을 띄우고(0.3 s 에 18°), 버킷이 빠지면 힘 0 → 떨어지며 박혀 흙 2 L 가 한 번에 솟는
        #   0.6 s 주기 들썩임이 났다(11-20 '꾹 누르면 흙이 팍 튄다'). 처음의 1/(1 + 분리 속도/v_ref) 는 양의 일을 줄이기만
        #   했다(Astra 검토 1).
        #   투영은 팔 평면 안 속도로만: 실측 속도의 옆 성분(선회 관절 미세 진동)을 따라 깎으면 옆 힘 ±30 N 이 0.1 s 마다
        #   부호를 바꿔 선회 토크가 한계에 닿았다(11-20 누르기 v6).
        F_app = self.force.copy()
        v_pl = v_pt - np.dot(v_pt, ay) * ay
        vn = float(np.linalg.norm(v_pl))
        if vn > 1e-9:
            vh = v_pl / vn
            pw = float(np.dot(F_app, vh))
            if pw > 0:
                F_app -= min(1.0, vn / I.REAL_SOIL_SEPARATE_V_M_S) * pw * vh
        # 옆(선회) 성분은 따로: 이미 있는 옆 힘이 실측 옆 속도와 같은 쪽이면 그 옆 힘만 줄인다(평면 힘으로 옆 힘을 만들지
        # 않는다). 없으면 선회를 되돌릴 때 옆 힘 −571 N 이 같은 쪽으로 움직이는 버킷에 34 W 를 넣었다(Astra 재검토 1).
        F_lat, v_lat = float(np.dot(F_app, ay)), float(np.dot(v_pt, ay))
        if F_lat * v_lat > 0:
            F_app -= min(1.0, abs(v_lat) / I.REAL_SOIL_SEPARATE_V_M_S) * F_lat * ay
        res.cut_force = F_app
        res.cut_point = Pw[k_low].copy()
        # ── 깎기 ──
        carved = False
        if under.any():
            floor = f.floor[i0:i1, j0:j1]
            loose = f.loose[i0:i1, j0:j1]
            new_h = np.maximum(np.where(under, zlo, h), floor)
            dh = np.where(under, h - new_h, 0.0)
            dh = np.maximum(dh, 0.0)
            if dh.max(initial=0.0) > 0:
                carved = True
                from_loose = np.minimum(dh, loose)
                from_bank = dh - from_loose
                loose -= from_loose
                h -= dh
                A = f.cell_area
                v_loose = float(from_loose.sum() * A)
                v_bank = float(from_bank.sum() * A)
                self.totals["cut_loose_m3"] += v_loose
                self.totals["cut_bank_m3"] += v_bank
                self.totals["swell_m3"] += v_bank * (self.p.swell - 1.0)
                vol = v_loose + v_bank * self.p.swell
                # 버킷 = 입만 열린 고체 (사용자 12-10): 깎인 흙 중 입을 지나 들어온 몫만 담고(_mouth_intake), 몸체(바닥·등·옆판)가
                # 지나간 흙은 밀린다. 예전엔 입이 움직임 쪽을 조금만 봐도(cos > 0.1) 옆모습 전체가 깎은 흙을 다 담아, 묻힌 버킷을
                # 옆으로 쓸면 순식간에 가득 찼다 — 학습 정책이 이 허점을 썼다.
                take = min(vol, intake, max(0.0, self.heaped_capacity - self.load))   # 고봉까지 (넘친 건 _spill)
                self.load += take
                push = vol - take
                res.taken_m3, res.pushed_m3 = take, push
                self.totals["taken_m3"] += take
                self.totals["pushed_m3"] += push
                if push > 0 and not self._push(push, s_c, y_c, smin, smax, u, ah, ay,
                                               occ_now | self.blocked[i0:i1, j0:j1], i0, j0):
                    # 받을 칸이 없으면(작은·가장자리 격자) 못 민 만큼 방금 깎은 칸에 흐트러진 흙으로 되돌린다 — 장부 보존,
                    # 버킷 용량 그대로 (버킷에 얹으면 용량을 넘겨 담았다, Astra 재검토 2)
                    back_dh = push / f.cell_area * dh / dh.sum()
                    h += back_dh
                    loose += back_dh
                    res.pushed_m3 = 0.0
                    self.totals["pushed_m3"] -= push
                f.mark_dirty(i0, i1, j0, j1)
        # 버킷이 차지한 칸: 안식각 완화가 그 위로 흙을 채우지 못하게
        occ = inside                                      # 버킷 세로 띠 전체: 아랫면 위로는 못 흘러든다 (높이 문턱 없음)
        if occ.any():
            self.cap[i0:i1, j0:j1] = np.where(occ, np.minimum(self.cap[i0:i1, j0:j1], zlo), self.cap[i0:i1, j0:j1])
            self._cap_box = (i0, i1, j0, j1)
        self._spill(R, p, dt, res, carved)
        self._prev_pose = (R.copy(), p.copy())
        self.last = res
        return res

    def _push(self, vol, s_c, y_c, smin, smax, u, ah, ay, occ, i0, j0):
        """밀린 흙을 버킷 둘레 고리(옆 포함, 폭 REAL_SOIL_PUSH_R_M)에 쌓는다. 무게 = (1 − 거리/폭) × (1 + 앞 가중 × 앞 성분).
        예전엔 앞·뒤 3 cm 띠에만 쌓아 가득 찬 버킷을 누르면 0.6 L 가 한 step 에 16 cm 기둥으로 솟았다(11-20 '흙이 팍 튄다').
        거리 = 팔 평면 좌표 (s, 옆) 에서 버킷 사각형 [smin, smax] × [−w/2, w/2] 까지."""
        f = self.f
        R_push = I.REAL_SOIL_PUSH_R_M
        hw = self.b.width / 2
        ds = np.maximum(np.maximum(smin - s_c, s_c - smax), 0.0)
        dy = np.maximum(np.abs(y_c) - hw, 0.0)
        dist = np.hypot(ds, dy)
        ring = (dist > 0) & (dist <= R_push) & ~occ
        if not ring.any():
            ring = ~occ
            if not ring.any():
                return False
        # 앞 성분: 버킷에서 그 칸으로 가는 수평 방향 · 움직임 수평 방향
        dir_s = np.sign(s_c - np.clip(s_c, smin, smax))
        dir_y = np.sign(y_c) * (dy > 0)
        n = np.hypot(dir_s * ds, dir_y * dy)
        us, uy = float(np.dot(u, ah)), float(np.dot(u, ay))
        uh = np.hypot(us, uy)
        ahead = np.where((n > 0) & (uh > 1e-6), (dir_s * ds * us + dir_y * dy * uy) / np.maximum(n * uh, 1e-12), 0.0)
        w = np.where(ring, (1.0 - dist / R_push) * (1.0 + I.REAL_SOIL_AHEAD_WEIGHT * np.maximum(ahead, 0.0)), 0.0)
        if w.sum() <= 0:
            w = ring.astype(float)
        dh = vol / f.cell_area * w / w.sum()
        f.h[i0:i0 + w.shape[0], j0:j0 + w.shape[1]] += dh
        f.loose[i0:i0 + w.shape[0], j0:j0 + w.shape[1]] += dh
        return True

    def hold_volume(self, R) -> tuple[float, float, np.ndarray]:
        """지금 자세·가속도에서 버킷이 붙들 수 있는 부피 (평적 몫, 고봉 몫)와 겉보기 '위' 방향.
        겉보기 중력 = g − a (a = 담긴 흙 가속도, 선회 시작·멈춤·급한 붐 조작), θ = 입 법선과 겉보기 위 사이 각.
        평적 몫: θ ≤ 50° 가득 · 140° 에서 0 (REAL_SOIL_HOLD_DEG, 11-20 그대로). 고봉 몫(11-25): 입 위 더미가 θ 만큼 기울면
        아래쪽 면이 φ − θ, 위쪽 면이 φ + θ 로 서야 하는데 안식각 φ 를 넘는 쪽이 흘러내린다 — 옆모습 삼각형 넓이 비
        sin(φ − θ) sin(φ + θ) / sin²φ = 1 − sin²θ / sin²φ (θ ≥ φ 면 0)."""
        b = self.b
        mouth_n = b.mouth_normal[0] * R[:, 0] + b.mouth_normal[1] * R[:, 2]
        up = self.acc + np.array([0.0, 0.0, G])
        up = up / max(float(np.linalg.norm(up)), 1e-9)
        theta = float(np.arccos(np.clip(np.dot(mouth_n, up), -1, 1)))
        full, empty = I.REAL_SOIL_HOLD_DEG
        struck = b.capacity * float(np.clip((empty - np.degrees(theta)) / (empty - full), 0.0, 1.0))
        phi = np.radians(self.p.repose_deg)
        heap = self.heap_capacity * float(np.clip(1.0 - np.sin(min(theta, phi)) ** 2 / np.sin(phi) ** 2, 0.0, 1.0))
        return struck, heap, up

    def _spill(self, R, p, dt, res, carved):
        """붙들 수 있는 양(hold_volume)을 넘친 만큼 입의 겉보기 아래쪽 가장자리로 쏟는다(깎는 중엔 안 쏟는다).
        입 직사각형(긴 변 = 두 입 가장자리, 짧은 변 = 안쪽 폭)에서 겉보기 중력을 입 면에 투영한 쪽 끝 — 가속도가 없고
        팔 평면 안에서 기울면 낮은 입 가장자리(11-20 규칙과 같다), 선회 가속이면 버킷 옆으로 떨어진다."""
        if self.load <= 0 or carved:
            return
        b = self.b
        struck, heap, up = self.hold_volume(R)
        excess = self.load - (struck + heap)
        if excess <= 0:
            return
        out = min(excess, b.capacity * I.REAL_SOIL_SPILL_RATE * dt)   # (_deposit 이 한 step 쌓임 상한으로 더 줄일 수 있다)
        lip = _to_world(R, p, b.lip)
        mouth_n = b.mouth_normal[0] * R[:, 0] + b.mouth_normal[1] * R[:, 2]
        e1 = (lip[1] - lip[0]) / max(b.mouth_len, 1e-9)
        e2 = R[:, 1]
        d = -up - np.dot(-up, mouth_n) * mouth_n                   # 겉보기 중력의 입 면 성분 (아래쪽)
        dn = float(np.linalg.norm(d))
        if dn < 1e-6:                                               # 입이 겉보기 위를 똑바로 본다 → 가운데
            drop = lip.mean(0)
        else:
            d /= dn
            drop = lip.mean(0) + (b.mouth_len / 2) * float(np.dot(d, e1)) * e1 \
                + (b.inner_width / 2) * float(np.dot(d, e2)) * e2
        box = self.site.box
        into_box = box is not None and box.contains(drop[0], drop[1])     # 상자 안쪽 위에서 쏟으면 상자로
        ground = (box.disk_max if into_box else self._disk_max)(drop[0], drop[1], I.REAL_SOIL_SPILL_R_M)
        if ground > drop[2] - 0.005:
            return                                        # 입이 흙에 묻혀 있으면(입술 둘레 흙이 입술보다 높으면) 못 쏟는다
                                                          # (입술 바로 밑 한 칸은 이미 깎여 있어 그것만 보면 묻힌 버킷이 쏟았다)
        out = (box.deposit if into_box else self._deposit)(drop[0], drop[1], out)
        if out <= 0:
            return
        self.load -= out
        res.spilled_m3 = out
        self.totals["spilled_m3"] += out
        if into_box:
            self.totals["boxed_m3"] += out

    def _disk_max(self, x, y, r) -> float:
        """(x, y) 둘레 반경 r 안 흙 높이 최대 (높이맵 밖이면 −inf)."""
        f = self.f
        i0, j0 = f.index(x - r, y - r)
        i1, j1 = f.index(x + r, y + r)
        nx, ny = f.shape
        i0, i1, j0, j1 = max(0, int(i0)), min(nx, int(i1) + 1), max(0, int(j0)), min(ny, int(j1) + 1)
        if i1 <= i0 or j1 <= j0:
            return -np.inf
        X, Y = np.meshgrid(f.xs()[i0:i1], f.ys()[j0:j1], indexing="ij")
        m = np.hypot(X - x, Y - y) <= r
        return float(f.h[i0:i1, j0:j1][m].max()) if m.any() else -np.inf

    def _deposit(self, x, y, vol) -> float:
        """(x, y) 둘레 원(REAL_SOIL_SPILL_R_M)에 흐트러진 흙을 쌓는다. 한 칸이 한 step 에 REAL_SOIL_SPILL_MAX_RISE_M 넘게
        솟지 않게 양을 줄이고(남은 건 버킷에), 실제로 쌓은 부피를 돌려준다. 높이맵 밖·받을 칸이 없으면 0.
        (반경 3 cm 에 한 step 73 mL 를 쏟으면 7.8 cm 씩 솟았다 — 버킷 밑 칸을 빼면 더 몰려 22 cm, 11-20 누르기 v4.)"""
        f = self.f
        r = I.REAL_SOIL_SPILL_R_M
        i0, j0 = f.index(x - r, y - r)
        i1, j1 = f.index(x + r, y + r)
        nx, ny = f.shape
        i0, i1, j0, j1 = max(0, int(i0)), min(nx, int(i1) + 1), max(0, int(j0)), min(ny, int(j1) + 1)
        if i1 <= i0 or j1 <= j0:
            return 0.0
        X, Y = np.meshgrid(f.xs()[i0:i1], f.ys()[j0:j1], indexing="ij")
        w = np.clip(1.0 - np.hypot(X - x, Y - y) / r, 0.0, None)
        w[self.cap[i0:i1, j0:j1] - f.h[i0:i1, j0:j1] < 0.02] = 0.0   # 버킷 아랫면이 2 cm 안인 칸엔 안 쏟는다 (쏟고 도로 담는
                                                                      # 순환, Astra 검토 3). 높이 뜬 버킷 밑은 받는다.
        if w.sum() <= 0:
            return 0.0
        vol = min(vol, I.REAL_SOIL_SPILL_MAX_RISE_M * f.cell_area * w.sum() / w.max())
        dh = vol / f.cell_area * w / w.sum()
        f.h[i0:i1, j0:j1] += dh
        f.loose[i0:i1, j0:j1] += dh
        f.mark_dirty(i0, i1, j0, j1)
        return vol

    def relax(self, iters: int = I.REAL_SOIL_RELAX_ITERS) -> float:
        tan = float(np.tan(np.radians(self.p.repose_deg)))
        moved = relax(self.f, tan, iters, cap=self.cap, stand_height=self.p.stand_height)
        box = self.site.box
        if box is not None and box.field.dirty is not None:
            for x, y, vol in box.relax(tan, iters):      # 벽 위끝을 넘은 흙 → 벽 바로 바깥 칸 (흐트러진 흙)
                self._drop_cell(x, y, vol)
                self.totals["box_overflow_m3"] += vol
        return moved

    def _drop_cell(self, x, y, vol):
        """(x, y) 칸 하나에 흐트러진 흙 vol 을 얹는다 (높이맵 밖이면 가장자리 칸, 막힌 칸이면 가장 가까운 안 막힌 칸)."""
        f = self.f
        i, j = f.index(x, y)
        i, j = int(np.clip(i, 0, f.shape[0] - 1)), int(np.clip(j, 0, f.shape[1] - 1))
        if self.blocked[i, j]:
            X, Y = f.centers()
            d = np.where(self.blocked, np.inf, np.hypot(X - x, Y - y))
            i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        dh = vol / f.cell_area
        f.h[i, j] += dh
        f.loose[i, j] += dh
        f.mark_dirty(i, i + 1, j, j + 1)


# ─────────────────────────────────────────────────────────────────────
#  힘 → 관절 토크 (유압 밸브의 압력-유량 특성에 넣는다)
# ─────────────────────────────────────────────────────────────────────
def joint_torques(q, geom, wrenches) -> np.ndarray:
    """버킷에 걸린 힘들 [(작용점 world, 힘 world), ...] → 관절 일반화 힘 [boom, stick, bucket, cab] (N·m).
    + = 관절각을 키우는 쪽(붐·암·버킷 = 내림·접기·말기). TeleopValves.step(tau_soil=...) 와 같은 부호."""
    from . import kinematics as K
    q = np.asarray(q, float).ravel()
    J = K.arm_joint_positions(q, geom)
    rot = geom.base_rot @ K._rz(q[3])
    ay, az = rot[:, 1], geom.base_rot[:, 2]
    tau = np.zeros(4)
    for pt, F in wrenches:
        pt, F = np.asarray(pt, float), np.asarray(F, float)
        for k, jp in enumerate((J[1], J[2], J[3])):
            tau[k] += float(np.dot(np.cross(pt - jp, F), ay))
        tau[3] += float(np.dot(np.cross(pt - J[0], F), az))
    return tau
