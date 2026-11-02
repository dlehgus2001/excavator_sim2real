"""
gridmap.py — 점군 → 2D 높이 격자 → 파일 검출 (순수 파이썬 + numpy). CP5.

**sim(D435if 가상)과 실기(D435if 실물)가 이 하나를 공유한다.** isaacsim 을 import
하지 않는다(골든 룰). 카메라 depth 에서 지형 높이맵을 만들고, 파일(굴착 대상)의
위치를 추정해 agent 에게 "어디를 팔지"를 준다 — 손으로 넣어주던 pile_xyz 를 인식이
대체한다. 이게 자동화의 눈이다.

파이프라인
  depth(H,W) + 카메라 자세  ──deproject──▶  점군(N,3) world
  점군  ──binning──▶  셀당 최대높이 격자(n,n)  ──fill──▶  결측 보간
  격자  ──detect_pile──▶  파일 (중심 xy, 높이, 반경 r, 방위 θ)

좌표·자세 규약 (sim/실기가 반드시 맞출 것)
  - world z 위. 격자는 world xy 평면. GridSpec.origin_xy = 셀(0,0) 하단 코너의 world xy.
  - 카메라 자세는 광학축 프레임 열벡터로 준다: forward(광학축)/left/up (전부 world 단위벡터).
    sim 은 우리가 세운 카메라 R(=[forward,left,up]) 을 그대로, 실기는 캘리브 외부파라미터.
  - depth 는 image-plane 깊이(광학축 성분). Isaac add_distance_to_image_plane 와 D435if 규약 일치.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .interface import GRID_N, GRID_ORIGIN_XY, GRID_RES_M
from .sensors import RgbdFrame


# ─────────────────────────────────────────────────────────────────────
#  격자 규격
# ─────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class GridSpec:
    """n×n 정사각 격자. origin_xy = 셀(0,0) 하단 코너의 world xy."""
    res_m: float = GRID_RES_M
    n: int = GRID_N
    origin_xy: np.ndarray = field(default_factory=lambda: np.asarray(GRID_ORIGIN_XY, float))

    @staticmethod
    def centered(center_xy, extent_m: float, res_m: float = GRID_RES_M) -> "GridSpec":
        """기체(또는 관심영역) 중심으로 extent_m 크기의 격자."""
        n = int(round(extent_m / res_m))
        c = np.asarray(center_xy, dtype=np.float64).reshape(2)
        return GridSpec(res_m=res_m, n=n, origin_xy=c - 0.5 * n * res_m)

    @property
    def extent_m(self) -> float:
        return self.res_m * self.n

    def world_to_cell(self, xy) -> np.ndarray:
        """world xy (…,2) → 정수 셀 인덱스 (…,2)=(i_x, j_y). 범위 밖도 그대로 반환."""
        xy = np.asarray(xy, dtype=np.float64)
        return np.floor((xy - self.origin_xy) / self.res_m).astype(np.int64)

    def cell_centers(self) -> np.ndarray:
        """(n,n,2) 각 셀 중심의 world xy. [i,j] = (x_i, y_j)."""
        ax = self.origin_xy[0] + (np.arange(self.n) + 0.5) * self.res_m
        ay = self.origin_xy[1] + (np.arange(self.n) + 0.5) * self.res_m
        gx, gy = np.meshgrid(ax, ay, indexing="ij")
        return np.stack([gx, gy], axis=-1)


# ─────────────────────────────────────────────────────────────────────
#  depth → world 점군 (deprojection)
# ─────────────────────────────────────────────────────────────────────
def deproject_intrinsics(depth, fx, fy, cx, cy, cam_pos, forward, left, up,
                         stride: int = 1) -> np.ndarray:
    """depth + 핀홀 intrinsics(fx,fy,cx,cy) → world 점군 (M,3). 유효 픽셀만.

    **실물 데이터 경로**: 저장된/실측된 intrinsics(cx,cy 가 중심 아님)를 그대로 쓴다.
    핀홀: u 오른쪽↑ = -left, v 아래↑ = -up. depth 는 광학축 성분이라
    world 점 = cam + d·forward + x_off·right + y_off·down.
    """
    depth = np.asarray(depth, dtype=np.float64)
    H, W = depth.shape
    fwd = np.asarray(forward, float); fwd /= np.linalg.norm(fwd) + 1e-12
    lft = np.asarray(left, float); lft /= np.linalg.norm(lft) + 1e-12
    upv = np.asarray(up, float); upv /= np.linalg.norm(upv) + 1e-12
    right, down = -lft, -upv

    vs = np.arange(0, H, stride)
    us = np.arange(0, W, stride)
    uu, vv = np.meshgrid(us, vs)
    d = depth[vv, uu]
    m = np.isfinite(d) & (d > 0)
    if not m.any():
        return np.empty((0, 3))
    d = d[m]; uu = uu[m]; vv = vv[m]
    x_off = d * (uu - cx) / fx
    y_off = d * (vv - cy) / fy
    pts = (np.asarray(cam_pos, float)[None, :]
           + d[:, None] * fwd[None, :]
           + x_off[:, None] * right[None, :]
           + y_off[:, None] * down[None, :])
    return pts


def deproject_to_world(depth, hfov_deg, vfov_deg, cam_pos, forward, left, up,
                       stride: int = 1) -> np.ndarray:
    """depth + FOV → world 점군. FOV 로 intrinsics 를 만들어 deproject_intrinsics 로 위임.

    핀홀: 픽셀 (u,v) 의 광선. depth 는 광학축 성분(image-plane depth).
    """
    H, W = np.asarray(depth).shape
    fx = (W / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    fy = (H / 2.0) / np.tan(np.radians(vfov_deg) / 2.0)
    return deproject_intrinsics(depth, fx, fy, W / 2.0, H / 2.0,
                                cam_pos, forward, left, up, stride)


def rgbd_to_world(frame: RgbdFrame, cam_pos, forward, left, up,
                  stride: int = 1) -> np.ndarray:
    """센서 계약 RgbdFrame → world 점군. FOV 는 프레임에서 읽는다."""
    return deproject_to_world(frame.depth, frame.hfov_deg, frame.vfov_deg,
                              cam_pos, forward, left, up, stride)


def drop_robot_points(pts, chain_pts, radius: float = 0.8) -> np.ndarray:
    """점군에서 **로봇 자기 몸**(팔)을 제거한다 — self-filtering.

    chain_pts (K,3) 는 팔 관절 원점들(kinematics.arm_joint_positions). 연속 관절을 잇는
    선분에서 radius 안의 점을 버린다. 실기·sim 공통 — 움직이는 팔이 지형맵을 오염시키는
    문제(로봇이 자기 몸을 파일로 착각)를 막는다. FK 로 팔 위치를 알기에 가능하다.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    chain = np.asarray(chain_pts, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return pts
    keep = np.ones(len(pts), dtype=bool)
    cols = point_columns(pts)
    for a, b in zip(chain[:-1], chain[1:]):
        ab = b - a
        denom = float(ab @ ab) + 1e-12
        # 선분 AABB(+radius+AABB_MARGIN_M) 밖의 점은 거리 > radius 가 확실하다 → 정확한
        # 거리 계산은 안쪽 후보만 (같은 식). NaN·inf 점은 후보로 남아 원래처럼 버려진다.
        near = near_aabb(cols, np.minimum(a, b), np.maximum(a, b), radius + AABB_MARGIN_M)
        sub = pts[near]
        t = np.clip((sub - a) @ ab / denom, 0.0, 1.0)
        proj = a[None, :] + t[:, None] * ab[None, :]
        d = np.linalg.norm(sub - proj, axis=1)
        keep[near[~(d > radius)]] = False
    return pts[keep]


# AABB 사전 거르기 여유. 좌표 100 m 규모의 반올림 오차(~1e-13 m)보다 훨씬 커서
# 상자 밖 판정이 정확 계산 결과(거리 > 반경)와 어긋날 수 없다.
AABB_MARGIN_M = 1e-3


def point_columns(pts):
    """점(N,3)의 연속 열 사본 x, y, z 와 NaN·inf 점 마스크 (상자 사전판정용, 열 단위가 빠르다)."""
    x, y, z = (np.ascontiguousarray(pts[:, k]) for k in range(3))
    return x, y, z, ~(np.isfinite(x) & np.isfinite(y) & np.isfinite(z))


def near_aabb(cols, lo, hi, pad: float) -> np.ndarray:
    """[lo-pad, hi+pad] 상자 안(경계 포함)이거나 NaN·inf 인 점의 인덱스 = 정확 판정 후보.
    나머지는 상자 밖이 확실하다. 비유한 점은 원래 식이 내는 결과를 그대로 따르게 후보로 둔다."""
    x, y, z, bad = cols
    lo = np.asarray(lo, dtype=np.float64) - pad
    hi = np.asarray(hi, dtype=np.float64) + pad
    inside = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]) & (z >= lo[2]) & (z <= hi[2])
    return np.flatnonzero(inside | bad)


# ─────────────────────────────────────────────────────────────────────
#  점군 → 높이 격자
# ─────────────────────────────────────────────────────────────────────
def heightmap(points_world, spec: GridSpec, agg: str = "max"):
    """world 점군 (N,3) → (높이격자(n,n), 카운트(n,n)). 빈 셀은 nan.

    agg="max": 셀당 최대 z (지형 표면). 결측은 fill_gaps 로 채운다.
    """
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    n = spec.n
    grid = np.full((n, n), np.nan)
    count = np.zeros((n, n), dtype=np.int64)
    if len(pts) == 0:
        return grid, count
    ij = spec.world_to_cell(pts[:, :2])
    inb = (ij[:, 0] >= 0) & (ij[:, 0] < n) & (ij[:, 1] >= 0) & (ij[:, 1] < n)
    ij = ij[inb]; z = pts[inb, 2]
    # 벡터화(ufunc.at) — LiDAR 한 scan(수만 점)을 매 프레임 넣어도 빠르다.
    idx = (ij[:, 0], ij[:, 1])
    np.add.at(count, idx, 1)
    if agg == "min":
        acc = np.full((n, n), np.inf); np.minimum.at(acc, idx, z)
    else:
        acc = np.full((n, n), -np.inf); np.maximum.at(acc, idx, z)
    grid = np.where(count > 0, acc, np.nan)
    return grid, count


def synthetic_cone(spec: GridSpec, center_xy, height: float, radius: float = 2.0,
                   ground_z: float = 0.0) -> np.ndarray:
    """분석적 원뿔 파일을 높이격자로 래스터화 — depth 없이 만드는 **정답 지형**.

    soil surrogate 가 서기 전 지형은 정적이다(파도 재료가 안 줄어든다). 그래서 BC
    데이터의 elevation obs 는 카메라를 안 켜고도 이 ground-truth 격자로 만들 수 있다
    (Isaac-free 로 수백 사이클을 뽑는 근거). 나중에 sim/실물 depth→heightmap 이 이
    격자에 얼마나 가까운지가 곧 인식 gap 이다. 셀 높이 = ground + h·max(0,1-d/radius).
    """
    centers = spec.cell_centers()
    cx, cy = float(center_xy[0]), float(center_xy[1])
    d = np.hypot(centers[..., 0] - cx, centers[..., 1] - cy)
    h = np.clip(1.0 - d / max(radius, 1e-9), 0.0, 1.0) * float(height)
    return (ground_z + h).astype(np.float64)


def carve_bucket(grid, spec: GridSpec, tip_xy, cut_z: float, radius: float):
    """버킷이 (tip_xy) 반경 radius 안의 흙을 cut_z 까지 깎는다. (새 격자, 제거부피 m³).

    **height-field 굴착(기하 모델)** — soil 저항 물리가 아니라 *지형이 파는 만큼 낮아지는*
    운동학적 재료 제거다(앞서 정리한 A→C 층위 중 C). 버킷 tip 이 지형의 절삭날이라, 그
    발자국(반경=버킷 반폭) 안에서 tip 높이보다 위에 있던 흙을 걷어낸다. 흙은 되돌아오지
    않는다(내렸다 다시 올려도 안 채움). 제거부피 = Σ(높이감소)·셀면적 → 버킷 적재량과 대조.

    이 함수로 heightmap 이 사이클 동안 진화한다 — BC 의 '정적 지형' 한계를 푼다.
    ⚠️ 흙 저항 물리(MPM, `soil_mpm/`)와는 독립. 이건 운동학적 지형 변화만 담당한다.
    """
    g = np.array(grid, dtype=np.float64)
    centers = spec.cell_centers()
    tip = np.asarray(tip_xy, dtype=np.float64).reshape(2)
    d = np.hypot(centers[..., 0] - tip[0], centers[..., 1] - tip[1])
    mask = (d <= radius) & np.isfinite(g) & (g > cut_z)
    removed = float(np.sum(g[mask] - cut_z)) * (spec.res_m ** 2)
    g[mask] = cut_z
    return g, removed


def carve_path(grid, spec: GridSpec, tips_xyz, width: float):
    """버킷 tip 궤적 (T,3) 을 따라 폭 width 로 연속 카빙. (새 격자, 총 제거부피 m³).

    각 스텝의 tip xy·z 로 carve_bucket 을 이어 호출 — 스텝 간격이 촘촘하면 원반들이
    겹쳐 스와스(swath)를 판다. cut_z 는 스텝마다 그 순간 tip z 라, 깊어질수록 더 깎인다.
    """
    g = np.array(grid, dtype=np.float64)
    total = 0.0
    r = 0.5 * float(width)
    for t in np.asarray(tips_xyz, dtype=np.float64).reshape(-1, 3):
        g, rem = carve_bucket(g, spec, t[:2], float(t[2]), r)
        total += rem
    return g, total


def heightmap_to_mesh(grid, spec: GridSpec):
    """높이격자 → 렌더링 삼각망 배열. (points(n·n,3), face_counts, face_indices). 순수 numpy.

    셀 중심마다 정점 1개(x,y=셀중심, z=격자높이), 인접 4정점을 두 삼각형으로 잇는다.
    sim(A2)이 이 배열로 UsdGeom.Mesh 를 세우고, carve 뒤 `points[:,2]=new_grid.ravel()` 로
    **정점 z 만 갱신**하면 D435if 가 지형이 파이는 걸 렌더링한다 — soil 이 눈에 보이게 움직인다.
    삼각형 감김은 위(+z)에서 CCW = 법선 위. Isaac-free(골든 룰).
    """
    g = np.asarray(grid, dtype=np.float64)
    n = spec.n
    centers = spec.cell_centers()                      # (n,n,2)
    pts = np.empty((n * n, 3))
    pts[:, 0] = centers[..., 0].ravel()
    pts[:, 1] = centers[..., 1].ravel()
    pts[:, 2] = g.ravel()
    i = np.arange(n - 1)[:, None]
    j = np.arange(n - 1)[None, :]
    a = (i * n + j); b = ((i + 1) * n + j)
    c = ((i + 1) * n + (j + 1)); d = (i * n + (j + 1))
    tri1 = np.stack([a, b, c], axis=-1).reshape(-1, 3)
    tri2 = np.stack([a, c, d], axis=-1).reshape(-1, 3)
    indices = np.concatenate([tri1, tri2], axis=0).ravel().astype(np.int64)
    counts = np.full(2 * (n - 1) * (n - 1), 3, dtype=np.int64)
    return pts, counts, indices


def fill_gaps(grid, max_iters: int = 64) -> np.ndarray:
    """nan 셀을 이웃 평균으로 반복 보간(단순 확산 inpaint). numpy 만."""
    g = np.array(grid, dtype=np.float64)
    for _ in range(max_iters):
        nan = np.isnan(g)
        if not nan.any():
            break
        acc = np.zeros_like(g); cnt = np.zeros_like(g)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = np.roll(g, (di, dj), (0, 1))
            valid = ~np.isnan(sh)
            acc += np.where(valid, sh, 0.0)
            cnt += valid
        fill = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
        g = np.where(nan & (cnt > 0), fill, g)
    return g


# ─────────────────────────────────────────────────────────────────────
#  파일 검출 — 격자에서 굴착 대상을 찾는다
# ─────────────────────────────────────────────────────────────────────
def _largest_blob(mask: np.ndarray) -> np.ndarray:
    """4-이웃 최대 연결성분 마스크 (scipy 없이 BFS).

    같은 크기면 행우선 순서로 먼저 만난 성분. 셀 접근은 numpy 스칼라 대신 평탄화한
    파이썬 리스트로 한다(결과 동일, 파이썬 루프 비용만 줄임).
    """
    mask = np.asarray(mask)
    rows, cols = mask.shape
    best = np.zeros(mask.shape, dtype=bool)
    flat = mask.ravel().astype(bool).tolist()
    seen = [False] * len(flat)
    best_comp: list = []
    for start in np.flatnonzero(mask).tolist():
        if seen[start]:
            continue
        q = deque([start]); comp = []
        seen[start] = True
        while q:
            k = q.popleft(); comp.append(k)
            i, j = divmod(k, cols)
            for ok, nk in ((i + 1 < rows, k + cols), (i > 0, k - cols),
                           (j + 1 < cols, k + 1), (j > 0, k - 1)):
                if ok and flat[nk] and not seen[nk]:
                    seen[nk] = True; q.append(nk)
        if len(comp) > len(best_comp):
            best_comp = comp
    best.ravel()[best_comp] = True
    return best


@dataclass
class Pile:
    """검출된 파일. agent 의 pile_xyz 를 이게 채운다."""
    centroid_xy: np.ndarray   # 높이가중 중심 world xy
    peak_xyz: np.ndarray      # 최고점 world xyz
    height: float             # ground 대비 최고 높이
    n_cells: int
    r: float = np.nan         # cab 축 기준 반경 (axis_xy 주면 채움)
    theta: float = np.nan     # cab 축 기준 방위 rad

    def as_target(self) -> np.ndarray:
        """agent 에 줄 굴착 목표점. 중심 xy + 지면 근처 높이(파고들 곳)."""
        return np.array([self.centroid_xy[0], self.centroid_xy[1], self.peak_xyz[2]])


def detect_pile(grid, spec: GridSpec, ground_z: float = 0.0,
                min_height_m: float = 0.3, axis_xy=None,
                min_r_m: float = 0.0, max_r_m: float = np.inf) -> Pile | None:
    """높이격자에서 파일(가장 큰 융기부)을 찾는다.

    ground_z 위로 min_height 이상 솟은 셀 → 최대 연결성분 → 높이가중 중심·최고점.
    axis_xy(=base+cab xy)를 주면 반경 r·방위 θ 도 계산해 재타겟에 바로 쓴다.

    **raw(보간 전) 격자를 넣어라.** fill_gaps 한 조밀 격자를 넣으면 관측 안 된 셀까지
    이어져 기체와 파일이 한 덩어리로 붙는다. 검출은 실제 관측(finite)된 셀로만 한다.
    min_r_m/max_r_m: cab 축 기준 반경으로 후보 제한 — **기체 자기 발자국**(작은 r)과
    도달 범위 밖을 굴착 대상에서 뺀다. 없으면 None.
    """
    g = np.asarray(grid, dtype=np.float64)
    mask = np.isfinite(g) & (g > ground_z + min_height_m)
    if axis_xy is not None and (min_r_m > 0.0 or np.isfinite(max_r_m)):
        centers = spec.cell_centers()
        ax = np.asarray(axis_xy, float).reshape(2)
        rr = np.hypot(centers[..., 0] - ax[0], centers[..., 1] - ax[1])
        mask &= (rr >= min_r_m) & (rr <= max_r_m)
    if not mask.any():
        return None
    blob = _largest_blob(mask)
    centers = spec.cell_centers()                 # (n,n,2)
    h = np.where(blob, g - ground_z, 0.0)
    w = h[blob]
    xy = centers[blob]                            # (k,2)
    centroid = (xy * w[:, None]).sum(0) / (w.sum() + 1e-12)
    ci, cj = np.unravel_index(np.argmax(np.where(blob, g, -np.inf)), g.shape)
    peak = np.array([centers[ci, cj, 0], centers[ci, cj, 1], g[ci, cj]])
    pile = Pile(centroid_xy=centroid, peak_xyz=peak,
                height=float(g[ci, cj] - ground_z), n_cells=int(blob.sum()))
    if axis_xy is not None:
        ax = np.asarray(axis_xy, float).reshape(2)
        dx, dy = centroid[0] - ax[0], centroid[1] - ax[1]
        pile.r = float(np.hypot(dx, dy))
        pile.theta = float(np.arctan2(dy, dx))
    return pile
