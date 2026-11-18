"""
lidar.py — 3D LiDAR(Ouster OS1) 점군 → pile 검출 (순수 파이썬 + numpy).

**sim(Isaac RTX LiDAR)과 실기(Ouster OS1 SR 128)가 이 하나를 공유한다.** isaacsim 을
import 하지 않는다(골든 룰). 점군은 `sensors.LidarScan`(world 프레임)으로 받는다.

파이프라인 (각 단계 점 수를 stats 로 돌려준다 — 어디서 점이 빠지는지 보이게)
  scan(N,3) world
    ── clip_range ──▶ 센서 유효거리(LIDAR_RANGE_M) 밖 제거
    ── drop_body_points ──▶ 기체 몸(하부 박스·상부 박스) 제거      ← self-filter 1
    ── gridmap.drop_robot_points ──▶ 팔(FK 체인 선분 근처) 제거     ← self-filter 2
    ── gridmap.heightmap ──▶ cab 축 중심 높이격자(셀당 최대 z) + 1칸 메우기(듬성한 점 잇기)
    ── gridmap.detect_pile ──▶ Pile(중심 xy, 최고점, r, θ)

센서 자세: 기본은 기체 정면 고정(`lidar_pose_fixed`, LIDAR_MOUNT_FRONT — 기체를 마주 봄),
또는 cab 장착(`lidar_pose`, cab 회전축 원점 + Rz(q_cab)·LIDAR_MOUNT_CAB, LIDAR_PITCH_DEG
앞숙임). 실기는 같은 값을 마운트 실측으로 채운다. 어느 쪽이든 self-filter 는 FK 로 한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import gridmap as G
from .interface import (BODY_BOX_BASE, BODY_BOX_CAB, LIDAR_ARM_FILTER_R_M,
                        LIDAR_BUCKET_FILTER_R_M, LIDAR_GRID_EXTENT_M,
                        LIDAR_FRONT_PITCH_DEG, LIDAR_GRID_FILL_ITERS, LIDAR_GRID_RES_M,
                        LIDAR_MOUNT_CAB, LIDAR_MOUNT_FRONT, LIDAR_PITCH_DEG, LIDAR_RANGE_M)
from .kinematics import ArmGeometry, arm_joint_positions
from .sensors import LidarScan


def _rz(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def cab_origin(geom: ArmGeometry) -> np.ndarray:
    """cab 회전축 원점 world (3,). free base 면 기운 base 자세(geom.base_rot)까지 반영."""
    return geom.cab_origin


def lidar_pose(q_cab: float, geom: ArmGeometry, base_yaw: float = 0.0,
               mount=LIDAR_MOUNT_CAB, pitch_deg: float = LIDAR_PITCH_DEG):
    """센서 world 위치 (3,) 와 자세 R (3,3). R 의 열 = 센서 x(전방)/y/z 축.
    pitch_deg>0 이면 앞(+x)이 아래로 숙는다 (y축 +회전)."""
    rot_cab = geom.base_rot @ _rz(base_yaw + q_cab)
    pos = cab_origin(geom) + rot_cab @ np.asarray(mount, dtype=np.float64)
    return pos, rot_cab @ _ry(np.radians(pitch_deg))


def lidar_pose_fixed(geom: ArmGeometry, base_yaw: float = 0.0, mount=LIDAR_MOUNT_FRONT,
                     pitch_deg: float = LIDAR_FRONT_PITCH_DEG, ground_z: float = 0.0):
    """기체 밖 고정 센서(삼각대)의 world 위치·자세. mount=(x, y, h): x·y 는 cab 회전축 기준
    base 프레임 수평 위치, h 는 **지면 위 높이**. 센서 전방(x)은 수평으로 cab 회전축을 향하고
    pitch_deg>0 이면 아래로 숙는다. ⚠️ 삼각대는 땅에 서 있다 — free base 씬에선 **시작 때 geom** 으로
    한 번만 구해 쓴다(매 step 실측 geom 으로 다시 구하면 기체가 움직일 때 센서가 따라 움직인다)."""
    axis = cab_origin(geom)
    m = np.asarray(mount, dtype=np.float64)
    pos = axis + _rz(base_yaw) @ np.array([m[0], m[1], 0.0])
    pos[2] = ground_z + m[2]
    yaw = np.arctan2(axis[1] - pos[1], axis[0] - pos[0])
    return pos, _rz(yaw) @ _ry(np.radians(pitch_deg))


def clip_range(pts, sensor_pos, near: float = LIDAR_RANGE_M[0],
               far: float = LIDAR_RANGE_M[1]) -> np.ndarray:
    """센서에서 [near, far] 거리 안의 점만."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    sensor = np.asarray(sensor_pos, float).reshape(1, 3)
    # 축별 최대 |차| m 으로 m ≤ d ≤ √3·m. 여유(AABB_MARGIN_M)를 두고 확실히 안/밖인 점은
    # 그대로 정하고, 경계 근처·NaN·inf 만 원래 식(norm)으로 판정한다 → 결과 동일.
    m = np.abs(pts[:, 0] - sensor[0, 0])
    np.maximum(m, np.abs(pts[:, 1] - sensor[0, 1]), out=m)
    np.maximum(m, np.abs(pts[:, 2] - sensor[0, 2]), out=m)
    pad = G.AABB_MARGIN_M
    keep = (m >= near + pad) & (m * np.sqrt(3.0) <= far - pad)
    unsure = np.flatnonzero(~keep & ~(m > far + pad))
    d = np.linalg.norm(pts[unsure] - sensor, axis=1)
    keep[unsure] = (d >= near) & (d <= far)
    return pts[keep]


def _in_box(pts, cols, origin, rot, box) -> np.ndarray:
    """rot: 상자 프레임 → world 회전 (3,3)."""
    center, half = (np.asarray(v, dtype=np.float64) for v in box)
    # 회전 상자의 world AABB(+여유) 밖 점은 확실히 상자 밖 → 정확한 판정은 안쪽 후보만.
    mid = np.asarray(origin, dtype=np.float64) + rot @ center
    reach = np.abs(rot) @ half
    near = G.near_aabb(cols, mid - reach, mid + reach, G.AABB_MARGIN_M)
    local = (pts[near] - origin) @ rot          # world → 프레임 로컬 (R^T 곱 = 행벡터에 R)
    inside = np.zeros(len(pts), dtype=bool)
    inside[near] = np.all(np.abs(local - center) <= half, axis=1)
    return inside


def drop_body_points(pts, q_cab: float, geom: ArmGeometry, base_yaw: float = 0.0,
                     box_base=BODY_BOX_BASE, box_cab=BODY_BOX_CAB) -> np.ndarray:
    """기체 자기 몸(하부=base 프레임 박스, 상부=cab 프레임 박스) 안의 점을 버린다."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return pts
    cols = G.point_columns(pts)
    body = _in_box(pts, cols, geom.base_xyz, geom.base_rot @ _rz(base_yaw), box_base)
    body |= _in_box(pts, cols, cab_origin(geom), geom.base_rot @ _rz(base_yaw + q_cab), box_cab)
    return pts[~body]


def lidar_grid_spec(geom: ArmGeometry, extent_m: float = LIDAR_GRID_EXTENT_M,
                    res_m: float = LIDAR_GRID_RES_M) -> G.GridSpec:
    """cab 축 중심 LiDAR 높이격자 규격."""
    return G.GridSpec.centered(cab_origin(geom)[:2], extent_m, res_m)


@dataclass
class LidarPileResult:
    pile: G.Pile | None
    grid: np.ndarray                     # raw 높이격자 (관측 안 된 셀 nan)
    spec: G.GridSpec
    points: np.ndarray                   # self-filter 후 점군 (world)
    stats: dict = field(default_factory=dict)


def filter_scan(scan: LidarScan, q: np.ndarray, geom: ArmGeometry, base_yaw: float = 0.0,
                arm_radius_m: float = LIDAR_ARM_FILTER_R_M,
                bucket_radius_m: float = LIDAR_BUCKET_FILTER_R_M):
    """거리 클리핑 + 기체 몸·팔·버킷 제거. → (지형 점군 world, 단계별 점 수 stats).

    버킷은 폭(1.9 m)이 팔 선분 반경보다 넓어 마지막 체인 구간(버킷 피벗→tip)만 반경을 키운다.
    """
    q = np.asarray(q, dtype=np.float64).ravel()
    stats = {"raw": len(scan)}
    pts = clip_range(scan.points, scan.sensor_pos)
    stats["in_range"] = len(pts)
    pts = drop_body_points(pts, q[3], geom, base_yaw)
    stats["no_body"] = len(pts)
    chain = arm_joint_positions(q, geom)
    pts = G.drop_robot_points(pts, chain, radius=arm_radius_m)
    pts = G.drop_robot_points(pts, chain[3:5], radius=bucket_radius_m)
    stats["no_arm"] = len(pts)
    return pts, stats


def _detect(grid_raw, spec, geom, ground_z, min_height_m, min_r_m, max_r_m, fill_iters):
    grid = G.fill_gaps(grid_raw, max_iters=fill_iters) if fill_iters > 0 else grid_raw
    return G.detect_pile(grid, spec, ground_z=ground_z, min_height_m=min_height_m,
                         axis_xy=cab_origin(geom)[:2], min_r_m=min_r_m, max_r_m=max_r_m)


def detect_pile_lidar(scan: LidarScan, q: np.ndarray, geom: ArmGeometry,
                      base_yaw: float = 0.0, ground_z: float = 0.0,
                      min_height_m: float = 0.3,
                      min_r_m: float = 0.0, max_r_m: float = np.inf,
                      fill_iters: int = LIDAR_GRID_FILL_ITERS,
                      spec: G.GridSpec | None = None) -> LidarPileResult:
    """LiDAR scan 한 장 + 관절각 q=[boom,stick,bucket,cab] → 파일 검출.

    기체·팔은 기하(박스·FK)로 지우므로 기본 min_r 은 0 — 기체 바로 옆에 붙은 파일도 잡는다.
    fill_iters: 빈 셀을 몇 칸까지 이웃으로 메울지. 작게 둔다 — 크게 하면 관측 안 된 영역까지
    이어져 엉뚱한 덩어리가 붙는다(gridmap.detect_pile 주의 참고).
    ⚠️ 앞으로 숙인 센서는 cab 이 향한 부채꼴만 가까이 본다 — 한 장으로는 파일 일부만 보여
    중심이 치우칠 수 있다. cab 을 돌려 훑으며 `LidarMap` 에 누적해 검출할 것.
    """
    pts, stats = filter_scan(scan, q, geom, base_yaw)
    spec = spec or lidar_grid_spec(geom)
    grid, count = G.heightmap(pts, spec)
    stats["cells_observed"] = int((count > 0).sum())
    pile = _detect(grid, spec, geom, ground_z, min_height_m, min_r_m, max_r_m, fill_iters)
    return LidarPileResult(pile=pile, grid=grid, spec=spec, points=pts, stats=stats)


class LidarMap:
    """여러 scan 을 world 높이격자에 누적한다 (cab 을 돌려 훑는 survey).

    셀마다 **가장 최근에 관측된 높이**를 유지한다 — 굴착으로 지형이 낮아지면 다음 관측이
    덮어쓴다(최대값 누적이면 파낸 자리가 영영 안 낮아진다). 관측 안 된 셀은 nan.
    """

    def __init__(self, spec: G.GridSpec):
        self.spec = spec
        self.grid = np.full((spec.n, spec.n), np.nan)
        self.n_scans = 0

    @staticmethod
    def for_machine(geom: ArmGeometry) -> "LidarMap":
        return LidarMap(lidar_grid_spec(geom))

    def add(self, scan: LidarScan, q: np.ndarray, geom: ArmGeometry, base_yaw: float = 0.0):
        """scan 하나를 self-filter 해 격자에 덮어쓴다. → (이번 지형 점군, stats)."""
        pts, stats = filter_scan(scan, q, geom, base_yaw)
        g, count = G.heightmap(pts, self.spec)
        seen = count > 0
        self.grid[seen] = g[seen]
        self.n_scans += 1
        stats["cells_observed"] = int(seen.sum())
        stats["cells_total"] = self.coverage_cells()
        return pts, stats

    def coverage_cells(self) -> int:
        return int(np.isfinite(self.grid).sum())

    def detect(self, geom: ArmGeometry, ground_z: float = 0.0, min_height_m: float = 0.3,
               min_r_m: float = 0.0, max_r_m: float = np.inf,
               fill_iters: int = LIDAR_GRID_FILL_ITERS) -> G.Pile | None:
        return _detect(self.grid, self.spec, geom, ground_z, min_height_m,
                       min_r_m, max_r_m, fill_iters)
