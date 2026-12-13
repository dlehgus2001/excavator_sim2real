"""
guidance.py — **작업 모니터(머신 가이던스)** (순수 파이썬 + numpy). 실기 3D 머신 가이던스(운전석 옆 모니터)처럼 목표면
(설계면)과 지금 흙·버킷 날끝을 비교해 보여 준다. teleop_real 의 옆 창이 쓰고, 그림은 numpy RGBA 배열이라 Isaac 없이도
그리고(테스트·Jetson) PNG 로 저장한다.

  - 옆모습: 날끝을 지나는 팔 평면으로 자른 단면 — 지금 흙(갈색)·목표면(초록 선)·더 팔 흙(붉은 갈색)·목표보다 깊게 판 곳
    (파랑)·파낼 수 없는 바닥(어두운 색)·기계 옆모습(궤도·상부·붐·암·버킷)·날끝(빨간 점)과 목표면까지 세로 막대.
  - 평면도: 하부 좌표(위 = 앞) — 칸마다 지금 흙 − 목표면을 색으로(빨강 = 더 팔 곳, 초록 = 목표면 ± 허용, 파랑 = 더 깊음),
    궤도·상부(선회한 만큼)·팔 방향·버킷 날(좌우 끝)·목표 범위(노란 테두리).
  - 라이트바: 날끝이 목표면보다 위(빨강 3 칸)·목표면(초록)·아래(파랑 3 칸) — REAL_GUIDE_BAR_STEPS_M.
  목표면: 터파기 = 목표 범위 안 −depth, 밖 0 / 절토 = 원지반 z 0 (더미를 다 걷어낸 면) / 실측 지형·흙 없음 = 없음 →
  기준을 지금 흙(흙 없음은 지면 z 0)으로 바꿔 '날끝 ↔ 흙' 을 보인다.

좌표: world (x 앞, y 왼쪽, z 위). 링크 자세 links = {'cab'|'boom'|'stick'|'bucket': (R, p)} world — Isaac 링크 자세
(real_visuals.link_poses_from_view)와 같은 꼴, Isaac 없이는 link_frames(q, geom).
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

from . import interface as I
from . import kinematics as K
from .soil_height import BucketGeom, Site, bucket_polygon

LINK_NAMES = ("cab", "boom", "stick", "bucket")
BAR_CELLS = 2 * len(I.REAL_GUIDE_BAR_STEPS_M) + 1           # 위 3 · 목표면 1 · 아래 3

# 색 (RGB 0~255) — 어두운 모니터 바탕
BG = (24, 28, 34)
GRID = (46, 52, 61)
SOIL = (122, 94, 66)
SOIL_LINE = (226, 196, 150)
FLOOR = (64, 58, 54)
CUT = (196, 84, 58)              # 목표면 위의 흙 = 더 팔 곳
OVER = (70, 130, 220)            # 목표면 아래 빈 곳 = 목표보다 깊게 팠다
DESIGN = (70, 225, 100)
MACHINE = (238, 182, 40)
MACHINE_DARK = (120, 92, 20)
TRACK = (70, 70, 74)
TIP = (255, 60, 60)
TARGET = (250, 222, 60)
ABOVE = (232, 74, 58)
ON = (60, 210, 90)
ON_FILL = (52, 112, 66)          # 평면도에서 목표면 ± 허용 안의 칸 (넓게 칠해지니 어둡게)
BELOW = (60, 120, 235)
DIM = (52, 58, 66)
NO_DATA = (36, 40, 46)
BOX = (112, 118, 128)            # 덤프 상자 강판
BOX_IN = (66, 70, 78)            # 빈 상자 바닥
BOX_SOIL = (178, 142, 104)       # 상자 안 흙
PAGE = (12, 14, 18)              # 그림 사이 바탕
TOP_GAP_PX = 6                   # 라이트바와 옆모습 사이


def image_sizes(profile: dict = I.REAL_GUIDE_PROFILE_VIEW, plan: dict = I.REAL_GUIDE_PLAN_VIEW,
                bar_w: int = 30) -> dict:
    """그림 크기 {이름: (폭, 높이)} px — render() 가 내는 배열과 같다 (창을 미리 짤 때)."""
    pw = int(round((profile["s"][1] - profile["s"][0]) * profile["px_per_m"]))
    ph = int(round((profile["z"][1] - profile["z"][0]) * profile["px_per_m"]))
    qw = int(round((plan["y"][1] - plan["y"][0]) * plan["px_per_m"]))
    qh = int(round((plan["x"][1] - plan["x"][0]) * plan["px_per_m"]))
    return dict(top=(bar_w + TOP_GAP_PX + pw, ph), plan=(qw, qh))


def link_frames(q, geom: K.ArmGeometry | None = None) -> dict:
    """관절각 [붐, 암, 버킷, 선회] → {링크: (R, p)} world — 링크 원점 = 그 링크의 핀(cab 은 선회축 지면 점). Isaac 이 읽는
    링크 자세와 같은 정의(kinematics.forward 와 같은 체인)."""
    g = K.geom_real() if geom is None else geom
    b, s, k, c = np.asarray(q, float).ravel()[:4]
    rot = g.base_rot @ K._rz(c)
    p = g.base_xyz + g.base_rot @ g.p_cab
    out = {"cab": (rot, p)}
    p = p + rot @ g.p_boom
    rot = rot @ K._ry(b)
    out["boom"] = (rot, p)
    p = p + rot @ g.p_stick
    rot = rot @ K._ry(s)
    out["stick"] = (rot, p)
    p = p + rot @ g.p_bucket
    rot = rot @ K._ry(k)
    out["bucket"] = (rot, p)
    return out


def design_surface(site: Site | None) -> np.ndarray | None:
    """목표면 높이 [nx, ny] (site.field 와 같은 격자). 없으면 None."""
    if site is None or site.kind not in ("trench", "cut"):
        return None
    d = np.zeros_like(site.field.h)
    if site.kind == "trench":
        xr, yr, depth = site.target
        d[site._mask(xr, yr)] = -float(depth)
    return d


def _yaw(R) -> float:
    R = np.asarray(R, float)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _rot2(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def _xz_to_world(R, p, xz) -> np.ndarray:
    """링크 좌표 옆모습 (x, z) → world."""
    xz = np.atleast_2d(np.asarray(xz, float))
    return np.asarray(p, float) + xz[:, :1] * R[:, 0] + xz[:, 1:2] * R[:, 2]


@dataclass
class GuideReading:
    """한 순간의 가이던스 값 (world, m). design_z = nan 이면 목표면 없음 → 기준(ref) = 지금 흙."""
    tip: np.ndarray                 # 날끝 가운데
    edge: np.ndarray                # (2, 3) 날 왼쪽·오른쪽 끝 (버킷 y ± 폭/2)
    axis: np.ndarray                # 선회축 지면 점 (base_link 원점)
    heading: np.ndarray             # 팔 방향 (수평 단위, world)
    across: np.ndarray              # 팔 평면 법선 (수평 단위, 왼쪽)
    ground_z: float                 # 날끝 밑 지금 흙 높이
    design_z: float                 # 날끝 밑 목표면 (nan = 없음)
    edge_ref: np.ndarray            # 날 왼·오 끝 − 그 밑 기준면(목표면, 없으면 흙)
    reach_m: float                  # 선회축 → 날끝 수평 거리 (팔 방향)
    tip_height_m: float             # 날끝 − 궤도 바닥(선회축 지면 점) 높이
    bucket_angle_deg: float         # 버킷 바닥판(뒤꿈치 → 날끝) 기울기, + = 날끝이 아래
    swing_deg: float                # 상부 − 하부 방향
    target_offset: np.ndarray | None   # 날끝 → 목표 범위 가장 가까운 점 (하부 좌표 앞, 왼) m. 안이면 (0, 0). 범위 없으면 None
    base_p: np.ndarray
    base_R: np.ndarray
    links: dict
    probe: np.ndarray = None        # 기준면과 비교하는 점: 날끝, 덤프 상자 위에선 버킷 최저점
    box_rim_z: float | None = None  # 버킷이 덤프 상자 위면 벽 위끝 높이 (상자 모드), 아니면 None

    def __post_init__(self):
        if self.probe is None:
            self.probe = self.tip

    @property
    def over_box(self) -> bool:
        return self.box_rim_z is not None

    @property
    def has_design(self) -> bool:
        return bool(np.isfinite(self.design_z))

    @property
    def ref_z(self) -> float:
        if self.over_box:
            return self.box_rim_z
        return self.design_z if self.has_design else self.ground_z

    @property
    def to_ref(self) -> float:
        """비교점 − 기준면 (+ = 위). 상자 모드 = 버킷 최저점이 벽 위끝보다 높은 만큼."""
        return float(self.probe[2] - self.ref_z)

    @property
    def to_ground(self) -> float:
        return float(self.tip[2] - self.ground_z)

    def state(self, tol: float = I.REAL_GUIDE_ON_GRADE_M) -> str:
        d = self.to_ref
        if self.over_box:                                # 상자 모드: 벽 위면 됐다(초록), 벽보다 낮으면 부딪힌다
            return "clear" if d >= 0 else "low"
        return "on" if abs(d) <= tol else ("above" if d > 0 else "below")

    def color(self, tol: float = I.REAL_GUIDE_ON_GRADE_M) -> tuple:
        return {"on": ON, "above": ABOVE, "below": BELOW, "clear": ON, "low": ABOVE}[self.state(tol)]

    def bar_index(self, steps=I.REAL_GUIDE_BAR_STEPS_M) -> int:
        """라이트바 칸: 0 = 맨 위(목표면보다 한참 위) … len(steps) = 목표면 … 2·len(steps) = 맨 아래.
        상자 모드: 벽 위면 가운데(초록), 벽보다 낮으면 그만큼 아래 칸."""
        d, n = self.to_ref, len(steps)
        if self.over_box and d >= 0:
            return n
        if abs(d) <= steps[0]:
            return n
        k = int(np.searchsorted(np.asarray(steps), abs(d), side="left"))   # 1..n
        return n - k if d > 0 else n + k


class GuidanceMonitor:
    """작업장(site, None = 흙 없음 평지 z 0) 하나의 가이던스 계산 + 그림."""

    def __init__(self, site: Site | None = None, bucket: BucketGeom | None = None):
        self.site = site
        self.f = None if site is None else site.field
        self.design = design_surface(site)
        self.b = BucketGeom.real() if bucket is None else bucket
        self.bucket_poly = bucket_polygon()

    # ── 높이 표본 ──────────────────────────────────────────────────────────
    def surface_z(self, x, y) -> np.ndarray:
        """지금 흙 높이 (칸 중심 사이 쌍선형, 범위 밖은 가장자리 값). 흙 없음 = 0."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        if self.f is None:
            return np.zeros(x.shape)
        return self._bilinear(self.f.h, x, y)

    def design_z(self, x, y) -> np.ndarray:
        """목표면 높이 (가장 가까운 칸 — 계단을 흐리지 않는다). 없으면 nan."""
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        if self.design is None:
            return np.full(x.shape, np.nan)
        return self._nearest(self.design, x, y)

    def floor_z(self, x, y) -> np.ndarray:
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        if self.f is None:
            return np.zeros(x.shape)
        return self._nearest(self.f.floor, x, y)

    def _nearest(self, arr, x, y):
        f = self.f
        i, j = f.index(x, y)
        return arr[np.clip(i, 0, arr.shape[0] - 1), np.clip(j, 0, arr.shape[1] - 1)]

    def _bilinear(self, arr, x, y):
        f = self.f
        u = (x - f.x0) / f.res - 0.5
        v = (y - f.y0) / f.res - 0.5
        nx, ny = arr.shape
        i0 = np.clip(np.floor(u).astype(int), 0, nx - 2)
        j0 = np.clip(np.floor(v).astype(int), 0, ny - 2)
        a = np.clip(u - i0, 0.0, 1.0)
        b = np.clip(v - j0, 0.0, 1.0)
        return ((1 - a) * (1 - b) * arr[i0, j0] + a * (1 - b) * arr[i0 + 1, j0]
                + (1 - a) * b * arr[i0, j0 + 1] + a * b * arr[i0 + 1, j0 + 1])

    # ── 읽기 ─────────────────────────────────────────────────────────────
    def read(self, base_p, base_R, links: dict) -> GuideReading:
        base_p = np.asarray(base_p, float)
        base_R = np.asarray(base_R, float)
        Rb, pb = links["bucket"]
        Rb, pb = np.asarray(Rb, float), np.asarray(pb, float)
        tip = pb + Rb @ I.REAL_P_TIP
        yb = Rb[:, 1]
        edge = np.stack([tip + yb * self.b.width / 2, tip - yb * self.b.width / 2])
        h = np.cross(yb, [0.0, 0.0, 1.0])               # 팔 방향 = 버킷 y × 위 (자세 0 에서 +x)
        h[2] = 0.0
        n = np.linalg.norm(h)
        heading = h / n if n > 1e-9 else np.r_[base_R[:2, 0], 0.0] / max(np.linalg.norm(base_R[:2, 0]), 1e-9)
        across = np.array([-heading[1], heading[0], 0.0])
        ground = float(self.surface_z(tip[0], tip[1]))
        design = float(self.design_z(tip[0], tip[1]))
        ref_e = self.design_z(edge[:, 0], edge[:, 1])
        if not np.isfinite(design):
            ref_e = self.surface_z(edge[:, 0], edge[:, 1])
        d = tip - base_p
        heel_to_tip = Rb @ np.array([-self.b.blade_dir[0], 0.0, -self.b.blade_dir[1]])
        angle = float(np.degrees(np.arctan2(-heel_to_tip[2], np.hypot(heel_to_tip[0], heel_to_tip[1]))))
        swing = float(np.degrees((_yaw(links["cab"][0]) - _yaw(base_R) + np.pi) % (2 * np.pi) - np.pi))
        Pw = _xz_to_world(Rb, pb, self.bucket_poly)
        low = Pw[np.argmin(Pw[:, 2])]
        box = None if self.site is None else self.site.box
        rim = None
        if box is not None:
            (oua, oub), (ova, ovb) = box.outer
            m = 0.02                                     # 버킷 최저점이 상자 테두리(+2 cm) 위면 상자 모드 (상자 좌표)
            u, v = box.to_local(low[0], low[1])
            if oua - m <= u <= oub + m and ova - m <= v <= ovb + m:
                rim = box.rim_z
        offset = None
        if self.site is not None and self.site.target is not None:
            (xa, xb), (ya, yb_), _ = self.site.target
            near = np.array([np.clip(tip[0], xa, xb), np.clip(tip[1], ya, yb_)])
            offset = _rot2(_yaw(base_R)).T @ (near - tip[:2])          # world → 하부 (앞, 왼)
        return GuideReading(tip=tip, edge=edge, axis=base_p.copy(), heading=heading, across=across, ground_z=ground,
                            design_z=design, edge_ref=edge[:, 2] - np.asarray(ref_e, float),
                            reach_m=float(d[:2] @ heading[:2]), tip_height_m=float(d[2]),
                            bucket_angle_deg=angle, swing_deg=swing, target_offset=offset,
                            base_p=base_p, base_R=base_R, links=links,
                            probe=low.copy() if rim is not None else tip, box_rim_z=rim)

    # ── 글 ──────────────────────────────────────────────────────────────
    def headline(self, r: GuideReading, tol: float = I.REAL_GUIDE_ON_GRADE_M) -> tuple[str, str, tuple]:
        """(큰 글씨 한 줄, 작은 도움말, RGB). 목표면 있으면 목표면 기준, 없으면 흙 기준.
        (Kit 한글 글꼴에 화살표 ↑↓ 가 없어 '?' 로 나왔다 — 글자로 쓴다.)"""
        d, st = r.to_ref, r.state(tol)
        if r.over_box:
            if st == "clear":
                return f"덤프 상자 위 — 벽 위로 {d * 100:.1f} cm", "버킷을 펴서(A) 쏟기", r.color(tol)
            return f"덤프 상자 벽보다 {-d * 100:.1f} cm 낮음", "붐을 올리기(E) — 벽에 부딪힘", r.color(tol)
        if r.has_design:
            if st == "on":
                return f"목표면 도달 {d * 100:+.1f} cm", f"허용 {tol * 100:.0f} cm 안 — 이 높이로 고르기", ON
            if st == "above":
                return f"목표면 위 {d * 100:.1f} cm", "날끝을 더 내려 팔 수 있음", ABOVE
            return f"목표면 아래 {-d * 100:.1f} cm", "과굴착 — 날끝을 올리기", BELOW
        if st == "on":
            return f"흙에 닿음 {d * 100:+.1f} cm", "목표면 없음 — 지금 흙 기준", ON
        if st == "above":
            return f"흙 위 {d * 100:.1f} cm", "목표면 없음 — 지금 흙 기준", ABOVE
        return f"흙 속 {-d * 100:.1f} cm", "목표면 없음 — 지금 흙 기준", BELOW

    def details(self, r: GuideReading) -> str:
        ref = "목표면" if r.has_design else "흙"
        lines = [f"날 왼 / 오   {r.edge_ref[0] * 100:+.1f} / {r.edge_ref[1] * 100:+.1f} cm  ({ref} 기준)"]
        if r.has_design:
            g = r.to_ground
            lines.append(f"지금 흙      날끝 {'흙 위' if g > 0 else '흙 속'} {abs(g) * 100:.1f} cm · 남은 흙 "
                         f"{max(r.ground_z - r.design_z, 0.0) * 100:.1f} cm")
        lines.append(f"날끝         거리 {r.reach_m:.2f} m · 높이 {r.tip_height_m * 100:+.1f} cm (궤도 바닥)")
        lines.append(f"버킷 바닥    {r.bucket_angle_deg:+.0f}° (+ = 날끝 아래) · 선회 {r.swing_deg:+.0f}°")
        box = None if self.site is None else self.site.box
        if box is not None:
            v, c = box.volume(), box.capacity
            lines.append(f"덤프 상자    {v * 1e3:.1f} / {c * 1e3:.1f} L ({v / c * 100:.0f} %)"
                         + (f" · 넘침 {box.overflow_m3 * 1e3:.1f} L" if box.overflow_m3 > 1e-6 else ""))
            if box.trucks:
                lines.append(f"보낸 트럭    {box.trucks} 대 · {box.shipped_m3 * 1e3:.1f} L")
        if r.target_offset is not None:
            fw, lf = r.target_offset
            if abs(fw) < 1e-9 and abs(lf) < 1e-9:
                lines.append("목표 범위    안")
            else:
                parts = []
                if abs(fw) > 1e-9:
                    parts.append(f"{'앞' if fw > 0 else '뒤'} {abs(fw) * 100:.0f} cm")
                if abs(lf) > 1e-9:
                    parts.append(f"{'왼' if lf > 0 else '오른'}쪽 {abs(lf) * 100:.0f} cm")
                lines.append("목표 범위    밖 — " + " · ".join(parts))
        return "\n".join(lines)

    # ── 그림 ─────────────────────────────────────────────────────────────
    def render_profile(self, r: GuideReading, view: dict = I.REAL_GUIDE_PROFILE_VIEW,
                       tol: float = I.REAL_GUIDE_ON_GRADE_M) -> np.ndarray:
        """옆모습 RGBA [H, W, 4] — 가로 = 선회축에서 팔 방향 거리 s, 세로 = world z (같은 축척)."""
        cv = Raster(view["s"], view["z"], view["px_per_m"], BG)
        _grid(cv, 0.1)
        s = cv.u_centers()                                   # 열마다 s
        off = (r.tip - r.axis)[:2] @ r.across[:2]            # 날끝을 지나는 단면
        xy = r.axis[:2] + off * r.across[:2] + s[:, None] * r.heading[:2]
        surf = self.surface_z(xy[:, 0], xy[:, 1])
        des = self.design_z(xy[:, 0], xy[:, 1])
        if self.f is not None:
            fl = self.floor_z(xy[:, 0], xy[:, 1])
            cv.columns(surf, np.full_like(surf, -np.inf), SOIL)
            cv.columns(np.minimum(surf, fl), np.full_like(surf, -np.inf), FLOOR)
        else:
            cv.columns(surf, np.full_like(surf, -np.inf), SOIL)
        if self.design is not None:
            cv.columns(surf, des, CUT)                       # 목표면 위의 흙 (surf > des 인 열만 채워진다)
            cv.columns(des, surf, OVER, alpha=0.75)          # 목표면 아래 빈 곳
        cv.polyline(np.c_[s, surf], SOIL_LINE, 2.0)
        if self.design is not None:
            cv.polyline(np.c_[s, des], DESIGN, 3.0)
        self._profile_box(cv, xy)

        def sz(P):
            P = np.atleast_2d(P)
            return np.c_[(P[:, :2] - r.axis[:2]) @ r.heading[:2], P[:, 2]]
        # 궤도 (하부 바닥 네 모서리를 팔 방향으로 투영)
        cx, L, g, w = I.REAL_TRACK_CENTER_X_M, I.REAL_TRACK_LENGTH_M, I.REAL_TRACK_GAUGE_M, I.REAL_TRACK_SHOE_WIDTH_M
        corners = np.array([[cx + a * L / 2, b * (g + w) / 2, 0.0] for a in (-1, 1) for b in (-1, 1)])
        cw = r.base_p + corners @ r.base_R.T
        ss = sz(cw)[:, 0]
        zb = float(r.base_p[2])
        cv.fill_poly([(ss.min(), zb), (ss.max(), zb), (ss.max(), zb + I.REAL_TRACK_HEIGHT_M),
                      (ss.min(), zb + I.REAL_TRACK_HEIGHT_M)], TRACK)
        L_ = r.links
        for name, prof in (("cab", I.REAL_UPPER_PROFILE), ("boom", I.REAL_BOOM_PROFILE),
                           ("stick", I.REAL_STICK_PROFILE), ("bucket", self.bucket_poly)):
            R_, p_ = L_[name]
            P = sz(_xz_to_world(np.asarray(R_, float), p_, prof))
            cv.fill_poly(P, MACHINE, alpha=0.9)
            cv.polyline(P, MACHINE_DARK, 1.5, closed=True)
        for name in ("boom", "stick", "bucket"):
            cv.disc(sz(L_[name][1])[0], 3.0, MACHINE_DARK)
        t = sz(r.probe)[0]
        col = r.color(tol)
        cv.line(t, (t[0], r.ref_z), col, 3.0)                # 비교점(날끝 / 상자 위에선 버킷 최저점) ↔ 기준면 막대
        cv.line((t[0] - 0.03, r.ref_z), (t[0] + 0.03, r.ref_z), col, 2.0)
        cv.disc(sz(r.tip)[0], 4.5, TIP)
        return cv.img

    def render_plan(self, r: GuideReading, view: dict = I.REAL_GUIDE_PLAN_VIEW,
                    tol: float = I.REAL_GUIDE_ON_GRADE_M, full: float = I.REAL_GUIDE_CUTFILL_FULL_M) -> np.ndarray:
        """평면도 RGBA — 하부 좌표(위 = 하부 앞 x, 오른쪽 = −y), 선회축 원점."""
        (xa, xb), (ya, yb) = view["x"], view["y"]
        cv = Raster((-yb, -ya), (xa, xb), view["px_per_m"], BG)
        u, v = np.meshgrid(cv.u_centers(), cv.v_centers())   # [H, W]
        bx, by = v, -u
        yaw = _yaw(r.base_R)
        c, s_ = np.cos(yaw), np.sin(yaw)
        X = r.base_p[0] + c * bx - s_ * by
        Y = r.base_p[1] + s_ * bx + c * by
        img = cv.img[..., :3]
        if self.f is None:
            img[:] = (78, 88, 78)
        else:
            f = self.f
            i, j = f.index(X, Y)
            inside = (i >= 0) & (i < f.shape[0]) & (j >= 0) & (j < f.shape[1])
            ii, jj = np.clip(i, 0, f.shape[0] - 1), np.clip(j, 0, f.shape[1] - 1)
            h = f.h[ii, jj]
            if self.design is not None:
                diff = h - self.design[ii, jj]
                img[:] = ON_FILL
                for m, c0, c1 in (((diff > tol) & inside, (214, 160, 112), CUT),
                                  ((diff < -tol) & inside, (150, 186, 230), OVER)):
                    if m.any():
                        t = np.clip((np.abs(diff[m]) - tol) / max(full - tol, 1e-9), 0.0, 1.0)[:, None]
                        img[m] = _lerp(c0, c1, t).astype(np.uint8)
            else:                                            # 목표면 없음: 높이 음영
                lo, hi = float(np.percentile(f.h, 1)), float(np.percentile(f.h, 99))
                t = np.clip((h - lo) / max(hi - lo, 1e-6), 0.0, 1.0)[..., None]
                img[:] = _lerp((70, 54, 40), (210, 178, 136), t).astype(np.uint8)
            img[~inside] = NO_DATA
        self._plan_box(img, X, Y)
        _grid(cv, 0.1, alpha=0.35)

        def uv(pb):                                          # 하부 좌표 (x, y) → 그림 (u, v)
            pb = np.atleast_2d(pb)
            return np.c_[-pb[:, 1], pb[:, 0]]

        def from_world(P):
            P = np.atleast_2d(np.asarray(P, float))[:, :2] - r.base_p[:2]
            return uv(P @ _rot2(yaw))                        # world → 하부: Rᵀ d  (행벡터 d R)
        if self.site is not None and self.site.target is not None:
            (txa, txb), (tya, tyb), _ = self.site.target
            cv.polyline(from_world([(txa, tya), (txb, tya), (txb, tyb), (txa, tyb)]), TARGET, 2.0, closed=True)
        cx, L, g, w = I.REAL_TRACK_CENTER_X_M, I.REAL_TRACK_LENGTH_M, I.REAL_TRACK_GAUGE_M, I.REAL_TRACK_SHOE_WIDTH_M
        for side in (1, -1):
            yc = side * g / 2
            cv.fill_poly(uv([(cx - L / 2, yc - w / 2), (cx + L / 2, yc - w / 2), (cx + L / 2, yc + w / 2),
                             (cx - L / 2, yc + w / 2)]), TRACK, alpha=0.9)
        sw = np.radians(r.swing_deg)
        up = I.REAL_UPPER_PROFILE[:, 0]
        hw = I.REAL_UPPER_HALF_WIDTH_M
        box = np.array([(up.min(), -hw), (up.max(), -hw), (up.max(), hw), (up.min(), hw)]) @ _rot2(sw).T
        cv.fill_poly(uv(box), MACHINE, alpha=0.45)
        cv.polyline(uv(box), MACHINE_DARK, 1.5, closed=True)
        tip_uv = from_world(r.tip)[0]
        cv.line(uv([(0.0, 0.0)])[0], tip_uv, MACHINE, 3.0)
        col = r.color(tol)
        e = from_world(r.edge)
        cv.line(e[0], e[1], (20, 20, 20), 6.0)
        cv.line(e[0], e[1], col, 4.0)
        cv.disc(uv([(0.0, 0.0)])[0], 3.0, MACHINE_DARK)
        cv.disc(tip_uv, 3.5, TIP)
        return cv.img

    def _profile_box(self, cv: "Raster", xy: np.ndarray):
        """옆모습 열(xy = 열마다 단면 위 점) 중 덤프 상자를 지나는 열: 바닥판·벽(높이 = 그 벽 위끝)·상자 안 흙."""
        box = None if self.site is None else self.site.box
        if box is None:
            return
        x, y = box.to_local(xy[:, 0], xy[:, 1])          # 상자 좌표 (u 긴 변, v 폭)
        (oxa, oxb), (oya, oyb) = box.outer
        out = (x > oxa) & (x < oxb) & (y > oya) & (y < oyb)
        if not out.any():
            return
        inner = out & (x >= box.x[0]) & (x < box.x[1]) & (y >= box.y[0]) & (y < box.y[1])
        nan = np.full(len(x), np.nan)
        wall_top = np.where(x < box.x[0], box.rim("back"), np.where(x >= box.x[1], box.rim("front"), box.rim_z))
        cv.columns(np.where(out & ~inner, wall_top, nan), np.where(out & ~inner, 0.0, nan), BOX)
        cv.columns(np.where(out, box.floor_z, nan), np.where(out, 0.0, nan), BOX)
        bf = box.field
        i, j = bf.index(x, y)
        h = bf.h[np.clip(i, 0, bf.shape[0] - 1), np.clip(j, 0, bf.shape[1] - 1)]
        cv.columns(np.where(inner, h, nan), np.where(inner, box.floor_z, nan), BOX_SOIL)

    def _plan_box(self, img: np.ndarray, X: np.ndarray, Y: np.ndarray):
        """평면도 픽셀(world X, Y) 중 덤프 상자: 벽·바닥 회색, 상자 안 흙은 높을수록 밝게."""
        box = None if self.site is None else self.site.box
        if box is None:
            return
        X, Y = box.to_local(X, Y)                        # 상자 좌표 (u 긴 변, v 폭)
        (oxa, oxb), (oya, oyb) = box.outer
        out = (X > oxa) & (X < oxb) & (Y > oya) & (Y < oyb)
        if not out.any():
            return
        img[out] = BOX
        inner = (X >= box.x[0]) & (X < box.x[1]) & (Y >= box.y[0]) & (Y < box.y[1])
        bf = box.field
        i, j = bf.index(X[inner], Y[inner])
        d = bf.h[np.clip(i, 0, bf.shape[0] - 1), np.clip(j, 0, bf.shape[1] - 1)] - box.floor_z
        t = np.clip(d / (box.rim_z - box.floor_z + 0.05), 0.0, 1.0)[:, None]
        col = _lerp(np.array(BOX_SOIL) * 0.6, BOX_SOIL, t)
        img[inner] = np.where((d < 2e-4)[:, None], BOX_IN, col).astype(np.uint8)

    def render_bar(self, r: GuideReading, height: int, width: int = 30,
                   steps=I.REAL_GUIDE_BAR_STEPS_M) -> np.ndarray:
        """라이트바 RGBA [height, width, 4] — 위 칸 = 날끝이 기준면보다 위."""
        img = np.zeros((height, width, 4), np.uint8)
        img[..., :3] = BG
        img[..., 3] = 255
        lit = r.bar_index(steps)
        n = BAR_CELLS
        gap = 4
        cell = (height - gap * (n + 1)) / n
        mid = len(steps)
        for k in range(n):
            col = ABOVE if k < mid else (ON if k == mid else BELOW)
            if k != lit:
                col = _lerp(DIM, col, 0.18)
            r0 = int(round(gap + k * (cell + gap)))
            r1 = int(round(gap + k * (cell + gap) + cell))
            img[r0:r1, 3:width - 3, :3] = col
        return img

    def legend(self) -> str:
        if self.design is None:
            return ("목표면 없음 — 지금 흙 기준. 평면도 색 = 흙 높이(밝을수록 높다) · 격자 10 cm"
                    if self.f is not None else "목표면 없음 — 지면(z 0) 기준 · 격자 10 cm")
        return (f"빨강 = 목표면 위의 흙(더 팔 곳) · 초록 = 목표면 위아래 {I.REAL_GUIDE_ON_GRADE_M * 100:.0f} cm 안 · "
                "파랑 = 목표보다 깊음" + (" · 노란 테두리 = 목표 범위" if self.site.target is not None else "")
                + " · 격자 10 cm")

    def render(self, r: GuideReading) -> dict:
        """{'top': [라이트바 | 옆모습], 'plan': 평면도} RGBA."""
        prof = self.render_profile(r)
        bar = self.render_bar(r, prof.shape[0])
        gap = np.zeros((prof.shape[0], TOP_GAP_PX, 4), np.uint8)
        gap[..., :3] = PAGE
        gap[..., 3] = 255
        return dict(top=np.concatenate([bar, gap, prof], axis=1), plan=self.render_plan(r))

    @staticmethod
    def sheet(imgs: dict, pad: int = 6) -> np.ndarray:
        """한 장으로 (저장용): [라이트바 | 옆모습] 위, 평면도 아래."""
        top, plan = imgs["top"], imgs["plan"]
        W = max(top.shape[1], plan.shape[1]) + 2 * pad
        H = top.shape[0] + plan.shape[0] + 3 * pad
        out = np.zeros((H, W, 4), np.uint8)
        out[..., :3] = PAGE
        out[..., 3] = 255
        out[pad:pad + top.shape[0], pad:pad + top.shape[1]] = top
        y = 2 * pad + top.shape[0]
        out[y:y + plan.shape[0], pad:pad + plan.shape[1]] = plan
        return out


# ─────────────────────────────────────────────────────────────────────
#  numpy 래스터 (선·다각형·원·열 채우기) — 그림 좌표 (u 오른쪽, v 위) m
# ─────────────────────────────────────────────────────────────────────
def _lerp(a, b, t):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a + (b - a) * t


class Raster:
    def __init__(self, u_range, v_range, px_per_m: float, bg=BG):
        self.u0, self.u1 = map(float, u_range)
        self.v0, self.v1 = map(float, v_range)
        self.k = float(px_per_m)
        self.w = int(round((self.u1 - self.u0) * self.k))
        self.h = int(round((self.v1 - self.v0) * self.k))
        self.img = np.empty((self.h, self.w, 4), np.uint8)
        self.img[..., :3] = bg
        self.img[..., 3] = 255

    def u_centers(self) -> np.ndarray:
        return self.u0 + (np.arange(self.w) + 0.5) / self.k

    def v_centers(self) -> np.ndarray:
        return self.v1 - (np.arange(self.h) + 0.5) / self.k

    def px(self, uv) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, float))
        return np.c_[(uv[:, 0] - self.u0) * self.k, (self.v1 - uv[:, 1]) * self.k]

    def _window(self, P, pad):
        P = P[np.isfinite(P).all(1)]
        if not len(P):
            return None
        c0 = max(int(np.floor(P[:, 0].min() - pad)), 0)
        c1 = min(int(np.ceil(P[:, 0].max() + pad)) + 1, self.w)
        r0 = max(int(np.floor(P[:, 1].min() - pad)), 0)
        r1 = min(int(np.ceil(P[:, 1].max() + pad)) + 1, self.h)
        if c0 >= c1 or r0 >= r1:
            return None
        # Broadcast the two pixel axes. The moving worksite monitor draws
        # many overlapping windows per frame, often over long thin links.
        cc = np.arange(c0, c1)[None, :] + 0.5
        rr = np.arange(r0, r1)[:, None] + 0.5
        return (slice(r0, r1), slice(c0, c1)), cc, rr

    def _paint(self, sl, mask, color, alpha):
        if not mask.any():
            return
        sub = self.img[sl[0], sl[1], :3]
        c = np.asarray(color, float)
        if alpha >= 1.0:
            sub[mask] = c.astype(np.uint8)
        else:
            sub[mask] = np.round(sub[mask] * (1.0 - alpha) + c * alpha).astype(np.uint8)

    def fill_poly(self, uv, color, alpha: float = 1.0):
        """다각형 채우기 (짝홀 규칙)."""
        P = self.px(uv)
        win = self._window(P, 1.0)
        if win is None:
            return
        sl, cc, rr = win
        inside = np.zeros((rr.size, cc.size), bool)
        x, y = P[:, 0], P[:, 1]
        for xa, ya, xb, yb in zip(x, y, np.roll(x, -1), np.roll(y, -1)):
            if ya == yb:
                continue
            cross = (ya > rr) != (yb > rr)
            xi = xa + (rr - ya) * (xb - xa) / (yb - ya)
            inside ^= cross & (cc < xi)
        self._paint(sl, inside, color, alpha)

    def line(self, a, b, color, width: float = 2.0, alpha: float = 1.0):
        P = self.px(np.vstack([np.asarray(a, float), np.asarray(b, float)]))
        if not np.isfinite(P).all():
            return
        win = self._window(P, width)
        if win is None:
            return
        sl, cc, rr = win
        d = P[1] - P[0]
        L2 = float(d @ d)
        t = np.clip(((cc - P[0, 0]) * d[0] + (rr - P[0, 1]) * d[1]) / max(L2, 1e-9), 0.0, 1.0)
        dist = np.hypot(cc - (P[0, 0] + t * d[0]), rr - (P[0, 1] + t * d[1]))
        self._paint(sl, dist <= width / 2, color, alpha)

    def polyline(self, uv, color, width: float = 2.0, alpha: float = 1.0, closed: bool = False):
        uv = np.atleast_2d(np.asarray(uv, float))
        pts = np.vstack([uv, uv[:1]]) if closed else uv
        if len(pts) > 64:                                    # 긴 선(열마다 표본): 한 번에 — 점-선분 거리 대신 세로 띠
            self._polyline_dense(pts, color, width, alpha)
            return
        P = self.px(pts)
        if not np.isfinite(P).all():
            return
        win = self._window(P, width)
        if win is None:
            return
        sl, cc, rr = win
        # Visit only each edge's bounding rectangle. Accumulate a single
        # mask to blend joints and closed corners exactly once.
        mask = np.zeros((rr.size, cc.size), bool)
        offset = np.array([sl[1].start, sl[0].start])
        start = np.maximum(0, np.floor(np.minimum(P[:-1], P[1:]) - width).astype(int) - offset)
        stop = np.ceil(np.maximum(P[:-1], P[1:]) + width).astype(int) + 1 - offset
        for p0, p1, (x0, y0), (x1, y1) in zip(P[:-1], P[1:], start, stop):
            if x1 <= 0 or y1 <= 0 or x0 >= cc.size or y0 >= rr.size:
                continue
            x, y = cc[:, x0:x1], rr[y0:y1]
            d = p1 - p0
            t = np.clip(((x - p0[0]) * d[0] + (y - p0[1]) * d[1]) / max(float(d @ d), 1e-9), 0.0, 1.0)
            mask[y0:y1, x0:x1] |= np.hypot(x - (p0[0] + t * d[0]), y - (p0[1] + t * d[1])) <= width / 2
        self._paint(sl, mask, color, alpha)

    def _polyline_dense(self, uv, color, width, alpha):
        """열마다 한 점인 선 (옆모습 흙·목표면): 이웃 열 사이 세로 범위 + 두께. 계단도 세로로 이어진다."""
        P = self.px(uv)
        rows = np.arange(self.h)[:, None] + 0.5
        y = P[:, 1]
        ok = np.isfinite(y)
        lo = np.minimum(y, np.r_[y[1:], y[-1:]])
        hi = np.maximum(y, np.r_[y[1:], y[-1:]])
        lo = np.minimum(lo, np.r_[y[:1], y[:-1]])
        hi = np.maximum(hi, np.r_[y[:1], y[:-1]])
        cols = np.clip(np.round(P[:, 0] - 0.5).astype(int), 0, self.w - 1)
        mask = np.zeros((self.h, self.w), bool)
        sel = ok & np.isfinite(lo) & np.isfinite(hi)
        m = (rows >= lo[sel] - width / 2) & (rows <= hi[sel] + width / 2)
        mask[:, cols[sel]] |= m
        self._paint((slice(0, self.h), slice(0, self.w)), mask, color, alpha)

    def disc(self, c, r_px: float, color, alpha: float = 1.0):
        P = self.px(c)
        win = self._window(P, r_px + 1)
        if win is None:
            return
        sl, cc, rr = win
        self._paint(sl, np.hypot(cc - P[0, 0], rr - P[0, 1]) <= r_px, color, alpha)

    def columns(self, top, bottom, color, alpha: float = 1.0):
        """열마다 bottom < v ≤ top 을 채운다 (top, bottom = 열 수 길이 m, nan 이면 그 열 없음)."""
        v = self.v_centers()[:, None]
        top, bottom = np.asarray(top, float)[None, :], np.asarray(bottom, float)[None, :]
        with np.errstate(invalid="ignore"):
            mask = (v <= top) & (v > bottom)
        self._paint((slice(0, self.h), slice(0, self.w)), mask, color, alpha)


def _grid(cv: Raster, step: float, alpha: float = 1.0):
    """step m 격자 (원점 0 을 지나게, 1 px 선)."""
    def on(c):
        return np.abs(c - np.round(c / step) * step) < 0.5 / cv.k
    mask = on(cv.u_centers())[None, :] | on(cv.v_centers())[:, None]
    cv._paint((slice(0, cv.h), slice(0, cv.w)), mask, GRID, alpha)


def png_bytes(img: np.ndarray) -> bytes:
    """RGBA/RGB uint8 [H, W, C] → PNG (표준 라이브러리 zlib 만)."""
    img = np.ascontiguousarray(img, np.uint8)
    h, w, c = img.shape
    ctype = {3: 2, 4: 6}[c]
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
