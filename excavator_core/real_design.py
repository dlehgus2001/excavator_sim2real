"""
real_design.py — 실기 모형(Fumotec PC-490 = Komatsu PC490LC 1:14.5)의 **보이는 형상** (순수 numpy).

충돌·질량(real_shape.real_link_meshes)·운동학과 별개인 그림이다. 실제 PC490LC-11 의 생김새를 따라 부품을 만든다.
v3 (11-18): Codex(gpt-6-astra, effort high) 읽기 전용 디자인 검토 14 항목을 반영 — 노란 아래 엔진룸 + 어두운 위 덮개,
층 없는 매끈한 카운터웨이트, 두 단 오른쪽 탱크·난간·계단, 창틀·문 이음·손잡이·거울·작업등·후미등이 있는 운전실, 실린더 귀·
받침, 버킷 귀에 H 링크 핀, 매끈한 버킷 등판·깊은 입·가늘어지는 톱니, 슈 3 줄 리브·체인 레일·큰 롤러·구동륜 덮개·느슨한 위쪽
궤도, 붐 위 배관 4 줄과 클램프, 보이는 선회 베어링. 엔진룸·운전실 겹침, 뒤집힌 펌프룸 상자, 앞유리를 뚫던 와이퍼, 지면 아래로
들어가던 그라우저를 고쳤다. 꼬리 반경만 검토 제안(사양 25 cm)을 따르지 않았다(interface.REAL_DESIGN_GEOM 주석).
치수: 사양서 값은 interface ([SPEC] ÷ 14.5), 나머지는 사진 비율·검토 제안 [추정]. 상표 글씨·로고는 넣지 않는다.
(움직이는 것 — 유압 실린더·버킷 링크 장치 — 는 real_shape.hyd_cylinder_segments / bucket_linkage 로 sim 이 매 step 그린다)
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import interface as I
from . import real_shape as RS

C = I.REAL_COLORS
D = I.REAL_DESIGN
G = I.REAL_DESIGN_GEOM


# ─────────────────────────────────────────────────────────────────────
#  기하 도구
# ─────────────────────────────────────────────────────────────────────
def fillet(poly, r, n=3):
    """다각형 꼭짓점을 반경 ≈ r 로 둥글린다 (2 차 베지어, 모서리 길이의 45 % 까지)."""
    p = RS._ccw(poly)
    out = []
    for i in range(len(p)):
        a, b, c = p[i - 1], p[i], p[(i + 1) % len(p)]
        d1, d2 = np.linalg.norm(a - b), np.linalg.norm(c - b)
        t = min(r, 0.45 * d1, 0.45 * d2)
        if t < 1e-5:
            out.append(b)
            continue
        p0, p2 = b + (a - b) * t / d1, b + (c - b) * t / d2
        for s in np.linspace(0, 1, n + 2):
            out.append((1 - s) ** 2 * p0 + 2 * (1 - s) * s * b + s ** 2 * p2)
    return RS._clean(np.array(out))


def smooth(points, n):
    """점들을 지나는 Catmull-Rom 곡선 n 점 (양 끝점 그대로)."""
    p = np.asarray(points, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    seg = len(p) - 1
    out = []
    for t in np.linspace(0, seg, n):
        i = min(int(t), seg - 1)
        u = t - i
        p0, p1, p2, p3 = q[i], q[i + 1], q[i + 2], q[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    return np.array(out)


def offset_in(poly, d):
    """반시계 다각형을 안쪽으로 d (꼭짓점 마이터, 과하게 뾰족한 곳은 2 배로 제한)."""
    p = RS._ccw(poly)
    e_prev = p - np.roll(p, 1, axis=0)
    e_next = np.roll(p, -1, axis=0) - p
    n1 = np.c_[-e_prev[:, 1], e_prev[:, 0]] / np.linalg.norm(e_prev, axis=1, keepdims=True)
    n2 = np.c_[-e_next[:, 1], e_next[:, 0]] / np.linalg.norm(e_next, axis=1, keepdims=True)
    m = n1 + n2
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    cos = np.clip((m * n2).sum(1, keepdims=True), 0.5, 1.0)
    return p + m * d / cos


def loft(rings, cap_drop: int):
    """같은 꼭짓점 수의 3D 고리들을 차례로 잇는 닫힌 메시. 뚜껑은 좌표 cap_drop 을 뺀 2D 로 삼각 분할한다.
    뚜껑·옆면 방향은 각각 바깥 쪽으로 맞춘다(덜어 낸 축에 따라 2D 회전 방향의 손이 바뀐다)."""
    rings = [np.asarray(r, float) for r in rings]
    n = len(rings[0])
    keep = [k for k in range(3) if k != cap_drop]
    V = np.vstack(rings)

    def cap(r):
        p2 = r[:, keep]
        area = 0.5 * np.sum(p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1])
        if area > 0:
            return RS.triangulate(p2)
        t = RS.triangulate(p2[::-1])
        return (n - 1) - t

    def orient(tris, outward):
        """삼각형 묶음의 법선 합이 outward 쪽이 되게."""
        a, b, c = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
        return tris if np.cross(b - a, c - a).sum(0) @ outward >= 0 else tris[:, [0, 2, 1]]
    m = len(rings)
    c0, c1, cl, cp = rings[0].mean(0), rings[1].mean(0), rings[-1].mean(0), rings[-2].mean(0)
    T = [orient(cap(rings[0]), c0 - c1), orient(cap(rings[-1]) + (m - 1) * n, cl - cp)]
    for k in range(m - 1):
        o0, o1 = k * n, (k + 1) * n
        side = []
        for i in range(n):
            j = (i + 1) % n
            side += [(o0 + i, o0 + j, o1 + j), (o0 + i, o1 + j, o1 + i)]
        side = np.array(side)
        a, b, c = V[side[:, 0]], V[side[:, 1]], V[side[:, 2]]
        radial = (a + b + c) / 3 - 0.5 * (rings[k].mean(0) + rings[k + 1].mean(0))
        T.append(side if (np.cross(b - a, c - a) * radial).sum() >= 0 else side[:, [0, 2, 1]])
    return V, np.vstack(T)


def bevel_extrude(poly, y0, y1, bevel=None):
    """(x, z) 다각형을 y 로 밀되 양 끝 모서리를 bevel 만큼 깎는다."""
    b = D["bevel"] if bevel is None else bevel
    y0, y1 = min(y0, y1), max(y0, y1)
    p = RS._ccw(poly)
    if b <= 0 or y1 - y0 < 3 * b:
        return RS.extrude(p, y0, y1)
    q = offset_in(p, b)
    rings = [np.c_[r[:, 0], np.full(len(r), y), r[:, 1]] for r, y in ((q, y0), (p, y0 + b), (p, y1 - b), (q, y1))]
    return loft(rings, cap_drop=1)


def bevel_box(lo, hi, bevel=None):
    """모서리를 깎은 상자. 범위를 거꾸로 주면 예외 (검토 11-18: 뒤집힌 상자가 음의 bevel 로 커졌다)."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    if not (x1 > x0 and y1 > y0 and z1 > z0):
        raise ValueError(f"bevel_box 범위가 거꾸로다: {lo} {hi}")
    b = D["bevel"] if bevel is None else bevel
    b = max(0.0, min(b, 0.3 * (x1 - x0), 0.3 * (z1 - z0), 0.3 * (y1 - y0)))
    rect = np.array([(x0 + b, z0), (x1 - b, z0), (x1, z0 + b), (x1, z1 - b), (x1 - b, z1), (x0 + b, z1), (x0, z1 - b),
                     (x0, z0 + b)]) if b > 0 else np.array([(x0, z0), (x1, z0), (x1, z1), (x0, z1)])
    return bevel_extrude(rect, y0, y1, b)


def panel(lo, hi):
    """얇은 판 (bevel 없이)."""
    return RS.box(lo, hi)


def tube(a, b, r, n=10):
    """a → b 원기둥 메시 (임의 방향, 뚜껑 포함)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = (b - a) / np.linalg.norm(b - a)
    t = np.cross(u, [0, 0, 1.0]) if abs(u[2]) < 0.9 else np.cross(u, [1.0, 0, 0])
    t /= np.linalg.norm(t)
    w = np.cross(u, t)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(ang)[:, None] * t + np.sin(ang)[:, None] * w
    V = np.vstack([a + r * ring, b + r * ring, a, b])
    T = []
    for i in range(n):
        j = (i + 1) % n
        T += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    T = np.array(T)
    if RS.signed_volume(V - V.mean(0), T) < 0:
        T = T[:, [0, 2, 1]]
    return V, T


def polyline_tube(points, r, n=8):
    pts = np.asarray(points, float)
    return RS.merge(*[tube(pts[i], pts[i + 1], r, n) for i in range(len(pts) - 1)])


def rot_y_box(cx, cz, angle, lx, lz, y0, y1):
    """팔 평면에서 각 angle 로 돌린 직사각형(길이 lx, 두께 lz)을 y 로 민 상자."""
    c, s = np.cos(angle), np.sin(angle)
    loc = np.array([(-lx / 2, -lz / 2), (lx / 2, -lz / 2), (lx / 2, lz / 2), (-lx / 2, lz / 2)])
    return RS.extrude(np.c_[cx + loc[:, 0] * c - loc[:, 1] * s, cz + loc[:, 0] * s + loc[:, 1] * c], y0, y1)


def gear(r_out, r_in, teeth, cx, cz, y0, y1):
    a = np.linspace(0, 2 * np.pi, 4 * teeth, endpoint=False)
    rr = np.where((np.arange(4 * teeth) % 4) < 2, r_out, r_in)
    return RS.extrude(np.c_[cx + rr * np.cos(a), cz + rr * np.sin(a)], y0, y1)


def profile_top(poly, x):
    """다각형을 세로선 x 로 자른 가장 높은 z."""
    p = np.asarray(poly, float)
    zs = []
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        if (a[0] - x) * (b[0] - x) <= 0 and a[0] != b[0]:
            zs.append(a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0]))
    return max(zs) if zs else None


def profile_mid(poly, x):
    p = np.asarray(poly, float)
    zs = [a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
          for a, b in zip(p, np.roll(p, -1, axis=0)) if (a[0] - x) * (b[0] - x) <= 0 and a[0] != b[0]]
    return 0.5 * (min(zs) + max(zs))


def _path_sampler(pts):
    """닫힌 꺾은선 → (전체 길이, s → (점, 단위 접선))."""
    P = np.vstack([pts, pts[:1]])
    seg = np.diff(P, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cum = np.r_[0, np.cumsum(L)]

    def at(s):
        s = s % cum[-1]
        i = min(int(np.searchsorted(cum, s, side="right") - 1), len(L) - 1)
        u = (s - cum[i]) / L[i]
        return P[i] + u * seg[i], seg[i] / L[i]
    return float(cum[-1]), at


# ─────────────────────────────────────────────────────────────────────
#  하부
# ─────────────────────────────────────────────────────────────────────
def track_centerline():
    """슈 중심선 (x, z) 닫힌 꺾은선, 반시계(아래 → 앞 → 위 → 뒤). 그라우저 끝이 z = 0 (검토: 지면 아래로 들어갔다).
    위쪽은 바퀴·상부 롤러 사이에서 REAL_DESIGN_GEOM["upper_sag"] 만큼 처진다. 반환: (점들, 반경 rc, 상부 롤러 x)."""
    h, L, cx = I.REAL_TRACK_HEIGHT_M, I.REAL_TRACK_LENGTH_M, I.REAL_TRACK_CENTER_X_M
    r = h / 2
    xf, xb = cx + L / 2 - r, cx - L / 2 + r
    th, gr = D["shoe_thickness"], D["grouser"]
    rc = r - gr - th / 2 - 0.0003                           # 0.3 mm 올려 꺾인 슈 꼭짓점도 지면 위 (검토 2차: −0.2 mm)
    pts = [(x, r - rc) for x in np.linspace(xb, xf, 60, endpoint=False)]
    pts += [(xf + rc * np.cos(a), r + rc * np.sin(a)) for a in np.linspace(-np.pi / 2, np.pi / 2, 30, endpoint=False)]
    straight = xf - xb
    carriers = np.linspace(xb + 0.33 * straight, xf - 0.33 * straight, int(D["carrier_rollers"]))
    sup = np.r_[xf, carriers[::-1], xb]
    for x0, x1 in zip(sup[:-1], sup[1:]):
        for s in np.linspace(0, 1, 20, endpoint=False):
            pts.append((x0 + (x1 - x0) * s, r + rc - G["upper_sag"] * 4 * s * (1 - s)))
    pts += [(xb + rc * np.cos(a), r + rc * np.sin(a)) for a in np.linspace(np.pi / 2, 1.5 * np.pi, 30, endpoint=False)]
    return np.array(pts), rc, carriers


def _undercarriage(add):
    g, s = I.REAL_TRACK_GAUGE_M / 2, I.REAL_TRACK_SHOE_WIDTH_M / 2
    h, L, cx = I.REAL_TRACK_HEIGHT_M, I.REAL_TRACK_LENGTH_M, I.REAL_TRACK_CENTER_X_M
    r = h / 2
    xf, xb = cx + L / 2 - r, cx - L / 2 + r
    th, gr = D["shoe_thickness"], D["grouser"]
    path, rc, carriers = track_centerline()
    perim, at = _path_sampler(path)
    n = int(D["shoes_per_side"])
    pitch = perim / n
    rh, rw = G["rail"]
    for side, y in (("l", g), ("r", -g)):
        shoes, ribs, rails = [], [], []
        for k in range(n):
            c, t = at((k + 0.5) * pitch)
            nrm = np.array([t[1], -t[0]])                          # 바깥 법선 (반시계 경로의 오른쪽)
            ang = np.arctan2(t[1], t[0])
            shoes.append(rot_y_box(c[0], c[1], ang, pitch * 0.90, th, y - s, y + s))
            for off in (-0.0048, 0.0, 0.0048):                     # 세 줄 그라우저
                p = c + t * off + nrm * (th / 2 + gr / 2)
                ribs.append(rot_y_box(p[0], p[1], ang, 0.0014, gr, y - s, y + s))
        for k in range(2 * n):                                     # 체인 레일 (슈 안쪽)
            c, t = at((k + 0.5) * pitch / 2)
            nrm = np.array([t[1], -t[0]])
            p = c - nrm * (th / 2 + rh / 2)
            ang = np.arctan2(t[1], t[0])
            for dy in (-G["rail_dy"], G["rail_dy"]):
                rails.append(rot_y_box(p[0], p[1], ang, pitch * 0.52, rh, y + dy - rw / 2, y + dy + rw / 2))
        add("base_link", f"shoes_{side}", RS.merge(*shoes), C["track"])
        add("base_link", f"grousers_{side}", RS.merge(*ribs), C["track"])
        add("base_link", f"chain_{side}", RS.merge(*rails), C["rubber"])
        inner = s * 0.80
        beam = np.array([(xb + 0.9 * r, 0.032), (xf - 0.9 * r, 0.032), (xf - 1.1 * r, 0.067), (xb + 1.1 * r, 0.067)])
        add("base_link", f"track_frame_{side}", bevel_extrude(beam, y - inner, y + inner, D["bevel_small"]), C["track"])
        yo = y + np.sign(y) * inner                                # 프레임 바깥면: 패널 이음새 · 볼트 (검토 3차: 밋밋했다)
        ya, yb = sorted((yo, yo + np.sign(y) * 0.0003))
        seams = [panel((x - 0.0004, ya, 0.035), (x + 0.0004, yb, 0.064)) for x in (-0.020, 0.045, 0.110)]
        add("base_link", f"frame_seams_{side}", RS.merge(*seams), C["black"])
        b0, b1 = sorted((yo, yo + np.sign(y) * 0.0008))
        bolts = [RS.cylinder_y(0.0009, b0, b1, x, z, 8)            # 프레임 면 안에서만 (검토 4차: 양 끝 볼트가 떠 있었다)
                 for x in (-0.035, -0.005, 0.025, 0.055, 0.085, 0.115) for z in (0.041, 0.061)]
        add("base_link", f"frame_bolts_{side}", RS.merge(*bolts), C["wear"])
        rim = []                                                   # 유동륜 바깥 테두리 (반경 0.029~0.035, 레일 띠 바깥)
        yr0, yr1 = sorted((y + np.sign(y) * 0.0125, y + np.sign(y) * 0.0135))
        for a0 in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            rim.append(rot_y_box(xf + 0.032 * np.cos(a0), r + 0.032 * np.sin(a0), a0 + np.pi / 2, 2 * np.pi * 0.032 / 24 * 1.05,
                                 0.006, yr0, yr1))
        add("base_link", f"idler_rim_{side}", RS.merge(*rim), C["wear"])
        so, si = G["sprocket_r"]
        sgn = np.sign(y)
        add("base_link", f"sprocket_{side}", gear(so, si, int(D["sprocket_teeth"]), xb, r, y - 0.45 * s, y + 0.45 * s),
            C["track"])
        fd, fy = G["final_drive_r"], y + sgn * 0.55 * s
        add("base_link", f"final_drive_{side}", RS.cylinder_y(fd, min(y, fy), max(y, fy), xb, r, 24), C["charcoal"])
        bolts = [RS.cylinder_y(0.0012, min(fy, fy + sgn * 0.0012), max(fy, fy + sgn * 0.0012),
                               xb + 0.023 * np.cos(a), r + 0.023 * np.sin(a), 8)
                 for a in np.linspace(0, 2 * np.pi, 10, endpoint=False)]
        add("base_link", f"final_drive_bolts_{side}", RS.merge(*bolts), C["wear"])
        # 유동륜: 가운데 플랜지 + 레일을 밟는 어깨 (검토 2차: 원판 하나가 레일을 3.5 mm 파고들었다)
        r_sh = rc - th / 2 - rh - 0.0001                           # 레일 안쪽 면 바로 안
        add("base_link", f"idler_{side}", RS.merge(RS.cylinder_y(G["idler_r"], y - 0.0075, y + 0.0075, xf, r, 28),
                                                   RS.cylinder_y(r_sh, y + 0.0075, y + 0.0125, xf, r, 28),
                                                   RS.cylinder_y(r_sh, y - 0.0125, y - 0.0075, xf, r, 28)), C["track"])
        add("base_link", f"idler_hub_{side}", RS.cylinder_y(0.012, y - 0.75 * s, y + 0.75 * s, xf, r, 16), C["wear"])
        z_lo = (r - rc) + th / 2 + rh + G["lower_roller_r"]        # 하부 롤러: 레일 위 (간격 > 지름, 검토 2차)
        lower = [RS.cylinder_y(G["lower_roller_r"], y - 0.55 * s, y + 0.55 * s, x, z_lo, 16)
                 for x in np.linspace(xb + 1.15 * r, xf - 1.15 * r, int(D["lower_rollers"]))]
        z_up = (r + rc) - th / 2 - rh - G["carrier_roller_r"]      # 상부 롤러: 위쪽 레일 밑
        upper = [RS.cylinder_y(G["carrier_roller_r"], y - 0.45 * s, y + 0.45 * s, x, z_up, 16) for x in carriers]
        add("base_link", f"rollers_{side}", RS.merge(*lower, *upper), C["track"])
    cb = I.REAL_CARBODY_BOX
    add("base_link", "carbody", bevel_box((cb[0][0], cb[1][0], cb[2][0]), (cb[0][1], cb[1][1], cb[2][1])), C["track"])
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    for nm, rad, z0, z1 in (("slew_outer", 0.088, 0.091, 0.100), ("slew_inner", 0.078, 0.099, 0.106)):
        add("base_link", nm, RS.extrude_z(np.c_[rad * np.cos(a), rad * np.sin(a)], z0, z1), C["charcoal"])
    bolts = [tube((0.083 * np.cos(t), 0.083 * np.sin(t), 0.100), (0.083 * np.cos(t), 0.083 * np.sin(t), 0.1015), 0.0013, 6)
             for t in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
    add("base_link", "slew_bolts", RS.merge(*bolts), C["wear"])


# ─────────────────────────────────────────────────────────────────────
#  상부
# ─────────────────────────────────────────────────────────────────────
def counterweight_plan():
    """카운터웨이트 평면도 (x, y) 반시계: 앞면 x = cw_front_x, 뒤 = 큰 반경 원호(뒤끝 = 상부 옆모습 뒤끝), 모서리 둥글게."""
    hw = I.REAL_UPPER_HALF_WIDTH_M
    x_rear = float(np.asarray(I.REAL_UPPER_PROFILE)[:, 0].min())
    xf = G["cw_front_x"]
    R = 0.30                                                  # 뒤 원호 반경 (평면도) [추정]
    xc = x_rear + R
    ys = np.linspace(hw, -hw, 33)
    arc = np.c_[xc - np.sqrt(R ** 2 - ys ** 2), ys]
    poly = np.vstack([[[xf, -hw]], [[xf, hw]], arc])
    return fillet(poly, 0.016, 3)


def _upper(add):
    hw, ch = I.REAL_UPPER_HALF_WIDTH_M, I.REAL_UPPER_CHANNEL_HALF_WIDTH_M
    z0 = I.REAL_COUNTERWEIGHT_BOX[2][0]                    # 상부 바닥 = 카운터웨이트 지상고 G
    zd = 0.1155                                             # 덱 윗면
    x_front = float(np.asarray(I.REAL_UPPER_PROFILE)[:, 0].max())
    xcw = G["cw_front_x"]
    zfb = G["deck_front_bottom_z"]
    # 덱 — 뒤(카운터웨이트 앞 ~ 운전실 뒤)는 바닥 G, 앞쪽 옆 덱은 아랫면을 올려 선회 베어링이 보이게
    add("cab", "deck_rear", bevel_box((xcw - 0.002, -hw, z0), (-0.060, hw, zd)), C["paint"])
    add("cab", "deck_front_left", bevel_box((-0.060, ch, zfb), (x_front, hw, zd)), C["paint"])
    add("cab", "deck_front_right", bevel_box((-0.060, -hw, zfb), (x_front, -ch, zd)), C["paint"])
    add("cab", "channel_floor", bevel_box((I.REAL_UPPER_CHANNEL_BACK_X_M, -ch, zfb), (x_front, ch,
                                                                                 I.REAL_UPPER_CHANNEL_FLOOR_Z_M)),
        C["charcoal"])
    # 카운터웨이트: 층 없는 고리 로프트 (아래·위 모서리 들임)
    plan = counterweight_plan()
    rings = [np.c_[offset_in(plan, d) if d > 0 else RS._ccw(plan), np.full(len(plan), z)] for z, d in G["cw_rings"]]
    add("cab", "counterweight", loft(rings, cap_drop=2), C["paint"])
    for sgn in (1, -1):                                     # 후미등 (뒤 어깨)
        y = sgn * 0.092
        xr = float(plan[np.argmin(np.abs(plan[:, 1] - y) + 10 * (plan[:, 0] > -0.18)), 0])
        add("cab", f"rear_lamp_{'l' if sgn > 0 else 'r'}", panel((xr - 0.0012, y - 0.0045, 0.117), (xr + 0.0005, y + 0.0045,
                                                                                                  0.131)), C["red"])
    # 엔진룸: 노란 아래 몸통 + 어두운 위 덮개(위 모서리 기울임) + 그릴 패널·리브 + 배기관·에어클리너
    (ex0, ey0, ez0), (ex1, ey1, ez1) = G["engine_body"]
    ex0 = max(ex0, xcw + 0.001)
    add("cab", "engine_body", bevel_box((ex0, ey0, ez0), (ex1, ey1, ez1), 0.004), C["paint"])
    (cx0_, cy0_, cz0_), (cx1_, cy1_, cz1_) = G["engine_cowl"]
    rect = lambda dx, dy: np.array([(cx0_ + dx, cy0_ + dy), (cx1_ - dx, cy0_ + dy), (cx1_ - dx, cy1_ - dy),
                                    (cx0_ + dx, cy1_ - dy)])
    add("cab", "engine_cowl", loft([np.c_[rect(0, 0), np.full(4, cz0_)], np.c_[rect(0, 0), np.full(4, cz1_ - 0.010)],
                                    np.c_[rect(0.015, 0.010), np.full(4, cz1_)]], cap_drop=2), C["charcoal"])
    for sgn, nm in ((1, "l"), (-1, "r")):                                        # 덮개 옆 환기 패널 (틀 4 mm · 슬롯)
        yo = sgn * cy1_
        ya, yb = (yo, yo + 0.0003) if sgn > 0 else (yo - 0.0003, yo)
        add("cab", f"cowl_side_vent_{nm}", panel((-0.138, ya, 0.215), (-0.082, yb, 0.232)), C["black"])
        yc, yd = (yb, yb + 0.0004) if sgn > 0 else (ya - 0.0004, ya)
        slats = [panel((-0.138, yc, z), (-0.082, yd, z + 0.002)) for z in np.arange(0.2165, 0.2315, 0.0035)]
        add("cab", f"cowl_side_slats_{nm}", RS.merge(*slats), C["charcoal"])
    for i, x in enumerate(np.linspace(-0.131, -0.089, 6)):    # 덮개 위 환기구 격자 (지붕 끝에서 2 mm 안, 검토 3차)
        for j, y in enumerate(np.linspace(cy0_ + 0.022, cy1_ - 0.022, 5)):
            add("cab", f"cowl_vent_{i}_{j}", panel((x - 0.004, y - 0.006, cz1_), (x + 0.004, y + 0.006, cz1_ + 0.0006)),
                C["black"])
    for sgn, nm in ((1, "l"), (-1, "r")):          # 엔진룸 옆: 숯색 테두리 + 가로 루버 세 칸 (검토 3차: 세로 문 두 개처럼 보였다)
        def lay(k):                                 # 옆면에서 k 겹째 얇은 판 (0.0003 씩 바깥)
            y0 = sgn * (ey1 + 0.0003 * k)
            y1 = sgn * (ey1 + 0.0003 * (k + 1))
            return min(y0, y1), max(y0, y1)
        ya, yb = lay(0)
        add("cab", f"grille_bezel_{nm}", panel((-0.155, ya, 0.123), (-0.069, yb, 0.199)), C["charcoal"])
        ya, yb = lay(1)
        y_in = sgn * (ey1 + 0.0006)                 # 루버 판: 검은 바탕에서 0.8 mm 튀어나온 밝은 판 (검토 4차: 한 덩어리로 보였다)
        yc, yd = sorted((y_in, y_in + sgn * 0.0008))
        for k, (za, zb) in enumerate(((0.128, 0.149), (0.153, 0.174), (0.178, 0.194))):
            add("cab", f"grille_{nm}_{k}", panel((-0.151, ya, za), (-0.073, yb, zb)), C["black"])
            slats = [bevel_box((-0.150, yc, z), (-0.074, yd, z + 0.0018), 0.00025)
                     for z in np.arange(za + 0.0015, zb - 0.0015, 0.0035)]
            add("cab", f"grille_slats_{nm}_{k}", RS.merge(*slats), C["slat"])
        h0, h1 = sorted((sgn * (ey1 + 0.0003), sgn * (ey1 + 0.0015)))
        for hz in (0.135, 0.187):                                                # 경첩 (테두리 위, 검토 4차: 떠 있었다)
            add("cab", f"hinge_{nm}_{int(hz * 1e4)}", panel((-0.154, h0, hz - 0.003), (-0.1515, h1, hz + 0.003)), C["charcoal"])
    add("cab", "exhaust", tube((-0.090, -0.070, cz1_), (-0.090, -0.070, cz1_ + 0.026), 0.0045), C["black"])
    add("cab", "exhaust_cap", tube((-0.090, -0.070, cz1_ + 0.026), (-0.087, -0.070, cz1_ + 0.030), 0.0047), C["black"])
    add("cab", "air_cleaner", tube((-0.120, -0.045, cz1_), (-0.120, -0.045, cz1_ + 0.011), 0.008), C["black"])
    # 오른쪽 앞: 두 단 탱크(문 이음·손잡이) + 걷는 판 + 난간(숯색) + 계단
    for nm in ("tank_rear", "tank_front"):
        lo, hi = G[nm]
        add("cab", nm, bevel_box(lo, hi, 0.003), C["paint"])
        xm = 0.5 * (lo[0] + hi[0])
        y = lo[1]
        add("cab", f"{nm}_seam", panel((xm - 0.0004, y - 0.0005, lo[2] + 0.008), (xm + 0.0004, y, hi[2] - 0.006)),
            C["charcoal"])
        for xh in (xm - 0.010, xm + 0.010):
            add("cab", f"{nm}_handle_{int(xh * 1e4)}", panel((xh - 0.0015, y - 0.0018, 0.5 * (lo[2] + hi[2]) - 0.004),
                                                              (xh + 0.0015, y, 0.5 * (lo[2] + hi[2]) + 0.004)), C["charcoal"])
    add("cab", "tank_cap", tube((0.050, -0.090, G["tank_front"][1][2]), (0.050, -0.090, G["tank_front"][1][2] + 0.004),
                                0.0055), C["black"])
    add("cab", "walkway", panel((G["tank_front"][1][0], -0.112, zd), (x_front - 0.002, -0.044, zd + 0.0008)), C["charcoal"])
    rr = 0.0015
    yr = -0.108
    rail = []
    for (lo, hi) in (G["tank_rear"], G["tank_front"]):
        xs = np.linspace(lo[0] + 0.008, hi[0] - 0.008, 3)
        top = hi[2]
        for x in xs:
            rail.append(tube((x, yr, top), (x, yr, top + 0.055), rr))
            rail.append(panel((x - 0.003, yr - 0.003, top), (x + 0.003, yr + 0.003, top + 0.0012)))   # 발판
        rail.append(tube((xs[0], yr, top + 0.055), (xs[-1], yr, top + 0.055), rr))
        rail.append(tube((xs[0], yr, top + 0.030), (xs[-1], yr, top + 0.030), rr))
    add("cab", "handrail", RS.merge(*rail), C["charcoal"])
    for k, z in enumerate((z0 + 0.004, z0 + 0.024, z0 + 0.044)):            # 계단 (오른쪽 앞 모서리, 걷는 판 아래)
        add("cab", f"step_{k}", panel((x_front - 0.026, -hw - 0.010, z - 0.0015), (x_front - 0.004, -hw - 0.0005, z + 0.0015)),
            C["charcoal"])
    for k, xs_ in enumerate((x_front - 0.027, x_front - 0.007)):            # 계단 옆판 두 장 (탱크·덱까지, 검토 2차)
        add("cab", f"step_strap_{k}", panel((xs_, -hw - 0.011, z0), (xs_ + 0.002, -0.110, 0.143)), C["charcoal"])
    # 왼쪽 앞 운전실 — 엔진룸 앞면과 4 mm 띄운다 (검토: 2.5 cm 겹쳐 뒤 유리가 묻혔다)
    (cx0, cx1), (cy0, cy1), (cz0, cz1) = I.REAL_OPERATOR_CAB_BOX
    cx0 = max(cx0, G["engine_body"][1][0] + 0.004)
    zc0, zc1 = 0.132, cz1
    add("cab", "cab_base", bevel_box((cx0, cy0, zd), (cx1 + 0.010, hw - 0.002, zc0), 0.002), C["paint"])
    a_ws, b_ws = np.array([cx1, zc0 + 0.030]), np.array([cx1 - 0.020, zc1 - 0.004])
    prof = np.array([(cx0, zc0), (cx1, zc0), tuple(a_ws), tuple(b_ws), (cx1 - 0.024, zc1), (cx0 + 0.004, zc1),
                     (cx0, zc1 - 0.004)])
    add("cab", "cab_roof", bevel_box((cx0 - 0.002, cy0 - 0.002, zc1), (cx1 - 0.020, cy1 + 0.002, zc1 + 0.004), 0.001),
        C["paint"])
    gz0, gzs, mx = G["cab_glass_bottom_z"], G["cab_glass_split_z"], G["cab_mullion_x"]
    win = np.array([(cx0 + 0.004, gz0), (cx1 - 0.004, gz0), (cx1 - 0.004, zc0 + 0.030), (cx1 - 0.021, zc1 - 0.006),
                    (cx0 + 0.004, zc1 - 0.006)])
    # 속이 빈 운전실 (검토 4차: 불투명한 노란 상자에 창을 붙인 꼴이었다) — 옆벽 = 창 둘레 네 띠, 앞·뒤 = 틀, 안 = 좌석·조작대
    P = [np.array(p, float) for p in prof]                  # P0 아래뒤 · P1 아래앞 · P2 앞유리 아래 · P3 앞유리 위 · P4 · P5 · P6
    W = [np.array(p, float) for p in win]                   # W0 아래뒤 · W1 아래앞 · W2 · W3 위앞 · W4 위뒤
    bands = {"bottom": [P[0], P[1], W[1], W[0]], "front": [P[1], P[2], P[3], P[4], W[3], W[2], W[1]],
             "top": [W[4], W[3], P[4], P[5], P[6]], "rear": [P[0], W[0], W[4], P[6]]}
    wt = 0.0015
    for sgn, nm in ((1, "l"), (-1, "r")):
        ya, yb = (cy1 - wt, cy1) if sgn > 0 else (cy0, cy0 + wt)
        for bn, poly in bands.items():
            add("cab", f"cab_wall_{nm}_{bn}", RS.extrude(np.array(poly), ya, yb), C["paint"])
    iy0, iy1 = cy0 + wt, cy1 - wt                           # 앞·뒤 판은 옆벽 안쪽에서 끝낸다 (같은 면 겹침 → z-fighting 방지)
    for nm, (ya, yb) in (("pillar_r", (iy0, cy0 + 0.0055)), ("pillar_l", (cy1 - 0.0055, iy1))):   # A 필러 (앞유리 옆)
        add("cab", f"cab_{nm}", RS.extrude(np.array([P[1], P[2], P[3], P[4], P[3] + (-0.003, 0.0), P[2] + (-0.003, 0.0),
                                                     P[1] + (-0.003, 0.0)]), ya, yb), C["charcoal"])
    nrm = np.array([b_ws[1] - a_ws[1], -(b_ws[0] - a_ws[0])]); nrm /= np.linalg.norm(nrm)
    d = b_ws - a_ws
    for nm, (t0, t1) in (("ws_bottom", (0.0, 0.07)), ("ws_top", (0.93, 1.0))):    # 앞유리 위·아래 띠
        q = np.array([a_ws + d * t0, a_ws + d * t1, a_ws + d * t1 - nrm * 0.003, a_ws + d * t0 - nrm * 0.003])
        add("cab", f"cab_{nm}", RS.extrude(q, iy0, iy1), C["charcoal"])
    add("cab", "cab_front_kick", panel((cx1 - wt, iy0, zc0), (cx1, iy1, zc0 + 0.0065)), C["paint"])
    add("cab", "cab_front_mid", panel((cx1 - wt, iy0, zc0 + 0.0255), (cx1, iy1, zc0 + 0.030)), C["charcoal"])
    for nm, (ya, yb) in (("r", (iy0, cy0 + 0.0055)), ("l", (cy1 - 0.0055, iy1))):
        add("cab", f"cab_front_post_{nm}", panel((cx1 - wt, ya, zc0 + 0.0065), (cx1, yb, zc0 + 0.0255)), C["charcoal"])
    add("cab", "cab_rear_low", panel((cx0, iy0, zc0), (cx0 + wt, iy1, gz0 + 0.012)), C["paint"])
    add("cab", "cab_rear_top", panel((cx0, iy0, zc1 - 0.006), (cx0 + wt, iy1, zc1)), C["paint"])
    for nm, (ya, yb) in (("r", (iy0, cy0 + 0.004)), ("l", (cy1 - 0.004, iy1))):
        add("cab", f"cab_rear_post_{nm}", panel((cx0, ya, gz0 + 0.012), (cx0 + wt, yb, zc1 - 0.006)), C["paint"])
    sx, sy = -0.005, 0.081                                  # 좌석 · 등받이 · 조작대 (어두운 천)
    add("cab", "seat_base", panel((sx - 0.010, sy - 0.010, zc0), (sx + 0.010, sy + 0.010, 0.141)), C["charcoal"])
    add("cab", "seat_cushion", bevel_box((sx - 0.0175, sy - 0.0175, 0.141), (sx + 0.0175, sy + 0.0175, 0.150), 0.002),
        C["seat"])
    add("cab", "seat_back", bevel_box((sx - 0.0200, sy - 0.0170, 0.148), (sx - 0.0130, sy + 0.0170, 0.181), 0.002),
        C["seat"])
    for k, yy in enumerate((sy - 0.024, sy + 0.024)):
        add("cab", f"console_{k}", bevel_box((sx - 0.010, yy - 0.004, zc0), (sx + 0.016, yy + 0.004, 0.150), 0.001),
            C["charcoal"])
        add("cab", f"joystick_{k}", tube((sx + 0.010, yy, 0.150), (sx + 0.012, yy, 0.160), 0.0012), C["black"])
    for sgn, yface, nm in ((1, cy1, "l"), (-1, cy0, "r")):                  # 옆 창: 숯색 틀 + 유리 4 장(문 기둥·가로 나눔)
        y0 = (yface, yface + 0.0005) if sgn > 0 else (yface - 0.0005, yface)
        y1 = (y0[1], y0[1] + 0.0006) if sgn > 0 else (y0[0] - 0.0006, y0[0])
        k = 0
        win_c = RS._ccw(win)
        win_in = offset_in(win_c, 0.0022)                   # 바깥 틀을 먼저 들이고 나눔 틈만 둔다 (검토 2차: 십자 띠가 굵었다)
        for i in range(len(win_c)):                          # 창틀 = 바깥·안 다각형 사이 띠 (속이 보이게 판 대신)
            j = (i + 1) % len(win_c)
            add("cab", f"gasket_{nm}_{i}", RS.extrude(np.array([win_c[i], win_c[j], win_in[j], win_in[i]]), *y0),
                C["charcoal"])
        mul = RS.clip(RS.clip(win_in, 0, mx + 0.0015, True), 0, mx - 0.0015, False)       # 문 기둥 띠 (창 안에서만)
        add("cab", f"gasket_{nm}_mullion", RS.extrude(mul, *y0), C["charcoal"])
        for side_, (xa, xb_) in enumerate(((None, mx - 0.0015), (mx + 0.0015, None))):    # 가로 나눔 띠 (기둥 양쪽)
            q = RS.clip(RS.clip(win_in, 1, gzs + 0.00125, True), 1, gzs - 0.00125, False)
            q = RS.clip(q, 0, xb_, True) if xb_ is not None else RS.clip(q, 0, xa, False)
            add("cab", f"gasket_{nm}_split_{side_}", RS.extrude(q, *y0), C["charcoal"])
        for xa, xb_ in ((None, mx - 0.0015), (mx + 0.0015, None)):
            part = win_in
            if xb_ is not None:
                part = RS.clip(part, 0, xb_, True)
            if xa is not None:
                part = RS.clip(part, 0, xa, False)
            for za, zb in ((None, gzs - 0.00125), (gzs + 0.00125, None)):
                q = part
                if zb is not None:
                    q = RS.clip(q, 1, zb, True)
                if za is not None:
                    q = RS.clip(q, 1, za, False)
                if len(q) >= 3:
                    add("cab", f"glass_{nm}_{k}", RS.extrude(q, *y1), C["glass"])
                    k += 1
    add("cab", "door_seam", panel((-0.0405, cy1, zc0 + 0.004), (-0.0398, cy1 + 0.0012, zc1 - 0.004)), C["charcoal"])
    add("cab", "door_handle", panel((-0.039, cy1 + 0.0005, 0.163), (-0.029, cy1 + 0.0025, 0.166)), C["charcoal"])
    add("cab", "grab_handle", RS.merge(tube((-0.046, cy1 + 0.004, 0.140), (-0.046, cy1 + 0.004, 0.200), 0.0009),
                                       tube((-0.046, cy1 - 0.0004, 0.140), (-0.046, cy1 + 0.004, 0.140), 0.0009),
                                       tube((-0.046, cy1 - 0.0004, 0.200), (-0.046, cy1 + 0.004, 0.200), 0.0009)),
        C["charcoal"])
    add("cab", "entry_step", panel((0.025, cy1, 0.1175), (0.080, 0.127, 0.1205)), C["charcoal"])
    gl = np.array([a_ws + d * 0.07 - nrm * 0.0015, b_ws - d * 0.07 - nrm * 0.0015, b_ws - d * 0.07 - nrm * 0.0009,
                   a_ws + d * 0.07 - nrm * 0.0009])
    add("cab", "glass_front", RS.extrude(gl, cy0 + 0.0055, cy1 - 0.0055), C["glass2"])
    add("cab", "glass_front_low", panel((cx1 - 0.0011, cy0 + 0.0055, zc0 + 0.0065), (cx1 - 0.0005, cy1 - 0.0055,
                                                                                    zc0 + 0.0255)), C["glass2"])
    add("cab", "glass_rear", panel((cx0 + 0.0003, cy0 + 0.004, gz0 + 0.012), (cx0 + 0.0009, cy1 - 0.004, zc1 - 0.006)),
        C["glass"])
    wpts = []                                               # 와이퍼: 앞유리 면 위 (검토: 유리를 뚫었다)
    for t in np.linspace(0.10, 0.86, 8):
        p = a_ws + d * t + nrm * 0.0016
        wpts.append((p[0], cy0 + 0.020 + 0.012 * t, p[1]))
    add("cab", "wiper", polyline_tube(wpts, 0.00055, 6), C["black"])
    add("cab", "mirror_arm", tube((0.056, 0.117, 0.217), (0.078, 0.132, 0.217), 0.0009), C["charcoal"])
    add("cab", "mirror", panel((0.0715, 0.1305, 0.208), (0.0845, 0.1335, 0.226)), C["charcoal"])
    for k, y in enumerate((cy0 + 0.008, cy1 - 0.008)):       # 작업등 (지붕 앞 모서리)
        add("cab", f"worklight_{k}", panel((cx1 - 0.030, y - 0.0035, zc1 + 0.004), (cx1 - 0.020, y + 0.0035, zc1 + 0.010)),
            C["lamp"])
    add("cab", "cab_rail", polyline_tube([(cx0 + 0.012, cy1 - 0.004, zc1 + 0.004), (cx0 + 0.012, cy1 - 0.004, zc1 + 0.014),
                                          (cx1 - 0.032, cy1 - 0.004, zc1 + 0.014), (cx1 - 0.032, cy1 - 0.004, zc1 + 0.004)],
                                         0.0012), C["charcoal"])
    # 붐 발 브래킷 (홈 양옆 판) + 붐 실린더 받침
    px, pz = I.REAL_P_BOOM[0], I.REAL_P_BOOM[2]
    bracket = np.array([(px - 0.030, zfb), (px + 0.045, zfb), (px + 0.012, pz + 0.010), (px - 0.016, pz + 0.012)])
    for sgn, nm in ((1, "l"), (-1, "r")):
        y0 = sgn * (I.REAL_BOOM_WIDTH_M / 2 + 0.0015)
        add("cab", f"boom_bracket_{nm}", bevel_extrude(bracket, y0, y0 + sgn * 0.006, 0.0008), C["paint"])
    add("cab", "boom_cyl_mount", bevel_box((0.090, -0.042, zfb), (0.120, 0.042, 0.128), 0.0015), C["paint"])


# ─────────────────────────────────────────────────────────────────────
#  팔
# ─────────────────────────────────────────────────────────────────────
def _pin(add, link, name, x, z, r, y_half, boss_r=None, boss_t=0.0025, y_inner=None, color="paint"):
    """가로 핀 (어두운 핀 끝) + 양쪽 칠한 보스."""
    add(link, f"{name}_pin", RS.cylinder_y(r, -y_half, y_half, x, z, 14), C["rod"])
    for sgn in (1, -1):
        add(link, f"{name}_cap_{'l' if sgn > 0 else 'r'}", RS.cylinder_y(r * 1.25, min(sgn * y_half, sgn * (y_half + 0.0012)),
                                                                     max(sgn * y_half, sgn * (y_half + 0.0012)), x, z, 14),
            C["charcoal"])
        if boss_r is not None:
            yi = y_half - boss_t if y_inner is None else y_inner
            add(link, f"{name}_boss_{'l' if sgn > 0 else 'r'}", RS.cylinder_y(boss_r, min(sgn * yi, sgn * (yi + boss_t)),
                                                                          max(sgn * yi, sgn * (yi + boss_t)), x, z, 18),
                C[color])


def _ears(add, link, name, poly, y_bands, color):
    for k, (ya, yb) in enumerate(y_bands):
        add(link, f"{name}_{k}", bevel_extrude(np.asarray(poly, float), ya, yb, 0.0007), C[color])


def bucket_visual_back():
    """보이는 버킷 등 외곽 (버킷 좌표 x, z): 날 밑 → 등 → 윗판(핀 아래로 곧게) → 윗날. 60 점 (검토 2차: 30 점은 각이 보였다).
    REAL_BUCKET_BACK 은 힌지 핀을 감싸 링크 장치가 버킷 속을 지났다(11-21) → 등 여섯 점 + G["bucket_top"]."""
    return smooth(np.vstack([np.asarray(I.REAL_BUCKET_BACK[:6], float), np.asarray(G["bucket_top"], float)]), 60)


def bucket_visual_side():
    """보이는 버킷 옆모습 닫힌 다각형 (등 외곽 + 입 테두리) — 옆판·담긴 흙 그림·링크 틈 검사가 같이 쓴다."""
    return RS._clean(np.vstack([bucket_visual_back(), smooth(G["bucket_mouth"], 16)[1:-1]]))


def _hull(pts):
    """2 차원 볼록 껍질 (반시계)."""
    p = sorted(map(tuple, np.asarray(pts, float)))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for seq, out in ((p, lo), (p[::-1], up)):
        for q in seq:
            while len(out) >= 2 and cross(out[-2], out[-1], q) <= 0:
                out.pop()
            out.append(q)
    return np.array(lo[:-1] + up[:-1])


def bucket_bracket(E_b=None):
    """버킷 윗판 위 브래킷 옆모습 (버킷 좌표): 암–버킷 핀(원점)·H 링크 핀 E_b 의 두 보스와 윗판 발(핀을 윗판에 내린 점을
    판 방향으로 foot_extra 더 벌리고 판 속으로 foot_sink)의 볼록 껍질. PC490 버킷처럼 두 핀이 판 위 한 쌍의 브래킷에 있다."""
    if E_b is None:
        E_b = _linkage_consts()[2]
    E_b = np.asarray(E_b, float)
    k = G["bucket_bracket"]
    top = np.asarray(G["bucket_top"], float)
    L, P2 = top[-1], top[0]
    d = (P2 - L) / np.linalg.norm(P2 - L)
    n = np.array([d[1], -d[0]])
    if n @ (np.array([0.1, 0.05]) - L) < 0:                 # n = 버킷 속 쪽
        n = -n
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = lambda c, r: np.asarray(c) + r * np.c_[np.cos(ang), np.sin(ang)]
    t = sorted(((c - L) @ d for c in (np.zeros(2), E_b)))
    feet = [L + d * (t[0] - k["foot_extra"]) + n * k["foot_sink"], L + d * (t[1] + k["foot_extra"]) + n * k["foot_sink"]]
    return _hull(np.vstack([ring((0.0, 0.0), k["r_arm"]), ring(E_b, k["r_link"]), feet]))


def bucket_visual():
    """버킷 보이는 메시 (충돌 bucket_mesh 와 별개): 매끈한 등판 · 깊은 C 입 · 핀 아래 윗판 · 얇은 판 · 가늘어지는 톱니."""
    hw = I.REAL_BUCKET_WIDTH_M / 2
    back = bucket_visual_back()
    side = bucket_visual_side()
    ts, tw = G["bucket_side_t"], G["bucket_wrap_t"]
    parts = {"side_l": RS.extrude(side, hw - ts, hw), "side_r": RS.extrude(side, -hw, -hw + ts)}
    inner = RS._offset_polyline(back, tw, side.mean(0))
    parts["wrap"] = RS.extrude(np.vstack([back, inner[::-1]]), -hw + ts, hw - ts)
    base, tip = np.asarray(I.REAL_BUCKET_BACK[0], float), np.array([I.REAL_TIP_LEN_M, 0.0])
    d = (tip - base) / np.linalg.norm(tip - base)
    nrm = np.array([-d[1], d[0]])
    root = base - d * 0.008
    teeth = []
    span = 2 * hw - 2 * ts - 0.012
    for y in np.linspace(-span / 2, span / 2, I.REAL_BUCKET_TEETH):
        ring = lambda p, w, t: np.array([(p[0] + nrm[0] * t / 2, y - w / 2, p[1] + nrm[1] * t / 2),
                                         (p[0] + nrm[0] * t / 2, y + w / 2, p[1] + nrm[1] * t / 2),
                                         (p[0] - nrm[0] * t / 2, y + w / 2, p[1] - nrm[1] * t / 2),
                                         (p[0] - nrm[0] * t / 2, y - w / 2, p[1] - nrm[1] * t / 2)])
        mid = root + (tip - root) * 0.45
        teeth.append(loft([ring(root, 0.0115, 0.0095), ring(mid, 0.0090, 0.0070), ring(tip, 0.0035, 0.0022)], cap_drop=0))
    parts["teeth"] = RS.merge(*teeth)
    lip = np.array([(0.144, 0.006), (0.149, 0.010), (0.130, 0.016), (0.128, 0.011)])   # 덜 넓적한 날 (검토 3차)
    parts["cutting_edge"] = bevel_extrude(lip, -hw, hw, 0.0006)
    strips = []                                              # 등판 보강대 (등 곡선을 따라, 세 줄)
    seg = back[7:36]                                         # 등판만 (윗판 시작점 (0.016, 0.105) = 36.9 번째 점 앞까지)
    out = seg + 0.002 * (seg - side.mean(0)) / np.linalg.norm(seg - side.mean(0), axis=1, keepdims=True)
    band = np.vstack([seg, out[::-1]])
    for y in (-0.035, 0.0, 0.035):
        strips.append(RS.extrude(band, y - 0.0035, y + 0.0035))
    parts["wear_strips"] = RS.merge(*strips)
    return parts, side


def _arm(add):
    w = I.REAL_BOOM_WIDTH_M / 2
    gap = I.REAL_STICK_WIDTH_M / 2 + I.REAL_JOINT_CLEARANCE_M
    bprof = fillet(np.asarray(I.REAL_BOOM_PROFILE, float), D["fillet"])
    body, nose = RS.clip(bprof, 0, I.REAL_BOOM_FORK_X_M, True), RS.clip(bprof, 0, I.REAL_BOOM_FORK_X_M, False)
    add("boom", "body", bevel_extrude(body, -w, w), C["paint"])
    add("boom", "fork_left", bevel_extrude(nose, gap, w, D["bevel_small"]), C["paint"])
    add("boom", "fork_right", bevel_extrude(nose, -w, -gap, D["bevel_small"]), C["paint"])
    _pin(add, "boom", "foot", 0.0, 0.0, 0.0065, w + 0.0035, boss_r=0.014, y_inner=w)
    _pin(add, "boom", "stick", I.REAL_BOOM_LEN_M, 0.0, 0.0055, w + 0.0030, boss_r=0.012, y_inner=w)
    # 암 실린더 바닥 귀 (붐 위) · 붐 실린더 로드 받침 (붐 밑, 바깥면)
    _ears(add, "boom", "arm_cyl_ear", [(0.151, 0.096), (0.188, 0.100), (0.181, 0.125), (0.164, 0.127)],
          ((-0.013, -0.008), (0.008, 0.013)), "paint")
    _pin(add, "boom", "arm_cyl", 0.170, 0.118, 0.0045, 0.0145, boss_r=0.0095, y_inner=0.008, boss_t=0.005)
    _ears(add, "boom", "lift_saddle", [(0.184, 0.038), (0.216, 0.034), (0.209, 0.018), (0.192, 0.018)],
          ((w, w + 0.003), (-w - 0.003, -w)), "paint")
    add("boom", "lift_rod_pin", RS.cylinder_y(0.0045, -0.041, 0.041, 0.200, 0.028, 14), C["rod"])
    # 붐 위 배관 4 줄 + 클램프 (검토: 검은 선 두 줄은 빈약했다)
    xs = np.linspace(0.025, 0.445, 36)
    tops = np.array([profile_top(bprof, x) for x in xs])
    hr = 0.0013
    for k, y in enumerate((-0.018, -0.006, 0.006, 0.018)):
        add("boom", f"hardline_{k}", polyline_tube(np.c_[xs, np.full(len(xs), y), tops + 0.003 + hr], hr, 6), C["paint"])
    for k, x in enumerate((0.10, 0.23, 0.36, 0.43)):
        z = profile_top(bprof, x) + 0.003 + 2 * hr
        add("boom", f"clamp_{k}", panel((x - 0.002, -0.021, z - 0.0005), (x + 0.002, 0.021, z + 0.0015)), C["charcoal"])
        add("boom", f"clamp_post_{k}", panel((x - 0.0015, -0.002, profile_top(bprof, x) - 0.001), (x + 0.0015, 0.002, z)),
            C["charcoal"])
    for k, sgn in enumerate((1.0, -1.0)):                    # 붐 끝 커플링 + 고정 엘보 (관절 호스가 몸체 바깥 y = ±0.036 로)
        p = joint_hose_boom_end(sgn * 0.014, bprof)
        add("boom", f"hose_coupling_{k}", tube((p[0] - 0.005, p[1], p[2]), (p[0], p[1], p[2]), 0.0024, 8), C["rod"])
        add("boom", f"hose_elbow_{k}", polyline_tube([p, (p[0], sgn * HOSE_Y, p[2])], D["hose_r"], 8), C["black"])
    for k, y in enumerate((0.010, -0.010)):                  # 붐 발 쪽 유연 호스 (덱 → 배관 시작)
        add("boom", f"hose_{k}", polyline_tube([(0.000, y, 0.040), (0.010, y, 0.058), (0.025, y, tops[0] + 0.004)],
                                               D["hose_r"]), C["black"])
    # 암
    sw = I.REAL_STICK_WIDTH_M / 2
    sprof = fillet(np.asarray(I.REAL_STICK_PROFILE, float), D["fillet"] * 0.8)
    add("stick", "body", bevel_extrude(sprof, -sw, sw), C["paint"])
    _pin(add, "stick", "bucket", I.REAL_STICK_LEN_M, 0.0, 0.0055, I.REAL_BUCKET_WIDTH_M * 0.30)
    gx, gz = I.REAL_BUCKET_LINKAGE["guide_pivot_stick"]
    _pin(add, "stick", "guide", gx, gz, 0.0040, sw + 0.006, boss_r=0.0070, y_inner=sw)
    _pin(add, "stick", "arm_rod", -0.072, 0.014, 0.0045, sw + 0.005, boss_r=0.0080, y_inner=sw)
    _ears(add, "stick", "bucket_cyl_ear", [(0.012, 0.048), (0.049, 0.051), (0.040, 0.081), (0.022, 0.082)],
          ((-0.013, -0.008), (0.008, 0.013)), "paint")
    _pin(add, "stick", "bucket_cyl", 0.030, 0.074, 0.0040, 0.0145, boss_r=0.0090, y_inner=0.008, boss_t=0.005)
    for k, sgn in enumerate((1, -1)):                        # 암 옆 보조 배관 + 커플링
        y = sgn * (sw + 0.003)
        pa, pb = (0.05, y, profile_mid(sprof, 0.05) + 0.010), (0.19, y, profile_mid(sprof, 0.19) + 0.006)
        add("stick", f"aux_line_{k}", tube(pa, pb, 0.0012, 6), C["paint"])
        for pp in (pa, pb):
            add("stick", f"coupling_{k}_{int(pp[0] * 1e3)}", tube((pp[0] - 0.0025, y, pp[2]), (pp[0] + 0.0025, y, pp[2]),
                                                                0.0024, 8), C["rod"])
        e = joint_hose_stick_end(y)                            # 고정 엘보: 커플링 입구 → 옆으로 y = ±0.036 (관절 호스 끝)
        add("stick", f"hose_elbow_{k}", polyline_tube([e, (e[0], sgn * HOSE_Y, e[2])], D["hose_r"], 8), C["black"])
        for xc in (0.075, 0.165):                             # 배관 클립 (암 옆면 → 관, 검토 2차)
            zc = pa[2] + (pb[2] - pa[2]) * (xc - pa[0]) / (pb[0] - pa[0])
            y_in, y_out = sgn * (sw - 0.0005), sgn * (sw + 0.003)
            add("stick", f"clip_{k}_{int(xc * 1e3)}", RS.merge(
                panel((xc - 0.0015, min(y_in, y_out), zc - 0.001), (xc + 0.0015, max(y_in, y_out), zc + 0.001)),
                panel((xc - 0.002, y - 0.0022, zc - 0.0022), (xc + 0.002, y + 0.0022, zc + 0.0022))), C["charcoal"])
    # 버킷
    parts, side = bucket_visual()
    for nm in ("side_l", "side_r", "wrap"):
        add("bucket", nm, parts[nm], C["bucket"])
    add("bucket", "teeth", parts["teeth"], C["teeth"])
    add("bucket", "cutting_edge", parts["cutting_edge"], C["teeth"])
    add("bucket", "wear_strips", parts["wear_strips"], C["bucket"])
    hw = I.REAL_BUCKET_WIDTH_M / 2
    _, _, E_b, _, _, _ = _linkage_consts()                   # H 링크 핀 (버킷 좌표)
    _ears(add, "bucket", "bracket", bucket_bracket(E_b), ((sw + 0.0015, sw + 0.0065), (-sw - 0.0065, -sw - 0.0015)),
          "bucket")                                          # 윗판 위 브래킷 한 쌍 (두 핀을 받친다)
    LV = I.REAL_LINKAGE_VISUAL
    _pin(add, "bucket", "h", float(E_b[0]), float(E_b[1]), LV["h_pin_r"], LV["h_pin_half"], boss_r=0.0070,
         y_inner=LV["h_pin_half"] - 0.002, boss_t=0.002, color="bucket")
    for sgn, nm in ((1, "l"), (-1, "r")):                     # 옆 커터 (어두운 강철)
        y0 = sgn * (hw - 0.0005)
        add("bucket", f"side_cutter_{nm}", RS.extrude(np.array([(0.105, 0.040), (0.145, 0.008), (0.150, 0.014),
                                                                 (0.118, 0.048)]), min(y0, y0 + sgn * 0.0025),
                                                       max(y0, y0 + sgn * 0.0025)), C["teeth"])


def visual_parts() -> dict:
    """{링크: [(이름, 'mesh', (verts, tris), xyz, rpy, rgba)]} — 모두 메시(링크 좌표)."""
    out = {k: [] for k in RS.LINKS}

    def add(link, name, mesh, rgba):
        out[link].append((name, "mesh", mesh, np.zeros(3), (0.0, 0.0, 0.0), tuple(rgba)))

    _undercarriage(add)
    _upper(add)
    _arm(add)
    return out


# ─────────────────────────────────────────────────────────────────────
#  버킷 링크 장치 (4 절) — 움직이는 그림 (sim 이 매 step 그린다)
# ─────────────────────────────────────────────────────────────────────
def _rot2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _linkage_consts():
    Lk = I.REAL_BUCKET_LINKAGE
    pin = np.array([I.REAL_STICK_LEN_M, 0.0])
    q0 = Lk["rest_bucket_q"]
    S, J0, E0 = (np.asarray(Lk[k], float) for k in ("guide_pivot_stick", "joint_rest_stick", "h_pin_rest_stick"))
    E_b = _rot2(q0) @ (E0 - pin)                           # 버킷 좌표 (x, z): 암 좌표 = pin + Rot(−q) E_b
    a, b = np.linalg.norm(J0 - S), np.linalg.norm(J0 - E0)
    u, v = E0 - S, J0 - S
    side = float(np.sign(u[0] * v[1] - u[1] * v[0]))
    return pin, S, E_b, a, b, side


H_WEB_T = 0.80          # H 링크 가로 웹의 위치 (E→J 의 비율). 링크를 실측 보정식에 맞춘 뒤(11-19) 가운데(0.55)면 버킷 −18° 에서
                        # 암 끝을 지났다 → J 쪽으로. 실측 범위 전체에서 암과 ≥ 1.5 cm (test_design_clearances_from_review)


def linkage_solve(S, E_b, a, b, side, qs):
    """4 절 풀이 (배열): 버킷 관절각 qs [n] → 암 좌표 E [n,2] · J [n,2] · 축–H 핀 거리 L [n]. 안 닫히면 가장 가까운 자세."""
    qs = np.atleast_1d(np.asarray(qs, float))
    pin = np.array([I.REAL_STICK_LEN_M, 0.0])
    c, s = np.cos(qs), np.sin(qs)
    E_b = np.asarray(E_b, float)
    E = pin + np.c_[c * E_b[0] + s * E_b[1], -s * E_b[0] + c * E_b[1]]      # pin + Rot(−q) E_b
    d = E - np.asarray(S, float)
    L = np.linalg.norm(d, axis=1)
    Lc = np.clip(L, abs(a - b) + 1e-6, a + b - 1e-6)
    u = d / np.maximum(L, 1e-9)[:, None]
    x = (a * a - b * b + Lc * Lc) / (2 * Lc)
    h = np.sqrt(np.maximum(a * a - x * x, 0.0))
    J = np.asarray(S, float) + u * x[:, None] + np.c_[-u[:, 1], u[:, 0]] * side * h[:, None]
    return E, J, L


def linkage_stick_2d(q_bucket):
    """버킷 관절각 → 암 좌표 (x, z) 의 (가이드 축 S, H 핀 E, 만나는 핀 J). 4 절이 안 닫히면 가장 가까운 자세로."""
    _, S, E_b, a, b, side = _linkage_consts()
    E, J, _ = linkage_solve(S, E_b, a, b, side, [q_bucket])
    return S, E[0], J[0]


def linkage_radii():
    """링크 장치 부분의 옆모습 반경 [m] — I.REAL_LINKAGE_VISUAL(그림과 같은 값)에서: 만나는 핀 J(링크 눈·로드 눈 중 큰 것),
    가이드·H 판 반폭, 웹 단면 반대각, 버킷 실린더 로드, 버킷 쪽 H 핀 축."""
    LV = I.REAL_LINKAGE_VISUAL
    rod_r = float(next(c[6] for c in I.REAL_HYD_CYLINDERS if c[0] == "bucket_cyl"))
    return dict(J=max(LV["guide_eye_r"], LV["h_eye_r"], rod_r * LV["rod_eye_k"]), guide=LV["guide_bar"][0] / 2,
                h=LV["h_bar"][0] / 2, web=float(np.hypot(*LV["web_bar"])) / 2, rod=rod_r, E=LV["h_pin_r"])


def cylinder_length_range(n=600, seed=0):
    """관절 범위에서 실린더별 (최소, 최대) 핀 거리 — core FK(urdf.link_pose)로 (관절 끝 자세도 넣는다). real_visuals 가
    통·로드 길이를 이걸로 정한다(통 = 0.95 × 최소, 로드 = 최대 − 0.9 × 통)."""
    from . import urdf as U
    text = U.build_real_urdf()
    lo = np.array([I.REAL_JOINT_LIMITS[k][0] for k in I.JOINT_NAMES[:3]])
    hi = np.array([I.REAL_JOINT_LIMITS[k][1] for k in I.JOINT_NAMES[:3]])
    corners = np.array(np.meshgrid(*zip(lo, hi), indexing="ij")).reshape(3, -1).T
    qs = np.vstack([np.random.default_rng(seed).uniform(lo, hi, (n, 3)), corners])
    qs = np.c_[qs, np.zeros(len(qs))]
    L = []
    for q in qs:
        poses = {k: U.link_pose(text, q, k) for k in ("cab", "boom", "stick", "bucket")}
        L.append([np.linalg.norm(b - a) for _, a, b, _, _ in RS.hyd_cylinder_segments(poses)])
    L = np.array(L)
    return L.min(0), L.max(0)


LINKAGE_ROD_CHECK_M = 0.040            # fit 도구의 로드 검사 길이 (J → 실린더 쪽). 테스트는 실제 로드 길이 전체(rod_len)로


def _sdist(pts, poly):
    """점 [n,2] ↔ 닫힌 다각형 부호 거리 (바깥 +, 안 −)."""
    a = np.asarray(poly, float)
    b = np.roll(a, -1, axis=0)
    ab = b - a
    t = np.clip(((pts[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18)[None], 0, 1)
    dist = np.linalg.norm(pts[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=-1).min(1)
    return np.where(RS._pip(pts, a), -dist, dist)


@lru_cache(maxsize=1)
def _clearance_shapes():
    return bucket_visual_side(), fillet(np.asarray(I.REAL_STICK_PROFILE, float), D["fillet"] * 0.8)


def linkage_clearance(qs, params=None, n_seg=9, rod_len=LINKAGE_ROD_CHECK_M):
    """버킷 관절각 qs 에서 링크 장치 각 부분과 (보이는 버킷 몸통 · 브래킷 · 암) 사이 최소 틈 [m] (음수 = 파고듦).
    params = (S, E_b, a, b, side) (기본: interface 값 — fit 도구가 바꿔 넣는다). 반환 {이름: [len(qs)]}.
      J_body / J_bracket / J_stick : 만나는 핀(가로 핀·로드 눈, 폭 전체) — 버킷 속·브래킷·암 몸통에 들어가면 안 된다
      guide_body / guide_bracket   : 가이드 링크 판 (y ±0.025 = 브래킷과 같은 폭 띠)
      h_body                       : H 링크 판 (브래킷 바깥 y 라 브래킷과는 겹쳐도 된다 — E 에서 붙는다)
      web_body / web_bracket / web_stick : H 가로 웹 (real_visuals 위치)
      rod_body / rod_stick         : 버킷 실린더 로드 (J → 실린더 쪽 rod_len; 기본은 fit 용 4 cm)
      E_stick                      : 버킷 쪽 H 핀 축 (y ±0.036 — 암 가운데 띠도 지난다, Astra 검토 11-21: −32° 에서 0.22 mm 박혔다)
    버킷 몸통 = bucket_visual_side (속 빈 그릇이지만 속에 링크가 보이면 '버킷 안으로 들어감'), 암 = fillet 옆모습."""
    if params is None:
        _, S, E_b, a, b, side = _linkage_consts()
    else:
        S, E_b, a, b, side = params
    qs = np.atleast_1d(np.asarray(qs, float))
    S, E_b = np.asarray(S, float), np.asarray(E_b, float)
    E, J, _ = linkage_solve(S, E_b, a, b, side, qs)
    pin = np.array([I.REAL_STICK_LEN_M, 0.0])
    c, s = np.cos(qs)[:, None], np.sin(qs)[:, None]

    def to_b(P):                                           # 암 좌표 [n, k, 2] → 버킷 좌표 (Rot(q) (P − pin))
        v = P - pin
        return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)

    t = np.linspace(0, 1, n_seg)[None, :, None]
    seg = lambda A, B: A[:, None, :] + t * (B - A)[:, None, :]
    u = (J - E) / np.linalg.norm(J - E, axis=1, keepdims=True)
    web = E + H_WEB_T * (J - E) - I.REAL_LINKAGE_VISUAL["web_off"] * np.c_[-u[:, 1], u[:, 0]]
    R = linkage_radii()
    cyl_base = np.asarray(next(c[2] for c in I.REAL_HYD_CYLINDERS if c[0] == "bucket_cyl"), float)[[0, 2]]
    ur = (cyl_base - J) / np.linalg.norm(cyl_base - J, axis=1, keepdims=True)
    parts = {"J": (J[:, None, :], R["J"]), "guide": (seg(np.broadcast_to(S, J.shape), J), R["guide"]),
             "h": (seg(E, J), R["h"]), "web": (web[:, None, :], R["web"]),
             "rod": (seg(J, J + ur * rod_len), R["rod"]), "E": (E[:, None, :], R["E"])}
    body, stick = _clearance_shapes()
    bracket = bucket_bracket(E_b)
    checks = {"J": ("body", "bracket", "stick"), "guide": ("body", "bracket"), "h": ("body",),
              "web": ("body", "bracket", "stick"), "rod": ("body", "stick"), "E": ("stick",)}
    out = {}
    for nm, (P, r) in parts.items():
        n, k = P.shape[:2]
        for what in checks[nm]:
            if what == "stick":
                d = _sdist(P.reshape(-1, 2), stick)
            else:
                d = _sdist(to_b(P).reshape(-1, 2), body if what == "body" else bracket)
            out[f"{nm}_{what}"] = d.reshape(n, k).min(1) - r
    return out


HOSE_Y = 0.036          # 관절 호스가 지나는 옆 거리 — 붐 포크(0.0275)·핀 끝(0.032) 바깥 (검토 3차: 몸체를 지났다)
HOSE_LEN = 0.140        # 관절 호스 길이 (14 점 꺾은선) — 관절각에 상관없이 일정, 곧게 펴진 자세보다 길다 (검토 4차)


def joint_hose_boom_end(y, bprof=None):
    """붐–암 관절 호스의 붐 쪽 고정 엘보 시작점 (붐 좌표) — 붐 윗면 x = 0.435, 높이 윗면 + 4.3 mm."""
    if bprof is None:
        bprof = fillet(np.asarray(I.REAL_BOOM_PROFILE, float), D["fillet"])
    return np.array([0.435, y, profile_top(bprof, 0.435) + 0.0043])


def joint_hose_stick_end(y):
    """암 쪽 고정 엘보 시작점 (암 좌표) = 암 보조 배관 커플링 입구 (x 0.050)."""
    sprof = fillet(np.asarray(I.REAL_STICK_PROFILE, float), D["fillet"] * 0.8)
    return np.array([0.050, y, profile_mid(sprof, 0.05) + 0.010])


def joint_hoses(link_poses: dict, n: int = 14):
    """붐–암 관절을 넘는 유연 호스 두 줄 (world 꺾은선 [n, 3]). 양 끝은 고정 엘보(붐 윗면·암 커플링에서 옆으로 y = ±HOSE_Y)
    끝이고, 움직이는 구간은 y = ±HOSE_Y 에서 관절 핀 바깥으로 0.040 조절점(가운데 ≈ 0.020 휨)의 2 차 베지어 — 매 step 두 링크
    자세로 다시 계산한다(관절을 막대로 잇지 않게)."""
    Rb, pb = link_poses["boom"]
    Rs, ps = link_poses["stick"]
    pin = ps                                                # 암 원점 = 붐–암 핀
    out = []
    for sgn in (1.0, -1.0):
        a = pb + Rb @ (joint_hose_boom_end(0.0) + np.array([0.0, sgn * HOSE_Y, 0.0]))
        b = ps + Rs @ (joint_hose_stick_end(0.0) + np.array([0.0, sgn * HOSE_Y, 0.0]))
        mid = 0.5 * (a + b)
        o = mid - pin
        o -= (o @ Rs[:, 1]) * Rs[:, 1]
        o /= max(np.linalg.norm(o), 1e-9)
        t = np.linspace(0, 1, n)[:, None]
        curve = lambda s: (1 - t) ** 2 * a + 2 * (1 - t) * t * (mid + s * o) + t ** 2 * b
        length = lambda s: np.linalg.norm(np.diff(curve(s), axis=0), axis=1).sum()
        lo_, hi_ = 0.0, 0.12                                # 호스 길이 일정 (검토 4차: 관절각 따라 0.114~0.137 로 늘었다 줄었다)
        if length(lo_) < HOSE_LEN:
            for _ in range(40):
                s = 0.5 * (lo_ + hi_)
                lo_, hi_ = (s, hi_) if length(s) < HOSE_LEN else (lo_, s)
        out.append(curve(lo_))
    return out


def bucket_linkage(link_poses: dict):
    """{링크: (R, p)} world → (S, E, J) world [3] 씩 (y = 0 평면, 옆판 쌍은 sim 이 y 로 띄운다)."""
    Rs, ps = link_poses["stick"]
    Rb, pb = link_poses["bucket"]
    xb = Rs.T @ Rb[:, 0]                                    # 버킷 관절각 = 암 x 축에 대한 버킷 x 축의 y 둘레 각
    q = -float(np.arctan2(xb[2], xb[0]))
    S, E, J = linkage_stick_2d(q)
    to_w = lambda v: ps + Rs @ np.array([v[0], 0.0, v[1]])
    return to_w(S), to_w(E), to_w(J)
