"""
real_shape.py — 실기(Fumotec PC-490 = Komatsu PC490LC 1:14.5) 링크 형상 메시와 질량 특성 (순수 numpy, Jetson 에서도 돈다).

값은 전부 interface.REAL_* (사양서 ÷ 14.5 · 영상 옆모습 · 추정, 출처는 거기 주석). 옆모습 다각형을 옆 방향(y)으로 밀어
(extrude) 닫힌 삼각형 메시를 만든다. 보기용·질량 분포용이다 — 실기 모양을 정밀하게 재현하지 않는다(폭은 일정, 실린더·
난간 없음, 버킷은 속이 찬 옆판 실루엣).
"""

from __future__ import annotations

import numpy as np

from . import interface as I

LINKS = ("base_link", "cab", "boom", "stick", "bucket")


def _ccw(poly):
    p = np.asarray(poly, float)
    area = 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    return p if area > 0 else p[::-1]


def triangulate(poly) -> np.ndarray:
    """단순 다각형(반시계) 귀 자르기 → 삼각형 인덱스 [T, 3]."""
    p = np.asarray(poly, float)
    idx = list(range(len(p)))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    guard = 0
    while len(idx) > 3:
        guard += 1
        if guard > 10 * len(p) ** 2:
            raise ValueError("다각형이 단순하지 않다 (귀를 못 찾음)")
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = p[i0], p[i1], p[i2]
            if cross(a, b, c) <= 1e-15:
                continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                q = p[j]
                if cross(a, b, q) >= 0 and cross(b, c, q) >= 0 and cross(c, a, q) >= 0:
                    inside = True
                    break
            if not inside:
                tris.append((i0, i1, i2))
                idx.pop(k)
                break
    tris.append(tuple(idx))
    return np.array(tris, int)


def extrude(poly_xz, y0: float, y1: float):
    """(x, z) 다각형을 y0 → y1 로 민 닫힌 메시 (verts [V,3], tris [T,3], 바깥 법선)."""
    p = _ccw(poly_xz)
    n = len(p)
    v = np.vstack([np.c_[p[:, 0], np.full(n, y0), p[:, 1]], np.c_[p[:, 0], np.full(n, y1), p[:, 1]]])
    cap = triangulate(p)                                 # 반시계 (x, z) 삼각형의 법선은 −y → y0 뚜껑 그대로, y1 은 뒤집는다
    side = []
    for i in range(n):
        j = (i + 1) % n
        side += [(i, j + n, j), (i, i + n, j + n)]       # 법선 = 모서리 오른쪽 (반시계 다각형의 바깥)
    T = np.vstack([cap, cap[:, [0, 2, 1]] + n, np.array(side, int)])
    if signed_volume(v, T) < 0:                          # y0 > y1 이면 전부 뒤집힌다
        T = T[:, [0, 2, 1]]
    return v, T


def box(lo, hi):
    (x0, x1), (y0, y1), (z0, z1) = zip(lo, hi)
    return extrude([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], y0, y1)


def extrude_z(poly_xy, z0: float, z1: float):
    """평면도 (x, y) 다각형을 z0 → z1 로 민 닫힌 메시 (바깥 법선)."""
    V, T = extrude(poly_xy, z0, z1)                      # (x, z) 로 민 것 → y·z 를 바꾼다(손 방향이 뒤집힌다)
    V = V[:, [0, 2, 1]]
    if signed_volume(V, T) < 0:
        T = T[:, [0, 2, 1]]
    return V, T


def clip(poly, axis: int, value: float, keep_below: bool):
    """다각형을 직선 (axis 좌표 = value) 으로 자른다 (Sutherland–Hodgman). keep_below=True 면 좌표 ≤ value 쪽."""
    p = np.asarray(poly, float)
    inside = (p[:, axis] <= value) if keep_below else (p[:, axis] >= value)
    out = []
    for i in range(len(p)):
        a, b = p[i - 1], p[i]
        ia, ib = inside[i - 1], inside[i]
        if ia != ib:
            t = (value - a[axis]) / (b[axis] - a[axis])
            out.append(a + t * (b - a))
        if ib:
            out.append(b)
    return _clean(np.array(out))


def _clean(p, eps=1e-9):
    """겹친 점·일직선 가운데 점을 뺀다 (자른 선 위의 꼭짓점이 두 번 들어간다)."""
    p = np.asarray(p, float)
    changed = True
    while changed and len(p) > 3:
        changed = False
        keep = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1) > eps
        if not keep.all():
            p, changed = p[keep], True
            continue
        a, b = np.roll(p, 1, axis=0) - p, np.roll(p, -1, axis=0) - p
        col = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) < eps * eps * 1e3
        if col.any():
            p, changed = np.delete(p, int(np.argmax(col)), axis=0), True
    return p


def cylinder_y(radius, y0, y1, x=0.0, z=0.0, n=20):
    """y 축 원기둥 (x, z 중심) — 핀 보스·궤도 휠."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return extrude(np.c_[x + radius * np.cos(a), z + radius * np.sin(a)], y0, y1)


def stadium(length, height, cx, n_arc=10):
    """궤도 옆모습: 길이·높이, 앞뒤 끝이 반원 (x 중심 cx, 바닥 z 0)."""
    r = height / 2
    a = np.linspace(-np.pi / 2, np.pi / 2, n_arc)
    front = np.c_[cx + length / 2 - r + r * np.cos(a), r + r * np.sin(a)]
    back = np.c_[cx - length / 2 + r - r * np.cos(a), r - r * np.sin(a)]
    return np.vstack([front, back])


def bucket_side_profile():
    """버킷 옆판 다각형 = 등 외곽(날 밑 → 힌지 → 윗날) + 입 테두리(윗날 → 날 밑, 오목)."""
    return np.vstack([I.REAL_BUCKET_BACK, I.REAL_BUCKET_MOUTH[1:-1]])


def _offset_polyline(path, d, toward):
    """열린 꺾은선을 각 점의 수직 방향으로 d 만큼 — toward 점 쪽으로."""
    p = np.asarray(path, float)
    t = np.gradient(p, axis=0)
    nrm = np.c_[-t[:, 1], t[:, 0]] / np.linalg.norm(t, axis=1, keepdims=True)
    sgn = np.sign(((np.asarray(toward) - p) * nrm).sum(1, keepdims=True))
    return p + d * sgn * nrm


def bucket_mesh(width=None, plate=None):
    """버킷: 옆판 두 장(C 자, 두께 plate) + 감싸는 판(등 외곽을 따라 두께 plate, 전체 폭) + 톱니. 입은 열려 있다."""
    width = I.REAL_BUCKET_WIDTH_M if width is None else width
    plate = I.REAL_BUCKET_PLATE_M if plate is None else plate
    side = bucket_side_profile()
    back = np.asarray(I.REAL_BUCKET_BACK, float)
    inner = _offset_polyline(back, plate, side.mean(0))
    wrap = np.vstack([back, inner[::-1]])
    hw = width / 2
    parts = [extrude(side, hw - plate, hw), extrude(side, -hw, -hw + plate), extrude(wrap, -hw + plate, hw - plate)]
    base, tip = back[0], np.array([I.REAL_TIP_LEN_M, 0.0])     # 날 밑 → 날끝
    d = tip - base
    nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    tw, th = I.REAL_BUCKET_TOOTH_SIZE_M
    tooth = [base - d * 0.15 + nrm * th / 2, tip, base - d * 0.15 - nrm * th / 2]     # 쐐기, 끝 = 날끝
    span = width - 2 * plate - tw
    for y in np.linspace(-span / 2, span / 2, I.REAL_BUCKET_TEETH):
        parts.append(extrude(tooth, y - tw / 2, y + tw / 2))
    return merge(*parts)


def bucket_parts(width=None, plate=None):
    """버킷 보이는 조각: 껍데기(옆판 두 장 + 감싸는 판), 톱니."""
    V, T = bucket_mesh(width, plate)
    n_teeth_v = I.REAL_BUCKET_TEETH * 6                 # 쐐기 하나 = 꼭짓점 6 개 (bucket_mesh 끝에 붙는다)
    k = len(V) - n_teeth_v
    shell_T = T[(T < k).all(1)]
    teeth_T = T[(T >= k).all(1)] - k
    return {"shell": (V[:k], shell_T), "teeth": (V[k:], teeth_T)}


# ─────────────────────────────────────────────────────────────────────
#  보이는 형상 (디자인) — 충돌·질량과 별개. 부품은 core real_design (실제 PC490LC 생김새를 따른다).
# ─────────────────────────────────────────────────────────────────────
def real_visual_parts() -> dict:
    """{링크: [(이름, 'mesh', (verts, tris), xyz, rpy, rgba)]} — real_design.visual_parts. 상표 표시는 넣지 않는다."""
    from .real_design import visual_parts
    return visual_parts()


def real_visual_groups() -> dict:
    """보이는 부품을 링크·색마다 한 메시로 합친다 → {링크: [(색 이름, (verts, tris), rgba)]} (URDF·STL 파일 수 줄이기)."""
    names = {tuple(v): k for k, v in I.REAL_COLORS.items()}
    out = {}
    for link, parts in real_visual_parts().items():
        groups = {}
        for _, kind, mesh, _xyz, _rpy, rgba in parts:
            groups.setdefault(tuple(rgba), []).append(mesh)
        out[link] = [(names.get(rgba, "c%d" % k), merge(*ms), rgba) for k, (rgba, ms) in enumerate(groups.items())]
    return out


def hyd_cylinder_segments(link_poses: dict) -> list:
    """유압 실린더 (보기용) — {링크: (R, p) world} → [(이름, 바닥 핀 [3], 로드 핀 [3], 실린더 반경, 로드 반경)].
    로드 쪽이 "linkage" 면 버킷 링크 장치가 만나는 핀(real_design.bucket_linkage)."""
    from .real_design import bucket_linkage
    out, J = [], None
    for name, pl, a, cl, b, rb, rr in I.REAL_HYD_CYLINDERS:
        Ra, pa = link_poses[pl]
        if cl == "linkage":
            J = bucket_linkage(link_poses)[2] if J is None else J
            end = J
        else:
            Rb, pb = link_poses[cl]
            end = pb + Rb @ np.asarray(b, float)
        out.append((name, pa + Ra @ np.asarray(a, float), end, rb, rr))
    return out


def merge(*meshes):
    V, T, off = [], [], 0
    for v, t in meshes:
        V.append(v); T.append(t + off); off += len(v)
    return np.vstack(V), np.vstack(T)


def signed_volume(V, T) -> float:
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def solid_mass_properties(V, T, mass):
    """균일 밀도 닫힌 메시 → (질량중심 [3], 관성 [3,3] 질량중심 기준). 원점 사면체 분해."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    Vt = vol.sum()
    com = ((a + b + c) / 4 * vol[:, None]).sum(0) / Vt
    s = a + b + c
    C = np.zeros((3, 3))
    for vi, ai, bi, ci, si in zip(vol, a, b, c, s):
        C += vi / 20 * (np.outer(ai, ai) + np.outer(bi, bi) + np.outer(ci, ci) + np.outer(si, si))
    rho = mass / Vt
    C *= rho
    J0 = np.trace(C) * np.eye(3) - C                     # 원점 기준
    J = J0 - mass * (com @ com * np.eye(3) - np.outer(com, com))
    return com, J


def _box_lohi(b):
    return box((b[0][0], b[1][0], b[2][0]), (b[0][1], b[1][1], b[2][1]))


def upper_parts():
    """상부 선회체 조각 {이름: 메시} (cab 좌표): 뒤 몸체(전체 폭) · 앞 왼쪽(운전실 아래) · 앞 오른쪽(탱크) · 홈 바닥 · 운전실.
    앞 가운데 홈(|y| < REAL_UPPER_CHANNEL_HALF_WIDTH_M)에 붐 발이 들어간다."""
    hw, ch, xb = I.REAL_UPPER_HALF_WIDTH_M, I.REAL_UPPER_CHANNEL_HALF_WIDTH_M, I.REAL_UPPER_CHANNEL_BACK_X_M
    prof = np.asarray(I.REAL_UPPER_PROFILE, float)
    rear, front = clip(prof, 0, xb, True), clip(prof, 0, xb, False)
    zf = I.REAL_UPPER_CHANNEL_FLOOR_Z_M
    x_front = float(prof[:, 0].max())
    return {
        "house": extrude(rear, -hw, hw),
        "front_left": extrude(front, ch, hw),
        "front_right": extrude(front, -hw, -ch),
        "channel_floor": box((xb, -ch, float(prof[:, 1].min())), (x_front, ch, zf)),
        "operator_cab": _box_lohi(I.REAL_OPERATOR_CAB_BOX),
    }


def boom_parts():
    """붐 = 몸통(포크 앞까지 전체 폭) + 포크 두 장(암 옆면 바깥)."""
    w = I.REAL_BOOM_WIDTH_M / 2
    gap = I.REAL_STICK_WIDTH_M / 2 + I.REAL_JOINT_CLEARANCE_M
    prof = np.asarray(I.REAL_BOOM_PROFILE, float)
    body, nose = clip(prof, 0, I.REAL_BOOM_FORK_X_M, True), clip(prof, 0, I.REAL_BOOM_FORK_X_M, False)
    return {"body": extrude(body, -w, w), "fork_left": extrude(nose, gap, w), "fork_right": extrude(nose, -w, -gap)}


def track_parts():
    g, s = I.REAL_TRACK_GAUGE_M / 2, I.REAL_TRACK_SHOE_WIDTH_M / 2
    trk = stadium(I.REAL_TRACK_LENGTH_M, I.REAL_TRACK_HEIGHT_M, I.REAL_TRACK_CENTER_X_M)
    return {"track_left": extrude(trk, g - s, g + s), "track_right": extrude(trk, -g - s, -g + s),
            "carbody": _box_lohi(I.REAL_CARBODY_BOX)}


def real_link_meshes() -> dict:
    """링크 좌표의 닫힌 메시 {링크: (verts, tris)} — 충돌·질량용 (보이는 형상은 real_visual_parts). 값은 interface.REAL_*."""
    return {
        "base_link": merge(*track_parts().values()),
        "cab": merge(*upper_parts().values()),
        "boom": merge(*boom_parts().values()),
        "stick": extrude(I.REAL_STICK_PROFILE, -I.REAL_STICK_WIDTH_M / 2, I.REAL_STICK_WIDTH_M / 2),
        "bucket": bucket_mesh(),
    }


def real_inertials(meshes: dict | None = None) -> dict:
    """{링크: (질량, 질량중심, 관성)} — 질량 interface.REAL_MASS_KG 를 형상에 균일하게 나눴다(겹친 부분은 두 번 센다)."""
    from .mass_props import box_inertia, combine
    meshes = real_link_meshes() if meshes is None else meshes
    out = {}
    for k, (V, T) in meshes.items():
        m = I.REAL_MASS_KG[k]
        if k == "cab":                                   # 카운터웨이트를 뒤끝 상자에 따로 (interface 주석)
            cw = I.REAL_COUNTERWEIGHT_KG
            com, J = solid_mass_properties(V, T, m - cw)
            lo, hi = np.array(I.REAL_COUNTERWEIGHT_BOX).T
            m, com, J = combine([(m - cw, com, J), (cw, (lo + hi) / 2, box_inertia(cw, hi - lo))])
        else:
            com, J = solid_mass_properties(V, T, m)
        out[k] = (float(m), np.asarray(com), np.asarray(J))
    return out


# ─────────────────────────────────────────────────────────────────────
#  팔 간섭 (옆모습, 팔 평면) — 이웃 링크끼리는 PhysX 자기 충돌이 검사하지 않으므로 관절 한계로 막는다
# ─────────────────────────────────────────────────────────────────────
def _arm_frames_2d(q):
    """cab 좌표 (x, z) 의 링크 원점·각 {boom, stick, bucket}. 관절각 + = x 를 −z 쪽으로."""
    th, o, out = 0.0, np.array([I.REAL_P_BOOM[0], I.REAL_P_BOOM[2]]), {}
    nxt = {"boom": I.REAL_P_STICK, "stick": I.REAL_P_BUCKET}
    for j, k in enumerate(("boom", "stick", "bucket")):
        th -= float(q[j])
        out[k] = (o.copy(), th)
        if k in nxt:
            c, s = np.cos(th), np.sin(th)
            o = o + np.array([c * nxt[k][0] - s * nxt[k][2], s * nxt[k][0] + c * nxt[k][2]])
    return out


def _to_world(poly, frame):
    o, th = frame
    c, s = np.cos(th), np.sin(th)
    p = np.asarray(poly, float)
    return o + p @ np.array([[c, s], [-s, c]])


def _pip(pts, poly):
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x0, y0 = poly[:, 0][None], poly[:, 1][None]
    x1, y1 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    cond = (y0 > y) != (y1 > y)
    xi = x0 + (y - y0) * (x1 - x0) / np.where(y1 == y0, 1e-12, y1 - y0)
    return ((cond & (x < xi)).sum(1) % 2) == 1


def _densify(poly, step=0.002):
    p = np.asarray(poly, float)
    out = [a + (b - a) * np.linspace(0, 1, max(1, int(np.ceil(np.linalg.norm(b - a) / step))), endpoint=False)[:, None]
           for a, b in zip(p, np.roll(p, -1, axis=0))]
    return np.vstack(out)


def _overlap(pa, pb, exclude=None, r_ex=0.0) -> bool:
    A, B = _densify(pa), _densify(pb)
    if exclude is not None:
        A, B = A[np.linalg.norm(A - exclude, axis=1) > r_ex], B[np.linalg.norm(B - exclude, axis=1) > r_ex]
    return bool(_pip(A, pb).any() or _pip(B, pa).any())


def adjacent_contact_shapes():
    """이웃 링크 쌍마다 옆 방향(y)으로 겹치는 부분의 옆모습 (링크 좌표 (x, z))."""
    prof = np.asarray(I.REAL_UPPER_PROFILE, float)
    xb, zf = I.REAL_UPPER_CHANNEL_BACK_X_M, I.REAL_UPPER_CHANNEL_FLOOR_Z_M
    x_front, z_bot = float(prof[:, 0].max()), float(prof[:, 1].min())
    side = bucket_side_profile()
    back = np.asarray(I.REAL_BUCKET_BACK, float)
    wrap = np.vstack([back, _offset_polyline(back, I.REAL_BUCKET_PLATE_M, side.mean(0))[::-1]])
    tip, base = np.array([I.REAL_TIP_LEN_M, 0.0]), back[0]
    d = tip - base
    nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    th = I.REAL_BUCKET_TOOTH_SIZE_M[1]
    tooth = np.array([base - d * 0.15 + nrm * th / 2, tip, base - d * 0.15 - nrm * th / 2])
    return {
        "upper_for_boom": [clip(prof, 0, xb, True), np.array([(xb, z_bot), (x_front, z_bot), (x_front, zf), (xb, zf)])],
        "boom": [np.asarray(I.REAL_BOOM_PROFILE, float)],
        "boom_for_stick": [clip(np.asarray(I.REAL_BOOM_PROFILE, float), 0, I.REAL_BOOM_FORK_X_M, True)],
        "stick": [np.asarray(I.REAL_STICK_PROFILE, float)],
        "bucket_for_stick": [wrap, tooth],
    }


def adjacent_contacts(q, r_bucket_pin: float | None = None) -> list:
    """관절각 q 에서 닿은 이웃 링크 쌍 ['boom-upper', 'stick-boom', 'bucket-stick']. 버킷 힌지 둘레(귀가 암을 감싸는 곳)는
    r_bucket_pin (기본 I.REAL_BUCKET_EAR_R_M) 안을 뺀다."""
    r_bucket_pin = I.REAL_BUCKET_EAR_R_M if r_bucket_pin is None else r_bucket_pin
    F = _arm_frames_2d(q)
    S = adjacent_contact_shapes()
    up = (np.zeros(2), 0.0)
    hits = []
    if any(_overlap(_to_world(a, F["boom"]), _to_world(b, up)) for a in S["boom"] for b in S["upper_for_boom"]):
        hits.append("boom-upper")
    if any(_overlap(_to_world(a, F["stick"]), _to_world(b, F["boom"])) for a in S["stick"] for b in S["boom_for_stick"]):
        hits.append("stick-boom")
    pin = F["bucket"][0]
    if any(_overlap(_to_world(a, F["bucket"]), _to_world(b, F["stick"]), pin, r_bucket_pin)
           for a in S["bucket_for_stick"] for b in S["stick"]):
        hits.append("bucket-stick")
    return hits


def track_contact_points() -> np.ndarray:
    """궤도 바닥의 네 모서리 (base_link 좌표) [4, 3] — 앞왼·앞오·뒤왼·뒤오 (base_state._SIDES 순).
    평평한 바닥의 앞뒤 끝(반원 시작점) × 좌우 궤도 중심선."""
    r = I.REAL_TRACK_HEIGHT_M / 2
    xf = I.REAL_TRACK_CENTER_X_M + I.REAL_TRACK_LENGTH_M / 2 - r
    xb = I.REAL_TRACK_CENTER_X_M - I.REAL_TRACK_LENGTH_M / 2 + r
    g = I.REAL_TRACK_GAUGE_M / 2
    return np.array([(xf, g, 0.0), (xf, -g, 0.0), (xb, g, 0.0), (xb, -g, 0.0)])


def write_stl(path, V, T) -> None:
    """이진 STL."""
    v = np.asarray(V, np.float32)[np.asarray(T)]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(v), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, v
    with open(path, "wb") as f:
        f.write(b"excavator_sim2real real_shape".ljust(80, b" "))
        f.write(np.uint32(len(rec)).tobytes())
        f.write(rec.tobytes())
