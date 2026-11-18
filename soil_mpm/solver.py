"""Batched MLS-MPM 흙 + 움직이는 버킷 강체 경계 (NVIDIA Warp, GPU/CPU).

한 프로세스 안의 여러 env 를 한 번에 푼다. 입자는 env 별로 같은 수, 격자는 env 별 4-D 배열
[E, gx, gy, gz]. 좌표는 env 원점 기준 (z 위, 지면 z = 0).

한 substep (USL, LearnMPM/diffmpm 순서를 MLS-MPM 으로):
  1. 버킷 자세 보간         p(s) = p0 + v s,  R(s) = exp(ω s) R0
  2. P2G                    질량·운동량 + 응력 내력 (MLS: −dt V σ ∇N)
  3. 절점 갱신              중력, 지면·드롭존 울타리·도메인 벽, **버킷 Coulomb 마찰 접촉**
                            (CB-Geo contact_friction) — 흙 운동량 변화의 반대를 버킷 충격량으로 적립
  4. G2P                    APIC 속도·속도구배, 위치 갱신, 입자 단위 관통 복구
  5. 응력 갱신              Jaumann 회전 + 탄성 시행 + Mohr-Coulomb 주응력 되돌림
                            (excavator_core.soil_mpm.mc_return_principal 과 같은 분기)

`step(pivot, R, dt)` 는 물리 1 step(1/60 s)을 substep 으로 나눠 풀고, 그동안 버킷이 받은 평균
힘·토크(world, 토크는 새 pivot 기준)를 돌려준다. Isaac 쪽은 이를 다음 물리 step 에 버킷 링크에
건다(명시적 결합, 1 step 지연 — 드라이브 강성 1.6e7 이라 팔은 사실상 위치 제어).

강체 경계는 여러 개(body)일 수 있다: body 마다 OBB 패널(버킷 여섯 장)과/또는 삼각형 메시 껍질(굴착기
링크의 보이는 메시, 두께 2 × shell)을 붙인다. body 가 B > 1 개면 자세는 [E,B,3]·[E,B,3,3] 로 넣고
`StepReport.body_force/body_torque` [E,B,3] 로 body 별 반력(토크는 그 body 원점 기준)을 받는다.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import warp as wp

from excavator_core import interface as I
from excavator_core import soil_mpm as S

PAD = 3   # 격자 여백 칸: 2차 B-spline 지지(3) 가 도메인 경계 밖으로 나가지 않게


# ── 기하 함수 ──────────────────────────────────────────────────────────────────
@wp.func
def box_sdf_n(p: wp.vec3, c: wp.vec3, Rp: wp.mat33, h: wp.vec3):
    """OBB 부호거리와 바깥 법선 (p, 결과 모두 OBB 를 정의한 프레임)."""
    q = wp.transpose(Rp) * (p - c)
    d = wp.vec3(wp.abs(q[0]) - h[0], wp.abs(q[1]) - h[1], wp.abs(q[2]) - h[2])
    dm = wp.vec3(wp.max(d[0], 0.0), wp.max(d[1], 0.0), wp.max(d[2], 0.0))
    out = wp.length(dm)
    n = wp.vec3(0.0, 0.0, 1.0)
    sdf = float(0.0)
    if out > 0.0:
        sdf = out
        n = wp.vec3(dm[0] * wp.sign(q[0]), dm[1] * wp.sign(q[1]), dm[2] * wp.sign(q[2])) / out
    else:
        sdf = wp.max(d[0], wp.max(d[1], d[2]))
        if d[0] >= d[1] and d[0] >= d[2]:
            n = wp.vec3(wp.sign(q[0]), 0.0, 0.0)
        elif d[1] >= d[2]:
            n = wp.vec3(0.0, wp.sign(q[1]), 0.0)
        else:
            n = wp.vec3(0.0, 0.0, wp.sign(q[2]))
    return sdf, Rp * n


@wp.func
def body_sdf_n(x: wp.vec3, e: int, nb_: int, piv: wp.array(dtype=wp.vec3), rot: wp.array(dtype=wp.mat33),
               pc: wp.array(dtype=wp.vec3), pr: wp.array(dtype=wp.mat33), ph: wp.array(dtype=wp.vec3),
               pb: wp.array(dtype=int), mid: wp.array(dtype=wp.uint64), mb: wp.array(dtype=int),
               mlo: wp.array(dtype=wp.vec3), mhi: wp.array(dtype=wp.vec3), shell: float):
    """env e 의 모든 강체 경계(패널 OBB + 메시 껍질) 중 최소 부호거리, world 법선, 그 body 번호.
    메시는 닫혀 있지 않아도 되게 껍질로 본다: sdf = (가장 가까운 삼각형까지 거리) − shell."""
    best = float(1.0e9)
    nbest = wp.vec3(0.0, 0.0, 1.0)
    bbest = int(-1)
    for j in range(pc.shape[0]):
        k = e * nb_ + pb[j]
        R = rot[k]
        sdf, n = box_sdf_n(wp.transpose(R) * (x - piv[k]), pc[j], pr[j], ph[j])
        if sdf < best:
            best = sdf
            nbest = R * n
            bbest = pb[j]
    for j in range(mid.shape[0]):
        k = e * nb_ + mb[j]
        R = rot[k]
        xl = wp.transpose(R) * (x - piv[k])
        lo = mlo[j]
        hi = mhi[j]
        inside_box = xl[0] > lo[0] - shell and xl[1] > lo[1] - shell and xl[2] > lo[2] - shell
        inside_box = inside_box and xl[0] < hi[0] + shell and xl[1] < hi[1] + shell and xl[2] < hi[2] + shell
        if inside_box:
            q = wp.mesh_query_point_no_sign(mid[j], xl, shell)
            if q.result:
                d = xl - wp.mesh_eval_position(mid[j], q.face, q.u, q.v)
                dist = wp.length(d)
                n = wp.mesh_eval_face_normal(mid[j], q.face)
                if dist > 1.0e-6:
                    n = d / dist
                sdf = dist - shell
                if sdf < best:
                    best = sdf
                    nbest = R * n
                    bbest = mb[j]
    return best, nbest, bbest


@wp.func
def ring_sdf_n(x: wp.vec3, ring: wp.vec4, ring_h: float):
    """드롭존 울타리(속 빈 원통 벽): 중심 (ring.x, ring.y), 반경 ring.z, 두께 ring.w, 높이 ring_h."""
    dx = x[0] - ring[0]
    dy = x[1] - ring[1]
    r = wp.sqrt(dx * dx + dy * dy) + 1.0e-9
    dr = wp.abs(r - ring[2]) - 0.5 * ring[3]
    dz = x[2] - ring_h
    s = wp.sign(r - ring[2])
    n_rad = wp.vec3(s * dx / r, s * dy / r, 0.0)
    if dz > dr:
        return dz, wp.vec3(0.0, 0.0, 1.0)
    return dr, n_rad


@wp.func
def coulomb(v: wp.vec3, vb: wp.vec3, n: wp.vec3, mu: float):
    """강체 경계 Coulomb 마찰 (CB-Geo contact_friction 의 강체판): 파고드는 법선 상대속도를
    지우고 접선 상대속도를 μ|Δv_n| 만큼 줄인다. 떨어지는 쪽(v_n ≥ 0)은 건드리지 않는다."""
    rel = v - vb
    vn = wp.dot(rel, n)
    if vn >= 0.0:
        return v
    t = rel - vn * n
    tl = wp.length(t)
    scale = float(0.0)
    if tl > 1.0e-12:
        scale = wp.max(0.0, 1.0 + mu * vn / tl)
    return vb + scale * t


@wp.func
def quad_w(f: float, o: int):
    if o == 0:
        return 0.5 * (1.5 - f) * (1.5 - f)
    if o == 1:
        return 0.75 - (f - 1.0) * (f - 1.0)
    return 0.5 * (f - 0.5) * (f - 0.5)


# ── Mohr-Coulomb ───────────────────────────────────────────────────────────────
@wp.func
def dmul(b: wp.vec3, lam: float, G: float):
    tr = b[0] + b[1] + b[2]
    return wp.vec3(lam * tr + 2.0 * G * b[0], lam * tr + 2.0 * G * b[1], lam * tr + 2.0 * G * b[2])


@wp.func
def mc_principal(s: wp.vec3, lam: float, G: float, sphi: float, spsi: float, k: float, apex: float, tcut: float):
    """excavator_core.soil_mpm.mc_return_principal 의 Warp 판 (s 내림차순, 인장 +)."""
    a = wp.vec3(1.0 + sphi, 0.0, sphi - 1.0)
    b = wp.vec3(1.0 + spsi, 0.0, spsi - 1.0)
    out = s
    f = wp.dot(a, s) - k
    if f > 0.0:
        Db = dmul(b, lam, G)
        r = s - (f / wp.dot(a, Db)) * Db
        zone = int(1)
        if r[1] > r[0] or r[2] > r[1]:
            a2 = wp.vec3(1.0 + sphi, sphi - 1.0, 0.0)
            b2 = wp.vec3(1.0 + spsi, spsi - 1.0, 0.0)
            if r[1] > r[0]:
                a2 = wp.vec3(0.0, 1.0 + sphi, sphi - 1.0)
                b2 = wp.vec3(0.0, 1.0 + spsi, spsi - 1.0)
            Db2 = dmul(b2, lam, G)
            A00 = wp.dot(a, Db)
            A01 = wp.dot(a, Db2)
            A10 = wp.dot(a2, Db)
            A11 = wp.dot(a2, Db2)
            f2 = wp.dot(a2, s) - k
            det = A00 * A11 - A01 * A10
            l1 = (f * A11 - A01 * f2) / det
            l2 = (A00 * f2 - A10 * f) / det
            r = s - l1 * Db - l2 * Db2
            zone = 2
            if l1 < 0.0 or l2 < 0.0:
                zone = 3
        if zone != 3 and wp.max(r[0], wp.max(r[1], r[2])) > apex + 1.0e-6 * wp.max(1.0, wp.abs(apex)):
            zone = 3
        if zone == 3:
            out = wp.vec3(apex, apex, apex)
        else:
            out = r
    return wp.vec3(wp.min(out[0], tcut), wp.min(out[1], tcut), wp.min(out[2], tcut))


@wp.func
def mc_tensor(sig: wp.mat33, lam: float, G: float, sphi: float, spsi: float, k: float, apex: float, tcut: float):
    Q, d = wp.eig3(sig)
    # 내림차순 인덱스
    i0 = int(0)
    i1 = int(1)
    i2 = int(2)
    if d[i1] > d[i0]:
        t = i0
        i0 = i1
        i1 = t
    if d[i2] > d[i1]:
        t = i1
        i1 = i2
        i2 = t
    if d[i1] > d[i0]:
        t = i0
        i0 = i1
        i1 = t
    r = mc_principal(wp.vec3(d[i0], d[i1], d[i2]), lam, G, sphi, spsi, k, apex, tcut)
    c0 = wp.vec3(Q[0, i0], Q[1, i0], Q[2, i0])
    c1 = wp.vec3(Q[0, i1], Q[1, i1], Q[2, i1])
    c2 = wp.vec3(Q[0, i2], Q[1, i2], Q[2, i2])
    return r[0] * wp.outer(c0, c0) + r[1] * wp.outer(c1, c1) + r[2] * wp.outer(c2, c2)


@wp.kernel
def mc_tensor_kernel(sig: wp.array(dtype=wp.mat33), out: wp.array(dtype=wp.mat33), lam: float, G: float,
                     sphi: float, spsi: float, k: float, apex: float, tcut: float):
    """시험용: numpy 기준과 대조한다 (tests/test_soil_mpm_warp.py)."""
    i = wp.tid()
    out[i] = mc_tensor(sig[i], lam, G, sphi, spsi, k, apex, tcut)


# ── substep 커널 ───────────────────────────────────────────────────────────────
@wp.kernel
def pose_kernel(p0: wp.array(dtype=wp.vec3), R0: wp.array(dtype=wp.mat33), lin: wp.array(dtype=wp.vec3),
                ang: wp.array(dtype=wp.vec3), s: float,
                piv: wp.array(dtype=wp.vec3), rot: wp.array(dtype=wp.mat33)):
    k = wp.tid()                     # = env × B + body
    w = ang[k]
    a = wp.length(w) * s
    Rs = R0[k]
    if a > 1.0e-12:
        Rs = wp.quat_to_matrix(wp.quat_from_axis_angle(w / wp.length(w), a)) * R0[k]
    piv[k] = p0[k] + lin[k] * s
    rot[k] = Rs


@wp.kernel
def p2g_kernel(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33),
               sig: wp.array(dtype=wp.mat33), vol: wp.array(dtype=float), env: wp.array(dtype=int),
               pmass: float, dx: float, glo: wp.vec3, dt: float,
               gm: wp.array4d(dtype=float), gv: wp.array4d(dtype=wp.vec3)):
    p = wp.tid()
    e = env[p]
    g = (x[p] - glo) / dx
    bx = int(wp.floor(g[0] - 0.5))
    by = int(wp.floor(g[1] - 0.5))
    bz = int(wp.floor(g[2] - 0.5))
    f = wp.vec3(g[0] - float(bx), g[1] - float(by), g[2] - float(bz))
    affine = pmass * C[p] - (dt * vol[p] * 4.0 / (dx * dx)) * sig[p]
    mv = pmass * v[p]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                w = quad_w(f[0], i) * quad_w(f[1], j) * quad_w(f[2], k)
                dpos = (wp.vec3(float(i), float(j), float(k)) - f) * dx
                wp.atomic_add(gm, e, bx + i, by + j, bz + k, w * pmass)
                wp.atomic_add(gv, e, bx + i, by + j, bz + k, w * (mv + affine * dpos))


@wp.kernel
def grid_kernel(gm: wp.array4d(dtype=float), gv: wp.array4d(dtype=wp.vec3), dx: float, glo: wp.vec3,
                lo: wp.vec3, hi: wp.vec3, dt: float, gravity: wp.vec3,
                piv: wp.array(dtype=wp.vec3), rot: wp.array(dtype=wp.mat33),
                lin: wp.array(dtype=wp.vec3), ang: wp.array(dtype=wp.vec3), bucket_on: wp.array(dtype=int),
                nb_: int, pc: wp.array(dtype=wp.vec3), pr: wp.array(dtype=wp.mat33), ph: wp.array(dtype=wp.vec3),
                pb: wp.array(dtype=int), mid: wp.array(dtype=wp.uint64), mb: wp.array(dtype=int),
                mlo: wp.array(dtype=wp.vec3), mhi: wp.array(dtype=wp.vec3), shell: float,
                ring: wp.vec4, ring_h: float, ring_on: int,
                mu_b: float, mu_g: float, mu_w: float, skin: float,
                imp: wp.array(dtype=wp.vec3), ximp: wp.array(dtype=wp.vec3)):
    e, i, j, k = wp.tid()
    m = gm[e, i, j, k]
    if m <= 0.0:
        return
    v = gv[e, i, j, k] / m + dt * gravity
    xn = glo + wp.vec3(float(i), float(j), float(k)) * dx
    # 굴착기 강체들 (움직이는 경계) — 흙 운동량 변화의 반대가 그 body 의 충격량
    if bucket_on[e] != 0:
        sdf, n, b = body_sdf_n(xn, e, nb_, piv, rot, pc, pr, ph, pb, mid, mb, mlo, mhi, shell)
        if sdf < skin:
            kb = e * nb_ + b
            vb = lin[kb] + wp.cross(ang[kb], xn - piv[kb])
            vnew = coulomb(v, vb, n, mu_b)
            J = -m * (vnew - v)
            wp.atomic_add(imp, kb, J)
            wp.atomic_add(ximp, kb, wp.cross(xn, J))
            v = vnew
    # 드롭존 울타리 (정적)
    if ring_on != 0:
        sdf, n = ring_sdf_n(xn, ring, ring_h)
        if sdf < 0.0:
            v = coulomb(v, wp.vec3(0.0, 0.0, 0.0), n, mu_w)
    # 지면 (z = 0, 정적, 흙 위 흙 마찰)
    if xn[2] <= 0.0:
        v = coulomb(v, wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0), mu_g)
    # 도메인 벽: 밖으로 나가는 성분만 막는다 (미끄럼)
    if xn[0] < lo[0] and v[0] < 0.0:
        v = wp.vec3(0.0, v[1], v[2])
    if xn[0] > hi[0] and v[0] > 0.0:
        v = wp.vec3(0.0, v[1], v[2])
    if xn[1] < lo[1] and v[1] < 0.0:
        v = wp.vec3(v[0], 0.0, v[2])
    if xn[1] > hi[1] and v[1] > 0.0:
        v = wp.vec3(v[0], 0.0, v[2])
    if xn[2] > hi[2] and v[2] > 0.0:
        v = wp.vec3(v[0], v[1], 0.0)
    gv[e, i, j, k] = v


@wp.kernel
def g2p_kernel(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33),
               sig: wp.array(dtype=wp.mat33), vol: wp.array(dtype=float), env: wp.array(dtype=int),
               dx: float, glo: wp.vec3, lo: wp.vec3, hi: wp.vec3, dt: float,
               gv: wp.array4d(dtype=wp.vec3),
               piv: wp.array(dtype=wp.vec3), rot: wp.array(dtype=wp.mat33),
               lin: wp.array(dtype=wp.vec3), ang: wp.array(dtype=wp.vec3), bucket_on: wp.array(dtype=int),
               nb_: int, pc: wp.array(dtype=wp.vec3), pr: wp.array(dtype=wp.mat33), ph: wp.array(dtype=wp.vec3),
               pb: wp.array(dtype=int), mid: wp.array(dtype=wp.uint64), mb: wp.array(dtype=int),
               mlo: wp.array(dtype=wp.vec3), mhi: wp.array(dtype=wp.vec3), shell: float,
               ring: wp.vec4, ring_h: float, ring_on: int,
               lam: float, G: float, sphi: float, spsi: float, kc: float, apex: float, tcut: float,
               vol0: float, pmass: float, fixups: wp.array(dtype=int),
               imp: wp.array(dtype=wp.vec3), ximp: wp.array(dtype=wp.vec3)):
    p = wp.tid()
    e = env[p]
    g = (x[p] - glo) / dx
    bx = int(wp.floor(g[0] - 0.5))
    by = int(wp.floor(g[1] - 0.5))
    bz = int(wp.floor(g[2] - 0.5))
    f = wp.vec3(g[0] - float(bx), g[1] - float(by), g[2] - float(bz))
    nv = wp.vec3(0.0, 0.0, 0.0)
    nC = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                w = quad_w(f[0], i) * quad_w(f[1], j) * quad_w(f[2], k)
                dpos = (wp.vec3(float(i), float(j), float(k)) - f) * dx
                gvi = gv[e, bx + i, by + j, bz + k]
                nv += w * gvi
                nC += (4.0 * w / (dx * dx)) * wp.outer(gvi, dpos)
    xp = x[p] + dt * nv
    # 입자 단위 관통 복구 (격자 경계가 놓친 경우만 — 지표 `fixups` 로 센다). 지운 법선 운동량도
    # 버킷 충격량에 넣는다: 빼면 버킷에 실린 흙 무게의 일부만 버킷에 걸린다(Isaac 실측: 운반 중
    # 연직력 1.1 kN vs 흙 무게 4.7 kN, 2026-11-01).
    if bucket_on[e] != 0:
        sdf, n, b = body_sdf_n(xp, e, nb_, piv, rot, pc, pr, ph, pb, mid, mb, mlo, mhi, shell)
        if sdf < 0.0:
            kb = e * nb_ + b
            xp = xp - sdf * n
            vb = lin[kb] + wp.cross(ang[kb], xp - piv[kb])
            vn = wp.dot(nv - vb, n)
            if vn < 0.0:
                nv = nv - vn * n
                J = pmass * vn * n          # 흙이 잃은 운동량 = 그 body 가 받은 충격량
                wp.atomic_add(imp, kb, J)
                wp.atomic_add(ximp, kb, wp.cross(xp, J))
            wp.atomic_add(fixups, e, 1)
    if ring_on != 0:
        sdf, n = ring_sdf_n(xp, ring, ring_h)
        if sdf < 0.0:
            xp = xp - sdf * n
            vn = wp.dot(nv, n)
            if vn < 0.0:
                nv = nv - vn * n
    if xp[2] < 0.0:
        xp = wp.vec3(xp[0], xp[1], 0.0)
        if nv[2] < 0.0:
            nv = wp.vec3(nv[0], nv[1], 0.0)
    xp = wp.vec3(wp.clamp(xp[0], lo[0], hi[0]), wp.clamp(xp[1], lo[1], hi[1]), wp.clamp(xp[2], lo[2], hi[2]))
    x[p] = xp
    v[p] = nv
    C[p] = nC
    # 응력: Jaumann 회전 + 탄성 시행 + Mohr-Coulomb 되돌림
    de = 0.5 * dt * (nC + wp.transpose(nC))
    W = 0.5 * dt * (nC - wp.transpose(nC))
    s = sig[p]
    s = s + W * s - s * W
    tr = de[0, 0] + de[1, 1] + de[2, 2]
    s = s + lam * tr * wp.identity(n=3, dtype=float) + 2.0 * G * de
    sig[p] = mc_tensor(s, lam, G, sphi, spsi, kc, apex, tcut)
    # 부피비 J = V/V0 를 물리 범위로 묶는다. 혼자 날아가는 입자는 APIC 가 속도구배(발산)를 그대로
    # 보존해 부피가 substep 마다 지수적으로 커지고 결국 inf·0 = NaN 이 됐다(2026-11-01 lift 중 실측).
    # 모래의 실제 부피 변화(팽창·다짐)는 ±수십 % 안이다.
    vol[p] = wp.clamp(vol[p] * (1.0 + tr), 0.7 * vol0, 1.5 * vol0)


# ── 파이썬 쪽 ──────────────────────────────────────────────────────────────────
@dataclass
class StepReport:
    force: np.ndarray        # [E,3] 버킷(primary body)이 받은 평균 힘 (N, world)
    torque: np.ndarray       # [E,3] 새 pivot 기준 평균 토크 (N·m, world)
    substeps: int
    fixups: np.ndarray       # [E]   입자 단위 관통 복구 횟수 (격자 경계가 놓친 것)
    body_force: np.ndarray = None    # [E,B,3] body 별 평균 힘
    body_torque: np.ndarray = None   # [E,B,3] 그 body 원점(새 자세) 기준 토크


class MPMSoil:
    """E 개 env 의 MPM 흙. 입자 수는 env 마다 같다.

    positions: [E,N,3] 또는 [N,3] (모든 env 에 복제), env 원점 기준.
    강체 경계: `panels`(OBB, body 번호 `panel_body`) + `meshes`([(body, verts [V,3], tris [T,3]), ...],
    body 프레임). body 가 하나(기본: 버킷 여섯 패널)면 자세는 [E,3]·[E,3,3], 여럿이면 [E,B,3]·[E,B,3,3].
    """

    def __init__(self, positions, particle_volume: float, num_envs: int | None = None,
                 material: S.Material | None = None, dx: float = I.MPM_DX_M,
                 lo=I.MPM_DOMAIN_LO, hi=I.MPM_DOMAIN_HI, device: str | None = None,
                 drop_zone=(float(I.DROP_NOMINAL[0]), float(I.DROP_NOMINAL[1]), 1.5, I.MPM_DROP_WALL_T_M,
                            I.BB_BOX_WALL_TOP),
                 panels=S.BUCKET_MPM_PANELS, v_max: float = 6.0, skin: float = I.MPM_BUCKET_SKIN_M,
                 panel_body=0, meshes=(), num_bodies: int | None = None, primary_body: int | None = None,
                 shell: float = I.MPM_LINK_SHELL_M):
        wp.init()
        self.device = wp.get_device(device)
        pos = np.asarray(positions, np.float32)
        if pos.ndim == 2:
            if num_envs is None:
                num_envs = 1
            pos = np.broadcast_to(pos, (num_envs,) + pos.shape).copy()
        self.E, self.N = pos.shape[:2]
        self.material = (material or S.Material()).validate()
        self.dx = float(dx)
        self.lo, self.hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        self.glo = self.lo - PAD * self.dx
        self.shape = tuple(int(math.ceil((self.hi[a] - self.lo[a]) / self.dx)) + 2 * PAD + 1 for a in range(3))
        self.v_max = float(v_max)
        self.skin = float(skin)
        self.shell = float(shell)
        self.pvol0 = float(particle_volume)
        self.set_material(self.material)
        d = self.device
        self.x = wp.array(pos.reshape(-1, 3), dtype=wp.vec3, device=d)
        self.v = wp.zeros(self.E * self.N, dtype=wp.vec3, device=d)
        self.C = wp.zeros(self.E * self.N, dtype=wp.mat33, device=d)
        self.sig = wp.zeros(self.E * self.N, dtype=wp.mat33, device=d)
        self.vol = wp.full(self.E * self.N, self.pvol0, dtype=float, device=d)
        self.env = wp.array(np.repeat(np.arange(self.E, dtype=np.int32), self.N), dtype=int, device=d)
        self.gm = wp.zeros((self.E,) + self.shape, dtype=float, device=d)
        self.gv = wp.zeros((self.E,) + self.shape, dtype=wp.vec3, device=d)
        # ── 강체 경계: 패널(OBB) ─────────────────────────────────────────────────
        c, r, h = S.panel_arrays(panels) if len(panels) else (np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3)))
        pb = np.broadcast_to(np.asarray(panel_body, np.int32), (len(c),)).copy()
        self.pc = wp.array(c.astype(np.float32), dtype=wp.vec3, device=d)
        self.pr = wp.array(r.astype(np.float32), dtype=wp.mat33, device=d)
        self.ph = wp.array(h.astype(np.float32), dtype=wp.vec3, device=d)
        self.pb = wp.array(pb, dtype=int, device=d)
        # ── 강체 경계: 메시 껍질 ──────────────────────────────────────────────────
        self._meshes = []                    # wp.Mesh 를 살려 둔다 (BVH)
        mb, mlo, mhi = [], [], []
        reach = {}                           # body 원점에서 경계까지 최대 거리 (substep 속도 추정용)
        for b, ctr, half in zip(pb, c, h):
            reach[int(b)] = max(reach.get(int(b), 0.), float(np.linalg.norm(np.abs(ctr) + np.linalg.norm(half))))
        for b, verts, tris in meshes:
            verts = np.asarray(verts, np.float32)
            tris = np.asarray(tris, np.int32).reshape(-1)
            self._meshes.append(wp.Mesh(points=wp.array(verts, dtype=wp.vec3, device=d),
                                        indices=wp.array(tris, dtype=int, device=d)))
            mb.append(int(b))
            mlo.append(verts.min(0))
            mhi.append(verts.max(0))
            reach[int(b)] = max(reach.get(int(b), 0.), float(np.linalg.norm(verts, axis=1).max()) + self.shell)
        self.mid = wp.array(np.array([mm.id for mm in self._meshes], np.uint64), dtype=wp.uint64, device=d)
        self.mb = wp.array(np.array(mb, np.int32), dtype=int, device=d)
        self.mlo = wp.array(np.array(mlo, np.float32).reshape(-1, 3), dtype=wp.vec3, device=d)
        self.mhi = wp.array(np.array(mhi, np.float32).reshape(-1, 3), dtype=wp.vec3, device=d)
        self.B = int(num_bodies) if num_bodies is not None else max([int(b) for b in pb] + mb + [0]) + 1
        if pb.size and pb.max() >= self.B or mb and max(mb) >= self.B:
            raise ValueError(f'body index out of range for num_bodies={self.B}')
        self.primary = int(pb[0] if pb.size else 0) if primary_body is None else int(primary_body)
        self.reach = np.array([reach.get(b, 0.) for b in range(self.B)])
        # ── 드롭존·자세 ──────────────────────────────────────────────────────────
        self.ring_on = int(drop_zone is not None)
        dz = drop_zone or (0., 0., 1., .1, 0.)
        self.ring, self.ring_h = wp.vec4(*map(float, dz[:4])), float(dz[4])
        K = self.E * self.B
        self.p0 = wp.zeros(K, dtype=wp.vec3, device=d)
        self.R0 = wp.array(np.tile(np.eye(3, dtype=np.float32), (K, 1, 1)), dtype=wp.mat33, device=d)
        self.lin = wp.zeros(K, dtype=wp.vec3, device=d)
        self.ang = wp.zeros(K, dtype=wp.vec3, device=d)
        self.piv = wp.zeros(K, dtype=wp.vec3, device=d)
        self.rot = wp.zeros(K, dtype=wp.mat33, device=d)
        self.bucket_on = wp.zeros(self.E, dtype=int, device=d)
        self.imp = wp.zeros(K, dtype=wp.vec3, device=d)
        self.ximp = wp.zeros(K, dtype=wp.vec3, device=d)
        self.fixups = wp.zeros(self.E, dtype=int, device=d)
        self._pose = None   # 마지막 자세 (numpy) [E,B,3], [E,B,3,3]
        self.time = 0.0

    def set_material(self, material: S.Material):
        """흙 재료를 바꾼다(입자 질량·Mohr-Coulomb 상수). 입자 위치·응력은 그대로라 보통 `reset_envs` 와 함께 쓴다."""
        m = self.material = material.validate()
        self.pmass = m.density * self.pvol0
        self._mc = (m.lame, m.shear, math.sin(math.radians(m.friction)), math.sin(math.radians(m.dilation)),
                    2 * m.cohesion * math.cos(math.radians(m.friction)),
                    min(m.apex, 1e12), min(m.tension_cutoff, 1e12))

    # ── 상태 입출력 ─────────────────────────────────────────────────────────────
    @property
    def mass_total(self) -> float:
        return self.pmass * self.N

    def positions(self) -> np.ndarray:
        return self.x.numpy().reshape(self.E, self.N, 3)

    def velocities(self) -> np.ndarray:
        return self.v.numpy().reshape(self.E, self.N, 3)

    def stresses(self) -> np.ndarray:
        return self.sig.numpy().reshape(self.E, self.N, 3, 3)

    def reset_envs(self, env_ids, positions):
        """선택 env 의 입자를 새 위치(정지, 무응력)로 되돌린다. positions: [len(ids),N,3] 또는 [N,3]."""
        ids = np.atleast_1d(np.asarray(env_ids, int))
        pos = np.asarray(positions, np.float32)
        if pos.ndim == 2:
            pos = np.broadcast_to(pos, (len(ids),) + pos.shape)
        if pos.shape[1:] != (self.N, 3):
            raise ValueError(f'reset needs {self.N} particles per env, got {pos.shape}')
        x, v, C, sig, vol = (a.numpy() for a in (self.x, self.v, self.C, self.sig, self.vol))
        for k, e in enumerate(ids):
            sl = slice(e * self.N, (e + 1) * self.N)
            x[sl], v[sl], C[sl], sig[sl], vol[sl] = pos[k], 0, 0, 0, self.pvol0
        for arr, val in ((self.x, x), (self.v, v), (self.C, C), (self.sig, sig), (self.vol, vol)):
            arr.assign(val)

    def _poses(self, pivot, R, n):
        """[n,3]·[n,3,3] (body 하나) 또는 [n,B,3]·[n,B,3,3] → [n,B,3], [n,B,3,3] (float64)."""
        p = np.asarray(pivot, np.float64).reshape(n, self.B, 3)
        return p, np.asarray(R, np.float64).reshape(n, self.B, 3, 3)

    def set_bucket(self, pivot, R, enabled=True):
        """강체(버킷·링크) 자세를 순간이동시킨다 (다음 step 의 시작 자세, 속도 0). reset·첫 step 전에 부른다."""
        pivot, R = self._poses(pivot, R, self.E)
        self._pose = (pivot.copy(), R.copy())
        on = np.broadcast_to(np.asarray(enabled, np.int32), (self.E,))
        self.bucket_on.assign(on.copy())

    def set_bucket_envs(self, env_ids, pivot, R):
        """선택 env 의 강체 자세만 순간이동 (reset 용). 나머지 env 는 그대로."""
        if self._pose is None:
            raise RuntimeError('call set_bucket() once before set_bucket_envs()')
        ids = np.atleast_1d(np.asarray(env_ids, int))
        p, Rm = self._pose
        p[ids], Rm[ids] = self._poses(pivot, R, len(ids))

    # ── 한 물리 step ────────────────────────────────────────────────────────────
    def step(self, pivot, R, dt: float = 1 / I.PHYSICS_HZ, n_sub: int | None = None) -> StepReport:
        """강체들을 이전 자세 → (pivot, R) 로 dt 동안 움직이며 흙을 푼다."""
        pivot, R = self._poses(pivot, R, self.E)
        if self._pose is None:
            self.set_bucket(pivot, R)
        p0, R0 = self._pose
        lin = np.zeros((self.E, self.B, 3))
        ang = np.zeros((self.E, self.B, 3))
        for e in range(self.E):
            for b in range(self.B):
                lin[e, b], ang[e, b] = S.pose_twist(p0[e, b], R0[e, b], pivot[e, b], R[e, b], dt)
        vb = np.linalg.norm(lin, axis=2) + np.linalg.norm(ang, axis=2) * self.reach      # 경계 위 최대 속도
        n = n_sub or max(1, math.ceil(dt / S.stable_dt(self.material, self.dx, max(self.v_max, float(vb.max())))))
        if n > I.MPM_MAX_SUBSTEPS:
            raise RuntimeError(f'MPM needs {n} substeps (> MPM_MAX_SUBSTEPS): boundary {vb.max():.1f} m/s')
        h = dt / n
        for arr, val in ((self.p0, p0), (self.R0, R0), (self.lin, lin), (self.ang, ang)):
            arr.assign(val.reshape(-1, *val.shape[2:]).astype(np.float32))      # [E·B, ...]
        self.imp.zero_()
        self.ximp.zero_()
        self.fixups.zero_()
        lo, hi, glo = (wp.vec3(*map(float, a)) for a in (self.lo, self.hi, self.glo))
        grav = wp.vec3(0.0, 0.0, -float(I.G_ACCEL))
        d = self.device
        P, Ep = self.E * self.N, (self.E,) + self.shape
        bnd = [self.B, self.pc, self.pr, self.ph, self.pb, self.mid, self.mb, self.mlo, self.mhi, self.shell]
        for sub in range(n):
            wp.launch(pose_kernel, dim=self.E * self.B, device=d,
                      inputs=[self.p0, self.R0, self.lin, self.ang, (sub + .5) * h, self.piv, self.rot])
            self.gm.zero_()
            self.gv.zero_()
            wp.launch(p2g_kernel, dim=P, device=d,
                      inputs=[self.x, self.v, self.C, self.sig, self.vol, self.env, self.pmass, self.dx, glo, h,
                              self.gm, self.gv])
            wp.launch(grid_kernel, dim=Ep, device=d,
                      inputs=[self.gm, self.gv, self.dx, glo, lo, hi, h, grav, self.piv, self.rot, self.lin,
                              self.ang, self.bucket_on, *bnd, self.ring, self.ring_h,
                              self.ring_on, I.MPM_BUCKET_FRICTION, I.MPM_GROUND_FRICTION, I.MPM_WALL_FRICTION,
                              self.skin, self.imp, self.ximp])
            wp.launch(g2p_kernel, dim=P, device=d,
                      inputs=[self.x, self.v, self.C, self.sig, self.vol, self.env, self.dx, glo, lo, hi, h,
                              self.gv, self.piv, self.rot, self.lin, self.ang, self.bucket_on,
                              *bnd, self.ring, self.ring_h, self.ring_on,
                              *self._mc, self.pvol0, self.pmass, self.fixups, self.imp, self.ximp])
        self._pose = (pivot.copy(), R.copy())
        self.time += dt
        J = self.imp.numpy().astype(np.float64).reshape(self.E, self.B, 3)
        XJ = self.ximp.numpy().astype(np.float64).reshape(self.E, self.B, 3)
        force = J / dt
        torque = (XJ - np.cross(pivot, J)) / dt
        return StepReport(force[:, self.primary], torque[:, self.primary], n, self.fixups.numpy().copy(),
                          force, torque)

    def settle(self, seconds: float, dt: float = 1 / I.PHYSICS_HZ):
        """버킷 없이(또는 현 자세 고정) 흙을 가라앉힌다 — 초기 응력장을 만든다."""
        if self._pose is None:
            self.set_bucket(np.full((self.E, self.B, 3), -100.), np.tile(np.eye(3), (self.E, self.B, 1, 1)),
                            enabled=False)
        for _ in range(int(round(seconds / dt))):
            self.step(*self._pose, dt=dt)
