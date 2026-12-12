"""실기 모형 높이맵 흙 (excavator_core.soil_height) — 경험식·안식각·자립고·부피 장부·작업장 배치."""
from dataclasses import replace

import numpy as np
import pytest

from excavator_core import interface as I, kinematics as K, soil_height as SH, soil_mpm as S
from excavator_core.hydraulics import MeasuredValves

DEFAULT = SH.SoilParams.from_name("default")
DRY = SH.SoilParams.from_name("dry")


# ── 경험식 ──────────────────────────────────────────────────────────
@pytest.mark.parametrize("c", [0.0, 1500.0, 3000.0])
def test_wedge_equals_rankine_for_smooth_vertical_wall(c):
    """McKyes 쐐기식은 매끈한 연직 벽(ρ 90°, δ 0)에서 Rankine 수동토압과 같고, 파괴면은 45° − φ/2."""
    p = replace(DEFAULT, cohesion_pa=c, wall_friction_deg=0.0)
    for d in (0.02, 0.05, 0.12):
        P, beta = SH.fee_blade_force(d, 0.121, np.pi / 2, p)
        assert P == pytest.approx(SH.rankine_passive(d, 0.121, p), rel=2e-3)
        assert np.degrees(beta) == pytest.approx(45 - p.friction_deg / 2, abs=0.6)


def test_wedge_grows_with_depth_cohesion_and_rake():
    for p in (DRY, DEFAULT):
        f = [SH.fee_blade_force(d, 0.121, np.radians(45), p)[0] for d in (0.01, 0.03, 0.06, 0.1)]
        assert all(b > a for a, b in zip(f, f[1:]))
    d = 0.04
    by_soil = [SH.fee_blade_force(d, 0.121, np.radians(45), SH.SoilParams.from_name(n))[0] for n in ("dry", "default", "moist")]
    assert by_soil[0] < by_soil[1] < by_soil[2]
    by_rake = [SH.fee_blade_force(d, 0.121, np.radians(r), DEFAULT)[0] for r in (30, 60, 90)]
    assert by_rake[0] < by_rake[1] < by_rake[2]                    # 날이 설수록 저항이 크다
    assert SH.fee_blade_force(0.0, 0.121, 1.0, DEFAULT)[0] == 0.0


def test_stand_height_and_presets():
    assert DRY.stand_height == 0.0
    kp = np.tan(np.radians(45 + DEFAULT.friction_deg / 2))
    assert DEFAULT.stand_height == pytest.approx(4 * 1500 / (1750 * 9.81) * kp)
    assert 0.6 < DEFAULT.stand_height < 0.7                         # 20 cm 터파기 벽은 선다
    assert DEFAULT.loose_density == pytest.approx(1750 / 1.15)
    assert [SH.SoilParams.from_name(n).repose_deg for n in ("dry", "default", "moist")] == [33, 38, 45]
    with pytest.raises(ValueError):
        SH.SoilParams.from_name("clay")


# ── 작업장 ──────────────────────────────────────────────────────────
def _reach(z, tol=0.01):
    L = I.REAL_JOINT_LIMITS
    g = np.meshgrid(np.linspace(*L["boom"], 30), np.linspace(*L["stick"], 30), np.linspace(*L["bucket"], 12),
                    indexing="ij")
    q = np.c_[g[0].ravel(), g[1].ravel(), g[2].ravel(), np.zeros(g[0].size)]
    t = K.forward(q, K.geom_real())
    m = np.abs(t[:, 2] - z) < tol
    return t[m, 0].min(), t[m, 0].max()


def test_cut_site_pile_in_front_and_reachable():
    s = SH.make_site("cut")
    f, c = s.field, I.REAL_CUT_SITE
    assert s.rigid_floor_z == -I.REAL_SITE_GROUND["depth"]           # 땅은 터파기와 같다 (아래 test_sites_dig_...)
    assert f.h.max() == pytest.approx(c["height"], abs=f.res * np.tan(np.radians(c["slope_deg"])))   # 원뿔 꼭짓점은 칸 사이
    assert np.degrees(np.arctan(f.max_slope())) <= c["slope_deg"] + 0.5     # 모든 프리셋 안식각보다 완만 → 처음부터 안정
    assert c["slope_deg"] < min(m["repose_deg"] for m in I.REAL_SOIL_MATERIALS.values())
    X, Y = f.centers()
    assert f.h[X < c["toe_x"] - f.res].max() == 0.0                   # 굴착기 자리는 평지
    assert f.h[np.abs(Y) < 0.05][X[np.abs(Y) < 0.05] > c["toe_x"] + 0.02].min() >= 0.0
    x_crest = c["toe_x"] + c["height"] / np.tan(np.radians(c["slope_deg"]))
    assert _reach(c["height"])[1] > x_crest + 0.05                    # 마루를 넘어 위까지 깎을 수 있다
    assert c["toe_x"] > RS_TRACK_FRONT + 0.04                         # 궤도 앞끝과 안 붙는다
    k = f.h > 0.005                                                    # 작은 원뿔 (11-23): 팔 방향 앞, 날끝 범위 안
    assert X[k].max() < 0.8 and np.abs(Y[k]).max() < 0.25
    assert _reach(0.0)[1] > X[k].max()                                 # 먼 발치까지 원지반 높이에서 닿는다


RS_TRACK_FRONT = I.REAL_TRACK_CENTER_X_M + I.REAL_TRACK_LENGTH_M / 2


@pytest.mark.parametrize("kind", ["cut", "trench"])
def test_sites_dig_soil_all_around_the_machine(kind):
    """11-25 사용자 "목표 말고는 딱딱해 안 파진다 — 굴착기 중심 1.8 × 1.8 m 는 흙처럼": 두 작업장 모두 굴착기 밑 pad·
    덤프 상자 밑만 단단하고, 선회축 둘레 ±0.9 m 는 원지반 아래 depth 까지 흙. 날끝 도달 원 전체가 높이맵 안."""
    s = SH.make_site(kind)
    f, g = s.field, I.REAL_SITE_GROUND
    assert s.rigid_floor_z == -g["depth"] and s.pad is not None
    X, Y = f.centers()
    (xa, xb), (ya, yb) = (f.x0, f.x0 + f.shape[0] * f.res), (f.y0, f.y0 + f.shape[1] * f.res)
    assert xa <= -0.9 + 1e-9 and xb >= 0.9 and ya <= -0.9 + 1e-9 and yb >= 0.9 - 1e-9
    on_pad = (X >= g["pad_x"][0]) & (X < g["pad_x"][1]) & (np.abs(Y) < g["pad_half_width"])
    hard = on_pad | s.blocked
    assert (f.floor[hard] == 0).all() and (f.floor[~hard] == -g["depth"]).all()
    assert (~hard)[(np.abs(X) < 0.9) & (np.abs(Y) < 0.9)].mean() > 0.9   # 1.8 × 1.8 m 의 9 할 넘게 흙
    lo, hi = _reach(0.0)
    assert hi < min(-xa, xb, -ya, yb)                                 # 어느 선회각이든 날끝 도달 원이 높이맵 안
    # 오프라인 텔레옵: 목표 밖(오른쪽 40°)·뒤(180°)에서도 버킷이 찬다
    for cab in (np.radians(-40.0), np.pi):
        _, soil, _ = _drive(kind, "S:1.5,Q:1.6,W:3.5,D:1.5", cab=cab)
        # 입으로 든 만큼만 담는다(12-10) — 같은 키로 평적의 8 할 넘게 (예전엔 몸체가 깎은 흙까지 담아 늘 고봉)
        assert 0.8 * soil.b.capacity < soil.totals["taken_m3"] <= soil.heaped_capacity + 1e-12


def test_trench_site_depth_pad_and_target_reachable():
    s = SH.make_site("trench")
    f, c = s.field, I.REAL_TRENCH_SITE
    assert s.rigid_floor_z == -c["depth"] and (f.h == 0).all()
    X, Y = f.centers()
    on_pad = (X >= c["pad_x"][0]) & (X < c["pad_x"][1]) & (np.abs(Y) < c["pad_half_width"])
    boxed = s.blocked                                                 # 덤프 상자 자리도 못 판다
    assert (f.floor[on_pad | boxed] == 0).all() and (f.floor[~(on_pad | boxed)] == -c["depth"]).all()
    # 궤도는 pad 안에 선다
    half_track_y = I.REAL_TRACK_GAUGE_M / 2 + I.REAL_TRACK_SHOE_WIDTH_M / 2
    assert c["pad_half_width"] > half_track_y and c["pad_x"][1] > RS_TRACK_FRONT
    lo, hi = _reach(-c["depth"])
    assert lo < c["target_x"][0] and c["target_x"][1] < hi           # 목표 바닥 전체에 날끝이 닿는다
    assert c["target_x"][0] > c["pad_x"][1]
    assert 2 * c["target_half_width"] > I.REAL_BUCKET_WIDTH_M
    p = s.progress()
    assert s.target[2] == c["target_depth"] < c["depth"]                 # 목표(12 cm)보다 더 팔 수 있다(바닥 20 cm)
    assert p["done"] == 0 and p["target_m3"] == pytest.approx(0.37 * 0.16 * c["target_depth"], rel=0.03)
    m = s._mask(*s.target[:2])
    f.h[m] = -c["depth"]                                              # 바닥까지 다 팠다 → 목표 100 % + 과굴착
    p = s.progress()
    assert p["done"] == pytest.approx(1.0)
    assert p["overdig_target_m3"] == pytest.approx(p["target_m3"] * (c["depth"] / c["target_depth"] - 1))


# ── 안식각 · 자립고 ─────────────────────────────────────────────────
def _relax_all(f, p, cap=None, n=2000):
    for _ in range(n):
        if f.dirty is None:
            break
        SH.relax(f, np.tan(np.radians(p.repose_deg)), 1, cap=cap, stand_height=p.stand_height)


def test_loose_heap_slumps_to_repose_and_conserves_volume():
    for p in (DRY, DEFAULT):
        f = SH.HeightField.flat(((0, 0.6), (0, 0.6)), 0.01, 0.0, 0.0)
        f.h[28:32, 28:32] += 0.15
        f.loose[28:32, 28:32] += 0.15                                # 쏟은 흙 = 흐트러진 흙
        f.dirty = [0, 60, 0, 60]
        v0 = f.volume()
        _relax_all(f, p)
        assert f.dirty is None
        assert f.volume() == pytest.approx(v0, abs=1e-12)
        assert (f.h >= f.floor - 1e-12).all()
        assert np.degrees(np.arctan(f.max_slope())) == pytest.approx(p.repose_deg, abs=1.0)
        assert f.h.max() < 0.15


def test_bank_wall_stands_below_stand_height_dry_collapses():
    def trench(p):
        f = SH.HeightField.flat(((0, 0.6), (0, 0.4)), 0.01, 0.0, -0.2)
        f.h[25:35, :] = -0.2                                         # 원지반에 연직 벽 20 cm
        f.dirty = [0, 60, 0, 40]
        v0 = f.volume()
        _relax_all(f, p)
        return f, v0
    f, v0 = trench(DEFAULT)
    assert f.h[25:35].max() == -0.2 and f.h[:25].min() == 0.0      # 자립고 0.64 m > 0.2 m → 그대로
    f, v0 = trench(DRY)
    assert f.volume() == pytest.approx(v0, abs=1e-12)
    assert f.h[25:35].max() > -0.2                                   # 무너져 바닥을 메운다
    assert np.degrees(np.arctan(f.max_slope())) == pytest.approx(DRY.repose_deg, abs=1.0)


def test_relax_does_not_fill_under_bucket():
    f = SH.HeightField.flat(((0, 0.4), (0, 0.4)), 0.01, 0.0, 0.0)
    f.h[18:22, 18:22] = 0.1
    f.loose[18:22, 18:22] = 0.1
    cap = np.full(f.shape, np.inf)
    cap[10:18, 10:30] = 0.005                                        # 버킷 아랫면이 지면 5 mm 위
    f.dirty = [0, 40, 0, 40]
    v0 = f.volume()
    _relax_all(f, DRY, cap=cap)
    assert f.volume() == pytest.approx(v0, abs=1e-12)
    assert f.h[10:18, 10:30].max() <= 0.005 + 1e-12


# ── 버킷–흙 ─────────────────────────────────────────────────────────
def test_bucket_geometry():
    b = SH.BucketGeom.real()
    assert 1.0e-3 < b.capacity < 2.0e-3                              # 옆모습 × 안쪽 폭 ≈ 1.5 L
    assert b.mouth_normal[1] < -0.9                                  # 입은 등(z) 반대쪽
    assert np.linalg.norm(b.blade_dir) == pytest.approx(1.0)
    assert np.allclose(SH.bucket_polygon()[0], (I.REAL_TIP_LEN_M, 0.0))


def test_joint_torques_are_virtual_work():
    """τ_k = F · ∂(작용점)/∂q_k (작용점은 버킷에 붙어 있다)."""
    g = K.geom_real()
    q = np.array([-0.2, 1.3, 0.6, 0.3])
    P, R = S.link_poses_fk(q, g)
    off = np.array([0.08, 0.01, 0.03])
    F = np.array([12.0, -3.0, -20.0])
    tau = SH.joint_torques(q, g, [(P[4] + R[4] @ off, F)])
    for k in range(4):
        dq = np.zeros(4)
        dq[k] = 1e-6
        P2, R2 = S.link_poses_fk(q + dq, g)
        assert tau[k] == pytest.approx(F @ ((P2[4] + R2[4] @ off) - (P[4] + R[4] @ off)) / 1e-6, rel=1e-4, abs=1e-6)
    tau_down = SH.joint_torques(q, g, [(P[4], np.array([0, 0, -10.0]))])
    assert tau_down[0] > 0                                           # 아래로 누르면 붐 내림(+) 쪽


def _drive(site_kind, script, mat="default", cab=0.0):
    """오프라인 텔레옵: 키 → 실측 유압 밸브 목표 = 관절 (물리 없음) → 흙. 흙 토크는 밸브(압력-유량)로 되돌린다."""
    Q0 = np.array([-0.75, 1.6, 0.9, cab])
    tau_max = np.array([I.REAL_JOINT_MAX_TORQUE[n] for n in I.JOINT_NAMES])
    lo = np.array([I.REAL_JOINT_LIMITS[n][0] for n in I.JOINT_NAMES])
    hi = np.array([I.REAL_JOINT_LIMITS[n][1] for n in I.JOINT_NAMES])
    v = MeasuredValves(Q0, stall_torque=I.TELEOP_STALL_FRACTION * tau_max, lo=lo, hi=hi,
                       stiffness=I.REAL_DRIVE_STIFFNESS)
    site = SH.make_site(site_kind)
    soil = SH.BucketSoil(site, SH.SoilParams.from_name(mat))
    g = K.geom_real()
    items, t = [], 0.0
    for it in script.split(","):
        n, d = it.split(":")
        items.append((n, t, t + float(d)))
        t += float(d)

    def down(k, tt):
        return any(k in n.split("+") and a <= tt < b for n, a, b in items)
    q, tau = Q0.copy(), np.zeros(4)
    log = []
    for st in range(int(round(t * I.PHYSICS_HZ))):
        tt = st / I.PHYSICS_HZ
        lever = np.array([down("Q", tt) - down("E", tt), down("W", tt) - down("S", tt),
                          down("D", tt) - down("A", tt), 0.0])
        q_meas = q
        q = v.step(lever, q, tau)
        vc = (K.forward(q_meas + v.intent / I.PHYSICS_HZ, g)[0] - K.forward(q_meas, g)[0]) * I.PHYSICS_HZ
        P, R = S.link_poses_fk(q, g)
        c = soil.step(R[4], P[4], vc, 1 / I.PHYSICS_HZ)
        soil.relax()
        tau = SH.joint_torques(q, g, c.wrenches())
        log.append((tt, vc, c, soil.load))
    return site, soil, log


TRENCH_CYCLE = "S:1.5,Q:1.6,W:3.5,D:1.5,E:2.5,S:3,A:2.5"


def test_offline_dig_cycle_fills_dumps_and_keeps_ledger():
    site, soil, log = _drive("trench", TRENCH_CYCLE)
    t = soil.totals
    assert 0.75 * soil.b.capacity < t["taken_m3"] <= soil.heaped_capacity + 1e-12   # 입으로 든 만큼 (12-10: 1.19 L)
    assert soil.load == pytest.approx(0.0, abs=1e-9)                   # 다 쏟았다
    assert t["spilled_m3"] == pytest.approx(t["taken_m3"], rel=1e-6)
    assert abs(soil.invariant() - SH.make_site("trench").field.volume()) < 1e-9
    assert t["swell_m3"] == pytest.approx(t["cut_bank_m3"] * (DEFAULT.swell - 1))
    # 깎는 동안 저항은 명령 속도를 거스른다
    cutting = [(vc, c) for _, vc, c, _ in log if c.depth_m > 0.01 and np.linalg.norm(vc) > 0.02]
    assert len(cutting) > 30
    assert all(np.dot(c.cut_force, vc) <= 1e-9 for vc, c in cutting)
    peak = max(np.linalg.norm(c.cut_force) for _, c in cutting)
    assert 10 < peak < 200                                             # 모형 날끝 힘 수십 N (붐·암 정지 토크 수준)
    assert site.progress()["max_depth_m"] > 0.03


def test_dry_soil_easier_than_moist():
    peaks = {}
    for m in ("dry", "moist"):
        _, _, log = _drive("trench", "S:1.5,Q:1.4,W:2.0", m)
        peaks[m] = max(np.linalg.norm(c.cut_force) for _, _, c, _ in log)
    assert peaks["dry"] < 0.6 * peaks["moist"]


def test_cut_site_face_dig_reduces_pile():
    site, soil, _ = _drive("cut", "S:2.5,Q:1.0,W:3.0,D:1.5,E:2.0")
    p = site.progress()
    assert p["pile_m3"] < p["pile0_m3"] - 0.2e-3                     # 더미가 줄었다 (버킷 + 부풂만큼은 아님)
    assert soil.load > 0.25 * soil.b.capacity                          # 입으로 든 만큼 (12-10: 0.34 — 예전 > 0.5)
    assert abs(soil.invariant() - SH.make_site("cut").field.volume()) < 1e-9


def test_back_of_bucket_pushes_instead_of_filling():
    """등으로 흙을 밀면(입이 움직이는 쪽을 안 봄) 버킷에 안 들고 앞으로 밀린다."""
    site = SH.make_site("trench")
    soil = SH.BucketSoil(site, DEFAULT)
    R = np.array([[0, 0, 1.0], [0, 1, 0], [-1.0, 0, 0]])             # 날끝이 아래(링크 x = −z), 등이 앞(링크 z = +x)
    for k in range(60):                                              # 날끝 1 cm 깊이로 앞(+x)으로 = 등으로 민다
        pin = np.array([0.5 + k * 0.004, 0.0, I.REAL_TIP_LEN_M - 0.01])
        soil.step(R, pin, np.array([0.24, 0, 0]), 1 / 60)
    assert soil.load == 0.0 and soil.totals["pushed_m3"] > 0
    assert soil.last.cut_force[0] < 0


def _sweep(direction, v=0.3, depth=0.04, n=60, dt=1 / 60):
    """입이 +x 를 보는 버킷을 땅 4 cm 깊이에 묻고 direction 으로 n step 끈다 (흙은 오프라인 core)."""
    soil = SH.BucketSoil(SH.make_site("trench"), DEFAULT)
    b = soil.b
    th = np.arctan2(b.mouth_normal[1], b.mouth_normal[0])            # y 축 회전 → 입 법선이 수평 +x
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    zmin = (np.asarray(b.poly) @ np.array([R[2, 0], R[2, 2]])).min()
    p0 = np.array([0.55, -0.30, -depth - zmin])                       # 오른쪽 앞, 흙 (pad·상자 밖)
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    for k in range(n):
        soil.step(R, p0 + d * v * dt * k, d * v, dt)
    return soil


def test_buried_bucket_swept_sideways_does_not_fill():
    """12-10 사용자 "흙 안에서 좌우로 움직이면 버킷 안으로 흙이 들어온다 — 버킷을 고체로, 윗부분(입)으로만": 묻힌 버킷을
    거의 옆으로(입 방향 성분 0.24) 18 cm 쓸면 예전엔 고봉 1.71 L 까지 찼다(몸체가 깎은 흙을 다 담음, 학습 정책이 이용).
    이제 입이 쓸고 지나간 흙만 든다."""
    side, fwd = _sweep((0.25, 1.0, 0.0)), _sweep((1.0, 0.0, 0.0))
    assert side.load < 0.25 * side.b.capacity                         # 0.33 L
    assert side.totals["pushed_m3"] > 5 * side.load                    # 나머지는 옆으로 밀린다
    assert fwd.load > 2.5 * side.load                                   # 입으로 끌면 찬다 (0.95 L)
    assert _sweep((0.0, 1.0, 0.0)).load == 0.0                         # 순수 옆: 하나도 안 든다
    for s in (side, fwd):
        assert abs(s.invariant() - SH.make_site("trench").field.volume()) < 1e-9


def _tip_down_bucket(soil, deg):
    """날끝(−blade_dir)이 앞(+x)으로 deg 만큼 숙인 버킷 자세 R."""
    b = soil.b
    th = np.arctan2(-b.blade_dir[1], -b.blade_dir[0]) + np.radians(deg)
    return np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])


def test_stabbing_bucket_down_does_not_fill():
    """12-10 사용자 "버킷을 아래로 꾹 누르면 흙이 들어온다" → 선택 B: 아래로 찔러 넣는 성분은 담지 않는다. 날끝을 40° 숙여
    5 cm 찍어 누르면 담기지 않고(예전 규칙은 입 면이 흙을 지나 담았다 — 학습 정책 흙의 45 %), 같은 자세로 앞으로 끌면 담긴다."""
    out = {}
    for name, v in (("stab", np.array([0, 0, -0.06])), ("drag", np.array([0.06, 0, 0]))):
        soil = SH.BucketSoil(SH.make_site("trench"), DEFAULT)
        R = _tip_down_bucket(soil, 40.0)
        e = -(soil.b.blade_dir[0] * R[:, 0] + soil.b.blade_dir[1] * R[:, 2])
        assert e[2] == pytest.approx(-np.sin(np.radians(40.0)), abs=1e-9)
        zmin = (np.asarray(soil.b.poly) @ np.array([R[2, 0], R[2, 2]])).min()
        p0 = np.array([0.55, -0.30, (0.01 if name == "stab" else -0.04) - zmin])
        for k in range(60):
            soil.step(R, p0 + v / 60 * k, v, 1 / 60)
        out[name] = soil
    assert out["stab"].load == 0.0 and out["stab"].totals["pushed_m3"] > 0
    assert out["drag"].load > 0.1e-3


# ── 꾹 누르기 '흙이 팍 튄다' 회귀 (11-20, Astra 검토 재현 시나리오) ─────────────────────
DT = 1 / I.PHYSICS_HZ


def _buried(R=np.eye(3), p=(0.5, 0.0, -0.08), v=(0.0, 0.0, -0.05), n=10, params=DEFAULT):
    """평지(터파기)에 버킷을 박고 같은 자세로 n step — 구덩이가 버킷 아랫면까지 깎인다."""
    site = SH.make_site("trench")
    soil = SH.BucketSoil(site, params)
    for _ in range(n):
        c = soil.step(R, np.array(p, float), np.array(v, float), DT)
    return site, soil, c


def test_no_force_across_empty_cavity():
    """버킷을 구덩이에서 3 cm 들어 올려 멈추면(레버는 여전히 아래) 저항 0 — 주변 흙 깊이로 힘을 켜지 않는다."""
    site, soil, c = _buried()
    assert np.linalg.norm(c.cut_force) > 5 and c.clearance_m <= I.REAL_SOIL_CONTACT_TOL_M
    for _ in range(10):
        c = soil.step(np.eye(3), np.array([0.5, 0.0, -0.05]), np.array([0, 0, -0.05]), DT)
    assert c.clearance_m == pytest.approx(0.03, abs=0.002)
    assert np.linalg.norm(c.cut_force) == 0.0


def test_soil_never_pushes_the_bucket_away():
    """접촉 중 실측 작용점이 힘 쪽으로 v_ref 이상 움직이면 일률 ≤ 0 (흙은 반력 — 밀어내지 않는다)."""
    site, soil, c = _buried(v=(-0.1, 0.0, 0.0))                    # 굴착기 쪽으로 끌기 → 저항은 +x
    assert c.cut_force[0] > 5
    x = 0.5
    for _ in range(10):                                               # 그런데 버킷은 +x(힘 쪽)로 0.06 m/s 밀려 간다
        x += 0.001
        c = soil.step(np.eye(3), np.array([x, 0.0, -0.08]), np.array([-0.1, 0.0, 0.0]), DT)
        assert c.clearance_m <= I.REAL_SOIL_CONTACT_TOL_M
        assert float(np.dot(c.cut_force, soil.v_point)) <= 1e-9


def test_neutral_lever_plunge_is_resisted():
    """레버 중립인데 접촉한 버킷이 흙 속으로 떨어지면(차체가 내려앉을 때) 위로 받친다 — 남은 힘 없이 시작한다."""
    site, soil, c = _buried()
    for _ in range(40):                                               # 중립으로 멈춰 거른 힘이 다 빠지게
        c = soil.step(np.eye(3), np.array([0.5, 0.0, -0.08]), np.zeros(3), DT)
    assert np.linalg.norm(c.cut_force) < 1e-3
    z, Fz = -0.08, []
    for _ in range(12):
        z -= 0.002                                                    # 0.12 m/s 로 떨어짐, 명령 0
        c = soil.step(np.eye(3), np.array([0.5, 0.0, z]), np.zeros(3), DT)
        Fz.append(c.cut_force[2])
    assert min(Fz[-5:]) > 5


def test_swing_reversal_does_no_positive_work():
    """선회로 옆으로 밀다가 버킷이 거꾸로(옆 힘 쪽으로) 움직여도 흙이 일을 하지 않는다 (Astra 재검토 1: +34 W)."""
    for sign in (1.0, -1.0):
        site, soil, c = _buried(v=(0.0, 0.1 * sign, 0.0))
        assert c.cut_force[1] * sign < -1.0
        y = 0.0
        for _ in range(10):
            y -= 0.001 * sign                                         # 0.06 m/s 로 옆 힘 쪽으로 밀려남, 의도는 그대로
            c = soil.step(np.eye(3), np.array([0.5, y, -0.08]), np.array([0.0, 0.1 * sign, 0.0]), DT)
            assert float(np.dot(c.cut_force, soil.v_point)) <= 1e-9


def test_buried_full_bucket_does_not_spill_and_retake():
    """입이 기운 채 묻힌 가득 찬 버킷: 같은 자세에서 쏟기 ↔ 도로 담기 순환이 없다 (Astra: 73 ↔ 41 mL 반복)."""
    R = K._ry(np.radians(-110))
    site = SH.make_site("trench")
    soil = SH.BucketSoil(site, DEFAULT)
    soil.load = soil.b.capacity
    mouth = soil.b.mouth_normal[0] * R[:, 0] + soil.b.mouth_normal[1] * R[:, 2]
    v0 = soil.invariant()
    for k in range(30):
        c = soil.step(R, np.array([0.5, 0.0, -0.15]), 0.05 * mouth, DT)
        soil.relax()
        if k > 2:
            assert c.taken_m3 == 0.0 and c.spilled_m3 == 0.0
    assert soil.invariant() == pytest.approx(v0, abs=1e-12)


def test_pure_sideways_motion_is_resisted():
    site, soil, c = _buried(v=(0.0, 0.1, 0.0))
    assert c.cut_force[1] < -1.0


def test_tiny_grid_keeps_pushed_soil():
    f = SH.HeightField.flat(((0.45, 0.50), (-0.02, 0.02)), 0.01, 0.0, -0.2)
    site = SH.Site("trench", f, rigid_floor_z=-0.2)
    soil = SH.BucketSoil(site, DEFAULT)
    soil.load = soil.b.capacity                                       # 가득 찬 버킷 — 못 민 흙을 버킷에 얹으면 용량을 넘는다
    v0 = soil.invariant()
    R = np.array([[0, 0, 1.0], [0, 1, 0], [-1.0, 0, 0]])             # 등으로 밀기 → 밀린 흙
    for k in range(20):
        soil.step(R, np.array([0.40 + 0.004 * k, 0.0, I.REAL_TIP_LEN_M - 0.05]), np.array([0.24, 0, 0]), DT)
        assert soil.load <= soil.b.capacity + 1e-12
    assert soil.invariant() == pytest.approx(v0, abs=1e-12)


def test_heap_flows_as_soon_as_bucket_leaves():
    """버킷 옆에 막혀 서 있던 흐트러진 흙은 버킷이 떠나는 step 에 바로 흐른다 (cap 해제 = 완화 대상, Astra 검토 5)."""
    site = SH.make_site("trench")
    soil = SH.BucketSoil(site, DRY)
    f = site.field
    hold = (np.eye(3), np.array([0.25, 0.0, 0.025]), np.zeros(3))    # 버킷 x 0.233~0.415, 아랫면 지면 위 1 mm
    soil.step(*hold, DT)
    i0, j0 = (int(round((0.42 - f.x0) / f.res)), int(round((-0.10 - f.y0) / f.res)))
    f.h[i0:i0 + 8, j0:j0 + 20] += 0.12                                # 버킷 바로 앞(x 0.42~0.50, y ±0.10) 흐트러진 둔덕
    f.loose[i0:i0 + 8, j0:j0 + 20] += 0.12
    f.mark_dirty(i0 - 7, i0 + 18, j0 - 5, j0 + 25)
    for _ in range(800):
        soil.step(*hold, DT)
        soil.relax()
    assert f.dirty is None
    capped = np.isfinite(soil.cap)
    assert (f.h[capped] <= soil.cap[capped] + 1e-9).all()           # 버킷 아랫면 위로는 못 흘러들었다
    assert (f.h[capped] >= soil.cap[capped] - 1e-6).sum() > 5        # … 그리고 실제로 막혀 있었다
    v0 = f.volume()
    soil.step(np.eye(3), np.array([1.4, 0.0, 0.3]), np.zeros(3), DT)   # 버킷이 멀리 떠난다
    assert soil.relax() > 0                                           # 그 step 에 바로 흐른다
    for _ in range(600):
        soil.relax()
    assert f.volume() == pytest.approx(v0, abs=1e-12)
    assert np.degrees(np.arctan(f.max_slope())) <= DRY.repose_deg + 1.0


# ── 덤프 상자 (터파기, 11-21) ─────────────────────────────────────────
Q_DUMP = np.array([-1.044, 0.916, -0.182, np.radians(45.0)])          # 붐 올림 · 버킷 폄 · 왼쪽 45° → 입술이 상자 가운데 위
Q_DUMP_NEAR = np.array([-1.183, 2.442, -0.055, np.radians(45.0)])     # 암 접음 → 뒷문(굴착기) 쪽 끝 위
Q_DUMP_FAR = np.array([-0.504, 0.608, -0.202, np.radians(45.0)])      # 암 폄 → 앞 벽(먼) 쪽 끝 위


def test_dump_box_holds_the_trench_and_sits_45_deg_left():
    s = SH.make_site("trench")
    b, c = s.box, I.REAL_TRENCH_SITE
    (xa, xb), (ya, yb), depth = s.target
    bank = (xb - xa) * (yb - ya) * depth
    swell_max = max(SH.SoilParams.from_name(n).swell for n in I.REAL_SOIL_MATERIALS)
    assert b.capacity >= bank * swell_max                             # 가장 부푼 흙으로도 목표 부피가 다 들어간다
    assert b.capacity == pytest.approx(0.44 * 0.20 * 0.11)
    ang = np.degrees(np.arctan2(b.center[1], b.center[0]) - np.arctan2((ya + yb) / 2, (xa + xb) / 2))
    assert ang == pytest.approx(45.0, abs=1.0)                        # 터파기 방향에서 왼쪽으로 45°
    dims = np.array([b.x[1] - b.x[0], b.y[1] - b.y[0], b.rim_z - b.floor_z])
    assert dims[0] / dims[1] == pytest.approx(2.2) and 0.4 < dims[2] / dims[1] < 0.7   # 적재함 비율 (길쭉·낮다)
    # 긴 변(앞 = 높은 벽 쪽)이 선회 반경 방향 — 선회해 쏟는 팔 방향과 일직선 (11-23), 뒷문이 굴착기 쪽
    assert b.axis @ (b.center / np.linalg.norm(b.center)) == pytest.approx(1.0)
    assert np.linalg.norm(b.to_world(b.x[1], 0.0)) > np.linalg.norm(b.to_world(b.x[0], 0.0))
    blocked = s.blocked
    X, Y = s.field.centers()
    assert blocked.sum() * s.field.cell_area == pytest.approx(0.46 * 0.22, rel=0.03)   # 칸 중심이 테두리 안인 칸
    assert not (blocked & s._mask((xa, xb), (ya, yb))).any()
    (pa, pb), (qa, qb) = s.pad
    assert not (blocked & (X >= pa) & (X < pb) & (Y >= qa) & (Y < qb)).any()
    C = b.outer_corners()
    half_track_y = I.REAL_TRACK_GAUGE_M / 2 + I.REAL_TRACK_SHOE_WIDTH_M / 2
    assert C[:, 1].min() > half_track_y                                # 궤도 옆 밖
    tail = float(-I.REAL_UPPER_PROFILE[:, 0].min())                   # 상부 꼬리 반경 — 선회해도 안 닿는다
    assert np.hypot(*C.T).min() > np.hypot(tail, I.REAL_UPPER_HALF_WIDTH_M) + 0.08
    R, p = _bucket_pose(Q_DUMP)                                       # 관절 한계 안에서 상자 가운데 위에 쏟을 수 있다
    lip = SH._to_world(R, p, SH.BucketGeom.real().lip)
    drop = lip[np.argmin(lip[:, 2])]
    assert b.contains(*drop[:2]) and np.hypot(*(drop[:2] - b.center)) < 0.02
    assert SH._to_world(R, p, SH.bucket_polygon())[:, 2].min() > b.rim("front") + 0.05
    L = I.REAL_JOINT_LIMITS
    assert all(L[n][0] <= v <= L[n][1] for n, v in zip(("boom", "stick", "bucket"), Q_DUMP[:3]))
    for q, u_want in ((Q_DUMP_NEAR, b.x[0] + 0.04), (Q_DUMP_FAR, b.x[1] - 0.04)):   # 같은 선회각에서 붐·암만 바꿔
        assert all(L[n][0] <= v <= L[n][1] for n, v in zip(("boom", "stick", "bucket"), q[:3]))   # 뒷문 쪽·앞 벽 쪽 끝까지
        R, p = _bucket_pose(q)
        lip = SH._to_world(R, p, SH.BucketGeom.real().lip)
        u, v = b.to_local(*lip[np.argmin(lip[:, 2])][:2])
        assert abs(u - u_want) < 0.03 and abs(v) < 0.01
        assert SH._to_world(R, p, SH.bucket_polygon())[:, 2].min() > b.rim("front") + 0.02


def _bucket_pose(q):
    from excavator_core.guidance import link_frames
    return link_frames(q)["bucket"]


def test_dump_into_box_keeps_ledger():
    s = SH.make_site("trench")
    soil = SH.BucketSoil(s, DEFAULT)
    soil.load = soil.b.capacity                                       # 가득 찬 버킷
    v0 = soil.invariant()
    R, p = _bucket_pose(Q_DUMP)
    for _ in range(300):
        soil.step(R, p, np.zeros(3), DT)
        soil.relax()
    assert soil.load == pytest.approx(0.0, abs=1e-12)                 # 다 쏟았다 …
    assert s.box.volume() == pytest.approx(soil.b.capacity)           # … 전부 상자 안에
    assert soil.totals["boxed_m3"] == pytest.approx(soil.b.capacity)
    assert (s.field.h == 0).all()                                     # 바깥 흙은 그대로
    assert soil.invariant() == pytest.approx(v0, abs=1e-12)
    assert s.progress()["box_m3"] == pytest.approx(soil.b.capacity)
    soil.reset()                                                      # R = 흙 처음대로 (상자도 빈다)
    assert s.box.volume() == 0 and soil.invariant() == pytest.approx(0.0, abs=1e-12)


def test_dump_box_overflows_over_the_wall_and_blocks_outside_soil():
    s = SH.make_site("trench")
    soil = SH.BucketSoil(s, DRY)
    b, f = s.box, s.field
    v0 = soil.invariant()
    blocked = s.blocked
    X, Y = f.centers()
    near = ~blocked & (b.outer_distance(X, Y) < 0.06)
    put = 0.0
    while put < 1.6 * b.capacity:                                    # 상자 용량의 1.6 배를 가운데에 쏟는다
        put += b.deposit(*b.center, 2e-4)
        soil.relax()
    for _ in range(3000):
        soil.relax()
    for side, sl in (("back", (0, slice(None))), ("front", (-1, slice(None))),
                     ("right", (slice(None), 0)), ("left", (slice(None), -1))):
        assert (b.field.h[sl] <= b.rim(side) + 1e-9).all()             # 벽에 붙은 흙은 벽 위끝까지
    assert b.field.h.max() > b.rim_z + 0.03                          # 가운데는 수북이 (고봉)
    assert b.volume() > b.capacity
    assert b.overflow_m3 > 0.1 * b.capacity                           # 넘친 흙은 …
    assert f.volume() == pytest.approx(b.overflow_m3)                 # … 벽 바깥 흙으로 (부피 그대로)
    assert f.h[near].max() > 0.01 and (f.h[blocked] == 0).all()       # 상자 자리(바닥·벽 밑)엔 안 들어간다
    assert soil.invariant() == pytest.approx(v0 + put, abs=1e-9)     # 1 µL (완화 수천 번의 부동소수 누적)


def test_cut_site_has_the_same_dump_box_and_truck_swap():
    s = SH.make_site("cut")
    b, f, c = s.box, s.field, I.REAL_CUT_SITE
    t = SH.make_site("trench").box
    assert (b.x, b.y, b.capacity, b.rim_z, b.yaw) == (t.x, t.y, t.capacity, t.rim_z, t.yaw)   # 터파기와 같은 상자·자리·
    assert np.allclose(b.origin, t.origin)                             # 방향 (왼쪽 45°, 긴 변 반경 방향)
    ang = np.degrees(np.arctan2(b.center[1], b.center[0]))           # 더미는 팔 방향(방위 0°, y = 0 대칭) 앞
    assert ang == pytest.approx(45.0, abs=1.0)
    assert (f.h[s.blocked] == 0).all()                                 # 상자 자리엔 더미가 없다
    assert np.degrees(np.arctan(f.max_slope())) <= c["slope_deg"] + 0.5   # 상자 둘레도 같은 경사 — 처음부터 안정
    p0 = s.progress()
    assert p0["box_m3"] == 0 and p0["trucks"] == 0
    # 10 스쿱 이내 (11-23): 가장 많이 부푸는 흙도 버킷 70 %(≈ 1 L, GUI 평균 1.23 L)로 10 번, 상자 하나에 다 들어간다
    soil = SH.BucketSoil(s, DEFAULT)
    loose = p0["pile0_m3"] * max(SH.SoilParams.from_name(n).swell for n in I.REAL_SOIL_MATERIALS)
    assert loose < 10 * 0.7 * soil.b.capacity and loose < b.capacity
    # 트럭 교대: 비우고 대수·부피를 센다, 장부에 보낸 흙이 남는다
    soil.load = soil.b.capacity
    v0 = soil.invariant()
    R, p = _bucket_pose(Q_DUMP)
    for _ in range(300):
        soil.step(R, p, np.zeros(3), DT)
        soil.relax()
    assert b.volume() == pytest.approx(soil.b.capacity)
    assert b.swap() == pytest.approx(soil.b.capacity) and b.volume() == 0
    assert b.swap() == 0.0                                            # 빈 상자는 안 센다
    assert (b.trucks, b.shipped_m3) == (1, pytest.approx(soil.b.capacity))
    assert soil.invariant() == pytest.approx(v0, abs=1e-12)
    assert s.progress()["shipped_m3"] == pytest.approx(soil.b.capacity)
    soil.reset()
    assert b.trucks == 0 and b.shipped_m3 == 0.0


# ── 고봉·흘림 (11-25 사용자 "실제로는 흙이 버킷 위로도 쌓이고, 옮기다 떨어뜨리기도 한다") ──────
def _mouth_up(tilt_deg=0.0):
    """입 법선이 world 위(+z)를 보는 버킷 링크 회전 (+ 팔 평면 안에서 tilt_deg 만큼 더 기울임)."""
    nx, nz = SH.BucketGeom.real().mouth_normal
    beta = np.arctan2(-nx, nz) + np.radians(tilt_deg)
    c, s = np.cos(beta), np.sin(beta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def test_heaped_capacity_like_iso_rating():
    b = SH.BucketGeom.real()
    a, w = b.mouth_len, b.inner_width
    iso = w * w * (3 * a - w) / 12                                    # ISO 7451 · SAE J296 산적: 입 위 1:1 모임지붕
    for name, m in I.REAL_SOIL_MATERIALS.items():
        soil = SH.BucketSoil(SH.make_site("trench"), SH.SoilParams.from_name(name))
        assert soil.heap_capacity == pytest.approx(np.tan(np.radians(m["repose_deg"])) * iso)
        assert 1.1 < soil.heaped_capacity / b.capacity < 1.25          # 산적 / 평적 ≈ 1.2 (보통 굴착기 버킷)
    moist = SH.BucketSoil(SH.make_site("trench"), SH.SoilParams.from_name("moist"))
    assert moist.heap_capacity == pytest.approx(iso)                  # 안식각 45° = 1:1


def test_heap_slides_off_when_mouth_tilts():
    """멈춘 버킷: 입이 위를 보면 고봉까지 붙들고, 팔 평면 안에서 θ 기울면 고봉이 1 − sin²θ / sin²φ 만 남는다
    (평적 몫은 그대로), θ ≥ φ 면 평적만 — 흘린 흙은 높이맵으로(장부 보존)."""
    phi = DEFAULT.repose_deg
    for tilt, keep in ((0.0, 1.0), (phi / 2, 1 - np.sin(np.radians(phi / 2)) ** 2 / np.sin(np.radians(phi)) ** 2),
                       (phi + 5.0, 0.0)):
        soil = SH.BucketSoil(SH.make_site("trench"), DEFAULT)
        soil.load = soil.heaped_capacity
        v0 = soil.invariant()
        R, p = _mouth_up(tilt), np.array([0.5, 0.0, 0.25])
        for _ in range(120):
            soil.step(R, p, np.zeros(3), DT)
            soil.relax()
        assert soil.load == pytest.approx(soil.b.capacity + keep * soil.heap_capacity, rel=1e-6, abs=1e-9)
        assert soil.invariant() == pytest.approx(v0, abs=1e-12)


def test_heap_falls_off_when_bucket_accelerates():
    """입이 위를 보는 버킷을 수평으로 a = g tan φ 로 가속 → 겉보기 중력이 φ 기울어 고봉이 다 흘러내린다(평적은 남는다).
    떨어지는 곳 = 입의 겉보기 아래쪽 = 가속 반대쪽(뒤처지는 쪽) 가장자리."""
    soil = SH.BucketSoil(SH.make_site("trench"), DEFAULT)
    soil.load = soil.heaped_capacity
    v0 = soil.invariant()
    R, a = _mouth_up(), SH.G * np.tan(np.radians(DEFAULT.repose_deg)) * 1.05
    p0 = np.array([0.45, 0.0, 0.25])
    for k in range(40):                                               # 0.67 s, +y 로 가속 (선회 시작처럼 옆으로)
        t = k * DT
        soil.step(R, p0 + np.array([0.0, 0.5 * a * t * t, 0.0]), np.zeros(3), DT)
    assert np.linalg.norm(soil.acc) == pytest.approx(a, rel=0.05)
    assert soil.load == pytest.approx(soil.b.capacity, rel=1e-6)
    assert soil.invariant() == pytest.approx(v0, abs=1e-12)
    # 떨어지는 쪽: 같은 겉보기 가속도에서 한 step 쏟은 흙의 무게중심이 버킷 입 가운데보다 −y (뒤처지는 쪽)
    soil = SH.BucketSoil(SH.make_site("trench"), DEFAULT)
    soil.load = soil.heaped_capacity
    soil.acc[:] = (0.0, a, 0.0)
    f = soil.f
    h0 = f.h.copy()
    p = np.array([0.45, 0.0, 0.25])
    res = SH.SoilContact(np.zeros(3), p, np.zeros(3), p)
    soil._spill(R, p, DT, res, carved=False)
    assert res.spilled_m3 > 0
    X, Y = f.centers()
    dh = f.h - h0
    mouth_c = SH._to_world(R, p, soil.b.lip).mean(0)
    assert (dh * Y).sum() / dh.sum() < mouth_c[1] - soil.b.inner_width / 4
    assert abs((dh * X).sum() / dh.sum() - mouth_c[0]) < 0.02
