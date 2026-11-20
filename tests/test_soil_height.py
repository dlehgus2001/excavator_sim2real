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
    assert s.rigid_floor_z == 0.0 and (f.floor == 0).all()
    assert f.h.max() == pytest.approx(c["height"])
    assert np.degrees(np.arctan(f.max_slope())) <= c["slope_deg"] + 0.5     # 모든 프리셋 안식각보다 완만 → 처음부터 안정
    assert c["slope_deg"] < min(m["repose_deg"] for m in I.REAL_SOIL_MATERIALS.values())
    X, Y = f.centers()
    assert f.h[X < c["toe_x"] - f.res].max() == 0.0                   # 굴착기 자리는 평지
    assert f.h[np.abs(Y) < 0.05][X[np.abs(Y) < 0.05] > c["toe_x"] + 0.02].min() >= 0.0
    x_crest = c["toe_x"] + c["height"] / np.tan(np.radians(c["slope_deg"]))
    assert _reach(c["height"])[1] > x_crest + 0.05                    # 마루를 넘어 위까지 깎을 수 있다
    assert c["toe_x"] > RS_TRACK_FRONT + 0.1


RS_TRACK_FRONT = I.REAL_TRACK_CENTER_X_M + I.REAL_TRACK_LENGTH_M / 2


def test_trench_site_depth_pad_and_target_reachable():
    s = SH.make_site("trench")
    f, c = s.field, I.REAL_TRENCH_SITE
    assert s.rigid_floor_z == -c["depth"] and (f.h == 0).all()
    X, Y = f.centers()
    on_pad = (X >= c["pad_x"][0]) & (X < c["pad_x"][1]) & (np.abs(Y) < c["pad_half_width"])
    assert (f.floor[on_pad] == 0).all() and (f.floor[~on_pad] == -c["depth"]).all()
    # 궤도는 pad 안에 선다
    half_track_y = I.REAL_TRACK_GAUGE_M / 2 + I.REAL_TRACK_SHOE_WIDTH_M / 2
    assert c["pad_half_width"] > half_track_y and c["pad_x"][1] > RS_TRACK_FRONT
    lo, hi = _reach(-c["depth"])
    assert lo < c["target_x"][0] and c["target_x"][1] < hi           # 목표 바닥 전체에 날끝이 닿는다
    assert c["target_x"][0] > c["pad_x"][1]
    assert 2 * c["target_half_width"] > I.REAL_BUCKET_WIDTH_M
    p = s.progress()
    assert p["done"] == 0 and p["target_m3"] == pytest.approx(0.37 * 0.16 * 0.2, rel=0.03)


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


def _drive(site_kind, script, mat="default"):
    """오프라인 텔레옵: 키 → 실측 유압 밸브 목표 = 관절 (물리 없음) → 흙. 흙 토크는 밸브(압력-유량)로 되돌린다."""
    Q0 = np.array([-0.75, 1.6, 0.9, 0.0])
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
    assert t["taken_m3"] == pytest.approx(soil.b.capacity, rel=1e-6)   # 가득 담았다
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
    assert p["pile_m3"] < p["pile0_m3"] - 0.3e-3                     # 더미가 줄었다 (버킷 + 부풂만큼은 아님)
    assert soil.load > 0.5 * soil.b.capacity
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
    f.h[102:110, 80:100] += 0.12                                      # 버킷 바로 앞(x 0.42~0.50) 흐트러진 둔덕
    f.loose[102:110, 80:100] += 0.12
    f.mark_dirty(95, 120, 75, 105)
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
