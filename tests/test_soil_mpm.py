"""MPM 흙의 numpy 쪽 (excavator_core.soil_mpm, soil_mpm.gns_export) — Isaac·Warp 없이 돈다."""
import json
import math

import numpy as np
import pytest

from excavator_core import interface as I, kinematics as K, soil_mpm as S


# ── Mohr-Coulomb (CB-Geo mohr_coulomb 항복면, 주응력 되돌림) ─────────────────────
def _sorted(s):
    return np.sort(s)[::-1]


@pytest.mark.parametrize('mat', [S.Material(), S.DRY_SAND,
                                 S.Material(cohesion=5e3, tension_cutoff=1e3, friction=30, dilation=0)])
def test_mc_return_lands_on_or_inside_yield_surface(mat):
    rng = np.random.default_rng(0)
    for _ in range(3000):
        r, zone = S.mc_return_principal(_sorted(rng.normal(-1e4, 3e4, 3)), mat)
        assert S.mc_yield(_sorted(r), mat) <= 1e-6 * 3e4
        assert r.max() <= mat.tension_cutoff + 1e-9
        assert zone in (0, 1, 2, 3)


def test_mc_elastic_state_untouched_and_tension_goes_to_apex():
    mat = S.DRY_SAND
    s = np.array([-1e4, -1.2e4, -1.4e4])           # 거의 등방 압축: 탄성
    r, zone = S.mc_return_principal(s, mat)
    assert zone == 0 and np.allclose(r, s)
    r, zone = S.mc_return_principal(np.array([3e3, 2e3, 1e3]), mat)   # 무점착 인장 → 꼭짓점 0
    assert zone == 3 and np.allclose(r, 0)


def test_default_soil_is_between_dry_and_moist_sand():
    """기본 흙 = 건조·축축한 모래의 중간(11-03): 점착력·인장이 있고, 밀도·점착력·인장이 두 프리셋 사이. 등방 인장은 인장 차단에서 멈춘다."""
    m = S.Material().validate()
    S.MOIST_SAND.validate()
    assert m.cohesion > 0 and 0 < m.tension_cutoff <= m.apex
    for k in ("density", "cohesion", "tension_cutoff"):
        assert getattr(S.DRY_SAND, k) < getattr(m, k) < getattr(S.MOIST_SAND, k), k
    r, _ = S.mc_return_principal(np.array([3e3, 3e3, 3e3]), m)
    assert np.allclose(r, m.tension_cutoff)
    r, zone = S.mc_return_principal(np.array([300., 100., -100.]), m)     # 작은 인장·전단은 탄성으로 버틴다
    assert zone == 0


def test_material_presets_by_name():
    """--material·텔레옵 GUI 버튼이 쓰는 이름표: 건조 → 중간 → 축축 순, None = 기본, 모르는 이름은 거부."""
    assert list(S.MATERIALS) == ["dry", "default", "moist"] and set(S.MATERIAL_LABELS) == set(S.MATERIALS)
    assert S.material_from_name(None) == S.Material() == S.material_from_name("default")
    assert S.material_from_name("dry") is S.DRY_SAND and S.material_from_name("moist") is S.MOIST_SAND
    rho = [S.material_from_name(k).density for k in S.MATERIALS]
    assert rho == sorted(rho)
    assert "1.5 kPa" in S.material_summary(S.Material())
    with pytest.raises(ValueError):
        S.material_from_name("wet")


def test_mc_return_tensor_is_symmetric_and_coaxial():
    mat = S.Material()
    rng = np.random.default_rng(1)
    A = rng.normal(-1e4, 2e4, (3, 3))
    A = (A + A.T) / 2
    B = S.mc_return(A, mat)
    assert np.allclose(B, B.T)
    assert np.allclose(A @ B, B @ A, atol=1e-3 * np.abs(A).max() ** 2)   # 같은 주축


def test_material_wave_speed_and_substeps():
    m = S.Material().validate()
    assert m.p_wave_speed == pytest.approx(math.sqrt((m.bulk + 4 * m.shear / 3) / m.density))
    n = S.substeps(m)
    assert 1 <= n <= I.MPM_MAX_SUBSTEPS
    assert (1 / I.PHYSICS_HZ) / n <= S.stable_dt(m, v_max=5.) + 1e-12
    with pytest.raises(ValueError):
        S.Material(dilation=40., friction=30.).validate()
    with pytest.raises(ValueError):
        S.Material(cohesion=0., tension_cutoff=10.).validate()     # σ_t > c·cot φ = 0


# ── 기하 ───────────────────────────────────────────────────────────────────────
def test_bucket_panels_and_sdf():
    c, rots, half = S.panel_arrays()
    assert c.shape == (6, 3) and rots.shape == (6, 3, 3) and half.shape == (6, 3)
    assert np.allclose(np.einsum('nij,nik->njk', rots, rots), np.eye(3), atol=1e-12)
    sdf = S.bucket_sdf(c, np.zeros(3), np.eye(3), panels=S.BUCKET_PANELS)   # 패널 중심은 안쪽
    assert (sdf < 0).all() and np.allclose(sdf, -half.min(1), atol=1e-9)
    piv, R = np.array([1., 2., 3.]), S.euler_rotation((.1, .7, -.4))  # 강체 변환 불변
    assert np.allclose(S.bucket_sdf(c @ R.T + piv, piv, R, panels=S.BUCKET_PANELS), sdf)


def _side_wall_y(z):
    """보이는 버킷 옆벽 |y| (USD visuals/bucket_scoop 의 옆면 평면 0.958|y| + 0.287 z = 0.479)."""
    return (.479 - .287 * z) / .958


def test_mpm_bucket_is_closed_and_inside_the_visible_bucket():
    """흙이 보는 버킷: 보이는 윗판(z = 0)이 막혀 있고, 옆벽 안쪽면이 보이는 옆벽보다 inset 만큼 안이다."""
    o = np.zeros(3)
    assert len(S.BUCKET_MPM_PANELS) == 7
    x = np.linspace(.05, .95, 10)
    above = np.c_[x, np.zeros_like(x), np.full_like(x, .01)]                       # 보이는 윗판 바로 위
    assert (S.bucket_sdf(above, o, np.eye(3)) < 0).all()
    assert (S.bucket_sdf(above, o, np.eye(3), panels=S.BUCKET_PANELS) > 0).any()   # USD 콜라이더엔 윗판이 없다
    for z in (-.2, -.6, -1.0):
        inset = I.MPM_BUCKET_WALL_INSET_M * .958                                   # 기운 벽: 수평 거리로
        free = np.array([[.5, sgn * (_side_wall_y(z) - inset - .01), z] for sgn in (1, -1)])
        wall = np.array([[.5, sgn * (_side_wall_y(z) - inset + .01), z] for sgn in (1, -1)])
        assert (S.bucket_sdf(free, o, np.eye(3)) > 0).all() and (S.bucket_sdf(wall, o, np.eye(3)) < 0).all()
    assert np.allclose(S.panel_arrays(S.BUCKET_MPM_PANELS)[0][:4], S.panel_arrays()[0][:4])   # 뒤판·바닥판은 그대로


def test_in_bucket_pocket():
    """버킷 '안' = 윗판 아래 윤곽 + 입구(x = 0 면) 밖 고봉 heap."""
    piv, R = np.zeros(3), np.eye(3)
    inside = np.array([[.5, 0., -.8], [.7, .5, -.4], [.2, 0., -.2], [-.2, 0., -.7]])
    outside = np.array([[.5, 0., -1.7], [.5, 1.2, -.8], [.5, 0., .1], [1.15, 0., -.3], [-.4, 0., -.7]])
    assert S.in_bucket(inside, piv, R).all()
    assert not S.in_bucket(outside, piv, R).any()


def test_rotation_helpers():
    R0 = S.euler_rotation((.2, -.4, 1.1))
    w = np.array([.3, -.2, .5])
    angle = np.linalg.norm(w)
    k = w / angle
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R1 = (np.eye(3) + math.sin(angle) * Kx + (1 - math.cos(angle)) * Kx @ Kx) @ R0
    v, om = S.pose_twist(np.zeros(3), R0, np.array([.1, 0, 0]), R1, .5)
    assert np.allclose(om, w / .5) and np.allclose(v, [.2, 0, 0])
    # 쿼터니언 (x, y, z, w): z 축 90°
    assert np.allclose(S.quat_xyzw_to_matrix([0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)]),
                       [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)


def test_bucket_pose_fk_matches_kinematics():
    q = np.array([-.2, .3, 1.1, .5])
    piv, R = S.bucket_pose_fk(q)
    assert np.allclose(piv, K.arm_joint_positions(q)[3])
    assert np.allclose(piv + R @ I.P_TIP_IN_BUCKET, K.forward(q)[0], atol=1e-9)


def test_cone_and_heightfield():
    pts, v = S.sample_cone((4., -3.), radius=1.5, height=1., seed=3)
    assert len(pts) * v == pytest.approx(math.pi * 1.5 ** 2 * 1. / 3, rel=.03)
    assert pts[:, 2].min() > 0
    h = S.surface_heightfield(pts, I.MPM_DOMAIN_LO, I.MPM_DOMAIN_HI)
    assert h.max() == pytest.approx(1., abs=.06) and h.min() == 0.


# ── 결합 보조 ──────────────────────────────────────────────────────────────────
def test_mpm_bucket_pose_filters_deflection():
    f = S.MPMBucketPose(2, tau=.3)
    qt = np.tile([-.2, .1, .9, .3], (2, 1))
    qm = qt + [[.01, 0, 0, 0], [0, 0, 0, 0]]
    piv, R = f(qt, qm)
    assert np.allclose(f.d[0, 0], .01 / (.3 * I.PHYSICS_HZ))           # 한 step 만큼만 따라간다
    for _ in range(int(3 * I.PHYSICS_HZ)):                                # 3 s = 10 τ 뒤엔 다 따라간다
        f(qt, qm)
    assert np.allclose(f.d[0, 0], .01, rtol=1e-3) and np.allclose(f.d[1], 0)
    f.reset([0])
    assert np.allclose(f.d, 0)
    g = S.MPMBucketPose(1, tau=0.)                                        # τ = 0: 실측 그대로
    assert np.allclose(g(qt[:1], qm[:1])[0], S.bucket_pose_fk(qm[0])[0])


def test_soil_joint_torques_match_virtual_work():
    """관절 토크 = 같은 wrench 가 관절을 조금 돌릴 때 하는 일 / 각도 (유한차분)."""
    rng = np.random.default_rng(4)
    q = np.array([-.2, .4, 1.2, .6])
    piv, R = S.bucket_pose_fk(q)
    F, T = rng.normal(0, 1e4, 3), rng.normal(0, 1e3, 3)
    tau = S.soil_joint_torques(q, piv, F, T)
    h = 1e-6
    for j in range(4):
        dq = np.zeros(4)
        dq[j] = h
        p2, R2 = S.bucket_pose_fk(q + dq)
        w = S.rotation_log(R2 @ R.T)                                      # 버킷 회전 벡터
        assert tau[j] == pytest.approx((F @ (p2 - piv) + T @ w) / h, rel=1e-4, abs=1e-2)


def _run_valves(v, levers, q_fn, tau_fn=lambda t: np.zeros(4)):
    out = []
    for t, lev in enumerate(levers):
        out.append(v.step(lev, q_fn(t, v.target), tau_fn(t)))
    return np.array(out)


def test_teleop_valves_ramp_smoothly_and_reach_full_rate():
    """계단 레버 → 속도가 부드럽게 오른다 (계단 속도는 팔 드라이브를 울렸다, 11-01)."""
    q0 = np.array([-.2, 0., 1., 0.])
    v = S.TeleopValves(q0)
    n = int(1.5 * I.PHYSICS_HZ)
    T = _run_valves(v, [np.array([1., 0, 0, 0])] * n, lambda t, tgt: tgt.copy())    # 팔이 목표를 그대로 따라감
    vel = np.diff(np.vstack([q0, T]), axis=0)[:, 0] * I.PHYSICS_HZ
    assert vel[0] < .05 * I.BB_RATE_MAX[0]                                     # 첫 step 은 거의 0
    assert np.abs(np.diff(vel)).max() < .1 * I.BB_RATE_MAX[0]                  # 가속이 연속
    assert vel[-1] == pytest.approx(I.BB_RATE_MAX[0], rel=.02)                 # 1.5 s 안에 최고 속도
    assert (T[:, 1:] == q0[1:]).all()                                          # 다른 관절은 그대로


def test_teleop_valves_cushion_at_joint_limit():
    """관절 한계로 밀어도 한 step 에 멈추지 않고 부드럽게 다가간다 (실린더 끝 쿠션)."""
    q0 = np.array([I.JLIM_LO[0] + .3, 0, 1., 0])
    v = S.TeleopValves(q0)
    T = _run_valves(v, [np.array([-1., 0, 0, 0])] * 240, lambda t, tgt: tgt.copy())
    vel = np.diff(np.r_[q0[0], T[:, 0]]) * I.PHYSICS_HZ
    assert T[:, 0].min() >= I.JLIM_LO[0] and T[-1, 0] == pytest.approx(I.JLIM_LO[0], abs=1e-3)
    assert np.abs(np.diff(vel)).max() < .1 * I.BB_RATE_MAX[0]                  # 감속도 연속


def test_teleop_valves_release_holds_position_without_jump():
    """레버를 놓으면 그 자리를 지킨다 — 점프 없이, 갇힌 압력은 릴리프 한계 안, 밀린 실측을 쫓지 않는다."""
    q0 = np.zeros(4)
    v = S.TeleopValves(q0)
    blocked = np.array([.0, .1, 0, 0])                         # 스틱이 흙에 막혀 0.1 에서 멈춤
    on, off = [np.array([0, 1., 0, 0])] * 60, [np.zeros(4)] * 150
    nudge = .5 * v.relief_dev[1]                               # 놓은 뒤 흙이 팔을 조금 밀어도 (스틱 릴리프 한계 안)
    T = _run_valves(v, on + off, lambda t, tgt: np.minimum(tgt, blocked) if t < 60 else blocked + [0, nudge * (t > 150), 0, 0])
    lead_at_release = T[59, 1] - .1
    assert 0 < lead_at_release <= I.TELEOP_TARGET_LEAD_RAD + 1e-9  # 레버를 미는 동안은 펌프가 한계까지 민다
    assert np.abs(np.diff(T[:, 1])).max() <= I.BB_RATE_MAX[1] / I.PHYSICS_HZ + 1e-9   # 어느 step 도 점프 없음
    held = T[150, 1]
    assert .1 <= held <= .1 + v.relief_dev[1] + 1e-5         # 막힌 자리 + 갇힌 압력 (릴리프 한계 안)
    assert T[-1, 1] == pytest.approx(held, abs=1e-6)          # 흙이 팔을 조금 밀어도 목표는 그대로


def test_teleop_valves_stall_against_soil_but_not_with_it():
    q0 = np.zeros(4)
    cap = I.TELEOP_STALL_FRACTION * I.arm_max_torque()[0]            # 붐 (관절별 한계, 작동기 모델)
    for tau, moves in ((-cap, False), (-.5 * cap, True), (+cap, True)):
        v = S.TeleopValves(q0)
        T = _run_valves(v, [np.array([1., 0, 0, 0])] * 60, lambda t, tgt: tgt.copy(),
                        lambda t: np.array([tau, 0, 0, 0]))
        assert (T[-1, 0] > .1) == moves, tau
        assert v.stalled[0] == (not moves)
    v = S.TeleopValves(q0)
    slow = _run_valves(v, [np.array([1., 0, 0, 0])] * 60, lambda t, tgt: tgt.copy(), lambda t: np.array([-.75 * cap, 0, 0, 0]))
    assert slow[-1, 0] == pytest.approx(T[-1, 0] * .5, rel=.05)              # √(1 − 0.75) = 0.5 배 속도


def test_teleop_valves_relief_limits_drive_deflection():
    """흙이 팔을 목표에서 밀어내면 목표가 물러나 드라이브 토크(강성 × 편차)가 릴리프 한계에 머문다."""
    q0 = np.zeros(4)
    v = S.TeleopValves(q0)
    pushed = np.array([-.05, 0, 0, 0])                         # 흙이 붐을 0.05 rad 밀어 올림, 레버 중립
    T = _run_valves(v, [np.zeros(4)] * 60, lambda t, tgt: pushed)
    assert T[-1, 0] - pushed[0] == pytest.approx(v.relief_dev[0], rel=1e-3)
    assert (v.relief_dev * I.DRIVE_STIFFNESS <= I.arm_max_torque()).all()   # 관절별 릴리프 ≤ 관절별 구동 한계


def test_teleop_valves_stall_torque_is_per_joint():
    """정지 토크는 관절별(작동기 모델): 같은 흙 토크에 선회(한계 200 kN·m)는 멈추고 붐(300 kN·m)은 움직인다."""
    v = S.TeleopValves(np.zeros(4))
    assert np.allclose(v.stall_torque, I.TELEOP_STALL_FRACTION * I.arm_max_torque())
    tau = np.full(4, -0.95 * I.arm_max_torque()[3])                  # 선회 한계의 95 % 를 거스른다
    T = _run_valves(v, [np.array([1., 0, 0, 1.])] * 60, lambda t, tgt: tgt.copy(), lambda t: tau)
    assert T[-1, 3] < 1e-3 and v.stalled[3] and T[-1, 0] > .1 and not v.stalled[0]
    scalar = S.TeleopValves(np.zeros(4), stall_torque=1.8e5)         # 스칼라 = 네 관절 공통 (옛 방식)
    assert np.allclose(scalar.stall_torque, 1.8e5)
    # 스칼라와 같은 값 4 원소 배열은 step 결과가 같다 — 부호가 섞인 흙 토크(거스름·도움)와 밀려난 실측(릴리프)까지
    array = S.TeleopValves(np.zeros(4), stall_torque=np.full(4, 1.8e5))
    mixed = np.array([-1.9e5, +1.9e5, -0.9e5, -0.5e5])               # 붐 정지 / 스틱 도움 / 버킷·선회 감속
    lever = np.array([1., 1., 1., -1.])
    q_fn = lambda t, tgt: tgt - np.array([0.02, 0., 0.03, 0.])      # 붐·버킷은 릴리프 편차(0.011)보다 많이 밀려 있다
    Ta = _run_valves(scalar, [lever] * 90, q_fn, lambda t: mixed)
    Tb = _run_valves(array, [lever] * 90, q_fn, lambda t: mixed)
    assert np.array_equal(Ta, Tb) and np.array_equal(scalar.stalled, array.stalled)
    assert scalar.stalled.tolist() == [True, False, False, False]
    # 관절별 한계가 다르면 같은 흙 토크에도 관절마다 다르게 선다: 버킷(한계 110 → 정지 99 kN·m)만 멈춘다
    per = S.TeleopValves(np.zeros(4))
    _run_valves(per, [np.ones(4)] * 60, lambda t, tgt: tgt.copy(), lambda t: np.full(4, -1.0e5))
    assert per.stalled.tolist() == [False, False, True, False]
    assert np.allclose(per.relief_dev, I.TELEOP_STALL_FRACTION * I.arm_max_torque() / I.DRIVE_STIFFNESS)


def test_link_poses_fk_matches_arm_chain():
    q = np.array([-.3, .5, 1.1, .7])
    P, R = S.link_poses_fk(q)
    j = K.arm_joint_positions(q)
    assert np.allclose(P[1:], j[:4]) and np.allclose(P[0], K.GEOM_V1.base_xyz)
    piv, Rb = S.bucket_pose_fk(q)
    assert np.allclose(P[S.BUCKET_BODY], piv) and np.allclose(R[S.BUCKET_BODY], Rb)
    assert np.allclose(R[0], np.eye(3)) and all(np.allclose(r @ r.T, np.eye(3)) for r in R)


@pytest.mark.parametrize('link', S.ARM_LINKS)
def test_link_joint_torques_match_virtual_work(link):
    """링크 하나의 wrench → 관절 토크 = 관절을 조금 돌릴 때 그 링크에서 한 일 / 각도. 안 움직이는 관절은 0."""
    rng = np.random.default_rng(5)
    q = np.array([-.2, .4, 1.2, .6])
    b = S.ARM_LINKS.index(link)
    P, R = S.link_poses_fk(q)
    F, T = rng.normal(0, 1e4, 3), rng.normal(0, 1e3, 3)
    point = P[b] + rng.normal(0, .5, 3)                     # 링크 위 임의의 점
    tau = S.soil_joint_torques(q, point, F, T, link=link)
    h = 1e-6
    for j in range(4):
        dq = np.zeros(4)
        dq[j] = h
        P2, R2 = S.link_poses_fk(q + dq)
        moved = P2[b] + R2[b] @ R[b].T @ (point - P[b])
        w = S.rotation_log(R2[b] @ R[b].T)
        assert tau[j] == pytest.approx((F @ (moved - point) + T @ w) / h, rel=1e-4, abs=1e-2), (link, j)
    total = S.arm_soil_joint_torques(q, np.tile(point, (5, 1)), np.tile(F, (5, 1)), np.tile(T, (5, 1)))
    assert np.allclose(total, sum(S.soil_joint_torques(q, point, F, T, link=n) for n in S.ARM_LINKS))


def test_dig_cycle_plan_is_reachable_smooth_and_above_ground():
    phases, Q = S.dig_cycle_plan()
    assert len(Q) == len(phases) and np.isfinite(Q).all()
    assert (Q >= I.JLIM_LO - 1e-9).all() and (Q <= I.JLIM_HI + 1e-9).all()
    rate = np.abs(np.diff(Q, axis=0)).max(0) * I.PHYSICS_HZ
    assert (rate <= np.asarray(I.BB_RATE_MAX) + 1e-9).all()
    surf = S.bucket_surface_points(.1)
    minz = min(float((surf @ S.bucket_pose_fk(q)[1].T + S.bucket_pose_fk(q)[0])[:, 2].min()) for q in Q[::4])
    assert minz >= 0., f'bucket below ground: {minz}'
    assert list(dict.fromkeys(phases)) == ['approach', 'lower', 'drag', 'curl', 'lift', 'carry_hold', 'swing',
                                           'dump', 'dump_hold']
    piv, _ = S.bucket_pose_fk(Q[np.where(phases == 'dump')[0][0]])
    assert np.hypot(*(piv[:2] - I.DROP_NOMINAL[:2])) < .1                  # 드롭존 바로 위에서 쏟는다


@pytest.mark.parametrize('turns', [0, 1, -1, 2, -2])
def test_cycle_entry_takes_nearest_cab_turn_within_rate_limits(turns):
    """수동으로 cab 을 몇 바퀴 돌린 뒤 자동 사이클에 들어가도 되감지 않고, 진입 속도는 관절 속도 한계 안이다."""
    _, Q = S.dig_cycle_plan()
    Q0 = Q.copy()
    now = Q[0] + np.array([.2, -.3, .5, .4 + 2 * np.pi * turns])     # 계획 시작과 조금 다른 자세, cab 은 turns 바퀴 더
    run = S.cycle_entry(now, Q)
    assert np.array_equal(Q, Q0)                                       # 계획 원본은 건드리지 않는다
    n = len(run) - len(Q)
    assert np.allclose(run[0], now) and n >= int(2 * I.PHYSICS_HZ)
    # 계획 구간: 관절각은 cab 만 2π·turns 옮겨졌고 자세(FK)는 같다
    assert np.allclose(run[n:, :3], Q[:, :3]) and np.allclose(run[n:, 3], Q[:, 3] + 2 * np.pi * turns)
    assert np.allclose(K.forward(run[n::200]), K.forward(Q[::200]), atol=1e-9)
    assert abs(run[n, 3] - now[3]) == pytest.approx(.4, abs=1e-9)      # 진입에서 cab 이 움직인 양 = 0.4 rad (되감지 않음)
    rate = np.abs(np.diff(run[:n + 1], axis=0)).max(0) * I.PHYSICS_HZ
    assert (rate <= np.asarray(I.BB_RATE_MAX) + 1e-9).all(), rate
    # 멀리서 들어오면 2 s 로는 속도 한계를 넘는다 → 진입이 길어진다 (cab 3 rad: 1.5·3/0.99 = 4.5 s)
    far = S.cycle_entry(Q[0] + np.array([0, 0, 0, 3. + 2 * np.pi * turns]), Q)
    n_far = len(far) - len(Q)
    assert n_far > int(4.4 * I.PHYSICS_HZ)
    assert np.abs(np.diff(far[:n_far + 1, 3])).max() * I.PHYSICS_HZ <= I.BB_RATE_MAX[3] + 1e-9


# ── GNS 내보내기 (geoelements/gns 형식) ────────────────────────────────────────
def test_gns_export_format(tmp_path):
    from soil_mpm.gns_export import GNSRecorder, SAND_ID, KINEMATIC_ID
    rec = GNSRecorder(.1)
    pts, _ = S.sample_cone((4., -3.), radius=.5, height=.4)
    piv, R = S.bucket_pose_fk(np.array([-.2, .1, .9, -.7]))
    for k in range(8):
        rec.add(pts + [0, 0, -.01 * k * k], piv + [0, 0, .05 * k], R)
    rec.save(tmp_path)
    with np.load(tmp_path / 'train.npz', allow_pickle=True) as f:   # gns/data_loader.load_npz_data 와 같은 읽기
        data = f['gns_data']
    pos, ptype = data[0]
    assert pos.shape[0] == 8 and pos.shape[2] == 3 and pos.dtype == np.float32
    assert (ptype == SAND_ID).sum() == len(pts) and (ptype == KINEMATIC_ID).sum() == pos.shape[1] - len(pts)
    meta = json.loads((tmp_path / 'metadata.json').read_text())
    for key in ('bounds', 'sequence_length', 'default_connectivity_radius', 'dim', 'dt',
                'vel_mean', 'vel_std', 'acc_mean', 'acc_std'):
        assert key in meta
    assert meta['dim'] == 3 and meta['sequence_length'] == 8
    assert meta['acc_mean'][2] == pytest.approx(-.02, abs=1e-5)             # z 2차 차분 = −0.02 (float32)


def test_pile_shape_and_scattered_mask():
    from excavator_core import interface as I, soil_mpm as S
    pts, _ = S.sample_cone(I.PILE_NOMINAL[:2], spacing=0.1, jitter=0.0)
    shape = S.pile_shape(pts)
    assert 0.7 * I.MPM_PILE_HEIGHT_M < shape['top_z_m'] < I.MPM_PILE_HEIGHT_M   # 상위 0.5 % 높이 — 꼭짓점보다 낮다
    assert abs(shape['r95_m'] - I.MPM_PILE_RADIUS_M) < 0.4
    assert not S.scattered_mask(pts).any()                       # 처음 더미는 흩어진 흙이 없다
    far = np.array([[I.PILE_NOMINAL[0] + 5.0, I.PILE_NOMINAL[1] - 3.0, 0.05],
                    [I.DROP_NOMINAL[0], I.DROP_NOMINAL[1], 0.1]])      # 더미 밖 / 드롭존 안
    assert S.scattered_mask(far).tolist() == [True, False]
