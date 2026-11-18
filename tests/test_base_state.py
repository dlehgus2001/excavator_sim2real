"""free base: 기운 base 자세의 FK·링크 자세·흙 토크·LiDAR self-filter, 바퀴 들림 판정."""
import numpy as np

from excavator_core import base_state as B
from excavator_core import interface as I
from excavator_core import kinematics as K
from excavator_core import lidar as LD
from excavator_core import soil_mpm as S


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


Q = np.array([0.2, 0.4, 1.1, -0.6])
BASE = np.array([0.3, -0.2, I.BASE_Z_V1])


def test_level_base_rot_is_identity_and_unchanged():
    g = K.geom_from_scene(BASE)
    assert np.allclose(g.base_rot, np.eye(3))
    assert np.allclose(g.cab_origin, BASE + g.p_cab)
    # 회귀: 단위 회전이면 예전 공식 그대로
    g2 = g.with_base_pose(BASE, np.eye(3))
    assert np.allclose(K.forward(Q, g), K.forward(Q, g2))


def test_tilted_base_is_rigid_transform_of_level_chain():
    R = _rot("y", -8.0) @ _rot("x", 3.0) @ _rot("z", 20.0)
    level = K.geom_from_scene([0, 0, 0])
    tilted = level.with_base_pose(BASE, R)
    tip0 = K.forward(Q, level)[0]
    assert np.allclose(K.forward(Q, tilted)[0], BASE + R @ tip0)
    j0 = K.arm_joint_positions(Q, level)
    assert np.allclose(K.arm_joint_positions(Q, tilted), BASE + j0 @ R.T)
    P0, R0 = S.link_poses_fk(Q, level)
    P1, R1 = S.link_poses_fk(Q, tilted)
    assert np.allclose(P1, BASE + P0 @ R.T)
    assert np.allclose(R1, R @ R0)
    p0, r0 = S.bucket_pose_fk(Q, level)
    p1, r1 = S.bucket_pose_fk(Q, tilted)
    assert np.allclose(p1, BASE + R @ p0) and np.allclose(r1, R @ r0)
    # IK 는 기운 base 에서도 자기 FK 를 되푼다
    q, err = K.inverse(K.forward(Q, tilted)[0], q0=Q + 0.05, geom=tilted)
    assert err < 1e-4


def test_soil_joint_torques_rotate_with_base():
    """같은 wrench 를 base 와 함께 돌리면 관절 토크는 그대로다."""
    R = _rot("y", 10.0) @ _rot("x", -5.0)
    level = K.geom_from_scene([0, 0, 0])
    tilted = level.with_base_pose(BASE, R)
    pt, f, t = np.array([5.0, -1.0, 0.5]), np.array([1e4, -2e3, 5e3]), np.array([1e3, 2e3, -4e2])
    a = S.soil_joint_torques(Q, pt, f, t, level, "bucket")
    b = S.soil_joint_torques(Q, BASE + R @ pt, R @ f, R @ t, tilted, "bucket")
    assert np.allclose(a, b, rtol=1e-9, atol=1e-6)


def test_lidar_body_filter_follows_tilted_base():
    R = _rot("y", -12.0)
    level = K.geom_from_scene(BASE)
    tilted = level.with_base_pose(BASE, R)
    c, _ = I.BODY_BOX_BASE
    inside_local = np.asarray(c)                                   # 하부 상자 중심 (base 프레임)
    p_tilted = BASE + R @ inside_local
    assert len(LD.drop_body_points(p_tilted[None], 0.0, tilted)) == 0
    # 기울기를 모르는 level geom 으로는 상자 끝 쪽 점이 남는다 — 기운 상자 앞쪽 모서리
    corner = np.array([c[0] + I.BODY_BOX_BASE[1][0] - 0.05, 0.0, c[2] - I.BODY_BOX_BASE[1][2] + 0.05])
    p = BASE + R @ corner
    assert len(LD.drop_body_points(p[None], 0.0, tilted)) == 0
    assert len(LD.drop_body_points(p[None], 0.0, level)) == 1


def _wheels(R, base, support_z):
    local = np.array([[1.322, 0.821, -0.365], [1.322, -0.82, -0.365],
                      [-1.314, 0.821, -0.365], [-1.314, -0.82, -0.365]])
    return base + local @ np.asarray(R).T


def test_roll_pitch_signs():
    r, p, t = B.roll_pitch_deg(_rot("y", -8.0))                    # 앞이 들림
    assert abs(p + 8.0) < 1e-9 and abs(r) < 1e-9 and abs(t - 8.0) < 1e-9
    r, p, t = B.roll_pitch_deg(_rot("x", 5.0))                     # 왼쪽이 올라감
    assert abs(r - 5.0) < 1e-9 and abs(p) < 1e-9


def test_four_wheels_on_ground_level():
    base = np.array([0, 0, I.BASE_Z_ON_WHEELS])
    st = B.base_state(base, np.eye(3), _wheels(np.eye(3), base, 0.0), support_z=0.0,
                      ref_z=I.BASE_Z_ON_WHEELS)
    assert not st.any_lifted and st.side == "" and abs(st.rise_m) < 1e-9
    assert np.all(np.abs(st.clearance_m) < 1e-3)



WHEEL_LOCAL = np.array([[1.322, 0.821, -0.365], [1.322, -0.82, -0.365],
                        [-1.314, 0.821, -0.365], [-1.314, -0.82, -0.365]])


def _pivot_pose(R, pivot_local, support_z=0.0):
    """base 프레임의 점 pivot_local 이 지지면 높이(support_z)에 머물도록 base 를 회전 R 로 세운 위치."""
    level = np.array([0, 0, support_z + I.BASE_Z_ON_WHEELS])
    p_world = level + pivot_local
    return p_world - R @ pivot_local


def test_front_lift_detected():
    """뒷바퀴 접지면 뒤 모서리를 축으로 앞이 8° 들린 자세 (probe 실측: 앞바퀴 0.17~0.37 m)."""
    R = _rot("y", -8.0)
    lx, _, _ = I.WHEEL_PATCH_SIZE_M
    pivot = np.array([-1.314 - lx / 2, 0.0, -0.365 - I.WHEEL_RADIUS_M])    # 뒷바퀴 접지면 뒤 모서리
    base = _pivot_pose(R, pivot)
    st = B.base_state(base, R, _wheels(R, base, 0.0), support_z=0.0, ref_z=I.BASE_Z_ON_WHEELS)
    assert set(st.lifted) == {"wheel_fl", "wheel_fr"} and st.side == "앞"
    assert 0.3 < st.clearance_m[:2].min() < 0.45
    assert np.allclose(st.clearance_m[2:], 0.0, atol=1e-9)              # 뒷바퀴는 모서리로 닿아 있다
    assert st.tilt_warn and "앞" in st.summary()


def test_patch_clearance_matches_box_geometry_when_pitched():
    """리뷰 11-02: 18° 숙은 바퀴 — 접지면 상자 최저 꼭짓점이 지지면에 닿으면 간격 0 (원기둥이면 2.3 cm 로 잘못 들림)."""
    R = _rot("y", 18.0)
    lx, ly, lz = I.WHEEL_PATCH_SIZE_M
    a = np.radians(18.0)
    zc = (I.WHEEL_RADIUS_M - lz / 2) * np.cos(a) + (lx / 2) * np.sin(a) + (lz / 2) * np.cos(a)
    c = np.array([[0.0, 0.0, zc]])
    assert abs(B.wheel_clearance(c, R, 0.0)[0]) < 1e-12
    assert B.wheel_clearance(c, R, 0.0, shape="cylinder")[0] > I.WHEEL_LIFT_EPS_M
    # 수평이면 두 형상 모두 바닥 = 중심 − 반경
    c0 = np.array([[0.0, 0.0, I.WHEEL_RADIUS_M]])
    assert abs(B.wheel_clearance(c0, np.eye(3), 0.0)[0]) < 1e-12
    assert abs(B.wheel_clearance(c0, np.eye(3), 0.0, shape="cylinder")[0]) < 1e-12


def test_per_wheel_rotation_is_used():
    """브레이크 잡힌 바퀴도 조금 돈다 — 바퀴별 실측 회전을 주면 그걸로 접지면 최저점을 잰다."""
    base = np.array([0, 0, I.BASE_Z_ON_WHEELS])
    w = _wheels(np.eye(3), base, 0.0)
    rots = np.stack([np.eye(3), np.eye(3), _rot("y", 30.0), np.eye(3)])
    st = B.base_state(base, np.eye(3), w, support_z=0.0, wheel_rots=rots)
    assert np.allclose(st.clearance_m[[0, 1, 3]], 0.0, atol=1e-12)
    assert st.clearance_m[2] < -0.01                                   # 돈 접지면 모서리가 파고든다


def test_side_lift_cylinder_lowest_point():
    R = _rot("x", 4.0)                                             # 왼쪽이 올라감
    base = np.array([0, 0, I.BASE_Z_ON_WHEELS + 0.06])
    st = B.base_state(base, R, _wheels(R, base, 0.0), support_z=0.0, shape="cylinder")
    assert st.side == "왼쪽"
    clr = B.wheel_clearance(_wheels(R, base, 0.0), R, 0.0, shape="cylinder")
    # 축이 기울면 최저점이 반경보다 더 내려간다 (폭 절반 × sin)
    c = _wheels(R, base, 0.0)[:, 2]
    assert np.all(clr < c - I.WHEEL_RADIUS_M * np.cos(np.radians(4.0)) + 1e-12)


def test_ik_pitch_is_world_level_on_tilted_base():
    """리뷰 11-02: target_pitch 는 수평 기준 — 10° 숙은 base 에서도 버킷 월드 회전 = Ry(target)."""
    tilted = K.geom_from_scene(BASE).with_base_pose(BASE, _rot("y", 10.0))
    q_true = np.array([0.2, 0.4, 1.1, 0.0])
    target = K.forward(q_true, tilted)[0]
    want = float(K.bucket_pitch(q_true, tilted)[0])
    assert abs(want - (1.7 + np.radians(10.0))) < 1e-12
    q, err = K.inverse(target, q0=q_true + 0.05, target_pitch=want, geom=tilted)
    assert err < 1e-4
    _, Rb = S.bucket_pose_fk(q, tilted)
    assert np.allclose(Rb, _rot("y", np.degrees(want)), atol=1e-4)
    # 수평 base 는 관절 합 그대로 (회귀)
    level = K.geom_from_scene(BASE)
    assert np.allclose(K.bucket_pitch(Q, level), K.bucket_pitch(Q))


def test_ik_without_q0_on_yawed_base():
    """리뷰 11-02: cab 초기각은 base 프레임 방위 — base 가 180° 돌아 있어도 q0 없이 수렴."""
    for yaw in (0.0, 90.0, 180.0, -135.0):
        geom = K.geom_from_scene(BASE, base_rot=_rot("z", yaw))
        q_true = np.array([0.2, 0.4, 1.1, 0.0])
        q, err = K.inverse(K.forward(q_true, geom)[0], geom=geom)
        assert err < 1e-4, (yaw, err, q)


def _st(clear, tilt=0.0):
    clr = np.asarray(clear, float)
    up = clr > I.WHEEL_LIFT_EPS_M
    return B.BaseState(0.0, tilt, tilt, 0.0, clr, tuple(n for n, u in zip(I.WHEEL_LINKS, up) if u), "")


def test_lift_tracker_reports_event_peak_and_debounces():
    tr = B.LiftTracker(settle_s=0.5)
    assert tr.update(_st([0, 0, 0, 0]), 0.0) is None
    start = tr.update(_st([0.04, 0.04, 0, 0], 0.9), 0.1)
    assert start is not None and "0.04" in start            # 시작 순간 값
    for i, h in enumerate((0.3, 0.8, 1.2, 0.6)):             # 붐을 계속 내려 크게 들림
        assert tr.update(_st([h, h, 0, 0], 27 * h / 1.2), 0.2 + 0.1 * i) is None
    assert tr.update(_st([0, 0, 0, 0]), 0.6) is None         # 접지 직후 — 아직 settle 안 됨
    assert tr.update(_st([0.03, 0, 0, 0], 0.5), 0.7) is None  # 문턱 근처 떨림 = 같은 사건
    assert tr.update(_st([0, 0, 0, 0]), 0.8) is None
    end = tr.update(_st([0, 0, 0, 0]), 1.35)
    assert end is not None and "1.20" in end and "27.0" in end
    assert tr.events == 1 and abs(tr.max_lift_m - 1.2) < 1e-9
    assert tr.update(_st([0, 0, 0, 0]), 2.0) is None
    assert "1.20" in tr.panel_line()


def test_stance_base_heights():
    from excavator_core import interface as I
    assert I.stance_base("pinned") == (False, I.BASE_Z_V1)
    assert I.stance_base("pad") == (True, I.BASE_Z_V1)
    assert I.stance_base("ground") == (True, I.BASE_Z_ON_WHEELS)
    assert I.BASE_STANCE_GUI in I.BASE_STANCES
    import pytest
    with pytest.raises(ValueError):
        I.stance_base("free")
