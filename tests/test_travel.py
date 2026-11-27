"""궤도 주행 명령 (excavator_core.travel) — Isaac 없이."""
import numpy as np

from excavator_core import interface as I
from excavator_core import real_shape as RS
from excavator_core.travel import TRACK_NAMES, TrackDrive, split_pad_mass, track_pads, track_targets


def test_travel_speed_is_froude_scaled_spec():
    lo, hi = I.REAL_TRAVEL_SPEED_MPS
    assert np.isclose(lo, 3.0 / 3.6 * I.REAL_TIME_SCALE) and np.isclose(hi, 5.5 / 3.6 * I.REAL_TIME_SCALE)
    assert 0.2 < lo < hi < 0.45


def test_track_targets_mapping():
    v = 0.2
    assert np.allclose(track_targets(1, 0, v), [v, v])
    assert np.allclose(track_targets(-1, 0, v), [-v, -v])
    assert np.allclose(track_targets(0, 1, v, 0.5), [-0.5 * v, 0.5 * v])      # 제자리 왼쪽 선회: 오른쪽 궤도가 앞으로
    lr = track_targets(1, 1, v, 0.5)                                          # 앞 + 왼쪽: 오른쪽이 최고, 왼쪽이 느리게
    assert np.isclose(lr[1], v) and 0 <= lr[0] < v
    assert np.allclose(track_targets(0, 0, v), 0)


def test_ramp_limits_acceleration_and_stops():
    d = TrackDrive(ramp_s=0.4)
    dt = 1 / 60
    d.step(1, 0, False, dt)
    assert np.allclose(d.v, d.accel * dt)                    # 한 step 에 가속 한계만큼
    for _ in range(60):
        d.step(1, 0, False, dt)
    assert np.allclose(d.v, d.speeds[0])
    for _ in range(60):
        d.step(0, 0, False, dt)                              # 키를 놓으면 램프로 선다
    assert not d.moving and np.allclose(d.v, 0)
    d.step(1, 0, True, dt)                                   # SHIFT = Hi 속도까지
    for _ in range(60):
        d.step(1, 0, True, dt)
    assert np.allclose(d.v, d.speeds[1])


def _rot_y(deg):
    c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])


def _rot_z(deg):
    c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])


def test_surface_velocities_are_world_horizontal_along_heading():
    d = TrackDrive()
    d.v[:] = [0.1, 0.3]
    sv = d.surface_velocities(np.eye(3))
    assert sv.shape == (2, 3)
    assert np.allclose(sv, I.REAL_TRACK_SURFACE_VELOCITY_SIGN * np.array([[0.1, 0, 0], [0.3, 0, 0]]))
    R = _rot_z(30) @ _rot_y(-25)                             # 30° 돌고 앞이 25° 들림
    sv = d.surface_velocities(R)
    assert np.allclose(sv[:, 2], 0)                          # 법선(연직) 성분 없음 — 숙어도 접촉을 밀거나 누르지 않는다
    h = np.array([np.cos(np.radians(30)), np.sin(np.radians(30)), 0])
    assert np.allclose(sv, I.REAL_TRACK_SURFACE_VELOCITY_SIGN * d.v[:, None] * h)
    assert np.allclose(d.surface_velocities(_rot_y(-85)), 0)    # 거의 서 있으면 0
    v, w = d.body_twist()
    assert np.isclose(v, 0.2) and np.isclose(w, 0.2 / I.REAL_TRACK_GAUGE_M)


def _lowest_z(pts, R):
    return min((R @ np.asarray(q)).dot([0, 0, 1]) for q in pts)


def _stadium(c, r, lf, n=181):
    """옆모습(x-z) 반원 끝 둘레 점 (y = c[1])."""
    a = np.linspace(0, 2 * np.pi, n)
    pts = []
    for x0 in (c[0] + lf / 2, c[0] - lf / 2):
        pts += [(x0 + r * np.cos(t), c[1], c[2] + r * np.sin(t)) for t in a]
    return pts


def test_track_pads_enclose_track_mesh_outline_at_any_pitch():
    pads = track_pads()
    assert [p.name for p in pads] == list(TRACK_NAMES)
    corners = RS.track_contact_points()                      # 앞왼·앞오·뒤왼·뒤오 — 평평한 바닥 앞뒤 끝
    r = I.REAL_TRACK_HEIGHT_M / 2
    for pad, side in zip(pads, (+1, -1)):
        assert np.isclose(pad.origin[1], side * I.REAL_TRACK_GAUGE_M / 2)              # 왼쪽 = +y
        assert np.isclose(pad.origin[2] + pad.slab_center[2] - pad.slab_size[2] / 2, -I.REAL_TRACK_PAD_DROP_M)
        xs = corners[corners[:, 1] * side > 0, 0]
        assert np.isclose(pad.origin[0] - pad.slab_size[0] / 2, xs.min())
        assert np.isclose(pad.origin[0] + pad.slab_size[0] / 2, xs.max())
        assert np.isclose(pad.end_radius, r + I.REAL_TRACK_PAD_DROP_M)
        h = pad.slab_size / 2
        slab = [pad.origin + pad.slab_center + h * (2 * np.array(sg) - 1) for sg in np.ndindex(2, 2, 2)]
        ends = [pad.origin + e for e in pad.end_hulls()]
        # 평지: 바닥판만 닿는다 (끝 조각은 END_LIFT 위)
        assert min(e[:, 2].min() for e in ends) > -I.REAL_TRACK_PAD_DROP_M + 0.5 * pad.END_LIFT
        # 하부 메시 궤도 옆모습(반경 r 스타디움)보다 80° 까지 숙거나 들려도 접지판(바닥판 + 끝 조각)이 더 낮다
        lf = I.REAL_TRACK_LENGTH_M - 2 * r
        mesh = _stadium(pad.origin + [0, 0, r], r, lf)
        allp = np.vstack([np.array(slab)] + ends)
        for pitch in (-80, -51, -37.7, -20, -5, 0, 5, 20, 51, 80):
            R = _rot_y(pitch)
            assert _lowest_z(allp, R) <= _lowest_z(mesh, R) - 0.8 * I.REAL_TRACK_PAD_DROP_M   # 호 12 점 근사·올림
        # 위끝은 궤도 중간 높이 — 상부(궤도 위끝 ≈ 0.095 m 위에 얹힘)와 겹치지 않는다
        top = max(e[:, 2].max() for e in ends) - pad.origin[2]
        assert top < r + 0.001 and top < I.REAL_TRACK_HEIGHT_M - 0.04
        assert np.isclose(max(np.abs(e[:, 1] - pad.origin[1]).max() for e in ends), I.REAL_TRACK_SHOE_WIDTH_M / 2)


def test_split_pad_mass_keeps_whole_machine_mass_com_inertia():
    pads = track_pads()
    M, c = 7.32898, np.array([0.0303822, 0.0, 0.0538624])               # assets/urdf_real base_link inertial
    I0 = np.array([[0.0539746, 0, 0.00141672], [0, 0.0640401, 0], [0.00141672, 0, 0.108515]])
    m_b, c_b, I_b = split_pad_mass(M, c, I0, pads)
    assert np.isclose(m_b + sum(p.mass for p in pads), M)
    com = (m_b * c_b + sum(p.mass * p.com for p in pads)) / M
    assert np.allclose(com, c, atol=1e-12)
    def shift(Ic, m, d):
        return Ic + m * (d @ d * np.eye(3) - np.outer(d, d))
    I_tot = shift(I_b, m_b, c_b - c) + sum(shift(p.inertia(), p.mass, p.com - c) for p in pads)
    assert np.allclose(I_tot, I0, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(I_b) > 0)                           # 뺀 뒤에도 물리적인 관성


def test_principal_axes_round_trip_survives_180deg_bases():
    """TrackPads 는 하부 관성을 core mass_props.principal → USD → quat_to_matrix 로 쓴다(_bootstrap._write_mass/_read_mass).
    검토 11-20: 반대각 성분만으로 부호를 정하는 변환은 180° 주축에서 I_xz·I_yz 부호를 뒤집었다 — 그 경우와 근처를 확인."""
    from excavator_core.mass_props import principal, quat_to_matrix
    pads = track_pads()
    M, c = 7.32898, np.array([0.0303822, 0.0, 0.0538624])
    I0 = np.array([[0.0539746, 0, 0.00141672], [0, 0.0640401, 0], [0.00141672, 0, 0.108515]])
    tensors = [split_pad_mass(M, c, I0, pads)[2]]
    a = np.array([-3.0, -1.0, 2.0]) / np.linalg.norm([-3.0, -1.0, 2.0])
    Q = 2 * np.outer(a, a) - np.eye(3)                       # 180° 회전
    tensors.append(Q @ np.diag([0.05, 0.06, 0.10]) @ Q.T)
    for eps in (1e-6, 1e-3):                                  # 180° 근처
        k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        Rn = Q @ (np.eye(3) + np.sin(eps) * k + (1 - np.cos(eps)) * k @ k)
        tensors.append(Rn @ np.diag([0.05, 0.06, 0.10]) @ Rn.T)
    for T in tensors:
        d, q = principal(T)
        q32 = np.asarray(q, np.float32).astype(float)          # USD Quatf
        R = quat_to_matrix(q32 / np.linalg.norm(q32))
        assert np.allclose(R @ np.diag(np.float32(d)) @ R.T, T, atol=1e-6)
