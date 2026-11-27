"""실기 실측 유압 모델 (excavator_core.hydraulics) — Jetson 시스템 식별 값(interface.REAL_HYD) 그대로 도는지."""
import numpy as np
import pytest

from excavator_core import hydraulics as H, interface as I

DT = 1 / I.PHYSICS_HZ


def test_static_map_matches_sysid():
    p = I.REAL_HYD["boom"]
    assert H.static_map(0.5, p) == pytest.approx(51.0 * (0.5 - 0.211))
    assert H.static_map(-0.5, p) == pytest.approx(-39.9 * (0.5 - 0.039))
    assert H.static_map(0.2, p) == 0.0 and H.static_map(-0.03, p) == 0.0          # 데드존
    s = I.REAL_HYD["stick"]
    assert H.static_map(0.6, s) == pytest.approx(57.2 * (0.6 - 0.175))


def test_delay_then_first_order_lag():
    """계단 명령: 지연 동안은 0, 그 뒤 τ 로 f(u) 에 다가간다 (붐 40 ms / 23 ms)."""
    m = H.RealValveModel(dt=0.001)
    q = np.array([-0.5, 1.6, 0.9])
    u = np.array([0.5, 0.0, 0.0])
    v = [m.step(u, q)[0] for _ in range(400)]
    t = np.arange(1, 401) * 1e-3
    f = np.radians(H.static_map(0.5, I.REAL_HYD["boom"]))
    assert max(abs(x) for x, tt in zip(v, t) if tt < 0.040 - 1e-9) == 0.0
    k63 = int(round((0.040 + 0.023) / 1e-3)) - 1
    assert v[k63] / f == pytest.approx(1 - np.exp(-1), abs=0.05)
    assert v[-1] == pytest.approx(f, rel=1e-3)


def test_boom_and_stick_share_flow():
    m1, m2 = H.RealValveModel(DT), H.RealValveModel(DT)
    q = np.array([-0.5, 1.6, 0.9])
    for _ in range(60):
        alone = m1.step([0.0, 0.6, 0.0], q)
        both = m2.step([0.5, 0.6, 0.0], q)
    assert both[1] / alone[1] == pytest.approx(I.REAL_HYD_COUPLING["stick_with_boom"], rel=1e-6)


def test_bucket_calibration_and_link_ratio():
    c = H.BucketCalib()
    assert c.q_of_x(0.0) == pytest.approx(11.6753994)
    xs = np.linspace(-4, 40, 50)
    assert np.allclose(c.x_of_q(c.q_of_x(xs)), xs, atol=1e-3)                   # 왕복
    assert np.all(c.dq_dx(np.linspace(-40, 130, 50)) > 0)                        # 접는 쪽 + 그대로
    # 유효 범위 밖(실측 한계 −32 / 119° 근처)은 끝 기울기로 잡는다 (5 차 다항식 외삽은 폭주)
    assert c.dq_dx(-32.0) == pytest.approx(np.polyval(np.polyder(c.c), -4.0))
    assert c.dq_dx(119.0) == pytest.approx(np.polyval(np.polyder(c.c), 40.0))
    m = H.RealValveModel(DT)
    for _ in range(120):
        qd = m.step([0.0, 0.0, 0.5], np.array([0.0, 1.6, np.radians(50.0)]))
    v_enc = H.static_map(0.5, I.REAL_HYD["bucket"])
    assert np.degrees(qd[2]) == pytest.approx(v_enc * c.dq_dx(50.0), rel=1e-3)


def test_bucket_linkage_matches_encoder_calibration():
    """보기용 4 절 링크(REAL_BUCKET_LINKAGE, FIT)의 가이드 링크 각이 실측 엔코더 보정식과 맞는다 (부호·영점은 모름, RMS < 2°).
    11-21 PC490 배치(H 핀을 등 쪽 3.3 cm 로)부터 1.53° — 예전 입 쪽 1.6 cm 는 0.53° 였지만 링크가 버킷 속을 지났다."""
    from excavator_core import real_design as RD
    c = H.BucketCalib()
    qs = np.linspace(c.q_lo, c.q_hi, 60)
    g = []
    for q in np.radians(qs):
        S, _, J = RD.linkage_stick_2d(q)
        g.append(np.arctan2(J[1] - S[1], J[0] - S[0]))
    g = np.degrees(np.unwrap(g))
    x = c.x_of_q(qs)
    rms = min(np.sqrt(np.mean(((s * g - x) - np.mean(s * g - x)) ** 2)) for s in (1.0, -1.0))
    assert rms < 2.0


def test_lever_to_u_uses_action_range():
    assert np.allclose(H.lever_to_u([1, 1, 1]), [0.55, 0.60, 0.60])
    assert np.allclose(H.lever_to_u([-1, -1, -1]), [-0.60, -0.60, -0.60])
    assert np.allclose(H.lever_to_u([0, 0, 0]), 0.0)


@pytest.mark.parametrize('swing', [None, False])
def test_measured_valves_teleop_rates_and_swing_lock(swing):
    """팔은 실측 속도로 움직이고 선회는 기본 허용, 명시적으로 끄면 잠긴다."""
    q0 = np.array([-0.75, 1.6, 0.9, 0.0])
    lo = np.array([I.REAL_JOINT_LIMITS[n][0] for n in I.JOINT_NAMES])
    hi = np.array([I.REAL_JOINT_LIMITS[n][1] for n in I.JOINT_NAMES])
    options = {} if swing is None else {'swing': swing}
    v = H.MeasuredValves(q0, stall_torque=1e9, lo=lo, hi=hi, stiffness=I.REAL_DRIVE_STIFFNESS, **options)
    q = q0.copy()
    for _ in range(int(2 * I.PHYSICS_HZ)):
        q = v.step([1, 1, 0, 1], q)                     # 붐 내림 · 암 접기 · 선회 키 (붐 올림은 2 s 안에 한계에 닿는다)
    exp_boom = 51.0 * (0.55 - 0.211) * I.REAL_HYD_COUPLING["boom_with_stick"]
    exp_stick = 57.2 * (0.60 - 0.175) * I.REAL_HYD_COUPLING["stick_with_boom"]
    moved = np.degrees(q - q0)
    assert moved[0] == pytest.approx(exp_boom * (2 - 0.040 - 0.023), rel=0.05)
    assert moved[1] == pytest.approx(exp_stick * (2 - 0.035 - 0.010), rel=0.05)
    assert moved[2] == 0.0                            # 버킷 안 누름
    if swing is None:
        assert moved[3] > 0.0                         # 기본 선회 허용
    else:
        assert moved[3] == 0.0                        # 명시적 선회 잠금
    assert np.all(np.abs(np.radians(moved[:2])) / 2 <= v.v_max[:2] + 1e-9)


def test_measured_limits_and_velocity_constants():
    assert np.degrees(I.REAL_JOINT_LIMITS["bucket"]) == pytest.approx((-32.0, 119.0))
    assert [I.REAL_JOINT_MAX_VELOCITY[n] for n in ("boom", "stick", "bucket")] == [0.42, 0.49, 1.37]
    assert I.REAL_SWING_USED
