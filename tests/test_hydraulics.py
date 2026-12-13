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


@pytest.mark.parametrize("hz", [60, 120, 200])
def test_one_frame_pulse_survives_fractional_delay_and_deadzone(hz):
    # A precursor formed by interpolating this step is below the deadzone.
    # The actual held lever is above it for exactly one sample.
    dt = 1. / hz
    m = H.RealValveModel(dt)
    q = np.array([-.75, 1.6, .9])
    rates = np.array([m.mean_rate([.22 if i == 0 else 0., 0., 0.], q) for i in range(hz)])
    gain = np.radians(51. * (.22 - .211))
    assert np.sum(rates[:, 0]) * dt == pytest.approx(gain * dt, abs=1.e-12)
    assert np.all(rates[:int(.040 * hz), 0] == 0.)
    assert not rates[:, 1:].any()


def test_pump_sharing_only_during_overlap_and_bucket_integrates_in_encoder_space():
    m = H.RealValveModel(DT)
    q = np.array([-.75, 1.6, np.radians(m.calib.q_of_x(4.))])
    initial = q.copy()
    for i in range(120):
        u = [.5, .55, .32] if i == 0 else [0., 0., 0.]
        q += m.mean_rate(u, q) * DT
    common = DT - (.040 - .035)
    moved = np.degrees(q - initial)
    assert moved[0] == pytest.approx(51. * (.5 - .211) * (DT - .02 * common))
    assert moved[1] == pytest.approx(57.2 * (.55 - .175) * (DT - .18 * common))
    enc = 4. + 111.4 * (.32 - .168) * DT
    assert np.degrees(q[2]) == pytest.approx(m.calib.q_of_x(enc), abs=1.e-5)


def test_worksite_valves_hold_with_gravity_sag_and_resist_only_opposing_load():
    q = np.array([-.75, 1.6, .9, 0.])
    v = H.WorksiteValves(q, swing=False)
    sag = np.array([.006, .001, 0., .02])
    for _ in range(30):
        tgt = v.step([-.05, .24, -.2, 1.], q + sag)
        np.testing.assert_array_equal(tgt, q)
        assert not v.velocity.any()
    lever = [-1., 0., 0., 0.]
    for _ in range(30):
        v.step(lever, v.target + sag)
    speed = np.radians(-39.9 * (.6 - .039))
    assert v.velocity[0] == pytest.approx(speed, rel=1.e-6)
    for load, fraction in ((-.5, 1.), (.75, .5), (1., 0.), (1.5, 0.)):
        v.step(lever, v.target + sag, [load * v.stall_torque[0], 0., 0., 0.])
        assert v.velocity[0] == pytest.approx(speed * fraction, rel=1.e-6)
        assert v.stalled[0] == (load >= 1.)
    # Resets (also Tab) flush pending commands and feed-forward velocities.
    v.reset(q)
    assert not v.velocity.any()
    for _ in range(5):
        np.testing.assert_array_equal(v.step(np.zeros(4), q), q)


def test_worksite_slew_brakes_without_drift_or_lost_short_taps():
    q = np.array([-.75, 1.6, .9, 0.])
    v = H.WorksiteValves(q)
    for i in range(180):
        v.step([0., 0., 0., float(i < 12)], v.target)
        if i == 0:
            assert 0. < v.velocity[3] < .01
        if i == 12:
            assert .1 < v.velocity[3] < I.REAL_JOINT_MAX_VELOCITY["cab"]
    assert v.target[3] == pytest.approx(.2 * I.REAL_JOINT_MAX_VELOCITY["cab"], abs=2.e-6)
    brake = v.target.copy()
    for _ in range(30):
        v.step(np.zeros(4), brake + [0., 0., 0., .03])
    assert v.target[3] == pytest.approx(brake[3], abs=1.e-6)
    v.reset(q)
    for _ in range(60):
        v.step([0., 0., 0., -1.], q, [0., 0., 0., v.stall_torque[3]])
    np.testing.assert_array_equal(v.target, q)
    assert v.stalled[3] and v.velocity[3] == 0.


def test_worksite_arm_cannot_wind_up_against_a_stop():
    q = np.array([-.75, 1.6, .9, 0.])
    v = H.WorksiteValves(q)
    for _ in range(180):
        v.step(np.ones(4), q)
    assert np.all(v.target - q <= v.relief_dev + v.v_max * v.dt)
    assert np.all(H.WORKSITE_TORQUE[:3] == [I.REAL_JOINT_MAX_TORQUE[n] for n in H.ARM])
    assert H.WORKSITE_TORQUE[3] < I.REAL_JOINT_MAX_TORQUE["cab"]
