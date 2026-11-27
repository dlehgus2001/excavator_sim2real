"""실기 형상 메시 (excavator_core.real_shape) — 닫힌 메시·부피·질량 특성. Isaac 불필요."""
import numpy as np
import pytest

from excavator_core import interface as I, real_shape as RS


def _area(p):
    p = np.asarray(p)
    return 0.5 * abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def test_extrude_volume_and_closed():
    poly = [(0, 0), (2, 0), (2, 1), (1, 0.4), (0, 1)]          # 오목 다각형
    V, T = RS.extrude(poly, -0.5, 0.25)
    assert RS.signed_volume(V, T) == pytest.approx(_area(poly) * 0.75)
    edges = {}
    for t in T:                                                # 닫힌 다양체: 모든 모서리를 두 삼각형이 반대 방향으로 쓴다
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges[(a, b)] = edges.get((a, b), 0) + 1
    assert all(edges.get((b, a)) == 1 for (a, b) in edges)


def test_box_mass_properties_match_formula():
    V, T = RS.box((0, 0, 0), (2.0, 1.0, 0.5))
    com, J = RS.solid_mass_properties(V, T, 6.0)
    assert com == pytest.approx([1.0, 0.5, 0.25])
    assert np.diag(J) == pytest.approx([6 / 12 * (1 + .25), 6 / 12 * (4 + .25), 6 / 12 * (4 + 1)])


def test_real_link_meshes_are_closed_with_profile_volume():
    M = RS.real_link_meshes()
    assert set(M) == set(RS.LINKS)
    for k, (V, T) in M.items():
        assert RS.signed_volume(V, T) > 0, k
    vb = RS.signed_volume(*M["boom"])                         # 몸통 전체 폭 + 포크 두 장 (가운데 암 자리 비움)
    prof = np.asarray(I.REAL_BOOM_PROFILE)
    body, nose = RS.clip(prof, 0, I.REAL_BOOM_FORK_X_M, True), RS.clip(prof, 0, I.REAL_BOOM_FORK_X_M, False)
    w, gap = I.REAL_BOOM_WIDTH_M / 2, I.REAL_STICK_WIDTH_M / 2 + I.REAL_JOINT_CLEARANCE_M
    assert vb == pytest.approx(_area(body) * 2 * w + _area(nose) * 2 * (w - gap))
    assert _area(body) + _area(nose) == pytest.approx(_area(prof))
    # 버킷 톱니 끝이 날끝에 닿는다 / 붐 옆모습은 두 핀을 덮는다
    Vb = M["bucket"][0]
    assert Vb[:, 0].max() == pytest.approx(I.REAL_TIP_LEN_M, abs=1e-9)
    bx = np.asarray(I.REAL_BOOM_PROFILE)[:, 0]
    assert bx.min() < 0 < I.REAL_BOOM_LEN_M < bx.max()


def _inside(V, T, q, d=(0.3, 0.71, 0.64)):
    """광선 홀짝 판정 — q 가 닫힌 메시 안인가."""
    d = np.asarray(d) / np.linalg.norm(d)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    e1, e2 = b - a, c - a
    h = np.cross(d, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-12
    f = 1 / np.where(ok, det, 1); s = q - a
    u = f * (s * h).sum(1); qq = np.cross(s, e1); v = f * (qq @ d); t = f * (e2 * qq).sum(1)
    return ((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)).sum()) % 2 == 1


def test_bucket_is_hollow_c_shape_with_teeth():
    V, T = RS.real_link_meshes()["bucket"]
    hw, pl = I.REAL_BUCKET_WIDTH_M / 2, I.REAL_BUCKET_PLATE_M
    assert not _inside(V, T, np.array([0.07, 0.0, 0.07]))            # 속이 비었다
    assert _inside(V, T, np.array([0.07, hw - pl / 2, 0.07]))        # 옆판
    assert _inside(V, T, np.array([0.07, 0.0, 0.122 - pl / 2]))      # 등을 감싼 판
    assert not _inside(V, T, np.array([0.07, hw - pl / 2, 0.0]))     # 옆판 입 쪽 테두리가 오목하다(앞이 비었다)
    assert not _inside(V, T, np.array([0.07, 0.0, 0.0]))             # 입이 열렸다
    tips = V[np.isclose(V[:, 0], I.REAL_TIP_LEN_M)]
    assert len(np.unique(np.round(tips[:, 1], 4))) == 2 * I.REAL_BUCKET_TEETH   # 톱니 5 개 (양옆 모서리)


def test_real_inertials_physical():
    for k, (m, com, J) in RS.real_inertials().items():
        assert m == pytest.approx(I.REAL_MASS_KG[k])
        w = np.linalg.eigvalsh(J)
        assert (w > 0).all(), k
        assert w[2] <= w[0] + w[1] + 1e-12, k                  # 삼각 부등식 (물리적 관성)
    assert sum(I.REAL_MASS_KG.values()) == pytest.approx(I.REAL_TOTAL_MASS_KG)          # 사용자 실측 18~20 kg
    assert 18.0 <= I.REAL_TOTAL_MASS_KG <= 20.0
    assert I.REAL_MASS_KG["boom"] / I.REAL_MASS_KG["bucket"] == pytest.approx(4383 / 1914)   # 사양서 비율


def test_track_state_lift_and_sides():
    """궤도 판정: 평지면 네 모서리 접지, 앞이 들리면(뒤 모서리 축으로 pitch −) 앞 두 모서리가 뜬다."""
    from excavator_core.base_state import LiftTracker, track_state
    c = RS.track_contact_points()
    st = track_state((0, 0, 0), np.eye(3), c, 0.0, 0.0, I.REAL_TRACK_LIFT_EPS_M, I.REAL_TRACK_SHOE_WIDTH_M)
    assert not st.any_lifted and "궤도 모서리" in st.summary()
    a = np.radians(10.0)                                    # 뒤 모서리(x = xb)를 축으로 앞을 든다
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]).T
    xb = c[2, 0]
    p = np.array([xb, 0, 0]) - Ry @ np.array([xb, 0, 0])   # 뒤 모서리 높이 0 유지
    st = track_state(p, Ry, c, 0.0, 0.0, I.REAL_TRACK_LIFT_EPS_M, 0.0)
    assert st.side == "앞" and st.clearance_m[:2] == pytest.approx((c[0, 0] - xb) * np.sin(a))
    assert st.clearance_m[2:] == pytest.approx(0.0, abs=1e-12) and st.tilt_deg == pytest.approx(10.0)
    lt = LiftTracker()
    assert lt.update(st, 0.0).startswith("차체 들림: 앞")


def test_real_machine_statically_stable():
    """짐 없이 관절 범위 어디서도 넘어지지 않는다: 무게중심이 궤도 지지면 안 (카운터웨이트 덕)."""
    from excavator_core import urdf as U
    text, ine = U.build_real_urdf(), RS.real_inertials()
    c = RS.track_contact_points()
    lo = np.array([I.REAL_JOINT_LIMITS[n][0] for n in I.JOINT_NAMES[:3]])
    hi = np.array([I.REAL_JOINT_LIMITS[n][1] for n in I.JOINT_NAMES[:3]])

    def com(q):
        s = sum(m * (lambda R, p: p + R @ cm)(*U.link_pose(text, q, k)) for k, (m, cm, J) in ine.items())
        return s / sum(m for m, _, _ in ine.values())
    rng = np.random.default_rng(1)
    for q3 in rng.uniform(lo, hi, (300, 3)):
        assert c[2, 0] < com(np.r_[q3, 0.0])[0] < c[0, 0]                       # 앞뒤
        assert abs(com(np.r_[q3, np.pi / 2])[1]) < c[0, 1]                      # 옆으로 돌려 뻗어도
    assert ine["cab"][1][0] < -0.05                                             # 상부 무게중심이 뒤로 (카운터웨이트)


def test_visual_parts_and_hyd_cylinders():
    """보이는 부품: 메시는 닫혀 있고, 유압 실린더는 관절 범위 어디서나 길이 > 0 · 길이 비 < 2 (보기용이지만 뒤집히지 않게)."""
    from excavator_core import urdf as U
    parts = RS.real_visual_parts()
    names = {p[0] for v in parts.values() for p in v}
    assert {"shoes_l", "grousers_l", "chain_l", "sprocket_l", "final_drive_l", "rollers_l", "slew_outer", "counterweight",
            "engine_body", "engine_cowl", "tank_rear", "tank_front", "handrail", "cab_wall_l_front", "seat_back", "glass_front", "glass_l_0",
            "wiper", "mirror", "fork_left", "arm_cyl_ear_0", "hardline_0", "side_l", "wrap", "teeth", "bracket_0",
            "h_pin"} <= names
    for link, ps in parts.items():
        for nm, kind, payload, *_ in ps:
            if kind == "mesh":
                assert RS.signed_volume(*payload) > 0, (link, nm)
    text = U.build_real_urdf()
    lo = np.array([I.REAL_JOINT_LIMITS[n][0] for n in I.JOINT_NAMES[:3]])
    hi = np.array([I.REAL_JOINT_LIMITS[n][1] for n in I.JOINT_NAMES[:3]])
    L = []
    for q3 in np.random.default_rng(2).uniform(lo, hi, (200, 3)):
        q = np.r_[q3, 0.0]
        poses = {k: U.link_pose(text, q, k) for k in ("cab", "boom", "stick", "bucket")}
        L.append([np.linalg.norm(b - a) for _, a, b, _, _ in RS.hyd_cylinder_segments(poses)])
    L = np.array(L)
    assert (L.min(0) > 0.1).all() and (L.max(0) / L.min(0) < 2.0).all()


def test_design_clearances_from_review():
    """Codex 디자인 2차 검토(11-18)가 짚은 보이는 형상 결함: 그라우저가 지면 아래, 롤러끼리 겹침, H 링크 웹이 암 끝 관통."""
    from excavator_core import real_design as RD
    parts = {nm: m for v in RD.visual_parts().values() for nm, _k, m, *_ in v}
    for nm in ("shoes_l", "grousers_l", "chain_l"):
        assert parts[nm][0][:, 2].min() >= 0.0, nm
    r = I.REAL_TRACK_HEIGHT_M / 2
    xf = I.REAL_TRACK_CENTER_X_M + I.REAL_TRACK_LENGTH_M / 2 - r
    xb = I.REAL_TRACK_CENTER_X_M - I.REAL_TRACK_LENGTH_M / 2 + r
    gap = (xf - xb - 2 * 1.15 * r) / (I.REAL_DESIGN["lower_rollers"] - 1)
    assert gap > 2 * I.REAL_DESIGN_GEOM["lower_roller_r"]
    stick = RD.fillet(np.asarray(I.REAL_STICK_PROFILE, float), I.REAL_DESIGN["fillet"] * 0.8)
    lo, hi = I.REAL_JOINT_LIMITS["bucket"]
    for q in np.linspace(lo, hi, 200):                        # real_visuals.HydCylinders.update 의 웹 위치 (암 좌표)
        S, E, J = RD.linkage_stick_2d(q)
        u = (J - E) / np.linalg.norm(J - E)
        c = E + RD.H_WEB_T * (J - E) - 0.010 * np.array([-u[1], u[0]])
        ring = c + 0.0035 * np.c_[np.cos(np.linspace(0, 2 * np.pi, 16)), np.sin(np.linspace(0, 2 * np.pi, 16))]
        assert not RS._pip(ring, stick).any(), np.degrees(q)


def test_joint_hoses_stay_outboard():
    """붐–암 관절 호스(검토 3차: 몸체를 지났다)는 관절 범위 전체에서 팔 옆면·핀 끝(|y| ≤ 0.0317) 바깥, 양 끝은 고정 엘보 끝."""
    from excavator_core import real_design as RD, urdf as U
    text = U.build_real_urdf()
    lo, hi = I.REAL_JOINT_LIMITS["stick"]
    for qs in np.linspace(lo, hi, 25):
        q = np.array([-0.75, qs, 0.9, 0.0])
        poses = {k: U.link_pose(text, q, k) for k in ("boom", "stick")}
        Rs, ps = poses["stick"]
        for sgn, pts in zip((1, -1), RD.joint_hoses(poses)):
            y_local = (pts - ps) @ Rs[:, 1]
            assert np.all(np.abs(y_local) - I.REAL_DESIGN["hose_r"] > 0.0317), np.degrees(qs)
            e = ps + Rs @ (RD.joint_hose_stick_end(0.0) + np.array([0, sgn * RD.HOSE_Y, 0]))
            assert np.allclose(pts[-1], e)
            length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
            assert abs(length - RD.HOSE_LEN) < 1e-4, (np.degrees(qs), length)     # 길이 일정 (검토 4차)


def test_bucket_linkage_stays_outside_visual_bucket():
    """사용자 11-21 '버킷을 움직이면 관절이 버킷 안으로 들어간다': 버킷 관절 범위 전체에서 만나는 핀·가이드·H 판·웹·로드가
    보이는 버킷 몸통(속 포함)·브래킷·암 몸통에서 1.5 mm 이상 떨어진다. 예전(등 외곽이 힌지 핀을 감쌈)엔 −32 ~ −20° 에서
    만나는 핀이 버킷 속 1.3 cm 에 있었고 H 링크는 모든 각에서 등판을 지났다."""
    from excavator_core import real_design as RD
    qs = np.linspace(*I.REAL_JOINT_LIMITS["bucket"], 151)
    lmin, lmax = RD.cylinder_length_range()                                   # 로드 전체 길이 (real_visuals 와 같은 규칙)
    clr = RD.linkage_clearance(qs, rod_len=lmax[3] - 0.9 * 0.95 * lmin[3])
    assert "E_stick" in clr and "rod_stick" in clr                          # H 핀 축이 암 가운데 띠를 지난다 (Astra 검토 11-21)
    for name, v in clr.items():
        assert v.min() > 0.0015, (name, v.min(), np.degrees(qs[np.argmin(v)]))


def test_bucket_top_plate_and_brackets_like_pc490():
    """보이는 버킷: 두 핀이 윗판 위 브래킷에 (PC490 처럼 H 링크 핀은 암–버킷 핀의 등 쪽, 핀 간격 533 mm ÷ 14.5 ≈ 3.7 cm),
    암은 버킷 범위 전체에서 윗판에 안 닿는다."""
    from excavator_core import real_design as RD
    _, _, E_b, _, _, _ = RD._linkage_consts()
    assert 0.032 <= np.linalg.norm(E_b) <= 0.041 and E_b[1] > 0.015          # 등 쪽 (z+)
    body, bracket = RD.bucket_visual_side(), RD.bucket_bracket()
    for c, r in ((np.zeros(2), 0.0095), (E_b, 0.0070)):                       # 두 보스가 버킷 몸통 밖 · 브래킷 안
        ring = c + r * np.c_[np.cos(np.linspace(0, 2 * np.pi, 24)), np.sin(np.linspace(0, 2 * np.pi, 24))]
        assert (RD._sdist(ring, body) > 0.005).all() and (RD._sdist(ring, bracket) < 0).all()
    assert RS._pip(bracket, body).any()                                     # 브래킷 발은 윗판에 묻혀 붙어 있다
    stick = RS._densify(RD.fillet(np.asarray(I.REAL_STICK_PROFILE, float), I.REAL_DESIGN["fillet"] * 0.8), 0.001)
    pin = np.array([I.REAL_STICK_LEN_M, 0.0])
    for q in np.linspace(*I.REAL_JOINT_LIMITS["bucket"], 121):
        sb = (RD._rot2(q) @ (stick - pin).T).T                                # 버킷 좌표의 암 옆모습
        assert RD._sdist(sb, body).min() > 0.0015, np.degrees(q)


def test_bucket_load_heap_stays_inside_visual_bucket():
    """담긴 흙 그림(sim BucketLoadVisual = 보이는 옆모습을 bucket_heap_center 로 0.9 √채움 배 줄인 것)이 채움 5~100 % 에서
    옆모습 밖(입·윗판 너머)으로 0.5 mm 넘게 안 나온다. 흙 무게중심으로 줄이면 ¼ 채움에 20 mm 나왔다(Astra 검토 11-21)."""
    from excavator_core import real_design as RD
    side = RD.bucket_visual_side()
    c = np.asarray(I.REAL_DESIGN_GEOM["bucket_heap_center"], float)
    P = RS._densify(side, 0.002)
    for fill in np.linspace(0.05, 1.0, 20):
        s = 0.9 * np.sqrt(fill)
        assert RD._sdist(c + s * (P - c), side).max() < 0.0005, fill


def test_bucket_linkage_closes_over_range():
    """버킷 링크 장치(4 절)가 버킷 관절 범위 전체에서 닫힌다: 두 링크 길이가 그대로이고 기본 자세에서 설계 핀 위치."""
    from excavator_core import real_design as RD
    _, S, _, a, b, _ = RD._linkage_consts()
    lo, hi = I.REAL_JOINT_LIMITS["bucket"]
    for q in np.linspace(lo, hi, 60):
        S_, E, J = RD.linkage_stick_2d(q)
        assert np.linalg.norm(J - S_) == pytest.approx(a, abs=1e-6)
        assert np.linalg.norm(J - E) == pytest.approx(b, abs=1e-6)
    Lk = I.REAL_BUCKET_LINKAGE
    _, E0, J0 = RD.linkage_stick_2d(Lk["rest_bucket_q"])
    assert E0 == pytest.approx(Lk["h_pin_rest_stick"], abs=1e-9) and J0 == pytest.approx(Lk["joint_rest_stick"], abs=1e-6)


def test_real_joint_limits_use_measurements_or_sim_envelope():
    """시뮬 기준선은 같은 물리 자세로 환산하되, 최종 한계는 실측이 있으면 실측을 우선한다."""
    from excavator_core import kinematics as K

    def chords(q, geom):
        """붐 현 각(수평 기준) · 암 현 − 붐 현 · 버킷 현 − 암 현 (세 관절 모두 y 축)."""
        P = K.arm_joint_positions(np.asarray(q, float), geom)
        a = [np.arctan2(*(P[i + 1] - P[i])[[2, 0]]) for i in range(1, 4)]
        return np.array([a[0], a[1] - a[0], a[2] - a[1]])

    gs, gr = K.geom_from_scene((0, 0, 0)), K.geom_real()
    for side in (0, 1):
        qs = np.array([I.JOINT_LIMITS[n][side] for n in I.JOINT_NAMES[:3]] + [0.0])
        qr = np.array([I.REAL_JOINT_LIMITS_SIM[n][side] for n in I.JOINT_NAMES[:3]] + [0.0])
        assert chords(qr, gr) == pytest.approx(chords(qs, gs), abs=1e-9)
    assert I.REAL_JOINT_LIMITS["cab"] == I.JOINT_LIMITS["cab"]
    assert np.degrees(I.REAL_JOINT_LIMITS["stick"]) == pytest.approx((32.0, 155.0))  # IMG_0547, 암만 구동
    for n in I.JOINT_NAMES:
        if n in I.REAL_JOINT_LIMITS_MEASURED:                  # 실측은 예전 시뮬 범위보다 우선한다
            assert I.REAL_JOINT_LIMITS[n] == I.REAL_JOINT_LIMITS_MEASURED[n]
        else:                                               # 미실측 관절의 간섭 한계만 시뮬 범위 안으로 좁힌다
            assert I.REAL_JOINT_LIMITS_SIM[n][0] <= I.REAL_JOINT_LIMITS[n][0] <= I.REAL_JOINT_LIMITS[n][1] \
                <= I.REAL_JOINT_LIMITS_SIM[n][1]


def test_real_approximate_geometry_contact_envelope():
    """근사 형상의 간섭 한계까지 비접촉. 실측이 근사 형상의 한계를 넘으면 그 부분은 형상 보정 대상이다."""
    q0 = np.array([-0.75, 1.6, 0.9, 0.0])
    assert RS.adjacent_contacts(q0) == []
    for j, n in enumerate(I.JOINT_NAMES[:3]):
        for side in (0, 1):
            end = I.REAL_JOINT_LIMITS[n][side]
            c = I.REAL_CONTACT_ANGLE_DEG.get(n, (None, None))[side]
            if n in I.REAL_JOINT_LIMITS_MEASURED:
                # 영상으로 확장한 암 범위는 기존 근사 형상의 검증 범위 밖이다(형상은 바꾸지 않는다).
                end = np.clip(end, *I.REAL_JOINT_LIMITS_SIM[n])
                if c is not None:
                    geometry_end = np.radians(c + (-I.REAL_CONTACT_MARGIN_DEG if side else I.REAL_CONTACT_MARGIN_DEG))
                    end = min(end, geometry_end) if side else max(end, geometry_end)
            for a in np.linspace(q0[j], end, 120):
                q = q0.copy(); q[j] = a
                assert RS.adjacent_contacts(q) == [], (n, side, np.degrees(a))
            if c is not None:
                q = q0.copy(); q[j] = np.radians(c + (0.3 if side else -0.3))
                assert RS.adjacent_contacts(q) != [], (n, side)


def test_real_torque_holds_gravity_with_margin():
    """토크 한계 ≥ 2 × 자세 범위 안 최대 중력 토크 (예전 시뮬의 정적 점검과 같은 방식)."""
    from excavator_core import urdf as U
    text = U.build_real_urdf()
    ine = RS.real_inertials()
    lo = np.array([I.REAL_JOINT_LIMITS[n][0] for n in I.JOINT_NAMES[:3]])
    hi = np.array([I.REAL_JOINT_LIMITS[n][1] for n in I.JOINT_NAMES[:3]])
    rng = np.random.default_rng(0)
    worst = np.zeros(3)
    for q3 in rng.uniform(lo, hi, (400, 3)):
        q = np.r_[q3, 0.0]
        com = {k: (lambda R, p: p + R @ ine[k][1])(*U.link_pose(text, q, k)) for k in ("boom", "stick", "bucket")}
        for j, name in enumerate(("boom", "stick", "bucket")):
            _, pj = U.link_pose(text, q, name)
            links = ("boom", "stick", "bucket")[j:]
            tau = sum(ine[k][0] * 9.81 * (com[k][0] - pj[0]) for k in links)   # y 축 둘레, 수평 팔 길이 × 무게
            worst[j] = max(worst[j], abs(tau))
    for j, name in enumerate(("boom", "stick", "bucket")):
        assert I.REAL_JOINT_MAX_TORQUE[name] > 2 * worst[j], (name, worst[j])
