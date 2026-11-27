"""작업 모니터(머신 가이던스) core — excavator_core.guidance. Isaac 없이."""
import struct
import zlib

import numpy as np
import pytest

from excavator_core import guidance as G
from excavator_core import interface as I
from excavator_core import kinematics as K
from excavator_core import soil_height as SH

Q_DIG = np.array([0.0, 1.57, 0.0, 0.0])          # 붐 수평 · 암 연직 · 버킷 일직선 → 날끝 (0.54, 0, −0.23)


def _reading_at(mon, q, tip_z):
    """날끝 높이가 tip_z 가 되게 기계를 위아래로 옮긴 읽기."""
    z0 = K.forward(q, K.geom_real())[0][2]
    base = np.array([0.0, 0.0, tip_z - z0])
    return mon.read(base, np.eye(3), G.link_frames(q, K.geom_real(base)))


def test_design_surface_per_site():
    tr = SH.make_site("trench")
    d = G.design_surface(tr)
    (xa, xb), (ya, yb), depth = tr.target
    X, Y = tr.field.centers()
    inside = (X >= xa) & (X < xb) & (Y >= ya) & (Y < yb)
    assert inside.sum() > 100
    assert np.all(d[inside] == -depth) and np.all(d[~inside] == 0.0)
    assert np.all(G.design_surface(SH.make_site("cut")) == 0.0)        # 절토 = 원지반 z 0
    assert G.design_surface(None) is None


def test_link_frames_match_fk_and_tip():
    for q in (Q_DIG, [-0.75, 1.6, 0.9, 0.0], [0.3, 1.2, 0.4, 0.7]):
        g = K.geom_real([0.1, -0.2, 0.05])
        links = G.link_frames(q, g)
        r = G.GuidanceMonitor(None).read(g.base_xyz, np.eye(3), links)
        assert np.allclose(r.tip, K.forward(q, g)[0], atol=1e-12)
        assert np.allclose(links["stick"][1], K.arm_joint_positions(q, g)[2], atol=1e-12)


def test_grade_reading_against_trench_target():
    mon = G.GuidanceMonitor(SH.make_site("trench"))
    D = I.REAL_TRENCH_SITE["target_depth"]
    r = _reading_at(mon, Q_DIG, -D + 0.05)             # 날끝 (0.54, 0) = 목표 범위 안, 목표면 −target_depth
    assert r.has_design and r.design_z == pytest.approx(-D)
    assert r.to_ref == pytest.approx(0.05)
    assert r.ground_z == pytest.approx(0.0)             # 아직 안 판 흙
    assert r.to_ground == pytest.approx(-D + 0.05)
    assert np.allclose(r.edge_ref, 0.05)                # 날 좌우 끝도 같은 높이
    assert np.allclose(r.target_offset, 0.0)
    assert mon.headline(r)[2] == G.ABOVE and "목표면 위 5.0 cm" in mon.headline(r)[0]


@pytest.mark.parametrize("d, idx, state", [(0.08, 0, "above"), (0.04, 1, "above"), (0.02, 2, "above"),
                                          (0.005, 3, "on"), (-0.005, 3, "on"), (-0.02, 4, "below"),
                                          (-0.04, 5, "below"), (-0.08, 6, "below")])
def test_light_bar_cells(d, idx, state):
    mon = G.GuidanceMonitor(SH.make_site("trench"))
    r = _reading_at(mon, Q_DIG, -I.REAL_TRENCH_SITE["target_depth"] + d)
    assert r.bar_index() == idx and r.state() == state
    bar = mon.render_bar(r, 200)
    lit = [bar[int(round(4 + k * ((200 - 4 * 8) / 7 + 4) + 3)), 15, :3] for k in range(G.BAR_CELLS)]
    bright = [int(np.max(c)) for c in lit]
    assert int(np.argmax(bright)) == idx                 # 켜진 칸만 밝다


def test_swing_heading_edges_and_target_offset():
    site = SH.make_site("trench")
    mon = G.GuidanceMonitor(site)
    q = np.array([0.0, 1.57, 0.0, 0.5])                 # 왼쪽으로 0.5 rad 선회
    r = _reading_at(mon, q, -0.1)
    assert r.swing_deg == pytest.approx(np.degrees(0.5), abs=1e-6)
    assert np.allclose(r.heading[:2], [np.cos(0.5), np.sin(0.5)], atol=1e-9)
    w = r.edge[0] - r.edge[1]
    assert np.linalg.norm(w) == pytest.approx(I.REAL_BUCKET_WIDTH_M)
    assert abs(w @ r.heading) < 1e-9 and w[:2] @ r.across[:2] > 0      # edge[0] = 왼쪽 끝
    assert r.reach_m == pytest.approx(np.hypot(*(r.tip[:2] - r.axis[:2])))
    fw, lf = r.target_offset                            # 목표 범위(|y| ≤ 0.08)는 날끝 오른쪽
    (_, _), (ya, yb), _ = site.target
    assert r.tip[1] > yb and lf < 0 and lf == pytest.approx(yb - r.tip[1])
    assert "오른쪽" in mon.details(r)


def test_bucket_angle_sign():
    mon = G.GuidanceMonitor(None)
    a = [mon.read(np.zeros(3), np.eye(3), G.link_frames([0.0, 1.57, k, 0.0])).bucket_angle_deg
         for k in (-0.5, 0.0, 0.5, 1.0, 1.5)]
    assert a[0] > 0 > a[-1]                              # 펴면 날끝이 아래, 말면 위
    assert np.all(np.diff(a) < 0)


def test_no_design_uses_soil_reference():
    mon = G.GuidanceMonitor(None)                        # 흙 없음 = 평지 z 0
    r = _reading_at(mon, Q_DIG, 0.03)
    assert not r.has_design and r.to_ref == pytest.approx(0.03) and r.target_offset is None
    assert "흙 위 3.0 cm" in mon.headline(r)[0]
    hm = SH.Site("heightmap", SH.HeightField.flat(z=0.05, floor=-0.1), rigid_floor_z=-0.1)
    mon = G.GuidanceMonitor(hm)
    r = _reading_at(mon, Q_DIG, 0.04)
    assert not r.has_design and r.to_ref == pytest.approx(-0.01) and r.state() == "on"


def _tip_pixel(view, r):
    k = view["px_per_m"]
    s = (r.tip - r.axis)[:2] @ r.heading[:2]
    return int((view["z"][1] - r.tip[2]) * k), int((s - view["s"][0]) * k)


def test_render_profile_shows_design_soil_and_tip():
    site = SH.make_site("trench")
    mon = G.GuidanceMonitor(site)
    r = _reading_at(mon, Q_DIG, -0.10)
    imgs = mon.render(r)
    sz = G.image_sizes()
    for k, img in imgs.items():
        assert img.dtype == np.uint8 and img.shape == (sz[k][1], sz[k][0], 4)
    prof = mon.render_profile(r)
    view = I.REAL_GUIDE_PROFILE_VIEW
    row, col = _tip_pixel(view, r)
    assert tuple(prof[row, col, :3]) == G.TIP
    rgb = prof[..., :3].reshape(-1, 3)
    has = lambda c: bool(np.all(rgb == np.array(c, np.uint8), axis=1).any())   # noqa: E731
    assert has(G.DESIGN) and has(G.CUT)                  # 목표면 선 · 목표 범위 안 아직 안 판 흙
    assert not has(G.OVER)                               # 과굴착 없음
    m = site._mask(*site.target[:2])
    site.field.h[m] = -site.target[2]                   # 목표대로 다 팠다
    rgb = mon.render_profile(r)[..., :3].reshape(-1, 3)
    assert not np.all(rgb == np.array(G.CUT, np.uint8), axis=1).any()
    site.field.h[m] = site.field.floor[m]               # 바닥(20 cm)까지 = 목표보다 깊다 → 과굴착 파랑
    prof = mon.render_profile(r)[..., :3].reshape(-1, 3).astype(int)
    assert ((prof[:, 2] - prof[:, 0]) > 80).sum() > 500


def test_render_plan_cut_fill_colors():
    site = SH.make_site("cut")
    mon = G.GuidanceMonitor(site)
    r = _reading_at(mon, Q_DIG, 0.1)

    def count(plan):
        p = plan.astype(int)
        red = (p[..., 0] - p[..., 1] > 70) & (p[..., 0] - p[..., 2] > 80)   # 깎을 곳 (노란 기계 그림은 R−G 가 작다)
        blue = p[..., 2] - p[..., 0] > 80
        return int(red.sum()), int(blue.sum())
    red, blue = count(mon.render_plan(r))
    assert red > 1000 and blue == 0                     # 더미 = 더 팔 곳 (빨강, 11-23 원뿔 7 L 에서 1641 px)
    site.field.h[:] = 0.0                               # 다 걷어냈다
    red, blue = count(mon.render_plan(r))
    assert red < 150 and blue == 0                      # 남은 빨강 = 날끝 점·버킷 날 표시(목표면 위라 빨강)
    site.field.h[:] = -0.05                             # 원지반보다 깊게(가정) → 파랑
    red, blue = count(mon.render_plan(r))
    assert blue > 5000


def test_sheet_and_png_roundtrip():
    mon = G.GuidanceMonitor(SH.make_site("trench"))
    img = mon.sheet(mon.render(_reading_at(mon, Q_DIG, -0.1)))
    png = G.png_bytes(img)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", png[16:24])
    assert (h, w) == img.shape[:2]
    i = png.index(b"IDAT")
    n = struct.unpack(">I", png[i - 4:i])[0]
    raw = zlib.decompress(png[i + 4:i + 4 + n])
    rows = np.frombuffer(raw, np.uint8).reshape(h, 1 + w * 4)
    assert np.all(rows[:, 0] == 0) and np.array_equal(rows[:, 1:].reshape(h, w, 4), img)


def test_over_dump_box_compares_bucket_bottom_with_rim():
    site = SH.make_site("trench")
    mon = G.GuidanceMonitor(site)
    b = site.box
    high = mon.read(np.zeros(3), np.eye(3), G.link_frames([-0.85, 1.1, -0.3, np.radians(45)]))
    assert high.over_box and high.ref_z == b.rim_z and high.state() == "clear"
    low_pt = G._xz_to_world(*high.links["bucket"], mon.bucket_poly)[:, 2].min()
    assert high.to_ref == pytest.approx(low_pt - b.rim_z)              # 버킷 최저점 − 벽 위끝
    assert high.bar_index() == len(I.REAL_GUIDE_BAR_STEPS_M) and "쏟기" in mon.headline(high)[1]
    low = mon.read(np.zeros(3), np.eye(3), G.link_frames([-0.2, 1.6, 0.9, np.radians(45)]))
    assert low.over_box and low.state() == "low" and low.to_ref < 0 and mon.headline(low)[2] == G.ABOVE
    assert not _reading_at(mon, Q_DIG, -0.05).over_box                 # 터파기 쪽은 목표면 비교 그대로
    b.deposit(*b.center, 2e-3)
    assert "덤프 상자" in mon.details(high)
