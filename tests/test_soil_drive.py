"""Controls and contact reporting without an Isaac installation."""
import numpy as np
import pytest

from excavator_core import interface as I, real_shape as RS
from excavator_core.base_state import track_state
from excavator_core.travel import TrackDrive
from sim_isaac.teleop_real import Keys, SHARED_KEYS, track_keys


@pytest.mark.parametrize("combo, expected", [
    ("W", (1, 0)), ("S", (-1, 0)), ("I", (0, 1)), ("K", (0, -1)),
    ("WI", (1, 1)), ("SK", (-1, -1)), ("WK", (1, -1)), ("SI", (-1, 1)),
    ("WSI", (0, 1)), ("WIK", (1, 0)), ("AD", (0, 0)),
])
def test_independent_tread_controls(combo, expected):
    assert track_keys(set(combo).__contains__) == expected


def test_track_ramp_signs_and_stop():
    dt = 1. / I.PHYSICS_HZ
    b = TrackDrive()
    low, high = I.REAL_TRAVEL_SPEED_MPS
    for _ in range(60):
        b.step_tracks(1., 0., False, dt)
    np.testing.assert_allclose(b.v, [low, 0.])
    assert b.body_twist()[1] < 0.
    for _ in range(60):
        old = b.v.copy()
        speed = b.step_tracks(-1., 1., True, dt)
        assert np.max(np.abs(speed - old)) <= high / I.REAL_TRAVEL_RAMP_S * dt + 1.e-10
    np.testing.assert_allclose(b.v, [-high, high])
    assert b.body_twist()[0] == 0. and b.body_twist()[1] > 0.
    for _ in range(60):
        b.step_tracks(0., 0., False, dt)
    assert not b.moving
    b.step_tracks(1., .6, False, dt)
    distance = b.odometer_m
    b.reset()
    assert not b.moving
    assert b.odometer_m == distance  # the existing trip counter spans pose resets


def test_scripted_tab_with_direction_only_fires_once():
    pending = []
    keys = Keys("TAB+W:0.1,W:0.2,NONE:0.1,W+I:0.2,TAB:0.1", pending, True)
    for t in (0., .04, .18):
        keys.poll_commands(t)
    assert pending == ["TAB"]
    latched = {k for k in SHARED_KEYS if keys.down(k, .0)}
    assert latched == {"W"}
    assert track_keys(lambda k: keys.down(k, .18) and k not in latched) == (0., 0.)
    assert track_keys(lambda k: keys.down(k, .5)) == (1., 1.)
    keys.poll_commands(.64)
    assert pending == ["TAB", "TAB"]


def test_clearance_uses_the_soil_under_each_corner():
    c = RS.track_contact_points()
    p = np.array([.0, .0, .08])
    support = p[2] + c[:, 2]
    flat = track_state(p, np.eye(3), c, support)
    assert flat.lifted == ()
    support[:2] -= .02
    st = track_state(p, np.eye(3), c, support)
    assert st.side == "앞"
    np.testing.assert_allclose(st.clearance_m, [.02, .02, 0., 0.])


def test_render_samples_follow_inclines_and_truck_edges():
    from excavator_core.soil_height import make_site
    from sim_isaac.soil_render import _HeightSamples

    site = make_site("cut")
    for f in (site.field, site.box.field):
        x, y = f.centers()
        h = .3 * x - .48 * y + .2
        u = np.array([x.min() - f.res, x.min() + .0315, x.max()])
        v = np.array([y.max(), y.min() + .0125, y.min() - f.res])
        clamp = .3 * u.clip(x.min(), x.max()) - .48 * v.clip(y.min(), y.max()) + .2
        np.testing.assert_allclose(_HeightSamples(f, u, v).read(h), clamp, atol=1.e-7)


def test_lift_display_reads_edges_of_the_real_shoe_and_level_apron():
    from excavator_core.guidance import GuidanceMonitor
    from excavator_core.soil_height import make_site
    from sim_isaac.teleop_real import shoe_support

    guide = GuidanceMonitor(make_site("trench"))
    corner = RS.track_contact_points()
    f = guide.f
    f.h[:] = -.08
    f.h[:, f.ys() > .111] = 0.
    # Same edge case as the contact kernel. The left shoe overlaps a lip.
    h = shoe_support(guide, np.zeros(3), np.eye(3), corner)
    np.testing.assert_allclose(h, [0., -.08, 0., -.08], atol=1.e-6)
    h = shoe_support(guide, np.array([2., 0., 0.]), np.eye(3), corner)
    np.testing.assert_array_equal(h, 0.)
    # Roll on flat ground. A centre-line height alone misses the lower edge.
    f.h.fill(0.)
    c, s = np.cos(.12), np.sin(.12)
    roll = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    np.testing.assert_allclose(shoe_support(guide, np.zeros(3), roll, corner), .5 * s * I.REAL_TRACK_SHOE_WIDTH_M)


def test_surface_normals_match_terrain_slopes():
    from sim_isaac.soil_height_scene import _surface_normals
    rng = np.random.default_rng(277)
    for dtype in (np.float32, np.float64):
        h = rng.normal(0., .005, (12, 27)).astype(dtype)
        x, y = np.gradient(h, .01)
        expected = np.stack([-x, -y, np.ones_like(h)], -1).reshape(-1, 3)
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(_surface_normals(h, .01), expected, atol=2.e-7)


def test_guidance_outline_uses_one_coverage_mask_across_clipped_segments():
    from excavator_core.guidance import Raster
    canvas = Raster((0., 1.2), (-.5, .5), 80)
    points = np.array([[-2., -.3], [-1., 0.], [.48, .28], [.5, -.12],
                       [.5, -.12], [1.25, .51], [3., .3], [3., -.9]])
    initial = canvas.img.copy()
    width = 3.5
    canvas.polyline(points, [4, 40, 84], width=width, alpha=.5, closed=True)
    # Reference point-to-segment distances over the whole canvas.
    y, x = np.indices((canvas.h, canvas.w), dtype=float) + .5
    covered = np.zeros_like(x, bool)
    p = canvas.px(points)
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        d = b - a
        t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1]) / max(d @ d, 1.e-9), 0., 1.)
        covered |= np.hypot(x - (a[0] + t*d[0]), y - (a[1] + t*d[1])) <= .5 * width
    initial[covered, :3] = np.rint((initial[covered, :3] + np.array([4., 40., 84.])) / 2)
    np.testing.assert_array_equal(canvas.img, initial)


def test_visual_bar_basis_keeps_its_pin_and_side_axes():
    from excavator_core.mass_props import quat_to_matrix
    from sim_isaac.real_visuals import _segment_quat
    rng = np.random.default_rng(43)
    for _ in range(30):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        side = rng.normal(size=3)
        x = np.cross(side, direction)
        x /= np.linalg.norm(x)
        ref = np.stack([x, np.cross(direction, x), direction], axis=1)
        np.testing.assert_allclose(quat_to_matrix(_segment_quat(direction, side)), ref, atol=1.e-12)
