"""Grading, side pressure and transport at measured bucket dimensions."""
import numpy as np
import pytest

from excavator_core import interface as I, real_shape, soil_height as SH

wp = pytest.importorskip("warp")
from soil_grid import kernels as k  # noqa: E402
from soil_grid.coupling import WorksiteContact  # noqa: E402
from soil_grid.solver import SoilBatch, WorksiteSoil, make_site  # noqa: E402

DT = 1 / I.PHYSICS_HZ
DOWN = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])


def _scene(res=.01):
    return WorksiteSoil(make_site("trench", res=res), SH.SoilParams.from_name("default"))


def _pose(pitch, yaw=0.):
    """Rotation and pin offset to place the lowest shell vertex at the origin."""
    a, b = np.radians([pitch, yaw])
    c, s = np.cos(a), np.sin(a)
    u = np.array([np.cos(b), np.sin(b), 0.])
    v = np.array([-u[1], u[0], 0.])
    rot = np.column_stack((u, v, [0., 0., 1.])) @ np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    shell = k.B.poly @ rot[:, [0, 2]].T
    return rot, -shell[shell[:, 2].argmin()], u, v


@pytest.mark.parametrize("depth,loose", [(.003, 0.), (.010, .003), (.010, .02)])
def test_submerged_tooth_pressure_and_first_moment(depth, loose):
    b = _scene()
    p = np.array([.56, 0., k.TIP - depth])
    b.f.loose[:] = loose
    mesh = b.s.faces.numpy().copy()
    b.step(DOWN, p, np.zeros(3), DT)
    faces = b.s.flanks.numpy()[0].copy()
    np.testing.assert_allclose(faces[0], faces[1], atol=1.e-7)
    # With just the teeth wet, the submerged part of each wedge is
    # similar to the original tooth, with area proportional to depth².
    edge, _, other = real_shape.bucket_parts()["teeth"][0][:3]
    a, c = k.TIP - edge[0], k.TIP - other[0]
    factor = .5 * I.REAL_BUCKET_TEETH * abs(edge[2] / a - other[2] / c)
    rho, coh, kp = map(float, b.s.params.numpy()[0, :3])

    def load(h, weight, bond):
        # Triangle centroid under uniform pressure vs linear overburden.
        constant = 2. * coh * np.sqrt(kp) * bond
        linear = rho * k.GRAVITY * kp * weight * h / 3.
        moment = constant * (k.TIP - 2. * h / 3.) + linear * (k.TIP - h / 2.)
        return factor * h * h * np.array([constant + linear, moment])

    expected = load(depth, .60, .15) + load(max(0., depth - loose), .40, .85)
    np.testing.assert_allclose(faces[0, :2], expected, rtol=2.e-5)
    assert faces[0, 3] == pytest.approx(factor * depth ** 2, rel=2.e-5)
    result = b.step(DOWN, p + [0., .001, 0.], (0., .06, 0.), DT)
    assert -expected[0] <= result.side_force[1] < 0.
    assert result.side_point[2] == pytest.approx(p[2] - expected[1] / expected[0], abs=1.e-6)
    np.testing.assert_array_equal(mesh, b.s.faces.numpy())


@pytest.mark.parametrize("sign", [-1., 1.])
def test_slew_into_open_slot_and_contact_unloading(sign):
    b = _scene()
    p = np.array([.56, 0., k.TIP - .07])
    _, y = b.f.centers()
    b.f.h[y * sign < .053] = -.10
    b.step(DOWN, p, np.zeros(3), DT)
    # One intact bank and one open face. The latter exerts no force.
    free = b.step(DOWN, p - [0., sign * .002, 0.], (0., -.12 * sign, 0.), DT)
    assert not free.side_force.any()
    contact = b.step(DOWN, p, (0., .12 * sign, 0.), DT)
    assert contact.side_force[1] * sign < -1.
    strain = b.s.strain.numpy()[0, 1]
    for _ in range(12):
        b.step(DOWN, p, (-.25, 0., 0.), DT)
    assert b.s.strain.numpy()[0, 1] == pytest.approx(strain)
    b.step(DOWN, p - [.006, 0., 0.], (-.25, 0., 0.), DT)
    assert 0. < abs(b.s.strain.numpy()[0, 1]) < abs(strain)
    clear = b.step(DOWN, p + [0., 0., .15], (0., 0., .2), DT)
    assert not clear.side_force.any() and not b.s.strain.numpy().any()
    b.teleport()
    for state in (b.s.flanks, b.s.side_point, b.s.side_force, b.s.sweep, b.s.stroke, b.s.engaged, b.s.drag):
        assert not state.numpy().any()


def test_slew_command_preserves_support_and_tiny_reversals_move_no_dirt():
    b = _scene()
    p = np.array([.58, 0., k.TIP - .075])
    for _ in range(24):
        steady = b.step(DOWN, p, np.zeros(3), DT)
    assert steady.cut_force[2] > 1.
    for j in range(64):
        # Include the small radial component of an FK chord during yaw.
        r = b.step(DOWN, p + [0., .0002 * (j % 2), 0.], (-.0045, .4, 0.), DT)
        assert r.cut_force[2] == pytest.approx(steady.cut_force[2], abs=.01)
        assert r.taken_m3 == r.pushed_m3 == 0.
    assert not b.f.h.any()


@pytest.mark.parametrize("res", [.01, .02])
@pytest.mark.parametrize("depth", [.010, .040])
def test_side_sweep_is_conservative_and_insensitive_to_speed_and_grid_phase(res, depth):
    b = _scene(res)
    _, y = b.f.centers()
    removed = []
    for x, sign, n in [(.561, -1., 20), (.567, 1., 80), (.574, -1., 40)]:
        b.reset()
        b.f.h[np.abs(y) < k.HALF] = -depth - .004
        start = b.f.h.copy()
        initial = b.invariant()
        for step in range(n + 1):
            p = np.array([x, sign * .04 * step / n, k.TIP - depth])
            b.step(DOWN, p, (0., sign * .04 / (n * DT), 0.), DT)
        diff = b.f.h - start
        rise = np.maximum(diff, 0.)
        assert rise[y * sign > k.HALF + .04].sum() > .60 * rise.sum()
        assert b.totals["taken_m3"] == 0.
        assert b.invariant() == pytest.approx(initial, abs=1.e-9)
        removed.append(float(np.maximum(-diff, 0.).sum() * b.f.cell_area))
    assert min(removed) > 1.e-7 and max(removed) < 1.15 * min(removed)


@pytest.mark.parametrize("direction", [-1., 1.])
def test_heel_bears_on_a_narrow_ridge_with_both_cheeks_in_air(direction):
    b = _scene()
    _, y = b.f.centers()
    b.f.h[np.abs(y) > .035] = -.08
    r, offset, _, v = _pose(145.)
    p = offset + [.55, 0., -.014]
    # A narrow ridge under the floor cannot press on either side plate.
    # Sideways motion still shears the patch supporting the loaded heel.
    for _ in range(8):
        rest = b.step(r, p, np.zeros(3), DT)
    assert rest.cut_force[2] > 1. and not rest.side_force.any()
    assert not b.s.flanks.numpy().any()
    shift = direction * .002 * v
    move = b.step(r, p + shift, shift / DT, DT)
    assert not b.s.flanks.numpy().any()
    assert move.side_force @ shift < 0.
    np.testing.assert_allclose(move.side_point[[0, 2]], move.cut_point[[0, 2]], atol=1.e-6)
    # Removing the bearing patch releases its lateral reaction immediately.
    free = b.step(r, p + shift + [0., 0., .025], (0., 0., .2), DT)
    assert not free.side_force.any()
    assert not b.s.strain.numpy()[0, 1]
    assert b.totals["taken_m3"] == 0.


@pytest.mark.parametrize("pitch,yaw,res", [(90., 0., .01), (115., 25., .02), (145., -35., .01), (173., 0., .02)])
@pytest.mark.parametrize("sign", [-1., 1.])
def test_grade_high_spot_into_low_ground_without_loading(pitch, yaw, res, sign):
    b = _scene(res)
    r, pin, u, v = _pose(pitch, yaw)
    x, y = b.f.centers()
    along = (x - .55) * u[0] + y * u[1]
    across = (x - .55) * v[0] + y * v[1]
    layer = .015 * np.exp(-.5 * (along / .036) ** 2) * np.clip((.060 - abs(across)) / .018, 0., 1.)
    b.f.h[:] = b.f.loose[:] = layer
    initial = b.invariant()
    roi = (abs(along) < .13) & (abs(across) < .046)
    # At 5 mm above grade, push or pull across a 15 mm loose mound.
    p = pin + [.55, 0., .005]
    path = np.linspace(-.13, .13, 131)
    for distance in path:
        b.step(r, p + sign * u * distance, sign * u * .12, DT)
    assert b.totals["taken_m3"] == b.totals["cut_bank_m3"] == 0.
    assert b.totals["pushed_m3"] > 40.e-6
    assert b.f.h[roi].std() < .5 * layer[roi].std()
    assert sign * np.sum((b.f.h - layer) * along) > .015 * layer.sum()
    assert b.f.h[abs(across) > .07].sum() < .08 * layer.sum()
    assert b.f.h.min() >= -1.e-7
    assert b.invariant() == pytest.approx(initial, abs=1.e-9)


def test_short_back_and_forth_strokes_then_a_real_scoop():
    b = _scene()
    p = np.array([.56, 0., k.TIP + .005])
    x, y = b.f.centers()
    b.f.h[:] = b.f.loose[:] = .014 * np.maximum(0., 1. - np.hypot(x - .56, y) / .045)
    initial = b.invariant()
    for j in range(6):
        direction = (-1.) ** j
        for i in range(49):
            q = p + [direction * (i - 24) * .001, 0., 0.]
            b.step(DOWN, q, (direction * .06, 0., 0.), DT)
    assert b.load == b.totals["taken_m3"] == b.totals["cut_bank_m3"] == 0.
    assert b.f.h.max() < .008
    assert b.totals["pushed_m3"] > 0.
    # Same tool, no mode change. Immerse the cutting lip and draw in.
    for i in range(1, 36):
        b.step(DOWN, q - [0., 0., .002 * i], (0., 0., -.12), DT)
    for i in range(1, 46):
        b.step(DOWN, q - [.002 * i, 0., .070], (-.12, 0., 0.), DT)
    assert b.load > .0001
    assert b.invariant() == pytest.approx(initial, abs=2.e-9)


@pytest.mark.parametrize("pitch,volume,clearance", [(145., 46.6e-6, .0015), (90., 152.e-6, .005)])
def test_spread_a_small_dump_without_reloading_or_cutting_the_bank(pitch, volume, clearance):
    b = _scene()
    open_r, _, u, v = _pose(44., -48.)
    drop = .452 * u + [0., 0., .335]
    b._load[0] = volume
    initial = b.invariant()
    for _ in range(60):
        b.step(open_r, drop, np.zeros(3), DT)
    assert b.totals["spilled_m3"] == pytest.approx(volume)
    assert b.load + b.airborne + b.settling < 1.e-10
    # Use the actual landing pattern. Keep the same terrain and bucket state.
    x, y = b.f.centers()
    roi = (abs(x * u[0] + y * u[1] - .545) < .095) & (abs(x * v[0] + y * v[1]) < .044)
    start = b.f.h.copy()
    assert start[roi].max() > clearance
    r, pin, _, _ = _pose(pitch, -48.)
    target = pin + .645 * u + [0., 0., clearance]
    prev_tip = drop + open_r @ I.REAL_P_TIP
    for alpha in np.linspace(0., 1., 101)[1:]:
        rot = _pose(44. + (pitch - 44.) * alpha, -48.)[0]
        p = drop + alpha * (target - drop)
        tip = p + rot @ I.REAL_P_TIP
        b.step(rot, p, (tip - prev_tip) / DT, DT)
        prev_tip = tip
    for sign in (-1., 1.):
        for distance in np.linspace(-.1, .1, 101):
            p = pin + (.545 + sign * distance) * u + [0., 0., clearance]
            b.step(r, p, sign * u * .12, DT)
    assert b.f.h[roi].std() < .5 * start[roi].std()
    assert b.totals["pushed_m3"] > .25 * volume
    assert b.load == b.totals["taken_m3"] == b.totals["cut_bank_m3"] == 0.
    assert b.invariant() == pytest.approx(initial, abs=1.e-9)


def test_grading_drag_opposes_the_stroke_and_disappears_at_lift_off():
    b = _scene()
    x, y = b.f.centers()
    b.f.h[:] = b.f.loose[:] = .014 * np.exp(-.5 * ((x - .58) / .036) ** 2) * np.clip((.06 - abs(y)) / .018, 0., 1.)
    r, offset, _, _ = _pose(145.)
    p = offset + [.58, 0., .005]
    forces = []
    for i in range(-49, 1):
        c = b.step(r, p + [.0015 * i, 0., 0.], (.09, 0., 0.), DT)
        forces.append(c.cut_force)
    assert max(b.s.drag.numpy()) > .05
    assert np.min(np.asarray(forces)[:, 0]) < -.05
    assert max(np.linalg.norm(np.diff(forces, axis=0), axis=1)) < .5
    for i in range(1, 21):
        c = b.step(r, p + [.002 * i, 0., .00065 * i], (.12, 0., .039), DT)
        if c.depth_m == 0. and c.pushed_m3 == 0.:
            assert not b.s.drag.numpy().any()
            assert not c.cut_force.any()
    assert c.depth_m == 0. and not b.s.drag.numpy().any()


def test_side_force_is_applied_at_the_same_point_in_host_and_tensor_wrenches():
    b = SoilBatch(1)
    origin = np.array([[2., -2., .5]], dtype="f")
    contact = WorksiteContact(b, wp.array(origin, dtype=wp.vec3, device=b.device))
    tf = np.zeros((1, 5, 7), dtype="f")
    tf[..., :3] = origin[:, None, :] + [0., 0., .5]
    tf[..., -1] = 1.
    tf[0, 4, 3:] = np.array([0., 1., 0., 1.]) / np.sqrt(2.)
    transforms = wp.array(tf, dtype=float, device=b.device)
    host = _scene()
    b.s.load.numpy()[0] = host._load[0] = .00025
    for y in (0., .003):
        transforms.numpy()[0, 4, :3] = origin[0] + [.56, y, k.TIP - .095]
        contact.step(transforms)
        pin = b.pin.numpy()[0]
        reaction = host.step(b.rotation.numpy()[0], pin, np.zeros(3), DT)
    assert np.linalg.norm(reaction.side_force) > 1.
    assert np.linalg.norm(reaction.side_point - reaction.cut_point) > .02
    loads = reaction.wrenches()
    net = sum(force for point, force in loads)
    torque = sum(np.cross(point - pin, force) for point, force in loads)
    np.testing.assert_allclose(contact.forces.numpy()[0, 4], net, atol=1.e-5)
    np.testing.assert_allclose(contact.torques.numpy()[0, 4], torque, atol=2.e-6)


def test_mixed_sweeps_match_cpu_cuda_and_clear_only_reset_rows():
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    batches = [SoilBatch(4, device=d, material=["dry", "moist", "default", "default"]) for d in ("cpu", "cuda:0")]
    r, pin, u, _ = _pose(145., 24.)
    for b in batches:
        cells = b.s.ground.cells.numpy().copy()
        x, y = b.site.field.centers()
        cells[0, ..., 1] = .006
        # A rolled-up heel above loose soil alongside three buried tools.
        cells[3, ..., :2] = (.014 * np.maximum(0., 1. - np.hypot(x - .56, y) / .05))[..., None]
        b.s.ground.cells.assign(cells)
        b.rotation.assign(np.array([DOWN] * 3 + [r], dtype="f"))
        b.intent.assign(np.array([[0., .06, 0.], [0., -.06, 0.], [-.06, .06, 0.], .12 * u], dtype="f"))
        for i in range(32):
            d = i * .001
            points = [[.56, d, k.TIP - .01], [.56, -d, k.TIP - .07], [.56 - d, d, k.TIP - .12],
                      pin + [.56, 0., .005] + (2. * d - .035) * u]
            b.pin.assign(np.asarray(points, dtype="f"))
            b.step()
    cpu, gpu = (b.s for b in batches)
    assert cpu.ledger.numpy()[3, k.PUSHED] > 0. and cpu.ledger.numpy()[3, k.TAKEN] == 0.
    np.testing.assert_allclose(cpu.ground.cells.numpy(), gpu.ground.cells.numpy(), atol=8.e-6, rtol=2.e-5)
    for field in ("flanks", "side_force", "side_point", "strain", "sweep", "stroke", "engaged", "drag", "ledger"):
        np.testing.assert_allclose(getattr(cpu, field).numpy(), getattr(gpu, field).numpy(), atol=2.e-5, rtol=2.e-5)
    for b in batches:
        keep = b.s.side_force.numpy()[1].copy()
        assert keep[1] > 0.
        b.reset([2, 3])
        np.testing.assert_array_equal(b.s.side_force.numpy()[1], keep)
        for field in (b.s.flanks, b.s.side_force, b.s.side_point, b.s.strain, b.s.sweep, b.s.stroke, b.s.engaged, b.s.drag):
            assert not field.numpy()[2:].any()
