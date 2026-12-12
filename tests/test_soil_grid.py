"""Conservation, failure, footprint and reset regressions for the new worksites."""
import numpy as np
import pytest

from excavator_core import interface as I, guidance as G, soil_height as SH

wp = pytest.importorskip("warp")
from soil_grid import kernels as k  # noqa: E402
from soil_grid.solver import make_site, SoilBatch, WorksiteSoil  # noqa: E402

DT = 1 / I.PHYSICS_HZ
OPEN = np.array([-.12, .94, .9, 0.])
DUMP = np.array([-1.044, .916, -.182, np.pi / 4])


def _scene(kind="trench", material="default", res=.01):
    return WorksiteSoil(make_site(kind, res=res), SH.SoilParams.from_name(material))


def _step(b, q=DUMP, v=(0., 0., 0.)):
    return b.step(*G.link_frames(q)["bucket"], v, DT)


def stroke():
    prev = np.array([-.41, .94, .9, 0.])
    for goal, n in ((OPEN, 50), ([-.12, .94, 2.07, 0.], 65),
                    ([-.54, .94, 2.07, 0.], 67), ([-.54, .94, 2.07, .785], 64),
                    ([-.54, .94, -.18, .785], 126)):
        for q in np.linspace(prev, goal, n, endpoint=False):
            yield q
        prev = np.asarray(goal)


@pytest.mark.parametrize("kind", ["trench", "cut"])
def test_site_unblocked_under_real_tracks(kind):
    a = SH.make_site(kind)
    b = make_site(kind)
    x, y = b.field.centers()
    assert np.array_equal(a.h0, b.h0)
    assert b.pad is None
    assert b.field.floor[(np.abs(x) < .18) & (np.abs(y) < .13)].max() == b.rigid_floor_z
    assert np.array_equal(a.blocked, b.blocked)
    assert a.box.capacity == b.box.capacity
    assert a.target == b.target


def test_stalled_tool_neither_excavates_nor_dumps_into_its_own_cavity():
    b = _scene()
    b._load[0] = b.b.capacity
    initial = b.invariant()
    for _ in range(20):
        contact = _step(b, OPEN, (-.15, 0., -.1))
        assert contact.spilled_m3 == contact.taken_m3 == contact.pushed_m3 == 0.
    assert not b.f.h.any()
    assert b.load == pytest.approx(b.b.capacity)
    assert b.invariant() == pytest.approx(initial, abs=1e-10)
    assert not b.packets.any()


@pytest.mark.parametrize("res", [.01, .02])
def test_stroke_cut_lift_swing_dump_cannot_create_soil(res):
    b = _scene(res=res)
    initial = b.invariant()
    peak, touch, air = 0., 0., 0.
    old = None
    for q in stroke():
        r, p = G.link_frames(q)["bucket"]
        tip = p + r[:, 0] * I.REAL_TIP_LEN_M
        v = (tip - old) / DT if old is not None else np.zeros(3)
        old = tip
        contact = b.step(r, p, v, DT)
        peak = max(peak, b.load)
        air = max(air, b.airborne)
        touch = max(touch, np.linalg.norm(contact.cut_force))
        assert np.isfinite(contact.cut_force).all()
        assert b.load <= b.heaped_capacity + 1.e-8
    assert b.f.h.min() < -.04
    assert peak > .0004 and air > .00001
    assert 1. < touch < 250.
    assert b.totals["cut_bank_m3"] > 0.
    assert b.totals["pushed_m3"] > 0.
    assert b.invariant() == pytest.approx(initial, abs=3e-8)
    assert np.all(b.f.h >= b.f.floor - 1e-6)
    assert np.all(b.f.loose >= 0.)
    assert np.all(b.f.loose <= b.f.h - b.f.floor + 1.e-6)


def test_hit_cannot_teleport_to_bed_and_swap_conserves():
    b = _scene()
    b._load[0] = b.b.capacity
    initial = b.invariant()
    _step(b)
    assert b.airborne > 0 and b.site.box.volume() == pytest.approx(0., abs=1.e-9)
    for _ in range(85):
        c = _step(b)
        assert np.linalg.norm(c.cut_force) < .001
    assert b.airborne == pytest.approx(0.)
    assert b.settling == pytest.approx(0.)
    assert b.site.box.volume() == pytest.approx(b.b.capacity, abs=2.e-8)
    assert b.site.box.swap() == pytest.approx(b.b.capacity, abs=2.e-8)
    assert b.invariant() == pytest.approx(initial, abs=2.e-8)
    assert b.site.box.trucks == 1
    b.reset()
    assert b.site.box.trucks == 0 and b.invariant() == pytest.approx(0., abs=1.e-9)


def test_spill_beyond_boundary_is_accounted_for():
    b = _scene()
    b._load[0] = .001
    r, p = G.link_frames(DUMP)["bucket"]
    for _ in range(70):
        b.step(r, p + np.array([2., 0., 0.]), np.zeros(3), DT)
    assert b.totals["outside_m3"] == pytest.approx(.001, abs=1.e-8)
    assert b.invariant() == pytest.approx(.001, abs=1.e-8)


def test_simultaneous_landings_queue_excess_and_respect_the_impact_limit():
    b = _scene()
    b.packets[:] = [.5, .0, .001, .0012 / len(b.packets)]
    initial = b.invariant()
    _step(b)
    assert b.settling > .0005
    assert b.airborne == 0.
    assert b.f.h.max() <= I.REAL_SOIL_SPILL_MAX_RISE_M + 1.e-6
    assert b.invariant() == pytest.approx(initial, abs=1.e-8)
    for _ in range(80):
        _step(b)
    assert b.settling < 1.e-8
    assert b.invariant() == pytest.approx(initial, abs=1.e-8)


def test_overflow_reaches_ground_without_changing_inventory():
    b = _scene()
    box = b.site.box
    b.bed[..., 0] = box.rim("back") + .03
    b.bed[..., 1] = b.bed[..., 0] - box.floor_z
    b.s.truck.bed.next_active.fill_(3)
    initial = b.invariant()
    for _ in range(45):
        _step(b)
    assert b.site.box.overflow_m3 > 1.e-5 and b.f.h.max() > .001
    assert b.invariant() == pytest.approx(initial, abs=5.e-8)


def test_loose_repose_intact_cohesion_and_reset_isolation():
    batch = SoilBatch(3, material=["dry", "moist", "moist"])
    s = batch.s
    cells = s.ground.cells.numpy()
    cells[:, 60:72, 60:72, 0] = .09
    cells[2, 60:72, 60:72, 1] = .09
    s.ground.next_active.fill_(3)
    batch.pin.numpy()[:, 2] = .5
    batch.rotation.numpy()[:] = np.eye(3)
    for _ in range(36):
        batch.step()
    assert cells[0, 59, 66, 0] > .01
    assert cells[1, 59, 66, 0] == 0.
    assert cells[2, 59, 66, 0] > .01
    assert s.ledger.numpy()[0, k.SWELL] > 0.
    assert s.ledger.numpy()[2, k.SWELL] < 1.e-9
    before = cells.copy()
    batch.reset([0, 2], material="default")
    assert not cells[[0, 2], ..., 0].any()
    np.testing.assert_array_equal(before[1], cells[1])
    assert s.age.numpy().tolist() == [0, 36, 0]
    for ids in ([0, 0], [-1], [3], [.5]):
        with pytest.raises(ValueError):
            batch.reset(ids)


def test_early_truck_swap_ships_queued_landing_but_keeps_airborne_material():
    b = _scene()
    box = b.site.box
    x, y = box.center
    b.packets[:80] = [x, y, box.floor_z + .002, .001 / 80]
    b.packets[80] = [x, y, .5, .00002]
    initial = b.invariant()
    _step(b)
    assert b.settling > .0001 and b.airborne > 0.
    assert b.swap_truck() == pytest.approx(.001, abs=1.e-8)
    assert box.trucks == 1 and b.settling == 0.
    assert b.swap_truck() == 0.
    for _ in range(60):
        _step(b)
    assert box.volume() == pytest.approx(.00002, abs=1.e-8)
    assert b.invariant() == pytest.approx(initial, abs=1.e-8)


def test_front_canopy_redirects_stream_without_suspending_it():
    b = _scene()
    box = b.site.box
    x, y = box.to_world(box.x[1] + box.wall + box.canopy / 2, 0.)
    b.packets[0] = [x, y, box.rim("front") + .002, .000005]
    for _ in range(6):
        _step(b)
    assert b.airborne > .000004
    assert b.packets[0, 2] > box.rim("back")
    for _ in range(40):
        _step(b)
    assert b.airborne == pytest.approx(0.)
    assert box.volume() == pytest.approx(0., abs=1.e-9)
    assert b.invariant() == pytest.approx(.000005, abs=1.e-9)


def test_partial_cut_tracks_solid_mass_through_previously_loosened_soil():
    b = _scene()
    b.f.h[110:190, 70:130] = .012
    b.f.loose[110:190, 70:130] = .012
    b._load[0] = b.heaped_capacity
    def mass():
        bank = (b.f.h.astype("d") - b.f.loose).sum() * b.f.cell_area
        loose = b.f.loose.sum(dtype="d") * b.f.cell_area + b.load + b.airborne + b.settling
        return bank * b.p.density + (loose + b.site.box.volume()) * b.p.loose_density

    initial = mass()
    r, p = G.link_frames(OPEN)["bucket"]
    for z in np.arange(.18, -.05, -.02):
        b.step(r, p + np.array([0., 0., z]), (0., 0., -.42), DT)
    assert b.totals["cut_bank_m3"] > 0. and b.totals["cut_loose_m3"] > 0.
    assert mass() == pytest.approx(initial, abs=1.e-5)


def test_last_thin_landing_refreshes_rendered_surface_and_bed():
    b = _scene()
    for g in (b.s.ground, b.s.truck.bed):
        g.deposit.numpy()[0, 6, 6] = .0008
        g.next_active.fill_(3)
    initial = b.invariant()
    before = b.f.version, b.site.box.field.version
    _step(b)
    assert b.settling == 0.
    assert b.f.version == before[0] + 1
    assert b.site.box.field.version == before[1] + 1
    assert b.invariant() == pytest.approx(initial, abs=1.e-9)
    _step(b)
    assert (b.f.version, b.site.box.field.version) == (before[0] + 1, before[1] + 1)


def _track_scene(height, roll=0.):
    """Set the measured links at a known angle and keep the bucket clear."""
    from soil_grid.tracks import TrackContact
    b = _scene()
    tracks = TrackContact(b.batch)
    c, s = np.cos(roll), np.sin(roll)
    R = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    p = np.array([0., 0., height])
    poses = {key: (R @ r, p + R @ x) for key, (r, x) in G.link_frames(DUMP).items()}
    tracks.update((p, R), poses, np.zeros(6), np.zeros(2))
    return b, tracks


@pytest.mark.parametrize("belts, sign", [([.15, -.15], -1), ([-.15, .15], 1)])
def test_split_drive_opposes_about_the_vertical_axis_and_unloads_in_air(belts, sign):
    soil, tracks = _track_scene(-.0013)
    tracks.host[4][:] = belts
    initial = soil.invariant()
    for _ in range(10):
        _step(soil)
    assert min(tracks.host[7]) > 0.
    assert sign * tracks.host[6][2] > .1
    assert soil.f.imprint.max() > 0.
    assert soil.invariant() == pytest.approx(initial, abs=1.e-8)
    tracks.host[0][:, 2] += .1
    _step(soil)
    assert not tracks.host[7].any() and not tracks.host[5].any()
    assert not tracks.tr.shear.numpy().any()


def test_shoe_edge_bridges_cut_and_belly_can_rest_on_berm():
    soil, tracks = _track_scene(-.002)
    edge = .5 * (I.REAL_TRACK_GAUGE_M + I.REAL_TRACK_SHOE_WIDTH_M)
    soil.f.h[:, soil.f.ys() < edge - .004] = -.07
    _step(soil)
    left, right = tracks.host[7]
    assert left > 1. and right == 0.
    # A narrow ridge between the belts supports the underside of the
    # original chassis without supplying any track propulsion.
    soil, tracks = _track_scene(.008)
    soil.f.h[:, abs(soil.f.ys()) < .035] = I.REAL_CARBODY_BOX[2][0] + .012
    _step(soil)
    assert not tracks.host[7].any() and tracks.host[5][2] > 1.
    assert not tracks.tr.upper_force.numpy().any()


def test_passive_side_contact_uses_original_upper_body_and_resets():
    def resting_forces(belts):
        soil, tracks = _track_scene(I.REAL_UPPER_HALF_WIDTH_M - .004, np.pi / 2)
        tracks.host[4][:] = belts
        _step(soil)
        force = tracks.tr.upper_force.numpy().copy()
        assert force[0, 2] > 0. and tracks.tr.upper_torque.numpy().any()
        base = tracks.tr.reaction.numpy().copy()
        soil.teleport()
        assert not tracks.tr.upper_force.numpy().any()
        assert not tracks.tr.passive.numpy().any()
        return np.vstack((force, base))

    np.testing.assert_allclose(resting_forces([0., 0.]), resting_forces([.2, -.2]), atol=.001)


@pytest.mark.parametrize("res", [.01, .02])
def test_active_slopes_match_on_cpu_and_cuda(res):
    # A whole disturbed surface, a single partial tile at the far edge,
    # and one untouched surface share the same kernel call.
    cpu = SoilBatch(3, res=res)
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    gpu = SoilBatch(3, device="cuda:0", res=res)
    noise = np.random.default_rng(84).uniform(0., .052, cpu.site.field.shape).astype("f")
    for b in (cpu, gpu):
        g = b.s.ground
        active = np.zeros(g.active.shape, "i")
        active[0] = 3
        active[1, -1, -1] = 3
        g.active.assign(active)
        field = g.cells.numpy().copy()
        field[0, ..., :2] += noise[..., None]
        field[1, -1, -1, :2] += .06
        g.cells.assign(field)
        incoming = np.zeros(g.deposit.shape, "f")
        incoming[0, ::11, ::7] = .005
        incoming[1, -1, -1] = .021
        g.deposit.assign(incoming)
        b.pin.fill_(wp.vec3(0., 0., 1.))
        b.rotation.assign(np.tile(np.eye(3, dtype="f"), (3, 1, 1)))
        for _ in range(10):
            b.step()
    actual = gpu.s.ground.cells.numpy()
    np.testing.assert_allclose(actual, cpu.s.ground.cells.numpy(), atol=4.e-6, rtol=2.e-5)
    np.testing.assert_array_equal(actual[2, ..., 0], gpu.initial.numpy())
    assert 0. < actual[1, -1, -1, 0] < .081
