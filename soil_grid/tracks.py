"""Distributed track contact on the *current* height field, in SI units.

Only reads the five original link poses, inertias and velocities. The returned
ground reactions act at the base and, on contact, the upper structure. PhysX still integrates the unmodified URDF.
There are no added pads, artificial joints, pose overrides or velocity writes.
"""
import numpy as np
import warp as wp

from excavator_core import interface as I, real_shape as RS
from .kernels import FREE, GRAVITY, RUT, SWELL, Grid, Soil, at, height, inside, wake

wp.set_module_options({"enable_backward": False})
CX = float(I.REAL_TRACK_CENTER_X_M)
HALF_LENGTH = float((I.REAL_TRACK_LENGTH_M - I.REAL_TRACK_HEIGHT_M) / 2)
HALF_WIDTH = float(I.REAL_TRACK_SHOE_WIDTH_M / 2)
HALF_GAUGE = float(I.REAL_TRACK_GAUGE_M / 2)
RADIUS = float(I.REAL_TRACK_HEIGHT_M / 2)
MASS = float(I.REAL_TOTAL_MASS_KG)
MU = float(I.BASE_PAD_FRICTION)
# [SIM] Quadrature along the footprint and around the rounded ends.
STRAIGHT = 9
COUNT = 2 * (STRAIGHT + 4)
N = 2 * COUNT
QUADRANTS = 4
HULL = QUADRANTS * 2
# [SIM] Total stiffness & damping of the supporting soil under both belts.
# The implicit contact update is stable at the original 60 Hz physics step.
SUPPORT = 155000.
DAMPING = 2250.

# Approximate shear displacement at peak tractive effort, based on
# the scaled grouser height at the nominal pressure under a level track.
# The original friction coefficient still limits every contact.
GROUSER = float(I.REAL_DESIGN["grouser"])
SHOE_LOAD = MASS * GRAVITY / (4. * STRAIGHT)
SHEAR_K = MU * SHOE_LOAD / (1.20 * GROUSER)
SIDE_K = .64 * SHEAR_K
SHEAR_DAMPING = 40.
SIDE_DAMPING = 29.


def _samples():
    x = np.linspace(-HALF_LENGTH, HALF_LENGTH, STRAIGHT)
    a = np.radians([21., 48.])
    # Store both sides separately. The solver alternates left/right.
    samples = []
    for sign in (1, -1):
        for xx, zz in ([(u, 0.) for u in x] +
                       [(end * (HALF_LENGTH + RADIUS * np.sin(t)), RADIUS * (1. - np.cos(t)))
                        for t in a for end in (1, -1)]):
            for dy in (-.64, .64):
                samples.append([CX + xx, sign * (HALF_GAUGE + dy * HALF_WIDTH), zz])
    return np.asarray(samples, np.float32)


def _hull_samples():
    """Passive contact patches from the measured collision meshes in link axes."""
    meshes = RS.real_link_meshes()
    groups = []
    for name in ("base_link", "cab"):
        v = np.unique(meshes[name][0], axis=0)
        if name == "base_link":
            # The tread and rounded toe below this are already in _samples.
            v = v[v[:, 2] >= RADIUS * .5]
            # Sample the underside between the two tracks too. A narrow
            # ridge can touch the belly and lift the machine off both belts.
            x, y, z = I.REAL_CARBODY_BOX
            xx, yy = np.meshgrid(np.linspace(*x, 6), np.linspace(*y, 6))
            v = np.vstack((v, np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, z[0])))))
        for front in (True, False):
            for left in (True, False):
                groups.append(v[((v[:, 0] >= 0) == front) & ((v[:, 1] >= 0) == left)])
    width = max(map(len, groups))
    return np.stack([np.pad(v, ((0, width - len(v)), (0, 0)), mode="edge") for v in groups]).astype("f")


@wp.struct
class Tracks:
    # World-space inputs. v is at the base link centre of mass (PhysX).
    p: wp.array2d(dtype=wp.vec3)
    R: wp.array2d(dtype=wp.mat33)
    v: wp.array(dtype=wp.vec3)
    omega: wp.array(dtype=wp.vec3)
    belt: wp.array(dtype=wp.vec2)
    inertia: wp.array(dtype=wp.mat33)
    mass: wp.array(dtype=float)
    com: wp.array(dtype=wp.vec3)
    sample: wp.array(dtype=wp.vec3)
    offset: wp.array2d(dtype=wp.vec3)
    # Contact data and outputs.
    contact: wp.array2d(dtype=wp.vec4)
    impulse: wp.array2d(dtype=wp.vec3)
    shear: wp.array2d(dtype=wp.vec2)
    reaction: wp.array(dtype=wp.vec3)
    torque: wp.array(dtype=wp.vec3)
    support: wp.array(dtype=wp.vec2)
    hull: wp.array2d(dtype=wp.vec3)
    patch: wp.array2d(dtype=wp.vec4)
    normal: wp.array2d(dtype=wp.vec3)
    passive: wp.array2d(dtype=wp.vec3)
    cab_dir: wp.array(dtype=wp.vec3)
    upper_force: wp.array(dtype=wp.vec3)
    upper_torque: wp.array(dtype=wp.vec3)


@wp.kernel
def reset_contact(tr: Tracks, ids: wp.array(dtype=int)):
    row, k = wp.tid()
    e = ids[row]
    tr.impulse[e, k] = wp.vec3()
    tr.shear[e, k] = wp.vec2()
    tr.contact[e, k] = wp.vec4()
    if k < HULL:
        tr.patch[e, k] = wp.vec4()
        tr.passive[e, k] = wp.vec3()
    if k == 0:
        tr.cab_dir[e] = wp.vec3()
        tr.upper_force[e] = wp.vec3()
        tr.upper_torque[e] = wp.vec3()
        tr.support[e] = wp.vec2()
        tr.reaction[e] = wp.vec3()
        tr.torque[e] = wp.vec3()


@wp.func
def ground_normal(g: Grid, e: int, x: float, y: float):
    # Filter the normal over a shoe, not the whole undercarriage. A rut
    # must not act as a staircase. Limit the gradient at a vertical scarp.
    dx = 0.025
    gx = height(g, e, x + dx, y) - height(g, e, x - dx, y)
    gy = height(g, e, x, y + dx) - height(g, e, x, y - dx)
    return wp.normalize(wp.vec3(-gx, -gy, wp.max(2. * dx, wp.sqrt(gx * gx + gy * gy))))


@wp.kernel
def sample_hull(s: Soil, tr: Tracks):
    e, k = wp.tid()
    g = s.ground
    link = k / QUADRANTS
    origin = tr.p[e, link]
    rot = tr.R[e, link]
    # One manifold point per quadrant, selected by deepest overlap.
    # No duplicate contact on the rigid apron outside the soil field.
    depth = float(0.)
    arm = wp.vec3()
    for j in range(tr.hull.shape[1]):
        r = rot * tr.hull[k, j]
        q = origin + r
        i, h = at(g, q[0], q[1])
        if inside(g, i, h) and g.floor[i, h] < FREE:
            gap = height(g, e, q[0], q[1]) - q[2]
            if gap > depth:
                depth = gap
                arm = r
    n = wp.vec3(0., 0., 1.)
    if depth > 0.:
        p = origin + arm
        n = ground_normal(g, e, p[0], p[1])
    tr.patch[e, k] = wp.vec4(arm[0], arm[1], arm[2], depth * n[2])
    tr.normal[e, k] = n
    tr.passive[e, k] = wp.vec3()


@wp.kernel
def sample_ground(s: Soil, tr: Tracks):
    e, k = wp.tid()
    g = s.ground
    r = tr.R[e, 0]
    local = tr.sample[k]
    lever = r * local
    q = tr.p[e, 0] + lever
    z = height(g, e, q[0], q[1])
    # A shoe can bridge the edge of a rut while its centre is over empty
    # space. Sample both edges of each half-width and shift the resultant
    # towards the supported part of the patch. Preserve the original
    # quadrature when height variations are below the elastic indentation.
    depth = z - q[2]
    best = depth
    contact = lever
    interval = HALF_LENGTH / float(STRAIGHT - 1)
    if local[2] > 0.:
        interval = 0.
    start = wp.max(CX - HALF_LENGTH, local[0] - interval) - local[0]
    end = wp.min(CX + HALF_LENGTH, local[0] + interval) - local[0]
    if interval == 0.:
        start = 0.
        end = 0.
    for m in range(6):
        dx = wp.lerp(start, end, .5 * float(m / 2))
        side = wp.sign(local[1])
        dy = side * (HALF_GAUGE + HALF_WIDTH * wp.sign(wp.abs(local[1]) - HALF_GAUGE)
                     * (.06 + .94 * float(m % 2))) - local[1]
        probe = lever + r * wp.vec3(dx, dy, 0.)
        t = tr.p[e, 0] + probe
        overlap = height(g, e, t[0], t[1]) - t[2]
        if overlap > best:
            best = overlap
            contact = probe
    blend = wp.smoothstep(.0025, .008, best - depth)
    arm = wp.lerp(lever, contact, blend)
    tr.offset[e, k] = arm
    q = tr.p[e, 0] + arm
    depth = wp.lerp(depth, best, blend)
    n = ground_normal(g, e, q[0], q[1])
    tr.contact[e, k] = wp.vec4(n[0], n[1], n[2], depth * n[2])
    if depth < -.004:
        tr.impulse[e, k] = wp.vec3()
        tr.shear[e, k] = wp.vec2()


@wp.func
def inv_mass(r: wp.vec3, n: wp.vec3, inv: wp.mat33):
    h = wp.cross(r, n)
    return 1. / MASS + wp.dot(h, inv * h)


@wp.kernel
def solve_contacts(s: Soil, tr: Tracks, dt: float, passes: int):
    e = wp.tid()
    # Frozen-configuration effective mass for one contact prediction only.
    # Recompute from the measured links as the arm and cab move.
    eye = wp.identity(n=3, dtype=float)
    c = wp.vec3()
    J = wp.mat33()
    base = tr.p[e, 0]
    R = tr.R[e, 0]
    for m in range(5):
        rot = tr.R[e, m]
        arm = tr.p[e, m] - base + rot * tr.com[m]
        c += tr.mass[m] * arm
        J += rot * tr.inertia[m] * wp.transpose(rot)
        J += tr.mass[m] * (wp.dot(arm, arm) * eye - wp.outer(arm, arm))
    c /= MASS
    J -= MASS * (wp.dot(c, c) * eye - wp.outer(c, c))
    inv = wp.inverse(J)
    w = tr.omega[e]
    v = tr.v[e] + wp.cross(w, c - R * tr.com[0])
    v += dt * (wp.vec3(0., 0., -GRAVITY) + (s.force[e] + s.weight[e]) / MASS)
    w += dt * (inv * (wp.cross(s.point[e] - base - c, s.force[e]) +
                      wp.cross(s.center[e] - base - c, s.weight[e])))
    heading = R * wp.vec3(1., 0., 0.)
    up = R * wp.vec3(0., 0., 1.)
    cab_dir = wp.transpose(R) * (tr.R[e, 1] * wp.vec3(1., 0., 0.))
    cab_spin = up * (wp.cross(tr.cab_dir[e], cab_dir)[2] / dt)
    tr.cab_dir[e] = cab_dir
    soft = float(4 * STRAIGHT) / (dt * (DAMPING + dt * SUPPORT))
    bias = SUPPORT / (DAMPING + dt * SUPPORT)
    # Implicit tangential spring/damper. Express as an impulse constraint
    # with the same stiffness at different physics periods.
    cx = SHEAR_DAMPING + dt * SHEAR_K
    cy = SIDE_DAMPING + dt * SIDE_K
    # At the same slip, a loaded shoe can carry more shear. Use its
    # normal impulse so the remainder of a partially lifted track keeps
    # its traction. The yield displacement is unchanged by contact count.
    # Implicit spring/damper normal contacts and a projected friction disk.
    # Friction is higher along the grousers' driving direction than across.
    # Warm-start resting contacts. The previous impulse is only a solver
    # guess, and is projected against the new support and friction cone.
    for j in range(tr.sample.shape[0]):
        a = tr.contact[e, j]
        if a[3] >= -.004:
            n0 = wp.vec3(a[0], a[1], a[2])
            f0 = wp.normalize(heading - n0 * wp.dot(n0, heading))
            prev = tr.impulse[e, j]
            impulse0 = n0 * prev[0] + f0 * prev[1] + wp.cross(n0, f0) * prev[2]
            v += impulse0 / MASS
            w += inv * wp.cross(tr.offset[e, j] - c, impulse0)
        else:
            tr.impulse[e, j] = wp.vec3()
    for outer in range(passes):
        for idx in range(tr.sample.shape[0]):
            k = (idx % 2) * COUNT + idx / 2
            if outer % 2 != 0:
                k = N - 1 - k
            hit = tr.contact[e, k]
            depth = hit[3]
            if depth < -.004:
                continue
            r = tr.offset[e, k] - c
            n = wp.vec3(hit[0], hit[1], hit[2])
            f = wp.normalize(heading - n * wp.dot(n, heading))
            side = wp.cross(n, f)
            vel = v + wp.cross(w, r)
            old = tr.impulse[e, k]
            vn = wp.dot(vel, n)
            desired = wp.clamp(bias * depth, -.24, .24)
            if depth < 0.:
                desired = depth / dt
            new_n = wp.max(0., old[0] + (desired - vn - soft * old[0]) / (inv_mass(r, n, inv) + soft))
            # The clutch cannot push an airborne shoe, regardless of command.
            # Elastic shear accumulated by a planted shoe supports static
            # loads. The friction projection still limits total traction.
            memory = tr.shear[e, k]
            engagement = wp.smoothstep(0., .55, wp.dot(up, n))
            df = engagement * tr.belt[e][k / COUNT] - wp.dot(vel, f) + (SHEAR_K / cx) * memory[0]
            ds = -wp.dot(vel, side) + (SIDE_K / cy) * memory[1]
            load = wp.max(.25 * dt * SHOE_LOAD, new_n) / SHOE_LOAD
            soft_x = 1. / (load * cx)
            soft_y = 1. / (load * cy)
            tx = old[1] + (df - soft_x * old[1]) / (inv_mass(r, f, inv) + soft_x)
            ty = old[2] + (ds - soft_y * old[2]) / (inv_mass(r, side, inv) + soft_y)
            mag = wp.sqrt(tx * tx + 1.65 * ty * ty)
            cone = wp.min(1., MU * new_n / wp.max(1.e-8, mag))
            new = wp.vec3(new_n, tx * cone, ty * cone)
            d = new - old
            dj = d[0] * n + d[1] * f + d[2] * side
            tr.impulse[e, k] = new
            v += dj / MASS
            w += inv * wp.cross(r, dj)
        # A belly resting on a berm or a side in contact during rollover
        # transmits force to its own link. It has no driving surface speed.
        for patch in range(tr.patch.shape[1]):
            hit = tr.patch[e, patch]
            if hit[3] <= 0.:
                continue
            link = patch / QUADRANTS
            arm = wp.vec3(hit[0], hit[1], hit[2])
            r = tr.p[e, link] - base + arm - c
            vel = v + wp.cross(w, r)
            if link == 1:
                vel += wp.cross(cab_spin, arm)
            n = tr.normal[e, patch]
            old = tr.passive[e, patch]
            vn = wp.dot(vel, n)
            jn = wp.dot(old, n)
            compliance = soft * .15
            desired = wp.min(.24, bias * hit[3])
            new_n = wp.max(0., jn + (desired - vn - compliance * jn) / (inv_mass(r, n, inv) + compliance))
            tangent = old - jn * n
            vt = vel - vn * n
            tf = tangent - (vt + .4 * tangent) / (.4 + inv_mass(r, wp.normalize(vt), inv))
            tf *= wp.min(1., MU * new_n / wp.max(1.e-8, wp.length(tf)))
            new = n * new_n + tf
            tr.passive[e, patch] = new
            v += (new - old) / MASS
            w += inv * wp.cross(r, new - old)
    total = wp.vec3()
    torque = wp.vec3()
    cab_force = wp.vec3()
    cab_torque = wp.vec3()
    for patch in range(tr.patch.shape[1]):
        hit = tr.patch[e, patch]
        if hit[3] > 0.:
            force = tr.passive[e, patch] / dt
            moment = wp.cross(wp.vec3(hit[0], hit[1], hit[2]), force)
            if patch < QUADRANTS:
                total += force
                torque += moment
            else:
                cab_force += force
                cab_torque += moment
    tr.upper_force[e] = cab_force
    tr.upper_torque[e] = cab_torque
    support = wp.vec2()
    for k in range(tr.sample.shape[0]):
        hit = tr.contact[e, k]
        impulse = tr.impulse[e, k]
        n = wp.vec3(hit[0], hit[1], hit[2])
        f = wp.normalize(heading - n * wp.dot(n, heading))
        force = (n * impulse[0] + f * impulse[1] + wp.cross(n, f) * impulse[2]) / dt
        total += force
        torque += wp.cross(tr.offset[e, k], force)
        support[k / COUNT] += impulse[0] / dt
        actual = tr.v[e] + wp.cross(tr.omega[e], tr.offset[e, k] - R * tr.com[0])
        belt = tr.belt[e][k / COUNT] * wp.smoothstep(0., .55, wp.dot(up, n))
        slip = wp.vec2(belt - wp.dot(actual, f), -wp.dot(actual, wp.cross(n, f)))
        memory = tr.shear[e, k] * wp.max(0., 1. - dt * wp.abs(belt) / (2. * HALF_LENGTH)) + dt * slip
        elastic = wp.vec2(SHEAR_K * memory[0], SIDE_K * memory[1] * wp.sqrt(1.65))
        limit = SHOE_LOAD * MU * wp.min(1., impulse[0] / (.25 * dt * SHOE_LOAD))
        tr.shear[e, k] = memory * wp.min(1., limit / wp.max(1.e-8, wp.length(elastic)))
    tr.reaction[e] = total
    tr.torque[e] = torque
    tr.support[e] = support


@wp.kernel
def imprint(s: Soil, tr: Tracks, span: int, dt: float):
    e, a, b = wp.tid()
    g = s.ground
    R = tr.R[e, 0]
    if R[2, 2] <= 0.:
        return
    o = tr.p[e, 0] + R * wp.vec3(CX, 0., 0.)
    i = int(wp.floor((o[0] - g.x0) / g.dx)) + a - span / 2
    j = int(wp.floor((o[1] - g.y0) / g.dx)) + b - span / 2
    if not inside(g, i, j) or g.floor[i, j] >= FREE:
        return
    z = g.cells[e, i, j]
    x = g.x0 + (float(i) + .5) * g.dx
    y = g.y0 + (float(j) + .5) * g.dx
    local = wp.transpose(R) * (wp.vec3(x, y, z[0]) - o)
    lateral = wp.abs(local[1]) - HALF_GAUGE
    if wp.abs(lateral) > HALF_WIDTH or wp.abs(local[0]) > HALF_LENGTH or local[2] < -.001:
        return
    track = int(0)
    if local[1] < 0.:
        track = 1
    speed = wp.abs(tr.belt[e][track])
    normal = tr.support[e][track]
    if normal < 1. or speed < 1.e-4:
        return
    # A first pass presses a shallow rut. Repeated motion tends to a finite
    # imprint, so spinning in place cannot excavate a pit without a bucket.
    imprint = wp.min(1. - z[2], speed * dt / .09 * wp.min(normal / 90., 1.5))
    # A concentrated load at the crest of a pile shears loose shoulders
    # outward. In contrast to wear from travel this is limited by elevation
    # and the actual overlap with the underside of the shoe.
    longitudinal = (local[0] / HALF_LENGTH + 1.) * .5 * float(STRAIGHT - 1)
    q = track * COUNT + 2 * int(wp.round(longitudinal))
    load = (tr.impulse[e, q][0] + tr.impulse[e, q + 1][0]) / dt
    # [SIM] The stockpile yields when contact pressure exceeds ~1.5 times
    # the mean over a flat footprint. A thin rut in intact level subgrade
    # cannot develop into an indefinitely deep trench.
    relative = load * float(2 * STRAIGHT) / (MASS * GRAVITY)
    squeeze = .065 * dt * wp.clamp((relative - 1.45) * .65, 0., 2.)
    crush = wp.max(wp.clamp(local[2] - .0035, 0., .012) * wp.min(.65, 18. * dt), squeeze)
    crush = wp.min(wp.max(z[0], 0.), crush)
    if imprint < 1.e-6 and crush <= 1.e-6:
        return
    side = wp.sign(local[1]) * wp.sign(lateral + 1.e-7)
    dst = R * wp.vec3(0., side * (HALF_WIDTH - wp.abs(lateral) + .012), 0.)
    ii = i + int(wp.round(dst[0] / g.dx))
    jj = j + int(wp.round(dst[1] / g.dx))
    if not inside(g, ii, jj) or g.floor[ii, jj] >= FREE:
        return
    # Soil displaced sideways to the two shoulders is still in the ledger.
    sinkage = .0025 + .005 * wp.min(1., z[1] / .03) + .0015 * wp.max(0., 1. - s.params[e, 1] / 1500.)
    dh = wp.min(wp.max(0., z[0] - g.floor[i, j]), sinkage * imprint + crush)
    swell = wp.max(0., dh - z[1]) * (s.params[e, 4] - 1.)
    # Spread the yielded soil over the shoulder instead of forming a ridge
    # in one column. At the boundary fall back to the first valid cell.
    for m in range(4):
        spread = R * wp.vec3(0., side * float(m) * g.dx, 0.)
        u = ii + int(wp.round(spread[0] / g.dx))
        v = jj + int(wp.round(spread[1] / g.dx))
        if inside(g, u, v) and g.floor[u, v] < FREE:
            wp.atomic_add(g.deposit, e, u, v, .25 * (dh + swell))
            wake(g, e, u, v)
        else:
            wp.atomic_add(g.deposit, e, ii, jj, .25 * (dh + swell))
    wp.atomic_add(s.ledger, e, SWELL, wp.float64(swell * g.dx * g.dx))
    wp.atomic_add(s.ledger, e, RUT, wp.float64(dh * g.dx * g.dx))
    # This thread owns its source cell. Keep downward compaction separate
    # from the incoming loose fill queued by adjacent footprints and drops.
    g.cells[e, i, j] = wp.vec4(z[0] - dh, wp.max(0., z[1] - dh), z[2] + imprint, z[3])
    wake(g, e, i, j)
    wake(g, e, ii, jj)


class TrackContact:
    """Attach to a SoilBatch. Populate the input arrays before batch.step()."""

    def __init__(self, batch):
        self.batch = batch
        self.tr = tr = Tracks()
        device = batch.device

        def buf(dtype, *shape):
            return wp.zeros((batch.n, *shape), dtype=dtype, device=device)

        props = RS.real_inertials()
        masses, centers, inertias = zip(*(props[k] for k in RS.LINKS))
        tr.mass = wp.array(np.asarray(masses), dtype=float, device=device)
        tr.com = wp.array(np.stack(centers), dtype=wp.vec3, device=device)
        tr.inertia = wp.array(np.stack(inertias), dtype=wp.mat33, device=device)
        tr.sample = wp.array(_samples(), dtype=wp.vec3, device=device)
        tr.offset = buf(wp.vec3, N)
        tr.hull = wp.array(_hull_samples(), dtype=wp.vec3, device=device)
        tr.patch, tr.normal, tr.passive = buf(wp.vec4, HULL), buf(wp.vec3, HULL), buf(wp.vec3, HULL)
        tr.cab_dir, tr.upper_force, tr.upper_torque = buf(wp.vec3), buf(wp.vec3), buf(wp.vec3)
        tr.p, tr.R = buf(wp.vec3, 5), buf(wp.mat33, 5)
        tr.v, tr.omega, tr.belt = buf(wp.vec3), buf(wp.vec3), buf(wp.vec2)
        tr.contact, tr.impulse = buf(wp.vec4, N), buf(wp.vec3, N)
        tr.shear = buf(wp.vec2, N)
        tr.reaction, tr.torque, tr.support = buf(wp.vec3), buf(wp.vec3), buf(wp.vec2)
        self.span = int(np.ceil(.48 / batch.site.field.res)) + 2
        self.host = None
        if device.is_cpu and batch.n == 1:
            self.host = [a.numpy()[0] for a in (tr.p, tr.R, tr.v, tr.omega, tr.belt, tr.reaction,
                                               tr.torque, tr.support, tr.upper_force, tr.upper_torque)]
        batch.tracks = self

    def reset(self, ids):
        self.batch._launch(reset_contact, (len(ids), N), self.tr, ids)

    def update(self, base, links, velocity, belts):
        """Single-world CPU input. base is (position, rotation), links are (R,p)."""
        p, R, v, w, lr = self.host[:5]
        p[0], R[0] = base
        for i, name in enumerate(RS.LINKS[1:], start=1):
            R[i], p[i] = links[name]
        v[:], w[:], lr[:] = velocity[:3], velocity[3:], belts

    def step(self):
        b = self.batch
        b._launch(sample_ground, (b.n, N), b.s, self.tr)
        b._launch(sample_hull, (b.n, HULL), b.s, self.tr)
        b._launch(solve_contacts, b.n, b.s, self.tr, b.dt, 8)
        b._launch(imprint, (b.n, self.span, self.span), b.s, self.tr, self.span, b.dt)
