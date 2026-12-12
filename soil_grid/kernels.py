"""60 Hz soil step for both CPU and CUDA. Positions in metres, volumes in m³.

A cell holds (surface, loose thickness, tread imprint, bucket ceiling). A bank
column can expand exactly once. Mobile material stays loose through contact,
avalanching, flight, landing, truck overflow and shipping. The intact substrate
never diffuses like a liquid. All solver coefficients below are [SIM] choices,
not calibration data for the excavator.
"""
import warp as wp

from excavator_core import interface as I
from excavator_core.soil_height import BucketGeom

wp.set_module_options({"enable_backward": False})
B = BucketGeom.real()
GRAVITY = 9.81
HALF = float(B.width / 2)
INNER = float(B.inner_width / 2)
CAPACITY = float(B.capacity)
TIP = float(I.REAL_TIP_LEN_M)
SECTIONS = len(B.poly)
WIDTH = float(B.width)
MAX_DEPTH = float(I.REAL_SOIL_MAX_DEPTH_M)
HOLD, EMPTY = map(float, I.REAL_SOIL_HOLD_DEG)
LIP_A, LIP_B = (wp.vec3(float(x), 0., float(z)) for x, z in B.lip)
MOUTH = wp.vec3(float(B.mouth_normal[0]), 0., float(B.mouth_normal[1]))
CENTER = wp.vec3(float(B.load_center[0]), 0., float(B.load_center[1]))
BLADE = wp.vec3(float(B.blade_dir[0]), 0., float(B.blade_dir[1]))
FREE = 10.0
TILE = 8
SLOTS = 192
STREAMS = 6
# Per-step reduction slots and cumulative volume counters.
BANK, LOOSE, FAN, PEAK, DEPTH, PRESS, NORM, LAT, GATHER, WORK = range(10)
CUT_BANK, CUT_LOOSE, SWELL, TAKEN, PUSHED, SPILLED, BOXED, OVERFLOW, LOST, RUT = range(10)
# Material rows: density, cohesion, Kp, tan(repose), expansion, stand height,
# heaped volume increment. Environments can differ within one batch.


@wp.struct
class Grid:
    cells: wp.array3d(dtype=wp.vec4)
    floor: wp.array2d(dtype=float)
    active: wp.array3d(dtype=int)
    next_active: wp.array3d(dtype=int)
    work: wp.array(dtype=wp.vec3i)
    size: wp.array(dtype=int)
    deposit: wp.array3d(dtype=float)
    changed: wp.array(dtype=int)
    x0: float
    y0: float
    dx: float
    nx: int
    ny: int


@wp.struct
class Truck:
    bed: Grid
    origin: wp.vec2
    axis: wp.vec2
    rim: float
    front: float
    wall: float
    canopy: float


@wp.struct
class Soil:
    ground: Grid
    truck: Truck
    params: wp.array2d(dtype=float)
    profile: wp.array(dtype=wp.vec3)
    sums: wp.array2d(dtype=float)
    ledger: wp.array2d(dtype=float)
    # Per-environment state. The last pose uses valid=0 on reset/teleport.
    valid: wp.array(dtype=int)
    age: wp.array(dtype=int)
    last_p: wp.array(dtype=wp.vec3)
    last_R: wp.array(dtype=wp.mat33)
    last_v: wp.array(dtype=wp.vec3)
    accel: wp.array(dtype=wp.vec3)
    resistance: wp.array(dtype=wp.vec3)
    load: wp.array(dtype=float)
    # A local patch of pending cut depth and redistribution weight.
    bounds: wp.array(dtype=wp.vec4)
    velocity_tip: wp.array(dtype=wp.vec3)
    strain: wp.array(dtype=float)
    scratch: wp.array3d(dtype=wp.vec2)
    packet: wp.array2d(dtype=wp.vec4)
    velocity: wp.array2d(dtype=wp.vec3)
    # Output fields for the rigid-body solver and monitor.
    force: wp.array(dtype=wp.vec3)
    point: wp.array(dtype=wp.vec3)
    weight: wp.array(dtype=wp.vec3)
    center: wp.array(dtype=wp.vec3)
    result: wp.array(dtype=wp.vec4)


@wp.func
def inside(g: Grid, i: int, j: int):
    return i >= 0 and j >= 0 and i < g.nx and j < g.ny


@wp.func
def at(g: Grid, x: float, y: float):
    return int(wp.floor((x - g.x0) / g.dx)), int(wp.floor((y - g.y0) / g.dx))


@wp.func
def height(g: Grid, e: int, x: float, y: float):
    # Beyond the finite earthwork plot there is level, firm ground.
    u = (x - g.x0) / g.dx - 0.5
    v = (y - g.y0) / g.dx - 0.5
    i = int(wp.floor(u))
    j = int(wp.floor(v))
    if i < 0 or j < 0 or i + 1 >= g.nx or j + 1 >= g.ny:
        return 0.0
    a = wp.lerp(g.cells[e, i, j][0], g.cells[e, i + 1, j][0], u - float(i))
    b = wp.lerp(g.cells[e, i, j + 1][0], g.cells[e, i + 1, j + 1][0], u - float(i))
    return wp.lerp(a, b, v - float(j))


@wp.func
def wake(g: Grid, e: int, i: int, j: int):
    # Only tiles adjacent to a transfer have to be visited on the next pass.
    wp.atomic_max(g.next_active, e, i / TILE, j / TILE, 3)
    wp.atomic_max(g.changed, e, 1)


@wp.func
def local(t: Truck, p: wp.vec3):
    x = p[0] - t.origin[0]
    y = p[1] - t.origin[1]
    return wp.vec2(x * t.axis[0] + y * t.axis[1], y * t.axis[0] - x * t.axis[1])


@wp.func
def world(t: Truck, u: float, v: float):
    return t.origin + t.axis * u + wp.vec2(-t.axis[1], t.axis[0]) * v


@wp.func
def bounded(v: wp.vec3, m: float):
    return v * wp.min(1.0, m / wp.max(1.e-8, wp.length(v)))


@wp.func
def window(g: Grid, p: wp.vec3, ix: int, iy: int, width: int):
    i, j = at(g, p[0], p[1])
    return i + ix - width / 2, j + iy - width / 2


@wp.kernel
def prepare(s: Soil, p: wp.array(dtype=wp.vec3), rot: wp.array(dtype=wp.mat33), dt: float):
    e = wp.tid()
    for k in range(10):
        s.sums[e, k] = 0.0
    s.ground.changed[e] = 0
    s.truck.bed.changed[e] = 0
    center = p[e] + rot[e] * CENTER
    v = wp.vec3()
    if s.valid[e] > 0:
        v = (center - s.last_p[e] - s.last_R[e] * CENTER) / dt
    if s.valid[e] > 1:
        a = bounded((v - s.last_v[e]) / dt, GRAVITY * I.REAL_SOIL_ACC_MAX_G)
        s.accel[e] = wp.lerp(s.accel[e], a, dt / (I.REAL_SOIL_ACC_TAU_S + dt))
    s.last_v[e] = v
    s.center[e] = center
    s.age[e] += 1
    ay = rot[e] * wp.vec3(0.0, 1.0, 0.0)
    u = wp.normalize(wp.vec3(ay[1], -ay[0], 0.0))
    low = wp.vec3(0., 0., FREE)
    nearest = wp.vec3()
    left = float(FREE)
    right = float(-FREE)
    for k in range(SECTIONS):
        vtx = rot[e] * s.profile[k]
        left = wp.min(left, wp.dot(u, vtx))
        right = wp.max(right, wp.dot(u, vtx))
        if vtx[2] < low[2]:
            low = vtx
            nearest = s.profile[k]
    s.point[e] = p[e] + low
    d = wp.vec3()
    if s.valid[e] > 0:
        d = s.point[e] - (s.last_p[e] + s.last_R[e] * nearest)
    s.bounds[e] = wp.vec4(left, right, wp.dot(u, low), wp.max(wp.length(d), wp.length(v) * dt))
    s.velocity_tip[e] = d / dt


@wp.kernel
def release(s: Soil):
    e, a, b = wp.tid()
    if s.valid[e] == 0:
        return
    g = s.ground
    i, j = window(g, s.last_p[e], a, b, s.scratch.shape[1])
    if inside(g, i, j):
        cell = g.cells[e, i, j]
        if cell[3] < FREE:
            g.cells[e, i, j] = wp.vec4(cell[0], cell[1], cell[2], FREE)
            # Dirt blocked by the previous bucket may slide after it leaves.
            wp.atomic_max(g.next_active, e, i / TILE, j / TILE, 3)


@wp.func
def underside(poly: wp.array(dtype=wp.vec3), rot: wp.mat33, xy: wp.vec3, ay: wp.vec3):
    # Intersect a world-vertical ray with the actual bucket prism. The arm
    # plane and side plates tilt with the tracks, including during a turn.
    u = wp.normalize(wp.vec3(ay[1], -ay[0], 0.0))
    up = wp.cross(u, ay)
    if up[2] < 0.1:
        return FREE
    x = wp.dot(xy, u)
    z0 = float(FREE)
    z1 = float(-FREE)
    if wp.abs(x) > 0.18 or wp.abs(wp.dot(xy, ay)) > HALF + 0.2 * wp.abs(ay[2]):
        return FREE
    a = rot * poly[SECTIONS - 1]
    for k in range(SECTIONS):
        b = rot * poly[k]
        xa = wp.dot(a, u)
        xb = wp.dot(b, u)
        if (xa > x) != (xb > x):
            t = (x - xa) / (xb - xa)
            z = (wp.dot(wp.lerp(a, b, t) - xy, up)) / up[2]
            z0 = wp.min(z0, z)
            z1 = wp.max(z1, z)
        a = b
    if z0 > z1:
        return FREE
    side = wp.dot(xy, ay)
    if wp.abs(ay[2]) < 1.e-6:
        if wp.abs(side) > HALF:
            return FREE
    else:
        m = (-HALF - side) / ay[2]
        n = (HALF - side) / ay[2]
        z0 = wp.max(z0, wp.min(m, n))
        if z0 > wp.min(z1, wp.max(m, n)):
            return FREE
    return z0


@wp.kernel
def inspect_cut(s: Soil, pin: wp.array(dtype=wp.vec3), basis: wp.array(dtype=wp.mat33),
                intent: wp.array(dtype=wp.vec3)):
    e, ix, iy = wp.tid()
    p = pin[e]
    g = s.ground
    s.scratch[e, ix, iy] = wp.vec2()
    i, j = window(g, p, ix, iy, s.scratch.shape[1])
    if not inside(g, i, j) or g.floor[i, j] >= FREE:
        return
    cell = g.cells[e, i, j]
    R = basis[e]
    ay = R * wp.vec3(0., 1., 0.)
    u = wp.normalize(wp.vec3(ay[1], -ay[0], 0.))
    xy = wp.vec3(g.x0 + (float(i) + .5) * g.dx - p[0], g.y0 + (float(j) + .5) * g.dx - p[1], 0.)
    limits = s.bounds[e]
    x = wp.dot(xy, u)
    y = wp.dot(xy, ay)
    # Skip the 16-edge test outside the swept width.
    dx = x - wp.clamp(x, limits[0], limits[1])
    dy = y - wp.clamp(y, -HALF, HALF)
    if wp.abs(dx) > 0.085 or wp.abs(dy) > 0.085:
        return
    bottom = underside(s.profile, R, xy, ay)
    if bottom < FREE:
        z = p[2] + bottom
        if z - cell[0] < 0.035:
            g.cells[e, i, j] = wp.vec4(cell[0], cell[1], cell[2], z)
        # The command alone never excavates stationary soil. Swept slices
        # are bounded even on a steep face, at a reset or on a mesh seam.
        # A resting implement compresses a thin surface layer before it
        # yields. Preserve that layer under the tool for passive support.
        skin = 0.003 if wp.length(intent[e]) < .004 else 0.
        penetration = cell[0] - wp.max(z + skin, g.floor[i, j])
        if penetration > 0.0 and limits[3] > 1.e-5:
            a = wp.min(penetration, wp.min(0.033, 4.0 * limits[3]))
            loose = wp.min(a, cell[1])
            bank = a - loose
            wp.atomic_add(s.sums, e, BANK, bank)
            wp.atomic_add(s.sums, e, LOOSE, loose)
            s.scratch[e, ix, iy] = wp.vec2(a, 0.0)
        return
    # Displaced soil forms a windrow ahead of the cutting lip, with smaller
    # berms at the two sides. Don't pile into the occupied prism or truck.
    r = wp.sqrt(dx * dx + dy * dy)
    if r > 1.e-6 and r < 0.080:
        v = s.last_v[e] + 0.2 * intent[e]
        ahead = wp.dot(dx * u + dy * ay, v) / (r * wp.max(0.04, wp.length(v)))
        w = (1.0 - r / 0.080) * (0.15 + wp.pow(wp.max(ahead, 0.), 2.0))
        w *= 1.0 / (1.0 + wp.max(0.0, cell[0] - s.point[e][2]) * 12.0)
        wp.atomic_add(s.sums, e, FAN, w)
        wp.atomic_max(s.sums, e, PEAK, w)
        s.scratch[e, ix, iy] = wp.vec2(0.0, w)


@wp.func
def soil_resistance(s: Soil, e: int, p: wp.vec3, R: wp.mat33, intent: wp.vec3, dt: float):
    # Integrate passive earth pressure in narrow strips rather than applying
    # the deepest cell's load over the entire width. Sample contact on the
    # shell as well as in front of it, so a cleared cavity exerts no force.
    g = s.ground
    ay = R * wp.vec3(0., 1., 0.)
    u = wp.normalize(wp.vec3(ay[1], -ay[0], 0.))
    bounds = s.bounds[e]
    mat = s.params
    rho = mat[e, 0]
    cohesion = mat[e, 1]
    kp = mat[e, 2]
    move = intent
    actual = s.velocity_tip[e]
    neutral = wp.length(move) < .004
    if neutral:
        # A requested track speed is not the tool velocity on a slope or
        # during slip. Measure the moving chassis' effect at the bucket.
        move = wp.vec3(actual[0], actual[1], wp.min(actual[2], 0.))
        move = move * wp.smoothstep(.008, .045, wp.length(move))
    speed = wp.length(move)
    direction = wp.normalize(move)
    lat = wp.dot(direction, ay)
    fwd = wp.dot(direction, u)
    passive = float(0.)
    depth = float(0.)
    touch = float(0.)
    c_off = float(0.)
    compression = float(0.)
    for k in range(12):
        y = ((float(k) + .5) / 12.0 - .5) * WIDTH
        x = p + ay * y
        q = s.point[e] + ay * y
        gap = float(FREE)
        local_h = float(-FREE)
        softness = float(0.)
        # Lowest sampled shell clearance, including the teeth and the heel.
        for m in range(s.profile.shape[0]):
            a = x + R * s.profile[m]
            z = height(g, e, a[0], a[1])
            gap = wp.min(gap, a[2] - z)
            if a[2] <= z + .002:
                local_h = wp.max(local_h, z)
        # Fully embedded overburden drives horizontal cutting. For plunges
        # use both sides. An exposed edge contributes only its own width.
        front = x + (bounds[1] + .015) * u
        back = x + (bounds[0] - .015) * u
        hf = height(g, e, front[0], front[1])
        hb = height(g, e, back[0], back[1])
        hs = wp.lerp(hb, hf, .5 + .5 * fwd)
        ref = wp.max(hs, local_h)
        ii, jj = at(g, q[0], q[1])
        t = float(0.)
        if inside(g, ii, jj) and g.floor[ii, jj] < FREE:
            t = 1.0 - wp.smoothstep(0.002, 0.010, gap)
            softness = wp.clamp(g.cells[e, ii, jj][1] / .025, 0., 1.)
        d = wp.clamp(ref - q[2], 0., MAX_DEPTH)
        # Smooth yield of a finite wedge, no cotangent singularity near a
        # reversed blade. The pressure law is a soil estimate, not a motor cap.
        de = MAX_DEPTH * wp.tanh(d / MAX_DEPTH)
        load = 0.5 * rho * GRAVITY * kp * de * de + 2.0 * cohesion * wp.sqrt(kp) * de
        load *= t * WIDTH / 12.0 * (1.0 - 0.40 * softness)
        passive += load
        c_off += load * y
        depth += d * t / 12.0
        touch += t
        compression += t * wp.clamp(-gap, 0., .005) / 12.
    if passive > 1.e-6:
        s.point[e] += ay * (c_off / passive)
    blade = R * BLADE
    rake = wp.length(wp.cross(blade, direction))
    area = 0.65 + 0.60 * rake
    frontal = direction - lat * ay
    if wp.abs(lat) < .05:
        lat = 0.0
    sideways = lat * ((bounds[1] - bounds[0]) / WIDTH) * ay
    scale = speed / (speed + I.REAL_SOIL_SPEED_EPS_M_S)
    up = wp.vec3(0., 0., 1.)
    normal = up - direction[2] * direction
    raw = passive * scale * (1.0 - wp.max(0., direction[2])) * (
        I.REAL_SOIL_NORMAL_RATIO * normal - area * frontal - sideways)
    if neutral:
        raw = wp.vec3(raw[0], raw[1], wp.max(raw[2], 4200. * compression))
    # Finite mobilisation of the passive wedge. Store up to 12 mm of
    # compressive displacement. A stalled tool can support static pressure.
    # A retreat unloads the wedge continuously, without switching the whole
    # force on/off on alternating PhysX steps. A direction change resets it.
    previous = s.resistance[e]
    strain = s.strain[e]
    if wp.dot(previous, raw) < 0.:
        previous = wp.vec3()
        strain = 0.
    normal_load = wp.normalize(raw)
    displacement = -dt * wp.dot(actual, normal_load)
    strain = wp.clamp(strain + displacement, 0., .012)
    if speed < .001:
        strain *= wp.exp(-dt / .075)
    target = raw * (1. - wp.exp(-strain / .003))
    if neutral:
        target = raw
    F = wp.lerp(previous, target, 1.0 - wp.exp(-dt / .052))
    if touch < 1.e-4 or (depth <= 1.e-6 and compression <= 1.e-6) or wp.dot(F, move) > 0.:
        F = wp.vec3()
        strain = 0.
    s.strain[e] = strain
    s.resistance[e] = F
    s.force[e] = F
    s.sums[e, DEPTH] = depth
    s.sums[e, PRESS] = passive


@wp.kernel
def cut_balance(s: Soil, pin: wp.array(dtype=wp.vec3), basis: wp.array(dtype=wp.mat33),
                intent: wp.array(dtype=wp.vec3), dt: float):
    e = wp.tid()
    p = pin[e]
    R = basis[e]
    soil_resistance(s, e, p, R, intent[e], dt)
    area = s.ground.dx * s.ground.dx
    swell = s.params[e, 4]
    bank = s.sums[e, BANK] * area
    loose = s.sums[e, LOOSE] * area
    moved = bank * swell + loose
    vel = s.velocity_tip[e] + s.last_v[e]
    into = wp.dot(wp.normalize(vel), R * MOUTH)
    capture = wp.smoothstep(0.01, 0.38, into)
    room = wp.max(0.0, CAPACITY + s.params[e, 6] - s.load[e])
    take = wp.min(moved * capture, room)
    max_push = 0.48 * dt * area * s.sums[e, FAN] / wp.max(1.e-9, s.sums[e, PEAK])
    push = wp.min(moved - take, max_push)
    fraction = (take + push) / wp.max(1.e-15, moved)
    bank *= fraction
    loose *= fraction
    s.load[e] += take
    s.ledger[e, CUT_BANK] += bank
    s.ledger[e, CUT_LOOSE] += loose
    s.ledger[e, SWELL] += bank * (swell - 1.)
    s.ledger[e, TAKEN] += take
    s.ledger[e, PUSHED] += push
    s.sums[e, NORM] = fraction
    s.sums[e, GATHER] = push / (area * wp.max(1.e-9, s.sums[e, FAN]))
    s.result[e] = wp.vec4(s.sums[e, DEPTH], take, push, 0.)


@wp.kernel
def move_cut(s: Soil, pin: wp.array(dtype=wp.vec3)):
    e, ix, iy = wp.tid()
    a = s.scratch[e, ix, iy]
    dh = a[1] * s.sums[e, GATHER] - a[0] * s.sums[e, NORM]
    if dh == 0.0:
        return
    g = s.ground
    i, j = window(g, pin[e], ix, iy, s.scratch.shape[1])
    z = g.cells[e, i, j]
    # Partial cuts are partial *area* of the sampled slice. Remove the
    # same fraction of loose and intact volume as recorded in cut_balance.
    loose = z[1] - s.sums[e, NORM] * wp.min(z[1], a[0]) + a[1] * s.sums[e, GATHER]
    g.cells[e, i, j] = wp.vec4(z[0] + dh, wp.max(0., loose), z[2] * wp.max(0., 1. - 140. * wp.abs(dh)), z[3])
    wake(g, e, i, j)


@wp.kernel
def spill(s: Soil, pin: wp.array(dtype=wp.vec3), basis: wp.array(dtype=wp.mat33), dt: float):
    e = wp.tid()
    p = pin[e]
    R = basis[e]
    g = s.ground
    # A stalled, buried mouth can be above its freshly cleared cell while
    # the rest of the blade is still embedded. It cannot drain into itself.
    clear = s.sums[e, DEPTH] < .004 and s.sums[e, BANK] + s.sums[e, LOOSE] < 1.e-5
    if s.load[e] > 0.0 and clear:
        up = wp.normalize(wp.vec3(0., 0., GRAVITY) + s.accel[e])
        mouth = R * MOUTH
        tilt = wp.acos(wp.clamp(wp.dot(up, mouth), -1., 1.))
        phi = wp.atan(s.params[e, 3])
        heap = s.params[e, 6] * (1.0 - wp.pow(wp.sin(wp.min(tilt, phi)) / wp.sin(phi), 2.0))
        struck = CAPACITY * wp.clamp((EMPTY - tilt * 57.2957795) / (EMPTY - HOLD), 0., 1.)
        excess = wp.max(0.0, s.load[e] - struck - heap)
        # Finite flow from the low edge of the mouth. Each packet carries a
        # volume. Pool exhaustion leaves the excess in the bucket.
        v_out = wp.min(excess, dt * CAPACITY * I.REAL_SOIL_SPILL_RATE)
        if v_out > 0.0:
            a = R * LIP_A
            b = R * LIP_B
            tangent = wp.normalize(b - a)
            lateral = R * wp.vec3(0., 1., 0.)
            down = -up + mouth * wp.dot(up, mouth)
            if wp.length(down) > .01:
                down = wp.normalize(down)
            lip = (a + b) * .5 + tangent * (.5 * wp.length(b - a) * wp.dot(down, tangent))
            lip += lateral * (INNER * wp.dot(down, lateral))
            lip_v = s.last_v[e]
            if s.valid[e] > 0:
                lip_v = (p + lip - (s.last_p[e] + s.last_R[e] * (wp.transpose(R) * lip))) / dt
            lip_v = bounded(lip_v, 1.8)
            out = float(0.)
            for k in range(STREAMS):
                slot = (s.age[e] * STREAMS + k) % SLOTS
                if s.packet[e, slot][3] <= 0.:
                    rng = wp.rand_init(s.age[e] * STREAMS + k)
                    # Shrink the span near a low side corner.
                    side = ((float(k) + wp.randf(rng)) / float(STREAMS) - .5) * 1.8 * INNER
                    side *= 1.0 - wp.abs(wp.dot(down, lateral))
                    q = p + lip + lateral * side + .004 * mouth
                    h = height(g, e, q[0], q[1])
                    uv = local(s.truck, q)
                    bed = s.truck.bed
                    i, j = at(bed, uv[0], uv[1])
                    if inside(bed, i, j):
                        h = bed.cells[e, i, j][0]
                    if q[2] > h + 0.005:
                        v = lip_v * .8 + down * .20 + .06 * mouth
                        v += (wp.randf(rng) - .5) * .20 * tangent + (wp.randf(rng) - .5) * .15 * lateral
                        vol = v_out / float(STREAMS)
                        s.packet[e, slot] = wp.vec4(q[0], q[1], q[2], vol)
                        s.velocity[e, slot] = v
                        out += vol
            s.load[e] = wp.max(0., s.load[e] - out)
            s.ledger[e, SPILLED] += out
            a0 = s.result[e]
            s.result[e] = wp.vec4(a0[0], a0[1], a0[2], out)
    s.weight[e] = wp.vec3(0., 0., -GRAVITY * s.load[e] * s.params[e, 0] / s.params[e, 4])
    s.last_R[e] = R
    s.last_p[e] = p
    s.valid[e] = wp.min(2, s.valid[e] + 1)


@wp.func
def land(g: Grid, e: int, x: float, y: float, volume: float):
    # Spread each packet in proportion to its linear size. A fixed cell
    # count would change the physical impact radius at a coarser resolution.
    # Renormalise the footprint against walls and the boundary.
    i, j = at(g, x, y)
    radius = wp.min(I.REAL_SOIL_SPILL_R_M, .009 + 1.6 * wp.pow(volume, 1. / 3.))
    cells = wp.max(1.5, radius / g.dx)
    r = int(wp.ceil(cells))
    width = 2 * r + 1
    wsum = float(0.)
    for pass_id in range(2):
        for q in range(width * width):
            a = i + q / width - r
            b = j + q % width - r
            if inside(g, a, b) and g.floor[a, b] < FREE:
                c = g.cells[e, a, b]
                if c[3] - c[0] >= 0.008:
                    dx = (x - g.x0) / g.dx - float(a) - .5
                    dy = (y - g.y0) / g.dx - float(b) - .5
                    w = wp.max(0., 1. - (dx * dx + dy * dy) / (cells * cells))
                    if pass_id == 0:
                        wsum += w
                    elif w > 0.0 and wsum > 0.0:
                        wp.atomic_add(g.deposit, e, a, b, volume * w / (g.dx * g.dx * wsum))
                        wake(g, e, a, b)
    return wsum > 0.


@wp.kernel
def fly(s: Soil, dt: float):
    e, k = wp.tid()
    a = s.packet[e, k]
    if a[3] <= 0.:
        return
    p = wp.vec3(a[0], a[1], a[2])
    v = s.velocity[e, k]
    vol = a[3]
    g = s.ground
    t = s.truck
    # Short substeps also catch the narrow lip of the receiving truck.
    delta = dt / 3.0
    for m in range(3):
        old = p
        p += v * delta - wp.vec3(0., 0., 0.5 * GRAVITY * delta * delta)
        v -= wp.vec3(0., 0., GRAVITY * delta)
        uv = local(t, p)
        u0 = local(t, old)
        bed = t.bed
        i, j = at(bed, uv[0], uv[1])
        bi, bj = at(bed, u0[0], u0[1])
        was_in = inside(bed, bi, bj)
        in_bed = inside(bed, i, j)
        rim = t.rim
        if uv[0] >= -bed.x0 or u0[0] >= -bed.x0:
            rim = t.front
        if was_in != in_bed and p[2] < rim:
            # Inelastic impact against either side of a wall.
            p = wp.vec3(old[0], old[1], p[2])
            v = wp.vec3(-.12 * v[0], -.12 * v[1], v[2])
            uv = u0
            i = bi
            j = bj
            in_bed = was_in
        if in_bed:
            if p[2] <= bed.cells[e, i, j][0] + .004:
                if land(bed, e, uv[0], uv[1], vol):
                    wp.atomic_add(s.ledger, e, BOXED, vol)
                    vol = 0.
                    break
        else:
            gx, gy = at(g, p[0], p[1])
            if not inside(g, gx, gy):
                if p[2] <= 0.:
                    wp.atomic_add(s.ledger, e, LOST, vol)
                    vol = 0.
                    break
            elif (uv[0] >= -bed.x0 and uv[0] < -bed.x0 + t.wall + t.canopy
                  and wp.abs(uv[1]) < -bed.y0 + t.wall + .004 and old[2] >= t.front - .0001
                  and p[2] <= t.front):
                # Roll off the front canopy. Material already falling below
                # the canopy must never teleport back on top of it.
                v = wp.vec3(.24 * t.axis[0], .24 * t.axis[1], -.02)
                p = wp.vec3(p[0], p[1], t.front)
            elif g.floor[gx, gy] >= FREE:
                if p[2] <= rim:
                    d = t.axis * wp.sign(uv[0])
                    if wp.abs(uv[1]) + bed.y0 > wp.abs(uv[0]) + bed.x0:
                        d = wp.vec2(-t.axis[1], t.axis[0]) * wp.sign(uv[1])
                    v = wp.vec3(.22 * d[0], .22 * d[1], -.02)
                    p = wp.vec3(p[0], p[1], wp.min(rim, old[2]))
            elif p[2] <= g.cells[e, gx, gy][0] + .003:
                if land(g, e, p[0], p[1], vol):
                    vol = 0.
                    break
                # A blocked landing waits at the surface until the tool moves.
                p = wp.vec3(p[0], p[1], g.cells[e, gx, gy][0] + .003)
                v = wp.vec3()
                break
    s.packet[e, k] = wp.vec4(p[0], p[1], p[2], vol)
    s.velocity[e, k] = v


@wp.kernel
def overflow(s: Soil):
    e, k = wp.tid()
    t = s.truck
    b = t.bed
    # Each perimeter cell owns one outlet, including at corners.
    i = int(0)
    j = int(0)
    di = int(0)
    dj = int(0)
    if k < 2 * b.ny:
        i = (k / b.ny) * (b.nx - 1)
        j = k % b.ny
        di = 2 * (k / b.ny) - 1
    else:
        q = k - 2 * b.ny
        i = 1 + q % (b.nx - 2)
        j = q / (b.nx - 2) * (b.ny - 1)
        dj = 2 * (q / (b.nx - 2)) - 1
    a = b.cells[e, i, j]
    z = t.rim
    if di > 0:
        z = t.front
    dh = wp.min(.009, wp.max(0., (a[0] - z) * .5))
    if dh <= 1.e-7:
        return
    u = b.x0 + (float(i) + .5) * b.dx + float(di) * (t.wall + .022)
    v = b.y0 + (float(j) + .5) * b.dx + float(dj) * (t.wall + .022)
    x = world(t, u, v)
    vol = dh * b.dx * b.dx
    if land(s.ground, e, x[0], x[1], vol):
        wp.atomic_add(s.ledger, e, OVERFLOW, vol)
        b.cells[e, i, j] = wp.vec4(a[0] - dh, wp.max(0., a[1] - dh), 0., FREE)
        wake(b, e, i, j)


@wp.kernel
def activate(g: Grid):
    e, i, j = wp.tid()
    g.active[e, i, j] = wp.max(g.active[e, i, j] - 1, g.next_active[e, i, j])
    g.next_active[e, i, j] = 0


@wp.func
def settle_cell(g: Grid, e: int, i: int, j: int):
    if g.active[e, i / TILE, j / TILE] <= 0:
        return
    pending = g.deposit[e, i, j]
    if pending != 0.:
        c = g.cells[e, i, j]
        # Short settling queue prevents multiple simultaneous impacts from
        # creating a one-frame column. Residue stays in the volume ledger.
        dh = wp.min(pending, wp.min(I.REAL_SOIL_SPILL_MAX_RISE_M, wp.max(c[3] - c[0], 0.)))
        g.cells[e, i, j] = wp.vec4(c[0] + dh, wp.max(c[1] + dh, 0.), c[2] * wp.max(0., 1. - 100. * wp.max(dh, 0.)), c[3])
        g.deposit[e, i, j] = pending - dh
        if pending > dh:
            wake(g, e, i, j)
        elif dh > 0.:
            # The last part of a queued landing can be smaller than the
            # repose threshold. No flux follows to notify the renderer.
            wp.atomic_max(g.changed, e, 1)


@wp.kernel
def settle(g: Grid):
    e, i, j = wp.tid()
    settle_cell(g, e, i, j)


@wp.kernel
def settle_queued(g: Grid, stride: int):
    row, lane = wp.tid()
    while row < g.size[0]:
        tile = g.work[row]
        i = tile[1] * TILE + lane / TILE
        j = tile[2] * TILE + lane % TILE
        if inside(g, i, j):
            settle_cell(g, tile[0], i, j)
        row += stride


@wp.func
def transfer(s: Soil, g: Grid, e: int, i: int, j: int, a: int, b: int, run: float, blend: float):
    hi = g.cells[e, i, j]
    lo = g.cells[e, a, b]
    excess = hi[0] - lo[0] - run * s.params[e, 3]
    if excess < 2.e-6:
        return
    floor = g.floor[i, j]
    if floor >= FREE or g.floor[a, b] >= FREE:
        return
    # An intact cohesive bank supports a steeper wall. Loose fill on top
    # can flow without breaking the bank. Once failed, soil is loose.
    stand = s.params[e, 5]
    movable = wp.max(0., hi[0] - floor)
    loose = wp.min(hi[1], movable)
    fail = wp.max(0., excess - loose - stand)
    avail = wp.min(excess, loose + fail)
    dh = wp.min(movable, blend * avail)
    swell = s.params[e, 4]
    room = wp.max(0., lo[3] - lo[0])
    dh = wp.min(dh, wp.min(loose, room) + wp.max(0., room - loose) / swell)
    if dh <= 1.e-7:
        return
    extra = wp.max(0., dh - loose) * (swell - 1.0)
    if extra > 0.:
        wp.atomic_add(s.ledger, e, SWELL, extra * g.dx * g.dx)
    gain = dh + extra
    g.cells[e, i, j] = wp.vec4(hi[0] - dh, wp.max(0., hi[1] - dh), hi[2] * wp.max(0., 1. - dh * 100.), hi[3])
    g.cells[e, a, b] = wp.vec4(lo[0] + gain, lo[1] + gain, lo[2] * wp.max(0., 1. - gain * 100.), lo[3])
    wake(g, e, i, j)
    wake(g, e, a, b)


@wp.func
def flux_edge(s: Soil, g: Grid, axis: int, phase: int, rate: float, e: int, m: int, n: int):
    # Disjoint edge matchings. Both cells are updated by one thread. Each
    # pass conserves volume without atomics on heights or negative sources.
    parity = (phase + s.age[e]) % 2
    i = m * 2 + parity
    j = n
    di = int(1)
    dj = int(0)
    run = g.dx
    if axis == 1:
        i = n
        j = m * 2 + parity
        di = 0
        dj = 1
    if axis == 2:
        dj = 1 - 2 * (s.age[e] % 2)
        run *= 1.41421356
    a = i + di
    b = j + dj
    if not inside(g, a, b):
        return
    if g.active[e, i / TILE, j / TILE] <= 0 and g.active[e, a / TILE, b / TILE] <= 0:
        return
    d = g.cells[e, i, j][0] - g.cells[e, a, b][0]
    if wp.abs(d) > run * s.params[e, 3]:
        if d > 0.:
            transfer(s, g, e, i, j, a, b, run, rate)
        else:
            transfer(s, g, e, a, b, i, j, run, rate)


@wp.kernel
def compact_tiles(s: Soil, g: Grid):
    # Look up the neighbours that a positive-x, positive-y, or alternating
    # diagonal pass can reach. The fixed list is valid throughout all six
    # passes. Transfers wake the next step, never mutate the active mask.
    e, i, j = wp.tid()
    tx = wp.min(i + 1, g.active.shape[1] - 1)
    ty = wp.min(j + 1, g.active.shape[2] - 1)
    dy = ty
    if s.age[e] % 2 != 0:
        dy = wp.max(j - 1, 0)
    if (g.active[e, i, j] | g.active[e, tx, j] | g.active[e, i, ty] |
            g.active[e, i, dy] | g.active[e, tx, dy]) > 0:
        row = wp.atomic_add(g.size, 0, 1)
        g.work[row] = wp.vec3i(e, i, j)


@wp.kernel
def slump_queued(s: Soil, g: Grid, axis: int, phase: int, rate: float, stride: int):
    # A warp visits the 32 independent edges of an 8 x 8 tile. Striding
    # the queue works for an empty site and for a completely active site
    # without CPU readback or recapturing the CUDA graph.
    row, lane = wp.tid()
    while row < g.size[0]:
        tile = g.work[row]
        u = tile[1]
        v = tile[2]
        nx = g.nx
        ny = g.ny
        if axis == 1:
            u = tile[2]
            v = tile[1]
            nx = g.ny
            ny = g.nx
        m = (u * (TILE / 2)) + lane / TILE
        n = v * TILE + lane % TILE
        if m < nx / 2 and n < ny:
            flux_edge(s, g, axis, phase, rate, tile[0], m, n)
        row += stride


@wp.kernel
def slump_tiles(s: Soil, g: Grid, axis: int, phase: int, rate: float):
    # The CPU iteration cost of visiting 46,000 cells six times would
    # dominate a single idle world. A boundary edge can be active from
    # either endpoint, including the diagonal neighbour in the third pass.
    e, ti, tj = wp.tid()
    if g.active[e, ti, tj] == 0:
        tx = wp.min(ti + 1, g.active.shape[1] - 1)
        ty = wp.min(tj + 1, g.active.shape[2] - 1)
        if axis == 2 and s.age[e] % 2 != 0:
            ty = wp.max(tj - 1, 0)
        if g.active[e, tx, tj] == 0 and g.active[e, ti, ty] == 0 and g.active[e, tx, ty] == 0:
            return
    x = ti * TILE
    y = tj * TILE
    na = g.nx
    nb = g.ny
    if axis == 1:
        x = tj * TILE
        y = ti * TILE
        na = g.ny
        nb = g.nx
    for m in range(x / 2, wp.min((x + TILE) / 2, na / 2)):
        for n in range(y, wp.min(y + TILE, nb)):
            flux_edge(s, g, axis, phase, rate, e, m, n)


@wp.kernel
def reset_soil(s: Soil, env_ids: wp.array(dtype=int), initial: wp.array2d(dtype=float),
               floor_z: float, material: wp.array2d(dtype=float)):
    idx, k = wp.tid()
    e = env_ids[idx]
    g = s.ground
    b = s.truck.bed
    i = k / g.ny
    j = k % g.ny
    if k < g.nx * g.ny:
        g.cells[e, i, j] = wp.vec4(initial[i, j], 0., 0., FREE)
        g.deposit[e, i, j] = 0.
    if k < b.nx * b.ny:
        b.cells[e, k / b.ny, k % b.ny] = wp.vec4(floor_z, 0., 0., FREE)
        b.deposit[e, k / b.ny, k % b.ny] = 0.
    if k < g.active.shape[1] * g.active.shape[2]:
        g.active[e, k / g.active.shape[2], k % g.active.shape[2]] = 1
        g.next_active[e, k / g.active.shape[2], k % g.active.shape[2]] = 0
    if k < b.active.shape[1] * b.active.shape[2]:
        b.active[e, k / b.active.shape[2], k % b.active.shape[2]] = 0
        b.next_active[e, k / b.active.shape[2], k % b.active.shape[2]] = 0
    if k < SLOTS:
        s.packet[e, k] = wp.vec4()
        s.velocity[e, k] = wp.vec3()
    if k < 10:
        s.ledger[e, k] = 0.
        s.sums[e, k] = 0.
    if k < 7:
        s.params[e, k] = material[idx, k]
    if k == 0:
        s.valid[e] = 0
        s.age[e] = 0
        s.last_p[e] = wp.vec3()
        s.last_R[e] = wp.mat33()
        s.last_v[e] = wp.vec3()
        s.accel[e] = wp.vec3()
        s.resistance[e] = wp.vec3()
        s.strain[e] = 0.
        s.load[e] = 0.
        s.weight[e] = wp.vec3()
        s.center[e] = wp.vec3()
        s.force[e] = wp.vec3()
        s.point[e] = wp.vec3()
        s.result[e] = wp.vec4()
        g.changed[e] = 1
        b.changed[e] = 1
