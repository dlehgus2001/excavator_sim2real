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
CONTACT_LENGTH = .024  # exchange of soil at a cheek during a pull or curl
HALF = float(B.width / 2)
INNER = float(B.inner_width / 2)
CAPACITY = float(B.capacity)
TIP = float(I.REAL_TIP_LEN_M)
SECTIONS = len(B.poly)
WIDTH = float(B.width)
MAX_DEPTH = float(I.REAL_SOIL_MAX_DEPTH_M)
MAX_SLEW_RATE = float(I.REAL_JOINT_MAX_VELOCITY["cab"])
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
SUM_COUNT = 17
(BANK, LOOSE, FAN, PEAK, DEPTH, PRESS, NORM, ADMIT, GATHER, PASS, SPREAD,
 HOLLOW, FILL, SPREAD_X, SPREAD_Y, LOW_RUN, RIDGE_RUN) = range(SUM_COUNT)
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
    flux_step: float
    rise_step: float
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
    faces: wp.array2d(dtype=wp.vec3)  # shared triangles in bucket coordinates
    sums: wp.array2d(dtype=float)
    # Long-lived totals include sub-microlitre increments on many edges.
    ledger: wp.array2d(dtype=wp.float64)
    # Per-environment state. The last pose uses valid=0 on reset/teleport.
    valid: wp.array(dtype=int)
    age: wp.array(dtype=int)
    last_p: wp.array(dtype=wp.vec3)
    last_R: wp.array(dtype=wp.mat33)
    last_v: wp.array(dtype=wp.vec3)
    accel: wp.array(dtype=wp.vec3)
    resistance: wp.array(dtype=wp.vec3)
    load: wp.array(dtype=float)
    load_locked: wp.array(dtype=wp.bool)  # IK transport only. Keep the payload and its weight until unloading.
    # A local patch of pending cut depth and redistribution weight.
    bounds: wp.array(dtype=wp.vec4)
    velocity_tip: wp.array(dtype=wp.vec3)
    strain: wp.array(dtype=wp.vec2)  # cutting plane compression and signed side shear (m)
    scratch: wp.array3d(dtype=wp.vec3)  # cut, windrow weight, low spot capacity
    packet: wp.array2d(dtype=wp.vec4)
    velocity: wp.array2d(dtype=wp.vec3)
    # Output fields for the rigid-body solver and monitor.
    force: wp.array(dtype=wp.vec3)
    point: wp.array(dtype=wp.vec3)
    flanks: wp.array2d(dtype=wp.vec4)  # +/- y: capacity, first moments in x,z, buried area
    sweep: wp.array(dtype=wp.vec3)  # two clearances, then signed fresh side travel
    stroke: wp.array(dtype=wp.vec3)  # same history along the grading stroke
    engaged: wp.array(dtype=float)  # opening immersed in the advancing bank
    drag: wp.array(dtype=float)  # signed sliding resistance of the moving soil
    side_force: wp.array(dtype=wp.vec3)
    side_point: wp.array(dtype=wp.vec3)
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
def sample_ground(g: Grid, e: int, x: float, y: float):
    # Beyond the finite earthwork plot there is level, firm ground.
    u = (x - g.x0) / g.dx - 0.5
    v = (y - g.y0) / g.dx - 0.5
    i = int(wp.floor(u))
    j = int(wp.floor(v))
    if i < 0 or j < 0 or i + 1 >= g.nx or j + 1 >= g.ny:
        return wp.vec4()
    a = wp.lerp(g.cells[e, i, j], g.cells[e, i + 1, j], u - float(i))
    b = wp.lerp(g.cells[e, i, j + 1], g.cells[e, i + 1, j + 1], u - float(i))
    return wp.lerp(a, b, v - float(j))


@wp.func
def height(g: Grid, e: int, x: float, y: float):
    return sample_ground(g, e, x, y)[0]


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
def bucket_moment(s: Soil, e: int, origin: wp.vec3):
    return (wp.cross(s.point[e] - origin, s.force[e] - s.side_force[e]) +
            wp.cross(s.side_point[e] - origin, s.side_force[e]) +
            wp.cross(s.center[e] - origin, s.weight[e]))


@wp.func
def window(g: Grid, p: wp.vec3, ix: int, iy: int, width: int):
    i, j = at(g, p[0], p[1])
    return i + ix - width / 2, j + iy - width / 2


@wp.func
def swept_slot(previous: wp.vec3, slip: float, advance: float, width: float):
    # A reversal first crosses the slot just made. Keep the two limits
    # of this slot over the local strip, then forget them as new soil
    # reaches the tool. Sub-mm backlash loads the spring but moves no dirt.
    elastic = .0006
    gap = previous * wp.exp(-advance / CONTACT_LENGTH)
    plus = gap[0] - slip
    minus = gap[1] + slip
    fresh = wp.max(0., -elastic - plus) - wp.max(0., -elastic - minus)
    return wp.vec3(wp.clamp(plus, -elastic, width), wp.clamp(minus, -elastic, width), fresh)


@wp.kernel
def prepare(s: Soil, p: wp.array(dtype=wp.vec3), rot: wp.array(dtype=wp.mat33), dt: float):
    e = wp.tid()
    for k in range(SUM_COUNT):
        s.sums[e, k] = 0.0
    s.flanks[e, 0] = wp.vec4()
    s.flanks[e, 1] = wp.vec4()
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
    # Separate the planar cut from the lateral sweep. Yaw alone must not
    # let the cutting edge mine the entire footprint at the slew speed.
    slip = wp.dot(d, ay)
    advance = wp.max(wp.length(d - slip * ay), wp.length(v - wp.dot(v, ay) * ay) * dt)
    s.bounds[e] = wp.vec4(left, right, wp.dot(u, low), advance)
    s.velocity_tip[e] = d / dt
    s.sweep[e] = swept_slot(s.sweep[e], slip, advance, wp.max(.016, s.ground.dx))
    along = wp.dot(d, u)
    s.stroke[e] = swept_slot(s.stroke[e], along, wp.length(d - along * u), .0006)
    # Flat passes are determined from real tool motion. Blend smoothly
    # into regular cutting on a plunge, a curl or entry into a deep bank.
    flat = wp.smoothstep(.68, .94, wp.abs(along) / wp.max(wp.length(d), 1.e-6))
    # Resolve engagement at the open mouth, even after the lowest
    # vertex has switched from the teeth to the heel. A cavity under
    # the heel must not release soil still entering over the cutting lip.
    lip = p[e] + rot[e] * LIP_A
    tooth = p[e] + rot[e] * s.profile[0]
    mouth = rot[e] * MOUTH
    ahead = u * wp.sign(wp.dot(mouth, u)) * .014
    depth = float(-FREE)
    opening = float(0.)
    for j in range(5):
        off = ay * (float(j - 2) * (.45 * HALF))
        edge = lip + off
        front = tooth + off + ahead
        level = wp.max(height(s.ground, e, edge[0], edge[1]), height(s.ground, e, front[0], front[1]))
        opening += .2 * wp.smoothstep(.004, .018, level - edge[2])
        if flat > 0.:
            q = s.point[e] + off
            q1 = q + u * (.012 * wp.sign(along))
            h0 = height(s.ground, e, q[0], q[1])
            h1 = height(s.ground, e, q1[0], q1[1])
            depth = wp.max(depth, wp.max(h0, h1) - q[2])
    # Follow the wedge briefly around the lip on a continuing scoop.
    # No retained entry on a flat sweep, an empty curl or an opening stroke.
    curl = float(0.)
    if s.valid[e] > 0:
        rate = wp.dot(wp.cross(s.last_R[e] * MOUTH, mouth), ay) / dt
        curl = wp.smoothstep(.18, .55, rate)
    entry = wp.min(1., wp.max(opening, s.engaged[e] * curl * wp.exp(-dt / .40)))
    s.engaged[e] = entry
    s.sums[e, PASS] = wp.sign(along) * flat * (1. - wp.smoothstep(.019, .040, depth)) * (1. - entry)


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
def arm_motion(command: wp.vec3, ay: wp.vec3, dt: float):
    # An FK difference across a slew step is a chord: its tiny radial
    # component isn't an arm command. Keep the original neutral band plus
    # the half angle of the largest possible swing in this interval.
    lateral = wp.dot(command, ay)
    planar = command - lateral * ay
    if wp.length(planar) < .004 + .5 * MAX_SLEW_RATE * dt * wp.abs(lateral):
        return wp.vec3()
    return planar


@wp.func
def wet_edge(a: wp.vec3, b: wp.vec3, u: wp.vec3, x: float, dx: float, h: float):
    # Signed line integral of positive submerged depth over the cell width.
    # Its derivative w.r.t. surface height is the fraction of wetted width.
    x0 = wp.dot(a, u) - x
    x1 = wp.dot(b, u) - x
    span = x1 - x0
    left = wp.max(-.5 * dx, wp.min(x0, x1))
    right = wp.min(.5 * dx, wp.max(x0, x1))
    if right <= left:
        return wp.vec2()
    d0 = h - wp.lerp(a[2], b[2], (left - x0) / span)
    d1 = h - wp.lerp(a[2], b[2], (right - x0) / span)
    peak = wp.max(d0, d1)
    if peak <= 0.:
        return wp.vec2()
    scale = wp.sign(span) * (right - left) / dx
    low = wp.min(d0, d1)
    if low < 0.:
        scale *= peak / (peak - low)
    return scale * wp.vec2(.5 * (peak + wp.max(0., low)), 1.)


@wp.func
def side_slice(s: Soil, e: int, p: wp.vec3, R: wp.mat33, ay: wp.vec3, u: wp.vec3,
               x: float, y: float, surface: float):
    step = s.sweep[e][2]
    if wp.abs(step) < 1.e-7:
        return 0.
    sign = wp.sign(step)
    dx = s.ground.dx
    width = wp.max(.016, dx)
    low = s.point[e][2] + sign * HALF * ay[2]
    if surface <= low:
        return 0.
    # Distribute a swept face over a small strip just inside the plate.
    distance = HALF - sign * (y + (.5 * (surface + low) - p[2]) * ay[2])
    covered = wp.max(0., distance - wp.abs(step))
    fresh = wp.min(distance, width) - covered
    if fresh <= 0.:
        return 0.
    # A centre ray misses a grazing tooth between two columns. Integrate
    # the actual cheek and one leading tooth over this column instead.
    h = surface - p[2] - sign * HALF * ay[2]
    cross_section = wp.vec2()
    a = R * s.profile[SECTIONS - 1]
    for k in range(1, SECTIONS):
        b = R * s.profile[k]
        cross_section += wet_edge(a, b, u, x, dx, h)
        a = b
    # Positive-y tooth faces have the opposite winding to the side outline.
    last = s.faces.shape[0] - 1
    # The tooth already includes its positive lateral offset.
    h = surface - p[2] + (1. - sign) * s.faces[last, 0][1] * ay[2]
    a = R * s.faces[last, 2]
    for k in range(3):
        b = R * s.faces[last, k]
        cross_section -= wet_edge(a, b, u, x, dx, h)
        a = b
    # Restore the part of this column already swept in preceding steps.
    # A fully wetted column is linear, a partly wetted one is locally linear.
    remaining = width - covered * wp.clamp(cross_section[1], 0., 1.)
    return wp.max(0., cross_section[0]) * fresh / wp.max(remaining, fresh)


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


@wp.func
def grade_strip(s: Soil, e: int, x: float, y: float, ay: wp.vec3, top: float,
                frontal: float, descent: float, skin: float, dt: float):
    # A narrow strip sweeps across a column in fractions, with a fixed
    # height at the low point of the blade or heel. A centre ray alone
    # misses crests at low speeds and leaves ridges between the teeth.
    mode = s.sums[e, PASS]
    if mode == 0. or wp.abs(y) > HALF:
        return frontal
    grade = wp.abs(mode)
    dx = s.ground.dx
    width = wp.max(.016, dx)
    ahead = wp.sign(mode) * (x - s.bounds[e][2])
    z = s.point[e][2] + y * ay[2]
    step = wp.abs(s.stroke[e][2])
    slice_h = float(0.)
    if step > 1.e-7:
        left = wp.max(0., .5 * width + ahead)
        right = wp.min(width, .5 * width + ahead + step)
        if right > left:
            slice_h = wp.max(0., top - z - skin) * (right - left) / right
        # A broad back plate can touch a crest ahead of its lowest point.
        slice_h = wp.max(slice_h, wp.min(frontal, descent))
    return wp.lerp(frontal, wp.min(slice_h, .24 * dt), grade)


@wp.kernel
def inspect_cut(s: Soil, pin: wp.array(dtype=wp.vec3), basis: wp.array(dtype=wp.mat33),
                intent: wp.array(dtype=wp.vec3), dt: float):
    e, ix, iy = wp.tid()
    p = pin[e]
    g = s.ground
    s.scratch[e, ix, iy] = wp.vec3()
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
    # A resting implement compresses a thin surface layer before it yields.
    skin = .003 if wp.length(arm_motion(intent[e], ay, dt)) == 0. else 0.
    lateral = side_slice(s, e, p, R, ay, u, x, y, cell[0] - skin)
    frontal = float(0.)
    descent = float(0.)
    z = p[2] + bottom
    if bottom < FREE:
        if z - cell[0] < 0.035:
            g.cells[e, i, j] = wp.vec4(cell[0], cell[1], cell[2], z)
        penetration = cell[0] - wp.max(z + skin, g.floor[i, j])
        # The command alone never excavates stationary soil. Sub-millimetre
        # jitter is elastic. Don't cut a receding face during lift-out.
        travel = limits[3] * wp.smoothstep(.002 * dt, .009 * dt, limits[3])
        if penetration > 0. and travel > 0.:
            old = s.last_p[e]
            orient = s.last_R[e]
            old_xy = xy + wp.vec3(p[0] - old[0], p[1] - old[1], 0.)
            old_ay = orient * wp.vec3(0., 1., 0.)
            prior = old[2] + underside(s.profile, orient, old_xy, old_ay)
            old_y = wp.dot(old_xy, old_ay) + (z - old[2]) * old_ay[2]
            if prior > z and wp.abs(old_y) <= HALF:
                frontal = wp.min(penetration, 3. * travel)
                descent = prior - z
    # Across a rolled blade the work plane follows the bucket, not the
    # world horizon. The plate normal projects onto the XY plane here.
    low_y = (y + (s.point[e][2] - p[2]) * ay[2]) / wp.max(.01, 1. - ay[2] * ay[2])
    planar = grade_strip(s, e, x, low_y, ay, cell[0], frontal, descent, skin, dt)
    a = wp.min(.72 * dt, wp.min(cell[0] - g.floor[i, j], wp.max(lateral, planar)))
    if a > 1.e-7:
        loose = wp.min(a, cell[1])
        bank = a - loose
        # Soil below the cutting lip slides past the teeth or under the
        # heel. The mouth has to enter the bank before it can collect any.
        lip_z = p[2] + (R * LIP_A)[2] + low_y * ay[2]
        local_cover = wp.smoothstep(.003, .018, cell[0] - lip_z)
        exposed = wp.max(s.engaged[e], local_cover * (1. - wp.abs(s.sums[e, PASS])))
        moving = (loose + bank * s.params[e, 4]) * wp.max(0., 1. - lateral / a)
        if exposed > 0.:
            wp.atomic_add(s.sums, e, ADMIT, moving * exposed)
        if exposed < 1. and s.sums[e, PASS] != 0.:
            spread = moving * (1. - exposed) * wp.abs(s.sums[e, PASS])
            wp.atomic_add(s.sums, e, SPREAD, spread)
            wp.atomic_add(s.sums, e, SPREAD_X, spread * x)
            wp.atomic_add(s.sums, e, SPREAD_Y, spread * low_y)
        wp.atomic_add(s.sums, e, BANK, bank)
        wp.atomic_add(s.sums, e, LOOSE, loose)
        s.scratch[e, ix, iy] = wp.vec3(a, 0., 0.)
        return
    if bottom < FREE:
        return
    # Displaced soil forms a windrow ahead of the cutting lip, with smaller
    # berms at the two sides. Don't pile into the occupied prism or truck.
    r = wp.sqrt(dx * dx + dy * dy)
    if r > 1.e-6 and r < 0.080:
        v = s.last_v[e] + 0.2 * intent[e]
        ahead = wp.dot(dx * u + dy * ay, v) / (r * wp.max(0.04, wp.length(v)))
        w = (1.0 - r / 0.080) * (0.15 + wp.pow(wp.max(ahead, 0.), 2.0))
        # The side berm travels with the leading cheek. Don't distribute
        # material equally into the newly cleared trail behind it.
        lateral_speed = wp.dot(v, ay)
        across = lateral_speed / wp.max(.004, wp.length(v))
        leading = wp.max(0., wp.sign(lateral_speed) * dy / r)
        w *= 1. - .97 * across * across * (1. - leading)
        w *= 1.0 / (1.0 + wp.max(0.0, cell[0] - s.point[e][2]) * 12.0)
        w *= 1. - .97 * wp.abs(s.sums[e, PASS])
        wp.atomic_add(s.sums, e, FAN, w)
        wp.atomic_max(s.sums, e, PEAK, w)
        s.scratch[e, ix, iy] = wp.vec3(0., w, 0.)


@wp.kernel
def spread_targets(s: Soil, pin: wp.array(dtype=wp.vec3), basis: wp.array(dtype=wp.mat33), dt: float):
    e, ix, iy = wp.tid()
    volume = s.sums[e, SPREAD]
    if volume <= 1.e-10:
        return
    # Centre the spreading stroke on the soil actually displaced. A flat
    # bucket back may contact the ground far ahead of its lowest vertex.
    p = pin[e]
    g = s.ground
    i, j = window(g, p, ix, iy, s.scratch.shape[1])
    if not inside(g, i, j) or g.floor[i, j] >= FREE:
        return
    state = s.scratch[e, ix, iy]
    if state[0] > 0.:
        return
    ay = basis[e] * wp.vec3(0., 1., 0.)
    u = wp.normalize(wp.vec3(ay[1], -ay[0], 0.))
    xy = wp.vec3(g.x0 + (float(i) + .5) * g.dx - p[0], g.y0 + (float(j) + .5) * g.dx - p[1], 0.)
    x = wp.dot(xy, u)
    y = (wp.dot(xy, ay) + (s.point[e][2] - p[2]) * ay[2]) / wp.max(.01, 1. - ay[2] * ay[2])
    mode = s.sums[e, PASS]
    ahead = wp.sign(mode) * (x - s.sums[e, SPREAD_X] / volume)
    offset = wp.abs(y - s.sums[e, SPREAD_Y] / volume)
    if ahead < -.028 or ahead > .089 or offset > .080 or wp.abs(y) > HALF + .012:
        return
    cell = g.cells[e, i, j]
    h = cell[0] + g.deposit[e, i, j]
    room = cell[3] - h
    if room <= 0.:
        return
    # Fill below the passing blade first. Only a small part can pass
    # under the edge into a depression directly behind it.
    along = wp.sign(mode) * (x - s.bounds[e][2])
    v = s.velocity_tip[e]
    slope = wp.clamp(v[2] / wp.max(.01, wp.abs(wp.dot(v, u))), -.30, .30)
    plane = s.point[e][2] + y * ay[2] + slope * along
    across = (1. - wp.smoothstep(.025, .080, offset)) * (1. - wp.smoothstep(HALF - .008, HALF + .012, wp.abs(y)))
    reach = wp.smoothstep(-.028, .014, ahead) * (1. - wp.smoothstep(.032, .089, ahead))
    space = across * reach * wp.clamp(plane - h, 0., wp.min(room, .17 * dt))
    if space > 0.:
        wp.atomic_add(s.sums, e, HOLLOW, space)
        wp.atomic_add(s.sums, e, LOW_RUN, space * wp.max(0., ahead))
    # Excess rolls ahead in a low berm. Keep enough headroom under the
    # shell for both transfers, including any earlier queued deposits.
    weight = state[1]
    if ahead > 0. and room >= space + .19 * dt:
        ridge = across * reach * wp.abs(mode) * (1. - wp.smoothstep(.002, .018, h - plane))
        weight += ridge
        wp.atomic_add(s.sums, e, FAN, ridge)
        wp.atomic_add(s.sums, e, RIDGE_RUN, ridge * ahead)
        wp.atomic_max(s.sums, e, PEAK, weight)
    s.scratch[e, ix, iy] = wp.vec3(0., weight, space)


@wp.func
def flank_depths(g: Grid, e: int, point: wp.vec3):
    # Signed distances to the free surface and to the intact bank under
    # the loose layer. Do not treat the truck pad or apron as a soil wall.
    u = (point[0] - g.x0) / g.dx
    v = (point[1] - g.y0) / g.dx
    i = int(wp.floor(u - .5))
    j = int(wp.floor(v - .5))
    if i < 0 or j < 0 or i + 1 >= g.nx or j + 1 >= g.ny:
        return wp.vec2(-1., -1.)
    if g.floor[int(u), int(v)] >= FREE:
        return wp.vec2(-1., -1.)
    c = sample_ground(g, e, point[0], point[1])
    return wp.vec2(c[0] - point[2], c[0] - point[2] - c[1])


@wp.func
def flank_integral(a: wp.vec3, b: wp.vec3, c: wp.vec3, da: float, db: float, dc: float,
                   gradient: float, bond: float):
    # Each vertex is (1,x,z), so integrating pressure gives force AND
    # its two first moments. Depth varies linearly over each triangle.
    if wp.max(da, wp.max(db, dc)) <= 0.:
        return wp.vec4()
    # Barycentric means <u^2> = 1/6, <uv> = 1/12 on a triangle.
    total = a + b + c
    full = (bond / 3. + gradient * (da + db + dc) / 12.) * total
    full += (gradient / 12.) * (da * a + db * b + dc * c)
    if wp.min(da, wp.min(db, dc)) >= 0.:
        return wp.vec4(full[0], full[1], full[2], 1.)
    # The zero-depth line cuts off a triangle with one vertex on its
    # own side of the surface. Keep the wet cap or subtract the dry cap.
    apex = a
    h = da
    u = b
    v = c
    du = db
    dv = dc
    if (da > 0.) != (db > 0.):
        if (da > 0.) == (dc > 0.):
            apex = b
            h = db
            u = a
            du = da
    else:
        apex = c
        h = dc
        v = a
        dv = da
    t = h / (h - du)
    r = h / (h - dv)
    area = t * r
    cap = apex + wp.lerp(apex, u, t) + wp.lerp(apex, v, r)
    load = area * ((bond / 3.) * cap + (gradient * h / 12.) * (cap + apex))
    if h <= 0.:
        load = full - load
        area = 1. - area
    return wp.vec4(load[0], load[1], load[2], area)


@wp.kernel
def inspect_flanks(s: Soil, pin: wp.array(dtype=wp.vec3), basis: wp.array(dtype=wp.mat33)):
    e, face, k = wp.tid()
    # Sample both actual sides, never the front cutting wedge. Use the
    # outer half-cell at each face so a cell already scraped out under the
    # bucket doesn't remove the untouched bank immediately beside it.
    a = s.faces[k, 0]
    b = s.faces[k, 1]
    c = s.faces[k, 2]
    sign = 1. - 2. * float(face)
    y = sign * a[1]
    a[1] = y
    b[1] = y
    c[1] = y
    R = basis[e]
    outward = R * wp.vec3(0., sign, 0.)
    p = pin[e] + .35 * s.ground.dx * wp.vec3(outward[0], outward[1], 0.)
    da = flank_depths(s.ground, e, p + R * a)
    db = flank_depths(s.ground, e, p + R * b)
    dc = flank_depths(s.ground, e, p + R * c)
    if wp.max(da[0], wp.max(db[0], dc[0])) <= 0.:
        return
    area = .5 * wp.abs(wp.cross(b - a, c - a)[1])
    # Integrate Kp*rho*g*depth + 2*c*sqrt(Kp) over just the submerged
    # metal. Remoulded material loses much of its cohesion and confinement.
    kp = s.params[e, 2]
    gradient = GRAVITY * s.params[e, 0] * kp
    bond = 2. * s.params[e, 1] * wp.sqrt(kp)
    va = wp.vec3(1., a[0], a[2])
    vb = wp.vec3(1., b[0], b[2])
    vc = wp.vec3(1., c[0], c[2])
    value = wp.vec4()
    if da[0] == da[1] and db[0] == db[1] and dc[0] == dc[1]:
        value = flank_integral(va, vb, vc, da[0], db[0], dc[0], gradient, bond)
    else:
        wet = flank_integral(va, vb, vc, da[0], db[0], dc[0], .60 * gradient, .15 * bond)
        bank = flank_integral(va, vb, vc, da[1], db[1], dc[1], .40 * gradient, .85 * bond)
        value = wet + wp.vec4(bank[0], bank[1], bank[2], 0.)
    wp.atomic_add(s.flanks, e, face, area * value)


@wp.func
def side_resistance(s: Soil, e: int, p: wp.vec3, R: wp.mat33, ay: wp.vec3, grip: float, dt: float):
    shear = s.strain[e][1]
    s.side_point[e] = p
    s.side_force[e] = wp.vec3()
    if s.valid[e] == 0:
        return 0.
    # Preserve the loaded face during elastic unloading. Switch to the
    # opposite side only after its actual motion has consumed that strain.
    direction = shear
    if wp.abs(direction) < 1.e-7:
        direction = wp.dot(s.velocity_tip[e], ay)
    for it in range(2):
        face = int(0)
        if direction < 0.:
            face = 1
        contact = s.flanks[e, face]
        limit = contact[0] + grip
        if limit < 1.e-5:
            shear = 0.
            direction = wp.dot(s.velocity_tip[e], ay)
            if (direction < 0.) == (face == 1):
                return 0.
            continue
        # The cheek and the loaded underside shear the same soil in
        # parallel. Use their stiffness-weighted point for both slip and
        # moment. Its local y coordinate is immaterial for a force along y.
        heel = wp.transpose(R) * (s.point[e] - p)
        scale = 1. / (.014 + contact[0] / 1750.)
        sole = grip / .006
        stiffness = scale * contact[0] + sole
        local_point = (1. / stiffness) * wp.vec3(scale * contact[1] + sole * heel[0], 0.,
                                                scale * contact[2] + sole * heel[2])
        offset = R * local_point
        delta = (p - s.last_p[e]) + (offset - s.last_R[e] * local_point)
        slip = wp.dot(delta, ay)
        # A pull or curl replaces the soil bearing on the cheek. Pure
        # lift already reduces the wet area and does not bring in new soil.
        fresh = delta - slip * ay
        advance = wp.length(fresh) - wp.max(0., fresh[2])
        trial = shear * wp.exp(-advance / CONTACT_LENGTH) + slip
        if (trial < 0.) != (face == 1):
            direction = trial
            continue
        stiffness = wp.min(2100., stiffness)
        strain = wp.clamp(trial, -limit / stiffness, limit / stiffness)
        resistance = stiffness * (strain + .025 * slip / dt)
        if face == 0:
            resistance = wp.clamp(resistance, 0., limit)
        else:
            resistance = wp.clamp(resistance, -limit, 0.)
        s.side_force[e] = -resistance * ay
        s.side_point[e] = p + offset
        return strain
    return 0.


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
    # Side loading must not open the other valves or drop the vertical
    # support of an embedded tool, even at full slew demand.
    move = arm_motion(intent, ay, dt)
    actual = s.velocity_tip[e]
    neutral = wp.length(move) == 0.
    if neutral:
        # A requested track speed is not the tool velocity on a slope or
        # during slip. Measure the moving chassis' effect at the bucket.
        move = actual - wp.dot(actual, ay) * ay
        move = wp.vec3(move[0], move[1], wp.min(move[2], 0.))
        move = move * wp.smoothstep(.008, .045, wp.length(move))
    speed = wp.length(move)
    direction = wp.normalize(move)
    side = wp.vec3(-u[1], u[0], 0.)
    lat = wp.dot(direction, side)
    fwd = wp.dot(direction, u)
    grade = wp.abs(s.sums[e, PASS])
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
        contact = q
        local_h = float(-FREE)
        softness = float(0.)
        # Lowest sampled shell clearance, including the teeth and the heel.
        for m in range(s.profile.shape[0]):
            a = x + R * s.profile[m]
            z = height(g, e, a[0], a[1])
            if a[2] - z < gap:
                gap = a[2] - z
                contact = a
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
        load *= 1.0 - 0.40 * softness
        # During grading only metal touching this local layer bears
        # pressure. A high bank at the far end of the tool's bounding box
        # cannot create a step load when a heel first grazes the surface.
        if grade > 0.:
            near = q + u * wp.sign(s.sums[e, PASS]) * wp.min(.006, .5 * g.dx)
            if near[2] - height(g, e, near[0], near[1]) < gap:
                contact = near
            xz = sample_ground(g, e, contact[0], contact[1])
            dg = wp.clamp(xz[0] - contact[2], 0., MAX_DEPTH)
            intact = wp.max(0., dg - xz[1])
            # Same intact / loose pressure split as on the side plates.
            skim = .5 * rho * GRAVITY * kp * (.60 * dg * dg + .40 * intact * intact)
            skim += 2. * cohesion * wp.sqrt(kp) * (.15 * dg + .85 * intact)
            d = wp.lerp(d, dg, grade)
            load = wp.lerp(load, skim, grade)
        load *= t * WIDTH / 12.0
        passive += load
        c_off += load * y
        depth += d * t / 12.0
        touch += t
        compression += t * wp.clamp(-gap, 0., .009) / 12.
    if passive > 1.e-6:
        s.point[e] += ay * (c_off / passive)
    blade = R * BLADE
    frontal = direction - lat * side
    face = wp.normalize(frontal)
    rake = wp.length(wp.cross(blade, face))
    area = 0.65 + 0.60 * rake
    scale = speed * wp.length(frontal) / (speed + I.REAL_SOIL_SPEED_EPS_M_S)
    up = wp.vec3(0., 0., 1.)
    normal = up - face[2] * face
    raw = passive * scale * (1.0 - wp.max(0., face[2])) * (
        I.REAL_SOIL_NORMAL_RATIO * normal - area * face)
    # A narrow tooth initially bears on only a fraction of the projected
    # pressure area. A curled bucket resting on its heel mobilises more.
    tooth = p[2] + (R * s.profile[0])[2] - s.point[e][2]
    bearing = .43 + .42 * wp.smoothstep(.002, .045, tooth)
    raw = wp.vec3(raw[0], raw[1], wp.min(raw[2], bearing * passive))
    previous = s.resistance[e]
    previous -= side * wp.dot(previous, side)
    strain = s.strain[e][0]
    # The compacted surface continues to support the tool on a reversal
    # until it lifts off. This load is independent of the commanded motion.
    limit = bearing * passive
    spring = 5200. * compression
    rate = actual[2] * (touch / 12.)
    support = wp.clamp(spring - 85. * rate, 0., .70 * limit)
    # On extraction, relax stored cutting pressure by actual motion.
    # Switching directly from a stalled cut to lift must not release the
    # entire wedge in one frame while the bucket is still buried.
    lift = wp.smoothstep(.35, .78, face[2])
    hold_weight = 1. if neutral else lift
    hold = float(0.)
    if hold_weight > 0.:
        # Static bearing and rate-dependent resistance have separate
        # limits. Do not carry transient overpressure into the static load.
        spring = wp.clamp(previous[2], wp.min(spring, .70 * limit), 1.25 * limit)
        bearing_force = wp.clamp(spring - 140. * rate, 0., (1.25 + .65 * lift) * limit)
        support = wp.lerp(support, bearing_force, hold_weight)
        prior = wp.dot(previous, u)
        hold = wp.clamp(prior - 2800. * wp.dot(actual, u) * dt, -.75 * passive, .75 * passive)
        if not neutral:
            # A new opposing load cannot exceed the current cutting yield.
            bound = wp.dot(raw, u)
            hold = wp.clamp(hold, wp.min(0., wp.min(prior, bound)), wp.max(0., wp.max(prior, bound)))
            # Release over 10 mm of upward travel, regardless of step rate.
            hold *= wp.exp(-wp.max(actual[2], 0.) * dt / .010)
    supported = wp.lerp(wp.max(previous[2], 0.), support, 1. - wp.exp(-dt / .021))
    F = hold * u + supported * up
    if hold_weight == 1.:
        strain *= wp.exp(-dt / .075)
    else:
        # The passive wedge is elasto-plastic. Its force increases with
        # actual compression while intent supplies the cutting direction.
        # A velocity-dependent term opposes closure immediately to avoid
        # feeding a delayed peak pressure back into a reversing tool.
        axis = wp.normalize(raw)
        close = -wp.dot(actual, axis)
        yield_force = wp.length(raw)
        if wp.dot(previous, axis) < 0.:
            strain = 0.
        stiffness = 3500.
        strain = wp.clamp(strain + dt * close, 0., yield_force / stiffness)
        pressure = wp.clamp(stiffness * strain + 55. * close, 0., yield_force)
        active = wp.lerp(previous, axis * pressure, 1. - wp.exp(-dt / .014))
        # Discard residual pressure that would drive a reversed command.
        if wp.dot(active, face) > 0.:
            active = wp.vec3()
        active = wp.vec3(active[0], active[1], wp.max(supported, active[2]))
        F = wp.lerp(active, F, hold_weight)
    if touch < 1.e-4 or (depth <= 1.e-6 and compression <= 1.e-6):
        F = wp.vec3()
        strain = 0.
    # A broad heel bears on soil even when both cheeks clear a ridge.
    # Bound its shear capacity by the local pressure and friction angle.
    # No extra bearing patch while only the tooth tips are touching.
    grip = passive * (kp - 1.) / (2. * wp.sqrt(kp)) * wp.smoothstep(.002, .014, tooth)
    shear = side_resistance(s, e, p, R, ay, grip, dt)
    s.strain[e] = wp.vec2(strain, shear)
    s.resistance[e] = F
    s.force[e] = F + s.side_force[e]
    s.sums[e, DEPTH] = depth
    s.sums[e, PRESS] = passive


@wp.func
def grading_drag(s: Soil, e: int, R: wp.mat33, spread: float, fill: float, windrow: float, dt: float):
    # Estimate sliding work from volume times the mean distance that the
    # loose material travelled in front of the blade. A flat back can push
    # a substantial roll of soil even with almost no local penetration.
    mode = s.sums[e, PASS]
    previous = s.drag[e]
    s.drag[e] = 0.
    if mode == 0. or (spread <= 0. and (wp.abs(previous) < 1.e-7 or s.sums[e, DEPTH] <= 1.e-6)):
        return
    distance = fill * s.sums[e, LOW_RUN] / wp.max(1.e-9, s.sums[e, HOLLOW])
    ridge = wp.clamp(spread - fill, 0., windrow)
    distance += ridge * s.sums[e, RIDGE_RUN] / wp.max(1.e-9, s.sums[e, FAN])
    # Invert Kp = tan²(45° + phi/2) for the soil friction coefficient.
    kp = s.params[e, 2]
    mu = (kp - 1.) / (2. * wp.sqrt(kp))
    work = distance * mu * GRAVITY * s.params[e, 0] / s.params[e, 4]
    ay = R * wp.vec3(0., 1., 0.)
    sign = wp.sign(mode)
    along = sign * wp.normalize(wp.vec3(ay[1], -ay[0], 0.))
    step = wp.abs(wp.dot(s.velocity_tip[e], along)) * dt
    # Average over a short length of stroke. Never convert cell-scale
    # volume changes into an unbounded force at vanishing tool velocity.
    prior = wp.max(0., previous * sign)
    alpha = 1. - wp.exp(-step / .010)
    drag = wp.lerp(prior, work / wp.max(.00001, step), alpha)
    if spread <= 0.:
        drag *= wp.exp(-dt / .045)
    s.drag[e] = sign * drag
    # Local earth pressure already supplies part or all of the drag.
    # The difference only opposes actual motion, never a lever demand.
    add = wp.max(0., drag + wp.dot(s.resistance[e], along))
    s.force[e] = s.force[e] - along * add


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
    # Side plates displace their share of a cut even when the open mouth
    # faces directly into the bank. Only the clear width can admit soil.
    capture = (INNER / HALF) * wp.smoothstep(0.01, 0.38, into)
    room = 0.0 if s.load_locked[e] else wp.max(0.0, CAPACITY + s.params[e, 6] - s.load[e])
    # First spread the material that cannot enter the mouth into low
    # spots within the sweep. Excess and side flow form a windrow.
    accessible = wp.min(moved, s.sums[e, ADMIT] * area)
    space = s.sums[e, HOLLOW] * area
    fill = wp.min(space, wp.min(moved - accessible, s.sums[e, SPREAD] * area))
    rest = moved - fill
    take = wp.min(accessible * capture, room)
    max_push = .19 * dt * area * s.sums[e, FAN] / wp.max(1.e-9, s.sums[e, PEAK])
    excluded = rest - accessible
    if excluded > max_push:
        take = wp.min(take, max_push * accessible / excluded)
    windrow = wp.min(rest - take, max_push)
    # A blocked windrow reduces the whole cut proportionally. No sink
    # may receive soil from a slice still left in the ground.
    fraction = float(1.)
    if take + windrow < rest:
        fraction = (take + windrow) / rest
    fill *= fraction
    push = windrow + fill
    grading_drag(s, e, R, s.sums[e, SPREAD] * area * fraction, fill, windrow, dt)
    bank *= fraction
    loose *= fraction
    s.load[e] += take
    s.ledger[e, CUT_BANK] += wp.float64(bank)
    s.ledger[e, CUT_LOOSE] += wp.float64(loose)
    s.ledger[e, SWELL] += wp.float64(bank * (swell - 1.))
    s.ledger[e, TAKEN] += wp.float64(take)
    s.ledger[e, PUSHED] += wp.float64(push)
    s.sums[e, NORM] = fraction
    s.sums[e, GATHER] = windrow / (area * wp.max(1.e-9, s.sums[e, FAN]))
    s.sums[e, FILL] = fill / wp.max(1.e-15, space)
    s.result[e] = wp.vec4(s.sums[e, DEPTH], take, push, 0.)


@wp.kernel
def move_cut(s: Soil, pin: wp.array(dtype=wp.vec3)):
    e, ix, iy = wp.tid()
    a = s.scratch[e, ix, iy]
    dh = a[1] * s.sums[e, GATHER] + a[2] * s.sums[e, FILL] - a[0] * s.sums[e, NORM]
    if dh == 0.0:
        return
    g = s.ground
    i, j = window(g, pin[e], ix, iy, s.scratch.shape[1])
    # Share the receiving column with loose material already falling or
    # squeezed out by a track. No volume is clipped at the destination.
    if dh > 0.:
        g.deposit[e, i, j] += dh
        wake(g, e, i, j)
        return
    z = g.cells[e, i, j]
    # Partial cuts are partial *area* of the sampled slice. Remove the
    # same fraction of loose and intact volume as recorded in cut_balance.
    loose = z[1] - s.sums[e, NORM] * wp.min(z[1], a[0])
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
    if s.load[e] > 0.0 and clear and not s.load_locked[e]:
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
            s.ledger[e, SPILLED] += wp.float64(out)
            a0 = s.result[e]
            s.result[e] = wp.vec4(a0[0], a0[1], a0[2], out)
    s.weight[e] = wp.vec3(0., 0., -GRAVITY * s.load[e] * s.params[e, 0] / s.params[e, 4])
    s.last_R[e] = R
    s.last_p[e] = p
    s.valid[e] = wp.min(2, s.valid[e] + 1)


@wp.func
def land(g: Grid, e: int, x: float, y: float, volume: float, speed: float):
    # Spread each packet in proportion to its linear size. A fixed cell
    # count would change the physical impact radius at a coarser resolution.
    # Renormalise the footprint against walls and the boundary.
    i, j = at(g, x, y)
    radius = wp.min(I.REAL_SOIL_SPILL_R_M, .009 + 1.6 * wp.pow(volume, 1. / 3.))
    # [SIM] Faster impacts spread further. Favour the downhill part of
    # the footprint to keep a stream hitting a cut edge from stacking on
    # the high rim. Read only the pre-impact surface throughout both passes.
    radius += .016 * wp.clamp(speed, 0., 2.5)
    level = height(g, e, x, y)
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
                    w *= wp.clamp(1. + (level - c[0]) / .012, .025, 8.)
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
                if land(bed, e, uv[0], uv[1], vol, -v[2]):
                    wp.atomic_add(s.ledger, e, BOXED, wp.float64(vol))
                    vol = 0.
                    break
        else:
            gx, gy = at(g, p[0], p[1])
            if not inside(g, gx, gy):
                if p[2] <= 0.:
                    wp.atomic_add(s.ledger, e, LOST, wp.float64(vol))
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
                if land(g, e, p[0], p[1], vol, -v[2]):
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
    if land(s.ground, e, x[0], x[1], vol, 0.):
        wp.atomic_add(s.ledger, e, OVERFLOW, wp.float64(vol))
        b.cells[e, i, j] = wp.vec4(a[0] - dh, wp.max(0., a[1] - dh), 0., FREE)
        wake(b, e, i, j)


@wp.kernel
def activate(g: Grid):
    e, i, j = wp.tid()
    g.active[e, i, j] = wp.max(g.active[e, i, j] - 1, g.next_active[e, i, j])
    g.next_active[e, i, j] = 0


@wp.func
def settle_cell(g: Grid, e: int, i: int, j: int):
    pending = g.deposit[e, i, j]
    if pending != 0.:
        c = g.cells[e, i, j]
        # Short settling queue prevents multiple simultaneous impacts from
        # creating a one-frame column. Residue stays in the volume ledger.
        dh = wp.min(pending, wp.min(g.rise_step, wp.max(c[3] - c[0], 0.)))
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
    floor = g.floor[i, j]
    if floor >= FREE or g.floor[a, b] >= FREE:
        return
    pending = g.deposit[e, a, b]
    incoming = g.deposit[e, i, j]
    excess = hi[0] - lo[0] - pending - run * s.params[e, 3]
    # A short burst of impacts can overfill one small pocket. Material
    # still in motion follows the slope of the combined loose surface,
    # before it can harden into an isolated vertical column. The paired
    # cells already own this volume, so it must not swell a second time.
    if incoming > 0.:
        slip = wp.min(incoming, blend * (incoming + excess))
        slip = wp.min(slip, lo[3] - lo[0] - pending)
        if slip > 1.e-7:
            g.deposit[e, i, j] = incoming - slip
            pending += slip
            g.deposit[e, a, b] = pending
            wake(g, e, i, j)
            wake(g, e, a, b)
            excess -= slip
    if excess < 2.e-6:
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
    # A high loose bank moves faster than a shallow slope. The six
    # incoming edges share one cap per column, including queued impacts.
    # Debit sources now and settle the loose layer after the last pass.
    limit = wp.min(g.rise_step, 5.41421356 * g.flux_step)
    budget = wp.max(0., wp.min(limit, lo[3] - lo[0]) - pending)
    speed = g.flux_step * wp.sqrt(1. + avail / g.dx) * g.dx / run
    room = wp.min(budget, speed)
    dh = wp.min(dh, wp.min(loose, room) + wp.max(0., room - loose) / swell)
    if dh <= 1.e-7:
        return
    extra = wp.max(0., dh - loose) * (swell - 1.0)
    if extra > 0.:
        wp.atomic_add(s.ledger, e, SWELL, wp.float64(extra * g.dx * g.dx))
    gain = dh + extra
    g.cells[e, i, j] = wp.vec4(hi[0] - dh, wp.max(0., hi[1] - dh), hi[2] * wp.max(0., 1. - dh * 100.), hi[3])
    g.deposit[e, a, b] = pending + gain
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
    d = (g.cells[e, i, j][0] + g.deposit[e, i, j]) - (g.cells[e, a, b][0] + g.deposit[e, a, b])
    if wp.abs(d) > run * s.params[e, 3]:
        if d > 0.:
            transfer(s, g, e, i, j, a, b, run, rate)
        else:
            transfer(s, g, e, a, b, i, j, run, rate)


@wp.kernel
def compact_tiles(s: Soil, g: Grid):
    # Include both ends of every active edge. Either endpoint can be the
    # receiving tile, which must settle incoming flux in this same step.
    e, i, j = wp.tid()
    nx = g.active.shape[1] - 1
    ny = g.active.shape[2] - 1
    xp = wp.min(i + 1, nx)
    xm = wp.max(i - 1, 0)
    yp = wp.min(j + 1, ny)
    ym = wp.max(j - 1, 0)
    dy = 1 - 2 * (s.age[e] % 2)
    if (g.active[e, i, j] | g.active[e, xp, j] | g.active[e, xm, j] |
            g.active[e, i, yp] | g.active[e, i, ym] |
            g.active[e, xp, wp.clamp(j + dy, 0, ny)] | g.active[e, xm, wp.clamp(j - dy, 0, ny)]) > 0:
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
        s.ledger[e, k] = wp.float64(0.)
    if k < SUM_COUNT:
        s.sums[e, k] = 0.
    if k < 7:
        s.params[e, k] = material[idx, k]
    if k == 0:
        s.valid[e] = 0
        s.age[e] = 0
        s.load_locked[e] = False
        s.last_p[e] = wp.vec3()
        s.last_R[e] = wp.mat33()
        s.last_v[e] = wp.vec3()
        s.accel[e] = wp.vec3()
        s.resistance[e] = wp.vec3()
        s.flanks[e, 0] = wp.vec4()
        s.flanks[e, 1] = wp.vec4()
        s.sweep[e] = wp.vec3()
        s.stroke[e] = wp.vec3()
        s.engaged[e] = 0.
        s.drag[e] = 0.
        s.side_force[e] = wp.vec3()
        s.side_point[e] = wp.vec3()
        s.strain[e] = wp.vec2()
        s.load[e] = 0.
        s.weight[e] = wp.vec3()
        s.center[e] = wp.vec3()
        s.force[e] = wp.vec3()
        s.point[e] = wp.vec3()
        s.result[e] = wp.vec4()
        g.changed[e] = 1
        b.changed[e] = 1
