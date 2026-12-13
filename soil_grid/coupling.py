"""Device-side contact between independent five-link machines and their local grids.

For use with link transforms in real_shape.LINKS order. The rigid solver owns
the poses. Only external wrenches go back to it, in world axes and SI units.
"""
import warp as wp

from excavator_core.real_shape import LINKS
from .kernels import Soil
from .tracks import TrackContact, Tracks

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _read_links(tf: wp.array3d(dtype=float), origins: wp.array(dtype=wp.vec3),
                tr: Tracks, age: wp.array(dtype=int), dt: float, prior_v: wp.array(dtype=wp.vec3),
                prior_w: wp.array(dtype=wp.vec3), pin: wp.array(dtype=wp.vec3), rotation: wp.array(dtype=wp.mat33)):
    e = wp.tid()
    last = tr.p[e, 0]
    prev = tr.R[e, 0]
    for j in range(5):
        tr.p[e, j] = wp.vec3(tf[e, j, 0], tf[e, j, 1], tf[e, j, 2]) - origins[e]
        q = wp.quat(tf[e, j, 3], tf[e, j, 4], tf[e, j, 5], tf[e, j, 6])
        tr.R[e, j] = wp.quat_to_matrix(q)
    pin[e] = tr.p[e, 4]
    rotation[e] = tr.R[e, 4]
    # Match the interactive contact input: differentiate the base COM,
    # average over two steps except for yaw. Never differentiate a reset.
    v = wp.vec3()
    w = wp.vec3()
    if age[e] > 0:
        r = tr.R[e, 0]
        delta = r * wp.transpose(prev)
        v = (tr.p[e, 0] - last + (r * tr.com[0] - prev * tr.com[0])) / dt
        w = wp.vec3(delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0], delta[1, 0] - delta[0, 1]) * (.5 / dt)
        tr.v[e] = .5 * (prior_v[e] + v)
        avg = .5 * (prior_w[e] + w)
        tr.omega[e] = wp.vec3(avg[0], avg[1], w[2])
    else:
        tr.v[e] = v
        tr.omega[e] = w
    prior_v[e] = v
    prior_w[e] = w


@wp.kernel
def _wrenches(s: Soil, tr: Tracks, tf: wp.array3d(dtype=float), forces: wp.array2d(dtype=wp.vec3),
              torques: wp.array2d(dtype=wp.vec3), points: wp.array2d(dtype=wp.vec3)):
    e = wp.tid()
    for j in range(5):
        points[e, j] = wp.vec3(tf[e, j, 0], tf[e, j, 1], tf[e, j, 2])
    forces[e, 0] = tr.reaction[e]
    torques[e, 0] = tr.torque[e]
    forces[e, 1] = tr.upper_force[e]
    torques[e, 1] = tr.upper_torque[e]
    # Cutting pressure and weight act at different points on the bucket.
    pin = tr.p[e, 4]
    forces[e, 4] = s.force[e] + s.weight[e]
    torques[e, 4] = wp.cross(s.point[e] - pin, s.force[e]) + wp.cross(s.center[e] - pin, s.weight[e])


class WorksiteContact:
    """Map Warp articulation tensors to an existing SoilBatch. No device readback.

    Origins are world translations, one wp.vec3 per site in tensor row order.
    Set batch.intent (commanded tip velocity in world axes, m/s) and belts
    (left/right m/s) before each step. Outputs are suitable for PhysX
    apply_forces_and_torques_at_position with global coordinates enabled.
    """

    def __init__(self, batch, origins):
        if origins.shape != (batch.n,) or origins.dtype != wp.vec3 or origins.device != batch.device:
            raise ValueError("expected one vec3 origin per site on the soil device")
        self.batch, self.origins = batch, origins
        self.tracks = batch.tracks or TrackContact(batch)
        self.belts = self.tracks.tr.belt
        self._v = wp.zeros(batch.n, dtype=wp.vec3, device=batch.device)
        self._w = wp.zeros_like(self._v)
        self.forces = wp.zeros((batch.n, len(LINKS)), dtype=wp.vec3, device=batch.device)
        self.torques = wp.zeros_like(self.forces)
        self.points = wp.zeros_like(self.forces)

    def step(self, transforms):
        """Read [sites, 5, 7] world xyz and quaternion xyzw and advance one fixed step."""
        b, tr = self.batch, self.tracks.tr
        if transforms.shape != (b.n, len(LINKS), 7) or transforms.device != b.device:
            raise ValueError("link transforms must match the site count, links and device")
        wp.launch(_read_links, b.n, inputs=[transforms, self.origins, tr, b.s.age, b.dt, self._v, self._w,
                                            b.pin, b.rotation], device=b.device)
        b.step()
        wp.launch(_wrenches, b.n, inputs=[b.s, tr, transforms, self.forces, self.torques, self.points], device=b.device)
