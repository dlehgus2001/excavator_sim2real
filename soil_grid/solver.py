"""Batched, render-independent PC490 earthwork solver and single-scene bridge."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import tempfile

import numpy as np
import warp as wp

from excavator_core import interface as I, real_shape as shape, soil_height as SH
from . import kernels as k


def configure_warp():
    """Work around NVRTC/LLVM paths with non-ASCII Windows profile names."""
    if os.name == "nt":
        if not tempfile.gettempdir().isascii():
            wp.config.use_precompiled_headers = False
        cache = str(wp.config.kernel_cache_dir or "")
        if not cache.isascii() or (not cache and not os.getenv("WARP_CACHE_PATH") and not str(Path.home()).isascii()):
            base = Path(tempfile.gettempdir())
            if not str(base).isascii():
                base = Path(os.environ["PUBLIC"]) / "excavator_urdf_view"
            wp.config.kernel_cache_dir = str(base / "warp")
    wp.init()


def make_site(kind: str, res=I.REAL_SOIL_RES_M):
    """Use the original worksite and targets, with soil under the whole machine."""
    site = SH.make_site(kind, res=res)
    site.pad = None
    site.field.floor[~site.blocked] = site.rigid_floor_z
    return site


def material_row(p: SH.SoilParams):
    tangent = np.tan(np.radians(p.repose_deg))
    kp = np.tan(np.radians(45. + p.friction_deg * .5)) ** 2
    return np.array([p.density, p.cohesion_pa, kp, tangent, p.swell, p.stand_height,
                     k.B.heap_volume(tangent)], np.float32)


@lru_cache(maxsize=1)
def _side_faces():
    """Shared quadrature mesh of one cheek and the five leading tooth faces.

    The normal is the local y axis. The opposite cheek and opposite tooth
    faces are mirror images. Use the open side profile, excluding the empty
    space between the heel of the teeth and the tips.
    """
    outline = shape.bucket_side_profile()
    todo = list(outline[shape.triangulate(outline)])
    faces = []
    while todo:
        triangle = todo.pop()
        lengths = np.linalg.norm(triangle - np.roll(triangle, -1, axis=0), axis=1)
        # Subdivide the original concave profile once on the host. The
        # terrain is interpolated locally over each small triangle.
        if lengths.max() > .025:
            a, b, c = np.roll(triangle, -int(lengths.argmax()), axis=0)
            m = .5 * (a + b)
            todo.extend((np.array([a, m, c]), np.array([m, b, c])))
        else:
            faces.append(np.insert(triangle, 1, k.HALF, axis=1))
    # Use the triangular ends of the original tooth meshes. The shanks
    # extend inside the wrap, so trim them at the cutting edge.
    vertices, indices = shape.bucket_parts()["teeth"]
    triangles = vertices[indices]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    tip, root = k.B.poly[:2]
    axis = root - tip
    for wedge in triangles[normal[:, 1] > 0.]:
        v = wedge[:, [0, 2]] - tip
        t = (v @ axis) / (axis @ axis)
        wedge[:, [0, 2]] = tip + v / np.maximum(1., t[:, None])
        faces.append(wedge)
    return np.asarray(faces, dtype=np.float32)


def _grid(field, floor, n, device, dt):
    g = k.Grid()
    g.nx, g.ny = field.shape
    g.dx, g.x0, g.y0 = field.res, field.x0, field.y0
    # [SIM] Gravity-driven yield per face. Four axial and two diagonal
    # transfers together can raise a 1 cm column by at most 6.4 mm at 60 Hz.
    g.flux_step = .225 * dt * float(np.sqrt(k.GRAVITY * field.res))
    g.rise_step = I.REAL_SOIL_SPILL_MAX_RISE_M * dt * I.PHYSICS_HZ
    g.cells = wp.zeros((n, g.nx, g.ny), dtype=wp.vec4, device=device)
    g.floor = wp.array(floor, dtype=float, device=device)
    g.deposit = wp.zeros((n, g.nx, g.ny), dtype=float, device=device)
    tiles = tuple((i + k.TILE - 1) // k.TILE for i in field.shape)
    g.active = wp.zeros((n, *tiles), dtype=int, device=device)
    g.next_active = wp.zeros_like(g.active)
    g.work = wp.empty(g.active.size if device.is_cuda else 1, dtype=wp.vec3i, device=device)
    g.size = wp.zeros(1, dtype=int, device=device)
    g.changed = wp.zeros(n, dtype=int, device=device)
    return g


class SoilBatch:
    """One worksite layout, N independent excavations. Handles stay on device.

    Write pin [N,3], rotation [N,3,3] and intent [N,3] in environment-local
    world coordinates. step() updates state in place, with no render, device
    readback or Python loop over the environments.
    """

    def __init__(self, count=1, site="trench", material="default", device="cpu",
                 dt=1. / I.PHYSICS_HZ, res=I.REAL_SOIL_RES_M):
        configure_warp()
        self.device = wp.get_device(device)
        self.n, self.dt = int(count), float(dt)
        if self.n < 1 or not 0.0 < self.dt <= 1.0 / 30:
            raise ValueError("need a positive batch size and dt in (0, 1/30]")
        self.site = make_site(site, res=res) if isinstance(site, str) else site
        f, box = self.site.field, self.site.box
        if box is None or self.site.kind not in ("cut", "trench") or self.site.pad is not None:
            raise ValueError("use soil_grid.solver.make_site('cut' or 'trench')")
        self.s = s = k.Soil()
        s.ground = _grid(f, np.where(self.site.blocked, k.FREE, f.floor), self.n, self.device, self.dt)
        s.truck.bed = _grid(box.field, box.field.floor, self.n, self.device, self.dt)
        s.truck.origin = wp.vec2(*box.origin)
        s.truck.axis = wp.vec2(*box.axis)
        s.truck.rim = box.rim("back")
        s.truck.front = box.rim("front")
        s.truck.wall = box.wall
        s.truck.canopy = box.canopy
        b = k.B
        profile = np.c_[b.poly[:, 0], np.zeros(len(b.poly)), b.poly[:, 1]]
        s.profile = wp.array(profile, dtype=wp.vec3, device=self.device)
        s.faces = wp.array(_side_faces(), dtype=wp.vec3, device=self.device)
        self.initial = wp.array(self.site.h0, dtype=float, device=self.device)

        def buf(dtype, *shape):
            return wp.zeros((self.n, *shape), dtype=dtype, device=self.device)

        self.pin, self.rotation, self.intent = buf(wp.vec3), buf(wp.mat33), buf(wp.vec3)
        s.params = buf(float, 7)
        s.sums, s.ledger = buf(float, k.SUM_COUNT), buf(wp.float64, 10)
        s.valid, s.age = buf(int), buf(int)
        s.last_p, s.last_R = buf(wp.vec3), buf(wp.mat33)
        s.last_v, s.accel, s.resistance = buf(wp.vec3), buf(wp.vec3), buf(wp.vec3)
        s.load, s.strain = buf(float), buf(wp.vec2)
        s.load_locked = buf(wp.bool)
        s.bounds, s.velocity_tip = buf(wp.vec4), buf(wp.vec3)
        self.window = 2 * int(np.ceil((np.hypot(I.REAL_TIP_LEN_M, k.HALF) + .08) / f.res)) + 1
        s.scratch = buf(wp.vec3, self.window, self.window)
        s.packet, s.velocity = buf(wp.vec4, k.SLOTS), buf(wp.vec3, k.SLOTS)
        s.force, s.point = buf(wp.vec3), buf(wp.vec3)
        s.flanks = buf(wp.vec4, 2)
        s.sweep, s.stroke = buf(wp.vec3), buf(wp.vec3)
        s.engaged, s.drag = buf(float), buf(float)
        s.side_force, s.side_point = buf(wp.vec3), buf(wp.vec3)
        s.weight, s.center = buf(wp.vec3), buf(wp.vec3)
        s.result = buf(wp.vec4)
        self.ids = wp.array(np.arange(self.n, dtype=np.int32), device=self.device)
        self.tracks = None
        self._record = self._plan = None
        self.material = material
        self.reset()

    def _launch(self, kernel, dim, *args):
        if self._record is not None:
            cmd = wp.launch(kernel, dim=dim, inputs=list(args), device=self.device, record_cmd=True)
            self._record.append(cmd)
            cmd.launch()
        else:
            wp.launch(kernel, dim=dim, inputs=list(args), device=self.device)

    def reset_device(self, ids, materials):
        """Device-resident reset. ids must be unique and in [0,N), rows [len(ids),7]."""
        if len(ids):
            extent = max(self.initial.size, self.site.box.field.h.size, k.SLOTS)
            self._launch(k.reset_soil, (len(ids), extent), self.s, ids, self.initial,
                         self.site.box.floor_z, materials)
            if self.tracks is not None:
                self.tracks.reset(ids)

    def reset(self, env_ids=None, material=None):
        ids = self.ids
        if env_ids is not None:
            x = np.asarray(env_ids).reshape(-1)
            if x.size == 0:
                return
            if x.dtype.kind not in "iu" or x.min() < 0 or x.max() >= self.n or len(np.unique(x)) != len(x):
                raise ValueError("reset ids must be distinct environment indices")
            ids = wp.array(x, dtype=int, device=self.device)
        m = self.material if material is None else material
        if isinstance(m, str):
            m = SH.SoilParams.from_name(m)
        if isinstance(m, SH.SoilParams):
            rows = np.tile(material_row(m), (len(ids), 1))
        else:
            if env_ids is not None and material is None:
                # Restore each site's original material on a partial reset.
                m = [m[i] for i in x]
            if len(m) != len(ids):
                raise ValueError("one material per reset environment required")
            rows = np.stack([material_row(SH.SoilParams.from_name(v)) for v in m])
        self.reset_device(ids, wp.array(rows, dtype=float, device=self.device))

    def _relax(self, g):
        self._launch(k.activate, g.active.shape, g)
        # Symmetric split fluxes. Alternate edge order to avoid a persistent
        # slope bias or a directional checkerboard at rest.
        rate = min(0.45, 20. * self.dt)
        kernel, dim, args = k.slump_tiles, g.active.shape, ()
        if self.device.is_cuda:
            g.size.zero_()
            self._launch(k.compact_tiles, g.active.shape, self.s, g)
            stride = min(g.active.size, max(256, self.n * 32))
            kernel, dim, args = k.slump_queued, (stride, k.TILE ** 2 // 2), (stride,)
        for axis in (0, 1, 2):
            for phase in (0, 1):
                self._launch(kernel, dim, self.s, g, axis, phase, rate if axis != 2 else rate * .70, *args)
        if self.device.is_cuda:
            self._launch(k.settle_queued, (stride, k.TILE ** 2), g, stride)
        else:
            self._launch(k.settle, g.cells.shape, g)

    def step(self):
        if not self.device.is_cpu:
            self._advance()
            return
        # Reuse the arguments of the fixed CPU pipeline between frames.
        # Resets use their own ids/material buffers and are never recorded.
        if self._plan is None or self._plan[0] is not self.tracks:
            self._record = []
            try:
                self._advance()
                self._plan = self.tracks, self._record
            finally:
                self._record = None
        else:
            for cmd in self._plan[1]:
                cmd.launch()

    def _advance(self):
        s = self.s
        args = (s, self.pin, self.rotation, self.intent)
        self._launch(k.prepare, self.n, s, self.pin, self.rotation, self.dt)
        self._launch(k.release, s.scratch.shape, s)
        self._launch(k.inspect_cut, s.scratch.shape, *args, self.dt)
        self._launch(k.spread_targets, s.scratch.shape, s, self.pin, self.rotation, self.dt)
        self._launch(k.inspect_flanks, (self.n, 2, s.faces.shape[0]), s, self.pin, self.rotation)
        self._launch(k.cut_balance, self.n, *args, self.dt)
        self._launch(k.move_cut, s.scratch.shape, s, self.pin)
        self._launch(k.spill, self.n, s, self.pin, self.rotation, self.dt)
        self._launch(k.fly, s.packet.shape, s, self.dt)
        bed = s.truck.bed
        self._relax(bed)
        self._launch(k.overflow, (self.n, 2 * (bed.nx + bed.ny - 2)), s)
        if self.tracks is not None:
            self.tracks.step()
        self._relax(s.ground)


TOTALS = ("cut_bank_m3", "cut_loose_m3", "swell_m3", "taken_m3", "pushed_m3",
          "spilled_m3", "boxed_m3", "box_overflow_m3", "outside_m3", "rut_m3")


@dataclass
class GridContact(SH.SoilContact):
    """Keep the reported net cutting force while applying the correct moments."""
    side_force: np.ndarray | None = None
    side_point: np.ndarray | None = None

    def wrenches(self):
        if self.side_force is None or not self.side_force.any():
            return super().wrenches()
        return [(self.cut_point, self.cut_force - self.side_force),
                (self.side_point, self.side_force), (self.load_point, self.load_force)]


class WorksiteSoil:
    """Zero-copy host facade for real-time keyboard control and guidance."""

    def __init__(self, site, params):
        self.batch = SoilBatch(site=site, material=params)
        self.site, self.f, self.b, self.p = site, site.field, k.B, params
        self.s = s = self.batch.s
        self.pin, self.rotation, self.intent = (x.numpy()[0] for x in
                                               (self.batch.pin, self.batch.rotation, self.batch.intent))
        self.surface = s.ground.cells.numpy()[0]
        self.bed = s.truck.bed.cells.numpy()[0]
        self._changed = (s.ground.changed.numpy(), s.truck.bed.changed.numpy())
        self.f.h, self.f.loose = self.surface[:, :, 0], self.surface[:, :, 1]
        self.f.imprint = self.surface[:, :, 2]
        site.box.field.h = self.bed[:, :, 0]
        site.box.field.loose = self.bed[:, :, 1]
        self.packets = s.packet.numpy()[0]
        self._load = s.load.numpy()
        self._totals = s.ledger.numpy()[0]
        self._result = s.result.numpy()[0]
        self._forces = [v.numpy()[0] for v in (s.force, s.point, s.weight, s.center)]
        self._side_force, self._side_point = s.side_force.numpy()[0], s.side_point.numpy()[0]
        self.last = None

    @property
    def load(self):
        return float(self._load[0])

    @property
    def load_mass(self):
        return self.load * self.p.loose_density

    @property
    def heaped_capacity(self):
        return float(self.b.capacity + self.b.heap_volume(np.tan(np.radians(self.p.repose_deg))))

    @property
    def totals(self):
        return dict(zip(TOTALS, map(float, self._totals)))

    @property
    def airborne(self):
        return float(self.packets[:, 3].sum(dtype=np.float64))

    @property
    def settling(self):
        return sum(float(g.deposit.numpy()[0].sum(dtype=np.float64)) * g.dx * g.dx
                   for g in (self.s.truck.bed, self.s.ground))

    def swap_truck(self):
        """Ship settled fill and the material already landed on this bed."""
        box, grid = self.site.box, self.s.truck.bed
        pending = float(grid.deposit.numpy()[0].sum(dtype=np.float64)) * grid.dx ** 2
        sent = box.swap()
        if pending > 0.:
            if sent == 0.:
                box.trucks += 1
            box.shipped_m3 += pending
            grid.deposit.zero_()
        return sent + pending

    def invariant(self):
        box = self.site.box
        return (float(self.f.h.sum(dtype=np.float64)) * self.f.cell_area + self.load + self.airborne + self.settling
                + box.volume() + box.shipped_m3 + float(self._totals[k.LOST]) - float(self._totals[k.SWELL]))

    def set_params(self, params):
        self.p = params
        self.s.params.numpy()[0] = material_row(params)
        for g in (self.s.ground, self.s.truck.bed):
            g.next_active.fill_(3)

    def reset(self):
        self.batch.reset(material=self.p)
        self.site.box.reset()
        self.f.version += 1
        self.last = None

    def teleport(self):
        # Reset differentiation, not load, ledger, terrain or airborne soil.
        self.surface[:, :, 3] = k.FREE
        if self.batch.tracks is not None:
            self.batch.tracks.reset(self.batch.ids)
        self.s.valid.zero_()
        self.s.resistance.zero_()
        self.s.strain.zero_()
        self.s.flanks.zero_()
        self.s.sweep.zero_()
        self.s.stroke.zero_()
        self.s.engaged.zero_()
        self.s.drag.zero_()
        self.s.side_force.zero_()
        self.s.side_point.zero_()
        self.s.accel.zero_()
        self.s.ground.next_active.fill_(3)

    def step(self, R, p, v_cmd, dt):
        if abs(dt - self.batch.dt) > 1.e-8:
            raise ValueError("soil step must match the physics period")
        self.pin[:], self.rotation[:], self.intent[:] = p, R, v_cmd
        self.batch.step()
        self.f.version += int(self._changed[0][0])
        self.site.box.field.version += int(self._changed[1][0])
        self.site.box.overflow_m3 = float(self._totals[k.OVERFLOW])
        d, take, push, spill = map(float, self._result)
        self.last = GridContact(*(a.astype(float) for a in self._forces), depth_m=d,
                                taken_m3=take, pushed_m3=push, spilled_m3=spill,
                                side_force=self._side_force.astype(float), side_point=self._side_point.astype(float))
        return self.last
