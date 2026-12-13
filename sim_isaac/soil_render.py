"""Render-only soil detail. None of these objects participates in physics."""
from pathlib import Path
import tempfile

import numpy as np

from excavator_core.guidance import png_bytes
from sim_isaac.real_visuals import make_material


def _noise(shape, cells, rng):
    """Seamless, bilinearly interpolated value noise."""
    a = rng.standard_normal((cells, cells)).astype(np.float32)
    x, y = (np.arange(size, dtype=np.float32) * cells / size for size in shape)
    i, j = x.astype(int), y.astype(int)
    u, v = (x - i).astype("f")[:, None], (y - j).astype("f")
    r = a[i] * (1 - u) + a[(i + 1) % cells] * u
    return r[:, j] * (1 - v) + r[:, (j + 1) % cells] * v


def _grain_normal():
    size = (512, 512)
    path = Path(tempfile.gettempdir()) / "pc490_loam_normal_v1.png"
    if not path.exists():
        rng = np.random.default_rng(426)
        h = sum(_noise(size, n, rng) * amp for n, amp in ((23, 1.5), (65, .85), (150, .55), (320, .27), (512, .15)))
        gx, gy = [(np.roll(h, 1, axis) - np.roll(h, -1, axis)) * .5 for axis in (1, 0)]
        normal = np.stack([gx, -gy, np.ones_like(h)], axis=-1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        path.write_bytes(png_bytes(np.rint(127.5 * (normal + 1.)).astype(np.uint8)))
    return path.as_posix()


def soil_normal(stage, material):
    from pxr import Gf, Sdf, UsdShade
    T = Sdf.ValueTypeNames
    path = material.GetPath().pathString
    st = UsdShade.Shader.Define(stage, path + "/UV")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", T.String).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Grain")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", T.Asset).Set(Sdf.AssetPath(_grain_normal()))
    tex.CreateInput("sourceColorSpace", T.Token).Set("raw")
    tex.CreateInput("scale", T.Float4).Set(Gf.Vec4f(2., 2., 2., 1.))
    tex.CreateInput("bias", T.Float4).Set(Gf.Vec4f(-1., -1., -1., 0.))
    tex.CreateInput("wrapS", T.Token).Set("repeat")
    tex.CreateInput("wrapT", T.Token).Set("repeat")
    tex.CreateInput("st", T.Float2).ConnectToSource(st.CreateOutput("result", T.Float2))
    shader = UsdShade.Shader.Get(stage, path + "/Shader")
    shader.CreateInput("normal", T.Normal3f).ConnectToSource(tex.CreateOutput("rgb", T.Float3))


GRAIN_PERIOD = .47


def soil_uv(mesh, xy):
    from pxr import Sdf, UsdGeom, Vt
    st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(xy / GRAIN_PERIOD, np.float32)))
    return st


class EarthSurface:
    """Fixed world-space grain, dark tread impressions and newly exposed soil."""

    def __init__(self, site):
        self.site = site
        self.material = "default"
        f = site.field
        rng = np.random.default_rng(490)
        self.initial = np.asarray(site.h0, np.float32)
        self.texture = (1.0 + .10 * _noise(f.shape, 9, rng) + .075 * _noise(f.shape, 28, rng)
                        + .06 * _noise(f.shape, 88, rng) + .07 * _noise(f.shape, 182, rng))
        self.grain = np.clip(_noise(f.shape, 200, rng), -2., 2.) * .00032
        self.texture[0] = self.texture[-1] = 1.
        self.texture[:, 0] = self.texture[:, -1] = 1.
        self.grain[0] = self.grain[-1] = 0.
        self.grain[:, 0] = self.grain[:, -1] = 0.

    def bind_uv(self, mesh, xy):
        self.st = soil_uv(mesh, xy)
        self.flat_uv = xy / GRAIN_PERIOD
        self.uv = np.empty_like(self.flat_uv)

    def update_uv(self, height):
        from pxr import Vt
        # Fixed oblique world projection. One cell can expose a 20 cm
        # vertical wall. Top-down UVs stretch every grain into a stripe.
        z = height.ravel()
        self.uv[:, 0] = self.flat_uv[:, 0] + (.65 / GRAIN_PERIOD) * z
        self.uv[:, 1] = self.flat_uv[:, 1] + (.65 / GRAIN_PERIOD) * z
        self.st.Set(Vt.Vec2fArray.FromNumpy(self.uv))

    @property
    def tint(self):
        return {"default": (.121, .068, .036), "dry": (.195, .127, .071),
                "moist": (.074, .041, .023)}[self.material]

    def sample(self):
        f = self.site.field
        imprint = getattr(f, "imprint", 0.)
        depth = np.clip((self.initial - f.h) * 9., 0., 1.)
        loose = np.clip(f.loose * 100., 0., 1.)
        tone = self.texture * (1. - .36 * imprint - .26 * depth + .16 * loose)
        height = f.h + self.grain * (1. + .85 * loose - .45 * imprint)
        return height, (tone.ravel()[:, None] * np.array(self.tint, np.float32))


class SiteBoundary:
    """Close the seam where the deforming cells meet the firm outer ground."""

    def __init__(self, stage, outer, surface, xy):
        from pxr import Sdf, UsdGeom, UsdShade
        self.surface = surface
        self.color = UsdGeom.PrimvarsAPI(outer).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
        self.material = None
        self.heights = None
        grid = np.arange(len(xy)).reshape(surface.site.field.shape)
        self.ids = np.r_[grid[:-1, 0], grid[-1, :-1], grid[:0:-1, -1], grid[0, :0:-1]]
        n = len(self.ids)
        self.points = np.zeros((2 * n, 3), dtype="f")
        self.points[:, :2] = np.tile(xy[self.ids], (2, 1))
        side = UsdGeom.Mesh.Define(stage, "/World/Soil/Edge")
        i = np.arange(n)
        j = (i + 1) % n
        side.CreateFaceVertexCountsAttr([4] * n)
        side.CreateFaceVertexIndicesAttr(np.stack((i, j, j + n, i + n), -1).ravel().tolist())
        side.CreateSubdivisionSchemeAttr("none")
        side.CreateDoubleSidedAttr(True)
        self.attr = side.CreatePointsAttr()
        bank = make_material(stage, "/World/Soil/Looks/Edge", (.31, .216, .148, 1.), .98, 0.)
        UsdShade.MaterialBindingAPI.Apply(side.GetPrim()).Bind(bank)
        self.update(surface.site.field.h)

    def update(self, h):
        from pxr import Vt
        if self.material != self.surface.material:
            self.material = self.surface.material
            self.color.Set([(.121, .068, .036)] * 4 + [self.surface.tint] * 4)
        z = h.ravel()[self.ids]
        if not np.array_equal(z, self.heights):
            self.heights = z
            self.points[len(z):, 2] = z
            self.attr.Set(Vt.Vec3fArray.FromNumpy(self.points))


class Clods:
    """Rough pebble instances, sub-millimetre surface to centimetre airborne clods."""

    def __init__(self, stage, path, count):
        from pxr import UsdGeom, UsdShade, Vt
        self.cloud = UsdGeom.PointInstancer.Define(stage, path)
        self.visibility = self.cloud.CreateVisibilityAttr("invisible")
        self.shown = False
        self.size = 0
        self.rng = np.random.default_rng(275)
        self.types = self.rng.choice(3, count, p=(.55, .33, .12)).astype(np.int32)
        for k, color in enumerate(((.34, .257, .188), (.45, .345, .246), (.50, .395, .30))):
            # Irregular low-poly clumps with broad, non-spherical profiles.
            seg = 7
            a = np.arange(seg) * 2 * np.pi / seg + k
            ring = np.c_[np.cos(a), np.sin(a), np.zeros(seg)]
            pts = np.vstack([[0, 0, -.72], ring + [0, 0, -.26], .84 * ring + [0, 0, .39], [0, 0, .79]])
            pts += self.rng.uniform(-.22, .22, pts.shape)
            faces = []
            for i in range(seg):
                x, y = i + 1, (i + 1) % seg + 1
                faces.extend([(0, y, x), (x, y, y + seg), (x, y + seg, x + seg), (15, x + seg, y + seg)])
            mesh = UsdGeom.Mesh.Define(stage, path + f"/Granule{k}")
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype("f")))
            mesh.CreateFaceVertexCountsAttr([3] * len(faces))
            mesh.CreateFaceVertexIndicesAttr(np.asarray(faces).ravel().tolist())
            mat = make_material(stage, "/World/Soil/Looks/Clod" + str(k), (*color, 1.), .98, 0.)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
            self.cloud.CreatePrototypesRel().AddTarget(mesh.GetPath())
        # The invisible cloud still needs a valid set of arrays when
        # the stage starts with an empty bucket or truck.
        self.points = self.cloud.CreatePositionsAttr([(0., 0., 0.)])
        self.scales = self.cloud.CreateScalesAttr([(1.e-7, 1.e-7, 1.e-7)])
        self.idx = self.cloud.CreateProtoIndicesAttr([0])

    def draw(self, points, scales):
        from pxr import Vt
        size = len(points)
        if self.shown != (size > 0):
            self.shown = size > 0
            self.visibility.Set("inherited" if self.shown else "invisible")
        if not self.shown:
            return
        if self.size != size:
            self.idx.Set(Vt.IntArray.FromNumpy(self.types[:size]))
            self.size = size
        self.points.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, "f")))
        self.scales.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(scales, "f")))


class _HeightSamples:
    """Precompute the four cell centres surrounding each render-only clod."""

    def __init__(self, field, x, y):
        u = np.clip((x - field.x0) / field.res - .5, 0., field.shape[0] - 1.)
        v = np.clip((y - field.y0) / field.res - .5, 0., field.shape[1] - 1.)
        self.i = np.minimum(u.astype(np.int32), field.shape[0] - 2)
        self.j = np.minimum(v.astype(np.int32), field.shape[1] - 2)
        self.x = (u - self.i).astype("f")
        self.y = (v - self.j).astype("f")

    def read(self, h):
        i, j = self.i, self.j
        a = h[i, j] * (1. - self.x) + h[i + 1, j] * self.x
        b = h[i, j + 1] * (1. - self.x) + h[i + 1, j + 1] * self.x
        return a * (1. - self.y) + b * self.y


class SoilDetail:
    def __init__(self, stage, site, packets):
        self.packets, self.f = packets, site.field
        self.rubble = Clods(stage, "/World/Soil/Clods", 16000)
        self.flight = Clods(stage, "/World/Soil/Stream", 12 * len(packets))
        rng = self.rubble.rng
        self.version = None
        # The random field is fixed across frames and episodes. Only elevations
        # and exposure change, without the "boiling" of resampled render noise.
        x, y = np.where(~site.blocked)
        self.sample = rng.choice(len(x), min(len(x), len(self.rubble.types)), replace=False)
        self.i, self.j = x[self.sample], y[self.sample]
        f = self.f
        self.xyz = np.c_[f.xs()[self.i], f.ys()[self.j], np.zeros_like(self.i)].astype("f")
        self.xyz[:, :2] += rng.uniform(-.45, .45, (len(self.i), 2)) * f.res
        self.surface = _HeightSamples(f, self.xyz[:, 0], self.xyz[:, 1])
        self.size = rng.uniform(.62, 1.27, self.xyz.shape).astype("f") * rng.lognormal(
            -6.6, .45, (len(self.i), 1)).clip(.00055, .0043).astype("f")
        self.offset = rng.normal(size=(len(packets), 12, 3)).astype("f") * .54
        self.offset[:, 0] = 0.
        self.radii = rng.uniform(.34, .63, self.offset.shape).astype("f")
        self.radii[:, 0] = .75
        self.bed = site.box.field
        self.bed_version = None
        n = 3200
        self.spoil = Clods(stage, "/World/Soil/Spoil", n)
        bf = self.bed
        self.bi, self.bj = (rng.integers(0, dim, n) for dim in bf.shape)
        bx = bf.xs()[self.bi] + rng.uniform(-.44, .44, n) * bf.res
        by = bf.ys()[self.bj] + rng.uniform(-.44, .44, n) * bf.res
        self.fill = _HeightSamples(bf, bx, by)
        x, y = site.box.to_world(bx, by)
        self.bed_xyz = np.column_stack((x, y, np.zeros(n))).astype("f")
        self.bed_size = rng.uniform(.6, 1.3, (n, 3)).astype("f") * rng.lognormal(
            -6.15, .48, (n, 1)).clip(.0007, .0053).astype("f")

    def update(self):
        f = self.f
        if self.version != f.version:
            ij = self.i, self.j
            z = self.surface.read(f.h)
            self.xyz[:, 2] = z - .00035
            size = self.size * ((1. + np.minimum(1., f.loose[ij] * 100.)) * (1. - .73 * f.imprint[ij]))[:, None]
            self.rubble.draw(self.xyz, size)
            self.version = f.version
        if self.bed.version != self.bed_version:
            z = self.fill.read(self.bed.h)
            self.bed_xyz[:, 2] = z - .0003
            exposed = self.bed.loose[self.bi, self.bj] > .001
            self.spoil.draw(self.bed_xyz[exposed], self.bed_size[exposed])
            self.bed_version = self.bed.version
        mask = self.packets[:, 3] > 1.e-10
        packet = self.packets[mask]
        radius = np.cbrt(packet[:, 3] * (3. / (4. * np.pi)))[:, None, None]
        xyz = packet[:, None, :3] + self.offset[mask] * radius
        self.flight.draw(xyz.reshape(-1, 3), (self.radii[mask] * radius).reshape(-1, 3))


class BucketFill:
    """Retained material in bucket-local coordinates. Only the free surface deforms.

    The renderer receives the rigid link's *current* transform from PhysX,
    even on skipped frames. Released soil belongs to the world-space stream.
    """

    def __init__(self, stage, bucket, link):
        from pxr import UsdGeom, UsdShade, Vt
        from excavator_core import interface as I, real_design as design, real_shape as shape
        self.b = bucket
        path = link.GetPath().AppendChild("BucketFill")
        self.root = UsdGeom.Xform.Define(stage, path)
        self.shown = False
        self.visibility = self.root.CreateVisibilityAttr("invisible")
        self.mesh = UsdGeom.Mesh.Define(stage, path.AppendChild("Surface"))
        self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.attr = self.mesh.CreatePointsAttr()
        # Sample the inner back wall at fixed longitudinal coordinates.
        metal = I.REAL_DESIGN_GEOM
        outer = design.bucket_visual_back()
        inner = shape._offset_polyline(outer, metal["bucket_wrap_t"], design.bucket_visual_side().mean(0))
        lip = design.smooth(metal["bucket_mouth"], 16)
        self.hw = min(bucket.inner_width / 2, bucket.width / 2 - metal["bucket_side_t"]) - .00025
        x = np.linspace(lip[0, 0], min(lip[-1, 0], inner[0, 0]), 49)
        y = np.linspace(-self.hw, self.hw, 48)
        X, Y = np.meshgrid(x, y, indexing="ij")
        rng = np.random.default_rng(1249)
        # Break up parallel ridges when the free surface turns nearly
        # vertical. Keep the rim and the stochastic pattern frame-stable.
        for grid, step in ((X, x[1] - x[0]), (Y, y[1] - y[0])):
            grid[1:-1, 1:-1] += rng.uniform(-.35, .35, grid[1:-1, 1:-1].shape) * step
        self.X, self.Y = X.ravel(), Y.ravel()

        def back_wall(profile):
            arc = profile[:np.argmin(profile[:, 0]) + 1][::-1]
            return np.interp(self.X, arc[:, 0], arc[:, 1])

        # Unfilled columns collapse into the steel rather than painting the
        # entire inside of a nearly empty bucket with a sheet of soil.
        self.back = .5 * (back_wall(outer) + back_wall(inner))
        gap = self.hw - np.abs(self.Y)
        # The two cheek plates curve into the mouth. Meet their actual
        # outline at the edges instead of leaving a flat vertical side wall.
        self.edge = np.interp(self.X, lip[:, 0], lip[:, 1])
        chord = np.interp(self.X, lip[[0, -1], 0], lip[[0, -1], 1])
        rough = (_noise(X.shape, 8, rng) * .0024 + _noise(X.shape, 27, rng) * .0015).ravel()
        self.front = np.maximum(chord, self.edge - .85 * gap) + .001 + rough * np.minimum(1., gap * 250.)
        self.front = np.minimum(self.front, self.back)
        self.room = self.back - self.front
        self.capacity = self.room.sum()
        self.heap = np.minimum.reduce([self.X - x[0], x[-1] - self.X, self.hw - np.abs(self.Y)])
        self.heap = self.heap / self.heap.mean() / ((x[-1] - x[0]) * 2 * self.hw)
        self.noise = (_noise(X.shape, 7, rng) * .0020 + _noise(X.shape, 27, rng) * .0009).ravel()
        n = X.size
        ids = np.arange(n).reshape(X.shape)
        a = ids[:-1, :-1].ravel()
        w = len(y)
        faces = np.stack((a, a + 1, a + 1 + w, a + w), 1)
        rim = np.r_[ids[:, 0], ids[-1, 1:], ids[-2::-1, -1], ids[0, -2:0:-1]]
        nxt = np.roll(rim, -1)
        walls = np.stack((rim, nxt, nxt + n, rim + n), 1)
        faces = np.concatenate((faces, walls))
        self.mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 4, np.int32)))
        self.mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
        self.points = np.tile(np.c_[self.X, self.Y, self.back], (2, 1)).astype("f")
        soil_uv(self.mesh, self.points[:, :2])
        mat = make_material(stage, "/World/Soil/Looks/BucketFill", (.42, .315, .226, 1.), .97, 0.)
        soil_normal(stage, mat)
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(mat)
        self.grains = Clods(stage, path.pathString + "/Clods", n)
        self.sizes = rng.uniform(.6, 1.3, (n, 3)).astype("f") * rng.lognormal(
            -6.42, .52, (n, 1)).clip(.0005, .004).astype("f")
        # Clods have a maximum lateral radius of 1.22 in prototype
        # coordinates. Keep the entire grain inside, not only its centre.
        self.exposed = (rng.random(n) < .64) & (1.23 * self.sizes[:, 1] < gap)

    def update(self, R, load_m3):
        from pxr import Vt
        show = load_m3 > 1.e-6
        if show != self.shown:
            self.visibility.Set("inherited" if show else "invisible")
            self.shown = show
        if not show:
            return
        fill = min(1., load_m3 / self.b.capacity)
        # The projected world horizontal is clipped by the actual lower lip,
        # shell and side plates. Find its offset by the contained volume.
        plane = (R[2, 0] * (self.X - .09) + R[2, 1] * self.Y) / max(.24, -R[2, 2])
        plane += self.noise
        lo, hi = -.65, .65
        for _ in range(13):
            offset = (lo + hi) * .5
            height = np.clip(plane + offset, self.front, self.back)
            if (self.back - height).sum() > fill * self.capacity:
                lo = offset
            else:
                hi = offset
        height -= max(0., load_m3 - self.b.capacity) * self.heap
        n = len(height)
        self.points[:n, 2] = height
        self.attr.Set(Vt.Vec3fArray.FromNumpy(self.points))
        mask = self.exposed & (height < self.back - .001)
        self.grains.draw(self.points[:n][mask], self.sizes[mask])


def worksite_horizon(stage, soil_mat):
    """Distant, static earth berms and a soft horizon beyond the work plot."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    def ring(path, radius, height, colors, material):
        n, m = height.shape
        a = np.arange(n)[:, None] * (2. * np.pi / n)
        pts = np.stack((radius * np.cos(a), radius * np.sin(a), height), axis=-1).reshape(-1, 3)
        row = np.arange(n)[:, None] * m
        f = row + np.arange(m - 1)[None, :]
        nxt = (f + m) % (n * m)
        faces = np.stack((f, f + 1, nxt + 1, nxt), -1).reshape(-1, 4)
        mesh = UsdGeom.Mesh.Define(stage, "/World/Soil/" + path)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype("f")))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 4, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
        mesh.CreateSubdivisionSchemeAttr("none")
        color = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
        color.Set(Vt.Vec3fArray.FromNumpy(colors.reshape(-1, 3).astype("f")))
        soil_uv(mesh, pts[:, :2])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    # Keep the horizon far enough away that no mesh surrounds the moving
    # robot or gets between it and the work camera.
    rng = np.random.default_rng(491)
    n = 784
    a = np.arange(n)[:, None] * (2. * np.pi / n)
    r = np.linspace(7.4, 34., 112)[None, :]
    z = np.zeros((n, r.size))
    # Coalesced stockpiles and eroded flanks. The first row overlaps the
    # flat outer mesh below grade so there is no z-fighting on level ground.
    for k in range(46):
        phi = 2. * np.pi * (k + rng.uniform(-.45, .45)) / 46
        d, h = rng.uniform(13., 28.), rng.uniform(.55, 1.85)
        x = d * np.cos(a - phi) - r
        y = d * np.sin(a - phi)
        z = np.maximum(z, h - .57 * np.hypot(x, rng.uniform(.42, .97) * y))
    noise = .65 * _noise(z.shape, 145, rng) + .35 * _noise(z.shape, 380, rng)
    z += (.09 * _noise(z.shape, 54, rng) + .085 * noise) * np.minimum(z * 2., 1.)
    z -= np.clip((11.6 - r) / 3., 0., 1.) * .001
    fade = ((r - r.min()) / np.ptp(r))[..., None]
    base = np.array([.121, .068, .036])
    tint = base + fade * np.array([.025, .043, .060])
    ring("Berms", r, z, tint * (1. + .19 * noise[..., None]), soil_mat)
    sky = make_material(stage, "/World/Soil/Looks/Horizon", (0., 0., 0., 1.), 1., 0.)
    reader = UsdShade.Shader.Define(stage, sky.GetPath().AppendChild("Color"))
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    reader.CreateInput("fallback", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.65, .79, .96))
    shader = UsdShade.Shader.Get(stage, sky.GetPath().AppendChild("Shader"))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float3))
    color = np.array([[.67, .75, .84], [.56, .68, .82], [.27, .49, .76], [.13, .32, .66], [.07, .17, .41]])
    ring("Horizon", np.full((1, 5), 33.5), np.tile([-2., .15, 2.8, 16., 54.], (96, 1)),
         np.tile(color, (96, 1, 1)), sky)


class ShoePrints:
    """Fine grooves left by each loaded shoe as it exits the contact patch.

    The 1 cm physics cells own the actual rut. This bounded visual mesh follows
    that height and disappears if the surface is subsequently dug or covered.
    """
    COUNT = 256

    def __init__(self, stage, field, crawler):
        from pxr import UsdGeom, UsdShade
        from excavator_core import interface as I
        self.f = field
        self.pitch = crawler.along[-1] / crawler.count
        self.half = .5 * I.REAL_TRACK_SHOE_WIDTH_M
        self.gauge = .5 * I.REAL_TRACK_GAUGE_M
        self.start, self.end = crawler.path[0, 0], crawler.path[:, 0].max() - crawler.radius
        self.xy = np.zeros((self.COUNT, 3, 2, 6, 2), dtype="f")
        self.head, self.version = 0, None
        rng = np.random.default_rng(490)
        self.along = (np.array([-.0048, 0., .0048])[:, None, None] + np.array([-.0008, .0008])[None, :, None]
                      + rng.normal(0., .00025, self.xy.shape[:-1]))
        self.across = np.linspace(-.90, .90, 6) * self.half + rng.normal(0., .00025, self.xy.shape[:-1])
        mesh = UsdGeom.Mesh.Define(stage, "/World/Soil/Grooves")
        mat = make_material(stage, "/World/Soil/Looks/Press", (.32, .235, .16, 1.), .99, 0.)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        ids = np.arange(self.COUNT * 36).reshape(-1, 2, 6)[:, 0, :-1].ravel()
        mesh.CreateFaceVertexCountsAttr([4] * len(ids))
        mesh.CreateFaceVertexIndicesAttr(np.stack((ids, ids + 6, ids + 7, ids + 1), 1).ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        self.pts = mesh.CreatePointsAttr()
        self.clear()

    def clear(self):
        from pxr import Vt
        self.head = 0
        self.points = np.zeros((self.COUNT * 36, 3), dtype="f")
        self.pts.Set(Vt.Vec3fArray.FromNumpy(self.points))

    def stamp(self, p, R, drive, distance, support, dt):
        for track, speed in enumerate(drive):
            if abs(speed) < 1e-5 or support[track] < 2.:
                continue
            sign = 1 if speed > 0 else -1
            x = self.start + .025 if sign == 1 else self.end - .025
            passed = (sign * (distance[track] + x - self.start - .5 * self.pitch)) % self.pitch
            if passed >= abs(speed) * dt:
                continue
            i = self.head % self.COUNT
            u = self.along[i] + (x - sign * passed)
            v = self.across[i] + self.gauge * (1 - 2 * track)
            self.xy[i] = p[:2] + u[..., None] * R[:2, 0] + v[..., None] * R[:2, 1]
            self.head += 1
            self.version = None

    def draw(self):
        if self.head == 0 or self.f.version == self.version:
            return
        from pxr import Vt
        f = self.f
        self.version = f.version
        xy = self.xy[:self.head].reshape(-1, 2)
        hi = np.array([f.x0, f.y0]) + np.asarray(f.shape) * f.res
        valid = np.all((xy >= [f.x0, f.y0]) & (xy <= hi), axis=1)
        surface = _HeightSamples(f, xy[:, 0], xy[:, 1])
        pressed = np.where(valid, surface.read(f.imprint), 0.)
        self.points[:len(xy), :2] = xy
        self.points[:len(xy), 2] = np.where(valid, surface.read(f.h), 0.) + np.where(pressed > .35, .00042, -.003)
        self.pts.Set(Vt.Vec3fArray.FromNumpy(self.points))
