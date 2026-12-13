"""Move the visible shoes, triple grousers, pin caps and gears along their belts.

All positions below are mesh points local to the existing base_link artwork.
The rigid body and collision shapes are never edited.
"""
import numpy as np

from excavator_core import interface as I, real_design as design


class CrawlerVisuals:
    def __init__(self, base):
        from pxr import UsdGeom

        path, self.radius, _ = design.track_centerline()
        self.path = np.vstack((path, path[0]))
        seg = np.diff(self.path, axis=0)
        length = np.linalg.norm(seg, axis=1)
        self.along = np.r_[0., np.cumsum(length)]
        self.tangent = seg / length[:, None]
        self.count = int(I.REAL_DESIGN["shoes_per_side"])
        self.distance = np.zeros(2)
        self.last = self.distance.copy()
        # Quarter-pitch frames include the shoes, pins and two rows of chain
        # links at their original offsets. Last five slots are wheels or frame.
        self.steps = self.count * 4
        self.rest = self._frames(self.distance)
        self.layers = []
        for name in ("iron", "oxide", "steelcap"):
            mesh = UsdGeom.Mesh(base.GetChild("PC490").GetChild(name))
            points = np.asarray(mesh.GetPointsAttr().Get()).copy()
            normals = np.asarray(mesh.GetNormalsAttr().Get()).copy()
            ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            labels = self._labels(name, points)
            self.layers.append((mesh, points, normals, labels, labels[ids]))

    def _frames(self, distance):
        # Centreline runs forward on the underside. A positive vehicle speed
        # means the lower belt run travels backwards relative to the body.
        s = (np.arange(self.steps)[None, :] * (self.along[-1] / self.steps) - distance[:, None]) % self.along[-1]
        i = np.searchsorted(self.along, s, side="right") - 1
        d = self.tangent[i]
        c = self.path[i] + (s - self.along[i])[:, :, None] * d
        half = (I.REAL_TRACK_LENGTH_M - I.REAL_TRACK_HEIGHT_M) / 2
        wheels = np.array([(I.REAL_TRACK_CENTER_X_M + sign * half, I.REAL_TRACK_HEIGHT_M / 2)
                           for sign in (-1, 1)])
        centers = np.concatenate((c.reshape(-1, 2), wheels, wheels, np.zeros((1, 2))))
        angles = np.r_[np.arctan2(d[:, :, 1], d[:, :, 0]).ravel(), -distance.repeat(2) / self.radius, 0.]
        return centers, angles

    def _labels(self, name, vertices):
        # The baked material meshes keep the original component vertex order.
        # Validate it so a replacement asset cannot silently animate the frame.
        ids = np.full(len(vertices), self.steps * 2 + 4, np.int32)
        n = self.count
        if name == "iron":
            parts = []
            design._undercarriage(lambda _, part, mesh, color: parts.append((part, mesh[0])))
            start = 0
            for part, pts in parts:
                if not part.startswith(("chain_", "rollers_", "sprocket_", "idler_", "final_drive_",
                                        "track_frame_", "shoes_", "grousers_")) or part.startswith("idler_rim_"):
                    continue
                end = start + len(pts)
                if not np.allclose(vertices[start:end], pts, atol=1e-6):
                    raise ValueError(f"unexpected PC490 mesh topology at {part}")
                side = int(part.endswith("_r"))
                base = side * self.steps
                if part.startswith(("shoes_", "grousers_")):
                    ids[start:end] = base + np.repeat(4 * np.arange(n) + 2, len(pts) // n)
                elif part.startswith("chain_"):
                    ids[start:end] = base + np.repeat(2 * np.arange(2 * n) + 1, len(pts) // (2 * n))
                elif part.startswith(("sprocket_", "idler_")):
                    ids[start:end] = 2 * self.steps + 2 * side + int(part.startswith("idler_"))
                start = end
            if start != len(vertices):
                raise ValueError("unexpected track vertex count")
        else:
            # The last n cylinders per side are the shoe pin and its bolt.
            block = len(vertices) // 2
            size = 20 if name == "oxide" else 16
            for side in (0, 1):
                end = block * (side + 1)
                start = end - n * size
                group = side * self.steps + np.arange(n) * 4
                centers = vertices[start:end].reshape(n, size, 3).mean(1)[:, [0, 2]]
                radius = np.linalg.norm(centers - self.rest[0][group], axis=1)
                if not np.allclose(radius, .0041, atol=1.e-5):
                    raise ValueError(f"unexpected pin cap layout in {name}")
                ids[start:end] = np.repeat(group, size)
        return ids

    def advance(self, velocity, dt):
        # Only _frames wraps the chain. A belt lap is not an integral
        # number of turns of the sprocket or idler.
        self.distance += np.asarray(velocity) * dt

    def update(self):
        if np.array_equal(self.last, self.distance):
            return
        from pxr import Vt
        origin, angles = self.rest
        new, a = self._frames(self.distance)
        c, s = np.cos(a - angles).astype("f"), np.sin(a - angles).astype("f")
        dx = (new[:, 0] - c * origin[:, 0] + s * origin[:, 1]).astype("f")
        dz = (new[:, 1] - s * origin[:, 0] - c * origin[:, 1]).astype("f")
        for mesh, xyz, normals, idx, face_idx in self.layers:
            pts = xyz.copy()
            pts[:, 0] = c[idx] * xyz[:, 0] - s[idx] * xyz[:, 2] + dx[idx]
            pts[:, 2] = s[idx] * xyz[:, 0] + c[idx] * xyz[:, 2] + dz[idx]
            nrm = normals.copy()
            nrm[:, 0] = c[face_idx] * normals[:, 0] - s[face_idx] * normals[:, 2]
            nrm[:, 2] = s[face_idx] * normals[:, 0] + c[face_idx] * normals[:, 2]
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(nrm))
        self.last[:] = self.distance
