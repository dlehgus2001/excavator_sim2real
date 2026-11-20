"""
soil_height_scene.py — core `soil_height` 높이맵 흙을 Isaac Sim 씬에 놓는다 (실기 모형 절토·터파기, 11-20).

  - **흙 메시**: 높이맵 셀 중심을 꼭짓점으로 한 사각형 메시(/World/Soil/Surface). 흙이 바뀐 step 에만 점·법선·색을 다시
    쓴다. 흐트러진 흙(깎았다 쌓인 흙)은 조금 밝게. 높이맵 밖은 같은 색 평지 테두리(/World/Soil/Outer).
  - **단단한 바닥**(PhysX, 보이지 않음): 파낼 수 없는 층 = 큰 상자 윗면 site.rigid_floor_z, 터파기는 굴착기 밑 pad 상자
    (윗면 z = 0)를 더한다. 궤도가 여기에 서고 버킷이 여기에 막힌다. 마찰은 set_ground_friction 과 같은 방식(결합 max).
  - **버킷에 힘**: core 가 낸 힘들(절삭 저항 + 담긴 흙 무게)을 버킷 링크 원점에 대한 힘 + 토크 하나로 묶어 PhysX 텐서
    API 로 건다(world 좌표, 다음 물리 step 한 번에만 작용 → 매 step 다시 건다).
  - 터파기 목표 = 노란 사각형 선(지면 위 4 mm).
흙 자체는 PhysX 가 모른다 — 붐·암·차체는 흙 메시를 지나간다(충돌은 단단한 바닥만).
"""
from __future__ import annotations

import numpy as np

from excavator_core import interface as I

ROOT = "/World/Soil"


def _box(stage, path, lo, hi):
    from pxr import Gf, UsdGeom, UsdPhysics
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    xf = UsdGeom.XformCommonAPI(cube)
    xf.SetTranslate(Gf.Vec3d(*((lo + hi) / 2)))
    xf.SetScale(Gf.Vec3f(*(hi - lo)))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdGeom.Imageable(cube.GetPrim()).MakeInvisible()       # 보이는 건 흙 메시 — 상자는 충돌만
    return cube


class HeightSoilScene:
    """site(core soil_height.Site) 하나를 USD 에 놓는다. **world.reset() 전에** 만든다(콜라이더·마찰)."""

    def __init__(self, stage, site, friction: float = I.BASE_PAD_FRICTION):
        from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
        self.stage, self.site, self.f = stage, site, site.field
        UsdGeom.Xform.Define(stage, ROOT)
        # ── 단단한 바닥 (충돌만) ──
        UsdGeom.Xform.Define(stage, ROOT + "/Rigid")
        z0 = site.rigid_floor_z
        _box(stage, ROOT + "/Rigid/Floor", (-10, -10, z0 - 1.0), (10, 10, z0))
        if site.pad is not None and z0 < 0:
            (xa, xb), (ya, yb) = site.pad
            _box(stage, ROOT + "/Rigid/Pad", (xa, ya, z0), (xb, yb, 0.0))
        from _bootstrap import set_ground_friction
        self.n_colliders = set_ground_friction(stage, friction, ground_path=ROOT + "/Rigid",
                                               mat_path="/World/PhysicsMaterials/SoilGround")
        # ── 흙 메시 ──
        nx, ny = self.f.shape
        self.mesh = UsdGeom.Mesh.Define(stage, ROOT + "/Surface")
        ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
        v = (ii * ny + jj).ravel()
        quads = np.stack([v, v + ny, v + ny + 1, v + 1], 1)          # (x+, y) → (x+, y+) → (x, y+) : 위에서 반시계
        self.mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads), 4, np.int32)))
        self.mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.ravel().astype(np.int32)))
        self.mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        self.mesh.CreateDoubleSidedAttr(True)
        self._pts = self.mesh.CreatePointsAttr()
        self._nrm = self.mesh.CreateNormalsAttr()
        self.mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        self._col = UsdGeom.PrimvarsAPI(self.mesh).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
        # 재질: UsdPreviewSurface(거친 흙) — 색은 꼭짓점 displayColor 를 primvar reader 로 읽는다(못 읽으면 fallback 흙색).
        #   재질 없이 displayColor 만 두면 RTX 가 흰 기본 재질로 그렸다(11-20 GUI 캡처).
        from real_visuals import make_material, srgb_to_linear
        self._lin = (srgb_to_linear(I.REAL_SOIL_COLOR), srgb_to_linear(I.REAL_SOIL_LOOSE_COLOR))
        mat = make_material(stage, ROOT + "/Looks/Soil", (*I.REAL_SOIL_COLOR, 1.0), 0.95, 0.0)
        reader = UsdShade.Shader.Define(stage, ROOT + "/Looks/Soil/ColorReader")
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
        reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*map(float, self._lin[0])))
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
        UsdShade.Shader(stage.GetPrimAtPath(ROOT + "/Looks/Soil/Shader")).CreateInput(
            "diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(), "result")
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(mat)
        X, Y = self.f.centers()
        self._xy = np.stack([X.ravel(), Y.ravel()], 1).astype(np.float32)
        (xa, xb), (ya, yb) = (float(X.min()), float(X.max())), (float(Y.min()), float(Y.max()))
        self.mesh.CreateExtentAttr([Gf.Vec3f(xa, ya, -1.0), Gf.Vec3f(xb, yb, 1.0)])
        self._version = None
        self.update(force=True)
        # ── 높이맵 밖 평지 (같은 흙 색, 테두리 네 장) ──
        R = 8.0
        outer = UsdGeom.Mesh.Define(stage, ROOT + "/Outer")
        P = [(-R, -R), (R, -R), (R, R), (-R, R), (xa, ya), (xb, ya), (xb, yb), (xa, yb)]
        outer.CreatePointsAttr([Gf.Vec3f(x, y, 0.0) for x, y in P])
        outer.CreateFaceVertexCountsAttr([4, 4, 4, 4])
        outer.CreateFaceVertexIndicesAttr([0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
        outer.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 8)
        outer.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        outer.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        outer.CreateDisplayColorAttr([Gf.Vec3f(*map(float, self._lin[0]))])
        UsdShade.MaterialBindingAPI.Apply(outer.GetPrim()).Bind(mat)
        # ── 터파기 목표 선 ──
        if site.target is not None:
            (txa, txb), (tya, tyb), _ = site.target
            curve = UsdGeom.BasisCurves.Define(stage, ROOT + "/Target")
            z = 0.004
            curve.CreatePointsAttr([Gf.Vec3f(x, y, z) for x, y in
                                    [(txa, tya), (txb, tya), (txb, tyb), (txa, tyb), (txa, tya)]])
            curve.CreateCurveVertexCountsAttr([5])
            curve.CreateTypeAttr(UsdGeom.Tokens.linear)
            curve.CreateWidthsAttr([0.004])
            curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            curve.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.85, 0.1)])

    def update(self, force: bool = False) -> bool:
        """흙이 바뀌었으면 메시를 다시 쓴다. 반환: 썼는지."""
        if not force and self.f.version == self._version:
            return False
        from pxr import Vt
        f = self.f
        h = f.h
        pts = np.empty((h.size, 3), np.float32)
        pts[:, :2] = self._xy
        pts[:, 2] = h.ravel()
        gx, gy = np.gradient(h, f.res)
        n = np.stack([-gx, -gy, np.ones_like(h)], -1).reshape(-1, 3)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        w = np.clip(f.loose / 0.01, 0.0, 1.0).ravel()[:, None]
        col = (1 - w) * self._lin[0] + w * self._lin[1]
        self._pts.Set(Vt.Vec3fArray.FromNumpy(pts))
        self._nrm.Set(Vt.Vec3fArray.FromNumpy(n.astype(np.float32)))
        self._col.Set(Vt.Vec3fArray.FromNumpy(col.astype(np.float32)))
        self._version = f.version
        return True


class BucketLoadVisual:
    """버킷에 담긴 흙 (보기용): 버킷 옆모습을 하중 중심 쪽으로 √(채운 비율) × 0.9 로 줄여 안쪽 폭으로 민 덩어리.
    그리는 step 마다 버킷 링크 자세 · 크기를 다시 놓는다. 비면 숨긴다."""

    def __init__(self, stage, bucket):
        from pxr import UsdGeom, UsdShade, Vt
        from excavator_core import real_shape as RS
        self.b = bucket
        hw = (I.REAL_BUCKET_WIDTH_M - 2 * I.REAL_BUCKET_PLATE_M) / 2 - 0.002
        c = bucket.load_center
        V, T = RS.extrude(bucket.poly - c, -hw, hw)               # 하중 중심이 원점 → 크기만 바꾸면 그 쪽으로 준다
        self.xf = UsdGeom.Xform.Define(stage, ROOT + "/BucketLoad")
        mesh = UsdGeom.Mesh.Define(stage, ROOT + "/BucketLoad/Heap")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(T), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(T.ravel().astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mat = UsdShade.Material.Get(stage, ROOT + "/Looks/Soil")
        if mat:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        self.op = self.xf.AddTransformOp()
        self.img = UsdGeom.Imageable(self.xf.GetPrim())
        self.shown = None

    def update(self, R, p, load_m3):
        from pxr import Gf
        fill = float(np.clip(load_m3 / self.b.capacity, 0.0, 1.0))
        show = fill > 0.02
        if show != self.shown:
            (self.img.MakeVisible if show else self.img.MakeInvisible)()
            self.shown = show
        if not show:
            return
        s = 0.9 * np.sqrt(fill)
        c = np.array([self.b.load_center[0], 0.0, self.b.load_center[1]])
        M = np.eye(4)
        M[:3, :3] = np.asarray(R, float) * np.array([s, 1.0, s])  # 링크 x·z 만 줄인다 (폭은 그대로)
        M[:3, 3] = np.asarray(p, float) + np.asarray(R, float) @ c
        self.op.Set(Gf.Matrix4d(*M.T.ravel()))                    # USD 는 행 벡터 규약 → 전치


class BucketWrench:
    """버킷 링크에 힘을 건다 (PhysX 텐서 API). wrenches = [(작용점 world, 힘 world), ...] → 원점 기준 힘 + 토크."""

    def __init__(self, robot, link: str = "bucket"):
        view = robot._articulation_view
        self.pv = view._physics_view
        self.idx = view.get_body_index(link)
        self.error = None

    def apply(self, origin, wrenches):
        o = np.asarray(origin, float)
        F = np.zeros((1, self.pv.max_links, 3), np.float32)
        T, P = np.zeros_like(F), np.zeros_like(F)
        f_tot, t_tot = np.zeros(3), np.zeros(3)
        for pt, fv in wrenches:
            f_tot += fv
            t_tot += np.cross(np.asarray(pt, float) - o, fv)
        F[0, self.idx], T[0, self.idx], P[0, self.idx] = f_tot, t_tot, o
        ok = self.pv.apply_forces_and_torques_at_position(F, T, P, np.array([0], np.uint32), True)
        if ok is False:
            self.error = "apply_forces_and_torques_at_position returned False"
            raise RuntimeError(self.error)
        return f_tot, t_tot
