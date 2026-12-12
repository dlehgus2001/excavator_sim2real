"""
soil_height_scene.py — PC490 절토·터파기의 soil_grid와 실측 지형을 렌더링하고 PhysX에 연결한다.

  - 지형이 바뀐 프레임에만 표면 메시의 꼭짓점, 법선, 색을 갱신한다. GUI에서는 버킷 안의 흙, 낙하하는 흙과
    궤도 자국을 현재 흙의 상태에 맞춰 표시한다.
  - 작업장 전체에 단단한 하한면을 두고 절토와 터파기에서는 격자 바깥에도 단단한 지면을 둔다.
    차체 아래는 궤도와 양방향으로 반응하는 흙이다. 실측 지형은 기존 고정 지지면을 쓴다.
  - **버킷에 힘**: 흙 모델에서 계산한 힘들(절삭 저항 + 담긴 흙 무게)을 버킷 링크 원점에 대한 힘 + 토크 하나로 묶어 PhysX 텐서
    API 로 건다(world 좌표, 다음 물리 step 한 번에만 작용 → 매 step 다시 건다).
  - 터파기 목표 = 노란 사각형 선(지면 위 4 mm).
  - **덤프 상자**(절토·터파기, core soil_height.DumpBox): 덤프트럭 적재함 모양 상자 = 보이는 PhysX 정적 콜라이더(바닥판·벽 넷·
    앞 벽 차양·윗테두리) + 보기용 바깥 갈빗대. 상자 안 흙은 따로 된 메시(/World/Soil/BoxSoil, 칸 중심 + 안쪽 벽 면 테두리 점).
    둘 다 **상자 좌표**(u 긴 변 · v 폭)로 만들고 prim 변환(이동 + z 회전 yaw)으로 놓는다 — 긴 변이 선회 반경 방향(11-23).
    빈 칸은 바닥판 속으로 내려 숨긴다. 본 흙 메시의 상자 자리 칸도 바닥판 밑으로 내린다(보이지 않게).
절토·터파기에서는 soil_grid가 지면 반력과 버킷 반력을 함께 계산한다. 메시 자체에는 중복 충돌을 만들지 않는다.
"""
from __future__ import annotations

import numpy as np

from excavator_core import interface as I

ROOT = "/World/Soil"


def _vbox(stage, path, lo, hi, mat, collide: bool = True):
    """보이는 상자 (재질, 정적 콜라이더 선택)."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    xf = UsdGeom.XformCommonAPI(cube)
    xf.SetTranslate(Gf.Vec3d(*((lo + hi) / 2)))
    xf.SetScale(Gf.Vec3f(*(hi - lo)))
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
    return cube


def _place_in_box_frame(prim, box):
    """prim 에 상자 좌표 → world 변환(이동 origin, z 회전 yaw)을 건다."""
    from pxr import Gf, UsdGeom
    xf = UsdGeom.XformCommonAPI(prim)
    xf.SetTranslate(Gf.Vec3d(float(box.origin[0]), float(box.origin[1]), 0.0))
    xf.SetRotate(Gf.Vec3f(0.0, 0.0, float(np.degrees(box.yaw))))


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


def add_apron(stage, path, site, extent):
    """Firm perimeter for the tool beyond the finite soil patch.

    Contact under the tracks continues to sample level ground outside. Keep
    the collision top just below the track settlement to avoid double support.
    """
    field = site.field
    x0, y0 = field.x0, field.y0
    x1 = x0 + field.shape[0] * field.res
    y1 = y0 + field.shape[1] * field.res
    d, z = extent, site.rigid_floor_z
    for name, x, y, u, v in (("West", -d, -d, x0, d), ("East", x1, -d, d, d),
                              ("South", x0, -d, x1, y0), ("North", x0, y1, x1, d)):
        _box(stage, path + "/" + name, (x, y, z), (u, v, -.005))


def _surface_normals(h, res):
    """Unit normals in mesh order. Avoid stacking and normalising a full XYZ temporary."""
    gx, gy = np.gradient(h, res)
    inv = 1. / np.sqrt(1. + gx * gx + gy * gy)
    n = np.empty((*h.shape, 3), dtype=np.float32)
    n[..., 0], n[..., 1], n[..., 2] = -gx * inv, -gy * inv, inv
    return n.reshape(-1, 3)


class HeightSoilScene:
    """site(core soil_height.Site) 하나를 USD 에 놓는다. **world.reset() 전에** 만든다(콜라이더·마찰)."""

    def __init__(self, stage, site, friction: float = I.BASE_PAD_FRICTION, detail=False):
        from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
        self.stage, self.site, self.f = stage, site, site.field
        self.detail = self.boundary = None
        if detail:
            from soil_render import EarthSurface
            self.detail = EarthSurface(site)
        UsdGeom.Xform.Define(stage, ROOT)
        # ── 단단한 바닥 (충돌만) ──
        UsdGeom.Xform.Define(stage, ROOT + "/Rigid")
        z0 = site.rigid_floor_z
        _box(stage, ROOT + "/Rigid/Floor", (-10, -10, z0 - 1.0), (10, 10, z0))
        if site.kind in ("cut", "trench") and site.pad is None:
            add_apron(stage, ROOT + "/Rigid", site, 10.)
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
        if self.detail:
            from soil_render import soil_normal, soil_uv
            soil_normal(stage, mat)
            soil_uv(self.mesh, self._xy)
        (xa, xb), (ya, yb) = (float(X.min()), float(X.max())), (float(Y.min()), float(Y.max()))
        self.mesh.CreateExtentAttr([Gf.Vec3f(xa, ya, -1.0), Gf.Vec3f(xb, yb, 1.0)])
        self._version = None
        self._points = np.empty((len(self._xy), 3), np.float32)
        self._points[:, :2] = self._xy
        self._blocked_ids = np.flatnonzero(site.blocked)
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
        if self.detail:
            from soil_render import SiteBoundary, worksite_horizon
            worksite_horizon(stage, mat)
            soil_uv(outer, np.array(P)[:, :2])
            self.boundary = SiteBoundary(stage, outer, self.detail, self._xy)
        else:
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
        # ── 덤프 상자 ──
        self.box = site.box
        self._box_version = None
        if self.box is not None:
            self._build_box(stage, mat)
            self.update(force=True)

    def _build_box(self, stage, soil_mat):
        from pxr import Gf, UsdGeom, Vt
        from real_visuals import make_material
        b = self.box
        root = ROOT + "/DumpBox"
        _place_in_box_frame(UsdGeom.Xform.Define(stage, root), b)            # 아래 치수는 모두 상자 좌표
        steel = make_material(stage, root + "/Looks/Steel", (*I.REAL_DUMP_BOX_COLOR, 1.0), 0.55, 0.5)
        dark = make_material(stage, root + "/Looks/Rib", (*(0.8 * np.asarray(I.REAL_DUMP_BOX_COLOR)), 1.0), 0.6, 0.5)
        (xa, xb), (ya, yb) = b.outer
        (ia, ib), (ja, jb) = b.x, b.y
        r, rf = b.rim("back"), b.rim("front")
        _vbox(stage, root + "/Floor", (xa, ya, 0.0), (xb, yb, b.floor_z), steel)
        _vbox(stage, root + "/WallBack", (xa, ya, 0.0), (ia, yb, r), steel)            # 뒤 = 뒷문
        _vbox(stage, root + "/WallFront", (ib, ya, 0.0), (xb, yb, rf), steel)          # 앞 = 높은 벽
        _vbox(stage, root + "/WallRight", (ia, ya, 0.0), (ib, ja, r), steel)
        _vbox(stage, root + "/WallLeft", (ia, jb, 0.0), (ib, yb, r), steel)
        t = 0.006                                                                     # 윗테두리·차양 판 두께
        _vbox(stage, root + "/Canopy", (xb - 0.01, ya - 0.004, rf - t), (xb + b.canopy, yb + 0.004, rf), steel)
        for k, (y0, y1) in enumerate(((ya - 0.004, ja), (jb, yb + 0.004))):           # 옆 벽 윗테두리 (바깥으로 4 mm)
            _vbox(stage, root + f"/Rail{k}", (xa, y0, r - t), (ib, y1, r + 0.002), steel)
        _vbox(stage, root + "/RailBack", (xa - 0.004, ya, r - t), (ia, yb, r + 0.002), steel)
        n_rib = 4                                                                     # 바깥 갈빗대 (보기용)
        for k, x in enumerate(np.linspace(xa + 0.05, ib - 0.05, n_rib)):
            for side, (y0, y1) in enumerate(((ya - 0.005, ya), (yb, yb + 0.005))):
                _vbox(stage, root + f"/Rib{k}_{side}", (x - 0.003, y0, 0.0), (x + 0.003, y1, r - t), dark, collide=False)
        for k, y in enumerate(np.linspace(ya + 0.05, yb - 0.05, 2)):
            _vbox(stage, root + f"/RibBack{k}", (xa - 0.005, y - 0.003, 0.0), (xa, y + 0.003, r - t), dark,
                  collide=False)
        # 상자 안 흙 메시: 칸 중심 + 안쪽 벽 면 테두리 (가장자리 칸 높이를 벽까지 늘인다)
        bf = b.field
        nx, ny = bf.shape
        gx = np.r_[ia, bf.xs(), ib]
        gy = np.r_[ja, bf.ys(), jb]
        X, Y = np.meshgrid(gx, gy, indexing="ij")
        self._box_xy = np.stack([X.ravel(), Y.ravel()], 1).astype(np.float32)
        self._box_shape = (nx + 2, ny + 2)
        mesh = UsdGeom.Mesh.Define(stage, ROOT + "/BoxSoil")
        _place_in_box_frame(mesh, b)
        mx, my = self._box_shape
        ii, jj = np.meshgrid(np.arange(mx - 1), np.arange(my - 1), indexing="ij")
        v = (ii * my + jj).ravel()
        quads = np.stack([v, v + my, v + my + 1, v + 1], 1)
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads), 4, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.ravel().astype(np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateExtentAttr([Gf.Vec3f(float(ia), float(ja), -0.1), Gf.Vec3f(float(ib), float(jb), 1.0)])
        if self.detail:
            from soil_render import soil_uv
            soil_uv(mesh, self._box_xy)
            mesh.CreateDisplayColorAttr([Gf.Vec3f(.154, .089, .052)])
        else:
            mesh.CreateDisplayColorAttr([Gf.Vec3f(*map(float, self._lin[1]))])
        from pxr import UsdShade
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(soil_mat)
        self._box_pts = mesh.CreatePointsAttr()
        self._box_nrm = mesh.CreateNormalsAttr()
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    def _update_box(self, force: bool) -> bool:
        b = self.box
        if b is None or (not force and b.field.version == self._box_version):
            return False
        from pxr import Vt
        bf = b.field
        h = np.pad(bf.h, 1, mode="edge")
        empty = np.pad(bf.h - bf.floor < 2e-4, 1, mode="edge")
        z = np.where(empty, b.floor_z - 0.003, h)                       # 빈 칸은 바닥판 속으로 (강판이 보이게)
        pts = np.empty((z.size, 3), np.float32)
        pts[:, :2] = self._box_xy
        pts[:, 2] = z.ravel()
        n = _surface_normals(z, bf.res)
        self._box_pts.Set(Vt.Vec3fArray.FromNumpy(pts))
        self._box_nrm.Set(Vt.Vec3fArray.FromNumpy(n))
        self._box_version = bf.version
        return True

    def update(self, force: bool = False) -> bool:
        """흙이 바뀌었으면 메시를 다시 쓴다. 반환: 썼는지."""
        wrote_box = self._update_box(force) if getattr(self, "box", None) is not None else False
        if not force and self.f.version == self._version:
            return wrote_box
        from pxr import Vt
        f = self.f
        if self.detail:
            h, col = self.detail.sample()
            if self.boundary is not None:
                self.boundary.update(h)
        else:
            h = f.h
            w = np.clip(f.loose / 0.01, 0.0, 1.0).ravel()[:, None]
            col = (1 - w) * self._lin[0] + w * self._lin[1]
        self._points[:, 2] = h.ravel()
        # Keep the soil surface under the truck hidden below its steel floor.
        self._points[self._blocked_ids, 2] -= .004
        self._pts.Set(Vt.Vec3fArray.FromNumpy(self._points))
        self._nrm.Set(Vt.Vec3fArray.FromNumpy(_surface_normals(h, f.res)))
        self._col.Set(Vt.Vec3fArray.FromNumpy(np.asarray(col, np.float32)))
        self._version = f.version
        return True


class BucketLoadVisual:
    """버킷에 담긴 흙 (보기용): 보이는 버킷 옆모습을 버킷 등 안쪽 점(REAL_DESIGN_GEOM bucket_heap_center) 쪽으로
    √(채운 비율) × 0.9 로 줄여 안쪽 폭으로 민 덩어리 — 채움 5~90 % 에서 옆모습 밖으로 안 나온다(흙 계산용 bucket.poly·하중 중심은
    힌지를 감싸 윗판 위로·입 밖으로 삐져나왔다, 11-21).
    그리는 step 마다 버킷 링크 자세 · 크기를 다시 놓는다. 비면 숨긴다."""

    def __init__(self, stage, bucket):
        from pxr import UsdGeom, UsdShade, Vt
        from excavator_core import real_shape as RS
        self.b = bucket
        hw = (I.REAL_BUCKET_WIDTH_M - 2 * I.REAL_BUCKET_PLATE_M) / 2 - 0.002
        from excavator_core.real_design import bucket_visual_side
        self.c = c = np.asarray(I.REAL_DESIGN_GEOM["bucket_heap_center"], float)
        V, T = RS.extrude(bucket_visual_side() - c, -hw, hw)      # 줄이는 중심이 원점 → 크기만 바꾸면 그 쪽으로 준다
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
        # 고봉(11-25): 평적 용량을 넘는 흙 = 입 직사각형 위 모임지붕(용마루 = 입 긴 변 방향). 높이 H 면 부피
        #   H · b(3a − b)/6 (core BucketGeom.heap_volume 과 같은 모양) → 넘친 부피로 H 를 정한다.
        a, w = bucket.mouth_len, bucket.inner_width
        self._lip = np.asarray(bucket.lip, float)
        self._e1 = (self._lip[1] - self._lip[0]) / a
        self._n = np.asarray(bucket.mouth_normal, float)
        self._hw = w / 2 - 0.002
        self._k_h = 6.0 / (w * (3 * a - w))
        self.mxf = UsdGeom.Xform.Define(stage, ROOT + "/BucketMound")
        self.mound = UsdGeom.Mesh.Define(stage, ROOT + "/BucketMound/Heap")
        #   꼭짓점: 0..3 = 입 네 모서리(lip0 −y, lip0 +y, lip1 +y, lip1 −y), 4·5 = 용마루 (lip0 쪽, lip1 쪽)
        self.mound.CreateFaceVertexCountsAttr([4, 4, 3, 3])
        self.mound.CreateFaceVertexIndicesAttr([0, 3, 5, 4, 1, 4, 5, 2, 0, 4, 1, 3, 2, 5])
        self.mound.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        self.mound.CreateDoubleSidedAttr(True)
        self._mpts = self.mound.CreatePointsAttr()
        if mat:
            UsdShade.MaterialBindingAPI.Apply(self.mound.GetPrim()).Bind(mat)
        self.mop = self.mxf.AddTransformOp()
        self.mimg = UsdGeom.Imageable(self.mxf.GetPrim())
        self.mshown = None

    def _update_mound(self, R, p, load_m3):
        from pxr import Gf, Vt
        over = load_m3 - self.b.capacity
        show = over > 2e-6
        if show != self.mshown:
            (self.mimg.MakeVisible if show else self.mimg.MakeInvisible)()
            self.mshown = show
        if not show:
            return
        H = self._k_h * over
        L0, L1 = self._lip
        a = self.b.mouth_len
        r = min(self._hw, a / 2)                                   # 용마루 끝 = 입 끝에서 반폭 안쪽
        top0, top1 = L0 + self._e1 * r + self._n * H, L1 - self._e1 * r + self._n * H
        xz = [L0, L0, L1, L1, top0, top1]
        ys = [-self._hw, self._hw, self._hw, -self._hw, 0.0, 0.0]
        pts = np.array([(q[0], y, q[1]) for q, y in zip(xz, ys)], np.float32)
        self._mpts.Set(Vt.Vec3fArray.FromNumpy(pts))
        M = np.eye(4)
        M[:3, :3] = np.asarray(R, float)
        M[:3, 3] = np.asarray(p, float)
        self.mop.Set(Gf.Matrix4d(*M.T.ravel()))

    def update(self, R, p, load_m3):
        from pxr import Gf
        self._update_mound(R, p, load_m3)
        fill = float(np.clip(load_m3 / self.b.capacity, 0.0, 1.0))
        show = fill > 0.02
        if show != self.shown:
            (self.img.MakeVisible if show else self.img.MakeInvisible)()
            self.shown = show
        if not show:
            return
        s = 0.9 * np.sqrt(fill)
        c = np.array([self.c[0], 0.0, self.c[1]])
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
        self.base = view.get_body_index("base_link")
        self.cab = view.get_body_index("cab")
        self.error = None

    def apply(self, origin, wrenches, base_contact=None):
        o = np.asarray(origin, float)
        F = np.zeros((1, self.pv.max_links, 3), np.float32)
        T, P = np.zeros_like(F), np.zeros_like(F)
        f_tot, t_tot = np.zeros(3), np.zeros(3)
        for pt, fv in wrenches:
            f_tot += fv
            t_tot += np.cross(np.asarray(pt, float) - o, fv)
        F[0, self.idx], T[0, self.idx], P[0, self.idx] = f_tot, t_tot, o
        if base_contact is not None:
            # Submit all external reactions in the same physics step.
            # Moments are about their link origins in world axes.
            P[0, self.base], F[0, self.base], T[0, self.base] = base_contact[:3]
            if len(base_contact) == 6:
                P[0, self.cab], F[0, self.cab], T[0, self.cab] = base_contact[3:]
        ok = self.pv.apply_forces_and_torques_at_position(F, T, P, np.array([0], np.uint32), True)
        if ok is False:
            self.error = "apply_forces_and_torques_at_position returned False"
            raise RuntimeError(self.error)
        return f_tot, t_tot
