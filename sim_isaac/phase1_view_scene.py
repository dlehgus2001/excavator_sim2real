"""
phase1_view_scene.py — 1차 연구 RL 뷰어(learning/view_phase1.py)의 그림: phase1_rl Terrain(torch 높이맵)의 env 하나를 USD 로.

학습 백엔드처럼 흙·트럭은 PhysX 물체가 아니다 — 흙은 torch 배열이고 버킷에 힘으로만 작용한다. 그래서 Isaac GUI 를 켜도
굴착기만 보였다. 여기서 그 배열을 따라가는 메시를 놓는다 (보기만, 충돌 없음).

  - 흙 메시 /World/Soil/Env/Surface: 칸 중심 꼭짓점 사각형 메시. 흐트러진 흙은 밝게, 목표면보다 5 mm 넘게 판 칸(과굴착)은 파랗게.
    트럭 자리(blocked) 칸은 트럭 바닥 밑으로 내린다. 높이맵 밖은 z 0 평지.
  - 트럭 적재함 /World/Soil/Env/Truck: I.REAL_DUMP_BOX 치수 (바닥판·벽 넷·앞 벽 3 cm 높게·차양), 긴 변 = 반경 방향(u),
    앞 = 굴착기에서 먼 쪽(+u). 안의 흙 = box_m3 를 안쪽 바닥 넓이로 나눈 높이의 평평한 층 (학습 백엔드도 상자 안은 부피만 센다).
  - 버킷 속 흙 = soil_render.BucketFill (teleop_real 상세 그림과 같다, view_phase1 이 놓는다).
  - sim.soil_model "grid" 는 이 그림 대신 GridSoilView (아래, teleop_real --site 와 같은 흙 그림).
"""
from __future__ import annotations

import numpy as np

from excavator_core import interface as I

ROOT = "/World/Soil"


def _cube(stage, path, lo, hi, mat):
    from pxr import Gf, UsdGeom, UsdShade
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    xf = UsdGeom.XformCommonAPI(c)
    xf.SetTranslate(Gf.Vec3d(*((lo + hi) / 2)))
    xf.SetScale(Gf.Vec3f(*(hi - lo)))
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
    return c


class Phase1SoilView:
    def __init__(self, stage, terrain, env_id: int = 0, origin=(0.0, 0.0, 0.0)):
        from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
        from real_visuals import make_material, srgb_to_linear
        t = self.t = terrain
        self.i = int(env_id)
        UsdGeom.Xform.Define(stage, ROOT)
        env = UsdGeom.Xform.Define(stage, ROOT + "/Env")
        UsdGeom.XformCommonAPI(env).SetTranslate(Gf.Vec3d(*map(float, origin)))
        # 재질 — BucketLoadVisual 이 이 경로를 찾는다
        self.mat = mat = make_material(stage, ROOT + "/Looks/Soil", (*I.REAL_SOIL_COLOR, 1.0), 0.95, 0.0)
        reader = UsdShade.Shader.Define(stage, ROOT + "/Looks/Soil/ColorReader")
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
        lin = srgb_to_linear(I.REAL_SOIL_COLOR)
        reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*map(float, lin)))
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
        UsdShade.Shader(stage.GetPrimAtPath(ROOT + "/Looks/Soil/Shader")).CreateInput(
            "diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(), "result")
        self._c_soil = np.asarray(lin, np.float32)
        self._c_loose = np.asarray(srgb_to_linear(I.REAL_SOIL_LOOSE_COLOR), np.float32)
        self._c_over = np.asarray(srgb_to_linear((0.25, 0.45, 0.85)), np.float32)
        # 흙 메시
        n = t.n
        self.mesh = UsdGeom.Mesh.Define(stage, ROOT + "/Env/Surface")
        ii, jj = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
        v = (ii * n + jj).ravel()
        quads = np.stack([v, v + n, v + n + 1, v + 1], 1)
        self.mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads), 4, np.int32)))
        self.mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.ravel().astype(np.int32)))
        self.mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        self.mesh.CreateDoubleSidedAttr(True)
        self._pts = self.mesh.CreatePointsAttr()
        self._nrm = self.mesh.CreateNormalsAttr()
        self.mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        self._col = UsdGeom.PrimvarsAPI(self.mesh).CreatePrimvar(
            "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(mat)
        X, Y = t.X.cpu().numpy(), t.Y.cpu().numpy()
        self._xy = np.stack([X.ravel(), Y.ravel()], 1).astype(np.float32)
        xa, xb, ya, yb = float(X.min()), float(X.max()), float(Y.min()), float(Y.max())
        self.mesh.CreateExtentAttr([Gf.Vec3f(xa, ya, -1.0), Gf.Vec3f(xb, yb, 1.0)])
        # 높이맵 밖 평지 (z 0)
        R = 6.0
        outer = UsdGeom.Mesh.Define(stage, ROOT + "/Env/Outer")
        P = [(-R, -R), (R, -R), (R, R), (-R, R), (xa, ya), (xb, ya), (xb, yb), (xa, yb)]
        outer.CreatePointsAttr([Gf.Vec3f(x, y, 0.0) for x, y in P])
        outer.CreateFaceVertexCountsAttr([4, 4, 4, 4])
        outer.CreateFaceVertexIndicesAttr([0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
        outer.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 8)
        outer.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        outer.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        outer.CreateDisplayColorAttr([Gf.Vec3f(*map(float, lin))])
        UsdShade.MaterialBindingAPI.Apply(outer.GetPrim()).Bind(mat)
        self.truck = _Truck(stage, t, self.i)
        self.update()

    def update(self):
        from pxr import Vt
        t, i = self.t, self.i
        h = t.h[i].float().cpu().numpy()
        design = t.design[i].float().cpu().numpy()
        loose = t.loose[i].float().cpu().numpy()
        blocked = t.blocked[i].cpu().numpy().ravel()
        pts = np.empty((h.size, 3), np.float32)
        pts[:, :2] = self._xy
        pts[:, 2] = h.ravel()
        pts[blocked, 2] = -0.01                                  # 트럭 자리: 바닥판 밑으로
        gx, gy = np.gradient(h, t.res)
        nrm = np.stack([-gx, -gy, np.ones_like(h)], -1).reshape(-1, 3)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        w = np.clip(loose / 0.01, 0.0, 1.0).ravel()[:, None]
        col = (1 - w) * self._c_soil + w * self._c_loose
        over = np.clip((design - h - 0.005) / 0.01, 0.0, 1.0).ravel()[:, None]      # 목표면보다 5 mm 넘게 판 칸
        col = (1 - over) * col + over * self._c_over
        self._pts.Set(Vt.Vec3fArray.FromNumpy(pts))
        self._nrm.Set(Vt.Vec3fArray.FromNumpy(nrm.astype(np.float32)))
        self._col.Set(Vt.Vec3fArray.FromNumpy(col.astype(np.float32)))
        self.truck.update()


class _Truck:
    def __init__(self, stage, t, i):
        from pxr import UsdGeom
        from real_visuals import make_material
        self.t, self.i = t, i
        b = I.REAL_DUMP_BOX
        L, W, H, wl, ft = b["inner_len"] / 2, b["inner_w"] / 2, b["inner_h"], b["wall"], b["floor_t"]
        fx = b.get("front_extra_h", 0.0)
        self.xf = UsdGeom.Xform.Define(stage, ROOT + "/Env/Truck")
        self.op_t = self.xf.AddTranslateOp()
        self.op_r = self.xf.AddRotateZOp()
        m = make_material(stage, ROOT + "/Looks/Truck", (0.80, 0.62, 0.12, 1.0), 0.6, 0.2)
        p = ROOT + "/Env/Truck/"
        rim = ft + H
        _cube(stage, p + "Floor", (-L - wl, -W - wl, 0.0), (L + wl, W + wl, ft), m)
        _cube(stage, p + "Back", (-L - wl, -W - wl, ft), (-L, W + wl, rim), m)                # 굴착기 쪽 (뒷문)
        _cube(stage, p + "Front", (L, -W - wl, ft), (L + wl, W + wl, rim + fx), m)            # 먼 쪽 (높은 앞 벽)
        _cube(stage, p + "Left", (-L, W, ft), (L, W + wl, rim), m)
        _cube(stage, p + "Right", (-L, -W - wl, ft), (L, -W, rim), m)
        c = b.get("canopy", 0.0)
        if c > 0:
            _cube(stage, p + "Canopy", (L + wl, -W - wl, rim + fx - 0.004), (L + wl + c, W + wl, rim + fx), m)
        self.soil = UsdGeom.Cube.Define(stage, p + "Load")
        self.soil.CreateSizeAttr(1.0)
        from pxr import UsdShade
        UsdShade.MaterialBindingAPI.Apply(self.soil.GetPrim()).Bind(UsdShade.Material.Get(stage, ROOT + "/Looks/Soil"))
        self.soil_xf = UsdGeom.XformCommonAPI(self.soil)
        self.img = UsdGeom.Imageable(self.soil.GetPrim())
        self.L, self.W, self.H, self.ft = L, W, H, ft
        self._pose = None

    def update(self):
        from pxr import Gf
        t, i = self.t, self.i
        c = t.box_c[i].cpu().numpy()
        az = float(t.box_az[i])
        pose = (round(float(c[0]), 5), round(float(c[1]), 5), round(az, 5))
        if pose != self._pose:
            self.op_t.Set(Gf.Vec3d(float(c[0]), float(c[1]), 0.0))
            self.op_r.Set(float(np.degrees(az)))
            self._pose = pose
        vol = float(t.box_m3[i])
        lvl = min(vol / (4 * self.L * self.W), self.H)
        if lvl < 1e-4:
            self.img.MakeInvisible()
            return
        self.img.MakeVisible()
        self.soil_xf.SetTranslate(Gf.Vec3d(0.0, 0.0, self.ft + lvl / 2))
        self.soil_xf.SetScale(Gf.Vec3f(2 * self.L - 0.002, 2 * self.W - 0.002, lvl))


def _disable_colliders(stage, root: str) -> int:
    """root 아래 충돌 prim 을 끈다 (그림 전용 — 충돌은 학습 백엔드의 작업장 콜라이더가 맡는다). 반환: 끈 수."""
    from pxr import Usd, UsdPhysics
    prim = stage.GetPrimAtPath(root)
    n = 0
    for p in Usd.PrimRange(prim):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
            n += 1
    return n


class GridSoilView:
    """sim.soil_model "grid" 의 흙 그림 = teleop_real --site 와 같은 그림 (main-2 `HeightSoilScene(detail=True)` 흙 표면·트럭·
    적재함 흙 + `SoilDetail` 흙 덩이·날아가는 흙·적재함 흙 덩이). env i 의 soil_grid 상태(GridTerrain.cells·bed·packet)를 numpy
    site 로 비춰 그린다. 그 site 는 그림 전용이라 HeightSoilScene 이 만드는 콜라이더는 끈다 (충돌 = 백엔드 작업장 콜라이더).

    update()        흙 표면·적재함 (5 Hz 정도로)
    update_stream() 날아가는 흙만 (그릴 때마다 — 쏟는 흙이 끊기지 않게)
    """

    def __init__(self, stage, terrain, env_id: int = 0, origin=(0.0, 0.0, 0.0)):
        from pxr import Gf, UsdGeom
        from soil_grid.solver import make_site
        from soil_height_scene import HeightSoilScene
        from soil_render import SoilDetail
        import warp as wp
        self.t, self.i = terrain, int(env_id)
        self.site = site = make_site("cut")
        self._packet = wp.to_torch(terrain.batch.s.packet)
        self.packets = np.zeros((self._packet.shape[1], 4), np.float32)
        site.field.imprint = np.zeros_like(site.field.h)
        self._copy_soil()
        UsdGeom.XformCommonAPI(UsdGeom.Xform.Define(stage, ROOT)).SetTranslate(Gf.Vec3d(*map(float, origin)))
        self.scene = HeightSoilScene(stage, site, detail=True, root=ROOT)
        self.n_colliders_off = _disable_colliders(stage, ROOT)
        self.scene.detail.material = self._material()
        self.detail = SoilDetail(stage, site, self.packets)
        self.update()

    def _material(self) -> str:
        """흙 표면 그림 프리셋 = env 흙 밀도에 가장 가까운 I.REAL_SOIL_MATERIALS (학습 흙은 프리셋 사이 보간)."""
        d = float(self.t.soil.v["density"][self.i])
        names = [n for n in ("dry", "default", "moist") if n in I.REAL_SOIL_MATERIALS]
        return min(names, key=lambda n: abs(float(I.REAL_SOIL_MATERIALS[n]["density"]) - d))

    def _copy_soil(self):
        t, i, f = self.t, self.i, self.site.field
        c = t.cells[i].float().cpu().numpy()
        f.h[:], f.loose[:], f.imprint[:] = c[..., 0], c[..., 1], c[..., 2]
        f.version += 1
        b = t.bed[i].float().cpu().numpy()
        bf = self.site.box.field
        bf.h[:], bf.loose[:] = b[..., 0], b[..., 1]
        bf.version += 1

    def update(self):
        self._copy_soil()
        if self.scene.detail is not None:
            self.scene.detail.material = self._material()
        self.scene.update()
        self.update_stream()

    def update_stream(self):
        self.packets[:] = self._packet[self.i].float().cpu().numpy()
        self.detail.update()
