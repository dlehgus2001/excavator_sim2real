"""
real_visuals.py — 실기 모형의 **움직이는 그림** (Isaac): 유압 실린더 · 버킷 링크 장치 + 재질 손질. 물리 없음, 보기용.

둘 다 두 링크 사이에서 길이·각이 변해 URDF 로 못 나타낸다 → 매 step core 가 계산한 핀 위치로 다시 놓는다.
  유압 실린더 (interface.REAL_HYD_CYLINDERS): 통 = 바닥 핀에서 (끝 캡 · 앞 글랜드 · 씰 링), 로드 = 로드 핀에서 (로드 눈).
    길이는 관절 범위에서의 최소·최대 핀 거리로 정한다(가장 줄었을 때 로드가 통 뒤로 안 삐져나오고, 가장 늘었을 때도 통 안에
    조금 남게). 버킷 실린더 로드는 링크 장치가 만나는 핀에 붙는다.
  버킷 링크 장치 (real_design.bucket_linkage, 4 절): 가이드 링크(암 축 S → 핀 J) 두 장 · H 링크(버킷 핀 E → J) 두 장 + 둥근
    눈 · H 가로 웹 · J 가로 핀.
  재질 (polish_materials): Codex 디자인 검토(11-18) 제안 거칠기·금속감 — 도장 0.4/0 · 숯색·궤도 0.65/0.05 · 닳은 강철 0.45/0.75 ·
    로드 0.18/0.95 · 유리 0.15/0. 가져온 재질(URDF 색)의 색으로 종류를 알아낸다.
"""
from __future__ import annotations

import numpy as np

from excavator_core import interface as I, real_shape as RS

LINKS = ("cab", "boom", "stick", "bucket")
FINISH = {   # 색 이름 → (거칠기, 금속감)
    "paint": (0.40, 0.0), "charcoal": (0.65, 0.05), "black": (0.65, 0.05), "rubber": (0.80, 0.0), "track": (0.70, 0.10),
    "wear": (0.45, 0.75), "teeth": (0.45, 0.75), "rod": (0.18, 0.95), "glass": (0.15, 0.0), "glass2": (0.15, 0.0),
    "bucket": (0.60, 0.10), "red": (0.30, 0.0), "lamp": (0.30, 0.0), "slat": (0.55, 0.10), "seat": (0.80, 0.0),
}
OPACITY = {"glass": 0.4, "glass2": 0.4}   # 운전실 유리 반투명 (검토 4차: 속이 빈 운전실 + 좌석이 보이게)


def _quat_z_to(u):
    """z 축을 단위벡터 u 로 돌리는 쿼터니언 (w, x, y, z)."""
    c = float(u[2])
    if c < -0.999999:
        return (0.0, 1.0, 0.0, 0.0)
    a = np.cross([0.0, 0.0, 1.0], u)
    q = np.array([1.0 + c, a[0], a[1], a[2]])
    return tuple(q / np.linalg.norm(q))


def _length_range(n=600, seed=0):
    """관절 범위에서 실린더별 (최소, 최대) 핀 거리 — core FK(urdf.link_pose)로 (관절 끝 자세도 넣는다)."""
    from excavator_core import urdf as U
    text = U.build_real_urdf()
    lo = np.array([I.REAL_JOINT_LIMITS[k][0] for k in I.JOINT_NAMES[:3]])
    hi = np.array([I.REAL_JOINT_LIMITS[k][1] for k in I.JOINT_NAMES[:3]])
    corners = np.array(np.meshgrid(*zip(lo, hi), indexing="ij")).reshape(3, -1).T
    qs = np.vstack([np.random.default_rng(seed).uniform(lo, hi, (n, 3)), corners])
    qs = np.c_[qs, np.zeros(len(qs))]
    L = []
    for q in qs:
        poses = {k: U.link_pose(text, q, k) for k in LINKS}
        L.append([np.linalg.norm(b - a) for _, a, b, _, _ in RS.hyd_cylinder_segments(poses)])
    L = np.array(L)
    return L.min(0), L.max(0)


def srgb_to_linear(c):
    """sRGB → 선형 (URDF importer 가 색을 이렇게 바꾼다: 0.9 → 0.787)."""
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def make_material(stage, path, rgba, rough, metal):
    from pxr import Gf, Sdf, UsdShade
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, srgb_to_linear(rgba[:3]))))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metal))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


class _Segment:
    """두 점 사이 원기둥(또는 납작한 막대) 하나 — translate · orient · scale 로 매 step 다시 놓는다."""

    def __init__(self, stage, path, material, radius=None, bar=None):
        from pxr import Gf, UsdGeom, UsdShade
        self.Gf = Gf
        if bar is None:
            g = UsdGeom.Cylinder.Define(stage, path)
            g.CreateAxisAttr("Z")
            g.CreateRadiusAttr(float(radius))
            g.CreateHeightAttr(1.0)
            self.base = (1.0, 1.0)
        else:                                            # 납작한 막대 (폭, 두께) — 큐브 크기 1
            g = UsdGeom.Cube.Define(stage, path)
            g.CreateSizeAttr(1.0)
            self.base = bar
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material)
        x = UsdGeom.Xformable(g)
        self.t, self.o, self.s = x.AddTranslateOp(), x.AddOrientOp(), x.AddScaleOp()

    def place(self, a, u, length, side=None):
        """a 에서 u 방향으로 length. side 가 있으면 막대의 두께 방향 = side."""
        Gf = self.Gf
        self.t.Set(Gf.Vec3d(*map(float, a + u * length / 2)))
        if side is None:
            q = _quat_z_to(u)
        else:
            z = u
            x = np.cross(side, z); x /= max(np.linalg.norm(x), 1e-9)
            from excavator_core.mass_props import _quat_from_matrix
            q = _quat_from_matrix(np.c_[x, np.cross(z, x), z])
        self.o.Set(Gf.Quatf(*map(float, q)))
        self.s.Set(Gf.Vec3f(float(self.base[0]), float(self.base[1]), float(length)))


class HydCylinders:
    """유압 실린더 + 버킷 링크 장치 그림. update(link_poses) — {링크: (R [3,3], p [3]) world}."""

    def __init__(self, stage, root="/World/RealMovingParts"):
        Cc = I.REAL_COLORS
        mats = {k: make_material(stage, f"{root}/Looks/{k}", Cc[k], *FINISH[k]) for k in ("paint", "rod", "charcoal")}
        lmin, lmax = _length_range()
        self.barrel = 0.95 * lmin
        self.rod = lmax - 0.9 * self.barrel
        self.cyl = []
        for name, *_rest, rb, rr in I.REAL_HYD_CYLINDERS:
            seg = lambda part, r, m: _Segment(stage, f"{root}/{name}_{part}", mats[m], r)
            self.cyl.append(dict(barrel=seg("barrel", rb, "paint"), rod=seg("rod", rr, "rod"),
                                 cap=seg("cap", rb * 1.05, "paint"), gland=seg("gland", rb * 1.12, "paint"),
                                 seal=seg("seal", rr * 1.45, "charcoal"), eye=seg("rod_eye", rr * 1.6, "rod"), rb=rb))
        self.sw = I.REAL_STICK_WIDTH_M / 2
        self.guide = [_Segment(stage, f"{root}/guide_link_{k}", mats["paint"], bar=(0.006, 0.0025)) for k in range(2)]
        self.hlink = [_Segment(stage, f"{root}/h_link_{k}", mats["paint"], bar=(0.007, 0.0030)) for k in range(2)]
        # 눈 반경: 놓는 순서(+가이드 2 · +H 2 · −가이드 2 · −H 2)와 같게 (검토 2차: 뒤바뀌어 있었다)
        self.eyes = [_Segment(stage, f"{root}/link_eye_{k}", mats["paint"], r) for k, r in
                     enumerate((0.0055, 0.0055, 0.0060, 0.0060, 0.0055, 0.0055, 0.0060, 0.0060))]
        self.web = _Segment(stage, f"{root}/h_link_web", mats["paint"], bar=(0.006, 0.004))
        self.gussets = [_Segment(stage, f"{root}/h_link_gusset_{k}", mats["paint"], bar=(0.004, 0.003)) for k in range(2)]
        self.pinJ = _Segment(stage, f"{root}/link_pin", mats["rod"], 0.0040)
        black = make_material(stage, f"{root}/Looks/hose", I.REAL_COLORS["black"], 0.7, 0.0)
        self.hoses = [[_Segment(stage, f"{root}/joint_hose_{h}_{k}", black, I.REAL_DESIGN["hose_r"]) for k in range(13)]
                      for h in range(2)]

    def update(self, link_poses):
        from excavator_core.real_design import bucket_linkage
        for c, (name, a, b, _, _), Lb, Lr in zip(self.cyl, RS.hyd_cylinder_segments(link_poses), self.barrel, self.rod):
            d = b - a
            u = d / max(np.linalg.norm(d), 1e-9)
            c["barrel"].place(a, u, Lb)
            c["cap"].place(a - u * 0.0015, u, 0.003)
            c["gland"].place(a + u * (Lb - 0.004), u, 0.004)
            c["seal"].place(a + u * Lb, u, 0.0015)
            c["rod"].place(b, -u, Lr)
            ys = link_poses["stick"][0][:, 1]                # 로드 눈: 핀 축(팔 옆 방향)
            c["eye"].place(b - ys * 0.0035, ys, 0.007)
        S, E, J = bucket_linkage(link_poses)
        ys = link_poses["stick"][0][:, 1]
        k = 0
        for i, sgn in enumerate((1.0, -1.0)):
            for seg, p0, off, w in ((self.guide[i], S, self.sw + 0.004, 0.0025), (self.hlink[i], E, self.sw + 0.008, 0.003)):
                a, bb = p0 + ys * sgn * off, J + ys * sgn * off
                d = bb - a
                L = float(np.linalg.norm(d))
                seg.place(a, d / max(L, 1e-9), L, side=ys)
                for p in (a, bb):                            # 둥근 눈 (링크 끝)
                    self.eyes[k].place(p - ys * w / 2, ys, w)
                    k += 1
        # H 링크 가로 웹: 링크 선에서 팔 평면 안으로 1 cm 비켜 둔다 — 링크 선 위에 두면 버킷을 다 말 때(138~153°) 암 끝을
        #   관통했다(검토 2차). 각 H 판에서 웹까지 짧은 거싯.
        Rs = link_poses["stick"][0]
        uu = (J - E) / max(np.linalg.norm(J - E), 1e-9)
        ul = Rs.T @ uu
        n_w = Rs @ np.array([-ul[2], 0.0, ul[0]])
        from excavator_core.real_design import H_WEB_T
        m = E + H_WEB_T * (J - E)
        mw = m - 0.010 * n_w
        self.web.place(mw - ys * 0.029, ys, 0.058, side=uu)
        for k, sgn in enumerate((1.0, -1.0)):
            p = m + ys * sgn * 0.029
            self.gussets[k].place(p, -n_w, 0.010, side=ys)
        self.pinJ.place(J - ys * (self.sw + 0.011), ys, 2 * (self.sw + 0.011))
        from excavator_core.real_design import joint_hoses   # 붐–암 관절 유연 호스 (두 링크 자세로 매 step)
        for segs, pts in zip(self.hoses, joint_hoses(link_poses)):
            for seg, a, b in zip(segs, pts[:-1], pts[1:]):
                d = b - a
                L = float(np.linalg.norm(d))
                seg.place(a, d / max(L, 1e-9), L)


def polish_materials(stage, root_path=None):
    """가져온 URDF 재질의 거칠기·금속감을 부품 종류(색)에 맞춘다. 반환: 바꾼 재질 수."""
    from pxr import Usd, UsdShade
    lin = {k: srgb_to_linear(v[:3]) for k, v in I.REAL_COLORS.items()}   # 가져올 때 sRGB → 선형으로 바뀐다
    # 가져온 보이는 형상은 instance 라 그 안의 재질을 못 고친다 → 보이는 형상(*_visual_*)만 instance 를 푼다 (충돌은 그대로)
    for prim in list(stage.Traverse()):
        if prim.IsInstance() and "_visual_" in prim.GetName():
            prim.SetInstanceable(False)
    n = 0
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdShade.Material) or prim.IsInstanceProxy() or "RealMovingParts" in str(prim.GetPath()):
            continue
        dc = prim.GetAttribute("inputs:diffuseColor")
        if not dc or dc.Get() is None:
            continue
        c = np.array(dc.Get(), float)
        name = min(lin, key=lambda k: float(np.abs(lin[k] - c).sum()))
        if float(np.abs(lin[name] - c).sum()) > 0.03:
            continue
        rough, metal = FINISH.get(name, (0.5, 0.0))
        if name in OPACITY:
            rough = 0.12
        for attr, v in (("inputs:roughness", rough), ("inputs:metallic", metal),
                        ("inputs:opacity", OPACITY.get(name, 1.0))):
            a = prim.GetAttribute(attr)
            if a:
                a.Set(float(v))
        n += 1
    return n


def link_poses_from_view(robot):
    """SingleArticulation → 읽기 함수. 읽기 함수() = {링크: (R, p)} world — PhysX 링크 자세(BaseReader 와 같은 길)."""
    from excavator_core import soil_mpm as S
    view = robot._articulation_view
    pv = view._physics_view
    idx = {k: view.get_body_index(k) for k in LINKS}

    def read():
        tf = np.asarray(pv.get_link_transforms()).reshape(-1, pv.max_links, 7)[0]
        return {k: (S.quat_xyzw_to_matrix(tf[i, 3:]), tf[i, :3].astype(float)) for k, i in idx.items()}
    return read
