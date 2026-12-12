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
  절토·터파기 (apply_pc490_appearance): 원래 링크에 PC490 외형을 붙이고 실린더 통만 같은 축·길이의 상세 메시로 그린다.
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
    norm = (2.0 * (1.0 + c)) ** .5
    return ((1.0 + c) / norm, -u[1] / norm, u[0] / norm, 0.)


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


def _segment_quat(u, side):
    if side is None:
        return _quat_z_to(u)
    from excavator_core.mass_props import _quat_from_matrix
    # A single 3-vector per linkage. Avoid temporary arrays for the
    # arbitrary-axis broadcasting path of np.cross on every small bar.
    a, b, c = side
    i, j, k = u
    x, y, z = b*k - c*j, c*i - a*k, a*j - b*i
    inv = 1. / max((x*x + y*y + z*z) ** .5, 1.e-9)
    x, y, z = x * inv, y * inv, z * inv
    return _quat_from_matrix(((x, j*z - k*y, i), (y, k*x - i*z, j), (z, i*y - j*x, k)))


class _Segment:
    """두 점 사이 원기둥(또는 납작한 막대) 하나 — translate · orient · scale 로 매 step 다시 놓는다."""

    def __init__(self, stage, path, material, radius=None, bar=None, jacket=None):
        from pxr import Gf, UsdGeom, UsdShade
        self.Gf = Gf
        if jacket:
            # 단위 반경·높이의 통. 기존 place()가 두 핀을 따라 위치·방향·길이를 정한다.
            g = UsdGeom.Xform.Define(stage, path)
            g.GetPrim().GetReferences().AddReference(jacket, '/PC490/jacket')
            self.base = (radius, radius)
        elif bar is None:
            g = UsdGeom.Cylinder.Define(stage, path)
            g.CreateAxisAttr("Z")
            g.CreateRadiusAttr(float(radius))
            g.CreateHeightAttr(1.0)
            self.base = (1.0, 1.0)
        else:                                            # 납작한 막대 (폭, 두께) — 큐브 크기 1
            g = UsdGeom.Cube.Define(stage, path)
            g.CreateSizeAttr(1.0)
            self.base = bar
        if not jacket:
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material)
        x = UsdGeom.Xformable(g)
        self.t, self.o, self.s = x.AddTranslateOp(), x.AddOrientOp(), x.AddScaleOp()

    def place(self, a, u, length, side=None):
        """a 에서 u 방향으로 length. side 가 있으면 막대의 두께 방향 = side."""
        Gf = self.Gf
        self.t.Set(Gf.Vec3d(*map(float, a + u * length / 2)))
        q = _segment_quat(u, side)
        self.o.Set(Gf.Quatf(*map(float, q)))
        self.s.Set(Gf.Vec3f(float(self.base[0]), float(self.base[1]), float(length)))


class _Instances:
    """Write all moving visual transforms as three arrays in the work scenes."""

    def __init__(self, stage, root):
        from pxr import UsdGeom
        self.cloud = UsdGeom.PointInstancer.Define(stage, root + "/Parts")
        self.positions = self.cloud.CreatePositionsAttr()
        self.orientations = self.cloud.CreateOrientationsAttr()
        self.scales = self.cloud.CreateScalesAttr()
        self.prototypes = {}
        self.ids = []

    def segment(self, stage, path, material, radius=None, bar=None, jacket=None):
        from pxr import UsdGeom, UsdShade
        key = (material.GetPath(), bar is None, jacket)
        if key not in self.prototypes:
            index = len(self.prototypes)
            self.prototypes[key] = index
            proto = self.cloud.GetPath().AppendChild(f"Prototype{index}")
            if jacket:
                shape = UsdGeom.Xform.Define(stage, proto)
                shape.GetPrim().GetReferences().AddReference(jacket, "/PC490/jacket")
            elif bar is not None:
                shape = UsdGeom.Cube.Define(stage, proto)
                shape.CreateSizeAttr(1.)
            else:
                shape = UsdGeom.Cylinder.Define(stage, proto)
                shape.CreateRadiusAttr(1.)
                shape.CreateHeightAttr(1.)
                shape.CreateAxisAttr("Z")
            if not jacket:
                UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
            self.cloud.CreatePrototypesRel().AddTarget(proto)
        part = _Instance(self, len(self.ids), bar if bar is not None else (radius, radius))
        self.ids.append(self.prototypes[key])
        return part

    def allocate(self):
        self.cloud.CreateProtoIndicesAttr(self.ids)
        # PhysX inspects instancers at startup, before the first frame.
        self.xyz = np.zeros((len(self.ids), 3), dtype="f")
        self.size = np.full_like(self.xyz, 1.e-7)
        self.rot = np.zeros((len(self.ids), 4), dtype=np.float16)
        self.rot[:, 3] = 1.
        self.draw()

    def draw(self):
        from pxr import Vt
        self.positions.Set(Vt.Vec3fArray.FromNumpy(self.xyz))
        self.scales.Set(Vt.Vec3fArray.FromNumpy(self.size))
        self.orientations.Set(Vt.QuathArray.FromNumpy(self.rot))


class _Instance:
    def __init__(self, pool, index, base):
        self.pool, self.i, self.base = pool, index, base

    def place(self, a, u, length, side=None):
        self.pool.xyz[self.i] = a + (.5 * length) * u
        self.pool.size[self.i] = (*self.base, length)
        w, x, y, z = _segment_quat(u, side)
        self.pool.rot[self.i] = x, y, z, w


class _JointHoses:
    """Same two polylines as real_design.joint_hoses, evaluated in one batch."""

    def __init__(self, segments):
        from excavator_core import real_design as design
        # Fixed elbow profiles need filleting only once. Each of the two
        # hoses still follows its own endpoints from the current link poses.
        side = np.array([[0., design.HOSE_Y, 0.], [0., -design.HOSE_Y, 0.]])
        self.a = design.joint_hose_boom_end(0.) + side
        self.b = design.joint_hose_stick_end(0.) + side
        self.t = np.linspace(0., 1., segments + 1)[None, :, None]
        self.bend = 2. * self.t * (1. - self.t)
        self.ds = np.diff(self.bend[0, :, 0])
        self.segments = segments
        self.length = design.HOSE_LEN

    def __call__(self, poses):
        rb, pb = poses["boom"]
        rs, ps = poses["stick"]
        a = pb + self.a @ rb.T
        b = ps + self.b @ rs.T
        axis = rs[:, 1]
        out = .5 * (a + b) - ps
        out -= (out @ axis)[:, None] * axis
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1.e-9)
        # Squared edge length of the quadratic Bezier at a trial offset s
        # is |delta + s * ds * out|^2. Solve with sub-micrometre precision.
        delta = (b - a) / self.segments
        c0 = np.sum(delta * delta, axis=1, keepdims=True)
        c1 = 2. * np.sum(delta * out, axis=1, keepdims=True) * self.ds
        c2 = np.sum(out * out, axis=1, keepdims=True) * self.ds ** 2
        lo, hi = np.zeros((2, 1)), np.full((2, 1), .12)
        for _ in range(21):
            s = .5 * (lo + hi)
            short = np.sqrt(np.maximum(c0 + s * (c1 + s * c2), 0.)).sum(1, keepdims=True) < self.length
            lo, hi = np.where(short, s, lo), np.where(short, hi, s)
        return a[:, None] + self.t * (b - a)[:, None] + self.bend * (lo * out)[:, None]


class HydCylinders:
    """유압 실린더 + 버킷 링크 장치 그림. update(link_poses) — {링크: (R [3,3], p [3]) world}."""

    def __init__(self, stage, root="/World/RealMovingParts", jacket=None):
        self.parts = _Instances(stage, root) if jacket else None
        segment = self.parts.segment if self.parts is not None else _Segment
        Cc = I.REAL_COLORS
        mats = {k: make_material(stage, f"{root}/Looks/{k}", Cc[k], *FINISH[k]) for k in ("paint", "rod", "charcoal")}
        from excavator_core.real_design import cylinder_length_range
        lmin, lmax = cylinder_length_range()
        self.barrel = 0.95 * lmin
        self.rod = lmax - 0.9 * self.barrel
        self.cyl = []
        for name, *_rest, rb, rr in I.REAL_HYD_CYLINDERS:
            def seg(part, r, m, asset=None):
                return segment(stage, f"{root}/{name}_{part}", mats[m], r, jacket=asset)

            self.cyl.append(dict(barrel=seg("barrel", rb, "paint", jacket), rod=seg("rod", rr, "rod"),
                                 cap=seg("cap", rb * 1.05, "paint"), gland=seg("gland", rb * 1.12, "paint"),
                                 seal=seg("seal", rr * 1.45, "charcoal"), eye=seg("rod_eye", rr * I.REAL_LINKAGE_VISUAL["rod_eye_k"], "rod"), rb=rb))
        self.sw = I.REAL_STICK_WIDTH_M / 2
        LV = self.LV = I.REAL_LINKAGE_VISUAL                 # 치수는 core linkage_clearance 와 공용
        self.guide = [segment(stage, f"{root}/guide_link_{k}", mats["paint"], bar=LV["guide_bar"]) for k in range(2)]
        self.hlink = [segment(stage, f"{root}/h_link_{k}", mats["paint"], bar=LV["h_bar"]) for k in range(2)]
        # 눈 반경: 놓는 순서(+가이드 2 · +H 2 · −가이드 2 · −H 2)와 같게 (검토 2차: 뒤바뀌어 있었다)
        self.eyes = [segment(stage, f"{root}/link_eye_{k}", mats["paint"], r) for k, r in
                     enumerate([LV["guide_eye_r"]] * 2 + [LV["h_eye_r"]] * 2 + [LV["guide_eye_r"]] * 2 + [LV["h_eye_r"]] * 2)]
        self.web = segment(stage, f"{root}/h_link_web", mats["paint"], bar=LV["web_bar"])
        self.gussets = [segment(stage, f"{root}/h_link_gusset_{k}", mats["paint"], bar=LV["gusset_bar"]) for k in range(2)]
        self.pinJ = segment(stage, f"{root}/link_pin", mats["rod"], LV["pin_r"])
        black = make_material(stage, f"{root}/Looks/hose", I.REAL_COLORS["black"], 0.7, 0.0)
        self.hoses = [[segment(stage, f"{root}/joint_hose_{h}_{k}", black, I.REAL_DESIGN["hose_r"]) for k in range(13)]
                      for h in range(2)]
        self.hose_points = _JointHoses(len(self.hoses[0]))
        if self.parts is not None:
            self.parts.allocate()

    def update(self, link_poses):
        # Notify the renderer once for the whole linkage, instead of once
        # per translation, rotation and scale on every rod, pin and hose.
        from pxr import Sdf
        with Sdf.ChangeBlock():
            self._place_all(link_poses)
            if self.parts is not None:
                self.parts.draw()

    def _place_all(self, link_poses):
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
            LV = self.LV
            for seg, p0, off, w in ((self.guide[i], S, self.sw + LV["guide_dy"], LV["guide_bar"][1]),
                                    (self.hlink[i], E, self.sw + LV["h_dy"], LV["h_bar"][1])):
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
        mw = m - self.LV["web_off"] * n_w
        wh = self.LV["web_half"]
        self.web.place(mw - ys * wh, ys, 2 * wh, side=uu)
        for k, sgn in enumerate((1.0, -1.0)):
            p = m + ys * sgn * wh
            self.gussets[k].place(p, -n_w, self.LV["web_off"], side=ys)
        ph = self.sw + self.LV["pin_dy"]
        self.pinJ.place(J - ys * ph, ys, 2 * ph)
        for segs, pts in zip(self.hoses, self.hose_points(link_poses)):
            for seg, a, b in zip(segs, pts[:-1], pts[1:]):
                d = b - a
                L = float(np.linalg.norm(d))
                seg.place(a, d / max(L, 1e-9), L)


def apply_pc490_appearance(stage, usd_dir, bodies):
    """기존 링크의 visual만 교체하고 실린더 통에도 쓸 USD 경로를 돌려준다."""
    import shutil
    from pathlib import Path
    from pxr import UsdGeom

    # 한글 경로에서도 상대 텍스처 참조가 풀리도록 importer의 영문 폴더에 함께 둔다.
    source = Path(__file__).resolve().parents[1] / 'assets' / 'pc490'
    folder = usd_dir / 'pc490'
    shutil.copytree(source, folder, dirs_exist_ok=True)
    asset = (folder / 'pc490.usd').resolve().as_posix()
    for body in bodies:
        link = body.GetName()
        visual = UsdGeom.Xform.Define(stage, body.GetPath().AppendChild('PC490'))
        visual.GetPrim().GetReferences().AddReference(asset, '/PC490/' + link)
        if not visual.GetPrim().GetChildren():
            raise RuntimeError(f'PC490 외형을 불러오지 못했습니다: {asset} ({link})')
        for child in body.GetChildren():
            if child.GetName().startswith(link + '_visual_'):
                UsdGeom.Imageable(child).MakeInvisible()
    return asset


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
