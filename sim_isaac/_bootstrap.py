"""
_bootstrap.py — sim_isaac 스크립트들의 공통 준비물.

Isaac Sim 6.0 은 4.5 에서 네임스페이스가 여러 번 바뀌었다. 어떤 경로가 살아 있는지
미리 알 수 없으므로 **import 사다리**로 찾고, 무엇이 잡혔는지 출력한다.
그 출력 자체가 우리에게 6.0 API 를 알려주는 문서가 된다.

이 파일은 Isaac 을 import 하지만 excavator_core 는 아니다 — 골든 룰과 무관.
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                 # pip install -e 안 했어도 돌게
    sys.path.insert(0, str(ROOT))

USD_PATH = ROOT / "assets" / "excavator" / "excavator.usd"


def _try(candidates):
    """(모듈, 이름) 후보를 순서대로 시도해 첫 성공을 반환."""
    errs = []
    for mod, name in candidates:
        try:
            m = __import__(mod, fromlist=[name])
            return getattr(m, name), f"{mod}.{name}"
        except (ImportError, AttributeError) as e:
            errs.append(f"{mod}.{name}: {type(e).__name__}")
    raise ImportError("후보 전부 실패:\n  " + "\n  ".join(errs))


def load_api(verbose: bool = True) -> dict:
    """Isaac Sim API 를 버전 무관하게 끌어온다. SimulationApp 기동 **후** 호출할 것."""
    api = {}
    found = {}

    api["World"], found["World"] = _try([
        ("isaacsim.core.api", "World"),
        ("omni.isaac.core", "World"),
    ])
    api["add_reference_to_stage"], found["add_reference_to_stage"] = _try([
        ("isaacsim.core.utils.stage", "add_reference_to_stage"),
        ("omni.isaac.core.utils.stage", "add_reference_to_stage"),
    ])
    api["Articulation"], found["Articulation"] = _try([
        ("isaacsim.core.prims", "SingleArticulation"),
        ("isaacsim.core.api.articulations", "Articulation"),
        ("isaacsim.core.prims", "Articulation"),
        ("omni.isaac.core.articulations", "Articulation"),
    ])
    # 6.0.1 의 SingleArticulation 에는 set_joint_position_targets 가 없다.
    # 위치 타깃은 apply_action(ArticulationAction(joint_positions=...)) 로만 준다.
    # (set_joint_positions 는 순간이동이라 물리 검증에 쓰면 안 된다.)
    api["ArticulationAction"], found["ArticulationAction"] = _try([
        ("isaacsim.core.utils.types", "ArticulationAction"),
        ("omni.isaac.core.utils.types", "ArticulationAction"),
    ])

    if verbose:
        print("\n[Isaac API 확인]")
        for k, v in found.items():
            print(f"  {k:24s} <- {v}")
        print()
    return api


def default_urdf_tmp():
    """URDF importer 용 영문 임시 폴더 (Windows: C:\\Users\\Public\\excavator_urdf_view)."""
    import os
    return pathlib.Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "excavator_urdf_view"


def use_ascii_tempdir(path):
    """%TEMP%·tempfile 을 영문 경로로 바꾼다 — **SimulationApp 전에.** 사용자 이름이 한글이면 Isaac URDF importer 가
    %TEMP% 에 중간 파일을 못 써 "No mapping for the Unicode character" 로 실패한다(11-18 확인). 반환: 폴더."""
    import os
    import tempfile
    path = pathlib.Path(path)
    if not str(path).isascii():
        raise SystemExit(f"영문 경로여야 한다: {path}")
    (path / "temp").mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = os.environ["TMP"] = str(path / "temp")
    tempfile.tempdir = str(path / "temp")
    return path


def import_urdf_stage(app, urdf, tmp, name, fix_base=True, collision_type="Convex Decomposition", self_collision=False):
    """URDF 폴더(메시 포함)를 영문 경로로 복사 → Isaac URDF importer → 그 USD 를 열고 Physics variant = physx.
    반환: (stage, usd 경로). collision_type 기본 Convex Decomposition — 오목한 버킷을 볼록 껍질 하나로 메우지 않게.
    self_collision=True: 팔 링크끼리 부딪혀 멈춘다(PhysX 는 관절로 바로 이어진 두 링크는 검사하지 않는다 — 그 쌍은 관절 한계로)."""
    import shutil
    import omni.kit.app
    import omni.usd
    urdf = pathlib.Path(urdf)
    src = pathlib.Path(tmp) / "src" / name
    if src.exists():
        shutil.rmtree(src)
    shutil.copytree(urdf.parent, src)
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    cfg = URDFImporterConfig()
    cfg.urdf_path, cfg.usd_path, cfg.fix_base = str(src / urdf.name), str(pathlib.Path(tmp) / "usd" / name), bool(fix_base)
    cfg.collision_type = collision_type
    cfg.allow_self_collision = bool(self_collision)
    usd = str(URDFImporter(cfg).import_urdf())
    omni.usd.get_context().open_stage(usd)
    for _ in range(10):
        app.update()
    stage = get_stage()
    vs = stage.GetDefaultPrim().GetVariantSets()
    if "Physics" in vs.GetNames():
        vs.GetVariantSet("Physics").SetVariantSelection("physx")
    return stage, usd


def set_ground_friction(stage, mu, ground_path="/World/defaultGroundPlane", mat_path="/World/PhysicsMaterials/Ground"):
    """지면 물리 재질: 마찰 μ (결합 = max → 상대가 기본 재질이어도 μ), 반발 0 (결합 = min). **reset 전에.**
    가져온 URDF 의 콜라이더는 instance 안이라 재질을 직접 못 붙인다 — 그래서 지면 쪽에서 정한다."""
    from pxr import PhysxSchema, Sdf, Usd, UsdPhysics, UsdShade
    mat = UsdShade.Material.Define(stage, Sdf.Path(mat_path))
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(float(mu))
    pm.CreateDynamicFrictionAttr(float(mu))
    pm.CreateRestitutionAttr(0.0)
    px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
    px.CreateFrictionCombineModeAttr().Set("max")
    px.CreateRestitutionCombineModeAttr().Set("min")
    n = 0
    root = stage.GetPrimAtPath(ground_path)
    for prim in (Usd.PrimRange(root) if root else ()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
            n += 1
    return n


def align_base_z(stage, root_path, base_path, target_z, verbose=True):
    """base_link 월드 높이가 target_z 가 되도록 루트를 옮긴다.

    **world.reset() 전에 호출할 것.** 현재 높이는 USD 변환에서 직접 계산한다 —
    배치 기본값을 하드코딩하지 않기 위해서다.

    excavator.usd 를 빈 씬에 참조하면 base_link 가 0.702 m 에 놓이지만 ep_0044 를
    수집한 v1 씬은 1.435 m 였다. 그대로 재생하면 tip 이 기록보다 0.733 m 낮게 지나가
    지면 콜라이더를 파고든다 — 추종오차가 물리 충돌로 오염된다.
    """
    try:
        from pxr import Gf, Usd, UsdGeom
    except ImportError:
        print("  pxr 없음 — 루트 높이 조정 건너뜀")
        return None
    base = stage.GetPrimAtPath(base_path)
    root = stage.GetPrimAtPath(root_path)
    if not base or not root:
        print(f"  프림 없음: {base_path} 또는 {root_path}")
        return None
    now = UsdGeom.Xformable(base).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()).ExtractTranslation()[2]
    dz = float(target_z) - float(now)
    x = UsdGeom.Xformable(root)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, dz))
    if verbose:
        print(f"  base_link {now:.4f} -> {target_z:.4f} m (루트 {dz:+.4f} m 이동)")
    return dz


def banner(title: str) -> None:
    print("\n" + "=" * 64)
    print(f"  {title}")
    print("=" * 64)


def get_stage():
    """현재 USD 스테이지."""
    try:
        import omni.usd
        return omni.usd.get_context().get_stage()
    except Exception:
        return None


def set_arm_joint_limits(stage, limits=None, verbose=True):
    """arm 관절 한계를 interface.JOINT_LIMITS (rad) 로 덮어쓴다. **world.reset() 전에 호출할 것.**

    USD 에셋의 한계는 Unity 게임 컨트롤러 값이라 실기와 달랐다(스틱이 붐을 관통, 작업 범위 2/3, cab ±180°) —
    근거는 interface 관절 한계 주석. USD 회전 관절 한계 속성은 degree 다. cab 은 ±I.CAB_TURNS 바퀴의 넓은 유한
    한계로 연속 회전을 낸다: 한계를 없애면(±inf) PhysX 가 관절 위치를 ±2π 에서 감아 위치 드라이브가 폭주했다(11-10).
    set_arm_drive_gains 가 부르므로 보통 따로 부를 필요가 없다. 반환: 바꾼 관절 수.
    """
    import math
    from excavator_core import interface as I
    try:
        from pxr import UsdPhysics
    except ImportError:
        print("  pxr 없음 — 관절 한계 설정 건너뜀")
        return 0
    limits = I.JOINT_LIMITS if limits is None else limits
    n = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        name = prim.GetName()
        if not name.endswith("_joint") or name[:-len("_joint")] not in limits:
            continue
        lo, hi = limits[name[:-len("_joint")]]
        joint = UsdPhysics.RevoluteJoint(prim)
        joint.CreateLowerLimitAttr().Set(float(math.degrees(lo)))
        joint.CreateUpperLimitAttr().Set(float(math.degrees(hi)))
        n += 1
    if verbose:
        print("  관절 한계: " + "  ".join(f"{k} [{math.degrees(a):+.1f}, {math.degrees(b):+.1f}]°"
                                        for k, (a, b) in limits.items()) + f"  ({n} 관절)")
    return n


def set_arm_drive_gains(stage, stiffness, damping, max_force, max_velocity,
                        joint_suffixes=("boom_joint", "stick_joint",
                                        "bucket_joint", "cab_joint"),
                        verbose=True, joint_limits=True):
    """arm 관절의 USD 드라이브 게인을 덮어쓴다. **world.reset() 전에 호출할 것.**

    max_force · max_velocity 는 스칼라(네 관절 공통) 또는 interface.JOINT_NAMES 순서 [boom, stick, bucket, cab] 의
    관절별 값 — 보통 `I.arm_max_torque()` · `I.arm_max_velocity()` (작동기 모델). joint_limits=True 면 관절 한계도
    interface.JOINT_LIMITS 로 덮어쓴다(set_arm_joint_limits) — 드라이브를 거는 스크립트가 한계를 빠뜨리지 않게.

    excavator.usd 원본은 stiffness 625 / damping 5~10 이라 4.5 m 붐이 중력에
    주저앉는다. v1 은 Isaac Lab ImplicitActuatorCfg 로 4e5 / 4e3 을 써서
    open-loop 재생 시 추종오차 최대 0.0072 rad 을 얻었다. 그 값을 그대로 쓴다.

    **단위 주의 (2026-07-20 실측으로 확인).**
    회전 관절의 USD 드라이브 속성은 **도(degree) 기준**이고 Isaac 의
    `dof_properties` 는 **라디안 기준**으로 되읽는다. 즉 57.296 배 차이가 난다.
      - stiffness/damping : USD 값 x 57.296 = Isaac 이 보는 값  -> 나눠서 쓴다
      - maxJointVelocity  : USD 값 / 57.296 = Isaac 이 보는 값  -> 곱해서 쓴다
    이 변환을 빼먹고 rad 기준 값을 그대로 쓰면 maxJointVelocity 5.0 이 5 deg/s
    (=0.087 rad/s) 가 되어 관절이 데모를 전혀 못 따라간다.
    excavator.usd 원본의 17.99 도 deg/s 이며 = 0.314 rad/s — v1 이 겪은
    "0.314 rad/s 고착" 이 바로 이 값이다. 인자는 전부 **rad 기준**으로 받는다.
    """
    import math
    _R2D = 180.0 / math.pi
    try:
        from pxr import UsdPhysics
    except ImportError:
        print("  pxr 없음 — 드라이브 게인 설정 건너뜀")
        return 0
    try:
        from pxr import PhysxSchema
    except ImportError:
        PhysxSchema = None

    import numpy as np
    from excavator_core import interface as I

    def per_joint(value):
        """스칼라 또는 JOINT_NAMES 순서 값 → {관절 이름_joint: 값}. None 은 None."""
        if value is None:
            return None
        v = np.broadcast_to(np.asarray(value, float), (I.N_JOINTS,))
        return {f"{name}_joint": float(x) for name, x in zip(I.JOINT_NAMES, v)}

    force, velocity = per_joint(max_force), per_joint(max_velocity)
    n = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        name = prim.GetName()
        if name not in joint_suffixes:
            continue
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if not drive:
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr().Set("force")
        drive.CreateStiffnessAttr().Set(float(stiffness) / _R2D)   # rad -> deg 기준
        drive.CreateDampingAttr().Set(float(damping) / _R2D)
        drive.CreateMaxForceAttr().Set(force[name])                # 토크는 변환 없음
        if PhysxSchema is not None and velocity is not None:
            api = PhysxSchema.PhysxJointAPI.Get(stage, prim.GetPath())
            if not api:
                api = PhysxSchema.PhysxJointAPI.Apply(prim)
            api.CreateMaxJointVelocityAttr().Set(velocity[name] * _R2D)
        n += 1
    if verbose:
        print(f"  드라이브 게인 설정: {n} 관절 (rad 기준)  stiffness={stiffness:g} damping={damping:g}")
        print("    토크 한계 kN·m  " + "  ".join(f"{k[:-6]} {v / 1e3:g}" for k, v in force.items())
              + ("" if velocity is None else
                 "   속도 한계 rad/s  " + "  ".join(f"{k[:-6]} {v:g}" for k, v in velocity.items())))
        print(f"    -> USD 기록값(deg 기준) stiffness={stiffness / _R2D:g} damping={damping / _R2D:g}")
    if joint_limits:
        set_arm_joint_limits(stage, verbose=verbose)
    return n


def set_wheel_drive_gains(stage, damping, max_force, max_velocity,
                          wheel_suffixes=("wheel_bl_joint", "wheel_br_joint",
                                          "wheel_fl_joint", "wheel_fr_joint"),
                          verbose=True):
    """바퀴 관절을 **속도 드라이브**로 설정한다. **world.reset() 전에 호출할 것.**

    팔(위치 드라이브, stiffness>0)과 달리 바퀴는 위치를 붙잡으면 안 된다. 순수 속도
    드라이브 = stiffness 0, damping 이 곧 속도 게인. 목표 속도는 런타임에서
    apply_action(joint_velocities=) 로 rad/s 로 준다.

    단위는 set_arm_drive_gains 와 동일하게 rad 기준으로 받아 USD(deg 기준)로 변환한다.
    URDF 변환기가 바퀴에도 위치 드라이브(stiffness 100)를 걸어 놨을 수 있어, stiffness 를
    **명시적으로 0** 으로 덮어써야 위치 유지가 속도 제어와 싸우지 않는다.
    """
    import math
    _R2D = 180.0 / math.pi
    try:
        from pxr import UsdPhysics
    except ImportError:
        print("  pxr 없음 — 바퀴 드라이브 설정 건너뜀")
        return 0
    try:
        from pxr import PhysxSchema
    except ImportError:
        PhysxSchema = None

    n = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        if prim.GetName() not in wheel_suffixes:
            continue
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if not drive:
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr().Set("force")
        drive.CreateStiffnessAttr().Set(0.0)                       # 위치 유지 안 함
        drive.CreateDampingAttr().Set(float(damping) / _R2D)       # 속도 게인
        drive.CreateMaxForceAttr().Set(float(max_force))
        if PhysxSchema is not None and max_velocity is not None:
            api = PhysxSchema.PhysxJointAPI.Get(stage, prim.GetPath())
            if not api:
                api = PhysxSchema.PhysxJointAPI.Apply(prim)
            api.CreateMaxJointVelocityAttr().Set(float(max_velocity) * _R2D)
        n += 1
    if verbose:
        print(f"  바퀴 속도 드라이브: {n} 바퀴 (rad 기준)  "
              f"damping={damping:g} max_force={max_force:g} max_vel={max_velocity}")
    return n


def set_wheel_brake(stage, stiffness=None, damping=None, max_force=None,
                    wheel_suffixes=("wheel_bl_joint", "wheel_br_joint",
                                    "wheel_fl_joint", "wheel_fr_joint"),
                    verbose=True):
    """바퀴를 잠근다(주차 브레이크) — free base 로 세울 때. **world.reset() 전에 호출할 것.**

    위치 드라이브(목표 0 = reset 때 각도)로 바퀴가 구르지 않게 붙잡는다. 인자는 rad 기준
    (USD 는 deg 기준이라 set_arm_drive_gains 처럼 변환한다). 기본값은 interface.WHEEL_BRAKE_*.
    """
    import math
    from excavator_core import interface as I
    _R2D = 180.0 / math.pi
    stiffness = I.WHEEL_BRAKE_STIFFNESS if stiffness is None else stiffness
    damping = I.WHEEL_BRAKE_DAMPING if damping is None else damping
    max_force = I.WHEEL_BRAKE_MAX_TORQUE if max_force is None else max_force
    try:
        from pxr import UsdPhysics
    except ImportError:
        print("  pxr 없음 — 바퀴 브레이크 건너뜀")
        return 0
    n = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint) or prim.GetName() not in wheel_suffixes:
            continue
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if not drive:
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr().Set("force")
        drive.CreateStiffnessAttr().Set(float(stiffness) / _R2D)
        drive.CreateDampingAttr().Set(float(damping) / _R2D)
        drive.CreateMaxForceAttr().Set(float(max_force))
        drive.CreateTargetPositionAttr().Set(0.0)
        drive.CreateTargetVelocityAttr().Set(0.0)
        n += 1
    if verbose:
        print(f"  바퀴 브레이크: {n} 바퀴  stiffness={stiffness:g} damping={damping:g} max={max_force:g}")
    return n


def filter_link_collisions(stage, body_path, other_paths, verbose=True, tag=None):
    """강체 body_path(하나 또는 여러 개) 의 콜라이더와 other_paths 사이 충돌만 끈다(다른 물체와는 그대로 부딪힌다).

    USD base_link 콜라이더는 바퀴 바닥 근처까지 내려와 free base 로 세우면 배로 지면에 앉는다
    (disable_link_collision 설명). 콜라이더를 통째로 끄면 brick·흙 더미와도 안 부딪히므로,
    지면·지지대와의 쌍만 거른다 → 하중은 바퀴로만 받는다. **world.reset() 전에 호출할 것.**

    ⚠️ `UsdPhysics.FilteredPairsAPI` 를 articulation 링크에 걸면 PhysX 가 **articulation 전체**
    (바퀴 포함)와 상대의 충돌을 끈다 — 굴착기가 지면을 뚫고 3 s 에 45 m 떨어졌다(11-02 실측).
    그래서 콜라이더 단위인 CollisionGroup 두 개(링크 콜라이더 / 상대)를 서로 거르게 만든다.
    """
    try:
        from pxr import Sdf, Usd, UsdPhysics
    except ImportError:
        return 0
    bodies = [body_path] if isinstance(body_path, str) else list(body_path)
    cols = []
    for bp in bodies:
        prim = stage.GetPrimAtPath(bp)
        if not prim:
            print(f"  프림 없음: {bp}")
            continue
        it = iter(Usd.PrimRange(prim))
        for p in it:                               # 이 링크의 콜라이더만 (자식 강체는 제외)
            if p != prim and p.HasAPI(UsdPhysics.RigidBodyAPI):
                it.PruneChildren()
                continue
            if p.HasAPI(UsdPhysics.CollisionAPI):
                cols.append(p.GetPath())
                it.PruneChildren()
    others = [Sdf.Path(p) for p in other_paths if stage.GetPrimAtPath(p)]
    for p in other_paths:
        if not stage.GetPrimAtPath(p):
            print(f"  충돌 필터 대상 없음: {p}")
    if not cols or not others:
        return 0
    tag = tag or bodies[0].strip("/").replace("/", "_")
    ga = UsdPhysics.CollisionGroup.Define(stage, f"/World/CollisionGroups/{tag}_self")
    gb = UsdPhysics.CollisionGroup.Define(stage, f"/World/CollisionGroups/{tag}_others")
    ga.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(cols)
    gb.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(others)
    ga.CreateFilteredGroupsRel().SetTargets([gb.GetPath()])
    if verbose:
        print(f"  충돌 필터: {', '.join(b.rsplit('/', 1)[-1] for b in bodies)} 콜라이더 {len(cols)} 개 <-> {len(others)} 개")
    return len(others)


_KOREAN_FONTS = ("C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def korean_font_args(verbose=True):
    """GUI 패널 한글 표시용 Kit 인자 — `SimulationApp({..., "extra_args": korean_font_args()})`.

    Kit 기본 글꼴엔 한글 글리프가 없어 패널 한글이 '???' 로 나왔다(GUI 11-03). omni.ui 스타일 "font" 로 글꼴만
    바꿔도 글꼴 아틀라스에 한글 영역이 없어 그대로였다 → Kit 글리프 관리자의 사용자 영역
    (`/app/font/customFontPath` + `/app/font/customRegionFiles`)으로 한글 글리프를 싣는다. 음절 11172 자를 다 실으면
    아틀라스가 커지므로 이 저장소 소스에 쓰인 한글만 모아 영역 파일을 만든다. 글꼴이 없으면 [] (기본 글꼴).
    """
    font = next((p for p in _KOREAN_FONTS if pathlib.Path(p).exists()), None)
    if font is None:
        return []
    chars = set()
    for d in ("sim_isaac", "excavator_core", "soil_mpm"):
        for f in (ROOT / d).glob("*.py"):
            try:
                chars.update(c for c in f.read_text(encoding="utf-8") if "가" <= c <= "힣")
            except (OSError, UnicodeDecodeError):
                pass
    if not chars:
        return []
    region = ROOT / "runs" / ".ui_font" / "hangul.txt"
    region.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(sorted(chars)) + "·→←°³"
    if not region.exists() or region.read_text(encoding="utf-8") != text:
        region.write_text(text, encoding="utf-8")
    if verbose:
        print(f"  패널 한글 글꼴: {font} ({len(chars)} 자)")
    return [f"--/app/font/customFontPath={font}",
            f"--/app/font/customRegionFiles=[{region.as_posix()}]"]


def _link_visual_mesh(stage, link):
    """링크의 보이는 메시(콜라이더·자식 강체 제외) → (verts [V,3] 링크 좌표, tris [T,3]). 없으면 None."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    cache, verts, tris, n = UsdGeom.XformCache(), [], [], 0
    it = iter(Usd.PrimRange(link, Usd.TraverseInstanceProxies()))
    for prim in it:
        if prim != link and (prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI)
                             or prim.GetName() == "collisions"):
            it.PruneChildren()
            continue
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).GetPurposeAttr().Get() == "guide":
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get() or [], float)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], int)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], int)
        if len(pts) == 0 or len(counts) == 0:
            continue
        m = np.array(cache.ComputeRelativeTransform(prim, link)[0])
        verts.append(np.c_[pts, np.ones(len(pts))] @ m[:, :3])
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        for c in np.unique(counts[counts >= 3]):
            s0 = starts[counts == c]
            for k in range(1, c - 1):
                tris.append(np.stack([idx[s0], idx[s0 + k], idx[s0 + k + 1]], 1) + n)
        n += len(pts)
    return (np.vstack(verts), np.vstack(tris)) if verts else None


def _read_mass(prim):
    """MassAPI → (질량, 질량중심 [3], 관성 [3,3] 질량중심 기준, 링크 좌표)."""
    import numpy as np
    from excavator_core.mass_props import quat_to_matrix
    from pxr import UsdPhysics
    api = UsdPhysics.MassAPI(prim)
    m = float(api.GetMassAttr().Get())
    c = np.array(api.GetCenterOfMassAttr().Get() or (0, 0, 0), float)
    d = np.array(api.GetDiagonalInertiaAttr().Get() or (0, 0, 0), float)
    q = api.GetPrincipalAxesAttr().Get()
    R = np.eye(3) if q is None else quat_to_matrix([q.GetReal(), *q.GetImaginary()])
    return m, c, R @ np.diag(d) @ R.T


def _write_mass(prim, m, c, I):
    from excavator_core.mass_props import principal
    from pxr import Gf, UsdPhysics
    api = UsdPhysics.MassAPI.Apply(prim)
    d, q = principal(I)
    api.CreateMassAttr().Set(float(m))
    api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*map(float, c)))
    api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*map(float, d)))
    api.CreatePrincipalAxesAttr().Set(Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3])))


def apply_machine_mass(stage, robot_path, model=None, verbose=True):
    """굴착기 질량 분포를 실기 수준으로 바꾼다(I.MASS_MODEL "spec"). **world.reset() 전, mount·바퀴 질량 전에.**

    앞 작업장치(I.ARM_LINK_MASS_KG): 붐·스틱·버킷은 보이는 메시 강판 껍질로 질량중심·관성을 계산하고, 실린더 링크는
    질량중심을 두고 관성을 질량비로 늘인다. 카운터웨이트(I.COUNTERWEIGHT_*)는 base_link 에서 덜어(질량중심 유지,
    관성 질량비) cab 뒤에 상자로 붙인다. 이유는 interface 질량 모델 주석. 같은 굴착기에 두 번 걸어도 한 번만
    적용된다(루트 프림 `excavator:massModel` 표시). "usd" 면 아무것도 안 한다. 반환: 적용했으면 True.
    """
    import numpy as np
    from excavator_core import interface as I
    from excavator_core.mass_props import box_inertia, combine, shell_mass_properties
    from pxr import Sdf
    model = I.MASS_MODEL if model is None else model
    if model not in I.MASS_MODELS:
        raise ValueError(f"질량 모델은 {I.MASS_MODELS}: {model}")
    root = stage.GetPrimAtPath(robot_path)
    tag = root.GetAttribute("excavator:massModel")
    if tag and tag.Get():
        return False
    if model == "usd":
        return False
    lines = []
    for name, mass in I.ARM_LINK_MASS_KG.items():
        prim = stage.GetPrimAtPath(f"{robot_path}/{name}")
        m0, c0, I0 = _read_mass(prim)
        mesh = _link_visual_mesh(stage, prim) if name in I.ARM_MESH_MASS_LINKS else None
        if name in I.ARM_MESH_MASS_LINKS and mesh is None:
            raise ValueError(f"보이는 메시 없음: {prim.GetPath()}")
        if mesh is not None:
            _, c, ipm = shell_mass_properties(*mesh)
            Inew = mass * ipm
        else:
            c, Inew = c0, I0 * (mass / m0)
        _write_mass(prim, mass, c, Inew)
        lines.append(f"{name} {m0:.0f}->{mass:.0f}")
    base = stage.GetPrimAtPath(f"{robot_path}/base_link")
    cab = stage.GetPrimAtPath(f"{robot_path}/cab")
    mb, cb, Ib = _read_mass(base)
    cw = float(I.COUNTERWEIGHT_KG)
    if mb - cw <= 0.1 * mb:
        raise ValueError(f"카운터웨이트 {cw} kg 이 차체 {mb} kg 에 비해 너무 크다")
    _write_mass(base, mb - cw, cb, Ib * ((mb - cw) / mb))
    mc, cc, Ic = _read_mass(cab)
    m_new, c_new, I_new = combine([(mc, cc, Ic),
                                   (cw, I.COUNTERWEIGHT_CENTER_CAB, box_inertia(cw, I.COUNTERWEIGHT_SIZE_M))])
    _write_mass(cab, m_new, c_new, I_new)
    root.CreateAttribute("excavator:massModel", Sdf.ValueTypeNames.String).Set(model)
    if verbose:
        print(f"  질량 모델 spec: {', '.join(lines)} kg · 카운터웨이트 {cw:.0f} kg (차체 {mb:.0f}->{mb - cw:.0f}, "
              f"cab {mc:.0f}->{m_new:.0f}, cab 질량중심 x {cc[0]:+.2f}->{c_new[0]:+.2f} m)")
    return True


def set_wheel_mass(stage, robot_path, wheel_mass=None, verbose=True):
    """바퀴 링크 질량을 실기 수준(I.WHEEL_MASS_KG)으로 바꾸고 그만큼 차체(base_link)에서 뺀다. **world.reset() 전에.**

    총질량과 굴착기 전체 무게중심은 그대로다: 바퀴로 옮긴 질량만큼 base_link 의 질량중심을 반대로 옮긴다.
    관성은 질량비로 늘이고 줄인다(바퀴 원기둥 관성 · 차체 관성 모두). 이유는 interface.WHEEL_MASS_KG 주석 —
    20 kg 바퀴가 12 t 를 받으면 PhysX 접촉 마찰이 μ·mg 를 못 버틴다.
    반환: 바퀴로 옮긴 질량(kg).
    """
    import numpy as np
    from pxr import Gf, UsdGeom, UsdPhysics
    from excavator_core import interface as I
    wheel_mass = I.WHEEL_MASS_KG if wheel_mass is None else float(wheel_mass)
    base = stage.GetPrimAtPath(f"{robot_path}/base_link")
    bm = UsdPhysics.MassAPI(base)
    m_b = float(bm.GetMassAttr().Get())
    c_b = np.array(bm.GetCenterOfMassAttr().Get(), float)
    to_base = UsdGeom.Xformable(base).ComputeLocalToWorldTransform(0).GetInverse()
    moved, moment = 0.0, np.zeros(3)
    for n in I.WHEEL_LINKS:
        w = stage.GetPrimAtPath(f"{robot_path}/{n}")
        wm = UsdPhysics.MassAPI(w)
        m0 = float(wm.GetMassAttr().Get())
        com = wm.GetCenterOfMassAttr().Get() or Gf.Vec3f(0, 0, 0)
        p_world = UsdGeom.Xformable(w).ComputeLocalToWorldTransform(0).Transform(Gf.Vec3d(*com))
        p = np.array(to_base.Transform(p_world), float)        # 바퀴 질량중심 (base_link 좌표)
        dm = wheel_mass - m0
        moved += dm
        moment += dm * p
        wm.GetMassAttr().Set(wheel_mass)
        d = wm.GetDiagonalInertiaAttr().Get()
        if d is not None:
            s = wheel_mass / m0
            wm.GetDiagonalInertiaAttr().Set(Gf.Vec3f(d[0] * s, d[1] * s, d[2] * s))
    m_new = m_b - moved
    if m_new <= 0.1 * m_b:
        raise ValueError(f"바퀴 질량 {wheel_mass} kg 이 너무 크다 (차체 {m_b} kg)")
    c_new = (m_b * c_b - moment) / m_new
    bm.GetMassAttr().Set(m_new)
    bm.GetCenterOfMassAttr().Set(Gf.Vec3f(*c_new.tolist()))
    d = bm.GetDiagonalInertiaAttr().Get()
    if d is not None:
        s = m_new / m_b
        bm.GetDiagonalInertiaAttr().Set(Gf.Vec3f(d[0] * s, d[1] * s, d[2] * s))
    if verbose:
        print(f"  바퀴 질량: {len(I.WHEEL_LINKS)} x {wheel_mass:.0f} kg, 차체 {m_b:.0f} -> {m_new:.0f} kg, "
              f"차체 질량중심 {np.round(c_b, 3).tolist()} -> {np.round(c_new, 3).tolist()} (총질량·무게중심 유지)")
    return moved


def stand_base_on_pad(stage, robot_path, base_z, ground_paths=("/World/defaultGroundPlane",),
                      pad_path="/World/BasePad", verbose=True):
    """free base: base 를 고정하지 않고 **바퀴로 세운다**. **world.reset() 전에, align_base_z 뒤에 호출.**

    base_z 가 바퀴 접지 높이(I.BASE_Z_ON_WHEELS)보다 높으면 바퀴 아래에 정적 지지대(상자, 윗면 =
    base_z − BASE_Z_ON_WHEELS)를 깐다 — 씬 기하(base 1.435 m)를 그대로 두고 바퀴로 서게 하려고.
    바퀴는 브레이크로 잠그고, 차체(base_link) 콜라이더는 지면·지지대와만 충돌을 거른다(배로 앉지 않게).
    바퀴는 **접지면 상자**(I.WHEEL_PATCH_SIZE_M, 바퀴 링크에 붙는다)로 지면·지지대에 닿고, 원래 원기둥 콜라이더는
    지면·지지대와만 거른다(brick·흙과는 그대로 부딪힌다).
    바퀴 질량은 실기 수준(I.WHEEL_MASS_KG)으로 바꾼다(set_wheel_mass, 총질량·무게중심 유지).
    ⚠️ 원기둥(·구) 바퀴의 점 접촉은 브레이크를 잡아도 정지 마찰을 못 버틴다 — μ 0.8 인데 수평력 0.1~0.25 mg 에서
    기어가기 시작해 스크립트 굴착 한 번에 차체가 0.46 m 끌려갔다. 같은 μ 의 상자 면 접촉은 0.77 mg 까지 정지(11-02 실측).
    접지면 상자로도 0.4 mg 였던 나머지 차이는 20 kg 바퀴와 8 t 차체의 질량비였다(11-03).
    반환: 지지면 높이(m) — base_state 판정의 support_z.
    """
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, Sdf
    from excavator_core import interface as I
    base = stage.GetPrimAtPath(f"{robot_path}/base_link")
    pos = UsdGeom.Xformable(base).ComputeLocalToWorldTransform(0).ExtractTranslation()
    top = float(base_z) - I.BASE_Z_ON_WHEELS
    others = [p for p in ground_paths]
    if top > 0.01:
        hx, hy = I.BASE_PAD_HALF_XY
        cube = UsdGeom.Cube.Define(stage, pad_path)
        cube.CreateSizeAttr(1.0)
        x = UsdGeom.Xformable(cube)
        x.AddTranslateOp().Set(Gf.Vec3d(float(pos[0]), float(pos[1]), top / 2))
        x.AddScaleOp().Set(Gf.Vec3f(2 * hx, 2 * hy, top))
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.45, 0.45, 0.42)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        mat = UsdShade.Material.Define(stage, Sdf.Path(pad_path + "_mat"))
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(I.BASE_PAD_FRICTION)
        pm.CreateDynamicFrictionAttr(I.BASE_PAD_FRICTION)
        pm.CreateRestitutionAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
            mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        others.append(pad_path)
    else:
        top = 0.0
    set_wheel_mass(stage, robot_path, verbose=verbose)
    set_wheel_brake(stage, verbose=verbose)
    links = [f"{robot_path}/{n}" for n in ("base_link",) + tuple(I.WHEEL_LINKS)]
    filter_link_collisions(stage, links, others, verbose=verbose, tag="excavator_support")   # 접지면 만들기 전에
    mat = UsdShade.Material.Define(stage, Sdf.Path(pad_path + "_mat"))
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(I.BASE_PAD_FRICTION)
    pm.CreateDynamicFrictionAttr(I.BASE_PAD_FRICTION)
    pm.CreateRestitutionAttr(0.0)
    lx, ly, lz = I.WHEEL_PATCH_SIZE_M
    for n in I.WHEEL_LINKS:                        # 접지면: 바닥 = 바퀴 최저점(반경 아래)
        g = UsdGeom.Cube.Define(stage, f"{robot_path}/{n}/contact_patch")
        g.CreateSizeAttr(1.0)
        g.CreatePurposeAttr("guide")
        x = UsdGeom.Xformable(g)
        x.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -(I.WHEEL_RADIUS_M - lz / 2)))
        x.AddScaleOp().Set(Gf.Vec3f(lx, ly, lz))
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    if verbose:
        pad = f"지지대 {2 * I.BASE_PAD_HALF_XY[0]:.1f}x{2 * I.BASE_PAD_HALF_XY[1]:.1f} m, 윗면 {top:.3f} m" \
            if top > 0 else "지지대 없음(지면)"
        print(f"  free base: 바퀴로 선다, base_link {base_z:.3f} m, {pad}")
    return top


def add_stance_arg(parser, default):
    """`--stance pinned|pad|ground` (interface.BASE_STANCES) + 옛 `--free-base`(= pad). SimulationApp 전에 불러도 된다."""
    from excavator_core import interface as I
    parser.add_argument("--stance", choices=I.BASE_STANCES, default=None,
                        help=f"서는 방식 (기본 {default}): pinned 고정 · pad 지지대 위 바퀴 · ground 지면에 바퀴 (들림·전도)")
    parser.add_argument("--free-base", action="store_true", help="= --stance pad (옛 이름)")
    parser.set_defaults(_stance_default=default)


def stance_from_args(args):
    """add_stance_arg 로 받은 인자 → stance 문자열."""
    if args.stance is not None:
        return args.stance
    return "pad" if args.free_base else args._stance_default


def mount_base(stage, robot_path, free: bool, base_z, ground_paths=("/World/defaultGroundPlane",),
               verbose=True):
    """질량 모델(apply_machine_mass) 적용 후 고정(pin_base_to_world) 또는 free base(stand_base_on_pad).
    반환: 지지면 높이(m), 고정이면 None."""
    apply_machine_mass(stage, robot_path, verbose=verbose)
    if free:
        return stand_base_on_pad(stage, robot_path, base_z, ground_paths, verbose=verbose)
    pin_base_to_world(stage, f"{robot_path}/base_link", verbose=verbose)
    return None


def disable_link_collision(stage, link_name, verbose=True):
    """한 링크(및 그 하위)의 콜라이더를 끈다. **world.reset() 전에 호출할 것.**

    v1 USD 의 base_link 는 8 톤 섀시인데 콜라이더 볼록껍질이 바퀴 밑바닥까지 내려와
    **배(belly)로 지면에 주저앉는다** — 바퀴가 하중을 못 받아 접지 없이 헛돈다.
    평지 주행에선 섀시 콜라이더가 필요 없으므로 꺼서 바퀴로만 서게 한다.
    """
    try:
        from pxr import UsdPhysics
    except ImportError:
        return 0
    root = next((p for p in stage.Traverse() if p.GetName() == link_name), None)
    if root is None:
        print(f"  링크 못 찾음: {link_name}")
        return 0
    n = 0
    for prim in [root] + list(root.GetAllChildren()) + \
            [d for c in root.GetAllChildren() for d in c.GetAllChildren()]:
        capi = UsdPhysics.CollisionAPI.Get(stage, prim.GetPath())
        if capi:
            capi.CreateCollisionEnabledAttr().Set(False)
            n += 1
    if verbose:
        print(f"  콜라이더 끔: {link_name} 하위 {n} 개")
    return n


def add_dome_light(stage, intensity=1500.0, color=(1.0, 1.0, 1.0),
                   path="/World/DomeLight", verbose=True):
    """밝은 돔 라이트(하늘 조명) + 방향광 추가 — 씬 전체와 배경을 밝힌다.

    standalone 스크립트로 씬을 만들면 기본 조명이 거의 없어 어둡다. 돔 라이트는
    사방에서 고르게 비춰 배경까지 밝아진다. 언제 호출해도 된다(물리 무관).
    """
    try:
        from pxr import Gf, Sdf, UsdLux
    except ImportError:
        print("  pxr 없음 — 라이트 건너뜀")
        return False
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path(path))
    dome.CreateIntensityAttr(float(intensity))
    dome.CreateColorAttr(Gf.Vec3f(*color))
    sun = UsdLux.DistantLight.Define(stage, Sdf.Path(path + "_sun"))
    sun.CreateIntensityAttr(float(intensity) * 1.3)   # 방향광 — 입체감
    sun.CreateAngleAttr(1.0)
    if verbose:
        print(f"  라이트: 돔 intensity={intensity} + 방향광")
    return True


def set_link_friction(stage, link_names, static_friction, dynamic_friction,
                      mat_path="/World/PhysicsMaterials/HighFriction", verbose=True):
    """지정 링크들의 콜라이더에 고마찰 물리 머티리얼을 바인딩. **reset 전에 호출.**

    skid-steer 제자리 선회는 바퀴가 옆으로 긁히며 돌아야 해 전진보다 큰 마찰이 든다.
    지면만 올려선 부족하고(접촉 마찰은 두 물체 머티리얼의 조합) 바퀴에도 걸어야 한다.
    """
    try:
        from pxr import Sdf, UsdPhysics, UsdShade
    except ImportError:
        print("  pxr 없음 — 마찰 머티리얼 건너뜀")
        return 0
    mat = UsdShade.Material.Define(stage, Sdf.Path(mat_path))
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(float(static_friction))
    pm.CreateDynamicFrictionAttr(float(dynamic_friction))
    pm.CreateRestitutionAttr(0.0)

    n = 0
    for ln in link_names:
        root = next((p for p in stage.Traverse() if p.GetName() == ln), None)
        if root is None:
            continue
        stack, seen = [root], []
        while stack:
            p = stack.pop()
            seen.append(p)
            stack.extend(p.GetChildren())
        for prim in seen:
            if UsdPhysics.CollisionAPI.Get(stage, prim.GetPath()):
                binding = UsdShade.MaterialBindingAPI.Apply(prim)
                binding.Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
                n += 1
    if verbose:
        print(f"  고마찰 머티리얼: {n} 콜라이더  static={static_friction} dynamic={dynamic_friction}")
    return n


def pin_base_to_world(stage, base_path, verbose=True):
    """base_link 를 월드에 고정한다. **world.reset() 전에 호출할 것.**

    excavator.usd 의 루트는 바퀴로 서 있는 free base 라, base_link 를 v1 데모 씬
    높이(1.435 m)로 올리면 공중에 뜬 채 낙하한다 — 실제로 4 초 만에 0.84 m 까지
    떨어지고 기울어졌다. FK 는 base 가 고정·수평이라고 가정하므로 이 상태의
    FK-vs-시뮬 비교는 아무 의미가 없다.

    ep_0044 는 base 가 1.435 m 에 있고 tip 최저 z 가 0.14 m 인 씬에서 수집됐다.
    주행이 없는 재생·검증 용도에서는 base 를 고정하는 것이 그 씬의 정확한 재현이다.

    body0(월드) 쪽 로컬 프레임을 **반드시 base_link 의 현재 월드 자세로** 채워야 한다.
    비워 두면 PhysX 가 base_link 를 월드 원점으로 끌어당기며
    "disjointed body transforms ... snap objects together" 경고와 함께
    관절이 한계 밖으로 찢어진다 (실측: bucket 이 하한 -0.1 을 넘어 -2.2 까지 갔다).
    """
    try:
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
    except ImportError:
        print("  pxr 없음 — base 고정 건너뜀")
        return False
    base = stage.GetPrimAtPath(base_path)
    if not base:
        print(f"  프림 없음: {base_path}")
        return False

    m = UsdGeom.Xformable(base).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pos = m.ExtractTranslation()
    rot = m.ExtractRotationQuat()

    joint = UsdPhysics.FixedJoint.Define(stage, f"{base_path}_world_pin")
    joint.CreateBody1Rel().SetTargets([base.GetPath()])   # body0 없음 = 월드
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(pos))        # 월드 프레임에서의 base 자세
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(rot))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))
    if verbose:
        print(f"  base 고정: {base_path} -> 월드 (FixedJoint @ {tuple(round(v,4) for v in pos)})")
    return True
