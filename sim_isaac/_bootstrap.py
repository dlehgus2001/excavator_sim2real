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


def set_arm_drive_gains(stage, stiffness, damping, max_force, max_velocity,
                        joint_suffixes=("boom_joint", "stick_joint",
                                        "bucket_joint", "cab_joint"),
                        verbose=True):
    """arm 관절의 USD 드라이브 게인을 덮어쓴다. **world.reset() 전에 호출할 것.**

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

    n = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        if prim.GetName() not in joint_suffixes:
            continue
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if not drive:
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr().Set("force")
        drive.CreateStiffnessAttr().Set(float(stiffness) / _R2D)   # rad -> deg 기준
        drive.CreateDampingAttr().Set(float(damping) / _R2D)
        drive.CreateMaxForceAttr().Set(float(max_force))           # 토크는 변환 없음
        if PhysxSchema is not None and max_velocity is not None:
            api = PhysxSchema.PhysxJointAPI.Get(stage, prim.GetPath())
            if not api:
                api = PhysxSchema.PhysxJointAPI.Apply(prim)
            api.CreateMaxJointVelocityAttr().Set(float(max_velocity) * _R2D)
        n += 1
    if verbose:
        print(f"  드라이브 게인 설정: {n} 관절 (rad 기준)  "
              f"stiffness={stiffness:g} damping={damping:g} "
              f"max_force={max_force:g} max_vel={max_velocity}")
        print(f"    -> USD 기록값(deg 기준) stiffness={stiffness / _R2D:g} "
              f"damping={damping / _R2D:g} maxJointVelocity={max_velocity * _R2D:g}")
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
