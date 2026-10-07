"""
soil_apply_probe.py — **버킷에 외력을 어떻게 인가하는가**를 Isaac Sim 6.0.1 에서 찾는다.

track 2(토양 저항 surrogate)를 sim 물리에 붙이려면 매 물리스텝 버킷 강체에 3D 힘/토크를
가해야 한다. 6.0 은 4.5 에서 API 가 여러 번 바뀌었으므로 — probe_excavator 처럼 —
**import 사다리로 찾고, 무엇이 잡혔는지·실제로 먹히는지 출력한다.** 그 출력이 곧 우리
6.0.1 힘-인가 API 문서가 된다.

무엇을 확인하나
  1) 버킷 강체 프림 경로·질량 (RigidBodyAPI 를 가진 프림 열거)
  2) 힘 인가 API 후보(RigidPrim.apply_forces_and_torques_at_pos …)를 사다리로 탐색
  3) **기능 검증**: base 고정·팔 정지 상태에서 버킷에 알려진 하향력을 주고 관절이
     실제로 처지는지(드라이브 대항) 측정 — Δ각도 ≠ 0 이면 힘이 물리에 먹힌 것.

⚠️ 이 프로브는 base 를 고정한다(힘 API 격리). 굴착 반력에 의한 **기체 들썩임**은 base
   고정을 풀어야 보이는 별개 검증이다(RESEARCH_LOG [32]④) — 이 API 가 확정된 뒤 단계.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\soil_apply_probe.py                 # GUI
    C:\\isaacsim\\python.bat sim_isaac\\soil_apply_probe.py --headless      # 숫자만
    C:\\isaacsim\\python.bat sim_isaac\\soil_apply_probe.py --force 8e4     # 시험력(N)
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--force", type=float, default=5.0e4, help="버킷에 줄 시험 하향력(N)")
parser.add_argument("--settle", type=int, default=90, help="정지 안정화 스텝")
parser.add_argument("--push", type=int, default=90, help="힘 인가 스텝")
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np                                                    # noqa: E402

from _bootstrap import (USD_PATH, _try, add_dome_light, align_base_z,  # noqa: E402
                        banner, get_stage, load_api, pin_base_to_world,
                        set_arm_drive_gains)

from excavator_core import interface as I                            # noqa: E402
from excavator_core import kinematics as K                           # noqa: E402


HOLD_ARM = np.array([-0.30, 0.30, 0.60, 0.0])    # boom,stick,bucket,cab — 팔 뻗은 자세


def find_rigid_bodies(stage):
    """RigidBodyAPI 를 가진 프림 (이름, 경로) 열거 — 버킷 경로 확인용."""
    from pxr import UsdPhysics
    out = []
    for prim in stage.Traverse():
        if UsdPhysics.RigidBodyAPI.Get(stage, prim.GetPath()):
            out.append((prim.GetName(), str(prim.GetPath())))
    return out


def load_rigidprim_class():
    """RigidPrim(배치 강체 래퍼) 클래스를 버전 무관하게 찾는다."""
    return _try([
        ("isaacsim.core.prims", "RigidPrim"),
        ("isaacsim.core.prims", "SingleRigidPrim"),
        ("omni.isaac.core.prims", "RigidPrim"),
        ("omni.isaac.core.prims", "RigidPrimView"),
    ])


def main() -> int:
    banner("soil_apply_probe — 버킷 외력 인가 API 탐색 (6.0.1)")
    api = load_api()
    world = api["World"](stage_units_in_meters=1.0,
                         physics_dt=1.0 / I.PHYSICS_HZ, rendering_dt=1.0 / I.PHYSICS_HZ)
    world.scene.add_default_ground_plane()
    stage = get_stage()
    add_dome_light(stage, intensity=2000)

    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)
    align_base_z(stage, pp, f"{pp}/base_link", I.BASE_Z_V1)
    pin_base_to_world(stage, f"{pp}/base_link")
    set_arm_drive_gains(stage, I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        I.DRIVE_MAX_FORCE, I.DRIVE_MAX_VELOCITY)

    # ── 1) 버킷 강체 프림 확인 ─────────────────────────────────────────
    banner("1) RigidBody 프림 (버킷 경로 확인)")
    bodies = find_rigid_bodies(stage)
    for name, path in bodies:
        mark = "  <== bucket?" if "bucket" in name.lower() else ""
        print(f"    {name:20s} {path}{mark}")
    bucket_path = next((p for n, p in bodies if n.lower() == "bucket"), None)
    if bucket_path is None:
        bucket_path = next((p for n, p in bodies if "bucket" in n.lower()), None)
    print(f"\n  선택한 버킷 프림: {bucket_path}")
    if bucket_path is None:
        print("  ⚠️ 버킷 강체를 못 찾음 — 위 목록에서 경로를 수동 지정 필요."); return 1

    # ── 2) 힘 인가 클래스 탐색 ─────────────────────────────────────────
    banner("2) 힘 인가 API 탐색")
    RigidPrim, rp_src = load_rigidprim_class()
    print(f"  RigidPrim  <- {rp_src}")
    bucket = RigidPrim(bucket_path)
    force_methods = [m for m in dir(bucket)
                     if "force" in m.lower() or "torque" in m.lower()]
    print(f"  힘/토크 관련 메서드: {force_methods}")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    try:
        bucket.initialize()
    except Exception as e:
        print(f"  bucket.initialize() 건너뜀: {type(e).__name__}")
    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    AA = api["ArticulationAction"]
    q_full = np.asarray(robot.get_joint_positions()).ravel().copy()

    try:
        m = float(np.asarray(bucket.get_masses()).ravel()[0])
        print(f"  버킷 질량 ≈ {m:.1f} kg")
    except Exception as e:
        print(f"  질량 조회 실패: {type(e).__name__}")

    def hold(n):
        q_full[arm] = HOLD_ARM
        for _ in range(n):
            robot.apply_action(AA(joint_positions=q_full))
            world.step(render=not args.headless)

    def bucket_joint_angle():
        return float(np.asarray(robot.get_joint_positions()).ravel()[arm[2]])  # bucket dof

    # ── 3) 기능 검증: 힘을 주면 관절이 처지는가 ────────────────────────
    banner("3) 기능 검증 (base 고정·팔 정지, 버킷에 하향력)")
    hold(args.settle)
    a0 = bucket_joint_angle()
    tip0 = K.forward(np.asarray(robot.get_joint_positions()).ravel()[arm][None])[0]
    print(f"  정지 후: bucket 관절 {a0:+.5f} rad,  tip z {tip0[2]:.4f} m")

    F = np.array([[0.0, 0.0, -abs(args.force)]])          # 월드 하향력
    applied_via = None
    for kwargs in ({"is_global": True}, {}):              # 시그니처 후보
        try:
            bucket.apply_forces_and_torques_at_pos(forces=F, **kwargs)
            applied_via = f"apply_forces_and_torques_at_pos(forces=…, {kwargs})"
            break
        except Exception as e:
            print(f"  시도 실패 ({kwargs}): {type(e).__name__}: {e}")
    if applied_via is None:
        print("  ⚠️ apply_forces_and_torques_at_pos 실패 — 아래 대안 필요:")
        print("     · isaacsim.core.prims.RigidPrim 시그니처 재확인")
        print("     · articulation body 레벨 API 또는 USD PhysxForceAPI")
        return 1
    print(f"  인가 경로: {applied_via}  (F={F.ravel()} N)")

    # 힘은 매 스텝 리셋되므로 push 동안 매 스텝 다시 인가
    for _ in range(args.push):
        try:
            bucket.apply_forces_and_torques_at_pos(forces=F, is_global=True)
        except TypeError:
            bucket.apply_forces_and_torques_at_pos(forces=F)
        q_full[arm] = HOLD_ARM
        robot.apply_action(AA(joint_positions=q_full))
        world.step(render=not args.headless)

    a1 = bucket_joint_angle()
    tip1 = K.forward(np.asarray(robot.get_joint_positions()).ravel()[arm][None])[0]
    print(f"  인가 후: bucket 관절 {a1:+.5f} rad,  tip z {tip1[2]:.4f} m")

    banner("결과")
    dda = a1 - a0
    ddz = tip1[2] - tip0[2]
    print(f"  Δbucket 관절 = {dda:+.5f} rad,  Δtip z = {ddz:+.4f} m")
    if abs(dda) > 1e-4 or abs(ddz) > 1e-3:
        print("  ✅ 외력이 물리에 먹혔다 — 이 API 로 soil wrench 를 버킷에 인가할 수 있다.")
        print(f"     → 확정 경로: bucket = {rp_src}(path); "
              f"bucket.apply_forces_and_torques_at_pos(forces, [torques], is_global=True)")
    else:
        print("  ⚠️ 변화 미미 — 드라이브가 너무 강하거나(force>maxForce?) 힘이 안 들어갔다.")
        print("     --force 를 키우거나 인가 시그니처를 재확인할 것.")

    if not args.headless:
        banner("GUI 유지 — 창 닫으면 종료")
        while simulation_app.is_running():
            try:
                bucket.apply_forces_and_torques_at_pos(forces=F, is_global=True)
            except Exception:
                pass
            q_full[arm] = HOLD_ARM
            robot.apply_action(AA(joint_positions=q_full))
            world.step(render=True)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
