"""diag_drive.py — 주행이 안 되는 원인 격리: 무엇이 지면에 닿아 있나 / 질량은 정상인가."""
from __future__ import annotations

import sys

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import numpy as np                                                    # noqa: E402

from _bootstrap import (USD_PATH, banner, disable_link_collision,     # noqa: E402
                        get_stage, load_api,
                        set_arm_drive_gains, set_wheel_drive_gains)
from excavator_core import interface as I                             # noqa: E402

TRAVEL_POSE = np.array([0.40, 0.60, 1.00, 0.00])


def rpy(q):
    w, x, y, z = q
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    return roll, pitch


def wpos(pp):
    from isaacsim.core.prims import SingleXFormPrim
    p, q = SingleXFormPrim(prim_path=pp).get_world_pose()
    return np.asarray(p).ravel()[:3]


def main():
    api = load_api()
    world = api["World"](stage_units_in_meters=1.0,
                         physics_dt=1.0 / I.PHYSICS_HZ, rendering_dt=1.0 / I.PHYSICS_HZ)
    world.scene.add_default_ground_plane()
    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)
    disable_link_collision(get_stage(), "base_link")
    set_arm_drive_gains(get_stage(), I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        I.DRIVE_MAX_FORCE, I.DRIVE_MAX_VELOCITY)
    set_wheel_drive_gains(get_stage(), 1e4, 2e5, max_velocity=24.0)
    robot = world.scene.add(api["Articulation"](prim_path=pp, name="ex"))
    world.reset()

    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    q = np.asarray(robot.get_joint_positions()).ravel().copy()
    q[arm] = TRAVEL_POSE
    robot.set_joint_positions(q)
    AA = api["ArticulationAction"]
    for _ in range(120):
        robot.apply_action(AA(joint_positions=q, joint_velocities=np.zeros(len(names))))
        world.step(render=False)

    # ── 링크별 월드 z + 질량 ──────────────────────────────────────
    from pxr import UsdGeom, UsdPhysics, Usd
    stage = get_stage()
    banner("정착 후 링크별 월드 z / 질량 / 콜라이더 최저점")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    links = ["base_link", "cab", "boom", "stick", "bucket",
             "wheel_bl", "wheel_br", "wheel_fl", "wheel_fr"]
    lowest = 1e9
    for nm in links:
        # 링크 프림 경로 추정 (base_link 아래 어딘가)
        prim = None
        for p in stage.Traverse():
            if p.GetName() == nm:
                prim = p
                break
        if prim is None:
            print(f"  {nm:10s} (프림 못 찾음)")
            continue
        z = wpos(str(prim.GetPath()))[2]
        m = None
        mapi = UsdPhysics.MassAPI.Get(stage, prim.GetPath())
        if mapi:
            m = mapi.GetMassAttr().Get()
        try:
            bb = cache.ComputeWorldBound(prim)
            zmin = bb.ComputeAlignedRange().GetMin()[2]
        except Exception:
            zmin = None
        if zmin is not None:
            lowest = min(lowest, zmin)
        print(f"  {nm:10s} origin z={z:+.3f}  mass={m}  콜라이더 최저 z={zmin}")
    print(f"\n  전체 최저점 z = {lowest:.3f}  (지면 z=0. 바퀴가 아니라 이게 받치는 중)")

    # 기울기 분해 + 바퀴 접지
    from isaacsim.core.prims import SingleXFormPrim
    _, bq = SingleXFormPrim(prim_path=f"{pp}/base_link").get_world_pose()
    roll, pitch = rpy(np.asarray(bq).ravel())
    banner("기울기 분해 + 바퀴 접지 (belly 콜라이더 끈 상태)")
    print(f"  base roll={roll:+.1f}°  pitch={pitch:+.1f}°  (roll=좌우, pitch=앞뒤)")
    for nm in ["wheel_bl", "wheel_br", "wheel_fl", "wheel_fr"]:
        prim = next((p for p in stage.Traverse() if p.GetName() == nm), None)
        if prim:
            z = wpos(str(prim.GetPath()))[2]
            print(f"  {nm} 축 월드 z = {z:+.3f}")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
