"""
probe_excavator.py — 굴착기 USD 를 Isaac Sim 6.0.1 에 올려 "무엇이 들어있는지" 확인한다.

**이걸 먼저 하는 이유**: ep_0044 의 action 은 [boom, stick, bucket, cab] 순서지만
Isaac 의 DOF 순서는 USD 가 정한다(실측: cab 이 0번, arm 이 5~7번). 이 둘이 다르면
이후 모든 게 조용히 틀린다. v1 에서 지표 오염으로 크게 데인 적이 있다.

관절 한계와 드라이브 파라미터는 **USD 스키마에서 직접 읽는다.** 파이썬 래퍼 API 는
버전마다 이름이 바뀌지만(6.0 에서 get_dof_limits 소멸) USD 는 안정적이다.
v1 최대 교훈이 여기 걸려 있다 — velocity_limit 미설정 시 URDF baked 0.314 rad/s 고착.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\probe_excavator.py
    C:\\isaacsim\\python.bat sim_isaac\\probe_excavator.py --gui
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true", help="GUI 로 띄운다")
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": not args.gui})

import numpy as np                                                    # noqa: E402

from _bootstrap import USD_PATH, banner, load_api                     # noqa: E402

from excavator_core import interface as I                             # noqa: E402
from excavator_core import kinematics as K                            # noqa: E402

RAD = 180.0 / np.pi


def get_stage():
    for mod, fn in [("omni.usd", "get_context")]:
        try:
            m = __import__(mod, fromlist=[fn])
            return getattr(m, fn)().get_stage()
        except Exception:
            pass
    return None


def read_joints_from_usd(stage) -> dict:
    """USD 물리 스키마에서 관절 한계 + 드라이브 파라미터를 직접 읽는다."""
    out = {}
    try:
        from pxr import UsdPhysics
    except ImportError:
        return out
    try:
        from pxr import PhysxSchema
    except ImportError:
        PhysxSchema = None

    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        name = prim.GetName()
        j = UsdPhysics.RevoluteJoint(prim)
        rec = {"path": str(prim.GetPath()), "axis": j.GetAxisAttr().Get()}
        # UsdPhysics 회전 관절 한계는 **도(degree)** 단위다.
        lo, hi = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
        rec["lo_deg"], rec["hi_deg"] = lo, hi
        rec["lo_rad"] = None if lo is None else lo / RAD
        rec["hi_rad"] = None if hi is None else hi / RAD

        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if drive:
            rec["stiffness"] = drive.GetStiffnessAttr().Get()
            rec["damping"] = drive.GetDampingAttr().Get()
            rec["max_force"] = drive.GetMaxForceAttr().Get()
            rec["target_type"] = drive.GetTypeAttr().Get()
        if PhysxSchema is not None:
            api = PhysxSchema.PhysxJointAPI.Get(stage, prim.GetPath())
            if api:
                rec["max_joint_velocity"] = api.GetMaxJointVelocityAttr().Get()
        out[name] = rec
    return out


def link_world_pose(prim_path: str):
    """링크 프림의 월드 위치/쿼터니언(w,x,y,z)."""
    for mod, cls in [("isaacsim.core.prims", "SingleXFormPrim"),
                     ("isaacsim.core.prims", "XFormPrim"),
                     ("omni.isaac.core.prims", "XFormPrim")]:
        try:
            m = __import__(mod, fromlist=[cls])
            p = getattr(m, cls)(prim_path=prim_path)
            pos, quat = p.get_world_pose()
            return np.asarray(pos).ravel()[:3], np.asarray(quat).ravel()[:4]
        except Exception:
            continue
    return None, None


def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ])


def main() -> int:
    banner("굴착기 USD 프로브")
    print(f"USD: {USD_PATH}")
    if not USD_PATH.exists():
        print("  !! USD 파일이 없습니다.")
        return 1

    api = load_api()
    world = api["World"](stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    prim_path = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=prim_path)
    robot = world.scene.add(api["Articulation"](prim_path=prim_path, name="excavator"))
    world.reset()

    names = list(robot.dof_names)
    pos = np.asarray(robot.get_joint_positions()).ravel()

    # ── DOF 순서 ──────────────────────────────────────────────────
    banner(f"DOF {len(names)} 개 — Isaac 순서")
    for i, n in enumerate(names):
        print(f"  [{i:2d}] {n:22s} {pos[i]:+.4f}")

    arm = []
    for want in I.JOINT_NAMES:
        cand = [i for i, n in enumerate(names) if n.startswith(want)]
        arm.append(cand[0] if cand else None)
    print(f"\n  ARM_DOF_INDEX = {arm}")
    ok = tuple(arm) == I.ARM_DOF_INDEX
    print(f"  interface.ARM_DOF_INDEX 와 {'일치' if ok else '불일치 !! 상수를 갱신하라'}")

    # ── USD 에서 관절 한계 / 드라이브 ──────────────────────────────
    banner("관절 한계 · 드라이브  (USD 스키마 직독)")
    stage = get_stage()
    usd = read_joints_from_usd(stage) if stage is not None else {}
    if not usd:
        print("  USD 조회 실패. 런타임 API 후보:")
        print("   ", [a for a in dir(robot)
                      if any(k in a.lower() for k in ("limit", "propert", "effort", "veloc"))])
    for k, want in enumerate(I.JOINT_NAMES):
        rec = usd.get(f"{want}_joint")
        if rec is None:
            print(f"  {want:7s} (USD 에서 못 찾음)")
            continue
        # 이 프로브는 USD 에셋을 그대로 읽는다 → 에셋 원본(JOINT_LIMITS_USD)과 대조한다. sim 이 쓰는 한계는
        # JOINT_LIMITS(set_arm_joint_limits 가 reset 전에 덮어쓴다, 11-10) — 참고로 같이 찍는다.
        lo_u, hi_u = I.JOINT_LIMITS_USD[want]
        match = (rec["lo_rad"] is not None
                 and abs(rec["lo_rad"] - lo_u) < 2e-3 and abs(rec["hi_rad"] - hi_u) < 2e-3)
        print(f"  {'OK ' if match else '!! '}{want:7s} "
              f"usd[{rec['lo_rad']:+.4f}, {rec['hi_rad']:+.4f}] rad   "
              f"JOINT_LIMITS_USD[{lo_u:+.4f}, {hi_u:+.4f}]   sim 이 쓰는 한계[{I.JLIM_LO[k]:+.4f}, {I.JLIM_HI[k]:+.4f}]")
        print(f"       stiffness={rec.get('stiffness')}  damping={rec.get('damping')}  "
              f"max_force={rec.get('max_force')}  max_vel={rec.get('max_joint_velocity')}")
    print("\n  * max_vel 이 None 이거나 0.314 근처면 v1 의 그 버그다 —"
          " 구동 전에 명시적으로 설정할 것.")

    # ── 씬 배치 + FK 대조 ─────────────────────────────────────────
    banner("씬 배치 · FK 대조")
    base_p, base_q = link_world_pose(f"{prim_path}/base_link")
    bkt_p, bkt_q = link_world_pose(f"{prim_path}/bucket")
    if base_p is not None:
        print(f"  base_link 월드 위치 {np.round(base_p, 4)}   "
              f"(interface.BASE_Z_V1={I.BASE_Z_V1})")
    if bkt_p is not None and bkt_q is not None:
        tip_sim = bkt_p + quat_to_R(bkt_q) @ I.P_TIP_IN_BUCKET
        q_arm = np.array([pos[i] for i in arm], dtype=np.float64)
        tip_fk = K.forward(q_arm, K.GEOM_V1)[0]
        print(f"  버킷 프레임 월드 위치 {np.round(bkt_p, 4)}")
        print(f"  tip(시뮬 프림 기준)  {np.round(tip_sim, 4)}")
        print(f"  tip(우리 FK)         {np.round(tip_fk, 4)}")
        d = tip_sim - tip_fk
        print(f"  차이 {np.round(d, 4)}  |d|={np.linalg.norm(d):.4f} m")
        print("  -> z 차이만 있으면 씬의 base 높이 문제. xy 도 다르면 체인/부호 문제.")

    if args.gui:
        banner("GUI 유지 — 창을 닫으면 종료")
        while simulation_app.is_running():
            world.step(render=True)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
