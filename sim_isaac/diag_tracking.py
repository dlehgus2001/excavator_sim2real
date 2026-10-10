"""
diag_tracking.py — view_demo 의 추종오차/FK오차가 어디서 오는지 관절별로 쪼갠다.

한 자세를 주고 충분히 정착시킨 뒤
  1) 관절별 (타깃 - 실제)
  2) 그 실제 관절값으로 계산한 FK tip 과 시뮬 bucket 프림 tip
  3) base_link 가 그 사이 움직였는지
를 각각 본다. 원인을 하나씩 배제하기 위한 스크립트다.
"""
from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--raw-gains", action="store_true")
parser.add_argument("--base-z", type=float, default=None)
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": True})

import numpy as np                                                    # noqa: E402

from _bootstrap import (ROOT, USD_PATH, align_base_z, banner,         # noqa: E402
                        get_stage, load_api, pin_base_to_world,
                        set_arm_drive_gains)

from excavator_core import interface as I                             # noqa: E402
from excavator_core import kinematics as K                            # noqa: E402


def pose(prim_path):
    from isaacsim.core.prims import SingleXFormPrim
    p = SingleXFormPrim(prim_path=prim_path)
    pos, quat = p.get_world_pose()
    return np.asarray(pos).ravel()[:3], np.asarray(quat).ravel()[:4]


def rot_of(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def main() -> int:
    acts = np.load(ROOT / "demos" / f"{I.REFERENCE_DEMO}.npz")["acts"].astype(np.float64)
    api = load_api()
    world = api["World"](stage_units_in_meters=1.0,
                         physics_dt=1.0 / I.PHYSICS_HZ,
                         rendering_dt=1.0 / I.PHYSICS_HZ)
    world.scene.add_default_ground_plane()

    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)

    base_z_target = I.BASE_Z_V1 if args.base_z is None else args.base_z
    if base_z_target:
        align_base_z(get_stage(), pp, f"{pp}/base_link", base_z_target)
    pin_base_to_world(get_stage(), f"{pp}/base_link")
    if not args.raw_gains:
        set_arm_drive_gains(get_stage(), I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                            I.DRIVE_MAX_FORCE, I.DRIVE_MAX_VELOCITY)

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()

    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    AA = api["ArticulationAction"]

    banner("드라이브 실제 반영 확인 (dof_properties)")
    props = robot.dof_properties
    for w, i in zip(I.JOINT_NAMES, arm):
        p = props[i]
        fields = {k: p[k] for k in p.dtype.names} if p.dtype.names else {}
        print(f"  {w:7s} idx={i:2d}  " +
              "  ".join(f"{k}={float(v):g}" for k, v in fields.items()))

    banner("정착 후 관절별 추종오차")
    q_full = np.asarray(robot.get_joint_positions()).ravel().copy()
    for tag, t in [("t=0", 0), ("t=20", 20), ("t=40", 40)]:
        tgt = acts[t]
        q_full[arm] = tgt
        robot.apply_action(AA(joint_positions=q_full))
        for _ in range(240):                       # 4 초 — 충분히 정착
            world.step(render=False)
        q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]
        err = q_now - tgt
        print(f"\n  [{tag}]")
        for w, e, a, b in zip(I.JOINT_NAMES, err, tgt, q_now):
            lo, hi = I.JOINT_LIMITS[w]
            flag = "  <-한계밖!" if not (lo - 1e-6 <= a <= hi + 1e-6) else ""
            print(f"    {w:7s} 타깃 {a:+.4f}  실제 {b:+.4f}  오차 {e:+.4f} rad"
                  f"   한계[{lo:+.4f},{hi:+.4f}]{flag}")

        bp, bq = pose(f"{pp}/base_link")
        geom = K.geom_from_scene(bp)
        kp, kqt = pose(f"{pp}/bucket")
        tip_sim = kp + rot_of(bq if False else kqt) @ I.P_TIP_IN_BUCKET
        tip_fk = K.forward(q_now, geom)[0]
        print(f"    base_link {np.round(bp,4)}  quat {np.round(bq,4)}")
        print(f"    bucket    {np.round(kp,4)}  quat {np.round(kqt,4)}")
        print(f"    tip_sim {np.round(tip_sim,4)}  tip_FK {np.round(tip_fk,4)}"
              f"  차이 {np.linalg.norm(tip_sim-tip_fk):.4f} m")
        print(f"    tip_FK(타깃각) {np.round(K.forward(tgt, geom)[0],4)}")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
