"""
probe_free_base.py — free base(바퀴로 선 차체) 검증 (headless). base 를 고정하지 않고 세워서 잰다.

단계 (summary.json `checks`)
  rest   팔을 들어 둔 채 3 s: 네 바퀴 접지, 기울기 < 0.5°, base 높이 변화 < 1 cm
  fk     실측 base 자세를 넣은 FK 의 링크 자세(차체·cab·붐·스틱·버킷) vs PhysX < 1 cm·0.5° — 매 step,
         **차체가 들린 동안**까지 (수평 가정 FK 오차도 함께 기록)
  press  버킷을 앞 지면에 대고 붐을 계속 내리누른다 → 앞바퀴가 들린다(> 5 cm)
  rear   cab 을 180° 돌려 뒤쪽에서 같은 일을 한다 → 뒷바퀴가 들린다
  settle 팔을 다시 들면 네 바퀴로 돌아온다

    C:\\isaacsim\\python.bat sim_isaac\\probe_free_base.py                # 지지대 위 (base 1.435 m)
    C:\\isaacsim\\python.bat sim_isaac\\probe_free_base.py --on-ground    # 지지대 없이 지면 (base 0.835 m)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--on-ground", action="store_true", help="지지대 없이 지면에 세운다 (base = BASE_Z_ON_WHEELS)")
parser.add_argument("--out", default="", help="summary.json 경로")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from _bootstrap import USD_PATH, align_base_z, get_stage, load_api, mount_base, set_arm_drive_gains  # noqa: E402
from excavator_core import interface as I  # noqa: E402
from excavator_core import kinematics as K  # noqa: E402
from excavator_core import soil_mpm as S  # noqa: E402
from sim_sensors import BaseReader  # noqa: E402

HZ = I.PHYSICS_HZ


def main():
    api = load_api(verbose=False)
    world = api["World"](stage_units_in_meters=1.0, physics_dt=1 / HZ, rendering_dt=1 / HZ)
    world.scene.add_default_ground_plane()
    world.get_physics_context().set_gravity(-abs(I.G_ACCEL))
    stage = get_stage()
    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)
    base_z = I.BASE_Z_ON_WHEELS if args.on_ground else I.BASE_Z_V1
    align_base_z(stage, pp, f"{pp}/base_link", base_z)
    support = mount_base(stage, pp, True, base_z)
    set_arm_drive_gains(stage, I.DRIVE_STIFFNESS, I.DRIVE_DAMPING, I.arm_max_torque(), I.arm_max_velocity(),
                        verbose=False)
    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    names = list(robot.dof_names)
    arm = [names.index(n + "_joint") for n in I.JOINT_NAMES]
    full = np.asarray(robot.get_joint_positions()).ravel().copy()
    view = robot._articulation_view
    ibk = view.get_body_index("bucket")
    pv = view._physics_view
    geom0 = K.geom_from_scene([0, 0, base_z])

    up = np.array([-0.30, 0.40, 1.20, 0.0])                    # 팔을 든 자세 (버킷이 지면 위)
    full[arm] = up
    robot.set_joint_positions(full)
    reader = BaseReader(robot, support_z=support, ref_z=base_z)
    rep = {"base_z": base_z, "support_z": support}

    fk = dict(max_m=0., max_deg=0., lifted_max_m=0., lifted_max_deg=0., lifted_steps=0, level_lifted_max_m=0.)
    ilinks = [view.get_body_index(n) for n in S.ARM_LINKS]

    def fk_check(st):
        """실측 base 자세 FK 링크 자세 vs PhysX (위치 m, 회전 deg). 들린 동안 값은 따로 모은다."""
        p, R, _ = reader.read()
        q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]
        tf = np.asarray(pv.get_link_transforms()).reshape(-1, pv.max_links, 7)[0][ilinks]
        Pf, Rf = S.link_poses_fk(q_now, geom0.with_base_pose(p, R))
        dm = float(np.linalg.norm(Pf - tf[:, :3], axis=1).max())
        dd = float(max(np.degrees(np.linalg.norm(S.rotation_log(S.quat_xyzw_to_matrix(t[3:]) @ r.T)))
                       for t, r in zip(tf, Rf)))
        fk["max_m"], fk["max_deg"] = max(fk["max_m"], dm), max(fk["max_deg"], dd)
        if st.any_lifted:
            P0, _ = S.link_poses_fk(q_now, geom0)
            fk["lifted_steps"] += 1
            fk["lifted_max_m"], fk["lifted_max_deg"] = max(fk["lifted_max_m"], dm), max(fk["lifted_max_deg"], dd)
            fk["level_lifted_max_m"] = max(fk["level_lifted_max_m"], float(np.linalg.norm(P0 - tf[:, :3], axis=1).max()))

    def drive(q):
        full[arm] = q
        robot.apply_action(api["ArticulationAction"](joint_positions=full))
        world.step(render=False)
        st = reader.state()[2]
        fk_check(st)
        return st

    def worse(a, b):
        return b if a is None or b.clearance_m.max() > a.clearance_m.max() else a

    def hold(q, seconds):
        worst = None
        for _ in range(int(seconds * HZ)):
            worst = worse(worst, drive(q))
        return worst

    def ramp(q0, q1, seconds):
        worst, n = None, int(seconds * HZ)
        for i in range(n):
            worst = worse(worst, drive(q0 + (q1 - q0) * (i + 1) / n))
        return worst

    def row(st):
        p, _, now = reader.state()
        return dict(base=p.round(4).tolist(), now=now.summary(), clearance_now=now.clearance_m.round(3).tolist(),
                    worst=st.summary(), clearance_worst=st.clearance_m.round(3).tolist(),
                    lifted_worst=list(st.lifted), side_worst=st.side, tilt_worst=round(st.tilt_deg, 2),
                    q=np.asarray(robot.get_joint_positions()).ravel()[arm].round(3).tolist())

    hold(up, 3.0)
    p, R, st = reader.state()
    rep["rest"] = row(st) | dict(tilt=st.tilt_deg, dz=float(p[2] - base_z))
    print("  [rest]", rep["rest"])

    # FK: 실측 base 자세 → 버킷 피벗 vs PhysX
    geom = geom0.with_base_pose(p, R)
    q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]
    tf = np.asarray(pv.get_link_transforms()).reshape(-1, pv.max_links, 7)[0]
    rep["fk_err_m"] = float(np.linalg.norm(S.bucket_pose_fk(q_now, geom)[0] - tf[ibk, :3]))
    rep["fk_err_level_m"] = float(np.linalg.norm(S.bucket_pose_fk(q_now, geom0)[0] - tf[ibk, :3]))
    print(f"  [fk] 실측 base 자세 FK 오차 {rep['fk_err_m']:.4f} m (수평 가정 {rep['fk_err_level_m']:.4f} m)")

    def press(cab, label):
        """버킷 tip 을 cab 방향 r 5.5 m 지면(z 0) 바로 위로 → 붐을 하한까지 내리누른다."""
        q_lift = np.r_[up[:3], cab]
        ramp(np.asarray(full[arm]).copy(), q_lift, 3.0)
        hold(q_lift, 1.0)
        tgt = geom0.cab_origin[:2] + 5.5 * np.array([np.cos(cab), np.sin(cab)])
        q_touch, err = K.inverse(np.r_[tgt, 0.15], q0=q_lift, target_pitch=1.2, geom=geom0)   # 앞 지면(z 0)
        q_touch[3] = cab
        ramp(q_lift, q_touch, 2.0)
        q_push = q_touch.copy()
        q_push[0] = I.JLIM_LO[0]
        w = worse(ramp(q_touch, q_push, 3.0), hold(q_push, 1.5))
        rep[label] = row(w) | dict(ik_err=err, q_touch=q_touch.round(3).tolist())
        print(f"  [{label}]", rep[label])
        return q_lift

    q_lift = press(0.0, "press")
    ramp(np.asarray(full[arm]).copy(), q_lift, 2.0)
    rear = np.pi * 0.999                                        # cab 한계 ±π 안
    q_lift = press(rear, "rear")
    ramp(np.asarray(full[arm]).copy(), q_lift, 2.0)
    hold(q_lift, 3.0)
    p, R, st = reader.state()
    rep["settle"] = row(st) | dict(tilt=st.tilt_deg)
    print("  [settle]", rep["settle"])

    rest = rep["rest"]
    rep["checks"] = {
        "rest_four_wheels": not rest["lifted_worst"] and rest["tilt"] < 0.5 and abs(rest["dz"]) < 0.01,
        "fk_with_base_pose": rep["fk_err_m"] < 0.01 and fk["max_m"] < 0.01 and fk["max_deg"] < 0.5,
        "fk_while_lifted": fk["lifted_steps"] > 0 and fk["lifted_max_m"] < 0.01 and fk["lifted_max_deg"] < 0.5,
        "press_lifts_front": rep["press"]["side_worst"] == "앞" and max(rep["press"]["clearance_worst"][:2]) > 0.05,
        "rear_lifts_rear": rep["rear"]["side_worst"] == "뒤" and max(rep["rear"]["clearance_worst"][2:]) > 0.05,
        "settles_back": max(rep["settle"]["clearance_now"]) < I.WHEEL_LIFT_EPS_M and rep["settle"]["tilt"] < 0.5,
    }
    rep["fk"] = fk
    print("  [fk all steps]", fk)
    rep["ok"] = all(rep["checks"].values())
    print(json.dumps(rep["checks"], indent=1), "\n  ok =", rep["ok"])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
    finally:
        simulation_app.close()
    sys.exit(rc)
