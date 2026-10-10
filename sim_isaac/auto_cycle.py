"""
auto_cycle.py — **완전 자율 한 사이클: 본다 → 정한다 → 판다.**

Phase 1 SURVEY: 팔 접고 cab 을 훑어 D435if 로 지형을 보고 gridmap 으로 파일을 검출
                (실물 규약 그대로). 검출된 pile_xyz 가 목표가 된다 — 손으로 안 넣는다.
Phase 2 DIG:    그 pile_xyz 로 DigCycleAgent 를 세워 자율 scoop→dump. 정책은 순수
                excavator_core(방위+반경 재타겟) — 실기서 한 글자도 안 바뀐다.

이 스크립트가 도는 것 = 인식·계획·제어가 하나로 이어진 자율 굴착기의 sim 리허설.
판단은 전부 excavator_core 에 있고 여기는 Isaac 껍데기(센서 읽기·명령 쓰기)일 뿐이다.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\auto_cycle.py                       # GUI
    C:\\isaacsim\\python.bat sim_isaac\\auto_cycle.py --headless            # 숫자만
    C:\\isaacsim\\python.bat sim_isaac\\auto_cycle.py --pile-az -20 --pile-r 6 --drop-az 120
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--pile-az", type=float, default=-20.0)
parser.add_argument("--pile-r", type=float, default=6.0)
parser.add_argument("--pile-h", type=float, default=1.5)
parser.add_argument("--drop-az", type=float, default=120.0)
parser.add_argument("--span", type=float, default=30.0, help="survey cab 훑기 ±도")
parser.add_argument("--survey-frames", type=int, default=15)
parser.add_argument("--slow", type=float, default=1.0)
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np                                                    # noqa: E402

from _bootstrap import (USD_PATH, add_dome_light, align_base_z,       # noqa: E402
                        banner, get_stage, load_api, pin_base_to_world,
                        set_arm_drive_gains)

from excavator_core import gridmap as GM                             # noqa: E402
from excavator_core import interface as I                            # noqa: E402
from excavator_core import kinematics as K                           # noqa: E402
from excavator_core.agent import DigCycleAgent                       # noqa: E402
from excavator_core.sensors import JointState, SensorFrame           # noqa: E402
from sim_sensors import D435ifSim, ImuSim, read_joints               # noqa: E402

PARK_ARM = np.array([-0.32, 0.35, 0.91])     # survey 자세(발자국 안, 제외됨)


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def look_at_R(cam_pos, target, up=(0.0, 0.0, 1.0)):
    f = np.asarray(target, float) - np.asarray(cam_pos, float)
    f /= (np.linalg.norm(f) + 1e-9)
    left = np.cross(up, f); left /= (np.linalg.norm(left) + 1e-9)
    return np.column_stack([f, left, np.cross(f, left)])


def R_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = (R[2, 1] - R[1, 2]) / (4 * w + 1e-9)
    y = (R[0, 2] - R[2, 0]) / (4 * w + 1e-9)
    z = (R[1, 0] - R[0, 1]) / (4 * w + 1e-9)
    return np.array([w, x, y, z])


def add_pile_cone(stage, xy, h, radius=2.0):
    from pxr import Gf, Sdf, UsdGeom
    cone = UsdGeom.Cone.Define(stage, Sdf.Path("/World/pile"))
    cone.CreateHeightAttr(float(h)); cone.CreateRadiusAttr(float(radius))
    cone.CreateAxisAttr("Z"); cone.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.4, 0.25)])
    x = UsdGeom.Xformable(cone); x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), float(h) / 2))


def main() -> int:
    banner("auto_cycle — 완전 자율: 본다 → 정한다 → 판다")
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

    base = np.array([0.0, 0.0, I.BASE_Z_V1])
    geom = K.geom_from_scene(base)
    cab_origin = base + I.P_CAB
    axis = geom.base_xyz[:2] + geom.p_cab[:2]

    az = np.radians(args.pile_az)
    pile_true = np.array([axis[0] + args.pile_r * np.cos(az),
                          axis[1] + args.pile_r * np.sin(az)])
    add_pile_cone(stage, pile_true, args.pile_h)

    off = np.array(I.CAM_MOUNT_CANDIDATES["operator_roof"], float)
    cam = D435ifSim(f"{pp}/cab/cam_d435if")
    imu = ImuSim(f"{pp}/base_link/imu_auto")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    cam.initialize()
    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    AA = api["ArticulationAction"]
    q_full = np.asarray(robot.get_joint_positions()).ravel().copy()

    def place_camera(cab_ang):
        M0 = base + off
        pos = cab_origin + Rz(cab_ang) @ (M0 - cab_origin)
        look0 = np.array([cab_origin[0] + 6.0, cab_origin[1], 0.0])
        R = Rz(cab_ang) @ look_at_R(M0, look0)
        cam.cam.set_world_pose(pos, R_to_quat(R), camera_axes="world")
        return pos, R

    def hold(qarm, render, n=1):
        q_full[arm] = qarm
        for _ in range(n):
            robot.apply_action(AA(joint_positions=q_full))
            world.step(render=render)

    render = not args.headless

    # ─── PHASE 1: SURVEY (본다) ────────────────────────────────────────
    banner("PHASE 1 — SURVEY: 팔 접고 cab 훑어 파일 검출")
    cabs = np.radians(np.linspace(args.pile_az - args.span, args.pile_az + args.span,
                                  args.survey_frames))
    fx = fy = cx = cy = None
    all_pts = []
    for cab_ang in cabs:
        hold(np.array([*PARK_ARM, cab_ang]), render, n=6)
        pos, R = place_camera(cab_ang)
        for _ in range(3):
            world.step(render=render)
        fr = cam.read()
        if fx is None:
            hf, vf = cam.actual_fov_deg()
            fx = (I.CAM_RESOLUTION[0] / 2) / np.tan(np.radians(hf) / 2)
            fy, cx, cy = fx, I.CAM_RESOLUTION[0] / 2, I.CAM_RESOLUTION[1] / 2
        pts = GM.deproject_intrinsics(fr.depth, fx, fy, cx, cy, pos,
                                      R[:, 0], R[:, 1], R[:, 2], stride=2)
        chain = K.arm_joint_positions(np.array([*PARK_ARM, cab_ang]), geom)
        all_pts.append(GM.drop_robot_points(pts, chain, radius=0.8))
    pts = np.vstack(all_pts) if all_pts else np.empty((0, 3))

    spec = GM.GridSpec.centered(axis, extent_m=20.0, res_m=0.1)
    grid, _ = GM.heightmap(pts, spec)
    pile = GM.detect_pile(grid, spec, ground_z=0.0, min_height_m=0.5, axis_xy=axis,
                          min_r_m=I.MACHINE_FOOTPRINT_R_M, max_r_m=12.0)
    if pile is None:
        print("  ⚠️ 파일 미검출 — survey 실패. 종료."); return 1
    pile_xyz = pile.as_target()
    exy = np.linalg.norm(pile.centroid_xy - pile_true)
    print(f"  검출 파일: 방위 {np.degrees(pile.theta):+.1f}° r={pile.r:.2f} 높이 {pile.height:.2f}m"
          f"  (정답 방위 {args.pile_az:+.0f}° r{args.pile_r:.1f} h{args.pile_h:.1f}, 오차 {exy:.2f}m)")

    # ─── PHASE 2: DIG (정한다 → 판다) ─────────────────────────────────
    banner("PHASE 2 — DIG: 검출한 파일을 자율로 판다")
    drop = np.array([axis[0] + 5.0 * np.cos(np.radians(args.drop_az)),
                     axis[1] + 5.0 * np.sin(np.radians(args.drop_az)), 0.0])
    agent = DigCycleAgent(pile_xyz=pile_xyz, drop_xyz=drop, geom=geom)
    print(f"  정책: 파일 방위 {np.degrees(agent.ref.pile_az):+.1f}° 반경 {agent.ref.pile_r:.2f} "
          f"→ 하역 {args.drop_az:+.0f}°   IK 잔차 {agent.ref.ik_residual:.3f} m")

    q_full[arm] = agent.ref.q_ref[0]                   # 사이클 시작 자세로
    robot.set_joint_positions(q_full)
    hold(agent.ref.q_ref[0], render, n=20)

    repeat = int(round(I.ACTION_REPEAT * max(1.0, args.slow)))
    last_ph, timeline = None, []
    for ctrl in range(120):
        js: JointState = read_joints(robot, arm, t=ctrl * I.CONTROL_DT)
        frame = SensorFrame(joints=js, imu=imu.read(), t=ctrl * I.CONTROL_DT)
        q_cmd, info = agent.step(frame, I.CONTROL_DT)
        prev = js.q.copy()
        for sub in range(repeat):
            q_full[arm] = prev + (sub + 1) / repeat * (q_cmd - prev)
            robot.apply_action(AA(joint_positions=q_full))
            world.step(render=render)
        if info.phase != last_ph:
            timeline.append((ctrl, info.phase.value)); last_ph = info.phase
        if ctrl % 6 == 0 or info.done or info.aborted:
            r, th, z = K.tip_cylindrical(js.q, geom)[0]
            print(f"  step {ctrl:3d} [{info.phase.value:8s}] tip r={r:4.2f} "
                  f"θ={np.degrees(th):+6.1f}° z={z:4.2f}  {info.note}")
        if info.done:
            print("  ✅ 사이클 완료"); break
        if info.aborted:
            print("  ⛔ abort"); break

    banner("결과 — 완전 자율 사이클")
    print("  국면:", "  ".join(f"{i}:{n}" for i, n in timeline))
    print(f"  파일 인식(방위 {np.degrees(pile.theta):+.1f}° r{pile.r:.1f}) → 자율 굴착 → "
          f"{'완료' if agent.done else '중단'}")
    print("  본다→정한다→판다 사슬이 sim 에서 하나로 돌았다. 실기는 껍데기만 교체.")

    if not args.headless:
        banner("GUI 유지 — 창 닫으면 종료")
        while simulation_app.is_running():
            world.step(render=True)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
