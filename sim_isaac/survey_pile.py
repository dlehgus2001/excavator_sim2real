"""
survey_pile.py — **survey → dig 의 survey 단계.** 팔을 접어(시야 밖·발자국 안) cab 만
자동으로 훑어 파일을 여러 각도에서 관측하고, 깨끗한 RGB-D 데이터셋을 녹화하며 파일을
바로 검출한다. 실제 자율 굴착기가 파기 전에 하는 그 동작.

왜 이게 깨끗한가: 자유 텔레옵은 팔이 굴착 반경(r>3.5)까지 휘둘려 융합맵을 오염시킨다
(로봇이 자기 몸을 파일로 착각). survey 는 팔을 carry(r≈2.77 = 기체 발자국 안)에 고정하고
안 움직이므로, 팔 점이 전부 min_r 제외에 걸린다 → 파일만 남는다.

저장 포맷은 RealSense 규약(teleop_camera 와 동일): runs/rgbd/<ts>/{intrinsics.json,
frames.jsonl, color/*.png, depth/*.png(16bit mm)}. tools/rgbd_replay.py 로 되읽을 수 있다.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\survey_pile.py                    # GUI
    C:\\isaacsim\\python.bat sim_isaac\\survey_pile.py --headless         # 숫자만
    C:\\isaacsim\\python.bat sim_isaac\\survey_pile.py --pile-az -20 --pile-r 6 --span 30
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--pile-az", type=float, default=-20.0, help="파일 방위(도)")
parser.add_argument("--pile-r", type=float, default=6.0, help="파일 반경(m)")
parser.add_argument("--pile-h", type=float, default=1.5, help="파일 높이(m)")
parser.add_argument("--span", type=float, default=30.0, help="cab 훑기 반경(±도)")
parser.add_argument("--frames", type=int, default=25, help="훑기 프레임 수")
parser.add_argument("--look-r", type=float, default=6.0, help="카메라 조준 전방 반경(m)")
parser.add_argument("--min-r", type=float, default=None,
                    help="기체 발자국 제외 반경(m). 기본 interface.MACHINE_FOOTPRINT_R_M")
parser.add_argument("--no-record", action="store_true", help="검출만, 저장 안 함")
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np                                                    # noqa: E402

from _bootstrap import (ROOT, USD_PATH, add_dome_light, align_base_z,  # noqa: E402
                        banner, get_stage, load_api, pin_base_to_world,
                        set_arm_drive_gains)

from excavator_core import gridmap as GM                             # noqa: E402
from excavator_core import interface as I                            # noqa: E402
from excavator_core import kinematics as K                           # noqa: E402
from excavator_core import png_io as PNG                            # noqa: E402
from excavator_core import rgbd_io as RIO                           # noqa: E402
from sim_sensors import D435ifSim                                    # noqa: E402

PARK_ARM = np.array([-0.32, 0.35, 0.91])     # carry: r≈2.77 < min_r → 발자국 안, 제외됨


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


def add_pile_cone(stage, center_xy, height, radius, path="/World/pile"):
    from pxr import Gf, Sdf, UsdGeom
    cone = UsdGeom.Cone.Define(stage, Sdf.Path(path))
    cone.CreateHeightAttr(float(height)); cone.CreateRadiusAttr(float(radius))
    cone.CreateAxisAttr("Z"); cone.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.4, 0.25)])
    x = UsdGeom.Xformable(cone); x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(float(center_xy[0]), float(center_xy[1]), float(height) / 2))


def main() -> int:
    banner("survey_pile — 팔 접고 cab 훑어 파일 관측(깨끗한 맵)")
    api = load_api()
    world = api["World"](stage_units_in_meters=1.0)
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
    add_pile_cone(stage, pile_true, args.pile_h, radius=2.0)
    print(f"  정답 파일 xy=({pile_true[0]:.2f},{pile_true[1]:.2f}) 방위{args.pile_az:+.0f}° "
          f"r{args.pile_r:.1f} h{args.pile_h:.1f}")

    off = np.array(I.CAM_MOUNT_CANDIDATES["operator_roof"], float)
    cam = D435ifSim(f"{pp}/cab/cam_d435if")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    cam.initialize()
    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    AA = api["ArticulationAction"]

    def place_camera(cab_ang):
        M0 = base + off
        L = M0 - cab_origin
        pos = cab_origin + Rz(cab_ang) @ L
        look0 = np.array([cab_origin[0] + args.look_r, cab_origin[1], 0.0])
        R = Rz(cab_ang) @ look_at_R(M0, look0)
        cam.cam.set_world_pose(pos, R_to_quat(R), camera_axes="world")
        return pos, R

    # 녹화 세션
    sess = None
    if not args.no_record:
        sess = ROOT / "runs" / "rgbd" / f"survey_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        (sess / "color").mkdir(parents=True, exist_ok=True)
        (sess / "depth").mkdir(parents=True, exist_ok=True)
        hf, vf = cam.actual_fov_deg()
        intr = RIO.intrinsics_from_fov(I.CAM_RESOLUTION[0], I.CAM_RESOLUTION[1], hf, vf)
        intr["scale_note"] = "sim=SCALE_V1(full)"
        (sess / "intrinsics.json").write_text(json.dumps(intr, indent=2), encoding="utf-8")

    banner("cab 훑기 + 관측")
    cabs = np.radians(np.linspace(args.pile_az - args.span, args.pile_az + args.span, args.frames))
    q_full = np.asarray(robot.get_joint_positions()).ravel().copy()
    all_pts, n_drop = [], 0
    for fi, cab_ang in enumerate(cabs):
        q_full[arm] = np.array([*PARK_ARM, cab_ang])
        robot.set_joint_positions(q_full)
        for _ in range(8):
            robot.apply_action(AA(joint_positions=q_full))
            world.step(render=not args.headless)
        pos, R = place_camera(cab_ang)
        for _ in range(4):
            world.step(render=not args.headless)
        fr = cam.read()
        pts = GM.deproject_intrinsics(fr.depth, *(_intr_fxfycxcy(cam)), pos,
                                      R[:, 0], R[:, 1], R[:, 2], stride=2)
        chain = K.arm_joint_positions(np.array([*PARK_ARM, cab_ang]), geom)
        before = len(pts)
        pts = GM.drop_robot_points(pts, chain, radius=0.8)
        n_drop += before - len(pts)
        all_pts.append(pts)
        if sess is not None:
            _save_frame(sess, fi, fr, pos, R, [*PARK_ARM, cab_ang])
        if fi % 5 == 0:
            print(f"  frame {fi:2d} cab={np.degrees(cab_ang):+5.0f}°  점 {len(pts)}  "
                  f"depth 유효 {100*fr.coverage():.0f}%")

    pts = np.vstack(all_pts) if all_pts else np.empty((0, 3))
    print(f"\n  융합 점군 {len(pts):,}점 (팔점 {n_drop:,} 제거)")

    min_r = I.MACHINE_FOOTPRINT_R_M if args.min_r is None else args.min_r
    spec = GM.GridSpec.centered(axis, extent_m=20.0, res_m=0.1)
    grid, count = GM.heightmap(pts, spec)
    pile = GM.detect_pile(grid, spec, ground_z=0.0, min_height_m=0.5, axis_xy=axis,
                          min_r_m=min_r, max_r_m=12.0)

    banner("판정 — 검출 vs 정답")
    print(f"  관측셀 {100*(count>0).mean():.1f}%")
    if pile is None:
        print("  ⚠️ 파일 미검출.")
    else:
        exy = np.linalg.norm(pile.centroid_xy - pile_true)
        print(f"  검출 중심 ({pile.centroid_xy[0]:.2f},{pile.centroid_xy[1]:.2f}) "
              f"정답과 {exy:.2f} m")
        print(f"  방위 {np.degrees(pile.theta):+.1f}° (정답 {args.pile_az:+.0f}, "
              f"오차 {np.degrees(pile.theta)-args.pile_az:+.1f})   r={pile.r:.2f} (정답 {args.pile_r:.1f})")
        print(f"  높이 {pile.height:.2f} m (정답 {args.pile_h:.1f})   최고점 z={pile.peak_xyz[2]:.2f}")
        ok = exy < 1.5 and abs(pile.height - args.pile_h) < 0.6
        print(f"\n  => {'✅ 깨끗하게 검출 (팔 오염 없음)' if ok else '△ 오차 큼'}")
    if sess is not None:
        print(f"  데이터셋 저장: {sess}  (tools/rgbd_replay.py 로 재검증 가능)")

    if not args.headless:
        banner("GUI 유지 — 창 닫으면 종료")
        while simulation_app.is_running():
            world.step(render=True)
    return 0


def _intr_fxfycxcy(cam):
    hf, vf = cam.actual_fov_deg()
    it = RIO.intrinsics_from_fov(I.CAM_RESOLUTION[0], I.CAM_RESOLUTION[1], hf, vf)
    return it["fx"], it["fy"], it["cx"], it["cy"]


def _save_frame(sess, fi, fr, pos, R, q):
    PNG.write_rgb8(sess / "color" / f"{fi:06d}.png", fr.rgb)
    PNG.write_gray16(sess / "depth" / f"{fi:06d}.png", RIO.encode_depth_mm(fr.depth))
    line = {"idx": fi, "t": round(fi * 0.1, 3),
            "cam_pos": [float(v) for v in pos],
            "cam_fwd": [float(v) for v in R[:, 0]],
            "cam_left": [float(v) for v in R[:, 1]],
            "cam_up": [float(v) for v in R[:, 2]],
            "q": [float(v) for v in q],
            "color": f"color/{fi:06d}.png", "depth": f"depth/{fi:06d}.png"}
    with open(sess / "frames.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
