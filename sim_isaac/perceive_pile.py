"""
perceive_pile.py — **인식→목표 브리지 sim 검증 (CP5).** D435if 가 파일을 보고,
excavator_core.gridmap 이 그 depth 로 높이격자를 만들어 파일 위치를 찾아내는지,
**씬에 심은 진짜 파일 위치(정답)와 비교**한다.

핵심: gridmap 은 순수 core(Isaac 무관)다. 여기서 검증되면 **같은 코드가 실기
D435if 로도 돈다** — 삼각대에 걸고 모래상자를 찍어 굴착기 없이 재검증 가능.

파이프라인:  D435if depth → gridmap.rgbd_to_world → heightmap → fill_gaps → detect_pile
판정:        검출 중심 xy·높이·방위 가 심어둔 콘(정답)과 맞는가.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\perceive_pile.py                 # GUI
    C:\\isaacsim\\python.bat sim_isaac\\perceive_pile.py --headless      # 숫자만
    C:\\isaacsim\\python.bat sim_isaac\\perceive_pile.py --pile-az -30 --pile-r 5
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--pile-az", type=float, default=-30.0, help="파일 방위(도)")
parser.add_argument("--pile-r", type=float, default=5.0, help="cab 축 기준 파일 반경(m, 전체스케일)")
parser.add_argument("--pile-h", type=float, default=1.5, help="파일 높이(m)")
parser.add_argument("--out", default="runs/perceive", help="이미지 저장 폴더")
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np                                                    # noqa: E402

from _bootstrap import (ROOT, USD_PATH, add_dome_light, align_base_z,  # noqa: E402
                        banner, get_stage, load_api, pin_base_to_world,
                        set_arm_drive_gains)

from excavator_core import interface as I                             # noqa: E402
from excavator_core import kinematics as K                            # noqa: E402
from excavator_core import gridmap as GM                             # noqa: E402
from sim_sensors import D435ifSim                                    # noqa: E402

OBSERVE_ARM = np.array([-0.32, 0.35, 0.91])   # 데모 이송(carry) 자세 — 팔을 몸쪽·위로 컴팩트하게


def look_at_R(cam_pos, target, up=(0.0, 0.0, 1.0)):
    """카메라 광학축 프레임 R=[forward,left,up] (world). gridmap 규약과 동일."""
    f = np.asarray(target, float) - np.asarray(cam_pos, float)
    f /= (np.linalg.norm(f) + 1e-9)
    left = np.cross(up, f); left /= (np.linalg.norm(left) + 1e-9)
    upv = np.cross(f, left)
    return np.column_stack([f, left, upv])


def R_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = (R[2, 1] - R[1, 2]) / (4 * w + 1e-9)
    y = (R[0, 2] - R[2, 0]) / (4 * w + 1e-9)
    z = (R[1, 0] - R[0, 1]) / (4 * w + 1e-9)
    return np.array([w, x, y, z])


def find_link_path(stage, name, default=None):
    """스테이지에서 이름이 name 인 프림의 경로. 링크 프림을 안전하게 찾는다."""
    for p in stage.Traverse():
        if p.GetName() == name:
            return p.GetPath().pathString
    return default


def add_pile_cone(stage, center_xy, height, radius, path="/World/pile"):
    """지면(z=0)에 서는 콘을 파일 대용으로 심는다. 카메라가 보는 융기부."""
    from pxr import Gf, Sdf, UsdGeom
    cone = UsdGeom.Cone.Define(stage, Sdf.Path(path))
    cone.CreateHeightAttr(float(height))
    cone.CreateRadiusAttr(float(radius))
    cone.CreateAxisAttr("Z")
    cone.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.4, 0.25)])
    x = UsdGeom.Xformable(cone)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(float(center_xy[0]), float(center_xy[1]),
                                    float(height) / 2.0))   # 밑면이 z=0 에 오게
    return cone


def main() -> int:
    banner("perceive_pile — 인식→목표 브리지 (CP5)")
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
    axis = geom.base_xyz[:2] + geom.p_cab[:2]

    # 정답 파일 심기
    az = np.radians(args.pile_az)
    pile_true = np.array([axis[0] + args.pile_r * np.cos(az),
                          axis[1] + args.pile_r * np.sin(az)])
    add_pile_cone(stage, pile_true, args.pile_h, radius=2.0)
    print(f"  정답 파일: xy=({pile_true[0]:.2f},{pile_true[1]:.2f}) "
          f"방위={args.pile_az:+.1f}° r={args.pile_r:.1f} h={args.pile_h:.1f}")

    # cab_top 에 **cab 링크 자식으로** 카메라 장착 → cab 이 돌면 카메라도 함께 회전(실기 그대로).
    cab_path = find_link_path(stage, "cab", default=f"{pp}/cab")
    cam_prim = f"{cab_path}/cam_d435if"
    cam_pos = base + np.array(I.CAM_MOUNT_CANDIDATES["cab_top"])   # 회전축 위 → cab 각과 무관
    target = np.array([pile_true[0], pile_true[1], 0.0])
    R = look_at_R(cam_pos, target)
    cam = D435ifSim(cam_prim, position=cam_pos, orientation=R_to_quat(R))
    print(f"  카메라 장착: {cam_prim}  (cab 링크 자식 = 함께 회전)")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    cam.initialize()
    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    AA = api["ArticulationAction"]

    # 관측 자세: **cab 을 파일 쪽으로 돌린다**(카메라가 cab 에 붙어 함께 파일을 향함).
    #   팔은 carry 로 컴팩트하게. 실기 그대로 — 팔이 시야에 얼마나 걸리는지가 곧 CP3.
    q = np.asarray(robot.get_joint_positions()).ravel().copy()
    q[arm] = np.array([*OBSERVE_ARM, az])          # cab = 파일 방위
    print(f"  관측 자세: cab {args.pile_az:+.0f}° (파일 향함), 팔 carry")
    robot.set_joint_positions(q)
    for _ in range(40):
        robot.apply_action(AA(joint_positions=q))
        world.step(render=True)
    # cab 이 파일을 향한 상태에서 카메라를 파일에 정조준 (자식이라 이후 cab 회전 시 함께 이동)
    cam.cam.set_world_pose(cam_pos, R_to_quat(R), camera_axes="world")
    for _ in range(10):
        world.step(render=True)

    # --- 인식: depth → gridmap → detect_pile ---
    frame = cam.read()
    print(f"  depth 유효 커버리지 {100*frame.coverage():.1f}%  "
          f"FOV {frame.hfov_deg:.1f}×{frame.vfov_deg:.1f}°")
    pts = GM.rgbd_to_world(frame, cam_pos, R[:, 0], R[:, 1], R[:, 2], stride=2)
    print(f"  점군 {len(pts)}점  z범위 [{pts[:,2].min():.2f},{pts[:,2].max():.2f}]" if len(pts)
          else "  ⚠️ 점군 없음")

    spec = GM.GridSpec.centered(axis, extent_m=16.0, res_m=0.1)
    grid, count = GM.heightmap(pts, spec)
    filled = GM.fill_gaps(grid)
    occupied = 100 * (count > 0).mean()
    print(f"  격자 {spec.n}×{spec.n}@{spec.res_m}m  관측셀 {occupied:.1f}%")

    pile = GM.detect_pile(filled, spec, ground_z=0.0, min_height_m=0.5, axis_xy=axis)

    banner("판정 — 검출 vs 정답")
    if pile is None:
        print("  ⚠️ 파일 미검출 (융기부 없음). min_height/커버리지 점검.")
    else:
        exy = np.linalg.norm(pile.centroid_xy - pile_true)
        eaz = np.degrees(pile.theta) - args.pile_az
        print(f"  검출 중심 xy=({pile.centroid_xy[0]:.2f},{pile.centroid_xy[1]:.2f})  "
              f"정답과 거리 {exy:.2f} m")
        print(f"  검출 방위 {np.degrees(pile.theta):+.1f}°  (정답 {args.pile_az:+.1f}°, "
              f"오차 {eaz:+.1f}°)")
        print(f"  검출 반경 r={pile.r:.2f} m  (정답 {args.pile_r:.1f})")
        print(f"  검출 높이 {pile.height:.2f} m  (정답 {args.pile_h:.1f})  "
              f"셀 {pile.n_cells}개")
        ok = exy < 1.0 and abs(eaz) < 8
        print(f"\n  => {'✅ 인식이 목표를 맞게 찾았다' if ok else '△ 오차 큼 — 확인 필요'}"
              f"  (이 pile.as_target() 가 agent 의 pile_xyz 가 된다)")

    # depth 이미지 저장 (눈으로)
    try:
        from PIL import Image
        out = ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
        d = frame.depth; valid = np.isfinite(d)
        vis = np.zeros(d.shape, np.uint8)
        if valid.any():
            lo, hi = np.nanpercentile(d[valid], 2), np.nanpercentile(d[valid], 98)
            norm = np.clip((d - lo) / (hi - lo + 1e-9), 0, 1)
            vis = np.where(valid, (255 * (1 - norm)), 0).astype(np.uint8)
        Image.fromarray(vis).save(out / "depth.png")
        Image.fromarray(frame.rgb[..., :3].astype(np.uint8)).save(out / "rgb.png")
        print(f"  저장: {out}\\rgb.png, depth.png")
    except Exception as ex:
        print(f"  (이미지 저장 건너뜀: {type(ex).__name__})")

    print("\n  눈으로: depth 에 파일(콘)이 밝은 융기로 찍히는가. 팔이 얼마나 가리는가(=CP3).")

    if not args.headless:
        banner("이 카메라를 GUI 에서 실시간으로 보려면")
        print(f"  1) 좌측 Stage 트리에서 [{cam_prim}] 선택")
        print("     → 뷰포트에 카메라 프러스텀(사각뿔)이 cab 위에 뜬다. 이게 장착된 카메라다.")
        print("  2) 상단 Window > Viewport > Viewport 2 를 연다")
        print("  3) Viewport 2 좌상단 카메라 드롭다운에서 위 카메라 선택")
        print("     → D435if 가 보는 화면이 실시간으로 뜬다 (지금 depth.png/rgb.png 와 같은 시점)")
        print("  * 카메라 자체는 렌더 지오메트리가 없다(센서라 안 보임). 프러스텀 기즈모로 위치를 본다.")
        print("    (앞의 얇은 기둥+구는 카메라가 아니라 굴착기 모델의 안테나다.)")
        banner("GUI 유지 — 창을 닫으면 종료")
        while simulation_app.is_running():
            world.step(render=True)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
