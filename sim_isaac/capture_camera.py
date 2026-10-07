"""
capture_camera.py — D435if 가상 카메라를 달아 RGB+Depth 를 찍고 검증한다 (CP3 착수).

장착 후보 위치에 D435if(사양대로)를 세워 굴착 자세의 기체를 향해 한 장 찍고:
  - 실제 FOV 가 87°×58° 인지
  - depth 가 스케일 환산 유효거리(≈4.35~43.5 m) 로 클리핑되는지
  - 유효 depth 커버리지
를 숫자로 확인하고, rgb.png + depth.png 로 저장해 **눈으로** 본다.

주의: v1 USD 는 실물 크기(1:1)라 D435if 유효거리를 ×14.5 환산해서 본다(FOV 는 무관).
      정확한 조준(어디를 보게 할지)은 이 이미지를 보고 함께 튜닝한다.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\capture_camera.py --mount cab_top
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--mount", default="all",
                    help="장착 후보: all / cab_top / boom_base / counterweight")
parser.add_argument("--out", default="runs/cam", help="이미지 저장 폴더")
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": True})

import numpy as np                                                    # noqa: E402

from _bootstrap import (ROOT, USD_PATH, add_dome_light, align_base_z,  # noqa: E402
                        banner, disable_link_collision, get_stage,
                        load_api, pin_base_to_world, set_arm_drive_gains)

from excavator_core import interface as I                             # noqa: E402
from excavator_core import kinematics as K                            # noqa: E402
from sim_sensors import D435ifSim                                     # noqa: E402

DIG_POSE = np.array([-0.30, 0.30, 0.50, 0.00])   # 앞으로 뻗어 내려 파는 자세 [b,s,k,cab]


def look_at_world(cam_pos, target, world_up=(0.0, 0.0, 1.0)):
    """카메라가 target 을 보게 하는 quat(wxyz). Isaac 'world' 축: +X 광축, +Z 위."""
    f = np.asarray(target, float) - np.asarray(cam_pos, float)
    f = f / (np.linalg.norm(f) + 1e-9)
    up = np.asarray(world_up, float)
    y = np.cross(up, f); y /= (np.linalg.norm(y) + 1e-9)
    z = np.cross(f, y)
    R = np.column_stack([f, y, z])
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = (R[2, 1] - R[1, 2]) / (4 * w + 1e-9)
    yq = (R[0, 2] - R[2, 0]) / (4 * w + 1e-9)
    zq = (R[1, 0] - R[0, 1]) / (4 * w + 1e-9)
    return np.array([w, x, yq, zq])


def save_png(path, arr):
    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
        return True
    except Exception as ex:
        np.save(str(path) + ".npy", arr)
        print(f"    (PIL 실패 {type(ex).__name__} — {path}.npy 로 저장)")
        return False


def main() -> int:
    mounts = (list(I.CAM_MOUNT_CANDIDATES) if args.mount == "all"
              else [args.mount])
    for m in mounts:
        if m not in I.CAM_MOUNT_CANDIDATES:
            print(f"  모르는 후보: {m} (가능: {list(I.CAM_MOUNT_CANDIDATES)})")
            return 1
    banner(f"D435if 캡처 — 후보 {mounts}")

    api = load_api()
    world = api["World"](stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    add_dome_light(get_stage(), intensity=2000)

    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)
    disable_link_collision(get_stage(), "base_link")
    align_base_z(get_stage(), pp, f"{pp}/base_link", I.BASE_Z_V1)
    pin_base_to_world(get_stage(), f"{pp}/base_link")     # 정적 캡처 — 안정 지그
    set_arm_drive_gains(get_stage(), I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        I.DRIVE_MAX_FORCE, I.DRIVE_MAX_VELOCITY)

    base = np.array([0.0, 0.0, I.BASE_Z_V1])
    geom = K.geom_from_scene(base)
    dig_tip = K.forward(DIG_POSE, geom)[0]                # 모든 카메라가 볼 목표 = 버킷 tip

    cams = {}
    for m in mounts:
        cam_pos = base + np.array(I.CAM_MOUNT_CANDIDATES[m])
        cams[m] = (cam_pos, D435ifSim(f"{pp}/cam_{m}", position=cam_pos,
                                      orientation=look_at_world(cam_pos, dig_tip)))

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    for _, cam in cams.values():
        cam.initialize()

    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    q = np.asarray(robot.get_joint_positions()).ravel().copy()
    q[arm] = DIG_POSE
    robot.set_joint_positions(q)

    AA = api["ArticulationAction"]
    for _ in range(40):        # 자세 정착 + 렌더 프레임 채우기
        robot.apply_action(AA(joint_positions=q))
        world.step(render=True)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    print(f"  목표(버킷 tip) {np.round(dig_tip, 2)}   유효거리 클리핑 "
          f"{I.CAM_RANGE_FULLSCALE_M[0]:.1f}~{I.CAM_RANGE_FULLSCALE_M[1]:.1f} m")
    banner("후보별 결과  (정적 캡처 — 굴착 자세 1 프레임)")
    print(f"  {'후보':14s} {'FOV':>13s} {'depth범위(m)':>16s} {'커버리지':>8s}")
    results = {}
    for m, (cam_pos, cam) in cams.items():
        frame = cam.read()
        d, valid = frame.depth, frame.valid_mask()
        hf, vf = cam.actual_fov_deg()
        cov = 100 * frame.coverage()
        results[m] = cov
        rng = (f"{np.nanmin(d):5.1f}~{np.nanmax(d):5.1f}" if valid.any() else "  없음")
        print(f"  {m:14s} {hf:5.1f}×{vf:4.1f}° {rng:>16s} {cov:6.1f}%")
        rgb = frame.rgb[..., :3] if frame.rgb.ndim == 3 else frame.rgb
        save_png(out / f"{m}_rgb.png", rgb.astype(np.uint8))
        vis = np.zeros(d.shape, np.uint8)
        if valid.any():
            dv = d[valid]
            lo, hi = np.nanpercentile(dv, 2), np.nanpercentile(dv, 98)
            norm = np.clip((d - lo) / (hi - lo + 1e-9), 0, 1)
            vis = np.where(valid, np.nan_to_num(255 * (1 - norm), nan=0.0), 0).astype(np.uint8)
        save_png(out / f"{m}_depth.png", vis)
    print(f"\n  저장: {out}\\<후보>_rgb.png , <후보>_depth.png")
    print("  ⚠️ '커버리지'는 화면 전체의 유효 depth 비율(대략 지표)이다. CP3 정식 지표는")
    print("     다음 단계 — ep_0044 한 사이클 돌려 **굴착영역 가시율의 최저값**.")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
