"""
teleop_camera.py — 운전실 지붕에 D435if 를 얹고 **키보드로 팔·cab 을 조작하며**
카메라 화면과 **픽셀별 depth** 가 어떻게 변하는지 실시간으로 본다.

카메라는 cab 에 리지드 장착(운전실 지붕, 전방+좌측 평평한 곳). cab 을 돌리면 카메라도
함께 돈다 — 실기 그대로. 매 프레임 cab 각으로 카메라 world pose 를 계산한다
(camera_visibility.py 의 검증된 방식). 해상도는 D435if 제원(848×480, interface.CAM_RESOLUTION).

조작:
  팔:   Q/E boom↓↑   W/S stick+-   A/D bucket-+   U/O cab+-
  카메라 장착 위치 미세조정:  ↑/↓ 전/후   ←/→ 좌/우   N/M 상/하
  P: 지금 depth+rgb 를 파일로 저장(npy 포함)   SPACE: 팔 정지
  * 아래 HUD 에 관절각 + 카메라 오프셋 + 중심 depth + **coarse depth 격자(m)** 가 실시간 갱신.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\teleop_camera.py
    C:\\isaacsim\\python.bat sim_isaac\\teleop_camera.py --mount cab_top --pile-az -20
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

parser = argparse.ArgumentParser()
parser.add_argument("--mount", default="operator_roof",
                    help="시작 장착 후보 (operator_roof/cab_top/...). 실행 중 방향키로 미세조정")
parser.add_argument("--pile-az", type=float, default=-20.0, help="볼 파일 방위(도)")
parser.add_argument("--pile-r", type=float, default=6.0, help="파일 반경(m, 전체스케일)")
parser.add_argument("--pile-h", type=float, default=1.5, help="파일 높이(m)")
parser.add_argument("--look-r", type=float, default=6.0, help="카메라가 조준하는 전방 지면 반경(m)")
parser.add_argument("--light", type=float, default=2000.0)
parser.add_argument("--hud-hz", type=float, default=2.0, help="HUD/ depth 격자 갱신율")
parser.add_argument("--grid", default="9x6", help="coarse depth 격자 colxrow")
parser.add_argument("--rec-hz", type=float, default=10.0, help="녹화 프레임율(초당). R 키로 시작/정지")
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": False})

import numpy as np                                                    # noqa: E402

from _bootstrap import (ROOT, USD_PATH, add_dome_light, align_base_z,  # noqa: E402
                        banner, get_stage, load_api, pin_base_to_world,
                        set_arm_drive_gains)

from excavator_core import interface as I                             # noqa: E402
from excavator_core import kinematics as K                            # noqa: E402
from excavator_core import png_io as PNG                              # noqa: E402
from excavator_core import rgbd_io as RIO                             # noqa: E402
from sim_sensors import D435ifSim                                     # noqa: E402

OBSERVE_ARM = np.array([-0.32, 0.35, 0.91])          # 시작 팔 자세(carry, 컴팩트)
NUDGE = 0.01                                          # 카메라 미세조정 한 스텝(m)
GCOLS, GROWS = (int(x) for x in args.grid.lower().split("x"))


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
    cone.CreateAxisAttr("Z")
    cone.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.4, 0.25)])
    x = UsdGeom.Xformable(cone); x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(float(center_xy[0]), float(center_xy[1]), float(height) / 2))


def depth_grid_str(depth):
    """coarse 격자로 depth(m) 를 문자표로. 유효거리 밖은 '--'."""
    H, W = depth.shape
    ys = np.linspace(0, H - 1, GROWS).astype(int)
    xs = np.linspace(0, W - 1, GCOLS).astype(int)
    lines = []
    for y in ys:
        cells = []
        for x in xs:
            d = depth[y, x]
            cells.append("  --" if not np.isfinite(d) else f"{d:4.1f}")
        lines.append(" ".join(cells))
    return lines


def main() -> int:
    banner("teleop_camera — 팔/cab 조작하며 카메라·픽셀 depth 보기")
    api = load_api()
    world = api["World"](stage_units_in_meters=1.0,
                         physics_dt=1.0 / I.PHYSICS_HZ, rendering_dt=1.0 / I.PHYSICS_HZ)
    world.scene.add_default_ground_plane()
    stage = get_stage()
    add_dome_light(stage, intensity=args.light)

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
    pile_xy = np.array([axis[0] + args.pile_r * np.cos(az),
                        axis[1] + args.pile_r * np.sin(az)])
    add_pile_cone(stage, pile_xy, args.pile_h, radius=2.0)

    # 카메라 장착 오프셋(base-local). 실행 중 방향키로 미세조정.
    off = np.array(I.CAM_MOUNT_CANDIDATES.get(args.mount,
                                              I.CAM_MOUNT_CANDIDATES["operator_roof"]), float)
    cam = D435ifSim(f"{pp}/cab/cam_d435if")
    print(f"  카메라 {args.mount} 시작오프셋(base-local) {np.round(off,2)}  "
          f"해상도 {I.CAM_RESOLUTION[0]}×{I.CAM_RESOLUTION[1]} (D435if)")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    cam.initialize()
    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    AA = api["ArticulationAction"]
    near, far = I.CAM_RANGE_FULLSCALE_M

    q_full = np.asarray(robot.get_joint_positions()).ravel().copy()
    arm_tgt = np.array([*OBSERVE_ARM, az])           # cab 을 파일 쪽으로
    q_full[arm] = arm_tgt
    robot.set_joint_positions(q_full)

    def place_camera():
        """현재 cab 각과 오프셋으로 카메라 world pose 갱신 (cab 과 함께 회전)."""
        th = float(arm_tgt[3])
        M0 = base + off                               # cab=0 기준 world 위치
        L = M0 - cab_origin                           # cab 피벗 기준 오프셋
        pos = cab_origin + Rz(th) @ L
        look0 = np.array([cab_origin[0] + args.look_r, cab_origin[1], 0.0])
        R = Rz(th) @ look_at_R(M0, look0)
        cam.cam.set_world_pose(pos, R_to_quat(R), camera_axes="world")
        return pos, R

    for _ in range(30):
        robot.apply_action(AA(joint_positions=q_full))
        place_camera()
        world.step(render=True)

    # ── 키보드 ──────────────────────────────────────────────────────
    import carb.input
    import omni.appwindow
    appwin = omni.appwindow.get_default_app_window()
    kbd = appwin.get_keyboard()
    inp = carb.input.acquire_input_interface()

    def down(name):
        return inp.get_keyboard_value(kbd, getattr(carb.input.KeyboardInput, name)) > 0.5

    banner("텔레옵 — 팔/cab 을 움직이며 카메라·depth 를 본다")
    print("  팔:   Q/E boom↓↑   W/S stick+-   A/D bucket-+   U/O cab+-   SPACE 팔정지")
    print("  카메라 위치조정: ↑↓ 전/후   ←→ 좌/우   N/M 상/하    P 한장저장")
    print(f"  R: 녹화 시작/정지 (RealSense 포맷 {args.rec_hz:.0f}fps — color/depth PNG + intrinsics + 자세)")
    print("\n  실시간 카메라 화면 보기:")
    print(f"   1) Stage 트리에서 [{pp}/cab/cam_d435if] 선택 → 프러스텀이 운전실 지붕에 뜬다")
    print("   2) Window > Viewport > Viewport 2 열고 그 카메라 선택 → D435if 실시간 화면")
    print("   3) 이 콘솔에는 픽셀 depth 격자가 갱신된다. cab(U/O)을 돌리면 화면이 함께 돈다.\n")

    rate = np.array([0.008, 0.012, 0.020, 0.010]) / 3.0
    hud_every = max(1, int(I.PHYSICS_HZ / max(1e-6, args.hud_hz)))
    rec_every = max(1, int(I.PHYSICS_HZ / max(1e-6, args.rec_hz)))
    step, snap_i, prev_p, prev_r = 0, 0, False, False
    rec = {"on": False, "dir": None, "idx": 0, "last": 0}

    def rec_start():
        sess = ROOT / "runs" / "rgbd" / datetime.now().strftime("%Y%m%d_%H%M%S")
        (sess / "color").mkdir(parents=True, exist_ok=True)
        (sess / "depth").mkdir(parents=True, exist_ok=True)
        hf, vf = cam.actual_fov_deg()
        intr = RIO.intrinsics_from_fov(I.CAM_RESOLUTION[0], I.CAM_RESOLUTION[1], hf, vf)
        intr["scale_note"] = "sim=SCALE_V1(full). 실기는 1:14.5 — depth 는 각 스케일의 meters"
        (sess / "intrinsics.json").write_text(json.dumps(intr, indent=2), encoding="utf-8")
        rec.update(on=True, dir=sess, idx=0, last=step)
        print(f"\n  ● 녹화 시작 → {sess}")

    def rec_frame(cam_pos, cam_R):
        fr = cam.read()
        i = rec["idx"]; rec["idx"] += 1
        PNG.write_rgb8(rec["dir"] / "color" / f"{i:06d}.png", fr.rgb)
        PNG.write_gray16(rec["dir"] / "depth" / f"{i:06d}.png", RIO.encode_depth_mm(fr.depth))  # 16bit mm
        line = {"idx": i, "t": round(step / I.PHYSICS_HZ, 3),
                "cam_pos": [float(v) for v in cam_pos],
                "cam_fwd": [float(v) for v in cam_R[:, 0]],
                "cam_left": [float(v) for v in cam_R[:, 1]],
                "cam_up": [float(v) for v in cam_R[:, 2]],
                "q": [float(v) for v in arm_tgt],
                "color": f"color/{i:06d}.png", "depth": f"depth/{i:06d}.png"}
        with open(rec["dir"] / "frames.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")

    while simulation_app.is_running():
        # 팔 증분
        if not down("SPACE"):
            d = np.zeros(4)
            d[0] = (down("Q") - down("E")) * rate[0]
            d[1] = (down("W") - down("S")) * rate[1]
            d[2] = (down("D") - down("A")) * rate[2]
            d[3] = (down("U") - down("O")) * rate[3]
            arm_tgt[:] = np.clip(arm_tgt + d, I.JLIM_LO, I.JLIM_HI)
        # 카메라 오프셋 미세조정 (base-local: x 전후, y 좌우, z 상하)
        off[0] += (down("UP") - down("DOWN")) * NUDGE
        off[1] += (down("LEFT") - down("RIGHT")) * NUDGE
        off[2] += (down("N") - down("M")) * NUDGE

        q_full[arm] = arm_tgt
        robot.apply_action(AA(joint_positions=q_full))
        cam_pos, cam_R = place_camera()
        world.step(render=True)

        # 녹화 토글 (R 엣지) + 프레임 저장
        r_now = down("R")
        if r_now and not prev_r:
            if not rec["on"]:
                rec_start()
            else:
                rec["on"] = False
                print(f"\n  ■ 녹화 정지 ({rec['idx']} 프레임) → {rec['dir']}")
        prev_r = r_now
        if rec["on"] and (step - rec["last"]) >= rec_every:
            rec["last"] = step
            try:
                rec_frame(cam_pos, cam_R)
            except Exception as ex:
                print(f"\n  녹화 프레임 실패: {type(ex).__name__}: {ex}")

        # 저장 (P 엣지)
        p_now = down("P")
        if p_now and not prev_p:
            snap_i += 1
            try:
                fr = cam.read()
                out = ROOT / "runs" / "teleop"; out.mkdir(parents=True, exist_ok=True)
                PNG.write_gray16(out / f"depth_{snap_i}.png", RIO.encode_depth_mm(fr.depth))  # 16bit mm(실물규약)
                PNG.write_rgb8(out / f"rgb_{snap_i}.png", fr.rgb)
                dv = fr.depth; v = np.isfinite(dv)                       # 눈으로 볼 8bit viz
                vis = np.zeros(dv.shape, np.uint8)
                if v.any():
                    lo, hi = np.nanpercentile(dv[v], 2), np.nanpercentile(dv[v], 98)
                    vis = np.where(v, 255 * (1 - np.clip((dv - lo) / (hi - lo + 1e-9), 0, 1)),
                                   0).astype(np.uint8)
                PNG.write_gray8(out / f"depth_{snap_i}_viz.png", vis)
                print(f"\n  [저장 #{snap_i}] {out}\\depth_{snap_i}.png(16bit mm) + _viz + rgb")
            except Exception as ex:
                print(f"\n  저장 실패: {type(ex).__name__}: {ex}")
        prev_p = p_now

        # HUD + depth 격자
        step += 1
        if step % hud_every == 0:
            depth = np.asarray(cam.cam.get_depth(), dtype=np.float32)
            depth = np.where((depth >= near) & (depth <= far), depth, np.nan)
            H, W = depth.shape
            cen = depth[H // 2, W // 2]
            cov = 100 * np.isfinite(depth).mean()
            recs = f"  ●REC {rec['idx']}f" if rec["on"] else ""
            print("\n" + "─" * 60)
            print(f"  q boom{arm_tgt[0]:+.2f} stick{arm_tgt[1]:+.2f} bkt{arm_tgt[2]:+.2f} "
                  f"cab{np.degrees(arm_tgt[3]):+5.0f}°   "
                  f"cam off(fwd{off[0]:+.2f} left{off[1]:+.2f} up{off[2]:+.2f}){recs}")
            print(f"  중심픽셀 depth {'--' if not np.isfinite(cen) else f'{cen:.2f} m'}"
                  f"   유효 {cov:.0f}%   유효거리 {near:.1f}~{far:.1f} m")
            print(f"  depth(m) {GCOLS}×{GROWS} 격자 [위→아래, 좌→우]:")
            for line in depth_grid_str(depth):
                print("   " + line)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
