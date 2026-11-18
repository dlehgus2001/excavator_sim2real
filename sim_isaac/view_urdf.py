"""
view_urdf.py — 내보낸 URDF 를 Isaac Sim URDF importer 로 가져와 눈으로 본다.

    C:\\isaacsim\\python.bat sim_isaac\\view_urdf.py --model real      # 실기 Fumotec PC-490 (막대 그림)
    C:\\isaacsim\\python.bat sim_isaac\\view_urdf.py --model sim       # 시뮬 굴착기 (메시)

관절을 천천히 사인파로 움직인다(순간이동 — 물리 검증 아님. 중력 끔). 빨간 점 = **core FK 로 계산한 날끝**
(`kinematics.forward`). URDF 의 날끝(bucket_tip)과 겹쳐 따라다니면 URDF 와 core 가 같은 기하다. 2 초마다 둘의 차이를 찍는다.
창을 닫으면 끝난다.

⚠️ 사용자 이름이 한글이면 importer 가 %TEMP% 에 중간 파일을 못 써 실패한다
("No mapping for the Unicode character") → 이 스크립트가 TEMP 를 영문 경로(--tmp)로 바꾼다.
가져온 USD 는 --tmp 아래에 남는다(다시 열어 볼 수 있다. Physics variant 는 physx 로).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--model", choices=("real", "sim"), default="real")
parser.add_argument("--speed", type=float, default=1.0, help="움직임 속도 배율")
parser.add_argument("--still", action="store_true", help="움직이지 않고 기본 자세로 둔다")
parser.add_argument("--physics", action="store_true",
                    help="중력 + 관절 위치 드라이브로 실제로 움직인다(예전 시뮬처럼: 관절 한계·토크·속도 한계·드라이브 게인·"
                         "충돌). 없으면 순간이동(운동학만)")
parser.add_argument("--tmp", default=None, help="영문 임시·출력 폴더 (기본 C:\\Users\\Public\\excavator_urdf_view)")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--seconds", type=float, default=0.0, help=">0 이면 이 시간 뒤 끝낸다(점검용)")
args = parser.parse_args()

from _bootstrap import default_urdf_tmp, use_ascii_tempdir  # noqa: E402

tmp = use_ascii_tempdir(args.tmp or default_urdf_tmp())

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402

from _bootstrap import ROOT, _try, add_dome_light, import_urdf_stage, load_api  # noqa: E402
from excavator_core import interface as I, kinematics as K  # noqa: E402


def physics_params(model):
    """(강성, 감쇠, 토크 [4], 속도 [4], 한계 dict) — 예전 시뮬 값 / 실기는 그 축척 (interface)."""
    if model == "real":
        return (I.REAL_DRIVE_STIFFNESS, I.REAL_DRIVE_DAMPING,
                np.array([I.REAL_JOINT_MAX_TORQUE[n] for n in I.JOINT_NAMES]),
                np.array([I.REAL_JOINT_MAX_VELOCITY[n] for n in I.JOINT_NAMES]), I.REAL_JOINT_LIMITS)
    return I.DRIVE_STIFFNESS, I.DRIVE_DAMPING, I.arm_max_torque(), I.arm_max_velocity(), I.JOINT_LIMITS


def main() -> int:
    if args.model == "real":
        urdf = ROOT / "assets/urdf_real/excavator_real.urdf"
        geom = K.geom_real()
        q0 = np.array([-0.75, 1.6, 0.9, 0.0])           # 붐 43° 올림 · 암 92° 접음 · 버킷 52° 말기 (날끝 지면 위 4~37 cm)
        amp = np.array([0.20, 0.30, 0.50, 1.0])
        eye, target = np.array([0.55, -1.25, 0.6]), np.array([0.25, 0.0, 0.18])
    else:
        urdf = ROOT / "assets/urdf/excavator.urdf"
        geom = K.geom_from_scene((0.0, 0.0, I.BASE_Z_ON_WHEELS))
        q0 = np.array([-0.45, -0.15, 1.0, 0.0])         # 관절 한계 안, 날끝이 대체로 지면 위
        amp = np.array([0.24, 0.35, 0.70, 1.0])
        eye, target = np.array([-4.0, -11.0, 5.0]), np.array([4.0, 0.0, 1.5])
    if not urdf.exists():
        print(f"URDF 없음: {urdf}  (tools/export_real_urdf.py · sim_isaac/export_urdf.py)")
        return 1
    # URDF 폴더(메시 포함)를 영문 경로로 복사해 가져온다(메시 경로가 한글이어도 importer 가 실패할 수 있다)
    stage, usd = import_urdf_stage(app, urdf, tmp, args.model, fix_base=True, self_collision=args.model == "real")
    print(f"  가져온 USD: {usd}")
    root = stage.GetDefaultPrim()
    if args.model == "sim":                                          # 바퀴가 지면에 닿게
        from pxr import UsdGeom, Gf
        UsdGeom.XformCommonAPI(root).SetTranslate(Gf.Vec3d(0, 0, I.BASE_Z_ON_WHEELS))
    from pxr import Usd, UsdPhysics
    art = next(p for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    tip = next((p for p in stage.Traverse() if p.GetName() == "bucket_tip"), None)
    if args.physics:
        from _bootstrap import set_arm_drive_gains, set_arm_joint_limits
        kp, kd, tau_max, vel_max, limits = physics_params(args.model)
        nj = set_arm_drive_gains(stage, kp, kd, tau_max, vel_max, joint_limits=False)
        set_arm_joint_limits(stage, limits)                         # cab 은 ±10 바퀴 (±inf 면 PhysX 가 위치를 감는다)
        print(f"  드라이브: 강성 {kp:.4g} · 감쇠 {kd:.4g} · 토크 {np.round(tau_max, 3)} · 속도 {vel_max} ({nj} 관절)")
        lo = np.array([limits[n][0] for n in I.JOINT_NAMES]); hi = np.array([limits[n][1] for n in I.JOINT_NAMES])
        if np.any(q0 - amp < lo) or np.any(q0 + amp > hi):
            print("  ⚠️ 움직임 범위가 관절 한계를 넘는다 — 한계에서 멈춘다")

    api = load_api(verbose=False)
    world = api["World"](stage_units_in_meters=1.0, physics_dt=1 / 60, rendering_dt=1 / 60)
    if not args.physics:
        world.get_physics_context().set_gravity(0.0)
    world.scene.add_default_ground_plane()
    add_dome_light(stage, intensity=2000.0, verbose=False)
    robot = world.scene.add(api["Articulation"](prim_path=str(art.GetPath()), name="excavator"))
    world.reset()
    names = list(robot.dof_names)
    arm = [names.index(f"{n}_joint") for n in I.JOINT_NAMES]
    print(f"  DOF {names}")
    if not args.headless:
        sc, _ = _try([("isaacsim.core.utils.viewports", "set_camera_view")])
        sc(eye=eye, target=target)
    draw = None
    try:
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("isaacsim.util.debug_draw")
        from isaacsim.util.debug_draw import _debug_draw
        draw = _debug_draw.acquire_debug_draw_interface()
    except Exception as ex:
        print(f"  점 표시 실패(무시): {type(ex).__name__}: {ex}")
    XForm, _ = _try([("isaacsim.core.prims", "SingleXFormPrim"), ("isaacsim.core.prims", "XFormPrim")])
    tip_prim = XForm(prim_path=str(tip.GetPath())) if tip is not None else None
    cylinders = read_links = None
    if args.model == "real":                                      # 유압 실린더 그림 (보기용)
        from real_visuals import HydCylinders, link_poses_from_view, polish_materials
        read_links, cylinders = link_poses_from_view(robot), HydCylinders(stage)
        polish_materials(stage)

    full = np.zeros(len(names))
    t, last, worst = 0.0, -1e9, 0.0
    w = np.array([0.31, 0.43, 0.57, 0.19]) * args.speed           # 관절마다 다른 주기
    track, frac = np.zeros(4), np.zeros(4)
    if args.physics:                                              # 시작 자세로 놓고 목표도 같게 (구동력 발산 방지)
        full[arm] = q0
        robot.set_joint_positions(full)
        robot.apply_action(api["ArticulationAction"](joint_positions=full.copy()))
        for _ in range(60):
            world.step(render=not args.headless)
    while app.is_running() and (args.seconds <= 0 or t < args.seconds):
        q = q0 if args.still else q0 + amp * np.sin(w * t)
        full[arm] = q
        if args.physics:
            robot.apply_action(api["ArticulationAction"](joint_positions=full.copy()))
            world.step(render=True)
            qa = np.asarray(robot.get_joint_positions()).ravel()[arm]
            eff = np.abs(np.asarray(robot.get_measured_joint_efforts()).ravel()[arm])
            track = np.maximum(track, np.abs(qa - q))
            frac = np.maximum(frac, eff / tau_max)
            q = qa                                                # 날끝 대조는 실제 관절각으로
        else:
            robot.set_joint_positions(full)
            robot.set_joint_velocities(np.zeros_like(full))
            world.step(render=True)
        fk = K.forward(q, geom)[0]
        if cylinders is not None:
            cylinders.update(read_links())
        if draw is not None:
            draw.clear_points()
            draw.draw_points([tuple(fk)], [(1.0, 0.0, 0.0, 1.0)], [14 if args.model == "real" else 20])
        if tip_prim is not None:
            p = np.asarray(tip_prim.get_world_pose()[0], float)
            worst = max(worst, float(np.linalg.norm(p - fk)))
            if t - last >= 2.0:
                print(f"  t {t:5.1f} s  q {np.round(q, 2)}  날끝 URDF {np.round(p, 3)}  core FK {np.round(fk, 3)}  "
                      f"차이 {np.linalg.norm(p - fk) * 1000:.2f} mm", flush=True)
                last = t
        t += 1 / 60
    print(f"  최대 차이 (URDF bucket_tip − core FK): {worst * 1000:.2f} mm")
    if args.physics:
        print(f"  추종 오차 최대 (rad, boom·stick·bucket·cab): {np.round(track, 4)}")
        print(f"  관절 토크 최대 / 한계: {np.round(frac, 2)}")
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
