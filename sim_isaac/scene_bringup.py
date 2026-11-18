"""
scene_bringup.py — brick 더미 + excavator + 센서(관절 엔코더·IMU·RGB-D)를 한 번에
불러오는 통합 scene 셋업 + 로드 점검. Isaac Sim 6.0.1 에서 검증된 조각(_bootstrap,
sim_sensors)을 그대로 조립한다.

목적: 공동연구자가 "굴착기·더미·센서가 제대로 불러와지는가"를 한 번에 확인. 실행하면
세 센서를 전부 읽어 아래처럼 보고하고, 모두 성공하면 '✅ 센서 로드 확인' 을 출력한다.
GUI 로 돌리면 화면으로도 본다.

Isaac Sim 6.1.0 관련(2026-09-10 GA):
  6.0→6.1 은 마이너 업이라 우리가 쓰는 API(World·add_reference·SingleArticulation·
  ArticulationAction·Camera·USD 직독)는 거의 그대로다. 6.1 변경점(로봇 에셋 경로
  Robots_Multiphysics, SimulationApp 스레드 32→16, EffortSensor/Newton)은 우리 코드와
  무관하다(우리 USD 는 로컬 자체완결, EffortSensor/Newton 미사용).
  ⚠️ 유일하게 흔들릴 수 있는 지점은 IMU 의 'experimental' 네임스페이스
  (isaacsim.sensors.experimental.physics). 아래는 센서마다 try/except 로 감싸, 한 센서가
  6.1 에서 경로가 바뀌어도 나머지는 정상 보고되고 어디를 고칠지 집어준다.
  IMU 가 실패하면 `C:\\isaacsim\\python.bat sim_isaac\\probe_sensors.py` 로 새 경로를 찾는다.

  ⚠️ LiDAR 는 이 저장소(v2)에 센서 파이프라인이 없다(관절·IMU·RGB-D 만). v1(Isaac 4.5)의
  3D LiDAR 결과와 실기의 2D RPLIDAR(측위·안전용)는 별개다. LiDAR 센서가 필요하면 별도 작업.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\scene_bringup.py              # GUI (눈으로 확인)
    C:\\isaacsim\\python.bat sim_isaac\\scene_bringup.py --headless   # 무헤드(센서 판독만)
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true", help="무헤드(센서 판독만)")
parser.add_argument("--n", type=int, default=80, help="brick 개수(가벼우면 낮춤)")
parser.add_argument("--pile-x", type=float, default=4.0, help="더미 중심 X(m)")
parser.add_argument("--pile-y", type=float, default=-3.0, help="더미 중심 Y(m)")
parser.add_argument("--brick", type=float, default=0.45, help="brick 대표 최장변(m)")
parser.add_argument("--settle", type=int, default=120, help="안정화 스텝")
parser.add_argument("--light", type=float, default=2000.0, help="돔 라이트 세기")
parser.add_argument("--view-steps", type=int, default=1200,
                    help="GUI 로 볼 때 보고 후 유지할 스텝 수")
args = parser.parse_args()

from isaacsim import SimulationApp                                     # noqa: E402

simulation_app = SimulationApp({"headless": bool(args.headless)})

import numpy as np                                                     # noqa: E402

from _bootstrap import (USD_PATH, add_dome_light, align_base_z, banner,  # noqa: E402
                        apply_machine_mass, get_stage, load_api, pin_base_to_world,
                        set_arm_drive_gains)

from excavator_core import interface as I                              # noqa: E402
from excavator_core import kinematics as K                            # noqa: E402
from excavator_core.sensors import imu_gravity_ok, imu_tilt_deg       # noqa: E402
from sim_sensors import D435ifSim, ImuSim, read_joints                # noqa: E402


# ── brick 더미(직육면체) — collect_boulder_demo 와 같은 물리 속성, 간소판 ──────────
BRICK_FACTOR = (1.00, 0.56, 0.38)   # 최장변 대비 (L, W, H) 비율


def make_heap_positions(n, cx, cy, brick, seed=42, spread=1.1):
    """더미처럼 뭉친 HCP 비슷한 힙 위치 (바닥에 흩어지지 않게, 넓고 봉긋하게).
    바닥 반경을 개수에 맞춰 잡아 '탑'이 아니라 '더미'가 되게 한다."""
    rng = np.random.default_rng(seed)
    r0 = spread * brick * np.sqrt(max(1, n)) * 0.42       # 개수에 비례한 바닥 반경
    pos, layer, placed = [], 0, 0
    while placed < n and layer < 40:
        r = max(brick, r0 * (1.0 - layer * 0.14))         # 위로 갈수록 좁아짐(봉긋)
        ring = max(1, int(2.0 * np.pi * r / (brick * 0.95)))
        for k in range(ring):
            if placed >= n:
                break
            ang = 2.0 * np.pi * k / ring + rng.uniform(-0.12, 0.12)
            rr = r * np.sqrt(rng.uniform(0.0, 1.0))
            x = cx + rr * np.cos(ang)
            y = cy + rr * np.sin(ang)
            z = 0.10 + layer * brick * 0.78 + brick * 0.5
            pos.append((x, y, z))
            placed += 1
        layer += 1
    return np.array(pos[:n], dtype=float)


def spawn_bricks(stage, positions, brick, seed=7):
    """UsdGeom.Cube + 비균일 스케일 + 물리(강체·콜라이더·질량·PhysX 안정화)."""
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema
    rng = np.random.default_rng(seed)
    grp = "/World/Bricks"
    UsdGeom.Scope.Define(stage, grp)
    paths = []
    for i, p in enumerate(positions):
        path = f"{grp}/b{i:03d}"
        paths.append(path)
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)                           # 단위 큐브(±0.5) → 스케일=실치수
        L = brick * float(rng.uniform(0.82, 1.08))         # 약간의 크기 변동
        dim = (L * BRICK_FACTOR[0], L * BRICK_FACTOR[1], L * BRICK_FACTOR[2])
        xf = UsdGeom.Xformable(cube)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
        yaw = float(rng.uniform(0, 2 * np.pi))
        xf.AddRotateZOp().Set(np.degrees(yaw))
        xf.AddScaleOp().Set(Gf.Vec3f(*dim))
        t = float(rng.uniform(0, 1))                        # 색: 작을수록 갈색, 클수록 회색
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.42 + 0.18 * t, 0.30 + 0.22 * t, 0.22 + 0.26 * t)])
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(3.0)
        px = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        px.CreateMaxDepenetrationVelocityAttr(1.0)
        px.CreateLinearDampingAttr(0.05)
        px.CreateAngularDampingAttr(1.5)
        px.CreateSleepThresholdAttr(0.01)
        px.CreateStabilizationThresholdAttr(0.01)
        px.CreateSolverPositionIterationCountAttr(12)
        px.CreateSolverVelocityIterationCountAttr(2)
    return paths


def look_at_world(cam_pos, target, world_up=(0.0, 0.0, 1.0)):
    """카메라가 target 을 보게 하는 quat(wxyz). Isaac 'world' 축: +X 광축, +Z 위.
    (capture_camera.py 의 검증된 헬퍼와 동일)"""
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


def main() -> int:
    banner(f"scene_bringup — excavator + brick더미({args.n}) + 센서(관절·IMU·RGB-D)")

    api = load_api()
    world = api["World"](stage_units_in_meters=1.0,
                         physics_dt=1.0 / I.PHYSICS_HZ, rendering_dt=1.0 / I.PHYSICS_HZ)
    world.scene.add_default_ground_plane()
    try:
        world.get_physics_context().set_gravity(-abs(I.G_ACCEL))
    except Exception:
        pass
    stage = get_stage()
    add_dome_light(stage, intensity=args.light)

    # --- 굴착기 ---
    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)
    align_base_z(stage, pp, f"{pp}/base_link", I.BASE_Z_V1)
    apply_machine_mass(stage, pp)
    pin_base_to_world(stage, f"{pp}/base_link")
    set_arm_drive_gains(stage, I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        I.arm_max_torque(), I.arm_max_velocity())

    base = np.array([0.0, 0.0, I.BASE_Z_V1])
    pile_center = np.array([args.pile_x, args.pile_y, 0.3])

    # --- brick 더미 ---
    pos = make_heap_positions(args.n, args.pile_x, args.pile_y, args.brick)
    spawn_bricks(stage, pos, args.brick)
    print(f"  brick 더미: {len(pos)}개  중심=({args.pile_x},{args.pile_y})  최장변≈{args.brick}m")

    # --- 센서 생성 (reset 전에 프림을 씬에 박는다) ---
    sensors_built = {}
    # IMU (실기: 버킷). 버킷 경로가 다르면 base_link 로 폴백 — bring-up 이 안 죽게.
    imu = None
    for mount in (f"{pp}/bucket/imu_bringup", f"{pp}/base_link/imu_bringup"):
        try:
            imu = ImuSim(mount, translation=(0.0, 0.0, 0.0))
            sensors_built["IMU"] = mount
            break
        except Exception as e:
            print(f"  IMU 생성 실패@{mount}: {type(e).__name__}: {e}")
    # RGB-D (D435if): cab_top 후보에 달아 더미를 조준
    cam = None
    try:
        cam_pos = base + np.array(I.CAM_MOUNT_CANDIDATES["cab_top"])
        cam = D435ifSim(f"/World/sensors/d435if", position=cam_pos,
                        orientation=look_at_world(cam_pos, pile_center))
        sensors_built["RGB-D"] = "cab_top"
    except Exception as e:
        print(f"  RGB-D 생성 실패: {type(e).__name__}: {e}")

    # --- Articulation + reset ---
    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    if cam is not None:
        try:
            cam.initialize()
        except Exception as e:
            print(f"  RGB-D initialize 실패: {type(e).__name__}: {e}"); cam = None

    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]

    # 안정화 + 렌더 프레임 채우기. headless 여도 카메라가 있으면 렌더해야 프레임이 찬다
    # (render=False 면 annotator 가 빈 배열을 돌려준다).
    for _ in range(max(1, args.settle)):
        world.step(render=(cam is not None) or not args.headless)

    # ── 센서 판독 ─────────────────────────────────────────────────────────
    banner("센서 로드 확인")
    ok = {"관절": False, "IMU": False, "RGB-D": False}

    # 관절 엔코더
    try:
        js = read_joints(robot, arm)
        print(f"  [관절 엔코더] q(rad)={np.round(js.q, 3)}  "
              f"|qd|max={np.max(np.abs(js.qd)):.3f}  (순서 {I.JOINT_NAMES})")
        ok["관절"] = True
    except Exception as e:
        print(f"  [관절 엔코더] 실패: {type(e).__name__}: {e}")

    # IMU
    if imu is not None:
        try:
            im = imu.read()
            print(f"  [IMU] |accel|={np.linalg.norm(im.lin_accel):.2f} m/s² "
                  f"({'중력 OK' if imu_gravity_ok(im) else '중력 벗어남'})  "
                  f"gyro={np.round(im.ang_vel, 3)}  기울기={imu_tilt_deg(im):.1f}°  "
                  f"@{sensors_built.get('IMU')}")
            ok["IMU"] = True
        except Exception as e:
            print(f"  [IMU] read 실패: {type(e).__name__}: {e}")
            print("       → 6.1 에서 네임스페이스가 바뀌었을 수 있다. probe_sensors.py 로 경로 확인.")

    # RGB-D
    if cam is not None:
        try:
            fr = cam.read()
            cov = fr.coverage() * 100.0
            hf, vf = cam.actual_fov_deg()
            print(f"  [RGB-D] rgb={fr.rgb.shape} depth={fr.depth.shape} "
                  f"FOV≈{hf:.0f}°×{vf:.0f}°  유효커버리지={cov:.0f}%")
            # 읽기만 된 게 아니라 실제 depth 가 찍혀야 성공이다 (빈 프레임은 실패)
            ok["RGB-D"] = fr.depth.size > 0 and cov > 0.0
            if not ok["RGB-D"]:
                print("       → 빈 프레임. 렌더 스텝이 돌았는지, 카메라가 더미를 향하는지 확인.")
        except Exception as e:
            print(f"  [RGB-D] read 실패: {type(e).__name__}: {e}")

    print()
    if all(ok.values()):
        print("  ✅ 센서 로드 확인 — 관절·IMU·RGB-D 모두 로드·판독 성공")
    else:
        bad = [k for k, v in ok.items() if not v]
        print(f"  ⚠️ 일부 센서 미확인: {bad} — 위 로그의 실패 원인 참고 (나머지는 정상)")

    # GUI 면 잠시 유지해 눈으로 본다
    if not args.headless:
        print(f"\n  GUI 유지 {args.view_steps} 스텝 (창을 닫거나 Ctrl+C 로 종료)")
        for _ in range(args.view_steps):
            if not simulation_app.is_running():
                break
            world.step(render=True)

    simulation_app.close()
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
