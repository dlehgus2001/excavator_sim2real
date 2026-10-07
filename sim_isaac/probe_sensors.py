"""
probe_sensors.py — Isaac Sim 6.0.1 의 IMU 센서 API 를 실측한다.

무엇을 찾나: (1) IMUSensor 클래스가 어느 모듈에 사는지, (2) 생성 인자, (3) 읽었을 때
어떤 키/형식으로 나오는지(accel·ang_vel·quat). 4.5 는 omni.isaac.sensor 였다 — 6.0 은
네임스페이스가 바뀌었을 수 있어 추측 없이 확인한다. 관절각(엔코더 대역)도 함께 읽어본다.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\probe_sensors.py
"""

from __future__ import annotations

import sys

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": True})

import numpy as np                                                    # noqa: E402

from _bootstrap import (USD_PATH, add_dome_light, banner,            # noqa: E402
                        disable_link_collision, get_stage, load_api,
                        set_arm_drive_gains)

from excavator_core import interface as I                             # noqa: E402


def find_imu():
    """IMUSensor 클래스를 버전 무관하게 찾는다."""
    for mod, cls in [("isaacsim.sensors.physics", "IMUSensor"),
                     ("isaacsim.sensors.physics", "ImuSensor"),
                     ("omni.isaac.sensor", "IMUSensor")]:
        try:
            m = __import__(mod, fromlist=[cls])
            return getattr(m, cls), f"{mod}.{cls}"
        except (ImportError, AttributeError):
            continue
    return None, None


def main() -> int:
    banner("센서 프로브 — IMU API + 관절 읽기")

    api = load_api()
    world = api["World"](stage_units_in_meters=1.0,
                         physics_dt=1.0 / I.PHYSICS_HZ, rendering_dt=1.0 / I.PHYSICS_HZ)
    world.scene.add_default_ground_plane()
    add_dome_light(get_stage())

    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)
    disable_link_collision(get_stage(), "base_link")
    set_arm_drive_gains(get_stage(), I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        I.DRIVE_MAX_FORCE, I.DRIVE_MAX_VELOCITY)

    ImuCls, imu_where = find_imu()
    print(f"\n  IMUSensor 클래스: {imu_where}")
    imu = None
    if ImuCls is not None:
        try:
            imu = ImuCls(prim_path=f"{pp}/base_link/imu_sensor", name="imu",
                         frequency=int(I.PHYSICS_HZ),
                         translation=np.array([0.0, 0.0, 0.0]))
            print("  IMU 생성 성공 (base_link 부착)")
        except Exception as ex:
            print(f"  IMU 생성 실패: {type(ex).__name__}: {ex}")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    if imu is not None:
        try:
            imu.initialize()
            print("  IMU initialize() 성공")
        except Exception as ex:
            print(f"  IMU initialize() 실패: {type(ex).__name__}: {ex}")

    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]

    for _ in range(60):     # 정착
        world.step(render=False)

    # ── 관절 (엔코더 대역) ──────────────────────────────────────────
    banner("관절 읽기 (AS5048A 대역)")
    q = np.asarray(robot.get_joint_positions()).ravel()[arm]
    qd = np.asarray(robot.get_joint_velocities()).ravel()[arm]
    for n, a, v in zip(I.JOINT_NAMES, q, qd):
        print(f"  {n:7s} q={a:+.4f} rad   qd={v:+.4f} rad/s")

    # ── IMU 읽기 ────────────────────────────────────────────────────
    banner("IMU 읽기 — get_current_frame() 형식 확인")
    if imu is not None:
        try:
            f = imu.get_current_frame()
            print(f"  프레임 타입: {type(f)}")
            if isinstance(f, dict):
                for k, v in f.items():
                    arr = np.asarray(v).ravel() if hasattr(v, "__len__") else v
                    print(f"    [{k}] = {np.round(arr, 4) if hasattr(arr,'shape') else arr}")
            else:
                print(f"    {f}")
            # 사용 가능한 메서드도 덤프
            print("  IMU 메서드:", [m for m in dir(imu)
                                    if not m.startswith("_") and "get" in m.lower()])
        except Exception as ex:
            print(f"  get_current_frame() 실패: {type(ex).__name__}: {ex}")
            print("  IMU 속성/메서드:", [m for m in dir(imu) if not m.startswith("_")])
    else:
        print("  IMU 없음 — 클래스 못 찾음")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
