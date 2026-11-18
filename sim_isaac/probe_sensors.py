"""
probe_sensors.py — 관절각(엔코더 대역)과 IMU 를 실제 코드 경로(sim_sensors)로 읽어본다.

IMU 는 `isaacsim.sensors.experimental.physics` 의 IMU/IMUSensor 를 쓴다(6.0.1·6.2.0 동일).
구 경로 `isaacsim.sensors.physics` 는 6.2.0 에서 deprecated 라 쓰지 않는다.
정상이면 정지 상태에서 가속도 크기 ≈ 9.81 m/s², 기울기 ≈ 0° 가 나온다.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\probe_sensors.py
"""

from __future__ import annotations

import argparse
import sys

from isaacsim import SimulationApp                                    # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--settle", type=int, default=600, help="IMU 읽기 전 정착 스텝 (base 는 free)")
args = parser.parse_args()

simulation_app = SimulationApp({"headless": True})

import numpy as np                                                    # noqa: E402

from _bootstrap import (USD_PATH, add_dome_light, banner,            # noqa: E402
                        disable_link_collision, get_stage, load_api,
                        set_arm_drive_gains)

from excavator_core import interface as I                             # noqa: E402
from excavator_core.sensors import imu_gravity_ok, imu_tilt_deg       # noqa: E402
from sim_sensors import ImuSim, read_joints                           # noqa: E402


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
                        I.arm_max_torque(), I.arm_max_velocity())

    imu = None
    try:
        imu = ImuSim(f"{pp}/base_link/imu_sensor")     # world.reset() 전에 생성
        print("\n  IMU 생성 성공 (base_link 부착, isaacsim.sensors.experimental.physics)")
    except Exception as ex:
        print(f"\n  IMU 생성 실패: {type(ex).__name__}: {ex}")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()

    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]

    for _ in range(args.settle):     # 정착 — free base 가 바퀴 위에 가라앉을 때까지
        world.step(render=False)

    # ── 관절 (엔코더 대역) ──────────────────────────────────────────
    banner("관절 읽기 (AS5048A 대역)")
    js = read_joints(robot, arm)
    for n, a, v in zip(I.JOINT_NAMES, js.q, js.qd):
        print(f"  {n:7s} q={a:+.4f} rad   qd={v:+.4f} rad/s")

    # ── IMU 읽기 ────────────────────────────────────────────────────
    banner("IMU 읽기")
    if imu is None:
        print("  IMU 없음 — 생성 실패")
        return 1
    try:
        r = imu.read()
    except Exception as ex:
        print(f"  IMU read() 실패: {type(ex).__name__}: {ex}")
        return 1
    print(f"  lin_accel {np.round(r.lin_accel, 4)}  |a|={np.linalg.norm(r.lin_accel):.3f} m/s^2")
    print(f"  ang_vel   {np.round(r.ang_vel, 4)}")
    print(f"  quat(wxyz){np.round(r.quat, 4)}")
    print(f"  tilt={imu_tilt_deg(r):.2f} deg   gravity_ok={imu_gravity_ok(r)}")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
