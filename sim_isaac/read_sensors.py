"""
read_sensors.py — 관절 엔코더 + IMU 를 계약으로 읽어 **데이터 수집이 되는지 검증**한다.

sim_sensors(리더 층)로 Isaac 센서를 excavator_core 계약(JointState, ImuReading)으로
읽는다. 정해진 동작(정지→전진→선회)을 주고 센서가 물리적으로 맞게 반응하는지 본다:
  - 정지: 가속도 크기 ~9.81(중력), 각속도 ~0, 기울기 ~0
  - 전진: 관절/가속도 변화
  - 선회: 각속도 z 가 튄다 (기체가 도니까)
수집 스트림은 --log 로 npz 저장 → 실물에서도 같은 형식으로 쌓으면 된다.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\read_sensors.py --headless --log runs\\sensors.npz
    C:\\isaacsim\\python.bat sim_isaac\\read_sensors.py                 # GUI 로 라이브 관찰
"""

from __future__ import annotations

import argparse
import pathlib
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--log", type=str, default=None, help="센서 스트림 npz 저장 경로")
parser.add_argument("--friction", type=float, default=1.2)
parser.add_argument("--light", type=float, default=1500.0)
parser.add_argument("--spin", type=float, default=4.0)
parser.add_argument("--turn-spin", type=float, default=10.0)
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np                                                    # noqa: E402

from _bootstrap import (ROOT, USD_PATH, add_dome_light, banner,       # noqa: E402
                        disable_link_collision, get_stage, load_api,
                        set_arm_drive_gains, set_link_friction,
                        set_wheel_drive_gains)

from excavator_core import interface as I                             # noqa: E402
from excavator_core import sensors as S                               # noqa: E402
from sim_sensors import ImuSim, read_joints                           # noqa: E402

TRAVEL_POSE = np.array([0.30, 0.70, 2.00, 0.00])
LEFT = ("wheel_bl_joint", "wheel_fl_joint")
RIGHT = ("wheel_br_joint", "wheel_fr_joint")


def main() -> int:
    banner("센서 검증 — 관절 엔코더 + IMU → 계약")

    api = load_api()
    world = api["World"](stage_units_in_meters=1.0,
                         physics_dt=1.0 / I.PHYSICS_HZ, rendering_dt=1.0 / I.PHYSICS_HZ)
    try:
        world.scene.add_default_ground_plane(static_friction=args.friction,
                                             dynamic_friction=args.friction * 0.8,
                                             restitution=0.0)
    except TypeError:
        world.scene.add_default_ground_plane()
    add_dome_light(get_stage(), intensity=args.light)

    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)
    disable_link_collision(get_stage(), "base_link")
    set_link_friction(get_stage(), ["wheel_bl", "wheel_br", "wheel_fl", "wheel_fr"],
                      args.friction, args.friction * 0.8)
    set_arm_drive_gains(get_stage(), I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        I.DRIVE_MAX_FORCE, I.DRIVE_MAX_VELOCITY)
    set_wheel_drive_gains(get_stage(), 1e4, 2e5,
                          max_velocity=(args.spin + args.turn_spin) * 1.5)

    # IMU 는 reset 전에 base_link 에 생성
    imu = None
    try:
        imu = ImuSim(f"{pp}/base_link/imu", translation=(0.0, 0.0, 0.0))
        print("  IMU 생성: base_link 에 부착")
    except Exception as ex:
        print(f"  IMU 생성 실패 ({type(ex).__name__}: {ex}) — 관절만 읽는다")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()

    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    li = [names.index(n) for n in LEFT]
    ri = [names.index(n) for n in RIGHT]

    q_base = np.asarray(robot.get_joint_positions()).ravel().copy()
    q_base[arm] = TRAVEL_POSE
    robot.set_joint_positions(q_base)
    AA = api["ArticulationAction"]

    def command(throttle, steer):
        vel = np.zeros(len(names))
        fwd, turn = throttle * args.spin, steer * args.turn_spin
        for i in li:
            vel[i] = fwd + turn
        for i in ri:
            vel[i] = fwd - turn
        robot.apply_action(AA(joint_positions=q_base, joint_velocities=vel))

    for _ in range(90):        # 안정화
        command(0, 0)
        world.step(render=not args.headless)

    log = {k: [] for k in ("t", "q", "qd", "accel", "ang_vel", "quat")}
    hz = I.PHYSICS_HZ
    tsim = [0.0]

    def run_phase(name, throttle, steer, secs, expect):
        acc_mag, angz, tilt = [], [], []
        for _ in range(int(secs * hz)):
            command(throttle, steer)
            world.step(render=not args.headless)
            tsim[0] += 1.0 / hz
            js = read_joints(robot, arm, tsim[0])
            log["t"].append(tsim[0]); log["q"].append(js.q); log["qd"].append(js.qd)
            if imu is not None:
                im = imu.read(tsim[0])
                log["accel"].append(im.lin_accel); log["ang_vel"].append(im.ang_vel)
                log["quat"].append(im.quat)
                acc_mag.append(float(np.linalg.norm(im.lin_accel)))
                angz.append(abs(float(im.ang_vel[2])))
                tilt.append(S.imu_tilt_deg(im))
        if imu is not None:
            print(f"  [{name:6s}] |accel|~{np.mean(acc_mag):5.2f} m/s²  "
                  f"|ang_vel_z|~{np.mean(angz):.3f} rad/s  기울기~{np.mean(tilt):.1f}°"
                  f"   기대: {expect}")

    banner("센서 스트림 (정지 → 전진 → 선회)")
    run_phase("정지", 0, 0, 1.0, "중력 9.81, 각속도~0")
    run_phase("전진", +1, 0, 2.0, "관절/가속 변화")
    run_phase("선회", 0, +1, 2.0, "각속도 z 튄다")

    # ── 검증 판정 ───────────────────────────────────────────────────
    banner("데이터 수집 판정")
    q_all = np.array(log["q"])
    within = np.all((q_all >= I.JLIM_LO - 1e-3) & (q_all <= I.JLIM_HI + 1e-3))
    print(f"  관절: {len(q_all)} 프레임 수집, 전부 한계 내 = {bool(within)}")
    if imu is not None and log["accel"]:
        acc = np.array(log["accel"]); angv = np.array(log["ang_vel"])
        still = acc[:int(1.0 * hz)]
        turn = angv[-int(2.0 * hz):]
        g_ok = abs(np.linalg.norm(still, axis=1).mean() - S.GRAVITY) < 1.5
        turn_ok = np.abs(turn[:, 2]).mean() > 0.02
        print(f"  IMU 정지 중력: {np.linalg.norm(still,axis=1).mean():.2f} m/s² "
              f"(≈9.81 ⇒ {g_ok})")
        print(f"  IMU 선회 각속도z: {np.abs(turn[:,2]).mean():.3f} rad/s (>0 ⇒ {turn_ok})")
        print(f"\n  => 센서 계약이 물리와 일치하게 채워진다: "
              f"{'OK' if (within and g_ok and turn_ok) else '재확인 필요'}")

    if args.log:
        out = ROOT / args.log
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **{k: np.array(v) for k, v in log.items()})
        print(f"\n  센서 스트림 저장: {out}  (키: {list(log.keys())})")

    if not args.headless:
        banner("GUI 유지 — 창 닫으면 종료")
        while simulation_app.is_running():
            command(0, 0)
            world.step(render=True)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
