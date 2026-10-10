"""
auto_dig.py — **Sim2Real 하네스.** 순수 파이썬 자율 정책(excavator_core.DigCycleAgent)을
Isaac Sim 6.0.1 에 감싸 자율 scoop→dump 사이클을 돌린다.

이 스크립트에는 **판단이 없다.** 하는 일은 껍데기 세 가지뿐이다:
  1) 시뮬 관절(+IMU)을 읽어 센서 계약(SensorFrame)으로 채운다  (sim_sensors)
  2) agent.step(frame) 이 내놓은 관절 명령을 apply_action 으로 내보낸다
  3) 루프를 sim 물리로 닫는다 (매 제어스텝 실제 달성 관절을 다시 읽어 agent 에 준다)
실기(hw_jetson)는 1·2 를 AS5048A·비례밸브로 바꿀 뿐 **agent 는 한 글자도 안 바뀐다.**
그래서 이 스크립트가 도는 것을 보면 = 실기 자동화 파이프라인의 sim 리허설을 본 것이다.

닫힌 루프: 정책이 명령→ 시뮬 드라이브가 실제로 추종→ 그 달성값을 다시 정책이 읽음.
드라이브가 못 따라가면 국면 전이 게이트(버킷 말림·리프트 도달)가 안 열려 여기서 드러난다.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\auto_dig.py                 # 데모 방위 재현 (GUI)
    C:\\isaacsim\\python.bat sim_isaac\\auto_dig.py --pile-az 0 --drop-az 120   # 재타겟
    C:\\isaacsim\\python.bat sim_isaac\\auto_dig.py --headless      # 숫자만
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--pile-az", type=float, default=None,
                    help="파일 방위(도). 생략하면 데모 방위(-46.4°) 재현")
parser.add_argument("--drop-az", type=float, default=None,
                    help="하역지 방위(도). 생략하면 데모 방위(+48°)")
parser.add_argument("--max-steps", type=int, default=120, help="최대 제어 스텝")
parser.add_argument("--no-imu", action="store_true", help="IMU 안 씀(기울기 게이트 끔)")
parser.add_argument("--slow", type=float, default=1.0, help=">1 이면 느리게")
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np                                                    # noqa: E402

from _bootstrap import (ROOT, USD_PATH, add_dome_light, align_base_z,  # noqa: E402
                        banner, get_stage, load_api, pin_base_to_world,
                        set_arm_drive_gains)

from excavator_core import interface as I                             # noqa: E402
from excavator_core import kinematics as K                            # noqa: E402
from excavator_core.agent import DigCycleAgent                        # noqa: E402
from excavator_core.planner import DEMO_DROP_AZ, DEMO_PILE_AZ         # noqa: E402
from excavator_core.sensors import JointState, SensorFrame           # noqa: E402
from sim_sensors import ImuSim, read_joints                          # noqa: E402


def link_world_pose(prim_path):
    from isaacsim.core.prims import SingleXFormPrim
    p = SingleXFormPrim(prim_path=prim_path)
    pos, quat = p.get_world_pose()
    return np.asarray(pos).ravel()[:3], np.asarray(quat).ravel()[:4]


def main() -> int:
    banner("auto_dig — 자율 scoop→dump (Sim2Real 하네스)")
    api = load_api()
    world = api["World"](stage_units_in_meters=1.0,
                         physics_dt=1.0 / I.PHYSICS_HZ,
                         rendering_dt=1.0 / I.PHYSICS_HZ)
    world.scene.add_default_ground_plane()
    add_dome_light(get_stage(), intensity=1800)

    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)
    align_base_z(get_stage(), pp, f"{pp}/base_link", I.BASE_Z_V1)
    pin_base_to_world(get_stage(), f"{pp}/base_link")
    set_arm_drive_gains(get_stage(), I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        I.DRIVE_MAX_FORCE, I.DRIVE_MAX_VELOCITY)

    # IMU 는 reset 전에 생성 (base_link 에 부착 → 기울기 게이트가 sim 에서도 산다)
    imu = None if args.no_imu else ImuSim(f"{pp}/base_link/imu_base")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()

    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]

    base_p, _ = link_world_pose(f"{pp}/base_link")
    geom = K.geom_from_scene(base_p)
    axis = geom.base_xyz[:2] + geom.p_cab[:2]
    print(f"  base_link {np.round(base_p,3)}  geom.base_z={geom.base_z:.3f}")

    # 파일/하역 world 점 (방위 인자 → cab 축 기준 점). 반경은 데모 관입/하역 값.
    pile_az = DEMO_PILE_AZ if args.pile_az is None else np.radians(args.pile_az)
    drop_az = DEMO_DROP_AZ if args.drop_az is None else np.radians(args.drop_az)
    pile = np.array([axis[0] + 2.76 * np.cos(pile_az),
                     axis[1] + 2.76 * np.sin(pile_az), 0.2])
    drop = np.array([axis[0] + 5.0 * np.cos(drop_az),
                     axis[1] + 5.0 * np.sin(drop_az), 0.0])
    agent = DigCycleAgent(pile_xyz=pile, drop_xyz=drop, geom=geom)
    print(f"  파일 방위 {np.degrees(pile_az):+.1f}°   하역 방위 {np.degrees(drop_az):+.1f}°")

    AA = api["ArticulationAction"]
    q_full = np.asarray(robot.get_joint_positions()).ravel().copy()

    # 시작 자세 = 사이클 첫 목표로 순간이동 (구동력 발산 방지)
    q_full[arm] = agent.ref.q_ref[0]
    robot.set_joint_positions(q_full)
    robot.apply_action(AA(joint_positions=q_full))
    for _ in range(30):
        world.step(render=not args.headless)

    repeat = int(round(I.ACTION_REPEAT * max(1.0, args.slow)))
    banner("자율 사이클 시작")
    last_phase, timeline = None, []
    for ctrl in range(args.max_steps):
        # --- 1) 시뮬 → 센서 계약 (읽기) ---
        js: JointState = read_joints(robot, arm, t=ctrl * I.CONTROL_DT)
        frame = SensorFrame(joints=js, imu=(imu.read() if imu else None),
                            t=ctrl * I.CONTROL_DT)
        # --- 2) 정책 (판단은 전부 여기, isaac-free) ---
        q_cmd, info = agent.step(frame, I.CONTROL_DT)
        # --- 3) 명령 → 시뮬 (쓰기), 물리로 루프를 닫는다 ---
        prev = js.q.copy()
        for sub in range(repeat):
            q_full[arm] = prev + (sub + 1) / repeat * (q_cmd - prev)
            robot.apply_action(AA(joint_positions=q_full))
            world.step(render=not args.headless)

        if info.phase != last_phase:
            timeline.append((ctrl, info.phase.value))
            last_phase = info.phase
        if ctrl % 5 == 0 or info.done or info.aborted:
            r, th, z = K.tip_cylindrical(js.q, geom)[0]
            pitch = np.degrees(K.bucket_pitch(js.q[None])[0])
            tl = f" 기울{info.tilt_deg:4.1f}°" if np.isfinite(info.tilt_deg) else ""
            print(f"  step {ctrl:3d} [{info.phase.value:8s}] tip r={r:4.2f} "
                  f"θ={np.degrees(th):+6.1f}° z={z:4.2f} 버킷{pitch:+5.0f}°"
                  f"{tl}  {info.note}")
        if info.done:
            print("  ✅ 사이클 완료"); break
        if info.aborted:
            print("  ⛔ abort (기체 기울기)"); break

    banner("결과")
    print("  국면 전이:", "  ".join(f"{i}:{n}" for i, n in timeline))
    q_end = np.asarray(robot.get_joint_positions()).ravel()[arm]
    r, th, z = K.tip_cylindrical(q_end, geom)[0]
    print(f"  종료 tip  r={r:.2f} θ={np.degrees(th):+.1f}° z={z:.2f}  "
          f"버킷피치 {np.degrees(K.bucket_pitch(q_end[None])[0]):+.1f}°")
    print(f"  완료={agent.done}  중단={agent.aborted}")
    print("\n  눈으로: 접근→관입→끌기→선회→하역 이 사람처럼 이어지는가.")
    print("  숫자로: 국면이 순서대로 전이했는가. 하역 방위가 목표와 맞는가.")

    if not args.headless:
        banner("GUI 유지 — 창을 닫으면 종료")
        while simulation_app.is_running():
            world.step(render=True)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
