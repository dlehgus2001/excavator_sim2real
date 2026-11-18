"""
view_demo.py — ep_0044 를 Isaac Sim 6.0.1 에서 눈으로 본다.

10Hz 데모를 60Hz 물리에 lerp 로 이어 붙여 재생하고, 매 제어 스텝마다
**시뮬이 실제로 도달한 관절/tip** 과 **우리 FK 예측** 을 비교한다.

두 가지를 동시에 본다.
  1) 눈으로 — 팔이 사람처럼 움직이는가. 물리가 이상하지 않은가.
  2) 숫자로 — 관절 추종오차, 그리고 FK 가 시뮬 프림과 일치하는가.

주의: base 높이는 **씬 배치값**이라 실행 시 프림에서 읽어 geometry 를 만든다.
      (USD 기본 0.702 m vs v1 데모 씬 1.435 m — 하드코딩하면 0.73 m 어긋난다.)

실행:
    C:\\isaacsim\\python.bat sim_isaac\\view_demo.py
    C:\\isaacsim\\python.bat sim_isaac\\view_demo.py --loops 3 --slow 2
    C:\\isaacsim\\python.bat sim_isaac\\view_demo.py --headless
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--loops", type=int, default=1, help="데모 반복 횟수")
parser.add_argument("--slow", type=float, default=1.0, help=">1 이면 느리게 재생")
parser.add_argument("--raw-gains", action="store_true",
                    help="USD 원본 게인 그대로(주저앉는 걸 보고 싶을 때)")
parser.add_argument("--base-z", type=float, default=None,
                    help="base_link 목표 높이 (기본: v1 데모 씬 1.435). "
                         "0 이면 USD 배치 그대로 둔다")
parser.add_argument("--free-base", action="store_true",
                    help="base 를 고정하지 않는다 (뜬 채로 낙하하는 걸 보고 싶을 때)")
parser.add_argument("--stiffness", type=float, default=None,
                    help="드라이브 강성 (rad 기준). 기본 interface.DRIVE_STIFFNESS")
parser.add_argument("--damping", type=float, default=None,
                    help="드라이브 감쇠 (rad 기준). 생략하면 강성비의 sqrt 로 스케일")
parser.add_argument("--light", type=float, default=2000.0, help="돔 라이트 세기")
parser.add_argument("--mass-model", default=None, help="질량 모델 spec | usd (기본 interface.MASS_MODEL)")
parser.add_argument("--actuator", default="replay", choices=("spec", "replay"),
                    help="작동기 모델 (interface.ACTUATOR_MODELS). 기본 replay = 네 관절 200 kN·m·5 rad/s — 이 스크립트는 "
                         "운동학(FK ↔ 시뮬) 대조용이라 예전 기준선과 같은 드라이브로 재생한다. spec = 관절별 실기 수준 한계")
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np                                                    # noqa: E402

from _bootstrap import (ROOT, USD_PATH, _try, add_dome_light,        # noqa: E402
                        align_base_z, banner, get_stage, load_api,
                        apply_machine_mass, pin_base_to_world, set_arm_drive_gains)

from excavator_core import interface as I                             # noqa: E402
from excavator_core import kinematics as K                            # noqa: E402


def link_world_pose(prim_path):
    for mod, cls in [("isaacsim.core.prims", "SingleXFormPrim"),
                     ("isaacsim.core.prims", "XFormPrim"),
                     ("omni.isaac.core.prims", "XFormPrim")]:
        try:
            m = __import__(mod, fromlist=[cls])
            p = getattr(m, cls)(prim_path=prim_path)
            pos, quat = p.get_world_pose()
            return np.asarray(pos).ravel()[:3], np.asarray(quat).ravel()[:4]
        except Exception:
            continue
    return None, None


def main() -> int:
    npz = ROOT / "demos" / f"{I.REFERENCE_DEMO}.npz"
    if not npz.exists():
        print(f"데모 없음: {npz}")
        return 1
    acts = np.load(npz)["acts"].astype(np.float64)      # (T,4) [boom,stick,bucket,cab]
    steps = len(acts)
    banner(f"{I.REFERENCE_DEMO} 재생 — {steps} step @ {I.CONTROL_HZ:.0f}Hz")

    api = load_api()
    world = api["World"](stage_units_in_meters=1.0,
                         physics_dt=1.0 / I.PHYSICS_HZ,
                         rendering_dt=1.0 / I.PHYSICS_HZ)
    world.scene.add_default_ground_plane()
    add_dome_light(get_stage(), intensity=args.light)   # 없으면 GUI 에서 기체가 거의 안 보인다

    prim_path = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=prim_path)

    # 재생 씬을 데모 수집 씬과 같은 높이로 맞춘다 (reset 전, USD 단계에서).
    base_z_target = I.BASE_Z_V1 if args.base_z is None else args.base_z
    if base_z_target:
        align_base_z(get_stage(), prim_path, f"{prim_path}/base_link", base_z_target)
    else:
        print("  base 높이 조정 안 함 — USD 배치 그대로")

    # 올려 놓은 base 를 붙잡아 둔다. 안 하면 낙하해 FK 비교가 무의미해진다.
    apply_machine_mass(get_stage(), prim_path, model=args.mass_model)
    if not args.free_base:
        pin_base_to_world(get_stage(), f"{prim_path}/base_link")
    else:
        print("  base 고정 안 함 — 낙하할 것이다")

    # 드라이브 게인은 reset 전에 USD 에 써 넣는다.
    if not args.raw_gains:
        kp = I.DRIVE_STIFFNESS if args.stiffness is None else args.stiffness
        kd = (I.DRIVE_DAMPING * np.sqrt(kp / I.DRIVE_STIFFNESS)
              if args.damping is None else args.damping)
        set_arm_drive_gains(get_stage(), kp, kd,
                            I.arm_max_torque(args.actuator), I.arm_max_velocity(args.actuator))
    else:
        print("  USD 원본 게인 사용 (stiffness 625) — 팔이 주저앉을 것이다")

    robot = world.scene.add(api["Articulation"](prim_path=prim_path, name="excavator"))
    world.reset()

    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    print(f"  ARM_DOF_INDEX = {arm}")

    # 씬의 실제 base 위치로 기하 구성
    base_p, _ = link_world_pose(f"{prim_path}/base_link")
    if base_p is None:
        base_p = np.array([0.0, 0.0, I.BASE_Z_USD_DEFAULT])
        print("  base_link 프림 조회 실패 — USD 기본값 사용")
    geom = K.geom_from_scene(base_p)
    print(f"  base_link 월드 위치 {np.round(base_p, 4)}  -> geom.base_z={geom.base_z:.4f}")

    if not args.headless:
        # 뷰 카메라: 기체 왼쪽 뒤 위에서 팔 작업영역(전방 ~5 m)을 본다
        try:
            sc, _ = _try([("isaacsim.core.utils.viewports", "set_camera_view"),
                          ("omni.isaac.core.utils.viewports", "set_camera_view")])
            sc(eye=base_p + np.array([-6.0, -11.0, 7.0]),
               target=base_p + np.array([4.0, 0.0, 0.5]))
        except Exception as ex:
            print(f"  뷰 카메라 설정 실패(무시): {type(ex).__name__}: {ex}")

    repeat = int(round(I.ACTION_REPEAT * max(1.0, args.slow)))
    q_full = np.asarray(robot.get_joint_positions()).ravel().copy()

    ArticulationAction = api["ArticulationAction"]

    def hold(q):
        """위치 타깃 지정. 6.0.1 은 apply_action 만 제공한다."""
        robot.apply_action(ArticulationAction(joint_positions=q))

    # 시작 자세로 순간이동 (위치와 타깃을 함께 맞춰 구동력 발산 방지)
    q_full[arm] = acts[0]
    robot.set_joint_positions(q_full)
    hold(q_full)
    for _ in range(30):
        world.step(render=not args.headless)

    track_err, fk_err, joint_err, joint_eff = [], [], [], []
    prev = acts[0].copy()

    for loop in range(args.loops):
        for t in range(steps):
            target = acts[t]
            for sub in range(repeat):                    # 10Hz -> 60Hz 선형 보간
                q_full[arm] = prev + (sub + 1) / repeat * (target - prev)
                hold(q_full)
                world.step(render=not args.headless)
            prev = target.copy()

            q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]
            track_err.append(float(np.max(np.abs(q_now - target))))
            joint_err.append(np.abs(q_now - target))
            try:
                joint_eff.append(np.abs(np.asarray(robot.get_measured_joint_efforts()).ravel()[arm]))
            except Exception:
                pass

            bkt_p, bkt_q = link_world_pose(f"{prim_path}/bucket")
            if bkt_p is not None:
                w, x, y, z = bkt_q
                rot = np.array([
                    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
                tip_sim = bkt_p + rot @ I.P_TIP_IN_BUCKET
                fk_err.append(float(np.linalg.norm(tip_sim - K.forward(q_now, geom)[0])))

            if t % 10 == 0:
                r, th, zz = K.tip_cylindrical(q_now, geom)[0]
                extra = f"  FK오차 {fk_err[-1]:.4f} m" if fk_err else ""
                print(f"  loop{loop} t={t:3d}  추종 {track_err[-1]:.4f} rad   "
                      f"tip r={r:5.2f} θ={np.degrees(th):+6.1f}° z={zz:5.2f}{extra}")

    te = np.array(track_err)
    banner("결과")
    print(f"  관절 추종오차  평균 {te.mean():.4f}  최대 {te.max():.4f} rad")
    je = np.array(joint_err)
    print("  관절별 최대    " + "  ".join(f"{n} {v:.4f}" for n, v in zip(I.JOINT_NAMES, je.max(0))))
    if joint_eff:                                  # 구동 토크 한계(작동기 모델)에 걸렸나
        print("  관절 토크 최대 " + "  ".join(f"{n} {v / 1e3:.0f}" for n, v in zip(I.JOINT_NAMES, np.max(joint_eff, 0)))
              + " kN·m (한계 " + "/".join(f"{v / 1e3:.0f}" for v in I.arm_max_torque(args.actuator)) + f", {args.actuator})")
    if fk_err:
        fe = np.array(fk_err)
        print(f"  FK vs 시뮬     평균 {fe.mean():.4f}  최대 {fe.max():.4f} m")
    print("\n  추종오차가 0.05 rad 을 넘으면 게인/한계를 다시 볼 것.")
    print("  눈으로: 팔이 끊기지 않는가 / 버킷이 지면을 파고드는가 / 기체가 흔들리지 않는가")

    if not args.headless:
        banner("GUI 유지 — 창을 닫으면 종료")
        while simulation_app.is_running():
            world.step(render=True)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
