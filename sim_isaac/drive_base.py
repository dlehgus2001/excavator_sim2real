"""
drive_base.py — 굴착기를 바퀴로 세워 **주행 + 전관절 텔레옵** (Isaac Sim 6.0.1).

view_demo 는 base 를 월드에 고정한 검증용 지그였다. 여기선 정반대로 **고정을 빼고**
(USD 가 이미 fix_base:false) 바퀴 4 개에 속도 드라이브를 걸어 지면 위를 굴러가게 하고,
팔 4 관절(boom/stick/bucket/cab)은 v1 collect_demos_v2.py 의 조작 방식 그대로 텔레옵한다.

조작 (두 손 배치 — 오른손 주행 / 왼손 팔):
  주행(바퀴, 속도):  ↑ 전진   ↓ 후진   ← 좌선회   → 우선회
  팔(증분 위치):     Q/E boom 내림/올림   W/S stick +/-   A/D bucket -/+   U/O cab +/-
  SPACE: 바퀴 정지 (팔은 그대로)
  * 키를 누르는 동안 해당 관절이 일정 속도로 움직이고, 떼면 그 자리에 선다(증분 위치제어).
  * v1 과 동일 방식. 좌/우 바퀴 차동 = skid-steer(궤도차 조향).

주의: 실물 PC-490 은 궤도, 이 USD 는 바퀴 4 개다. 조향은 비슷하나 접지·전단은 다르다.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\drive_base.py            # GUI, 전관절 텔레옵
    C:\\isaacsim\\python.bat sim_isaac\\drive_base.py --headless # 주행 시퀀스 + 숫자 검증
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--spin", type=float, default=4.0,
                    help="전진 풀 스로틀 바퀴 각속도 (rad/s)")
parser.add_argument("--turn-spin", type=float, default=10.0,
                    help="선회 시 바퀴 각속도 (rad/s). 전진보다 크게 — scrub 손실 보상")
parser.add_argument("--wheel-damping", type=float, default=1.0e4)
parser.add_argument("--wheel-force", type=float, default=2.0e5)
parser.add_argument("--left-sign", type=float, default=1.0)
parser.add_argument("--right-sign", type=float, default=1.0,
                    help="전진 명령에 제자리서 돌면 한쪽을 -1 로.")
parser.add_argument("--keep-belly", action="store_true",
                    help="base_link 섀시 콜라이더를 끄지 않는다(주저앉는 걸 보고 싶을 때)")
parser.add_argument("--friction", type=float, default=1.2,
                    help="지면·바퀴 정지마찰. 높이면 전진 접지는 좋아지나 제자리 선회는 나빠진다")
parser.add_argument("--light", type=float, default=1500.0, help="돔 라이트 밝기")
parser.add_argument("--no-imu", action="store_true", help="IMU 부착·표시 끄기")
parser.add_argument("--hud-hz", type=float, default=5.0, help="라이브 센서 표시 갱신율")
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np                                                    # noqa: E402

from _bootstrap import (USD_PATH, add_dome_light, banner,            # noqa: E402
                        disable_link_collision, get_stage, load_api,
                        set_arm_drive_gains, set_link_friction,
                        set_wheel_drive_gains)

from excavator_core import interface as I                             # noqa: E402
from excavator_core import kinematics as K                            # noqa: E402
from sim_sensors import ImuSim, read_joints                           # noqa: E402

# IMU 부착 링크 — 검증·직관용(각 관절 움직임이 어느 IMU에 뜨는지). 실물은 버킷 1개.
IMU_LINKS = ("base_link", "boom", "stick", "bucket")

# 주행 시작 자세 — 팔을 들어올려 curl. FK 로 tip 이 지면 위 ~1.9 m 뜨는 걸 확인(exc_core).
# [boom, stick, bucket, cab].  boom 은 값이 클수록 내려간다(v1 부호).
TRAVEL_POSE = np.array([0.30, 0.70, 2.00, 0.00])
# 관절별 한 스텝(60Hz) 증분 = 텔레옵 속도. v1 값 계승 후 1/3 로 (키보드 조작감).
ARM_RATE = np.array([0.008, 0.012, 0.020, 0.010]) / 3.0   # boom, stick, bucket, cab
LEFT = ("wheel_bl_joint", "wheel_fl_joint")
RIGHT = ("wheel_br_joint", "wheel_fr_joint")


def link_pose(prim_path):
    from isaacsim.core.prims import SingleXFormPrim
    p, q = SingleXFormPrim(prim_path=prim_path).get_world_pose()
    return np.asarray(p).ravel()[:3], np.asarray(q).ravel()[:4]


def quat_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def tilt_deg(q):
    return float(np.degrees(np.arccos(np.clip(quat_to_R(q)[2, 2], -1.0, 1.0))))


def main() -> int:
    banner("주행 + 전관절 텔레옵")

    api = load_api()
    world = api["World"](stage_units_in_meters=1.0,
                         physics_dt=1.0 / I.PHYSICS_HZ, rendering_dt=1.0 / I.PHYSICS_HZ)
    fr = args.friction
    try:
        world.scene.add_default_ground_plane(static_friction=fr,
                                             dynamic_friction=fr * 0.8, restitution=0.0)
    except TypeError:
        world.scene.add_default_ground_plane()
        print("  (ground_plane 마찰 인자 미지원 — 기본 마찰)")

    add_dome_light(get_stage(), intensity=args.light)

    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)

    if not args.keep_belly:
        disable_link_collision(get_stage(), "base_link")
    # 바퀴에도 고마찰 — skid-steer 선회는 지면만으론 부족하다
    set_link_friction(get_stage(),
                      ["wheel_bl", "wheel_br", "wheel_fl", "wheel_fr"], fr, fr * 0.8)
    set_arm_drive_gains(get_stage(), I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        I.DRIVE_MAX_FORCE, I.DRIVE_MAX_VELOCITY)
    set_wheel_drive_gains(get_stage(), args.wheel_damping, args.wheel_force,
                          max_velocity=(args.spin + args.turn_spin) * 1.5)

    # IMU 는 reset 전에 각 링크에 부착
    imus = []
    if not args.no_imu:
        for ln in IMU_LINKS:
            try:
                imus.append((ln, ImuSim(f"{pp}/{ln}/imu")))
            except Exception as ex:
                print(f"  IMU 생성 실패 {ln}: {type(ex).__name__}: {ex}")
        print(f"  IMU {len(imus)}개 부착: {[n for n, _ in imus]}")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()

    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    li = [names.index(n) for n in LEFT]
    ri = [names.index(n) for n in RIGHT]
    print(f"  arm dof {arm}   좌바퀴 {li}   우바퀴 {ri}")

    n_dof = len(names)
    q_base = np.asarray(robot.get_joint_positions()).ravel().copy()
    q_base[arm] = TRAVEL_POSE
    robot.set_joint_positions(q_base)          # 시작 자세 순간이동(팔)
    AA = api["ArticulationAction"]

    def command(arm_tgt, throttle, steer):
        """팔=위치 타깃(증분 갱신), 바퀴=속도. 전진(spin)과 선회(turn_spin) 분리."""
        vel = np.zeros(n_dof)
        fwd = throttle * args.spin
        turn = steer * args.turn_spin
        lcmd = (fwd + turn) * args.left_sign
        rcmd = (fwd - turn) * args.right_sign
        for i in li:
            vel[i] = lcmd
        for i in ri:
            vel[i] = rcmd
        q_pos = q_base.copy()
        q_pos[arm] = arm_tgt
        robot.apply_action(AA(joint_positions=q_pos, joint_velocities=vel))

    # 안정화 — base 가 바퀴로 내려앉을 시간
    for _ in range(90):
        command(TRAVEL_POSE, 0.0, 0.0)
        world.step(render=not args.headless)

    base_p0, base_q0 = link_pose(f"{pp}/base_link")
    print(f"  안정화 후 base z={base_p0[2]:.3f}  기울기 {tilt_deg(base_q0):.2f}°")
    if imus:
        print("  IMU 초기 읽기 (정지 — |accel|~9.81 이어야):")
        for ln, imu in imus:
            r = imu.read()
            print(f"    {ln:9s} |accel|={np.linalg.norm(r.lin_accel):5.2f} m/s²  "
                  f"|ω|={np.linalg.norm(r.ang_vel):.3f} rad/s")

    if args.headless:
        return run_headless(world, robot, command, li, ri, pp, base_p0, base_q0)
    return run_gui(world, command, arm, robot, imus, args.hud_hz)


# ─────────────────────────────────────────────────────────────────────
def run_gui(world, command, arm, robot, imus, hud_hz):
    """전관절 키보드 텔레옵 + 라이브 센서 표시. 폴링 방식은 v1 collect_demos_v2 계승."""
    import carb.input
    import omni.appwindow

    appwin = omni.appwindow.get_default_app_window()
    kbd = appwin.get_keyboard()
    inp = carb.input.acquire_input_interface()

    def down(name):
        return inp.get_keyboard_value(kbd, getattr(carb.input.KeyboardInput, name)) > 0.5

    arm_tgt = TRAVEL_POSE.copy()
    hud_every = max(1, int(I.PHYSICS_HZ / max(1e-6, hud_hz)))
    step = 0

    banner("전관절 텔레옵 + 라이브 센서")
    print("  주행:  ↑전진 ↓후진 ←좌선회 →우선회      SPACE 정지")
    print("  팔:    Q/E boom↓↑   W/S stick+-   A/D bucket-+   U/O cab+-")
    print("  아래 줄에 관절각 + 각 IMU 각속도(ω)가 실시간 갱신된다.")
    print("  관절을 움직이면 그 링크(및 하류)의 ω 가 뜬다 / 선회하면 base ω 가 뜬다.")
    print("  (창을 닫으면 종료)\n")

    while simulation_app.is_running():
        # ── 팔: 증분 위치 (누르는 동안 이동, 떼면 정지) ──────────────
        d = np.zeros(4)
        d[0] = (down("Q") - down("E")) * ARM_RATE[0]      # boom: Q 내림 / E 올림
        d[1] = (down("W") - down("S")) * ARM_RATE[1]      # stick
        d[2] = (down("D") - down("A")) * ARM_RATE[2]      # bucket
        d[3] = (down("U") - down("O")) * ARM_RATE[3]      # cab
        arm_tgt = np.clip(arm_tgt + d, I.JLIM_LO, I.JLIM_HI)

        # ── 주행: 방향키 ───────────────────────────────────────────
        if down("SPACE"):
            throttle, steer = 0.0, 0.0
        else:
            throttle = float(down("UP") - down("DOWN"))
            steer = float(down("RIGHT") - down("LEFT"))   # ← 좌/우 선회 방향

        command(arm_tgt, throttle, steer)
        world.step(render=True)

        # ── 라이브 센서 표시 (한 줄 갱신) ───────────────────────────
        step += 1
        if step % hud_every == 0:
            q = read_joints(robot, arm).q
            hud = (f"\r  q b{q[0]:+.2f} s{q[1]:+.2f} k{q[2]:+.2f} c{q[3]:+.2f}"
                   f"  |  ω")
            for ln, imu in imus:
                hud += f" {ln[:4]}{np.linalg.norm(imu.read().ang_vel):4.2f}"
            print(hud + " rad/s   ", end="", flush=True)
    return 0


# ─────────────────────────────────────────────────────────────────────
def run_headless(world, robot, command, li, ri, pp, base_p0, base_q0):
    """정해진 주행 시퀀스 + 숫자 검증 (팔은 TRAVEL_POSE 고정)."""
    hz = I.PHYSICS_HZ

    def phase(name, throttle, steer, secs):
        tilt_max, vseen = 0.0, []
        for _ in range(int(secs * hz)):
            command(TRAVEL_POSE, throttle, steer)
            world.step(render=False)
            _, q = link_pose(f"{pp}/base_link")
            tilt_max = max(tilt_max, tilt_deg(q))
            wv = np.asarray(robot.get_joint_velocities()).ravel()
            vseen.append([wv[li[0]], wv[ri[0]]])
        v = np.array(vseen)
        print(f"  [{name:8s}] thr={throttle:+.0f} steer={steer:+.0f} {secs}s  "
              f"바퀴 좌{v[:,0].mean():+.1f} 우{v[:,1].mean():+.1f} rad/s  "
              f"최대기울기 {tilt_max:.1f}°")

    banner("주행 시퀀스")
    phase("전진1", +1, 0, 2.0)
    phase("정지", 0, 0, 0.5)
    phase("제자리선회", 0, +1, 2.0)
    phase("전진2", +1, 0, 2.0)

    base_p1, base_q1 = link_pose(f"{pp}/base_link")
    disp = np.linalg.norm((base_p1 - base_p0)[:2])
    dyaw = np.degrees(yaw_of(base_q1) - yaw_of(base_q0))
    banner("결과")
    print(f"  수평 이동  {disp:.2f} m   방위 변화  {(dyaw + 180) % 360 - 180:+.1f}°   "
          f"최종 기울기 {tilt_deg(base_q1):.2f}°")
    print("  이동 ~0 인데 바퀴가 돌면 좌우 부호 문제 -> --right-sign -1")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
