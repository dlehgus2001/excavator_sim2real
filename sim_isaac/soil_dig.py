"""
soil_dig.py — **토양 저항 surrogate 를 sim 물리에 결합한다** (track 2 첫 결합).

ep_0044 굴착 동작을 재생하되, 매 물리스텝 버킷 tip 의 깊이·속도를 읽어 `excavator_core.soil`
(FEE, 고전 지반역학)로 저항 wrench 를 계산해 **버킷 강체에 인가**한다(soil_apply_probe 로
확정한 API). 지반이 팔을 실제로 거스르는지 — 저항력 프로파일 + 관절 추종오차 — 를 본다.

판단(힘 계산)은 전부 `excavator_core.soil`(순수·고전 지반역학). 여기는 Isaac 껍데기:
버킷 자세·속도 읽기 + 힘 인가. base 는 고정한다(팔 저항 격리) — 굴착 반력에 의한 기체
들썩임은 base 고정 해제가 필요한 다음 단계(RESEARCH_LOG [32]④).

실행:
    C:\\isaacsim\\python.bat sim_isaac\\soil_dig.py                    # GUI, FEE soil on
    C:\\isaacsim\\python.bat sim_isaac\\soil_dig.py --no-soil          # 비교: soil off
    C:\\isaacsim\\python.bat sim_isaac\\soil_dig.py --ground-z 0.7     # 토양 표면 높이
    C:\\isaacsim\\python.bat sim_isaac\\soil_dig.py --headless         # 숫자만
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--no-soil", action="store_true", help="저항 끄고 재생(비교 기준선)")
parser.add_argument("--ground-z", type=float, default=0.8, help="토양 표면 world z (m)")
parser.add_argument("--loops", type=int, default=1, help="데모 반복 횟수")
# 현실적 유압 권한 노브 (twin 충실도). 낮추면 soil 부하가 관절을 실제로 멈칫하게 한다.
parser.add_argument("--max-force", type=float, default=None,
                    help="관절 드라이브 토크 한계(N·m). 유압 권한. 낮출수록 soil 이 팔을 이긴다")
parser.add_argument("--stiffness", type=float, default=None,
                    help="관절 드라이브 강성(rad 기준). 낮출수록 soil 이 팔을 밀어낸다(컴플라이언스)")
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np                                                    # noqa: E402

from _bootstrap import (USD_PATH, _try, add_dome_light, align_base_z,  # noqa: E402
                        banner, get_stage, load_api, pin_base_to_world,
                        set_arm_drive_gains)

from excavator_core import interface as I                            # noqa: E402
from excavator_core import kinematics as K                           # noqa: E402
from excavator_core import soil as SOIL                              # noqa: E402
from excavator_core.trajectory import load_reference                 # noqa: E402


def blade_rake(q, geom):
    """FK 로 버킷 링크 경사각(수평 대비)을 rake 대용으로 준다. 0=수평 5°~85° 클램프."""
    chain = K.arm_joint_positions(q, geom)          # (5,3): …,J3 버킷피벗, J4 tip
    v = chain[4] - chain[3]
    n = np.linalg.norm(v) + 1e-9
    rake = np.arcsin(np.clip(abs(v[2]) / n, 0.0, 1.0))
    return float(np.clip(rake, np.radians(5), np.radians(85)))


def main() -> int:
    banner(f"soil_dig — FEE 저항 sim 결합  (soil {'OFF' if args.no_soil else 'ON'}, "
           f"ground_z={args.ground_z})")
    api = load_api()
    world = api["World"](stage_units_in_meters=1.0,
                         physics_dt=1.0 / I.PHYSICS_HZ, rendering_dt=1.0 / I.PHYSICS_HZ)
    world.scene.add_default_ground_plane()
    stage = get_stage()
    add_dome_light(stage, intensity=2000)

    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)
    align_base_z(stage, pp, f"{pp}/base_link", I.BASE_Z_V1)
    pin_base_to_world(stage, f"{pp}/base_link")
    stiff = args.stiffness if args.stiffness is not None else I.DRIVE_STIFFNESS
    maxF = args.max_force if args.max_force is not None else I.DRIVE_MAX_FORCE
    set_arm_drive_gains(stage, stiff, I.DRIVE_DAMPING, maxF, I.DRIVE_MAX_VELOCITY)
    print(f"  유압 권한: max_force={maxF:.0f} N·m  stiffness={stiff:.1e}")

    base = np.array([0.0, 0.0, I.BASE_Z_V1])
    geom = K.geom_from_scene(base)

    RigidPrim, rp_src = _try([("isaacsim.core.prims", "RigidPrim"),
                              ("omni.isaac.core.prims", "RigidPrim")])
    bucket = RigidPrim(f"{pp}/bucket")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    try:
        bucket.initialize()
    except Exception:
        pass
    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    AA = api["ArticulationAction"]
    q_full = np.asarray(robot.get_joint_positions()).ravel().copy()

    q_ref = load_reference()                          # (T,4) [boom,stick,bucket,cab]
    T = len(q_ref)
    model = SOIL.FEEModel(SOIL.SoilParams())
    render = not args.headless
    dt = 1.0 / I.PHYSICS_HZ
    rep = I.ACTION_REPEAT

    # 시작 자세로
    q_full[arm] = q_ref[0]
    robot.set_joint_positions(q_full)
    for _ in range(30):
        robot.apply_action(AA(joint_positions=q_full)); world.step(render=render)

    banner("재생 + 저항 인가")
    prev_tip = K.forward(np.asarray(robot.get_joint_positions()).ravel()[arm][None], geom)[0]
    log_F, log_d, log_err, log_tau = [], [], [], []
    for loop in range(args.loops):
        for k in range(T - 1):
            a, b = q_ref[k], q_ref[k + 1]
            for s in range(rep):
                q_cmd = a + (s + 1) / rep * (b - a)
                q_full[arm] = q_cmd
                robot.apply_action(AA(joint_positions=q_full))

                q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]
                chain = K.arm_joint_positions(q_now, geom)      # (5,3): boom피벗=1 … tip=4
                tip = chain[4]
                tip_vel = (tip - prev_tip) / dt
                prev_tip = tip
                depth = max(0.0, args.ground_z - tip[2])

                Fmag, tau = 0.0, 0.0
                if not args.no_soil and depth > 0.0:
                    st = SOIL.ContactState(p=tip, v=tip_vel, rake_rad=blade_rake(q_now, geom),
                                           width=I.BUCKET_WIDTH_M, ground_z=args.ground_z)
                    w = model.wrench(st)
                    Fmag = w.magnitude
                    tau = float(np.linalg.norm(np.cross(tip - chain[1], w.force)))  # 붐 관절 토크
                    if Fmag > 1.0:
                        bucket.apply_forces_and_torques_at_pos(
                            forces=w.force[None, :], positions=tip[None, :], is_global=True)

                world.step(render=render)
                log_F.append(Fmag); log_d.append(depth); log_tau.append(tau)
                log_err.append(float(np.abs(q_now - q_cmd).max()))

    # ── 결과 ──────────────────────────────────────────────────────────
    banner("결과 — 지반이 팔을 거스르는가")
    F = np.array(log_F); d = np.array(log_d); e = np.array(log_err); tau = np.array(log_tau)
    inside = d > 0
    print(f"  ground_z={args.ground_z} m  최대 관입깊이 {d.max():.2f} m  "
          f"관입 스텝 {int(inside.sum())}/{len(d)}")
    if not args.no_soil:
        e_in = e[inside].mean() if inside.any() else 0.0
        e_air = e[~inside].mean() if (~inside).any() else 0.0
        print(f"  저항력 |F|:  최대 {F.max():.0f} N   관입 중 평균 {F[inside].mean() if inside.any() else 0:.0f} N")
        print(f"  붐관절 굴착토크:  최대 {tau.max():.0f} N·m   (유압 권한 max_force={maxF:.0f} N·m, "
              f"비율 {tau.max()/maxF:.2f})")
        print(f"  관절 추종오차(rad):  관입 중 {e_in:.4f}  공중 {e_air:.4f}  "
              f"(배율 {e_in/max(e_air,1e-6):.2f}×)")
        if tau.max() > 0.7 * maxF:
            print("  ⚠️ 굴착토크가 권한의 70% 초과 → 관절이 멈칫(포화)한다. 팔이 지반에 짐 = 실물 거동.")
        elif e_in > 1.5 * e_air:
            print("  → 관입 중 추종오차가 공중보다 뚜렷이 큼 = 지반이 팔을 거스름(컴플라이언스로 밀림).")
        else:
            print("  → 아직 팔이 지반을 쉽게 이긴다. --max-force 를 낮추거나 --ground-z 를 높여라.")
    else:
        print(f"  [기준선 soil OFF] 관절 추종오차 평균 {e.mean():.4f} 최대 {e.max():.4f}")
        print("  → 이 값이 크면(팔 처짐) max_force 가 중력에도 못 버티는 것 = 권한 하한 미만.")

    if render:
        banner("GUI 유지 — 창 닫으면 종료")
        while simulation_app.is_running():
            world.step(render=True)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
