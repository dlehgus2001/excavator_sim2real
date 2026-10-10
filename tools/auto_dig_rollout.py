"""
auto_dig_rollout.py — 자율 굴착 사이클을 **Isaac 없이** 닫힌 루프로 돌려 검증한다.

plant 는 이상화(밸브 명령을 그대로 달성) 했지만, 이게 검증하는 건 물리가 아니라
**정책 상태기계의 논리**다: 국면이 순서대로 전이되는가, 재타겟한 방위로 실제로
스쿱·하역하는가, 사이클이 유한 스텝에 완료되는가. 시뮬레이터를 켜기 전에 여기서
자동화 로직을 확정한다(습관: 물리 이상은 눈으로, 논리 이상은 숫자로 먼저 잡는다).

실행:  conda activate exc_core && python tools/auto_dig_rollout.py
"""

from __future__ import annotations

import numpy as np

from excavator_core import interface as I
from excavator_core import kinematics as K
from excavator_core.agent import DigCycleAgent
from excavator_core.planner import DEMO_DROP_AZ, DEMO_PILE_AZ
from excavator_core.sensors import ImuReading, JointState, SensorFrame
from excavator_core.trajectory import load_reference

LEVEL_IMU = ImuReading(lin_accel=[0, 0, 9.81], ang_vel=[0, 0, 0], quat=[1, 0, 0, 0])


def rollout(pile_xyz, drop_xyz, q0, dt=I.CONTROL_DT, max_steps=200, geom=K.GEOM_V1):
    """이상화 plant 로 사이클을 돌린다. 밸브명령을 달성값으로 삼는다."""
    agent = DigCycleAgent(pile_xyz=np.asarray(pile_xyz, float),
                          drop_xyz=np.asarray(drop_xyz, float), geom=geom)
    q = np.asarray(q0, dtype=np.float64).copy()
    q_prev = q.copy()
    traj, phases, notes = [], [], []
    for _ in range(max_steps):
        qd = (q - q_prev) / dt
        frame = SensorFrame(joints=JointState(q=q, qd=qd), imu=LEVEL_IMU)
        q_cmd, info = agent.step(frame, dt)
        q_prev = q.copy()
        q = q_cmd
        traj.append(q.copy())
        phases.append(info.phase)
        notes.append(info.note)
        if info.done or info.aborted:
            break
    return agent, np.array(traj), phases, notes


def report(tag, agent, traj, phases, geom=K.GEOM_V1):
    tip = K.forward(traj, geom)
    cyl = K.tip_cylindrical(traj, geom)
    # 국면 전이 타임라인
    trans = []
    last = None
    for i, ph in enumerate(phases):
        if ph != last:
            trans.append((i, ph.value))
            last = ph
    print(f"\n=== {tag} ===")
    print(f"  완료={agent.done}  중단={agent.aborted}  스텝={len(traj)}")
    print("  국면 전이:", "  ".join(f"{i}:{n}" for i, n in trans))
    # 스쿱 최심점(관입) 과 하역점을 방위로 확인
    sc = [i for i, p in enumerate(phases) if p.value == "scoop"]
    du = [i for i, p in enumerate(phases) if p.value == "dump"]
    if sc:
        i = sc[np.argmax(cyl[sc, 0])]     # 스쿱 중 반경 최대 = 관입점(파일 접촉)
        pr = "" if agent.ref.pile_r is None else f" 반경 {agent.ref.pile_r:.1f}"
        print(f"  스쿱 관입:  r={cyl[i,0]:.2f} z={cyl[i,2]:.2f} "
              f"방위={np.degrees(cyl[i,1]):+.1f}°  (목표 파일 방위 "
              f"{np.degrees(agent.ref.pile_az):+.1f}°{pr})")
        j = sc[np.argmin(cyl[sc, 0])]     # 드래그 끝(carry)
        print(f"  드래그 끝:  r={cyl[j,0]:.2f} z={cyl[j,2]:.2f} (몸쪽 이송 — 반경 무관)")
    if du:
        i = du[-1]
        print(f"  하역 지점:  r={cyl[i,0]:.2f} z={cyl[i,2]:.2f} "
              f"방위={np.degrees(cyl[i,1]):+.1f}°  버킷피치={np.degrees(K.bucket_pitch(traj[i:i+1])[0]):+.1f}°"
              f"  (목표 하역 방위 {np.degrees(agent.ref.drop_az):+.1f}°)")
    # 관절 한계 위반 여부
    viol = np.any((traj < I.JLIM_LO - 1e-6) | (traj > I.JLIM_HI + 1e-6))
    print(f"  관절 한계 위반: {'있음!' if viol else '없음'}")


def main():
    geom = K.GEOM_V1
    base = geom.base_xyz
    axis = base[:2] + geom.p_cab[:2]

    # 1) 파일 멀리(r=6.5, 방위 -46°) — 데모 관입반경 근처
    q0 = load_reference()[0]
    pile_demo = np.array([axis[0] + 6.5 * np.cos(DEMO_PILE_AZ),
                          axis[1] + 6.5 * np.sin(DEMO_PILE_AZ), 0.2])
    drop_demo = np.array([axis[0] + 5.0 * np.cos(DEMO_DROP_AZ),
                          axis[1] + 5.0 * np.sin(DEMO_DROP_AZ), 0.0])
    ag, tr, ph, no = rollout(pile_demo, drop_demo, q0)
    report("파일 r=6.5 방위 -46° (drop +48°)", ag, tr, ph, geom)

    # 2) 반경+방위 재타겟: 파일 가까이(r=4.5), 정면(+0°), 하역 왼쪽뒤(+120°)
    pile2 = np.array([axis[0] + 4.5, axis[1] + 0.0, 0.2])            # 방위 0°, 반경 4.5
    drop2 = np.array([axis[0] + 5.0 * np.cos(np.radians(120)),
                      axis[1] + 5.0 * np.sin(np.radians(120)), 0.0])  # 방위 120°
    ag2, tr2, ph2, no2 = rollout(pile2, drop2, q0)
    report("반경 재타겟 (pile r=4.5 방위 0°, drop +120°)", ag2, tr2, ph2, geom)

    # 3) 안전: 스쿱 중 기체가 기울면 abort 하는가 (기울인 IMU 주입)
    print("\n=== 안전 abort 테스트 (기체 10° 기울임) ===")
    tilted = ImuReading(lin_accel=[9.81 * np.sin(np.radians(10)), 0,
                                   9.81 * np.cos(np.radians(10))],
                        ang_vel=[0, 0, 0], quat=[1, 0, 0, 0])
    agent = DigCycleAgent(pile_xyz=pile_demo, drop_xyz=drop_demo, geom=geom)
    q = q0.copy()
    aborted = False
    for _ in range(60):
        frame = SensorFrame(joints=JointState(q=q, qd=np.zeros(4)), imu=tilted)
        q, info = agent.step(frame, I.CONTROL_DT)
        if info.aborted:
            aborted = True
            print(f"  스텝 {info.idx} 국면 {info.phase.value} 에서 abort "
                  f"(기울기 {info.tilt_deg:.1f}°) — 기대대로.")
            break
    if not aborted:
        print("  ⚠️ abort 안 됨 — 안전 게이트 점검 필요.")


if __name__ == "__main__":
    main()
