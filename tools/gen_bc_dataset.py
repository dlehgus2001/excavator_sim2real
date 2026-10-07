"""
gen_bc_dataset.py — scripted 굴착 사이클을 **파일 배치로 수백 개** 생성해 BC 데이터셋을
                    만든다 (Isaac 없이). 계획 4항목의 파이프라인.

무엇을 하나:
  파일 (방위 az × 반경 r × 높이 h) 스윕 → 각 조합마다
    1) DigCycleAgent 를 세워 이상화 plant 로 한 사이클 롤아웃 → (obs, action) 시퀀스
    2) 그 파일의 합성 heightmap(gridmap.synthetic_cone) 을 obs 로 첨부
    3) detect_pile 로 heightmap↔정답 일치 검증(인식이 이 지형을 제대로 읽는가)
    4) Episode 로 저장(npz) + 매니페스트 한 줄
  마지막에 데이터셋 통계(쌍 수·국면 분포·검출오차)를 찍는다.

이 데이터가 곧 BC baseline 의 입력이다. BC *학습*은 torch 가 필요해 exc_core 밖(별도
스크립트/Jetson)에서 돈다 — 여기 exc_core 는 numpy 만(골든 룰·Jetson 대역). obs/action
공간은 실센서 1:1(bc_dataset.OBS_SPEC/ACTION_SPEC)이라 실물 데이터도 같은 형식으로 붙는다.

실행:
  conda activate exc_core
  python tools/gen_bc_dataset.py                       # 기본 스윕(≈81개)
  python tools/gen_bc_dataset.py --n-az 5 --out data/bc_small
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from excavator_core import bc_dataset as BC
from excavator_core import gridmap as GM
from excavator_core import interface as I
from excavator_core import kinematics as K
from excavator_core.agent import DigCycleAgent
from excavator_core.sensors import ImuReading, JointState, SensorFrame, imu_tilt_deg

LEVEL_IMU = ImuReading(lin_accel=[0, 0, 9.81], ang_vel=[0, 0, 0], quat=[1, 0, 0, 0])
CONE_RADIUS = 2.0          # auto_cycle 의 파일 원뿔 반경과 일치
GRID_N = 64                # RL-ready 고정크기 (CNN 입력 규격)
GRID_EXTENT = 20.0         # ±10 m — 도달범위(r≤~8) 포함


def rollout_episode(pile_xyz, drop_xyz, heightmap, geom, dt=I.CONTROL_DT,
                    max_steps=200):
    """이상화 plant(밸브명령=달성)로 한 사이클을 굴려 Episode 를 만든다.

    검증하는 건 물리가 아니라 정책의 (obs→action) 매핑 자체다. 물리 충실판은 sim
    (auto_cycle)에서 같은 형식으로 뽑아 이 데이터와 대조한다(그게 인식/제어 gap).
    """
    agent = DigCycleAgent(pile_xyz=np.asarray(pile_xyz, float),
                          drop_xyz=np.asarray(drop_xyz, float), geom=geom)
    q = agent.ref.q_ref[0].astype(np.float64).copy()   # 사이클 시작 자세
    q_prev = q.copy()
    Q, QD, TILT, ACT, PH = [], [], [], [], []
    for _ in range(max_steps):
        qd = (q - q_prev) / dt
        frame = SensorFrame(joints=JointState(q=q, qd=qd), imu=LEVEL_IMU)
        q_cmd, info = agent.step(frame, dt)
        Q.append(q.copy()); QD.append(qd.copy())
        TILT.append(imu_tilt_deg(LEVEL_IMU))
        ACT.append(q_cmd.copy()); PH.append(info.phase.value)
        q_prev = q.copy(); q = q_cmd.astype(np.float64)
        if info.done or info.aborted:
            break
    ep = BC.Episode(heightmap=heightmap, q=np.array(Q), qd=np.array(QD),
                    tilt_deg=np.array(TILT), action=np.array(ACT),
                    phase=BC.phase_codes(PH))
    return agent, ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/bc_demos")
    ap.add_argument("--n-az", type=int, default=9)
    ap.add_argument("--az-span", type=float, default=45.0, help="파일 방위 ±도")
    ap.add_argument("--radii", type=float, nargs="+", default=[4.5, 5.5, 6.5])
    ap.add_argument("--heights", type=float, nargs="+", default=[1.0, 1.5, 2.0])
    ap.add_argument("--drop-offset", type=float, default=120.0, help="하역=파일방위+이값(도)")
    ap.add_argument("--max-steps", type=int, default=200)
    args = ap.parse_args()

    geom = K.GEOM_V1
    axis = geom.base_xyz[:2] + geom.p_cab[:2]
    spec = GM.GridSpec.centered(axis, extent_m=GRID_EXTENT, res_m=GRID_EXTENT / GRID_N)

    os.makedirs(args.out, exist_ok=True)
    azs = np.radians(np.linspace(-args.az_span, args.az_span, args.n_az))

    entries, episodes = [], []
    n_fail_ik, n_fail_cycle, det_err = 0, 0, []
    k = 0
    for az in azs:
        for r in args.radii:
            for h in args.heights:
                px = axis[0] + r * np.cos(az)
                py = axis[1] + r * np.sin(az)
                pile_xyz = np.array([px, py, h])
                drop_az = az + np.radians(args.drop_offset)
                drop_xyz = np.array([axis[0] + 5.0 * np.cos(drop_az),
                                     axis[1] + 5.0 * np.sin(drop_az), 0.0])

                heightmap = GM.synthetic_cone(spec, (px, py), h, radius=CONE_RADIUS)

                agent, ep = rollout_episode(pile_xyz, drop_xyz, heightmap, geom,
                                            max_steps=args.max_steps)
                if agent.ref.ik_residual > 0.1:
                    n_fail_ik += 1
                if not agent.done:
                    n_fail_cycle += 1

                # 인식 검증: 이 heightmap 에서 파일이 정답 위치로 검출되는가.
                # 합성 정답 지형엔 기체 몸통이 없으니 발자국 컷(min_r)을 안 건다 —
                # 순수 검출 정확도를 잰다(실물은 기체가 있어 min_r 필요, 그건 sim 에서 검증).
                pile_det = GM.detect_pile(heightmap, spec, ground_z=0.0,
                                          min_height_m=0.5, axis_xy=axis,
                                          min_r_m=0.0, max_r_m=12.0)
                de = (float(np.hypot(pile_det.centroid_xy[0] - px,
                                     pile_det.centroid_xy[1] - py))
                      if pile_det is not None else np.nan)
                det_err.append(de)

                meta = {
                    "idx": k, "pile_az_deg": float(np.degrees(az)),
                    "pile_r": float(r), "pile_h": float(h),
                    "drop_az_deg": float(np.degrees(drop_az)),
                    "ik_residual_m": float(agent.ref.ik_residual),
                    "n_steps": len(ep), "done": bool(agent.done),
                    "detect_err_m": None if np.isnan(de) else de,
                }
                ep.meta = meta
                fn = f"ep_{k:04d}.npz"
                BC.save_episode(os.path.join(args.out, fn), ep)
                entries.append({"file": fn, **meta})
                episodes.append(ep)
                k += 1

    BC.write_manifest(os.path.join(args.out, "manifest.jsonl"), entries)
    stats = BC.dataset_stats(episodes)

    print("=" * 64)
    print(f"  BC 데이터셋 생성 완료 → {args.out}")
    print("=" * 64)
    print(f"  에피소드: {stats['episodes']}   (obs,action) 쌍: {stats['obs_action_pairs']}")
    print(f"  heightmap: {stats['heightmap_shape']}  (res {spec.res_m:.3f} m, {GRID_EXTENT:.0f} m)")
    print(f"  IK 도달실패(잔차>0.1): {n_fail_ik}   사이클 미완: {n_fail_cycle}")
    de = np.array([d for d in det_err if not np.isnan(d)])
    if len(de):
        print(f"  인식 일치(검출-정답): 평균 {de.mean()*100:.1f} cm  최대 {de.max()*100:.1f} cm  "
              f"미검출 {np.isnan(det_err).sum()}")
    print("  국면별 쌍:", "  ".join(f"{k}:{v}" for k, v in stats["phase_pairs"].items()))
    print("  스텝당 관절변화 평균 rad [boom,stick,bucket,cab]:",
          "  ".join(f"{x:.3f}" for x in stats["step_dq_mean_rad"]))
    print("\n  obs 공간(실센서 1:1):")
    for k2, v in BC.OBS_SPEC.items():
        print(f"    {k2:10s} {v}")
    print("  action 공간:")
    for k2, v in BC.ACTION_SPEC.items():
        print(f"    {k2:10s} {v}")


if __name__ == "__main__":
    main()
