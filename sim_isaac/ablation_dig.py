"""
ablation_dig.py — 흙 모델 **충실도 ablation** → sim-real gap 곡선 + 무릎.  (논문 그림 1)

같은 ep_0044 굴착 동작을 흙 모델 충실도를 단계별로 올리며 돌리고, **관측 가능한 결과**
(M1 지형 · M2 관절거동 · M3 스쿱당 m³)를 로깅한다. 그러면 "충실도를 올릴수록 결과가
얼마나 바뀌는가 = 어느 단계에서 더는 안 바뀌는가(무릎)"가 나온다. 그 무릎이 "믿을 수
있는 트윈에 필요한 최소 흙 모델" = 논문의 답.

충실도 사다리 (nested)
  L0  강체         힘 없음 · carve 없음 (순수 kinematic 재생)
  L1  + FEE        굴착 저항력을 버킷에 인가 (팔이 지반을 이겨야 함)
  L2  + carve      지나간 자리 흙 제거 → 지형 진화 · 제거부피 생성
  L3  + RFT        3D 저항+lift (요소적분, 버킷 프레임) — 가장 풍부한 힘 모델

⚠️ **지금은 sim-쪽 곡선이다.** 실기·직접전단시험 전이라 "참(real)"이 없어 **최상위
레벨(기본 L3)을 잠정 기준**으로 두고 각 레벨이 그로부터 얼마나 다른지를 잰다. 실기가
오면 이 기준을 실측으로 갈아끼우고 L4(실내보정)가 들어간다. gap 지표·무릎 계산은
`excavator_core/gap.py`(순수) 한 곳 — sim/실기가 같은 자로 잰다.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\ablation_dig.py                 # headless, L0~L3
    C:\\isaacsim\\python.bat sim_isaac\\ablation_dig.py --levels 0,2,3
    C:\\isaacsim\\python.bat sim_isaac\\ablation_dig.py --max-force 90000   # 실기 유압 권한 근처
    C:\\isaacsim\\python.bat sim_isaac\\ablation_dig.py --gui           # 파이는 걸 보며
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

parser = argparse.ArgumentParser()
parser.add_argument("--levels", type=str, default="0,1,2,3",
                    help="돌릴 충실도 레벨 (쉼표). 최상위가 잠정 기준.")
parser.add_argument("--pile-h", type=float, default=1.5, help="파일 높이(m)")
parser.add_argument("--pile-radius", type=float, default=2.2, help="파일 반경(m)")
parser.add_argument("--max-force", type=float, default=None,
                    help="드라이브 최대력(유압 권한). 미지정=interface 기본. "
                         "낮추면 지반이 팔을 밀어 M2(관절거동)가 살아난다.")
parser.add_argument("--gui", action="store_true", help="GUI 로 파이는 걸 본다(느림)")
parser.add_argument("--out", type=str, default=None, help="결과 json 경로(기본 runs/ablation/)")
args = parser.parse_args()

LEVELS = [int(x) for x in args.levels.split(",") if x.strip() != ""]

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": not args.gui})

import numpy as np                                                    # noqa: E402

from _bootstrap import (ROOT, USD_PATH, _try, add_dome_light,         # noqa: E402
                        align_base_z, banner, get_stage, load_api,
                        pin_base_to_world, set_arm_drive_gains)

from excavator_core import gap as GAP                                 # noqa: E402
from excavator_core import gridmap as GM                             # noqa: E402
from excavator_core import interface as I                            # noqa: E402
from excavator_core import kinematics as K                           # noqa: E402
from excavator_core import soil as SOIL                              # noqa: E402
from excavator_core.trajectory import load_reference                 # noqa: E402

LEVEL_NAME = {0: "L0 강체", 1: "L1 +FEE", 2: "L2 +carve", 3: "L3 +RFT"}


def bucket_frame_R(chain, tip, axis):
    """버킷 프레임 R (열=[x_len 안쪽, y_width 폭, z_normal 면법선]) — RFT 요소 배치용.

    x = 절삭날 벡터(손목→tip), y = 수평 폭(굴착 방위에 수직), z = 면법선. 굴착 평면
    kinematics 에서 유도한 잠정 프레임(버킷 실측 자세 오면 교체 [TODO]).
    """
    bl = chain[4] - chain[3]
    nx = np.linalg.norm(bl)
    x = bl / nx if nx > 1e-9 else np.array([1.0, 0.0, 0.0])
    az = np.arctan2(tip[1] - axis[1], tip[0] - axis[0])
    y = np.array([-np.sin(az), np.cos(az), 0.0])          # 수평 폭 방향
    z = np.cross(x, y); nz = np.linalg.norm(z)
    z = z / nz if nz > 1e-9 else np.array([0.0, 0.0, 1.0])
    y = np.cross(z, x)                                     # 재직교화
    return np.column_stack([x, y, z])


def main() -> int:
    banner(f"ablation_dig — 충실도 L{LEVELS} gap 곡선  (pile h={args.pile_h}, "
           f"max_force={args.max_force or I.DRIVE_MAX_FORCE:.0f})")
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
    max_force = args.max_force if args.max_force is not None else I.DRIVE_MAX_FORCE
    set_arm_drive_gains(stage, I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        max_force, I.DRIVE_MAX_VELOCITY)

    base = np.array([0.0, 0.0, I.BASE_Z_V1])
    geom = K.geom_from_scene(base)
    axis = geom.base_xyz[:2] + geom.p_cab[:2]

    q_ref = load_reference()
    tips = K.forward(q_ref, geom)
    kdeep = int(np.argmin(tips[:, 2]))
    pile_xy = tips[kdeep, :2]
    print(f"  파일 중심 = ep_0044 최심점 xy=({pile_xy[0]:.2f},{pile_xy[1]:.2f})")

    spec = GM.GridSpec.centered(pile_xy, extent_m=8.0, res_m=0.1)
    grid0 = GM.synthetic_cone(spec, pile_xy, height=args.pile_h,
                              radius=args.pile_radius, ground_z=0.0)

    RigidPrim, _ = _try([("isaacsim.core.prims", "RigidPrim"),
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

    fee = SOIL.FEEModel(SOIL.SoilParams())
    rft = SOIL.RFTModel(SOIL.SoilParams())
    render = args.gui
    dt = 1.0 / I.PHYSICS_HZ
    rep = I.ACTION_REPEAT

    def settle_to(q_arm, n=30):
        q_full[arm] = q_arm
        robot.set_joint_positions(q_full)
        for _ in range(n):
            robot.apply_action(AA(joint_positions=q_full)); world.step(render=render)

    def run_level(level: int) -> dict:
        """한 충실도 레벨로 ep_0044 를 돌리고 (최종격자, 관절궤적, 제거부피)."""
        grid = grid0.copy()
        settle_to(q_ref[0])
        prev_tip = K.forward(q_ref[0][None], geom)[0]
        prev_R = None                                     # RFT omega 용 이전 버킷 프레임
        q_traj, peakF, removed_total = [], 0.0, 0.0
        for k in range(len(q_ref) - 1):
            a, b = q_ref[k], q_ref[k + 1]
            for s in range(rep):
                q_cmd = a + (s + 1) / rep * (b - a)
                q_full[arm] = q_cmd
                robot.apply_action(AA(joint_positions=q_full))
                q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]
                tip = K.forward(q_now[None], geom)[0]
                v_est = (tip - prev_tip) / dt
                prev_tip = tip
                ij = spec.world_to_cell(tip[:2])
                surf = float(grid[ij[0], ij[1]]) if (0 <= ij[0] < spec.n and 0 <= ij[1] < spec.n) else 0.0
                depth = max(0.0, surf - tip[2])
                if level >= 1 and depth > 0.0:
                    chain = K.arm_joint_positions(q_now, geom)
                    if level >= 3:
                        R = bucket_frame_R(chain, tip, axis)
                        # 버킷 회전각속도 — 굴착 중 버킷이 말리며 면이 흙을 민다.
                        # omega 없으면 접선끌기만 남아 RFT 요소가 다 걸러져 힘 0.
                        omega = np.zeros(3)
                        if prev_R is not None:
                            dRm = R @ prev_R.T
                            omega = np.array([dRm[2, 1] - dRm[1, 2],
                                              dRm[0, 2] - dRm[2, 0],
                                              dRm[1, 0] - dRm[0, 1]]) / (2.0 * dt)
                        prev_R = R
                        st = SOIL.ContactState(p=tip, v=v_est, R=R, omega=omega,
                                               width=I.BUCKET_WIDTH_M, ground_z=surf)
                        w = rft.wrench(st)
                    else:
                        bl = chain[4] - chain[3]
                        rake = float(np.clip(np.arcsin(np.clip(
                            abs(bl[2]) / (np.linalg.norm(bl) + 1e-9), 0, 1)),
                            np.radians(5), np.radians(85)))
                        st = SOIL.ContactState(p=tip, v=v_est, rake_rad=rake,
                                               width=I.BUCKET_WIDTH_M, ground_z=surf)
                        w = fee.wrench(st)
                    fmag = float(w.magnitude)
                    if np.isfinite(fmag) and fmag > 1.0:
                        peakF = max(peakF, fmag)
                        try:
                            bucket.apply_forces_and_torques_at_pos(
                                forces=w.force[None, :], positions=tip[None, :], is_global=True)
                        except Exception:
                            pass
                    if level >= 2:
                        grid, rem = GM.carve_bucket(grid, spec, tip[:2], tip[2],
                                                    radius=0.5 * I.BUCKET_WIDTH_M)
                        removed_total += rem
                world.step(render=render)
                q_traj.append(q_now.copy())
        return {"grid": grid, "q_traj": np.asarray(q_traj), "peakF": peakF,
                "removed": removed_total}

    # ── 각 레벨 실행 ──────────────────────────────────────────────────
    results = {}
    for lv in LEVELS:
        banner(f"{LEVEL_NAME.get(lv, f'L{lv}')} 실행")
        results[lv] = run_level(lv)
        r = results[lv]
        vol = GAP.removed_volume(grid0, r["grid"], spec)
        print(f"  peak 저항 |F|={r['peakF']:.0f} N | 제거(carve) {r['removed']:.3f} m³ | "
              f"관측 제거부피 {vol:.3f} m³ | 격자 최고 {float(r['grid'].max()):.2f} m")

    # ── gap 계산: 최상위 레벨을 잠정 기준으로 ─────────────────────────
    ref = max(LEVELS)
    g_ref = results[ref]["grid"]
    q_ref_traj = results[ref]["q_traj"]
    vol_ref = GAP.removed_volume(grid0, g_ref, spec)

    banner(f"sim-쪽 gap 곡선  (기준=최상위 {LEVEL_NAME.get(ref, f'L{ref}')}, "
           f"실기 오면 기준을 실측으로 교체)")
    rows, scalars = [], []
    print(f"  {'level':<10} {'M1 지형RMSE(m)':>14} {'M2 관절RMS(rad)':>16} "
          f"{'M3 부피상대오차':>14} {'종합':>8}")
    for lv in LEVELS:
        r = results[lv]
        m1 = GAP.grid_rmse(r["grid"], g_ref)["rmse_m"]
        m2 = GAP.trajectory_gap(r["q_traj"], q_ref_traj)["rms_rad"]
        vol = GAP.removed_volume(grid0, r["grid"], spec)
        m3 = GAP.productivity_gap(vol, vol_ref)["rel"]
        m3v = 0.0 if not np.isfinite(m3) else m3
        srg = GAP.SimRealGap(terrain_rmse_m=m1, volume_rel=m3v, traj_rms_rad=m2)
        sc = srg.scalar()
        scalars.append(sc)
        rows.append({"level": lv, "name": LEVEL_NAME.get(lv, f"L{lv}"),
                     "M1_terrain_rmse_m": m1, "M2_traj_rms_rad": m2,
                     "M3_volume_rel": m3v, "scalar": sc,
                     "peakF_N": r["peakF"], "removed_m3": vol})
        print(f"  {LEVEL_NAME.get(lv, f'L{lv}'):<10} {m1:>14.4f} {m2:>16.5f} "
              f"{m3v:>14.3f} {sc:>8.4f}")

    knee_i = GAP.fidelity_knee(scalars)
    knee_lv = LEVELS[knee_i] if 0 <= knee_i < len(LEVELS) else None
    print()
    if knee_lv is not None:
        print(f"  ==> 무릎 = {LEVEL_NAME.get(knee_lv, f'L{knee_lv}')} "
              f"(이 단계부터 충실도를 더 올려도 관측 결과가 거의 안 변함)")
    print("  주의: 기준이 sim 최상위라 이 곡선은 '충실도 민감도'다. 절대 sim-real gap 은 실기 후.")

    # ── 증분 판독: 각 충실도가 관측을 '얼마나 바꾸나' (이전 레벨 대비) ──────
    # 기준 순환에 안 휘둘리는 정직한 sim-쪽 읽기 — 어느 요소가 결과를 움직이는가.
    banner("증분 — 각 충실도가 관측을 얼마나 바꾸나 (바로 이전 레벨 대비)")
    print(f"  {'전이':<18} {'ΔM1 지형(m)':>12} {'ΔM2 관절(rad)':>14} {'ΔM3 부피(m³)':>13}")
    prev = None
    incr = []
    for lv in LEVELS:
        r = results[lv]
        vol = GAP.removed_volume(grid0, r["grid"], spec)
        if prev is not None:
            d1 = GAP.grid_rmse(r["grid"], prev["grid"])["rmse_m"]
            d2 = GAP.trajectory_gap(r["q_traj"], prev["q_traj"])["rms_rad"]
            d3 = abs(vol - prev["vol"])
            name = f"{prev['name']}->{LEVEL_NAME.get(lv, f'L{lv}')}"
            print(f"  {name:<18} {d1:>12.4f} {d2:>14.5f} {d3:>13.3f}")
            incr.append({"from": prev["lv"], "to": lv, "dM1_terrain_m": d1,
                         "dM2_traj_rad": d2, "dM3_vol_m3": d3})
        prev = {"grid": r["grid"], "q_traj": r["q_traj"], "vol": vol,
                "lv": lv, "name": LEVEL_NAME.get(lv, f"L{lv}")}
    print("  읽는 법: ΔM1·ΔM3 가 큰 전이 = 그 충실도가 '지형 결과'를 만든다(=carve).")
    print("           ΔM2 가 큰 전이 = 그 충실도가 '관절 거동'을 바꾼다(권한 낮출수록 커짐).")

    # RFT 진단 안내 (peakF≈0 이면 접선 슬라이싱으로 평판 저항이 안 생긴 것)
    if 3 in results and results[3]["peakF"] < 1.0:
        print("\n  ⚠️ L3 RFT peak|F|≈0 — 이 궤적은 버킷이 날을 따라 접선 슬라이싱이라 "
              "평판 요소가 운동을 안 마주함(v·n̂≈0). 물리적으로 타당(칼처럼 저미면 저항 작음). "
              "이 궤적의 저항은 FEE(깊이 절삭)가 대표 — RFT 값어치는 base tilt(모델 스케일)에서.")

    # ── 저장 ──────────────────────────────────────────────────────────
    out = args.out
    if out is None:
        d = ROOT / "runs" / "ablation"
        d.mkdir(parents=True, exist_ok=True)
        out = d / f"ablation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    summary = {"created": datetime.now().isoformat(timespec="seconds"),
               "levels": LEVELS, "reference_level": ref,
               "max_force": float(max_force), "pile_h": args.pile_h,
               "pile_radius": args.pile_radius,
               "grid_res_m": spec.res_m, "grid_n": spec.n,
               "pile_center_xy": [float(v) for v in pile_xy],
               "initial_pile_volume_m3": float(np.clip(grid0, 0, None).sum()) * spec.res_m ** 2,
               "rows": rows, "scalars": scalars, "increments": incr,
               "knee_level": knee_lv,
               "note": "reference=highest sim level (provisional). Replace with real for true sim-real gap."}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    # 격자·궤적 원자료 (오프라인 분석용, exc_core 로 다시 잼)
    npz = str(out).replace(".json", ".npz")
    np.savez_compressed(npz, grid0=grid0,
                        **{f"grid_L{lv}": results[lv]["grid"] for lv in LEVELS},
                        **{f"qtraj_L{lv}": results[lv]["q_traj"] for lv in LEVELS})
    print(f"\n  저장: {out}")
    print(f"        {npz}  (격자·관절궤적 원자료)")

    if render:
        banner("GUI 유지 — 창 닫으면 종료")
        while simulation_app.is_running():
            world.step(render=True)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
