"""
rgbd_replay.py — 저장한 RGB-D 데이터셋(teleop_camera 녹화 또는 실물 RealSense 덤프)을
**되읽어 gridmap 으로 파일을 검출**한다. Isaac 없이 exc_core 에서 돈다.

이게 증명하는 것: 저장 포맷(16bit mm depth PNG + intrinsics + 프레임별 카메라 자세)이
**실제로 소비 가능**하다는 것. 여기서 도는 코드가 곧 실기 데이터 처리 경로다 —
실물 D435if 덤프를 같은 세션 레이아웃으로 두면 코드 한 줄 안 바꾸고 돈다.

여러 프레임의 점군을 하나의 높이격자로 융합한다(멀티뷰 = 가림 완화).

실행:
    conda activate exc_core
    python tools/rgbd_replay.py                       # runs/rgbd 최신 세션
    python tools/rgbd_replay.py runs/rgbd/20260728_..  # 특정 세션
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np

from excavator_core import gridmap as GM
from excavator_core import interface as I
from excavator_core import kinematics as K
from excavator_core import rgbd_io as RIO


def latest_session(root="runs/rgbd") -> str | None:
    ses = [d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d)]
    return max(ses, key=os.path.getmtime) if ses else None


def main() -> int:
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    no_filter = "--no-self-filter" in sys.argv
    self_radius, min_r, max_r = 0.8, I.MACHINE_FOOTPRINT_R_M, 12.0
    for a in sys.argv:
        if a.startswith("--self-radius="):
            self_radius = float(a.split("=")[1])
        if a.startswith("--min-r="):
            min_r = float(a.split("=")[1])
        if a.startswith("--max-r="):
            max_r = float(a.split("=")[1])
    session = argv[0] if argv else latest_session()
    if not session or not os.path.isdir(session):
        print("세션 없음. 먼저 teleop_camera 에서 R 로 녹화하라.")
        return 1
    intr = RIO.load_intrinsics(session)
    if "--square-pixels" in sys.argv:            # 옛 데이터의 잘못된 fy(vFOV 오보고) 보정
        intr["fy"] = intr["fx"]
        intr["vfov_deg"] = float(np.degrees(2 * np.arctan(intr["height"] / (2 * intr["fx"]))))
        print("  [square-pixels 보정] fy=fx 로 재설정")
    frames = RIO.read_frame_index(session)
    print(f"세션 {session}")
    print(f"  intrinsics {intr['width']}×{intr['height']} fx={intr['fx']:.1f} fy={intr['fy']:.1f}"
          f" depth_scale={intr['depth_scale_m']} m  프레임 {len(frames)}개")

    axis = K.GEOM_V1.base_xyz[:2] + K.GEOM_V1.p_cab[:2]
    all_pts, n_raw, n_drop = [], 0, 0
    for meta in frames:
        fr = RIO.load_rgbd_frame(session, meta, intr)
        pts = GM.deproject_intrinsics(
            fr.depth, intr["fx"], intr["fy"], intr["cx"], intr["cy"],
            meta["cam_pos"], meta["cam_fwd"], meta["cam_left"], meta["cam_up"], stride=2)
        n_raw += len(pts)
        if not no_filter and "q" in meta:                 # self-filtering: 저장된 관절각으로 팔 제거
            chain = K.arm_joint_positions(np.asarray(meta["q"], float))
            before = len(pts)
            pts = GM.drop_robot_points(pts, chain, radius=self_radius)
            n_drop += before - len(pts)
        all_pts.append(pts)
    pts = np.vstack(all_pts) if all_pts else np.empty((0, 3))
    sf = "OFF" if no_filter else f"ON(r={self_radius}m, 팔점 {n_drop:,}개 제거)"
    print(f"  self-filter {sf}")
    print(f"  융합 점군 {len(pts):,}점(raw {n_raw:,})" +
          (f"  z[{pts[:,2].min():.2f},{pts[:,2].max():.2f}]" if len(pts) else ""))

    spec = GM.GridSpec.centered(axis, extent_m=20.0, res_m=0.1)
    grid, count = GM.heightmap(pts, spec)                 # raw(관측) — 검출은 이걸로
    occ = 100 * (count > 0).mean()
    print(f"  격자 {spec.n}×{spec.n}@{spec.res_m}m  관측셀 {occ:.1f}%  "
          f"(굴착 대상 반경창 {min_r}~{max_r} m, 기체 발자국 제외)")

    # 진단: 융기 셀(>0.5m)의 반경 분포 — 기체 봉우리 vs 파일 봉우리가 갈리는 곳
    centers = spec.cell_centers()
    rr = np.hypot(centers[..., 0] - axis[0], centers[..., 1] - axis[1])
    elev = np.isfinite(grid) & (grid > 0.5)
    print("  반경별 융기 셀 (r[m]: 개수 최대높이):")
    for r0 in range(1, 12):
        sel = elev & (rr >= r0) & (rr < r0 + 1)
        if sel.any():
            print(f"    {r0:2d}~{r0+1:2d}: {int(sel.sum()):4d}개  max {grid[sel].max():.2f}m")

    # raw 격자로 검출(보간 안 붙임) + 기체 발자국(작은 r) 제외
    pile = GM.detect_pile(grid, spec, ground_z=0.0, min_height_m=0.5, axis_xy=axis,
                          min_r_m=min_r, max_r_m=max_r)
    if pile is None:
        print("  파일 미검출 (반경창 안에 융기 없음).")
    else:
        print(f"  ✅ 파일 검출: 중심 ({pile.centroid_xy[0]:.2f},{pile.centroid_xy[1]:.2f}) "
              f"방위 {np.degrees(pile.theta):+.1f}°  r={pile.r:.2f} 높이 {pile.height:.2f}m "
              f"셀 {pile.n_cells}")
        print(f"     최고점 xy=({pile.peak_xyz[0]:.2f},{pile.peak_xyz[1]:.2f}) z={pile.peak_xyz[2]:.2f}")
        print("  => 저장 포맷이 gridmap 으로 소비되고 파일이 분리된다 = 실기 데이터 경로 검증.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
