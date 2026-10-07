"""
camera_visibility.py — CP3 정식 지표: ep_0044 한 사이클 동안 각 장착 후보의
**굴착영역 가시율**을 매 프레임 재고, **최저값**이 가장 높은 후보를 고른다.

- 굴착영역 = ep_0044 버킷 tip 이 훑는 지면 격자점(z=0).
- 카메라는 cab 에 리지드 부착 → cab 회전(θ_cab)에 따라 매 프레임 world pose 를 우리
  운동학으로 계산해 set_world_pose. 팔은 acts[t] 로 세워 실제 가림을 만든다.
- 가시 판정: 굴착점을 카메라에 투영(Isaac world→pixel) → FOV 안 + 유효거리 안 +
  **가림 없음**(그 픽셀의 렌더 depth ≈ 점까지 수직거리; 더 짧으면 팔이 앞을 막은 것).
- 판정: 사이클 최저 가시율(평균 아니라 최저 — 한 순간이라도 가리면 실패, v1 교훈).

실행:
    C:\\isaacsim\\python.bat sim_isaac\\camera_visibility.py
"""

from __future__ import annotations

import sys

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": True})

import numpy as np                                                    # noqa: E402

from _bootstrap import (ROOT, USD_PATH, add_dome_light, align_base_z,  # noqa: E402
                        banner, disable_link_collision, get_stage,
                        load_api, pin_base_to_world, set_arm_drive_gains)

from excavator_core import interface as I                             # noqa: E402
from excavator_core import kinematics as K                            # noqa: E402
from sim_sensors import D435ifSim                                     # noqa: E402

OCC_TOL_M = 0.5      # 렌더 depth 가 점거리보다 이만큼 짧으면 가림으로 판정 (전체스케일)
N_GRID = 12          # 굴착영역 격자 한 변


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def look_at_R(cam_pos, target, up=(0.0, 0.0, 1.0)):
    """카메라 축(열=[전방,좌,상])을 world 로. Isaac 'world' 축: +X 광축, +Z 위."""
    f = np.asarray(target, float) - np.asarray(cam_pos, float)
    f /= (np.linalg.norm(f) + 1e-9)
    y = np.cross(up, f); y /= (np.linalg.norm(y) + 1e-9)
    z = np.cross(f, y)
    return np.column_stack([f, y, z])


def R_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = (R[2, 1] - R[1, 2]) / (4 * w + 1e-9)
    y = (R[0, 2] - R[2, 0]) / (4 * w + 1e-9)
    z = (R[1, 0] - R[0, 1]) / (4 * w + 1e-9)
    return np.array([w, x, y, z])


def main() -> int:
    banner("CP3 — 사이클 굴착영역 가시율")
    d = np.load(ROOT / "demos" / f"{I.REFERENCE_DEMO}.npz")
    acts = d["acts"].astype(np.float64)
    obs = d["obs"].astype(np.float64)
    loaded = obs[:, I.DEMO_OBS_LAYOUT["is_loaded"]].ravel()
    # 인식 필요 구간 = 적재 전(파일에 접근·굴착). 덤프 스윙은 제외.
    perceive = loaded < 0.5
    T = len(acts)
    print(f"  인식 필요 구간(is_loaded=0): t=0~{int(np.argmax(loaded > 0.5)) - 1} "
          f"({perceive.sum()}/{T} 프레임)")

    api = load_api()
    world = api["World"](stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    add_dome_light(get_stage(), intensity=2000)
    pp = "/World/excavator"
    api["add_reference_to_stage"](usd_path=str(USD_PATH), prim_path=pp)
    disable_link_collision(get_stage(), "base_link")
    align_base_z(get_stage(), pp, f"{pp}/base_link", I.BASE_Z_V1)
    pin_base_to_world(get_stage(), f"{pp}/base_link")
    set_arm_drive_gains(get_stage(), I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        I.DRIVE_MAX_FORCE, I.DRIVE_MAX_VELOCITY)

    base = np.array([0.0, 0.0, I.BASE_Z_V1])
    cab_origin = base + I.P_CAB                      # cab 회전 피벗
    geom = K.geom_from_scene(base)

    # 굴착영역 = 버킷이 **낮게 파는** 구간의 지면 발자국(덤프 스윙 제외)
    tip = K.forward(acts, geom)
    dig = tip[tip[:, 2] < 0.60]                                  # tip 이 낮은 = 파는 프레임
    if len(dig) < 3:
        dig = tip
    pad = 0.5
    gx = np.linspace(dig[:, 0].min() - pad, dig[:, 0].max() + pad, N_GRID)
    gy = np.linspace(dig[:, 1].min() - pad, dig[:, 1].max() + pad, N_GRID)
    exc = np.array([[x, y, 0.0] for x in gx for y in gy])       # (N,3) 지면점
    print(f"  굴착영역(파는 발자국) 격자 {len(exc)}점  "
          f"x[{gx[0]:.1f},{gx[-1]:.1f}] y[{gy[0]:.1f},{gy[-1]:.1f}]")

    # 후보별: 카메라 + θ_cab=0 기준 cab-로컬 오프셋/조준
    dig_tip = K.forward(np.array([-0.30, 0.30, 0.50, 0.0]), geom)[0]
    cands = {}
    for m, off in I.CAM_MOUNT_CANDIDATES.items():
        M0 = base + np.array(off)                    # θ=0 world 위치
        L = M0 - cab_origin                          # cab-로컬 오프셋(피벗 기준)
        R0 = look_at_R(M0, dig_tip)                  # θ=0 조준
        cam = D435ifSim(f"{pp}/cam_{m}", position=M0, orientation=R_to_quat(R0))
        cands[m] = dict(cam=cam, L=L, R0=R0)

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    for c in cands.values():
        c["cam"].initialize()
    for _ in range(20):        # depth 어노테이터 워밍업
        world.step(render=True)
    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    AA = api["ArticulationAction"]
    near, far = I.CAM_RANGE_FULLSCALE_M

    def visible_fraction(cam, R):
        """굴착점 중 카메라에 실제로 보이는 비율."""
        cam_pos, _ = cam.cam.get_world_pose()
        cam_pos = np.asarray(cam_pos).ravel()[:3]
        optical = R[:, 0]                            # world 광축
        depth = np.asarray(cam.cam.get_depth(), dtype=np.float32)
        if depth.ndim != 2 or depth.size == 0:
            return np.nan
        H, W = depth.shape
        try:
            uv = np.asarray(cam.cam.get_image_coords_from_world_points(exc))
        except Exception:
            return np.nan
        perp = (exc - cam_pos) @ optical             # 각 점의 수직거리
        vis = 0
        for k in range(len(exc)):
            u, v = uv[k]
            if not (np.isfinite(u) and np.isfinite(v)):
                continue
            u, v = int(round(u)), int(round(v))
            if not (0 <= u < W and 0 <= v < H):      # FOV 밖
                continue
            if not (near <= perp[k] <= far):         # 유효거리 밖
                continue
            dr = depth[v, u]                          # 그 픽셀 앞면 depth
            if np.isfinite(dr) and dr < perp[k] - OCC_TOL_M:
                continue                              # 앞에 뭔가(팔) → 가림
            vis += 1
        return vis / len(exc)

    banner("사이클 재생 + 매 프레임 가시율")
    series = {m: [] for m in cands}
    for t in range(T):
        q = np.asarray(robot.get_joint_positions()).ravel().copy()
        q[arm] = acts[t]
        robot.apply_action(AA(joint_positions=q))
        th = float(acts[t][3])                        # cab 각
        for m, c in cands.items():                    # 카메라를 cab 에 붙여 회전
            R = Rz(th) @ c["R0"]
            pos = cab_origin + Rz(th) @ c["L"]
            c["cam"].cam.set_world_pose(pos, R_to_quat(R), camera_axes="world")
            c["_R"] = R
        world.step(render=True)
        for m, c in cands.items():
            series[m].append(visible_fraction(c["cam"], c["_R"]))
        if t % 12 == 0:
            snap = "  ".join(f"{m[:4]} {series[m][-1]*100:4.0f}%" for m in cands)
            print(f"  t={t:2d} θcab={np.degrees(th):+5.0f}°   {snap}")

    banner("결과 — 인식 구간(is_loaded=0) 기준. 판정: 최저 가시율 최대")
    print(f"  {'후보':14s} {'인식최저':>8s} {'인식평균':>8s} {'전사이클평균':>12s}")
    best = None
    for m in cands:
        s = np.array(series[m]) * 100
        sp = s[perceive]
        pmin, pmean = np.nanmin(sp), np.nanmean(sp)
        print(f"  {m:14s} {pmin:7.1f}% {pmean:7.1f}% {s.mean():11.1f}%")
        if best is None or pmin > best[1]:
            best = (m, pmin)
    print(f"\n  => CP3 후보 중 최선: **{best[0]}** (인식구간 최저 가시율 {best[1]:.1f}%)")
    print("  주의: 후보 위치는 [TODO] 대략값. 최선 후보 주변을 더 촘촘히 스윕할 것.")
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
