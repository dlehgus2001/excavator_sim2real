"""
dig_soil_visible.py — **굴착하면 soil 이 눈에 보이게 움직인다 (RGB-D 로 관측).**  A2.

네 체크포인트: excavator 로 파일을 팔 때 (1) 반력이 작용하고(팔이 저항받고) (2) 흙이 실제로
걷혀 지형이 낮아지는 것을 D435if 로 본다. 우리 층위를 다 잇는다:
  soil.py(FEE)  → 버킷에 저항력 인가 (팔이 힘들어함)
  gridmap.carve → 지나간 자리의 흙 제거 → heightmap 낮춤
  heightmap→mesh→ 그 격자로 **눈에 보이는 지형 mesh** 정점 z 갱신 (soil 이 움직인다)
  D435if        → 파는 전/후 지형을 관측 (인식이 변화를 본다)

파일은 **heightmap 구동 mesh** 다 (survey_pile 의 Cone 은 못 깎는다). 힘·지형이 같은 heightmap
으로 결합: 힘 depth 와 carve 가 둘 다 현재 격자 표면을 기준으로 한다. ⚠️ mesh 는 **렌더링용**
(콜라이더 없음) — 물리 접촉이 아니라 우리 carve 모델을 시각화한 것. real2sim 은 실물 RGB-D 를
이 관측과 비교해 피드백.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\dig_soil_visible.py                 # GUI (라이브로 파임)
    C:\\isaacsim\\python.bat sim_isaac\\dig_soil_visible.py --headless      # 숫자만 + 데이터셋
    C:\\isaacsim\\python.bat sim_isaac\\dig_soil_visible.py --pile-h 1.6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--pile-h", type=float, default=1.5, help="파일 높이(m)")
parser.add_argument("--pile-radius", type=float, default=2.2, help="파일 반경(m)")
parser.add_argument("--loops", type=int, default=3, help="스쿱 반복(파일이 점점 줄어드는 걸 본다)")
parser.add_argument("--spread-deg", type=float, default=6.0,
                    help="스쿱마다 cab 을 이만큼(±) 틀어 다른 위치를 판다")
parser.add_argument("--buffer-sec", type=float, default=5.0,
                    help="시작 후 굴착 전 대기(초) — GUI 카메라 각도 조정용")
parser.add_argument("--dig-fps", type=float, default=5.0,
                    help="굴착 중 RGB-D 프레임 저장 빈도(Hz). 0 이면 전/후만")
parser.add_argument("--no-record", action="store_true", help="RGB-D·힘 로그 저장 안 함")
parser.add_argument("--no-carve", action="store_true",
                    help="흙을 걷지 않는다(지형 고정). 저항이 스트로크 내내 쌓여 "
                         "'굴착의 느낌' 곡선(①)이 매끈하게 나온다. carve(②)와 분리해 재려는 용도.")
args = parser.parse_args()

from isaacsim import SimulationApp                                    # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np                                                    # noqa: E402

from _bootstrap import (ROOT, USD_PATH, _try, add_dome_light,         # noqa: E402
                        align_base_z, banner, get_stage, load_api,
                        pin_base_to_world, set_arm_drive_gains)

from excavator_core import gridmap as GM                             # noqa: E402
from excavator_core import interface as I                            # noqa: E402
from excavator_core import kinematics as K                           # noqa: E402
from excavator_core import png_io as PNG                             # noqa: E402
from excavator_core import rgbd_io as RIO                            # noqa: E402
from excavator_core import soil as SOIL                              # noqa: E402
from excavator_core.trajectory import load_reference                 # noqa: E402
from sim_sensors import D435ifSim                                    # noqa: E402

PARK_ARM = np.array([-0.32, 0.35, 0.91])     # carry 자세 — 전/후 캡처 때 팔을 시야 밖으로


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def look_at_R(cam_pos, target, up=(0.0, 0.0, 1.0)):
    f = np.asarray(target, float) - np.asarray(cam_pos, float)
    f /= (np.linalg.norm(f) + 1e-9)
    left = np.cross(up, f); left /= (np.linalg.norm(left) + 1e-9)
    return np.column_stack([f, left, np.cross(f, left)])


def R_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = (R[2, 1] - R[1, 2]) / (4 * w + 1e-9)
    y = (R[0, 2] - R[2, 0]) / (4 * w + 1e-9)
    z = (R[1, 0] - R[0, 1]) / (4 * w + 1e-9)
    return np.array([w, x, y, z])


def add_pile_mesh(stage, pts, counts, indices, path="/World/pile",
                  color=(0.55, 0.40, 0.25)):
    """heightmap 배열로 UsdGeom.Mesh 생성 (렌더링 전용, 콜라이더 없음)."""
    from pxr import Gf, Sdf, UsdGeom, Vt
    mesh = UsdGeom.Mesh.Define(stage, Sdf.Path(path))
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([int(c) for c in counts]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for i in indices]))
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    mesh.CreateDoubleSidedAttr(True)
    return mesh


def update_pile_mesh(mesh, pts):
    from pxr import Gf, Vt
    mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))


def _intr(cam):
    hf, vf = cam.actual_fov_deg()
    it = RIO.intrinsics_from_fov(I.CAM_RESOLUTION[0], I.CAM_RESOLUTION[1], hf, vf)
    return it


def main() -> int:
    banner(f"dig_soil_visible — 굴착으로 soil 이 파이는 걸 RGB-D 로 관측 (pile h={args.pile_h})")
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
    set_arm_drive_gains(stage, I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        I.DRIVE_MAX_FORCE, I.DRIVE_MAX_VELOCITY)

    base = np.array([0.0, 0.0, I.BASE_Z_V1])
    geom = K.geom_from_scene(base)
    cab_origin = base + I.P_CAB
    axis = geom.base_xyz[:2] + geom.p_cab[:2]

    # ── 파일을 ep_0044 굴착 지점에 놓는다 (버킷이 실제로 파고드는 곳) ──────
    q_ref = load_reference()
    tips = K.forward(q_ref, geom)                       # (T,3)
    kdeep = int(np.argmin(tips[:, 2]))                  # 가장 깊이 박히는 스텝
    pile_xy = tips[kdeep, :2]
    print(f"  파일 중심 = ep_0044 최심 굴착점 xy=({pile_xy[0]:.2f},{pile_xy[1]:.2f})")

    spec = GM.GridSpec.centered(pile_xy, extent_m=8.0, res_m=0.1)
    grid = GM.synthetic_cone(spec, pile_xy, height=args.pile_h,
                             radius=args.pile_radius, ground_z=0.0)
    grid0 = grid.copy()
    pts, counts, idx = GM.heightmap_to_mesh(grid, spec)
    mesh = add_pile_mesh(stage, pts, counts, idx)

    cam = D435ifSim(f"{pp}/cab/cam_d435if")
    RigidPrim, _ = _try([("isaacsim.core.prims", "RigidPrim"),
                         ("omni.isaac.core.prims", "RigidPrim")])
    bucket = RigidPrim(f"{pp}/bucket")

    robot = world.scene.add(api["Articulation"](prim_path=pp, name="excavator"))
    world.reset()
    cam.initialize()
    try:
        bucket.initialize()
    except Exception:
        pass
    names = list(robot.dof_names)
    arm = [next(i for i, n in enumerate(names) if n.startswith(w)) for w in I.JOINT_NAMES]
    AA = api["ArticulationAction"]
    q_full = np.asarray(robot.get_joint_positions()).ravel().copy()

    # 카메라 조준값 (operator_roof 마운트, cab 을 파일 방위로 park). cab 이 자식이라
    # cab 이 움직이면 카메라도 딸려가므로 **캡처 직전마다** 월드 포즈를 다시 건다(survey_pile 방식).
    cab_look = float(np.arctan2(pile_xy[1] - axis[1], pile_xy[0] - axis[0]))
    off = np.array(I.CAM_MOUNT_CANDIDATES["operator_roof"], float)
    cam_pos = cab_origin + Rz(cab_look) @ (base + off - cab_origin)
    look_tgt = np.array([pile_xy[0], pile_xy[1], 0.3])
    cam_R = look_at_R(cam_pos, look_tgt)

    model = SOIL.FEEModel(SOIL.SoilParams())
    render = not args.headless
    dt = 1.0 / I.PHYSICS_HZ
    rep = I.ACTION_REPEAT
    dig_cadence = max(1, round(I.PHYSICS_HZ / max(args.dig_fps, 1e-3))) if args.dig_fps > 0 else 0

    # ── 녹화 세션: 전/후 + 굴착 중 프레임 + 힘 로그 ─────────────────────
    sess = None
    if not args.no_record:
        sess = ROOT / "runs" / "rgbd" / f"dig_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        (sess / "color").mkdir(parents=True, exist_ok=True)
        (sess / "depth").mkdir(parents=True, exist_ok=True)
        it0 = _intr(cam); it0["scale_note"] = "sim=SCALE_V1(full)"
        (sess / "intrinsics.json").write_text(json.dumps(it0, indent=2), encoding="utf-8")

    def save_frame(name, fr, pos, R, q):
        if sess is None:
            return
        PNG.write_rgb8(sess / "color" / f"{name}.png", fr.rgb)
        PNG.write_gray16(sess / "depth" / f"{name}.png", RIO.encode_depth_mm(fr.depth))
        line = {"name": name, "cam_pos": [float(v) for v in pos],
                "cam_fwd": [float(v) for v in R[:, 0]], "cam_left": [float(v) for v in R[:, 1]],
                "cam_up": [float(v) for v in R[:, 2]], "q": [float(v) for v in q],
                "color": f"color/{name}.png", "depth": f"depth/{name}.png"}
        with open(sess / "frames.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")

    def read_efforts():
        """관절 액추에이터 토크(유압 실린더력 대응) [boom,stick,bucket,cab] 또는 None."""
        for attr in ("get_measured_joint_efforts", "get_applied_joint_efforts"):
            fn = getattr(robot, attr, None)
            if callable(fn):
                try:
                    return np.asarray(fn()).ravel()[arm]
                except Exception:
                    continue
        return None

    dig_log = []       # 매 스텝: soil |F|, depth, 관절 액추에이터 토크 (촉각/반력 축 데이터)

    def park_and_capture(tag):
        q_full[arm] = np.array([*PARK_ARM, cab_look])
        robot.set_joint_positions(q_full)
        for _ in range(20):
            robot.apply_action(AA(joint_positions=q_full)); world.step(render=render)
        cam.cam.set_world_pose(cam_pos, R_to_quat(cam_R), camera_axes="world")
        for _ in range(3):
            world.step(render=render)
        fr = cam.read()
        it = _intr(cam)
        pcl = GM.deproject_intrinsics(fr.depth, it["fx"], it["fy"], it["cx"], it["cy"],
                                      cam_pos, cam_R[:, 0], cam_R[:, 1], cam_R[:, 2], stride=2)
        chain = K.arm_joint_positions(np.array([*PARK_ARM, cab_look]), geom)
        pcl = GM.drop_robot_points(pcl, chain, radius=0.8)
        g_obs, _ = GM.heightmap(pcl, spec)
        pile = GM.detect_pile(g_obs, spec, ground_z=0.0, min_height_m=0.4, axis_xy=axis,
                              min_r_m=I.MACHINE_FOOTPRINT_R_M, max_r_m=12.0)
        obs_h = pile.height if pile is not None else float("nan")
        print(f"  [{tag}] 카메라 관측 파일 높이 = {obs_h:.2f} m  (depth 유효 {100*fr.coverage():.0f}%)")
        save_frame(tag, fr, cam_pos, cam_R, np.array([*PARK_ARM, cab_look]))
        return fr, obs_h

    # ── 시작 버퍼 (GUI 카메라 각도 조정용) ──────────────────────────────
    if render and args.buffer_sec > 0:
        banner(f"{args.buffer_sec:.0f}초 버퍼 — GUI 카메라 각도를 조정하세요 (파일 전체가 보인다)")
        t0 = time.time()
        while time.time() - t0 < args.buffer_sec:
            world.step(render=True)

    # ── survey 전 ──────────────────────────────────────────────────────
    banner("굴착 전 관측")
    fr_before, h_obs_before = park_and_capture("before")

    # ── 굴착: 힘 인가 + carve + mesh 갱신 (라이브) ───────────────────────
    banner(f"굴착 x{args.loops} (soil 힘 + 지형 carve, GUI 에서 파이는 게 보인다)")
    removed_total = 0.0
    frame_i = 0
    nstep = 0
    # 스쿱마다 cab 을 다른 방위로 틀어 파일의 다른 자리를 판다 (±spread 균등 분포)
    if args.loops > 1:
        cab_offsets = np.radians(np.linspace(-args.spread_deg, args.spread_deg, args.loops))
    else:
        cab_offsets = np.zeros(1)
    for loop in range(args.loops):
        q_loop = q_ref.copy()
        q_loop[:, 3] = q_loop[:, 3] + cab_offsets[loop]     # cab 방위 오프셋 (index 3)
        q_full[arm] = q_loop[0]
        robot.set_joint_positions(q_full)
        for _ in range(20):
            robot.apply_action(AA(joint_positions=q_full)); world.step(render=render)
        prev_tip = K.forward(q_loop[0][None], geom)[0]
        print(f"  loop {loop+1}: cab 오프셋 {np.degrees(cab_offsets[loop]):+.1f}°")
        for k in range(len(q_loop) - 1):
            a, b = q_loop[k], q_loop[k + 1]
            for s in range(rep):
                q_cmd = a + (s + 1) / rep * (b - a)
                q_full[arm] = q_cmd
                robot.apply_action(AA(joint_positions=q_full))
                q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]
                tip = K.forward(q_now[None], geom)[0]
                v_est = (tip - prev_tip) / dt
                prev_tip = tip
                # 현재 격자 표면을 기준으로 depth (힘·carve 공통)
                ij = spec.world_to_cell(tip[:2])
                surf = 0.0
                if 0 <= ij[0] < spec.n and 0 <= ij[1] < spec.n:
                    surf = float(grid[ij[0], ij[1]])
                depth = max(0.0, surf - tip[2])
                soilF = 0.0
                if depth > 0.0:
                    chain = K.arm_joint_positions(q_now, geom)
                    bl = chain[4] - chain[3]
                    rake = float(np.clip(np.arcsin(np.clip(
                        abs(bl[2]) / (np.linalg.norm(bl) + 1e-9), 0, 1)),
                        np.radians(5), np.radians(85)))
                    st = SOIL.ContactState(p=tip, v=v_est, rake_rad=rake,
                                           width=I.BUCKET_WIDTH_M, ground_z=surf)
                    w = model.wrench(st)
                    soilF = float(w.magnitude)
                    if soilF > 1.0:
                        bucket.apply_forces_and_torques_at_pos(
                            forces=w.force[None, :], positions=tip[None, :], is_global=True)
                    # carve: 버킷 발자국의 흙을 tip 높이까지 걷어냄 (--no-carve 면 지형 고정)
                    if not args.no_carve:
                        grid, rem = GM.carve_bucket(grid, spec, tip[:2], tip[2],
                                                    radius=0.5 * I.BUCKET_WIDTH_M)
                        removed_total += rem
                cap = bool(dig_cadence) and (sess is not None) and (nstep % dig_cadence == 0)
                if cap:            # 굴착 장면 캡처 — 카메라를 고정 파일뷰로 재설정
                    cam.cam.set_world_pose(cam_pos, R_to_quat(cam_R), camera_axes="world")
                world.step(render=render)
                eff = read_efforts()
                dig_log.append({
                    "loop": loop, "t": round(nstep * dt, 4),
                    "tip": [round(float(v), 4) for v in tip], "depth": round(float(depth), 4),
                    "soil_F": round(soilF, 1),
                    "eff_boom": None if eff is None else round(float(eff[0]), 1),
                    "eff_stick": None if eff is None else round(float(eff[1]), 1),
                    "eff_bucket": None if eff is None else round(float(eff[2]), 1),
                    "eff_cab": None if eff is None else round(float(eff[3]), 1)})
                if cap:
                    save_frame(f"dig_{frame_i:04d}", cam.read(), cam_pos, cam_R, q_now)
                    frame_i += 1
                nstep += 1
            if k % rep == 0:                  # ~10 Hz 로 mesh 갱신 (라이브로 파임)
                pts, _, _ = GM.heightmap_to_mesh(grid, spec)
                update_pile_mesh(mesh, pts)
        pts, _, _ = GM.heightmap_to_mesh(grid, spec)
        update_pile_mesh(mesh, pts)
        seg = [r for r in dig_log if r["loop"] == loop]
        peakF = max((r["soil_F"] for r in seg), default=0.0)

        def _pk(key, seg=seg):
            vals = [abs(r[key]) for r in seg if r[key] is not None]
            return max(vals) if vals else float("nan")
        print(f"  loop {loop+1}/{args.loops} 완료 — 누적 제거 {removed_total:.3f} m³, "
              f"격자 최고 {float(grid.max()):.2f} m")
        print(f"    저항 peak |F|={peakF:.0f} N  |  액추에이터 토크 peak(N·m) "
              f"boom={_pk('eff_boom'):.0f} stick={_pk('eff_stick'):.0f} bucket={_pk('eff_bucket'):.0f}")

    # ── survey 후 ──────────────────────────────────────────────────────
    banner("굴착 후 관측")
    fr_after, h_obs_after = park_and_capture("after")

    # ── 결과 ──────────────────────────────────────────────────────────
    banner("결과 — soil 이 움직였는가")
    truth_before = float(grid0.max())
    truth_after = float(grid.max())
    pile_vol0 = float(np.clip(grid0, 0, None).sum()) * spec.res_m ** 2
    print(f"  제거 부피(carve) = {removed_total:.3f} m³   (초기 파일 부피 {pile_vol0:.3f} m³)")
    print(f"  격자 최고높이:  굴착 전 {truth_before:.2f} m → 후 {truth_after:.2f} m  "
          f"(Δ {truth_before - truth_after:+.2f})")
    print(f"  카메라 관측높이: 굴착 전 {h_obs_before:.2f} m → 후 {h_obs_after:.2f} m  "
          f"(Δ {h_obs_before - h_obs_after:+.2f})")
    print("  → 관측 Δ 가 격자 Δ 를 따라가면, D435if 가 carve 로 낮아진 지형을 실제로 본 것.")

    # 힘 로그 저장 (촉각/반력 축 데이터: 매 스텝 저항 + 관절 액추에이터 토크)
    if sess is not None:
        with open(sess / "forces.jsonl", "w", encoding="utf-8") as f:
            for r in dig_log:
                f.write(json.dumps(r) + "\n")
        allF = [r["soil_F"] for r in dig_log]
        print(f"  저장: {sess}")
        print(f"    RGB-D 프레임 {frame_i}장(굴착중) + before/after  |  "
              f"forces.jsonl {len(dig_log)}행 (저항·관절토크)")
        print(f"    저항 |F| 전체 peak {max(allF, default=0):.0f} N / 평균 "
              f"{np.mean([f for f in allF if f > 0]) if any(f > 0 for f in allF) else 0:.0f} N (관입 중)")
    elif read_efforts() is None:
        print("  ⚠️ 관절 액추에이터 토크 API 미노출 — forces 로그에 eff_* 가 None")

    if render:
        banner("GUI 유지 — 창 닫으면 종료")
        while simulation_app.is_running():
            world.step(render=True)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
