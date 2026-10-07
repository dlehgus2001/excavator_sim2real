"""
base_reaction_probe.py — **굴착 반력이 기체(base)에 걸리는 하중을 sim 에서 읽는다.**

soil_dig 은 지반 저항을 버킷에 인가했다. 그 반력 −F 는 버킷→스틱→붐→cab→base 로 팔을
타고 올라가 기체 전체를 움직이려 든다([32]④). 이 probe 는 그 **base 반력**을 6.0.1 에서
어떻게 읽는지 찾고, soil OFF 기준선 대비 **순수 지반 유발 반력**을 뽑는다.

기체는 pin 으로 안정하게 고정한 채 둔다(찢김·낙하 없이) — pin/관절이 기체를 붙잡느라 내는
반력이 곧 base 반력이다. 세 신호를 항상 출력한다(하나는 반드시 잡힌다):
  1) get_measured_joint_forces() — 관절별 반력(붐관절 = 팔이 몸통에 거는 지렛대 하중)
  2) 루트/base_link 반력(있으면)
  3) base_link 월드 자세 드리프트 — pin 이 버티면 ~0, 이 자체가 sanity check

판단(힘 계산)은 순수 core(soil.FEE/RFT). 여기는 Isaac 껍데기 + 반력 읽기.

⚠️ base 고정을 **푸는**(진짜 기울임) 실험은 다음 단계 — free base 는 낙하·구름 안정화가
   필요하다(CLAUDE.md pin_base_to_world 경고). 이 probe 는 먼저 **반력의 크기**를 확정한다.

실행:
    C:\\isaacsim\\python.bat sim_isaac\\base_reaction_probe.py                 # GUI, RFT
    C:\\isaacsim\\python.bat sim_isaac\\base_reaction_probe.py --model fee     # FEE 비교
    C:\\isaacsim\\python.bat sim_isaac\\base_reaction_probe.py --headless      # 숫자만
    C:\\isaacsim\\python.bat sim_isaac\\base_reaction_probe.py --ground-z 0.9
"""

from __future__ import annotations

import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--model", choices=["fee", "rft"], default="rft",
                    help="주입 힘 model. base 기울임엔 rft(3D+lift), 굴착부하 비교엔 fee")
parser.add_argument("--ground-z", type=float, default=0.9, help="토양 표면 world z (m)")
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
from excavator_core.kinematics import _ry, _rz                       # noqa: E402
from excavator_core.trajectory import load_reference                 # noqa: E402


def blade_rake(q, geom):
    chain = K.arm_joint_positions(q, geom)
    v = chain[4] - chain[3]
    n = np.linalg.norm(v) + 1e-9
    return float(np.clip(np.arcsin(np.clip(abs(v[2]) / n, 0.0, 1.0)),
                         np.radians(5), np.radians(85)))


def read_reaction(robot):
    """관절 반력 배열을 버전 무관하게 읽는다. (array 또는 None, 소스문자열)."""
    for attr in ("get_measured_joint_forces",):
        fn = getattr(robot, attr, None)
        if callable(fn):
            try:
                v = np.asarray(fn())
                return v, attr
            except Exception as e:
                return None, f"{attr}() 예외 {type(e).__name__}"
    view = getattr(robot, "_articulation_view", None)
    if view is not None:
        fn = getattr(view, "get_measured_joint_forces", None)
        if callable(fn):
            try:
                return np.asarray(fn()), "_articulation_view.get_measured_joint_forces"
            except Exception as e:
                return None, f"view 예외 {type(e).__name__}"
    return None, "없음"


def base_pose(robot, stage, base_path):
    """base_link 월드 (pos3, quat4) — pin 이 버티는지 sanity."""
    fn = getattr(robot, "get_world_pose", None)
    if callable(fn):
        try:
            p, q = fn()
            return np.asarray(p).ravel(), np.asarray(q).ravel()
        except Exception:
            pass
    try:
        from pxr import Usd, UsdGeom
        m = UsdGeom.Xformable(stage.GetPrimAtPath(base_path)).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default())
        return np.asarray(m.ExtractTranslation()), None
    except Exception:
        return None, None


def main() -> int:
    banner(f"base_reaction_probe — 굴착 반력이 base 에 거는 하중 ({args.model.upper()}, "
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
    set_arm_drive_gains(stage, I.DRIVE_STIFFNESS, I.DRIVE_DAMPING,
                        I.DRIVE_MAX_FORCE, I.DRIVE_MAX_VELOCITY)

    base = np.array([0.0, 0.0, I.BASE_Z_V1])
    geom = K.geom_from_scene(base)
    base_ground = np.array([0.0, 0.0, 0.0])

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

    # ── 반력 API 탐색 (probe) ─────────────────────────────────────────
    banner("반력 API 탐색")
    react_methods = [m for m in dir(robot)
                     if any(k in m.lower() for k in ("measured", "reaction", "incoming"))
                     or ("force" in m.lower() and "get" in m.lower())]
    print(f"  후보 메서드: {react_methods}")
    body_names = getattr(robot, "body_names", None)
    print(f"  body_names: {body_names}")
    print(f"  dof_names : {names}")
    r0, src = read_reaction(robot)
    print(f"  read_reaction 소스: {src}")
    if r0 is not None:
        print(f"    shape={r0.shape}  (관절/링크 × 6[fx,fy,fz,tx,ty,tz] 로 추정)")

    model = SOIL.FEEModel(SOIL.SoilParams()) if args.model == "fee" \
        else SOIL.RFTModel(SOIL.SoilParams())

    # 참고: 반력배열은 링크순(11행)이지 dof순(8)이 아니다 — 행↔링크 매핑은 표로 확인.

    q_ref = load_reference()
    T = len(q_ref)
    render = not args.headless
    dt = 1.0 / I.PHYSICS_HZ
    rep = I.ACTION_REPEAT

    def run_phase(apply_soil):
        """한 번 재생. 링크별 반력 peak norm(force·torque), 주입힘, base 드리프트를 모은다."""
        q_full[arm] = q_ref[0]
        robot.set_joint_positions(q_full)
        for _ in range(30):
            robot.apply_action(AA(joint_positions=q_full)); world.step(render=render)
        p0, _ = base_pose(robot, stage, f"{pp}/base_link")
        r0, _ = read_reaction(robot)
        nrows = r0.shape[0] if (r0 is not None and r0.ndim == 2) else 0
        series = []                       # 스텝별 반력 (nrows,6) — 두 phase 정렬 차분용
        tip_F_peak = 0.0; base_drift = 0.0
        for k in range(T - 1):
            a, b = q_ref[k], q_ref[k + 1]
            for s in range(rep):
                q_cmd = a + (s + 1) / rep * (b - a)
                q_full[arm] = q_cmd
                robot.apply_action(AA(joint_positions=q_full))
                q_now = np.asarray(robot.get_joint_positions()).ravel()[arm]
                tip = K.forward(q_now[None], geom)[0]
                v_est = (tip - prev_tip[0]) / dt
                prev_tip[0] = tip
                depth = max(0.0, args.ground_z - tip[2])
                if apply_soil and depth > 0.0:
                    rake = blade_rake(q_now, geom)
                    if args.model == "fee":
                        st = SOIL.ContactState(p=tip, v=v_est, rake_rad=rake,
                                               width=I.BUCKET_WIDTH_M, ground_z=args.ground_z)
                    else:
                        R = _rz(q_now[3]) @ _ry(q_now[0]) @ _ry(q_now[1]) @ _ry(q_now[2])
                        st = SOIL.ContactState(p=tip, v=v_est, R=R, omega=np.zeros(3),
                                               rake_rad=rake, width=I.BUCKET_WIDTH_M,
                                               blade_len=I.BUCKET_BLADE_LEN_M,
                                               ground_z=args.ground_z)
                    w = model.wrench(st)
                    if w.magnitude > 1.0:
                        bucket.apply_forces_and_torques_at_pos(
                            forces=w.force[None, :], positions=tip[None, :], is_global=True)
                        tip_F_peak = max(tip_F_peak, w.magnitude)
                world.step(render=render)
                r, _ = read_reaction(robot)
                if r is not None and r.ndim == 2 and r.shape[0] == nrows and nrows:
                    series.append(np.asarray(r, dtype=float).copy())
                else:
                    series.append(np.zeros((nrows, 6)))
                p, _ = base_pose(robot, stage, f"{pp}/base_link")
                if p0 is not None and p is not None:
                    base_drift = max(base_drift, float(np.linalg.norm(p - p0)))
        return np.asarray(series), tip_F_peak, base_drift

    prev_tip = [K.forward(np.asarray(robot.get_joint_positions()).ravel()[arm][None], geom)[0]]

    banner("phase 1/2 — soil OFF (기준선: 중력·관성만)")
    S_off, _, drift_off = run_phase(False)
    prev_tip[0] = K.forward(np.asarray(robot.get_joint_positions()).ravel()[arm][None], geom)[0]
    banner(f"phase 2/2 — soil ON ({args.model.upper()})")
    S_on, tipF, drift_on = run_phase(True)

    # ── 결과 ──────────────────────────────────────────────────────────
    banner("결과 — 순수 지반 유발 base 반력")
    print(f"  주입 저항 tip 최대 |F| = {tipF:.0f} N")
    if S_off.size and S_off.ndim == 3:
        n = min(len(S_off), len(S_on))
        off, on = S_off[:n], S_on[:n]                    # (n, rows, 6) 스텝 정렬
        grav_F = np.linalg.norm(off[:, :, :3], axis=2).max(0)   # 행별 중력몫 peak
        # 스텝 정렬 벡터 차분 → 중력 상쇄, 순수 지반 반력
        dF_t = np.linalg.norm(on[:, :, :3] - off[:, :, :3], axis=2)  # (n, rows)
        dT_t = np.linalg.norm(on[:, :, 3:] - off[:, :, 3:], axis=2)
        soilF = dF_t.max(0); soilT = dT_t.max(0)         # 행별 순수 지반 반력 peak
        rows = grav_F.size
        print(f"  링크별 incoming-joint 반력 ({rows}행, 스텝정렬 차분 = 중력 제거):")
        print(f"    {'row':>3} {'중력몫|F|N':>11} {'지반ΔF N':>10} {'지반ΔT Nm':>11}")
        for i in range(rows):
            mark = "  <== 최대 지반ΔF" if i == int(np.argmax(soilF)) else ""
            print(f"    {i:>3} {grav_F[i]:>11.0f} {soilF[i]:>10.0f} {soilT[i]:>11.0f}{mark}")
        im = int(np.argmax(soilF))
        print(f"  ── 지반 반력이 가장 크게 들어가는 곳 = row {im} ──")
        print(f"    순수 지반 ΔF={soilF[im]:.0f} N,  ΔT={soilT[im]:.0f} N·m   "
              f"(주입 tip |F| {tipF:.0f} N 과 대조)")
        print(f"    바퀴/cab 행(중력몫 작은 행)의 지반ΔF ~0 이면 하중이 팔→몸통으로만 흐른다는 뜻.")
    else:
        print("  ⚠️ 반력 배열 못 읽음 — 대안 필요(articulation_view / PhysX force sensor / free-base)")
    print(f"  base_link 드리프트: soil OFF {drift_off*1000:.2f} mm / soil ON {drift_on*1000:.2f} mm")
    print("    (pin 이 버티면 ~0. 크면 pin 이 밀리는 것 = 반력이 실제로 기체를 움직임)")

    banner("해석 기준값 (headless base_reaction_calc, ground_z 0.9)")
    if args.model == "fee":
        print("  FEE: base 순 반력 34.8 kN,  base 전복모멘트 13.5 kN·m (대부분 yaw)")
    else:
        print("  RFT: base 순 반력 32.1 kN,  base 전복모멘트 114.7 kN·m (3D 기울임 하중)")
    print("  ↑ sim 이 읽은 붐관절 Δ 와 크기 자릿수가 맞아야 한다.")

    if render:
        banner("GUI 유지 — 창 닫으면 종료")
        while simulation_app.is_running():
            world.step(render=True)
    return 0


if __name__ == "__main__":
    code = main()
    simulation_app.close()
    sys.exit(code)
