"""
test_core.py — Isaac Sim 없이 전부 통과해야 한다.

    python -m pytest tests/ -q          (또는)   python tests/test_core.py

이 파일이 프로젝트의 경계선이다. CI 가 없어도 이 규칙이 3층 분리를 지켜준다.
"""

from __future__ import annotations

import ast
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from excavator_core import interface as I           # noqa: E402
from excavator_core import kinematics as K          # noqa: E402
from excavator_core import sensors as S             # noqa: E402
from excavator_core import trajectory as TR         # noqa: E402
from excavator_core import planner as PL            # noqa: E402
from excavator_core import gridmap as GM             # noqa: E402
from excavator_core import png_io as PNG             # noqa: E402
from excavator_core import rgbd_io as RIO            # noqa: E402
from excavator_core import bc_dataset as BC          # noqa: E402
from excavator_core import soil as SOIL              # noqa: E402
from excavator_core import gap as GAP                 # noqa: E402
from excavator_core.agent import DigCycleAgent      # noqa: E402
from excavator_core.controller import JointController, ValveModel  # noqa: E402
from excavator_core.estimator import azimuth_of, estimate          # noqa: E402

FORBIDDEN = ("isaacsim", "isaaclab", "omni", "pxr", "carb", "torch")


# ─────────────────────────────────────────────────────────────────────
def test_no_isaac_imports():
    """excavator_core 는 Isaac 계열을 import 하지 않는다 (골든 룰 1)."""
    bad = []
    for py in (ROOT / "excavator_core").rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                if m.split(".")[0] in FORBIDDEN:
                    bad.append(f"{py.name}: {m}")
    assert not bad, f"excavator_core 에 금지된 import: {bad}"


def test_joint_limits_consistent():
    """관절 한계 배열이 이름 순서와 맞고 lo < hi 다."""
    assert len(I.JLIM_LO) == len(I.JLIM_HI) == I.N_JOINTS
    assert np.all(I.JLIM_LO < I.JLIM_HI)
    q = np.array([10.0, -10.0, 10.0, -10.0])
    assert np.allclose(I.clamp_joints(q), np.array([I.JLIM_HI[0], I.JLIM_LO[1],
                                                    I.JLIM_HI[2], I.JLIM_LO[3]]))


def test_link_lengths_from_urdf():
    """URDF 에서 파생된 링크 길이가 기대값과 맞는다."""
    assert abs(I.L_BOOM - 4.571) < 1e-3
    assert abs(I.L_STICK - 3.158) < 1e-3


# ─────────────────────────────────────────────────────────────────────
def _load_demo():
    npz = ROOT / "demos" / f"{I.REFERENCE_DEMO}.npz"
    if not npz.exists():
        return None
    return np.load(npz)


def test_fk_matches_recorded_demo():
    """**핵심 회귀 테스트.**

    FK 로 계산한 tip 이 v1 시뮬이 기록한 버킷 좌표와 일치해야 한다.
    잔차 실측 = 평균 2e-6 m. 여기가 깨지면 기하 상수가 오염된 것이다.
    """
    d = _load_demo()
    if d is None:
        return  # 데모 없으면 건너뜀
    obs = d["obs"].astype(np.float64)
    q = obs[:, I.DEMO_OBS_LAYOUT["joint_pos"]]
    rec = obs[:, I.DEMO_OBS_LAYOUT["tip_world"]]
    tip = K.forward(q, K.GEOM_V1)
    err = np.linalg.norm(tip - rec, axis=1)
    assert err.max() < 1e-4, f"FK 불일치: 최대 {err.max():.6f} m"


def test_ik_roundtrip():
    """IK(FK(q)) 가 원래 tip 을 되찾는다."""
    d = _load_demo()
    if d is None:
        return
    obs = d["obs"].astype(np.float64)
    q = obs[:, I.DEMO_OBS_LAYOUT["joint_pos"]][::7]     # 8 개만 표본
    tips = K.forward(q, K.GEOM_V1)
    q_ik, res = K.inverse_path(tips, geom=K.GEOM_V1)
    tips2 = K.forward(q_ik, K.GEOM_V1)
    err = np.linalg.norm(tips2 - tips, axis=1)
    assert err.max() < 5e-3, f"IK 왕복 오차 최대 {err.max():.4f} m (잔차 {res.max():.4f})"


def test_cylindrical_matches_measured_range():
    """tip 원통좌표 범위가 interface 에 적어둔 실측 범위와 일치한다."""
    d = _load_demo()
    if d is None:
        return
    obs = d["obs"].astype(np.float64)
    q = obs[:, I.DEMO_OBS_LAYOUT["joint_pos"]]
    rtz = K.tip_cylindrical(q, K.GEOM_V1)
    assert abs(rtz[:, 0].min() - I.TIP_R_RANGE[0]) < 0.02
    assert abs(rtz[:, 0].max() - I.TIP_R_RANGE[1]) < 0.02
    assert abs(rtz[:, 2].min() - I.TIP_Z_RANGE[0]) < 0.02


def test_trajectory_reconstruction_exact_at_full_k():
    """전체 k 에서 재구성이 원본과 정확히 일치해야 한다 (파라미터화의 무결성).

    keyframes(k=T) / dct(k=T) / pca_joint(k=4) 는 정보 손실이 없어야 한다.
    """
    if not TR._DEMO_NPZ or not pathlib.Path(TR._DEMO_NPZ).exists():
        return
    q = TR.load_reference()
    T = len(q)
    assert TR.tip_rms(TR.reconstruct_keyframes(q, T), q) < 1e-9
    assert TR.tip_rms(TR.reconstruct_dct(q, T), q) < 1e-9
    assert TR.tip_rms(TR.reconstruct_pca_joint(q, 4), q) < 1e-9


def test_trajectory_more_params_help():
    """파라미터를 늘리면 재구성이 개선된다.

    보장되는 불변식은 **관절공간** MSE 의 단조 비증가다 (DCT 는 nested 기저).
    tip RMS 는 tip 이 관절의 비선형 함수라 엄밀 단조가 아니다 — 실제로 k=19→20 에서
    미세하게 튄다. 이 자체가 CP2 의 발견 중 하나(비선형성이 오차를 재분배)라, 테스트는
    보장된 관절 MSE 단조성 + tip 의 전반적 급감만 확인한다.
    """
    if not TR._DEMO_NPZ or not pathlib.Path(TR._DEMO_NPZ).exists():
        return
    q = TR.load_reference()
    jmse = [float(((TR.reconstruct_dct(q, k) - q) ** 2).mean()) for k in range(1, 25)]
    assert all(jmse[i + 1] <= jmse[i] + 1e-12 for i in range(len(jmse) - 1)), \
        "관절공간 DCT MSE 는 k 증가 시 단조 비증가여야 한다"
    tip_lo = TR.tip_rms(TR.reconstruct_dct(q, 1), q)
    tip_hi = TR.tip_rms(TR.reconstruct_dct(q, 24), q)
    assert tip_lo > 1.0 and tip_hi < 0.2 * tip_lo, \
        "거친 동작이라 저k tip 오차가 크고 고k 로 크게 줄어야 한다"


def test_sensor_contract_shapes():
    """센서 계약이 형식을 강제한다 (sim/실물이 어긋나지 않게 하는 장치)."""
    js = S.JointState(q=[0.1, 0.2, 0.3, 0.4], qd=[0, 0, 0, 0], t=1.0)
    assert js.q.shape == (4,) and js.as_dict()["boom"] == 0.1
    try:
        S.JointState(q=[0.1, 0.2], qd=[0, 0, 0, 0])   # 잘못된 길이는 거부
        raise AssertionError("길이 검증 실패")
    except ValueError:
        pass
    imu = S.ImuReading(lin_accel=[0, 0, 9.81], ang_vel=[0, 0, 0], quat=[1, 0, 0, 0])
    assert imu.lin_accel.shape == (3,) and imu.quat.shape == (4,)


def test_sensor_physics_helpers():
    """IMU 해석 헬퍼: 정지 중력 판정 + 기울기."""
    level = S.ImuReading(lin_accel=[0, 0, 9.81], ang_vel=[0, 0, 0], quat=[1, 0, 0, 0])
    assert S.imu_gravity_ok(level)
    assert S.imu_tilt_deg(level) < 1.0
    tilted = S.ImuReading(lin_accel=[9.81 * np.sin(np.radians(30)), 0,
                                     9.81 * np.cos(np.radians(30))],
                          ang_vel=[0, 0, 0], quat=[1, 0, 0, 0])
    assert abs(S.imu_tilt_deg(tilted) - 30.0) < 1.0
    assert not S.imu_gravity_ok(S.ImuReading(lin_accel=[0, 0, 0], ang_vel=[0, 0, 0],
                                             quat=[1, 0, 0, 0]))


# ─────────────────────────────────────────────────────────────────────
#  Sim2Real 자율 파이프라인 (estimator → planner → controller → agent)
# ─────────────────────────────────────────────────────────────────────
def test_estimator_from_contract():
    """센서 계약 → RobotState. tip 은 FK 와 일치, 기울기는 IMU 에서."""
    q = np.array([-0.1, 0.3, 0.5, -0.2])
    frame = S.SensorFrame(
        joints=S.JointState(q=q, qd=np.zeros(4)),
        imu=S.ImuReading(lin_accel=[9.81 * np.sin(np.radians(5)), 0,
                                    9.81 * np.cos(np.radians(5))],
                         ang_vel=[0, 0, 0], quat=[1, 0, 0, 0]))
    st = estimate(frame)
    assert np.allclose(st.tip_xyz, K.forward(q)[0])
    assert abs(st.bucket_pitch - float(K.bucket_pitch(q)[0])) < 1e-9
    assert abs(st.base_tilt_deg - 5.0) < 0.5


def test_controller_rate_and_deadband():
    """밸브 모델: 속도 제한 + 데드밴드 + 한계 clamp."""
    ctl = JointController(ValveModel(max_rate=1.0, deadband=0.05))
    q_now = np.zeros(4)
    q_cmd = ctl.command(q_now, np.array([10.0, 0.0, 0.0, 0.0]), dt=0.1)
    assert abs(q_cmd[0] - 0.1) < 1e-9                 # 1.0 rad/s * 0.1 s 로 제한
    # 데드밴드 안(0.02<0.05)은 정지
    q_cmd2 = ctl.command(np.zeros(4), np.array([0.02, 0.02, 0.02, 0.02]), dt=0.1)
    assert np.allclose(q_cmd2, 0.0)
    # 한계 밖 목표도 명령은 한계 안
    q_far = ctl.command(I.JLIM_HI.copy(), I.JLIM_HI + 5.0, dt=10.0)
    assert np.all(q_far <= I.JLIM_HI + 1e-9)


def test_planner_reproduces_demo_arm():
    """데모 방위로 재타겟하면 팔 채널은 데모 그대로여야 한다(shape 보존)."""
    if not TR._DEMO_NPZ or not pathlib.Path(TR._DEMO_NPZ).exists():
        return
    q = TR.load_reference()
    ref = PL.build_reference(PL.DEMO_PILE_AZ, PL.DEMO_DROP_AZ)
    assert np.allclose(ref.q_ref[:, :3], q[:, :3])    # boom/stick/bucket 불변
    # 국면 라벨이 순서대로 존재
    seen = [p for i, p in enumerate(ref.phases) if i == 0 or ref.phases[i - 1] != p]
    assert seen == [PL.Phase.APPROACH, PL.Phase.SCOOP, PL.Phase.SWING, PL.Phase.DUMP]


def test_planner_retargets_azimuth():
    """파일/하역 방위를 바꾸면 cab 채널이 따라간다."""
    if not TR._DEMO_NPZ or not pathlib.Path(TR._DEMO_NPZ).exists():
        return
    ref = PL.build_reference(0.0, np.radians(120))
    # 스쿱 구간 cab ≈ 0, 하역 구간 cab ≈ 120°
    ph = ref.phases
    scoop = [i for i, p in enumerate(ph) if p == PL.Phase.SCOOP]
    dump = [i for i, p in enumerate(ph) if p == PL.Phase.DUMP]
    assert abs(ref.q_ref[scoop, 3].mean()) < 1e-6
    assert abs(ref.q_ref[dump, 3].mean() - np.radians(120)) < 1e-6


def test_agent_completes_cycle_isaacless():
    """**자동화 핵심 회귀.** 이상화 plant 로 자율 사이클이 유한 스텝에 완료되고,
    국면이 순서대로 전이하며, 재타겟 방위로 스쿱·하역한다. Isaac 불필요."""
    if not TR._DEMO_NPZ or not pathlib.Path(TR._DEMO_NPZ).exists():
        return
    geom = K.GEOM_V1
    axis = geom.base_xyz[:2] + geom.p_cab[:2]
    pile = np.array([axis[0] + 5.5, axis[1], 0.2])                   # 방위 0°, 반경 5.5
    drop = np.array([axis[0] + 5 * np.cos(np.radians(120)),
                     axis[1] + 5 * np.sin(np.radians(120)), 0.0])    # 방위 120°
    agent = DigCycleAgent(pile_xyz=pile, drop_xyz=drop, geom=geom)
    level = S.ImuReading(lin_accel=[0, 0, 9.81], ang_vel=[0, 0, 0], quat=[1, 0, 0, 0])
    q = TR.load_reference()[0].copy()
    phases_seen, scoop_r = [], []
    for _ in range(200):
        frame = S.SensorFrame(joints=S.JointState(q=q, qd=np.zeros(4)), imu=level)
        q, info = agent.step(frame, I.CONTROL_DT)
        phases_seen.append(info.phase.value)
        if info.phase.value == "scoop":
            scoop_r.append(K.tip_cylindrical(q)[0][0])
        assert np.all(q >= I.JLIM_LO - 1e-6) and np.all(q <= I.JLIM_HI + 1e-6)
        if info.done:
            break
    assert agent.done, "사이클이 완료되지 않았다"
    order = [p for i, p in enumerate(phases_seen) if i == 0 or phases_seen[i - 1] != p]
    assert order[:4] == ["approach", "scoop", "swing", "dump"], order
    cyl = K.tip_cylindrical(q)[0]
    assert abs(np.degrees(cyl[1]) - 120) < 6                         # 하역 방위
    # 반경 재타겟: 스쿱이 파일 반경(5.5)까지 뻗었나 (데모 carry 2.76 에 안 갇힘)
    assert max(scoop_r) > 4.5, f"스쿱 최대반경 {max(scoop_r):.2f} — 반경 재타겟 실패"


def test_planner_radius_retarget():
    """반경 재타겟: 관입 tip 반경이 pile_r 에 맞고 IK 가 도달 가능(잔차 작음)."""
    if not TR._DEMO_NPZ or not pathlib.Path(TR._DEMO_NPZ).exists():
        return
    ref = PL.build_reference(0.0, np.radians(120), pile_r=5.0)
    assert ref.ik_residual < 0.05, f"IK 잔차 {ref.ik_residual:.3f} — 도달 불가"
    tip = K.tip_cylindrical(ref.q_ref)
    pene = PL.SEG[PL.Phase.SCOOP][0]                  # 관입 스텝
    assert abs(tip[pene, 0] - 5.0) < 0.4              # 관입 반경 ≈ pile_r
    assert abs(np.degrees(tip[pene, 1])) < 6          # 방위 ≈ 0
    # 방위만(pile_r=None)이면 데모 팔 그대로 — 반경 재타겟 안 함
    ref0 = PL.build_reference(0.0, np.radians(120))
    assert ref0.pile_r is None


def test_agent_aborts_on_tilt():
    """안전: 기체가 문턱 이상 기울면 abort."""
    geom = K.GEOM_V1
    axis = geom.base_xyz[:2] + geom.p_cab[:2]
    pile = np.array([axis[0] + 5.5, axis[1], 0.2])
    drop = np.array([axis[0], axis[1] + 5.0, 0.0])
    agent = DigCycleAgent(pile_xyz=pile, drop_xyz=drop, geom=geom)
    tilted = S.ImuReading(lin_accel=[9.81 * np.sin(np.radians(12)), 0,
                                     9.81 * np.cos(np.radians(12))],
                          ang_vel=[0, 0, 0], quat=[1, 0, 0, 0])
    q = TR.load_reference()[0].copy()
    _, info = agent.step(S.SensorFrame(joints=S.JointState(q=q, qd=np.zeros(4)),
                                       imu=tilted), I.CONTROL_DT)
    assert info.aborted and agent.aborted


def test_azimuth_of_roundtrip():
    """azimuth_of 가 cab 축 기준 방위를 정확히 준다."""
    geom = K.GEOM_V1
    axis = geom.base_xyz[:2] + geom.p_cab[:2]
    for deg in (-90, 0, 45, 120):
        p = np.array([axis[0] + 3 * np.cos(np.radians(deg)),
                      axis[1] + 3 * np.sin(np.radians(deg)), 0.5])
        assert abs(np.degrees(azimuth_of(p, geom)) - deg) < 1e-6


# ─────────────────────────────────────────────────────────────────────
#  gridmap (CP5) — 점군 → 높이격자 → 파일 검출
# ─────────────────────────────────────────────────────────────────────
def test_gridspec_indexing():
    """world_to_cell 과 cell_centers 가 일관된다."""
    spec = GM.GridSpec.centered([0.0, 0.0], extent_m=4.0, res_m=0.5)   # 8x8
    centers = spec.cell_centers()
    for i in (0, 3, 7):
        for j in (0, 5, 7):
            ij = spec.world_to_cell(centers[i, j])
            assert tuple(ij) == (i, j)


def test_deproject_flat_plane():
    """수직 아래를 보는 카메라 + 균등 depth → 점군이 지면(z≈0)에 놓인다."""
    H, W = 40, 60
    depth = np.full((H, W), 10.0)                       # 수직평면 → 균등 image-plane depth
    pts = GM.deproject_to_world(depth, 60.0, 40.0, cam_pos=[5, 0, 10],
                                forward=[0, 0, -1], left=[0, 1, 0], up=[1, 0, 0])
    assert len(pts) == H * W
    assert np.allclose(pts[:, 2], 0.0, atol=1e-9)       # 전부 지면
    # 중심 픽셀은 카메라 바로 아래 (5,0)
    ctr = pts[np.argmin(np.abs(pts[:, 0] - 5) + np.abs(pts[:, 1]))]
    assert np.allclose(ctr[:2], [5, 0], atol=0.2)


def test_heightmap_max_and_fill():
    """셀당 최대높이 집계 + 결측 보간."""
    spec = GM.GridSpec.centered([0, 0], extent_m=2.0, res_m=0.5)       # 4x4
    # 한 셀에 z=0.2 와 z=0.9 두 점 → max 0.9
    pts = np.array([[0.1, 0.1, 0.2], [0.1, 0.1, 0.9], [-0.6, -0.6, 0.3]])
    grid, count = GM.heightmap(pts, spec)
    ij = spec.world_to_cell([0.1, 0.1])
    assert abs(grid[ij[0], ij[1]] - 0.9) < 1e-9 and count[ij[0], ij[1]] == 2
    assert np.isnan(grid).any()                          # 빈 셀 존재
    filled = GM.fill_gaps(grid)
    assert not np.isnan(filled).any()                    # 전부 채워짐


def test_detect_pile_centroid_and_bearing():
    """지면 + 융기 파일 → 중심·반경·방위를 맞게 찾는다."""
    spec = GM.GridSpec.centered([0, 0], extent_m=8.0, res_m=0.2)       # 40x40
    centers = spec.cell_centers()
    # 지면 z=0, (2, 1.5) 중심 반경 0.6 안은 z=1.0 융기
    grid = np.zeros((spec.n, spec.n))
    d = np.hypot(centers[..., 0] - 2.0, centers[..., 1] - 1.5)
    grid[d < 0.6] = 1.0
    pile = GM.detect_pile(grid, spec, ground_z=0.0, min_height_m=0.3,
                          axis_xy=[0.0, 0.0])
    assert pile is not None
    assert np.allclose(pile.centroid_xy, [2.0, 1.5], atol=spec.res_m * 2)
    assert abs(pile.r - np.hypot(2.0, 1.5)) < 0.1
    assert abs(np.degrees(pile.theta) - np.degrees(np.arctan2(1.5, 2.0))) < 3
    # 융기 없으면 None
    assert GM.detect_pile(np.zeros((spec.n, spec.n)), spec, min_height_m=0.3) is None


def test_arm_chain_and_self_filter():
    """FK 팔 체인 좌표 + self-filtering: 팔 근처 점만 제거, 지형 점은 보존."""
    q = np.array([-0.32, 0.35, 0.91, 0.0])
    chain = K.arm_joint_positions(q)
    assert chain.shape == (5, 3)
    assert np.allclose(chain[-1], K.forward(q)[0])       # 마지막 = tip
    # 팔 선분 위 점(제거) + 멀리 떨어진 지면 점(보존)
    on_arm = 0.5 * (chain[1] + chain[2])                 # 붐 선분 중점
    far = chain[2] + np.array([0.0, 5.0, 0.0])           # 옆으로 5m
    pts = np.vstack([on_arm, far, on_arm + [0.1, 0, 0]])
    kept = GM.drop_robot_points(pts, chain, radius=0.8)
    assert len(kept) == 1 and np.allclose(kept[0], far)  # 팔 점 2개 제거, 먼 점 보존


def test_detect_pile_excludes_machine_footprint():
    """기체(축 근처 높은 덩어리)를 min_r 로 빼고, 멀리 있는 낮은 파일을 고른다.

    융합맵 오염(로봇이 자기 몸을 파일로 착각) 대응의 회귀. raw 격자 + 반경창.
    """
    spec = GM.GridSpec.centered([0, 0], extent_m=16.0, res_m=0.2)
    centers = spec.cell_centers()
    grid = np.full((spec.n, spec.n), np.nan)             # 미관측=nan (raw)
    # 축 근처 높은 기체(z=3), 반경 6 에 낮은 파일(z=1.2)
    mach = np.hypot(centers[..., 0], centers[..., 1]) < 1.5
    pile = np.hypot(centers[..., 0] - 6.0, centers[..., 1]) < 1.0
    grid[mach] = 3.0
    grid[pile] = 1.2
    # min_r 없이는 더 높은 기체를 고른다
    p_all = GM.detect_pile(grid, spec, min_height_m=0.5, axis_xy=[0, 0])
    assert p_all is not None and p_all.height > 2.5      # 기체(오검출)
    # 기체 발자국(r<3) 제외하면 파일을 고른다
    p = GM.detect_pile(grid, spec, min_height_m=0.5, axis_xy=[0, 0], min_r_m=3.0)
    assert p is not None
    assert abs(p.r - 6.0) < 0.3 and abs(p.height - 1.2) < 0.2


def test_gridmap_feeds_agent_target():
    """검출한 파일이 agent 의 pile_xyz 로 바로 쓰인다 (인식→목표 폐루프)."""
    geom = K.GEOM_V1
    axis = geom.base_xyz[:2] + geom.p_cab[:2]
    spec = GM.GridSpec.centered(axis, extent_m=12.0, res_m=0.2)
    centers = spec.cell_centers()
    # 방위 0°, 반경 3m 지점에 파일
    px, py = axis[0] + 3.0, axis[1] + 0.0
    grid = np.zeros((spec.n, spec.n))
    grid[np.hypot(centers[..., 0] - px, centers[..., 1] - py) < 0.7] = 1.2
    pile = GM.detect_pile(grid, spec, min_height_m=0.3, axis_xy=axis)
    assert pile is not None and abs(np.degrees(pile.theta)) < 3
    drop = np.array([axis[0], axis[1] + 5.0, 0.0])
    agent = DigCycleAgent(pile_xyz=pile.as_target(), drop_xyz=drop, geom=geom)
    assert abs(np.degrees(agent.ref.pile_az)) < 3     # 인식한 방위로 재타겟됨


# ─────────────────────────────────────────────────────────────────────
#  RGB-D 데이터셋 IO (RealSense 규약, 의존성 없는 PNG) — Sim2Real 저장·재생
# ─────────────────────────────────────────────────────────────────────
def test_png_roundtrip_gray16_rgb8():
    """자체 PNG 코덱: 16bit grayscale / 8bit RGB 무손실 왕복 (PIL 없이)."""
    import tempfile
    rng = np.random.default_rng(0)
    g16 = rng.integers(0, 65536, size=(23, 31), dtype=np.uint16)
    rgb = rng.integers(0, 256, size=(17, 29, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as d:
        p1, p2 = os.path.join(d, "g.png"), os.path.join(d, "c.png")
        PNG.write_gray16(p1, g16); PNG.write_rgb8(p2, rgb)
        assert np.array_equal(PNG.read_png(p1), g16)
        assert np.array_equal(PNG.read_png(p2), rgb)


def test_depth_mm_encode_decode():
    """depth 미터 ↔ uint16 mm 왕복 (RealSense 규약). invalid↔0, mm 양자화 이내."""
    depth = np.array([[0.3, 5.97, np.nan], [22.6, 0.0, 43.5]], dtype=np.float32)
    u16 = RIO.encode_depth_mm(depth)
    assert u16.dtype == np.uint16
    assert u16[0, 0] == 300 and u16[1, 0] == 22600     # mm
    assert u16[0, 2] == 0 and u16[1, 1] == 0           # nan·0 → invalid
    back = RIO.decode_depth_mm(u16)
    assert np.isnan(back[0, 2]) and np.isnan(back[1, 1])
    fin = np.isfinite(depth) & (depth > 0)
    assert np.allclose(back[fin], depth[fin], atol=1e-3)   # mm 양자화


def test_intrinsics_from_fov_matches_deproject():
    """intrinsics(fx,fy) 가 gridmap deproject 와 같은 핀홀을 쓴다."""
    intr = RIO.intrinsics_from_fov(848, 480, 87.0, 56.5)
    assert intr["cx"] == 424 and intr["cy"] == 240
    # 수직평면 균등 depth → 두 deproject 경로가 같은 점군
    depth = np.full((48, 84), 8.0)
    a = GM.deproject_to_world(depth, 87.0, 56.5, [0, 0, 5], [0, 0, -1], [0, 1, 0], [1, 0, 0])
    intr2 = RIO.intrinsics_from_fov(84, 48, 87.0, 56.5)
    b = GM.deproject_intrinsics(depth, intr2["fx"], intr2["fy"], intr2["cx"], intr2["cy"],
                                [0, 0, 5], [0, 0, -1], [0, 1, 0], [1, 0, 0])
    assert np.allclose(a, b)


def test_rgbd_dataset_roundtrip_to_gridmap():
    """**Sim2Real 저장 회귀.** 파일 depth 를 실물규약(16bit mm PNG)으로 쓰고 되읽어
    gridmap 이 같은 파일을 찾는다 — 저장 포맷이 소비 가능함을 증명(디스크 왕복 포함)."""
    import tempfile
    # 수직 아래 보는 카메라, 지면 z=0 에 융기(가까운=작은 depth) 파일
    H, W, h_cam = 60, 90, 10.0
    yy, xx = np.mgrid[0:H, 0:W]
    depth = np.full((H, W), h_cam, dtype=np.float32)      # 평지 = 균등 image-plane depth
    cy, cx = H // 2, W // 2
    bump = (np.hypot(xx - cx, yy - cy) < 12)              # 화면 중앙 융기
    depth[bump] = h_cam - 1.2                             # 1.2m 솟음 → depth 그만큼 짧음
    u16 = RIO.encode_depth_mm(depth)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "depth.png")
        PNG.write_gray16(p, u16)
        depth_back = RIO.decode_depth_mm(PNG.read_png(p))
    intr = RIO.intrinsics_from_fov(W, H, 87.0, 56.5)
    pts = GM.deproject_intrinsics(depth_back, intr["fx"], intr["fy"], intr["cx"], intr["cy"],
                                  [5.0, 0.0, h_cam], [0, 0, -1], [0, 1, 0], [1, 0, 0])
    spec = GM.GridSpec.centered([5.0, 0.0], extent_m=8.0, res_m=0.15)
    filled = GM.fill_gaps(GM.heightmap(pts, spec)[0])
    pile = GM.detect_pile(filled, spec, ground_z=0.0, min_height_m=0.5, axis_xy=[0.0, 0.0])
    assert pile is not None and pile.height > 0.8         # 융기 검출
    assert np.linalg.norm(pile.centroid_xy - [5.0, 0.0]) < 1.0   # 카메라 바로 아래


# ─────────────────────────────────────────────────────────────────────
#  BC 데이터셋 (계획 4항목) — scripted 사이클 → (obs,action) 파이프라인
# ─────────────────────────────────────────────────────────────────────
def test_synthetic_cone_detects_at_center():
    """합성 원뿔 지형(정답)이 그 중심·높이로 검출된다 — obs 지형이 말이 되는가."""
    geom = K.GEOM_V1
    axis = geom.base_xyz[:2] + geom.p_cab[:2]
    spec = GM.GridSpec.centered(axis, extent_m=20.0, res_m=20.0 / 64)
    px, py, h = axis[0] + 5.0, axis[1] + 2.0, 1.5
    grid = GM.synthetic_cone(spec, (px, py), h, radius=2.0)
    assert 0.8 * h < grid.max() <= h + 1e-6                 # 꼭대기 ≈ 높이(이산화로 살짝 언더슛)
    pile = GM.detect_pile(grid, spec, ground_z=0.0, min_height_m=0.5, axis_xy=axis)
    assert pile is not None
    assert np.linalg.norm(pile.centroid_xy - [px, py]) < 2 * spec.res_m


def test_carve_lowers_terrain_and_conserves_volume():
    """카빙은 지형을 tip 높이로 낮추고, 제거부피 = Σ(높이감소)·면적 (재료 보존)."""
    spec = GM.GridSpec.centered((0.0, 0.0), extent_m=8.0, res_m=8.0 / 64)
    grid = GM.synthetic_cone(spec, (0.0, 0.0), height=2.0, radius=1.5, ground_z=0.0)
    before = grid.copy()
    new, removed = GM.carve_bucket(grid, spec, tip_xy=(0.0, 0.0), cut_z=0.0, radius=0.5)
    assert new.max() <= before.max()                        # 꼭대기가 깎였다
    assert np.all(new <= before + 1e-12)                    # 어디도 안 올라감
    conserved = float(np.sum(before - new)) * (spec.res_m ** 2)
    assert abs(removed - conserved) < 1e-9                  # 제거부피 = 실제 낮아진 부피
    assert removed > 0.0                                    # 실제로 흙을 걷었다


def test_carve_only_inside_radius_above_cut():
    """카빙은 반경 밖·cut_z 아래 셀은 안 건드린다."""
    spec = GM.GridSpec.centered((0.0, 0.0), extent_m=8.0, res_m=8.0 / 64)
    grid = GM.synthetic_cone(spec, (0.0, 0.0), height=2.0, radius=1.5, ground_z=0.0)
    far = grid[0, 0]                                        # 코너 = 반경 밖
    ci = spec.n // 2                                        # 중심 셀 = tip 위, 원래 꼭대기
    new, _ = GM.carve_bucket(grid, spec, tip_xy=(0.0, 0.0), cut_z=1.0, radius=0.5)
    assert new[0, 0] == far                                 # 반경 밖 불변 (높이>1 이어도)
    assert abs(new[ci, ci] - 1.0) < 1e-9                    # 반경 안·cut 위 → cut_z 로 잘림
    below = grid < 1.0
    assert np.array_equal(new[below], grid[below])          # cut_z 아래는 어디도 불변


def test_carve_path_sweeps_swath():
    """tip 궤적을 따라 카빙하면 스와스가 파이고 깊어질수록 더 제거된다."""
    spec = GM.GridSpec.centered((0.0, 0.0), extent_m=8.0, res_m=8.0 / 64)
    flat = np.full((spec.n, spec.n), 1.0)                   # 평평한 1 m 흙
    path = np.array([[-1.0, 0.0, 0.6], [-0.5, 0.0, 0.4],
                     [0.0, 0.0, 0.2], [0.5, 0.0, 0.2]])     # 왼→오 파고들며
    new, total = GM.carve_path(flat, spec, path, width=0.6)
    assert total > 0.0
    assert new.min() < 1.0                                   # 스와스가 낮아졌다
    ci = spec.n // 2
    assert new[ci, ci] < flat[ci, ci]                        # 경로 위 셀이 깎임


def test_heightmap_to_mesh_matches_grid():
    """mesh 정점 z 가 격자와 일치하고 면 인덱스가 유효 — 카메라가 볼 지형 표면."""
    spec = GM.GridSpec.centered((0.0, 0.0), extent_m=4.0, res_m=4.0 / 16)
    grid = GM.synthetic_cone(spec, (0.0, 0.0), height=1.0, radius=1.0, ground_z=0.0)
    pts, counts, idx = GM.heightmap_to_mesh(grid, spec)
    assert pts.shape == (spec.n * spec.n, 3)
    assert np.allclose(pts[:, 2], grid.ravel())            # 정점 높이 = 격자
    assert len(counts) == 2 * (spec.n - 1) ** 2 and np.all(counts == 3)
    assert idx.max() < spec.n * spec.n and idx.min() >= 0  # 인덱스 유효
    # carve 후 z 갱신이 표면을 낮춘다 (sim 이 매 스텝 하는 것)
    carved, _ = GM.carve_bucket(grid, spec, (0.0, 0.0), cut_z=0.0, radius=0.5)
    pts2, _, _ = GM.heightmap_to_mesh(carved, spec)
    assert pts2[:, 2].max() <= pts[:, 2].max() + 1e-12


def test_bc_episode_roundtrip(tmp_path=None):
    """Episode 저장→로드가 배열·meta 를 무손실 왕복 (디스크 포함)."""
    import tempfile
    T, Hh, Ww = 5, 8, 8
    ep = BC.Episode(
        heightmap=np.arange(Hh * Ww, dtype=np.float32).reshape(Hh, Ww),
        q=np.random.default_rng(1).normal(size=(T, 4)),
        qd=np.zeros((T, 4)), tilt_deg=np.linspace(0, 2, T),
        action=np.random.default_rng(2).normal(size=(T, 4)),
        phase=BC.phase_codes(["approach", "scoop", "swing", "dump", "dump"]),
        meta={"pile_r": 5.5, "done": True})
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ep.npz")
        BC.save_episode(p, ep)
        back = BC.load_episode(p)
    assert np.allclose(back.q, ep.q) and np.allclose(back.action, ep.action)
    assert np.array_equal(back.phase, ep.phase)
    assert back.meta["pile_r"] == 5.5 and back.meta["done"] is True
    assert list(back.phase) == [0, 1, 2, 3, 3]              # 국면 코드 순서


def test_bc_episode_length_mismatch_rejected():
    """길이 불일치 에피소드는 거부된다 (파이프라인 오염 방지)."""
    try:
        BC.Episode(heightmap=np.zeros((4, 4)), q=np.zeros((3, 4)),
                   qd=np.zeros((3, 4)), tilt_deg=np.zeros(3),
                   action=np.zeros((2, 4)), phase=BC.phase_codes(["scoop"] * 3))
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_bc_episode_from_agent_obs_action_aligned():
    """agent 롤아웃으로 만든 (obs,action) 쌍: 매 스텝 action 이 다음 obs 로 이어진다.

    BC 데이터의 핵심 불변식 — 이상화 plant 에서 q_{t+1}=action_t 여야 한다.
    """
    geom = K.GEOM_V1
    axis = geom.base_xyz[:2] + geom.p_cab[:2]
    pile = np.array([axis[0] + 5.5, axis[1] + 0.0, 1.5])
    drop = np.array([axis[0] + 5.0 * np.cos(np.radians(120)),
                     axis[1] + 5.0 * np.sin(np.radians(120)), 0.0])
    agent = DigCycleAgent(pile_xyz=pile, drop_xyz=drop, geom=geom)
    q = agent.ref.q_ref[0].astype(float).copy()
    dt = I.CONTROL_DT
    Q, ACT, PH = [], [], []
    q_prev = q.copy()
    for _ in range(200):
        frame = S.SensorFrame(joints=S.JointState(q=q, qd=(q - q_prev) / dt),
                              imu=S.ImuReading([0, 0, 9.81], [0, 0, 0], [1, 0, 0, 0]))
        q_cmd, info = agent.step(frame, dt)
        Q.append(q.copy()); ACT.append(q_cmd.copy()); PH.append(info.phase.value)
        q_prev = q.copy(); q = q_cmd.copy()
        if info.done:
            break
    Q, ACT = np.array(Q), np.array(ACT)
    # 이상화 plant: 다음 관측 = 이번 행동
    assert np.allclose(Q[1:], ACT[:-1])
    # 사이클이 국면을 순서대로 밟고 완료됐다
    assert agent.done and PH[0] == "approach" and "dump" in PH
    ep = BC.Episode(heightmap=np.zeros((64, 64)), q=Q, qd=np.zeros_like(Q),
                    tilt_deg=np.zeros(len(Q)), action=ACT, phase=BC.phase_codes(PH))
    assert len(ep) == len(Q)                                # 형식 수용


# ─────────────────────────────────────────────────────────────────────
#  토양 저항 surrogate (track 2) — FEE / RFT plant
# ─────────────────────────────────────────────────────────────────────
def test_fee_zero_above_surface_and_monotonic_depth():
    """FEE: 지표 위(깊이≤0) 0, 깊이 늘면 힘 증가(≈depth²로 무게항 지배)."""
    p = SOIL.SoilParams()
    rake = np.pi / 4
    assert SOIL.fee_force_per_width(0.0, p, rake)[0] == 0.0
    assert SOIL.fee_force_per_width(-0.2, p, rake)[0] == 0.0
    f = [SOIL.fee_force_per_width(d, p, rake)[0] for d in (0.2, 0.4, 0.8)]
    assert f[0] > 0 and f[1] > f[0] and f[2] > f[1]
    # 무점착이면 무게항만 → depth² 스케일: 2배 깊이 ≈ 4배 힘
    assert abs(f[1] / f[0] - 4.0) < 0.2


def test_fee_cohesion_and_direction():
    """점착 c 를 키우면 힘 증가. FEEModel 은 수평 드래그를 거스른다."""
    p0 = SOIL.SoilParams(cohesion=0.0)
    pc = SOIL.SoilParams(cohesion=5000.0)
    rake = np.pi / 4
    assert (SOIL.fee_force_per_width(0.3, pc, rake)[0]
            > SOIL.fee_force_per_width(0.3, p0, rake)[0])
    st = SOIL.ContactState(p=[3, 0, -0.5], v=[1.0, 0, 0], rake_rad=rake, ground_z=0.0)
    w = SOIL.FEEModel(p0).wrench(st)
    assert w.force[0] < 0 and abs(w.force[1]) < 1e-6      # +x 운동 → −x 저항


def test_rft_leading_submerged_only():
    """RFT: 지표 위/후퇴면은 0, leading·submerged 면만 저항. 깊이에 비례."""
    p = SOIL.SoilParams()
    ref = np.array([0, 0, 0.0])
    # 아래로 이동, 법선도 아래(전진면·잠김) → 위로 미는 힘
    down = SOIL.rft_wrench([[0, 0, -0.5]], [[0, 0, -1.0]], [[0, 0, -1.0]], 1.0, 0.0, p, ref)
    assert down.force[2] > 0
    # 같은 운동인데 지표 위(깊이<0) → 0
    up = SOIL.rft_wrench([[0, 0, 0.5]], [[0, 0, -1.0]], [[0, 0, -1.0]], 1.0, 0.0, p, ref)
    assert up.magnitude == 0.0
    # 후퇴면(법선이 운동 반대) → 0
    back = SOIL.rft_wrench([[0, 0, -0.5]], [[0, 0, 1.0]], [[0, 0, -1.0]], 1.0, 0.0, p, ref)
    assert back.magnitude == 0.0
    # 깊이 2배 → 힘 2배(응력 ∝ depth)
    d1 = SOIL.rft_wrench([[0, 0, -0.3]], [[0, 0, -1.0]], [[0, 0, -1.0]], 1.0, 0.0, p, ref)
    d2 = SOIL.rft_wrench([[0, 0, -0.6]], [[0, 0, -1.0]], [[0, 0, -1.0]], 1.0, 0.0, p, ref)
    assert abs(d2.magnitude / d1.magnitude - 2.0) < 1e-6


def test_soil_common_interface_opposes_drag():
    """두 모델이 같은 ContactState 를 받아 ResistanceWrench 를 내고, 운동을 거스른다.

    RFT 는 rake 135°(법선 전방+하향)로 기울여야 수평 드래그가 전진면이 된다.
    """
    def Ry(deg):
        t = np.radians(deg); c, s = np.cos(t), np.sin(t)
        return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])
    p = SOIL.SoilParams()
    st = SOIL.ContactState(p=[3, 0, -0.5], v=[1.0, 0, 0], R=Ry(135),
                           rake_rad=np.pi / 4, ground_z=0.0)
    for model in (SOIL.FEEModel(p), SOIL.RFTModel(p)):
        w = model.wrench(st)
        assert isinstance(w, SOIL.ResistanceWrench)
        assert w.force[0] < 0                             # +x 운동 → −x 저항 성분


def test_soil_no_isaac_and_fit_seam():
    """저항이 없는(정지·지표 위) 상태는 0, 보정 seam 이 스칼라 배율을 준다."""
    p = SOIL.SoilParams()
    fee = SOIL.FEEModel(p)
    st_still = SOIL.ContactState(p=[3, 0, -0.5], v=[0, 0, 0], rake_rad=0.7, ground_z=0.0)
    assert fee.wrench(st_still).magnitude == 0.0          # 정지 → 힘 0
    # fit_zeta_scale: 측정힘이 예측의 3배면 배율 3 근처
    states = [SOIL.ContactState(p=[3, 0, -d], v=[1.0, 0, 0], rake_rad=0.7, ground_z=0.0)
              for d in (0.2, 0.4, 0.6)]
    pred = np.array([fee.wrench(s).magnitude for s in states])
    s = SOIL.fit_zeta_scale(fee, states, 3.0 * pred)
    assert abs(s - 3.0) < 1e-6


# ─────────────────────────────────────────────────────────────────────
#  gap.py — sim-real gap 지표 (논문 평가축 M1/M2/M3 + 무릎)
# ─────────────────────────────────────────────────────────────────────
def test_gap_grid_rmse_ignores_nan_and_zero_on_equal():
    """같은 격자는 gap 0, 한쪽 nan 셀은 비교에서 제외된다."""
    spec = GM.GridSpec.centered((4.0, 0.0), 6.0)
    g = GM.synthetic_cone(spec, (4.0, 0.0), 1.0, radius=2.0)
    r = GAP.grid_rmse(g, g)
    assert r["rmse_m"] == 0.0 and r["max_abs_m"] == 0.0
    # 한쪽 셀만 nan → n_valid 가 그만큼 준다
    g2 = g.copy(); g2[0, 0] = np.nan
    r2 = GAP.grid_rmse(g, g2)
    assert r2["n_valid"] == g.size - 1 and r2["rmse_m"] == 0.0


def test_gap_terrain_delta_and_removed_volume():
    """전−후 변화와 제거부피 = carve 결과와 정합. 되메움은 안 센다."""
    spec = GM.GridSpec.centered((4.0, 0.0), 6.0)
    before = GM.synthetic_cone(spec, (4.0, 0.0), 1.0, radius=2.0)
    after, removed_carve = GM.carve_bucket(before, spec, (4.0, 0.0), cut_z=0.0,
                                           radius=0.75)
    vol = GAP.removed_volume(before, after, spec)
    assert abs(vol - removed_carve) < 1e-9                # gap 부피 == carve 제거부피
    d = GAP.terrain_delta(before, after)
    assert np.nanmin(d) >= -1e-12                         # carve 는 되메우지 않음(≥0)
    # 되메움(after>before)은 removed_volume 에서 무시
    assert GAP.removed_volume(after, before, spec) == 0.0


def test_gap_trajectory_and_productivity():
    """관절 궤적 차·생산성 상대오차. 궤적은 짧은 쪽에 맞춰 자른다."""
    T, D = 50, 4
    q = np.cumsum(np.ones((T, D)) * 0.01, axis=0)
    same = GAP.trajectory_gap(q, q)
    assert same["rms_rad"] == 0.0 and same["n_steps"] == T
    off = GAP.trajectory_gap(q, q + 0.1)                  # 전 관절 0.1 rad 오프셋
    assert abs(off["rms_rad"] - 0.1) < 1e-9
    assert off["per_joint_rms"].shape == (D,)
    short = GAP.trajectory_gap(q, q[:30])                 # 길이 다름 → 30 으로 절단
    assert short["n_steps"] == 30
    pg = GAP.productivity_gap(4.0, 5.0)
    assert abs(pg["abs_m3"] - 1.0) < 1e-12 and abs(pg["rel"] - 0.2) < 1e-12


def test_gap_fidelity_knee():
    """무릎 = gap 이 바닥권에 처음 도달하는 단계 (낙차 전 평평구간에 안 속는다)."""
    # L0 큰 gap → L1 급감 → 이후 평평: 무릎은 L1(지수 1)
    gaps = [0.50, 0.12, 0.10, 0.095, 0.093]
    assert GAP.fidelity_knee(gaps, rel_tol=0.1) == 1
    # 끝까지 계속 크게 줄면 마지막 지수
    steady = [0.5, 0.4, 0.3, 0.2, 0.1]
    assert GAP.fidelity_knee(steady, rel_tol=0.1) == len(steady) - 1
    # 낙차 없음(전 단계 동일) → 0
    assert GAP.fidelity_knee([0.3, 0.31, 0.30], rel_tol=0.1) == 0
    # ablation 실측 패턴: L0/L1 평평(FEE 만, carve 없어 지형 동일) → L2 급락 → L3 바닥.
    #   낙차 전 L1 이 오히려 더 큰데도 무릎은 급락 후인 L2(지수 2)여야 한다.
    ablation = [1.202, 1.229, 0.015, 0.0]
    assert GAP.fidelity_knee(ablation, rel_tol=0.1) == 2
    # SimRealGap 스칼라 종합
    srg = GAP.SimRealGap(terrain_rmse_m=0.1, volume_rel=0.2, traj_rms_rad=0.05)
    assert abs(srg.scalar() - 0.35) < 1e-12


# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    fails = 0
    for fn in fns:
        try:
            fn()
            print(f"  [PASS] {fn.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"  [FAIL] {fn.__name__}: {e}")
    print(f"\n{len(fns) - fails}/{len(fns)} 통과")
    sys.exit(1 if fails else 0)
