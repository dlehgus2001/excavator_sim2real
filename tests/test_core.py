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
from excavator_core import gridmap as GM             # noqa: E402
from excavator_core import lidar as LD              # noqa: E402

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
    q = np.array([1e3, -1e3, 1e3, -1e3])
    assert np.allclose(I.clamp_joints(q), np.array([I.JLIM_HI[0], I.JLIM_LO[1],
                                                    I.JLIM_HI[2], I.JLIM_LO[3]]))


def test_cab_is_continuous():
    """실기 선회는 무한 회전: cab 한계는 ±CAB_TURNS 바퀴(넓은 유한 한계), 대표 범위는 한 바퀴."""
    c = I.JOINT_NAMES.index("cab")
    assert I.CAB_CONTINUOUS and I.JLIM_HI[c] == -I.JLIM_LO[c] == 2 * np.pi * I.CAB_TURNS
    assert I.JLIM_HI[c] > 4 * np.pi                      # ±2π 를 넘게 돈다 (PhysX 무한계 관절이 감기는 곳)
    assert np.isfinite(I.JLIM_LO).all() and np.isfinite(I.JLIM_HI).all()   # 무한대면 PhysX 가 위치를 감는다
    assert I.JLIM_HI_NOMINAL[c] == -I.JLIM_LO_NOMINAL[c] == np.pi
    assert np.array_equal(I.JLIM_LO_NOMINAL[:3], I.JLIM_LO[:3]) and np.array_equal(I.JLIM_HI_NOMINAL[:3], I.JLIM_HI[:3])
    assert np.allclose(I.wrap_angle([0., np.pi, -np.pi, 3 * np.pi, 7.0, -7.0]),
                       [0., np.pi, np.pi, np.pi, 7.0 - 2 * np.pi, 2 * np.pi - 7.0])
    # 한 바퀴 돌아 있어도(cab 7 rad) FK 는 같고, IK 는 가까운 쪽 해를 이어 간다 (±π 솔기에서 한 바퀴 되돌지 않는다)
    q = np.array([-0.2, 0.1, 0.9, 3.0])
    tip = K.forward(q)[0]
    assert np.allclose(K.forward(q + [0, 0, 0, 2 * np.pi])[0], tip)
    step = K.forward(q + [0, 0, 0, 0.3])[0]              # cab 3.0 → 3.3 rad (π 를 넘는다)
    q_ik, res = K.inverse(step, q0=q)
    assert res < 1e-4 and abs(q_ik[3] - 3.3) < 1e-3, q_ik


def test_joint_limits_fix_asset_values():
    """관절 한계는 에셋(Unity 컨트롤러) 값에서 고쳤다: 스틱이 붐을 관통하지 않고, 작업 범위가 14 t 급 실기 수준."""
    lo, hi, usd = I.JLIM_LO, I.JLIM_HI, I.JOINT_LIMITS_USD
    assert hi[1] < np.radians(46.3) < usd["stick"][1]    # 46.3° 에서 버킷이 붐 밑면에 닿는다 (메시 스캔)
    assert lo[1] > np.radians(-72.)                      # −72° 에서 스틱 윗귀가 붐에 닿는다
    assert lo[2] > np.radians(-70.)                      # −70° 에서 버킷이 스틱에 닿는다
    assert lo[0] == usd["boom"][0] and hi[2] == usd["bucket"][1]            # 그대로 둔 한계
    # 지면에 선 자세(base 0.835 m)의 작업 범위 — Hyundai HW140 (4.6 m 모노 붐 + 3.0 m 암) 카탈로그와 비교
    geom = K.geom_from_scene([0., 0., I.BASE_Z_ON_WHEELS])
    g = [np.linspace(lo[i], hi[i], 41) for i in range(3)]
    q = np.stack([a.ravel() for a in np.meshgrid(*g, indexing="ij")] + [np.zeros(41 ** 3)], 1)
    rtz = K.tip_cylindrical(q, geom)
    assert rtz[:, 0].max() == pytest_approx(8.78, 0.10)                  # 최대 굴착 도달 8.78 m (8.85)
    assert -rtz[:, 2].min() == pytest_approx(5.75, 0.10)                 # 최대 굴착 깊이 5.75 m (5.72)
    assert 7.5 < rtz[:, 2].max() < 9.07                                  # 최대 굴착 높이 7.67: 에셋 형상 한계로 9.07 m 미달
    # 옛 한계의 작업 범위는 실기의 2/3 였다
    g = [np.linspace(usd[n][0], usd[n][1], 41) for n in I.JOINT_NAMES[:3]]
    q = np.stack([a.ravel() for a in np.meshgrid(*g, indexing="ij")] + [np.zeros(41 ** 3)], 1)
    old = K.tip_cylindrical(q, geom)
    assert -old[:, 2].min() < 3.2 and old[:, 2].max() < 5.9
    # 참조 데모 ep_0044 는 새 한계 안에 있다
    d = _load_demo()
    if d is not None:
        qd = d["obs"].astype(np.float64)[:, I.DEMO_OBS_LAYOUT["joint_pos"]]
        assert (qd >= lo - 1e-6).all() and (qd <= hi + 1e-6).all()


def pytest_approx(value, tol):
    import pytest
    return pytest.approx(value, abs=tol)


def test_actuator_model_per_joint_limits():
    """작동기 모델: spec = 관절별 실기 수준 토크·속도, replay = 예전 공통값(데모 재생용)."""
    spec_t, spec_v = I.arm_max_torque("spec"), I.arm_max_velocity("spec")
    assert spec_t.shape == spec_v.shape == (I.N_JOINTS,)
    assert np.array_equal(I.arm_max_torque(), I.arm_max_torque(I.ACTUATOR_MODEL))
    b, s, k, c = (I.JOINT_NAMES.index(n) for n in ("boom", "stick", "bucket", "cab"))
    assert spec_t[b] > spec_t[s] > spec_t[k]                          # 붐 > 암 > 버킷
    assert spec_t[c] == I.DRIVE_MAX_FORCE                             # 선회는 아직 옛 값 (실기 ≈ 40 kN·m 는 [TODO])
    assert spec_t[k] / I.L_BKT < 87.3e3                               # 날끝 굴착력이 실기 버킷 굴착력을 넘지 않는다
    assert spec_v[c] == np.float64(1.21) and (spec_v >= np.asarray(I.BB_RATE_MAX)).all()   # 지령 속도 ≤ 드라이브 한계
    assert (I.arm_max_torque("replay") == I.DRIVE_MAX_FORCE).all()
    assert (I.arm_max_velocity("replay") == I.DRIVE_MAX_VELOCITY).all()
    assert np.allclose(I.arm_drive_deflection() * I.DRIVE_STIFFNESS, spec_t)
    try:
        I.arm_max_torque("nope")
        raise AssertionError("모르는 작동기 모델을 받았다")
    except ValueError:
        pass
    # 앞 작업장치를 끝까지 뻗고 버킷에 흙 1.2 t 를 실어도 관절이 버틴다 (정적 중력 토크 < 한계)
    q = np.array([I.JLIM_HI[0] - 0.5, I.JLIM_LO[1], 0.3, 0.])        # 붐 현 수평쯤, 스틱 끝까지 폄
    j = K.arm_joint_positions(q)
    masses = I.ARM_LINK_MASS_KG
    # 링크 질량을 관절 사이 중점에 둔 근사 (붐: j1–j2, 스틱: j2–j3, 버킷 + 흙: j3–j4)
    parts = [((j[1] + j[2]) / 2, masses["boom"] + masses["stick_cyl"]),
             ((j[2] + j[3]) / 2, masses["stick"] + masses["bucket_cyl"]),
             ((j[3] + j[4]) / 2, masses["bucket"] + 1200.)]
    for joint, origin, lo_part in ((b, j[1], 0), (s, j[2], 1), (k, j[3], 2)):
        moment = sum(m * I.G_ACCEL * abs(p[0] - origin[0]) for p, m in parts[lo_part:])
        assert moment < spec_t[joint], (I.JOINT_NAMES[joint], moment)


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


# ─────────────────────────────────────────────────────────────────────
#  RGB-D 데이터셋 IO (RealSense 규약, 의존성 없는 PNG) — Sim2Real 저장·재생
# ─────────────────────────────────────────────────────────────────────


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


# ─────────────────────────────────────────────────────────────────────
#  lidar.py — Ouster OS1 점군 → pile 검출
# ─────────────────────────────────────────────────────────────────────
def test_lidar_pose_follows_cab():
    g = K.GEOM_V1
    p0, r0 = LD.lidar_pose(0.0, g)
    assert np.allclose(p0, LD.cab_origin(g) + np.array(I.LIDAR_MOUNT_CAB))
    assert r0[2, 0] < -0.5, "pitch>0 이면 센서 전방(x)이 아래를 향해야 한다"
    p90, _ = LD.lidar_pose(np.pi / 2, g)          # cab 90° → 마운트 (x,y) 가 (-y,x) 로
    m = np.array(I.LIDAR_MOUNT_CAB)
    assert np.allclose(p90 - LD.cab_origin(g), [-m[1], m[0], m[2]], atol=1e-9)


def test_lidar_fixed_front_faces_machine():
    g = K.GEOM_V1
    co = LD.cab_origin(g)
    p, r = LD.lidar_pose_fixed(g)
    m = np.array(I.LIDAR_MOUNT_FRONT)
    assert np.allclose(p, [co[0] + m[0], co[1] + m[1], m[2]]), "x·y 는 cab 축 기준, z 는 지면 위 높이"
    fwd = r[:, 0]                                 # 센서 전방 = 열 0
    to_axis = (co - p)[:2] / np.linalg.norm((co - p)[:2])
    assert np.allclose(fwd[:2] / np.linalg.norm(fwd[:2]), to_axis, atol=1e-9), "기체를 마주 봐야 한다"
    assert np.isclose(np.degrees(np.arcsin(-fwd[2])), I.LIDAR_FRONT_PITCH_DEG), "숙임 각"
    assert I.lidar_isaac_variant(512, 10) == "OS1_REV7_128ch10hz512res"
    try:
        I.lidar_isaac_variant(2048, 20)           # OS1 에 없는 모드
        raise AssertionError("없는 모드는 거부해야 한다")
    except ValueError:
        pass


def test_lidar_body_filter_removes_machine_only():
    g = K.GEOM_V1
    co = LD.cab_origin(g)
    body = np.array([g.base_xyz + [0.3, 0.0, -0.5],          # 섀시
                     co + [-1.5, 0.0, 2.5]])                  # 카운터웨이트 위
    far = np.array([[4.0, -3.0, 0.5], [-6.0, 0.0, 0.2]])
    kept = LD.drop_body_points(np.vstack([body, far]), 0.0, g)
    assert len(kept) == 2 and np.allclose(kept, far)
    # 상부 박스는 cab 과 같이 돈다: 카운터웨이트 끝(-1.9) 점은 cab 0° 에선 몸, 180° 에선 아님
    rear = co + [-1.9, 0.0, 2.5]
    front = co + [1.9, 0.0, 2.5]
    assert len(LD.drop_body_points(rear[None], 0.0, g)) == 0
    assert len(LD.drop_body_points(front[None], 0.0, g)) == 1
    assert len(LD.drop_body_points(rear[None], np.pi, g)) == 1
    assert len(LD.drop_body_points(front[None], np.pi, g)) == 0


def test_lidar_pile_detection_synthetic():
    g = K.GEOM_V1
    rng = np.random.default_rng(0)
    q = np.array([-0.5, 0.25, 0.9, 0.8])                    # 팔은 드롭존 쪽(파일을 안 덮음)
    # 지면 + 원뿔 파일(world (4,-3), 높이 1.5, 반경 2.5)
    xy = rng.uniform(-11, 12, (40000, 2))
    d = np.hypot(xy[:, 0] - 4.0, xy[:, 1] + 3.0)
    z = np.clip(1.5 * (1 - d / 2.5), 0.0, None)
    terrain = np.column_stack([xy, z])
    # 기체 몸 점(박스 안) + 팔 점(체인 선분 위) — 둘 다 지워져야 한다
    c_b, h_b = (np.array(v) for v in I.BODY_BOX_BASE)
    body = g.base_xyz + c_b + rng.uniform(-1, 1, (3000, 3)) * h_b * 0.95
    chain = K.arm_joint_positions(q, g)
    t = rng.uniform(0, 1, (3000, 1))
    k = rng.integers(0, len(chain) - 1, 3000)
    arm = chain[k] + t * (chain[k + 1] - chain[k])
    sensor, _ = LD.lidar_pose(q[3], g)
    scan = S.LidarScan(np.vstack([terrain, body, arm]), sensor)
    res = LD.detect_pile_lidar(scan, q, g)
    st = res.stats
    assert st["raw"] >= st["in_range"] >= st["no_body"] >= st["no_arm"]
    assert st["raw"] - st["no_arm"] >= 5000, f"몸·팔 점이 안 지워졌다 {st}"
    assert res.pile is not None
    err = np.linalg.norm(res.pile.centroid_xy - [4.0, -3.0])
    assert err < 0.3, f"파일 중심 오차 {err:.2f} m"
    assert abs(res.pile.height - 1.5) < 0.15


def test_lidar_map_fuses_partial_views_and_updates():
    g = K.GEOM_V1
    rng = np.random.default_rng(1)
    q = np.array([-0.5, 0.25, 0.9, 0.8])
    xy = rng.uniform(-11, 12, (60000, 2))
    d = np.hypot(xy[:, 0] - 4.0, xy[:, 1] + 3.0)
    terrain = np.column_stack([xy, np.clip(1.5 * (1 - d / 2.5), 0.0, None)])
    sensor, _ = LD.lidar_pose(q[3], g)
    half_a = terrain[terrain[:, 1] < -3.0]            # 한 번에 파일 반쪽씩만 보인다
    half_b = terrain[terrain[:, 1] >= -3.0]
    m = LD.LidarMap.for_machine(g)
    m.add(S.LidarScan(half_a, sensor), q, g)
    p1 = m.detect(g)
    assert np.linalg.norm(p1.centroid_xy - [4.0, -3.0]) > 0.5, "반쪽만 보면 치우쳐야 정상"
    m.add(S.LidarScan(half_b, sensor), q, g)
    p2 = m.detect(g)
    assert np.linalg.norm(p2.centroid_xy - [4.0, -3.0]) < 0.3
    # 최근 관측이 덮어쓴다: 파일을 평평하게 다시 보면 파일이 사라져야 한다
    flat = terrain.copy(); flat[:, 2] = 0.0
    m.add(S.LidarScan(flat, sensor), q, g)
    assert m.detect(g) is None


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
