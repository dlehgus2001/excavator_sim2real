"""
interface.py — 스펙 단일 출처 (Single Source of Truth)

core / sim_isaac / hw_jetson 이 **모두 이 파일 하나**를 읽는다.
상수는 여기서만 정의한다. sim 과 hw 가 어긋나지 않게 하는 유일한 장치다.

규칙: 이 파일과 excavator_core/* 는 isaacsim / isaaclab / omni 를 import 하지 않는다.
      표준 파이썬 + numpy 만 쓴다. Jetson 에서도 그대로 돈다.

출처 표기
---------
  [URDF]  assets/excavator_with_meshes.urdf 에서 직접 읽은 값.
  [FIT]   demos/ep_0044.npz 에 기록된 버킷 좌표에 FK 를 맞춰 역산한 값.
          잔차 평균 2e-6 m (tools/analyze_demo.py 로 재현 가능) — 추정이 아니라 확정값.
  [TODO]  아직 확정 안 됨. 실기 도착 후 실측 대기.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ─────────────────────────────────────────────────────────────────────
#  제어 주기
# ─────────────────────────────────────────────────────────────────────
CONTROL_HZ: float = 10.0                 # [URDF 무관] v1 데모 수집 주기 (60Hz / decimation 6)
CONTROL_DT: float = 1.0 / CONTROL_HZ
PHYSICS_HZ: float = 60.0                 # sim 물리 주기
ACTION_REPEAT: int = int(round(PHYSICS_HZ / CONTROL_HZ))   # = 6

# ─────────────────────────────────────────────────────────────────────
#  관절 정의 — 순서 고정. 모든 층이 이 순서를 따른다.
# ─────────────────────────────────────────────────────────────────────
JOINT_NAMES: tuple[str, ...] = ("boom", "stick", "bucket", "cab")
N_JOINTS: int = len(JOINT_NAMES)

# [SIM] Isaac Sim 6.0.1 이 excavator.usd 에서 보고한 DOF 순서 (2026-07-20 프로브 확인).
#       cab 이 맨 앞, 바퀴 4 개가 중간, arm 이 뒤 — 자연 순서가 아니다.
SIM_DOF_ORDER: tuple[str, ...] = (
    "cab_joint", "wheel_bl_joint", "wheel_br_joint", "wheel_fl_joint",
    "wheel_fr_joint", "boom_joint", "stick_joint", "bucket_joint",
)
# JOINT_NAMES 순서 -> SIM_DOF_ORDER 인덱스.
# 런타임 코드는 이 상수를 믿지 말고 **이름으로 조회**할 것. 여기 값은 대조용이다.
ARM_DOF_INDEX: tuple[int, ...] = (5, 6, 7, 0)

# [URDF] 관절 한계 (rad).
JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "boom":   (-0.6981, 0.5091),         # -40.0° ~ +29.2°
    "stick":  (-0.7131, 1.2217),         # -40.9° ~ +70.0°
    "bucket": (-0.1000, 2.7800),         #  -5.7° ~ +159.3°
    "cab":    (-3.1416, 3.1416),         # 무한 회전 아님. ±180°
}
JLIM_LO = np.array([JOINT_LIMITS[n][0] for n in JOINT_NAMES], dtype=np.float64)
JLIM_HI = np.array([JOINT_LIMITS[n][1] for n in JOINT_NAMES], dtype=np.float64)


def clamp_joints(q: np.ndarray) -> np.ndarray:
    """관절 벡터를 한계 안으로 clamp. 입력 shape (..., 4)."""
    return np.clip(q, JLIM_LO, JLIM_HI)


# ─────────────────────────────────────────────────────────────────────
#  운동학 체인 — [URDF] 관절 원점 (부모 링크 기준 오프셋, m)
#
#  base_link --cab(z축)--> cab --boom(y축)--> boom --stick(y축)--> stick
#            --bucket(y축)--> bucket --(고정 오프셋)--> tip
#
#  모든 관절의 rpy 가 0 이라 체인이 단순하다. 관절 부호는 URDF 그대로(+1).
# ─────────────────────────────────────────────────────────────────────
P_CAB    = np.array([0.688,  0.000,  0.218])   # [URDF] base_link -> cab
P_BOOM   = np.array([0.518, -0.138,  0.551])   # [URDF] cab       -> boom
P_STICK  = np.array([4.015,  0.000,  2.185])   # [URDF] boom      -> stick
P_BUCKET = np.array([0.226,  0.000, -3.150])   # [URDF] stick     -> bucket

# [FIT] 버킷 프레임 원점(피벗) 기준 tip 위치.
#       URDF 의 bucket collision[3] 중심 (0.25, 0, -1.433) 과 정확히 일치한다.
#       = v1 데모의 obs[:, 8:11] 이 기록하던 바로 그 점.
P_TIP_IN_BUCKET = np.array([0.250, 0.000, -1.433])

# 파생 링크 길이 (참고용 — FK 는 위 벡터를 그대로 쓴다)
L_BOOM  = float(np.linalg.norm(P_STICK))       # 4.571 m
L_STICK = float(np.linalg.norm(P_BUCKET))      # 3.158 m
L_BKT   = float(np.linalg.norm(P_TIP_IN_BUCKET))  # 1.455 m

# base_link 원점의 월드 위치 — **로봇 속성이 아니라 씬 배치값이다.**
# 하드코딩하지 말 것. sim 스크립트는 실제 프림 자세를 읽어 geometry 를 만든다.
#   [FIT] v1 데모(ep_0044)를 수집한 씬에서의 값. FK 재현이 이 값에서만 성립한다.
BASE_Z_V1: float = 1.435
#   [SIM] excavator.usd 를 빈 씬에 그냥 참조했을 때의 기본 높이 (2026-07-20 프로브).
#         바퀴가 지면에 닿는 자세. v1 씬은 여기서 0.733 m 더 높았다.
BASE_Z_USD_DEFAULT: float = 0.7021

# ─────────────────────────────────────────────────────────────────────
#  관절 드라이브 게인
#
#  [SIM] excavator.usd 원본값: stiffness 625, damping 5~10, max_force 1.5e4~5e4.
#        붐 길이가 4.5 m 라 이 강성으로는 중력에 팔이 주저앉는다.
#  [v1]  Isaac Lab ImplicitActuatorCfg 는 4e5 / 4e3 을 썼다.
#        Isaac Lab 을 안 쓰는 지금은 우리가 직접 USD 드라이브에 써 넣는다.
#  [SIM] 2026-07-20 ep_0044 open-loop 재생으로 강성을 스윕해 재측정했다.
#        정지 오차는 중력토크/강성이라 4e5 로는 팔이 처진다:
#            4.0e5 -> 평균 0.214  최대 0.446 rad
#            1.0e6 -> 평균 0.071  최대 0.172
#            4.0e6 -> 평균 0.029  최대 0.118
#            1.6e7 -> 평균 0.008  최대 0.020   <- 채택
#            6.4e7 -> 평균 0.007  최대 0.036   (더 굳혀도 최대오차는 되레 나빠진다)
#        판정 기준 0.05 rad 을 넘기지 않는 가장 무른 값으로 1.6e7 을 쓴다.
#
#  **단위**: 아래는 전부 rad 기준이다. USD 회전 드라이브 속성은 deg 기준이라
#  기록할 때 57.296 로 나누고(강성·감쇠) 곱해야(속도) 한다.
#  이 변환은 sim_isaac/_bootstrap.set_arm_drive_gains 가 담당한다.
# ─────────────────────────────────────────────────────────────────────
DRIVE_STIFFNESS: float = 1.6e7
DRIVE_DAMPING: float = 2.5e4           # 4e3 * sqrt(1.6e7/4e5) — 감쇠비 유지
DRIVE_MAX_FORCE: float = 2.0e5
#   = 작동기(유압) 토크 한계. 200 kN·m 는 kinematic replay 검증용 stiff 기본값이다.
#   **twin 충실도용 실제값은 [TODO]**: 실기 PC-490 유압 권한(실린더력×모멘트암, 1:14.5 환산).
#   이 값을 원하는 현상이 나오게 역튜닝하지 말 것 — 실기 스펙으로 정한다.
DRIVE_MAX_VELOCITY: float = 5.0        # rad/s. 데모 최대 요구 1.35 rad/s 이므로 여유 있다.
#   USD 원본 maxJointVelocity 17.99 는 **deg/s** 이며 = 0.314 rad/s —
#   v1 이 겪은 "0.314 rad/s 고착" 이 정확히 이 값이다. rad 로 읽으면 안 된다.

# ─────────────────────────────────────────────────────────────────────
#  스케일 프리셋
#
#  v1 시뮬 모델과 실기(Fumotec PC-490, 1:14.5)는 크기가 다르다.
#  같은 코드를 쓰되 SCALE 하나로 구분한다. 섞이면 모든 숫자가 무의미해진다.
# ─────────────────────────────────────────────────────────────────────
SCALE_V1: float = 1.0
SCALE_FUMOTEC: float = 1.0 / 14.5        # [TODO] 실기 도착 후 링크 실측으로 교정

# ─────────────────────────────────────────────────────────────────────
#  작업 영역 (v1 씬 기준, m)
# ─────────────────────────────────────────────────────────────────────
PILE_NOMINAL = np.array([4.0, -3.0, 0.6])    # 굴착 대상 중심
DROP_NOMINAL = np.array([4.0,  3.0, 0.0])    # 하역지 중심

# [FIT] ep_0044 에서 실제로 tip 이 지나간 범위. 작업영역 설계의 근거.
TIP_R_RANGE:  tuple[float, float] = (2.70, 7.54)     # cab 축 기준 수평 반경
TIP_TH_RANGE: tuple[float, float] = (-0.861, 0.813)  # 방위 (rad) = -49.3° ~ +46.6°
TIP_Z_RANGE:  tuple[float, float] = (0.14, 1.43)

# ─────────────────────────────────────────────────────────────────────
#  D435if 카메라 사양 [SPEC] — RealSense D435if 데이터시트
#  depth 와 RGB 는 화각이 다르다(한 센서에 이미저 2개). 굴착영역 가시율은 depth 기준.
# ─────────────────────────────────────────────────────────────────────
CAM_DEPTH_FOV_DEG: tuple[float, float] = (87.0, 58.0)   # (수평, 수직)
CAM_RGB_FOV_DEG:   tuple[float, float] = (69.0, 42.0)
CAM_RANGE_M:       tuple[float, float] = (0.3, 3.0)     # 실물 유효 depth 거리
# [SPEC] D435if depth 해상도. Intel 권장 동작 해상도 848×480(최적 depth 품질). 최대는 1280×720.
#   hFOV 87 로 focal 을 맞추면 848×480 정사각픽셀에서 vFOV≈56.5°(스펙 58°에 근접).
CAM_RESOLUTION:    tuple[int, int] = (848, 480)

# ⚠️ 스케일: v1 USD 는 실물 크기(1:1), 실기는 1:14.5. **FOV(각도)는 스케일 무관**이나
#    거리는 아니다. 전체 크기 모델로 볼 땐 유효거리를 ×(1/SCALE)=×14.5 환산해 클리핑을 준다.
CAM_RANGE_FULLSCALE_M: tuple[float, float] = (
    CAM_RANGE_M[0] / SCALE_FUMOTEC, CAM_RANGE_M[1] / SCALE_FUMOTEC)   # ≈ (4.35, 43.5)

# 장착 후보 (base_link 로컬, m). 굴착기 도착 전 CP3 로 최저 가시율 최대인 곳을 고른다.
#  [TODO] 실기 치수로 확정. 지금은 v1 전체크기 기준 대략값.
CAM_MOUNT_CANDIDATES: dict[str, tuple[float, float, float]] = {
    "cab_top":       (0.0,  0.0, 3.0),  # cab 상단(회전축 위)
    "operator_roof": (1.2,  0.9, 2.9),  # 운전실 지붕 평평한 곳(전방+좌측). [FIT-SIM] survey 로 확정
    "boom_base":     (0.6, -0.4, 1.0),  # 붐 기부 옆
    "counterweight": (-1.5, 0.0, 2.0),  # 카운터웨이트 위(뒤)
}

# [FIT-SIM] 기체 자기 몸통(섀시·상부구조)이 점군에서 차지하는 최대 반경(cab 축 기준, m).
#   survey 융합맵의 반경별 융기 분포에서 기체(r<5, 최대 1.86 m)와 파일(r>5)이 갈렸다
#   (RESEARCH_LOG [31]). gridmap.detect_pile 의 min_r 로 써서 로봇이 자기 몸을 파일로
#   착각하는 걸 막는다. ⚠️ 하드컷은 근사 — 가까운 파일 일반화는 카메라 프레임 기체 마스크 필요.
#   [TODO] 실기(1:14.5) 실측으로 교정. 실물은 이 값 × SCALE_FUMOTEC 대역.
MACHINE_FOOTPRINT_R_M: float = 5.0

# ─────────────────────────────────────────────────────────────────────
#  격자 관측 스펙 — [TODO] D435if 화각/거리 확정 후 재조정
# ─────────────────────────────────────────────────────────────────────
GRID_RES_M: float = 0.05
GRID_EXTENT_M: float = 6.0
GRID_N: int = int(round(GRID_EXTENT_M / GRID_RES_M))     # 120
GRID_ORIGIN_XY = np.array([1.0, -3.0])                   # 격자 (0,0) 셀의 world xy

# ─────────────────────────────────────────────────────────────────────
#  3D LiDAR — Ouster OS1 SR 128 (연구실 보유)
# ─────────────────────────────────────────────────────────────────────
# [SPEC] OS1 Rev7 데이터시트: 128ch, 수직 FOV 45°(+22.5~−22.5°), 수평 360°, 1024×10Hz,
#   최소거리 0.5 m, 10% 반사율 90 m. 'SR' 모델 고유 사양은 공개 자료로 확인하지 못했다
#   → [TODO] 연구실 실물 데이터시트로 최대거리 등을 교정.
LIDAR_CHANNELS: int = 128
LIDAR_VFOV_DEG: tuple[float, float] = (-22.5, 22.5)
# [SPEC] 동작 모드(수평 해상도 × 회전 Hz). OS1 이 지원하는 조합만: 512·1024·2048 ×10 Hz,
#   512·1024 ×20 Hz. 실물 설정에 맞춰 바꾼다. 점 수 ≈ 128 × 해상도 (512 → 약 2.8만/회전).
LIDAR_MODES: tuple[tuple[int, int], ...] = ((512, 10), (1024, 10), (2048, 10), (512, 20), (1024, 20))
LIDAR_H_RES: int = 512
LIDAR_HZ: int = 10
LIDAR_RANGE_M: tuple[float, float] = (0.5, 90.0)    # (최소 [SPEC], 최대 [TODO] SR 실값)


def lidar_isaac_variant(h_res: int = LIDAR_H_RES, hz: int = LIDAR_HZ) -> str:
    """[SIM] Isaac 6.2.0 Ouster 프로파일 이름. OS1 SR 전용 프로파일은 없다 → 같은 128ch
    OS1 Rev7 프로파일을 쓰고 거리는 LIDAR_RANGE_M 으로 클리핑한다."""
    if (int(h_res), int(hz)) not in LIDAR_MODES:
        raise ValueError(f"OS1 에 없는 모드 {h_res}×{hz}Hz — 가능: {LIDAR_MODES}")
    return f"OS1_REV7_128ch{int(hz)}hz{int(h_res)}res"


LIDAR_ISAAC_VARIANT: str = lidar_isaac_variant()
# [SIM] 병렬 RTX 학습 env 의 렌더 간격(물리 step 수). 렌더 1회 비용은 LiDAR 수에 비례하고
#   (128 env 에서 1회 ≈ 0.5 s, 시간의 80%, 2026-10-22 프로파일) 물리 step 수와는 무관하다.
#   = ACTION_REPEAT → 제어 step 당 1회(마지막 물리 step 뒤). 1 = 매 물리 step(이전 동작).
#   ⚠️ GMO 시각은 렌더러(벽시계) 기준이라 렌더 1회의 점 수는 간격과 상관없이 비슷하다(평균
#   약 1.26만 점, 회전의 0.08~1.0 조각) → 제어 step 당 점 수가 간격에 반비례해 준다.
#   ACTION_REPEAT 의 약수여야 한다.
LIDAR_RENDER_INTERVAL: int = ACTION_REPEAT
# [SIM] 장착 방식 — "front"(기본) | "cab".
# front: 기체 정면 고정 삼각대. 파일·드롭존 대칭축(cab 축 기준 +x) 위, 두 구역보다 멀리서
#   기체를 마주 본다(사용자 결정 2026-10-20). (x, y, h): x·y = cab 회전축 기준 base 프레임
#   수평 위치, h = 지면 위 높이 (m). 숙임 10° 면 수직 FOV −32.5~+12.5° 라 지면은 센서 앞
#   4.7 m 부터, 기체 쪽은 높이 ~5.7 m 까지 본다.
#   ⚠️ v1 교훈: 고정 외부 센서는 굴착 중 팔이 더미를 가린다(centroid +3 m) — 검출은 팔이
#   비킨 순간(스윙·하역 중)의 scan 으로 갱신되게 지도에 누적한다. [TODO] 실험장 배치로 확정.
LIDAR_MOUNT: str = "front"
LIDAR_MOUNT_FRONT: tuple[float, float, float] = (12.0, 0.0, 3.0)
LIDAR_FRONT_PITCH_DEG: float = 10.0
# cab: cab 프레임(cab 과 같이 돈다), 운전실 위 좌전방 마스트. [TODO]
LIDAR_MOUNT_CAB: tuple[float, float, float] = (1.0, 0.9, 3.1)
# [SIM] cab 장착 시 앞으로 숙이는 각(도). 수평 장착이면 수직 FOV ±22.5° 때문에 높이 4.7 m 에서
#   지면이 11.9 m 밖에서야 보여 r≈4.5 m 의 파일이 안 보인다(2026-10-20 6.2.0 실측). 40° 면
#   전방 지면 ≈2.4~15 m 를 본다. [TODO] 실기 마운트 설계 시 확정.
LIDAR_PITCH_DEG: float = 40.0
# [SIM] GUI 점군 표시 상한(점) · 표시 거리(m). **표시만** 줄인다 — 검출은 전체 점을 쓴다.
LIDAR_SHOW_MAX_POINTS: int = 8000
LIDAR_SHOW_RANGE_M: float = 25.0

# [SIM] 기체 자기 몸 박스 — LiDAR self-filter. 6.2.0 USD 링크 bbox 실측(2026-10-20) + 여유 0.2 m.
#   (중심 xyz, 반치수 xyz). 하부(섀시+바퀴)는 base_link 프레임, 상부(운전실·카운터웨이트)는
#   cab 프레임(cab 회전축 원점) 기준. [TODO] 실기는 실측 치수로.
BODY_BOX_BASE: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (0.275, 0.0, -0.525), (2.255, 1.42, 0.975))
BODY_BOX_CAB: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (-0.188, 0.07, 1.54), (1.79, 1.51, 1.74))
# [SIM] 팔 self-filter 반경 — FK 체인 선분에서 이 거리 안의 점을 버린다. 버킷은 폭 1.9 m 라
#   마지막 구간(버킷 피벗→tip)만 키운다. 0.8 m 에선 버킷 옆면이 남아 파일 높이 2.57 m·
#   중심오차 1.1 m 로 오염됐다(2026-10-20 6.2.0 scan 실측) → 1.0 / 1.3 에서 잔여 0점.
LIDAR_ARM_FILTER_R_M: float = 1.0
LIDAR_BUCKET_FILTER_R_M: float = 1.3

# [SIM] LiDAR 높이격자 — cab 축 중심 24 m × 24 m (팔 도달 7.5 m 를 넉넉히 덮는다).
#   LiDAR 점은 거리에 따라 듬성해 10 cm 셀이면 파일이 조각나 엉뚱한 조각을 잡는다(합성 점군
#   75 점/m² 에서 중심 오차 1.2 m). 20 cm 셀 + 1칸 메우기에서 오차 ~1 cm (2026-10-20).
LIDAR_GRID_EXTENT_M: float = 24.0
LIDAR_GRID_RES_M: float = 0.20
LIDAR_GRID_FILL_ITERS: int = 1

# ─────────────────────────────────────────────────────────────────────
#  참조 데모
# ─────────────────────────────────────────────────────────────────────
REFERENCE_DEMO: str = "ep_0044"          # demos/ep_0044.npz — 56 step, 5.6 s
DEMO_OBS_LAYOUT: dict[str, slice] = {    # v1 22D obs 의 구성
    "joint_pos":   slice(0, 4),
    "joint_vel":   slice(4, 8),
    "tip_world":   slice(8, 11),
    "pile_rel":    slice(11, 14),
    "drop_rel":    slice(14, 17),
    "is_loaded":   slice(17, 18),
    "prev_action": slice(18, 22),
}


# [SPEC] 중력가속도 — sim 씬 중력 설정에 쓴다.
G_ACCEL: float = 9.81


@dataclass(frozen=True)
class RigSpec:
    """런타임 구성 요약 — sim/hw 러너가 이 하나를 받는다."""
    scale: float = SCALE_V1
    control_hz: float = CONTROL_HZ
    base_z: float = BASE_Z_V1
    grid_n: int = GRID_N
    grid_res_m: float = GRID_RES_M


RIG_V1 = RigSpec(scale=SCALE_V1, base_z=BASE_Z_V1)
RIG_FUMOTEC = RigSpec(scale=SCALE_FUMOTEC, base_z=BASE_Z_V1 * SCALE_FUMOTEC)


def summary() -> str:
    return (f"[interface] {CONTROL_HZ:.0f}Hz  joints={JOINT_NAMES}  "
            f"boom={L_BOOM:.3f}m stick={L_STICK:.3f}m bkt={L_BKT:.3f}m  "
            f"grid={GRID_N}x{GRID_N}@{GRID_RES_M}m")


if __name__ == "__main__":
    print(summary())
    print("JLIM_LO", np.round(JLIM_LO, 4))
    print("JLIM_HI", np.round(JLIM_HI, 4))
# ── 연속 굴착 (docs/continuous_excavation_design.md) ──
# New CX_* constants only. [SPEC] Zhao et al. 2026 pp.4–6; lengths use [SIM] D2.
CX_TRACKER_HZ = 20.0
CX_TRACKER_REPEAT = 3  # [SPEC p.5] 60 Hz physics / 20 Hz policy
CX_LEN_SCALE = 2.5  # [SIM] D2
CX_DIST_NORM_M = 1.13 * CX_LEN_SCALE
CX_PATH_TUBE_M = 0.04 * CX_LEN_SCALE
CX_WP_TOL_MID_M = 0.40 * CX_LEN_SCALE
CX_WP_TOL_END_M = 0.25 * CX_LEN_SCALE
CX_BRAKE_RADIUS_M = 0.5 * CX_LEN_SCALE
CX_PREDIG_DR_M = 0.2723 * CX_LEN_SCALE
CX_PREDIG_DZ_M = 0.5957 * CX_LEN_SCALE
CX_PITCH_APPROACH_DEG = 70.0
CX_PITCH_CARRY_DEG = 180.0
CX_RATE_MAX_POS = CX_RATE_MAX_NEG = (0.45, 0.90, 1.35, 0.99)  # [FIT] ep_0044
CX_DEADZONE_POS = CX_DEADZONE_NEG = (0.08,) * 4  # [SIM D3 / TODO] hydraulics
CX_ACTION_FILTER_ALPHA = 0.3  # [SIM I-10]
CX_ACTUATOR_TAU_S = 0.10  # [SIM I-12]
CX_EPISODE_STEPS = 200  # [SIM I-14]
CX_REWARD_W = dict(progress=5., dist=.3, path=.5, pitch=.2, dact=.05, mag=.01,
                   step=.001, dz=.03, wp_bonus=1., done_bonus=10., stop_v=.20, stop_va=.10)
CX_PPO = dict(n_envs=80, n_steps=128, batch_size=1024, n_epochs=3, lr=1e-4,
              clip=.2, gae=.95, gamma=.99, net=(256, 256), total_steps=2_000_000)
CX_SEL_W = (.35, .25, .20, .10, .10)
CX_SEL_MIN_CONF = .70
CX_SEL_MIN_POINTS = 3
CX_SEL_RELH = (.15, .80)
CX_SEL_SLOPE_DEG = (10., 45.)
CX_SEL_MIN_SCORE = .45
CX_SEL_ASSOC_CELLS = 3
CX_SEL_CONFIRM = 3
CX_SEL_MARGIN = .10
CX_SEL_DROPOUT = 10
# [SIM] I-1..I-7: confidence, roughness and brick-scale ROI interpretations.
CX_SEL_MIN_SOIL_M = .30
CX_SEL_CONF_WINDOW = 5
CX_SEL_H_REF_M = 1.5
CX_SEL_E_REF_M = 1.
CX_SEL_R_REF_M = .3
CX_SEL_MIN_CELLS = 10
CX_SEL_DROP_MARGIN_M = .5
CX_WORK_R_M = (3., 7.)
CX_DUMP_Z_M = 2.5
CX_FD_SPEED = .5  # [SPEC p.5] Fixed Dig feedback controller
CX_FD_TOL = .07
CX_FD_HOLD_S = .15
CX_FD_TIMEOUT_S = 10.
CX_FD_PEN_M = .4  # [SIM I-17] joint-space substitution, not ACT
CX_FD_PULL_RAD = .35
CX_FD_CURL_BUCKET_RAD = 2.2
CX_FD_LIFT_RAD = .45
CX_DUMP_BUCKET_RAD = 0.  # [SIM I-18]
CX_DUMP_HOLD_S = 1.
CX_ACT_H = 20  # [SPEC pp.4–5] interface only; ACT unavailable
CX_ACT_L = 10
CX_ACT_CAP = 130
CX_ACT_INACTIVE = .05  # [SIM]
CX_WATCHDOG_S = .25  # [SIM] motion authority
CX_MAX_LEAD_RAD = .10
CX_HANDOFF_ZERO_TICKS = 2
CX_SELECT_WINDOW_S = 8.  # [SPEC p.6]
CX_SELECT_RETRY_S = 12.
CX_MOVE_TIMEOUT_S = 30.  # [SPEC p.5]
CX_PITCH_OFFSET_DEG = float(np.degrees(np.arctan2(-P_TIP_IN_BUCKET[2], P_TIP_IN_BUCKET[0])))  # [URDF]
CX_TIP_V_REF = 2.0  # [SIM] observation normalization
CX_SAFE_Q_LO = (-.60, -.40, .10, -1.3)  # [SIM I-15] task sampling
CX_SAFE_Q_HI = (.20, 1.0, 2.4, 1.3)
CX_DLS_KP = 1.5  # [SIM] DLS baseline
CX_DLS_TIP_MAX = 1.5
CX_DLS_PITCH_KP = 1.0
CX_DLS_DAMPING = 1e-3

# Brick -> existing DropZone PPO contract (append-only; prior bytes preserved).
BB_N_BRICKS = 380                    # [SIM: collect_boulder_demo default; user correction]
BB_BOX_R_IN = 1.47                   # [SIM: radius 1.5 - panel half-thickness .03]
BB_BOX_WALL_TOP = .8                 # [SIM: add_drop_zone defaults]
BB_MARGIN_M = .02                    # [TODO] conservative metric margin
BB_SUPPORT_TOL_M = .035              # [TODO] PhysX contact/support tolerance
BB_BUCKET_CLEAR_M = 1.1              # [SIM] bucket half-width plus clearance
BB_SPEED_M_S = .05                   # [TODO] settled threshold
BB_ANG_SPEED_RAD_S = .2              # [TODO] settled threshold
BB_SETTLE_STEPS = 10                 # [TODO] 1 second at CONTROL_HZ
BB_FINAL_SETTLE = 60                 # [TODO] terminal physical settling steps
BB_RATE_MAX = np.array([.45,.90,1.35,.99])  # [FIT ep_0044] no proxy dynamics
BB_TGT_LEAD = .15                    # [TODO] position-drive anti-windup
BB_NEAREST = 8                       # [TODO] privileged observation capacity
BB_OBS_DIM = 57                      # [SIM] fixed contract
BB_OBS_DISTANCE_M = 8.               # [TODO] observation scale
BB_REACH_SCALE_M = 2.                # [TODO] shaping distance
BB_LIFT_ORIGIN_M = .25               # [SIM] existing capture heuristic
BB_LIFT_SCALE_M = 1.                 # [TODO] shaping scale
BB_EPISODE_STEPS = 600               # [TODO] 60 s
BB_GOAL_COUNT = 1                    # [TODO] initial task success threshold
BB_BASE_TOL = 1e-3                   # [SIM] frozen-base error tolerance m/rad
# [SIM] 굴착 작업 관절 목표 상한 — URDF 한계 안쪽으로 stick 만 줄인다. USD 에 팔-몸체 self-collision 이
#   없어 stick 을 접으면 버킷이 하부·운전실을 그대로 관통한다(GUI 확인 2026-10-25). FK 스캔(cab 0,
#   boom·bucket 전 범위)에서 버킷이 몸체 bbox 와 겹치는 비율: stick 0.4 → 13%, 0.6 → 64%, 0.8 → 95%,
#   1.22 → 99%. 0.65 에서도 76% 가 겹치므로(뒤를 보면 stick 0 에서도 2%) 상한만으론 충돌을 다 막지 못한다.
#   관측 정규화는 URDF 한계(JLIM_*) 그대로.
SOIL_TASK_JLIM_HI = JLIM_HI.copy()
SOIL_TASK_JLIM_HI[JOINT_NAMES.index("stick")] = .65
BB_TIP_MIN_Z = -.3                   # [TODO] underground failure
BB_ESCAPE_R_M = 9.                   # [TODO] workspace radius
BB_ESCAPE_MIN_Z = -.5                # [TODO] escaped brick threshold
BB_CAPTURE_R_M = 1.4                 # [SIM] original count_captured heuristic
BB_LIDAR_READ_EVERY = 10             # [TODO] info-only sensor cadence
BB_INITIAL_SETTLE = 200              # [SIM] original demo
BB_RESET_SETTLE = 30                 # [TODO] validate after reset
BB_RESET_RETRIES = 3                 # [TODO] bounded reset recovery
BB_RESET_SHIFT_M = .2                # [TODO] rigid pile translation
BB_RESET_YAW_RAD = np.pi/12          # [TODO] rigid pile rotation
BB_RESET_ARM_RAD = .05               # [TODO] arm jitter
BB_RESET_CAB_RAD = .15               # [TODO] cab jitter
BB_RESET_BOX_MARGIN_M = .3           # [TODO] reset exclusion zone
BB_REWARD_W = dict(deposit=10., progress=2., action=.01, smooth=.05,
                   time=.001, energy=1e-7, stall=.1, escaped=1.,
                   success=10., failure=10., underground=5.)  # [TODO]; action/smooth/time [10 p4]
BB_PPO_CONFIG = dict(n_steps=2048, batch_size=256, n_epochs=5, gamma=.99,
                     gae_lambda=.95, clip_range=.2, learning_rate=3e-4,
                     max_grad_norm=.5, policy_kwargs=dict(net_arch=[256,256]))  # [TODO]; gamma/lambda/clip [12 p7]
BB_RESET_MAX_PENETRATION_M = .03      # [TODO] reset OBB SAT overlap tolerance, ground uses BB_MARGIN_M

# ── MPM 흙 (Kumar lab CB-Geo MPM / diffmpm 이식, docs/soil_mpm.md) ──────────────
# Mohr-Coulomb 탄소성 연속체(CB-Geo `materials/mohr_coulomb`)를 MLS-MPM(2차 B-spline, APIC)으로 푼다.
# 버킷은 6 패널 OBB 를 움직이는 강체 경계로 넣고, 격자 절점에서 Coulomb 마찰 접촉
# (CB-Geo `contacts/contact_friction`, Bardenhagen 2001) 으로 흙 운동량을 바꾼 만큼을 반력으로
# 버킷 링크에 되돌린다(양방향). 상수는 전부 이 블록에서만 정의한다.
MPM_DX_M: float = 0.10                 # [SIM] 배경 격자 간격. 버킷 바닥판 두께 0.20 = 2 칸
MPM_PPC_1D: int = 2                    # [SIM] 축당 입자 수 → 셀당 8 입자, 입자 간격 0.05 m
MPM_DOMAIN_LO = np.array([0.0, -6.5, 0.0])   # [SIM] env 원점 기준. 파일(4,-3)·드롭존(4,3)·스윙 경로 포함
MPM_DOMAIN_HI = np.array([8.0,  6.5, 6.0])   # [SIM] 버킷 운반 높이(≈4.5 m)까지
# 기본 흙 = **축축한 모래(거의 포화, 불포화)** (11-02 사용자 결정). 공극 물의 표면장력(흡입력)이 겉보기 점착력을
#   만들어 흙이 뭉치고 덩어리로 담긴다. 완전 포화(Sr = 1)면 흡입력이 사라져 점착력 0 + 간극수압 문제가 된다 —
#   그건 이 단상 Mohr-Coulomb 으로 못 푼다(2상 MPM 필요, CB-Geo 도 two-phase 는 미병합 브랜치뿐).
#   ⚠️ CB-Geo 의 변형 연화(peak → residual 점착력)는 이식하지 않았다: 한 번 깨진 흙도 점착력을 유지한다.
MPM_DRY_DENSITY: float = 1600.0        # [SPEC] 건조 모래 겉보기 밀도 kg/m³ (문헌 1400~1800). 이전 기본값(~11-01)
MPM_DENSITY: float = 1900.0            # [SPEC] 축축한 모래: 건조 1600 + 공극률 0.40(= 1 − 1600/2650) × 포화도 ≈ 0.75 × 물 1000
MPM_YOUNGS_PA: float = 2.0e6           # [SIM] 실시간용으로 낮춘 강성. 실제 느슨한 모래 1e7~5e7.
                                       #   소성 유동이 지배적이라 흐름 모양엔 영향이 작고, 탄성파 속도
                                       #   (= 안정 dt)만 바뀐다. 1900 kg/m³ 에서 38 m/s.
MPM_POISSON: float = 0.30              # [SPEC] 모래 문헌값
MPM_FRICTION_DEG: float = 33.0         # [SPEC/TODO] 모래 내부마찰각(물기로 거의 안 바뀜). 실험장 흙으로 교정
MPM_DILATION_DEG: float = 3.0          # [TODO] 팽창각 ψ (비연합 유동, CB-Geo `dilation`)
# [SPEC/TODO] 겉보기(모관) 점착력. 축축한 모래 문헌 1~5 kPa(포화도 중간에서 최대, 포화에 가까울수록 작다).
#   3 kPa → 무지지 기둥이 서는 높이 2c·tan(45°+φ/2)/γ ≈ 0.6 m, 연직 절토 ≈ 1.2 m. 건조 모래는 0.
MPM_COHESION_PA: float = 3.0e3
# [TODO] 인장 강도(CB-Geo `tension_cutoff`). 모관 인장 ≈ 수백 Pa~1 kPa. 꼭짓점 c·cot φ(4.6 kPa) 이하여야 한다.
MPM_TENSION_CUTOFF_PA: float = 1.0e3
MPM_BUCKET_FRICTION: float = 0.47      # [TODO] 흙-강판 마찰 tan(25°). 문헌대 20~30°
MPM_BUCKET_SKIN_M: float = 0.0         # [SIM] 버킷 경계조건을 거는 절점: sdf < skin (A/B 는 docs/soil_mpm.md)
# [SIM] MPM 버킷 벽 안쪽면을 보이는 버킷 면보다 이만큼 안으로 둔다. USD 콜라이더는 뒤판·바닥판은 보이는 면을
#   두께 가운데(안쪽면이 10 cm 안)에 두지만 옆판은 안쪽면 = 보이는 면이라, 지름 6.5 cm 로 그려지는 흙 입자가
#   옆벽 밖으로 반쯤 나오고 MPM↔PhysX 버킷 어긋남(텔레옵 최대 6 cm)이 더해지면 옆으로 뚫고 나가 보였다.
#   보이는 버킷은 윗판(z = 0, 1.0 × 1.0 m)도 막혀 있는데 USD 콜라이더엔 없다 — MPM 은 둘 다 고친 판을 쓴다
#   (S.BUCKET_MPM_PANELS, 11-01 사용자 "흙을 펄 때 뒤로·양 옆으로 빠져나간다").
MPM_BUCKET_WALL_INSET_M: float = 0.05
# [SIM] 버킷 밖 링크(차체·cab·붐·스틱)는 USD 의 **보이는 메시**를 흙 경계로 쓴다 — PhysX 콜라이더는 상자 하나씩이라
#   굽은 붐·운전석이 빠지고 스틱은 관절 0.52 m 만 덮는다(11-01 USD 대조). 메시는 닫혀 있지 않으므로 삼각형에서
#   이 거리 안을 막힌 껍질로 본다(흙이 보이는 면에서 이만큼 떨어져 멈춘다). 격자 절점 간격의 절반이면 절점 하나는
#   반드시 껍질 안에 든다.
MPM_LINK_SHELL_M: float = 0.05
MPM_GROUND_FRICTION: float = 0.65      # [SIM] 지반 = 흙 위 흙 ≈ tan φ
MPM_WALL_FRICTION: float = 0.47        # [TODO] 드롭존 울타리(강판 가정)
MPM_CFL: float = 0.30                  # [SIM] dt ≤ CFL·dx / max(c_p, |v|)
MPM_MAX_SUBSTEPS: int = 64             # [SIM] 물리 1 step 당 상한 (넘으면 오류 — 조용히 자르지 않음)
MPM_PILE_RADIUS_M: float = 2.6         # [SIM] 원뿔 더미 반경 (≈ 11 m³, 8.8 만 입자). 11-02 사용자 "흙이 너무 적다" → 2.0(5 m³)
                                       #   에서 키웠다. 파일 (4, −3) 에서 차체 원점까지 2.4 m 여유, 도메인 y −6.5 안
MPM_PILE_HEIGHT_M: float = 1.56        # [SIM] 높이 → 경사 31°(< φ, 처음부터 안정)
MPM_CYCLE_CUT_DEPTH_M: float = 0.35    # [SIM] 스크립트 굴착 사이클이 더미 표면 아래로 벗기는 tip 깊이 (S.dig_cycle_segments)
MPM_DROP_WALL_T_M: float = 0.20       # [SIM] 드롭존 울타리를 MPM 에선 두께 0.20 의 막힌 링으로 본다
                                       #   (USD 패널은 0.06 두께에 틈 40% — 흙이 새므로 연속 링으로 대체)
MPM_BUCKET_IN_Y_M: float = 0.85        # [SIM] '버킷 안' 판정 반폭 (옆판 안쪽면 0.50~0.92 m)
MPM_BUCKET_HEAP_M: float = 0.30        # [SIM] 입구(버킷 x = 0 면) 밖으로 쌓인 고봉까지 버킷 안으로 센다
MPM_SURFACE_RES_M: float = 0.10        # [SIM] 렌더·LiDAR 용 흙 표면 높이장 해상도(충돌 없음)
# [SIM] 흙 반력 완화: 팔에 거는 wrench = 이전 + α(새 값 − 이전). 반력 잡음만 고른다(안정화는 아래 τ 가 맡는다).
MPM_WRENCH_ALPHA: float = 0.2
# [SIM] MPM 이 보는 버킷 = FK(관절 목표 + 저역통과(실측 − 목표), τ). 실측 자세를 그대로 쓰면 명시적(1 step 지연)
#   결합이 '부가질량 불안정'(분할 FSI 의 고전 문제: 흙 유효질량 ≳ 팔 유효질량)으로 떨렸다 — Isaac Sim 은
#   8.6 Hz 로 0↔74 kN 을 오갔다(2026-11-01 실측). 반력을 더 거르면(α 0.05) 위상 지연만 늘어 더 나빴다. 목표 경로는
#   지연 없이, 처짐(부하에 의한 목표-실측 차)만 느리게 넘겨 빠른 되먹임을 끊는다: 8.6 Hz 에서 이득 ≈ 0.06.
#   τ 0.1·0.2 는 Lab 에서 0.3~0.6 rad 한계 순환, 0.3 이 안정(같은 날 A/B). 정적 처짐·멈춤은 τ 뒤 반영된다.
#   ⚠️ Isaac Lab 은 PhysxCfg(enable_external_forces_every_iteration=False) 가 함께 필요하다 — Lab 기본(True)에선
#   같은 반력에 팔이 출렁여 붐이 2.6 m 튀었다. Isaac Sim World 기본은 False (두 씬 physxScene 속성 대조).
MPM_DEFLECTION_TAU_S: float = 0.3
# [SIM] MPM 흙 씬(Isaac Sim·Lab)의 팔 드라이브 감쇠 (rad 기준, 강성은 DRIVE_STIFFNESS 그대로). 공용 DRIVE_DAMPING
#   2.5e4 는 감쇠비 ≈ 0.03 (붐 고유진동 4~6 Hz 실측)이라 흙에 눌린 팔이 버티지 못했다: 위 τ 필터·α 완화가 흙 반력을
#   3.5 Hz 에서 ≈ 140° 늦추고, 늦은 스프링 힘은 음의 감쇠(≈ 1.4e5 N·m·s/rad)라 드라이브 감쇠를 이겨 진폭이 커졌다 —
#   버킷을 흙에 누른 채 레버를 놓으면 붐이 0.5 m 씩 위아래로 출렁(피벗 가속도 RMS 48~100 m/s², 11-01).
#   2.5e5(감쇠비 ≈ 0.2): 4.9 m/s², 6e5: 2.0 → 통과하는 가장 무른 값. 감쇠가 움직임을 끌지 않게 씬이 관절 목표의
#   속도(목표 차분)를 드라이브 속도 목표로 같이 넣는다(스크립트 사이클 퍼 담은 양·추종 오차 변화 없음).
#   공용 값은 brick·LiDAR·데모 재생 검증을 건드리지 않으려고 그대로 뒀다. 실기 유압 감쇠는 [TODO].
MPM_DRIVE_DAMPING: float = 2.5e5
# [SIM] 텔레옵 '유압 압력-유량 특성': 흙 반력(팔에 거는 완화된 wrench)의 관절 토크가 반력을 거스르는 방향이면
#   관절 속도 × √(1 − |τ|/(DRIVE_MAX_FORCE × 이 비율)), 0 이하면 정지. 없으면 버킷 바닥을 흙에 빠르게 찍을 때
#   (팁 ≈ 2.5 m/s) 반력 316 kN 이 구동 한계(200 kN·m)를 넘어 붐이 4 m 튀었다(11-01 실측).
#   비율 0.7 은 스크립트 사이클 끌기(스틱 흙 토크 p90 164 kN·m)보다 낮아 텔레옵 끌기가 멈췄다 → 0.9.
#   안 된 것: MPM 버킷을 실측 쪽으로 당기기(거리 상한 5 cm) → 부가질량 불안정이 살아나 2.3 MN 충돌. 켜고 끄는
#   정지·릴리프(목표를 실측으로 점프) → 0.6 m 씩 통통 튐.
TELEOP_STALL_FRACTION: float = 0.9
# [SIM] 텔레옵 목표가 실측보다 앞설 수 있는 최대 (windup 방지). 넘으면 끊지 않고 앞선 만큼 속도를 연속으로
#   줄인다(TeleopValves). 예전엔 넘으면 그 step 을 버렸다 — 0.01 은 버킷 한 step 증분(1.35/60 = 0.0225)보다 작아
#   버킷이 아예 안 움직였고, 0.03 도 끌기 중 '1 step 움직이고 몇 step 멈춤'을 6 Hz 로 반복해 MPM 버킷이
#   0.1↔2.4 m/s 로 흙을 때렸다(11-01).
TELEOP_TARGET_LEAD_RAD: float = 0.03
# [SIM] 텔레옵 밸브(스풀) 응답: 레버 → 관절 속도가 시간상수 τ 의 2 차 임계감쇠(1 차 지연 두 번)로 따라간다
#   (10→90 % ≈ 3.4 τ ≈ 0.34 s). 레버를 놓을 때 남은 앞섬과 릴리프로 넘친 편차도 같은 τ 로 푼다.
#   켜고 끄는 속도(계단)는 팔 드라이브(감쇠비 ≈ 0.03~0.06, 5~6 Hz)를 울렸다: cab 키를 떼면 ±0.68 rad/s 로 1 s 출렁,
#   토크 ±200 kN·m. 놓을 때 목표를 실측으로 점프시키면 MPM 버킷이 한 step 에 4 m/s 로 움직여 흙을 튀겼다(11-01).
#   실기 조이스틱→실린더 응답은 [TODO] (PC-490 로그로 확정).
TELEOP_VALVE_TAU_S: float = 0.1
