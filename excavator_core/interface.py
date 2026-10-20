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
