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
#   soil_dig 권한 스윕(RESEARCH_LOG [35]): full-scale USD·seed 물성·관입 0.73 m 에서 붐 굴착
#   토크 수요 ≈90 kN·m. 권한 > 수요 → 팔이 지반을 뚫음, 권한 < 수요 → 관절 멈칫(지반 우세).
#   전이 ≈ 굴착토크 수요. 이 값을 현상이 나오게 역튜닝하지 말 것 — 실기 스펙으로 정한다.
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


# ─────────────────────────────────────────────────────────────────────
#  토양 저항 surrogate (track 2) — plant 파라미터. ⚠️ 전부 보정 대상이다.
# ─────────────────────────────────────────────────────────────────────
# 노선: 굴착 *동작*은 데모에서 유도하지만 저항 *힘*은 데모에 없다(ep_0044 는 kinematic,
#   유압 압력센서 부재). 그래서 저항만은 구조적 prior(FEE/RFT)를 쓰고 그 파라미터를
#   실물 힘 로그에 맞춘다(RESEARCH_LOG [33] 결정 ②). 아래는 **문헌 seed** — 확정값 아님.
# ⚠️ 스케일: v1 USD 는 실물 크기(1:1), 실기는 1:14.5. FEE 힘은 depth²(무게)·depth(점착)로
#   스케일에 강하게 의존한다. seed 는 full-scale 기준 — 실물 보정 시 파라미터가 흡수한다.
G_ACCEL: float = 9.81
SOIL_DENSITY_KG_M3: float = 1600.0      # [SEED] 건조 모래 벌크밀도
SOIL_PHI_DEG: float = 30.0              # [SEED] 내부마찰각
SOIL_DELTA_DEG: float = 20.0            # [SEED] 토양-강재 마찰각
SOIL_COHESION_PA: float = 0.0           # [SEED] 점착(무점착 모래=0)
SOIL_ADHESION_PA: float = 0.0           # [SEED] 토양-강재 점착
SOIL_SURCHARGE_N_M: float = 0.0         # [SEED] 날 앞 적재하중(서차지)/폭
# RFT 축소 커널: 저항응력 σ ≈ ZETA·depth 규모, 법선/접선 이방성 k_n,k_t. [SEED] 보정 대상.
#   ⚠️ 이 (k_n·(v̂·n̂)₊·n̂ + k_t·v̂_tan) 커널은 Agarwal/Kamrin/Goldman 3D-RFT 의 **축소형**이다.
#   완전한 generic α(β,γ,ψ) Fourier 표가 여기 자리에 꽂힌다 — 계수는 실물 보정으로 확정.
SOIL_RFT_ZETA_N_M3: float = 2.0e5       # [SEED] granular RFT 스케일 계수(응력/깊이)
SOIL_RFT_KN: float = 1.0                # [SEED] 법선(압력) 가중
SOIL_RFT_KT: float = 0.3                # [SEED] 접선(스킨마찰) 가중
BUCKET_WIDTH_M: float = 1.5             # [TODO URDF] 버킷 절삭날 폭(full-scale). 실측 대기
BUCKET_BLADE_LEN_M: float = 0.4         # [SEED] 유효 절삭면 길이(버킷 안쪽). RFT 요소화용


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
