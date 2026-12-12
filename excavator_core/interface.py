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
  [REAL]  실기(Fumotec PC-490 1:14.5 모형)에서 직접 잰 값. 방법·날짜를 함께 적는다.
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

# ─────────────────────────────────────────────────────────────────────
#  관절 한계 (rad)
#
#  [URDF] 원본 한계(JOINT_LIMITS_USD)는 실기 제원이 아니다 — 에셋의 출처인 Unity 게임 컨트롤러 값
#  (ObjectExcavatorRusik3D 의 minArrow/maxArrow, assets/excavator.urdf 머리말)이다. 실기와 달랐던 것(11-10):
#    · stick +70°(접기): **스틱이 붐을 관통한다.** 보이는 메시 간섭 스캔에서 버킷이 붐 밑면에 닿는 각이 46.3°,
#      스틱 몸통이 붐에 닿는 각이 55°. 44° 에서 버킷–붐 간격 0.125 m(버킷 전 범위).
#    · 작업 범위가 14 t 급 실기의 2/3: 지면에 선 자세(base 0.835 m)에서 최대 굴착 깊이 3.06 m · 최대 굴착 높이 5.75 m ·
#      최대 도달 8.03 m. 같은 4.6 m 모노 붐 + 3.0 m 암의 Hyundai HW140 카탈로그는 5.75 / 9.07 / 8.78 m.
#      붐이 수평 아래로 못 내려가고(붐 현 각 −0.6°~+68.6°, 실기는 ≈ −37° 까지), 스틱이 붐에서 106° 까지만
#      펴지고(실기 ≈ 150°), 버킷이 스틱 연장선에서 11° 밖에 안 열렸다.
#    · cab ±180°: 실기 선회는 무한 회전이다.
#  고친 값(JOINT_LIMITS):
#    boom  상한 +65° [SPEC 추정]  최대 굴착 깊이가 HW140 의 5.75 m 가 되는 각(5.72 m). 붐–차체 간격 0.23 m.
#    stick 상한 +44° [SIM]       위 간섭 스캔 — 버킷을 어떻게 두어도 붐과 0.125 m 떨어진다.
#    stick 하한 −59° [SPEC 추정]  최대 도달이 HW140 의 8.78 m 에 맞는 각(8.85 m, 지면 높이 8.69 / 실기 8.59 m).
#                                이 에셋은 스틱 + 버킷이 실기보다 0.36 m 길어(3.16 + 1.46 vs 3.0 + 1.25 m) 더 펴면 도달이
#                                실기를 넘고, 스틱 윗귀(실린더 브래킷)가 −72° 에서 붐에 닿아 실기(≈ −90°)만큼은 못 편다.
#                                그래서 최대 굴착 높이는 7.67 m 로 실기 9.07 m 에 못 미친다(에셋 형상 한계 —
#                                도달과 높이를 같이 맞출 수 없어 도달을 골랐다. 수치는 tests/test_core.py).
#    bucket 하한 −30° [SPEC 추정] 날끝 선이 스틱 연장선에서 36° 열린다(실기 30~40°). 버킷–스틱 간격 0.14 m.
#    boom 하한 −40° · bucket 상한 +159.3° [URDF] 그대로 (붐 현 +68.6° 는 실기 수준, 버킷은 그 각에서 스틱에 닿는다).
#    cab   연속 회전 [SPEC]. PhysX 는 한계가 없는 회전 관절의 위치를 ±2π 에서 감아(wrap) 위치 드라이브가 폭주했다
#          (11-10 실측: 목표 7.2 rad 에서 4 rad/s 로 헛돈다) → 한계를 ±CAB_TURNS 바퀴로 넓게 두면 감기지 않는다
#          (같은 실험, ±9 rad 왕복 추종 오차 0.005 rad). 연구 한 회차에 10 바퀴를 넘길 일은 없다.
#  실기(Fumotec PC-490) 한계는 [TODO] — 도착 후 실측으로 바꾼다. sim 은 `_bootstrap.set_arm_joint_limits` 가 이 값을
#  USD 관절에 써 넣는다(USD 에셋 파일은 원본 그대로). 옛 한계로 학습한 정책·기준선 재현은 JOINT_LIMITS_USD.
# ─────────────────────────────────────────────────────────────────────
CAB_CONTINUOUS: bool = True
CAB_TURNS: int = 10                      # [SIM] cab 관절 한계 = ±이 바퀴 수 (연속 회전 흉내)
JOINT_LIMITS_USD: dict[str, tuple[float, float]] = {   # [URDF] 에셋 원본 (Unity 컨트롤러 값)
    "boom":   (-0.6981, 0.5091),         # -40.0° ~ +29.2°
    "stick":  (-0.7131, 1.2217),         # -40.9° ~ +70.0°
    "bucket": (-0.1000, 2.7800),         #  -5.7° ~ +159.3°
    "cab":    (-3.1416, 3.1416),         # ±180°
}
JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "boom":   (-0.6981, 1.1345),         # -40.0° ~ +65.0°
    "stick":  (-1.0297, 0.7679),         # -59.0° ~ +44.0°
    "bucket": (-0.5236, 2.7800),         # -30.0° ~ +159.3°
    "cab":    (-2.0 * np.pi * CAB_TURNS, 2.0 * np.pi * CAB_TURNS),
}
JLIM_LO = np.array([JOINT_LIMITS[n][0] for n in JOINT_NAMES], dtype=np.float64)
JLIM_HI = np.array([JOINT_LIMITS[n][1] for n in JOINT_NAMES], dtype=np.float64)
# cab 은 한 바퀴(±π)로 줄인 대표 범위 — 위치 행동([−1,1] → 관절각)·표본 추출처럼 '범위 폭'이 필요한 곳에 쓴다.
# 한계 판정·clamp 는 JLIM_LO/HI. cab 관측은 폭으로 정규화하지 말고 (sin, cos) 로 넣는다(brick_box·tracker 가 그렇게 한다).
JLIM_LO_NOMINAL = JLIM_LO.copy()
JLIM_HI_NOMINAL = JLIM_HI.copy()
JLIM_LO_NOMINAL[JOINT_NAMES.index("cab")] = -np.pi
JLIM_HI_NOMINAL[JOINT_NAMES.index("cab")] = np.pi


def wrap_angle(a):
    """각도를 (−π, π] 로. 연속 회전하는 cab 각을 한 바퀴 안으로 볼 때 쓴다."""
    return np.pi - (np.pi - np.asarray(a, dtype=np.float64)) % (2.0 * np.pi)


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
#  free base — 바퀴로 서기 (차체 들림·전도 재현). 기본은 고정(pin_base_to_world).
#
#  씬 기하(더미·드롭존·스크립트 사이클·ep_0044)는 전부 base 1.435 m 기준이다. 바퀴로 지면에 서면
#  base 는 0.835 m 라 팔이 0.6 m 낮아진다 → 바퀴 아래 정적 지지대(pad)를 두어 base 를 1.435 m 에
#  그대로 세운다(작업 단 위의 굴착기). 지지대 윗면 = base_z − BASE_Z_ON_WHEELS.
# ─────────────────────────────────────────────────────────────────────
#  서는 방식(stance) — 스크립트 `--stance`:
#    pinned : base 를 월드에 고정, base 1.435 m. 바퀴는 지면 위 0.6 m 에 떠 보인다. 재생·검증·FK 대조·기준선.
#    pad    : 바퀴로 선다(free base), 0.6 m 지지대 위 — base 1.435 m 그대로라 씬 기하·기준선과 직접 비교된다.
#    ground : 바퀴로 **지면에** 선다(free base, base 0.835 m) — 실기처럼. 흙 더미·드롭존·brick 은 지면 기준이라
#             그대로 두고 팔 경로는 IK 가 실측 base 높이로 푼다(스크립트 굴착 사이클 도달 확인 11-03).
#             ep_0044 재생은 1.435 m 에서만 FK 와 맞으므로 view_demo 는 고정 그대로.
#  들림·기울기·전도는 pad·ground 둘 다 재현된다(흙·지면 반력이 팔을 거쳐 차체로 간다). GUI 조작 스크립트의 기본은
#  ground (사용자 결정 11-03 "실제 굴착기처럼 땅에 붙게"), 검증 스크립트의 기본은 pinned.
BASE_STANCES: tuple[str, ...] = ("pinned", "pad", "ground")
BASE_STANCE_GUI: str = "ground"
# [SIM] 바퀴로 평지에 섰을 때 base_link 높이 (2026-11-02 6.2.0 실측: 바퀴 중심 z 0.4700 = 반경).
BASE_Z_ON_WHEELS: float = 0.835


def stance_base(stance: str) -> tuple[bool, float]:
    """서는 방식 → (free base 인가, base_link 높이 m)."""
    if stance not in BASE_STANCES:
        raise ValueError(f"stance 는 {BASE_STANCES}: {stance}")
    return stance != "pinned", (BASE_Z_ON_WHEELS if stance == "ground" else BASE_Z_V1)
# [URDF] 바퀴 4개 — 링크 이름 (fl, fr, bl, br 순), 반경·폭 (USD collider Cylinder 와 같다).
WHEEL_LINKS: tuple[str, ...] = ("wheel_fl", "wheel_fr", "wheel_bl", "wheel_br")
WHEEL_RADIUS_M: float = 0.47
WHEEL_WIDTH_M: float = 0.30
# [SIM] 타이어 접지면 상자 (x 길이, y 폭, z 두께) — 바퀴 링크에 붙여 지면·지지대와는 이것만 닿는다.
#   원기둥 바퀴의 점 접촉은 브레이크를 잡아도 0.1~0.25 mg 에서 미끄러졌다(11-02, 바퀴 20 kg 일 때). [TODO] 실기 접지 길이.
WHEEL_PATCH_SIZE_M: tuple[float, float, float] = (0.30, 0.30, 0.10)
# [SIM] 지지대 반치수 xy (base 원점 중심). 바퀴 바깥 끝(x ±1.79, y ±0.97)을 덮고, 흙 더미
#   (중심 (4,−3) r 2.6)·brick 더미에 닿지 않게 작게 잡는다. 흙(MPM)은 지지대를 모른다 — 지지대 쪽으로
#   흘러온 흙은 지지대를 통과한다 [TODO] MPM 경계로 넣기.
BASE_PAD_HALF_XY: tuple[float, float] = (1.9, 1.1)
# [TODO] 타이어–지면 마찰. 실측 전 대략값(고무–다진 흙 0.6~0.8).
#   free base 에서 굴착기가 버티는 수평력은 μ·mg 에 맞다(바퀴 질량 WHEEL_MASS_KG 일 때, 11-03 실측: μ 0.4/0.8/1.6 →
#   미끄럼 시작 ≈ 0.45/0.8/> 0.94 mg, 옆으로 0.85 mg).
BASE_PAD_FRICTION: float = 0.8
# [SPEC 추정] 바퀴 한 코너(복륜 타이어 10.00-20 두 짝 + 림 + 허브) 질량. 14 t 급 휠 굴착기 대략값 — [TODO] 실기 사양.
#   USD 원본은 바퀴 20 kg·차체 8 t 이다. 바퀴에 실린 12 t 를 20 kg 링크가 받으면(질량비 400:1) PhysX 접촉 마찰이
#   못 버텨 브레이크를 잡고도 0.25 mg 부터 기어가고 0.4 mg 에 미끄러졌다(11-02~03 실측, 굴착 사이클 한 번에
#   차체 0.2~0.4 m 끌려옴). free base 로 세울 때 바퀴를 이 질량으로 바꾸고 그만큼 차체에서 빼서 총질량·무게중심은
#   그대로 둔다(_bootstrap.set_wheel_mass).
WHEEL_MASS_KG: float = 350.0
# ─────────────────────────────────────────────────────────────────────
#  질량 모델 — 고정·free base 공통 (_bootstrap.apply_machine_mass, world.reset() 전)
#
#  USD 원본: 차체(하부) 8 t · cab(상부) 3 t · 붐 300 · 스틱 200 · 버킷 300 · 실린더 30+15 · 바퀴 4×20 kg = 11.9 t.
#  14 t 급 휠 굴착기 실기(운전 질량 14.1~14.6 t: Hyundai R140W-9 14.1 t, JCB JS145W 14.6 t)와 비교하면 앞 작업장치가
#  1/3 이고(실기 ≈ 2.5 t), 하부가 무겁고(실기 ≈ 5 t) 상부·카운터웨이트가 가볍다(실기 ≈ 6.5 t, 그중 카운터웨이트
#  ≈ 2.5~3 t). 또 USD 스틱 질량중심은 스틱 관절 위(0.26, 0, 0)에, 관성은 0.5 m 상자 수준(7.9 kg·m²)이라 3.2 m 스틱의
#  무게가 거의 팔 끝에 안 실렸다. 붐 질량중심도 굽은 붐이 아니라 두 관절의 중점이었다.
#  "spec": 아래 값으로 바꾼다. 붐·스틱·버킷의 질량중심·관성은 **보이는 메시를 균일 강판 껍질**로 보고 계산한다
#  (core mass_props.shell_mass_properties — 강판 용접 구조라 질량이 표면에 몰려 있다). 실린더 링크는 메시가 없어
#  질량중심을 두고 관성만 질량비로 늘인다. 카운터웨이트는 하부(base_link)에서 덜어 cab 뒤에 상자로 붙인다.
#  → 총 13.5 t. "usd": USD 원본 그대로(11-03 이전 기준선·학습된 정책 재현용).
# ─────────────────────────────────────────────────────────────────────
MASS_MODELS: tuple[str, ...] = ("spec", "usd")
MASS_MODEL: str = "spec"
# [SPEC 추정] 14 t 급 앞 작업장치 질량(kg). 부품 질량표를 공개한 제조사 자료를 찾지 못해(11-03 검색) 같은 급
#   카탈로그·정비 자료의 통상 범위로 잡았다: 모노 붐 + 붐 실린더 두 개 ≈ 1.0~1.2 t, 3 m 암 + 링크 ≈ 0.55~0.65 t,
#   암 실린더 ≈ 0.15 t, 버킷 실린더 ≈ 0.1 t(Komatsu PW198-11 104 kg), 0.6 m³ 버킷 ≈ 0.45~0.55 t. [TODO] 실기 사양.
#   stick_cyl 링크는 붐에, bucket_cyl 링크는 스틱에 고정돼 있다(USD).
ARM_LINK_MASS_KG: dict[str, float] = {
    "boom": 1100.0, "stick_cyl": 150.0, "stick": 600.0, "bucket_cyl": 100.0, "bucket": 500.0}
# [SIM] 보이는 메시로 질량중심·관성을 다시 계산하는 링크(나머지는 USD 질량중심 + 질량비 관성).
ARM_MESH_MASS_LINKS: tuple[str, ...] = ("boom", "stick", "bucket")
# [SPEC 추정] 카운터웨이트 — base_link 에서 이만큼 덜어 cab 에 붙인다(총질량 불변). 하부 8 → 5 t, 상부 3 → 6 t.
#   중심은 cab 프레임(회전축 원점), 보이는 cab 메시 뒤끝(x −1.78)에서 두께 절반 안, 높이 0.2~1.2 m. [TODO] 실기 사양.
COUNTERWEIGHT_KG: float = 3000.0
COUNTERWEIGHT_CENTER_CAB: tuple[float, float, float] = (-1.55, 0.0, 0.7)
COUNTERWEIGHT_SIZE_M: tuple[float, float, float] = (0.45, 2.4, 1.0)
# [SIM] 바퀴 하나가 지지면에서 이만큼 떨어지면 '들림'. 접촉 오프셋·수치 떨림(≈ 1 cm)보다 크게.
WHEEL_LIFT_EPS_M: float = 0.02
# [SIM] 기울기 경고(도). 수평 3° 넘게 기울면 표시한다 — 판정 기준이 아니라 눈으로 보라는 신호.
BASE_TILT_WARN_DEG: float = 3.0
# [SIM] 바퀴 브레이크(위치 드라이브, rad 기준). 차체 ≈ 12 t, 바퀴 반경 0.47 m 라 바퀴 하나가
#   받는 구름 토크 ≈ 12e3·9.81·0.47/4 ≈ 1.4e4 N·m. 여유 있게 잡는다. [TODO] 실기 브레이크 토크.
WHEEL_BRAKE_STIFFNESS: float = 1.0e7
WHEEL_BRAKE_DAMPING: float = 1.0e5
WHEEL_BRAKE_MAX_TORQUE: float = 1.0e6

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
#   = 작동기 모델 "replay" 의 토크 한계(네 관절 공통 200 kN·m). ep_0044 kinematic replay 검증용 stiff 값이다.
#   실기 수준 한계는 아래 JOINT_MAX_TORQUE (작동기 모델 "spec", 기본).
#   이 값을 원하는 현상이 나오게 역튜닝하지 말 것 — 실기 스펙으로 정한다.
DRIVE_MAX_VELOCITY: float = 5.0        # rad/s. "replay" 의 속도 한계. 데모 최대 요구 1.35 rad/s 이므로 여유 있다.
#   USD 원본 maxJointVelocity 17.99 는 **deg/s** 이며 = 0.314 rad/s —
#   v1 이 겪은 "0.314 rad/s 고착" 이 정확히 이 값이다. rad 로 읽으면 안 된다.

# ─────────────────────────────────────────────────────────────────────
#  작동기 모델 — 관절별 토크·속도 한계 (11-10)
#
#  네 관절 공통 200 kN·m · 5 rad/s 는 실기와 달랐다: 선회는 실기의 5 배 토크(상부 관성 ≈ 5 만 kg·m² 에서 4 rad/s²,
#  실기 ≈ 0.8), 버킷은 2 배, 붐·스틱은 0.7~0.8 배, 속도는 4~8 배까지 허용. "spec"(기본) = 14 t 급 휠 굴착기
#  카탈로그에서 구한 관절별 값 — **선회 토크만 아직 옛 값**이다(아래 JOINT_MAX_TORQUE 의 ⚠️).
#  근거는 질량 모델과 같은 Hyundai HW140(13.9 t, 4.6 m 모노 붐) 사양서:
#    stick  암 굴착력(SAE) × (암 길이 + 날끝 반경 ≈ 1.3 m): 1.9 m 76.5 kN → 245, 2.5 m 62.8 → 239,
#           3.0 m 55.9 → 240 kN·m — 암 길이와 무관하게 같다(암 실린더 토크) → 240 kN·m [SPEC 추정 — 굴착력은
#           사양서 값, 날끝 반경 1.3 m 와 '암 길이 + 반경' 기하는 추정]
#    bucket 버킷 굴착력(SAE) 87.3 kN × 표준 0.58 m³ 버킷 날끝 반경 ≈ 1.25 m ≈ 110 kN·m [SPEC 추정 — 반경이 추정]
#    boom   인양 능력표(사양서 1053-WE-SP 11/2019v2 — 2.1 m 암·0.70 m³ 버킷, 유압 한계 *, 유압 능력의 87 %):
#           지면 높이 행의 *4,030 kg → 붐 기부 모멘트 ≈ 250 kN·m + 앞 작업장치 자중 모멘트 ≈ 55 → ≈ 300 kN·m.
#           ⚠️ PDF 추출 텍스트로는 이 값이 반경 6.0 m 칸인지 최대 반경(6.40 m) 칸인지 가려지지 않는다(6.40 m 면 ≈ 320).
#           다른 판본(2020 Rev11)의 3.0 m 암 표와는 값이 다르다 — 판본·칸을 다시 확인할 [TODO].
#           실린더로도 같은 크기다: 2 × Ø105 mm × 34.3 MPa
#           = 594 kN × 모멘트 팔 0.45~0.6 m = 270~360 → 300 kN·m [SPEC 추정]. 로드 쪽(붐 내림)은 면적이 절반이지만
#           PhysX 드라이브 한계는 양방향 같다 [TODO].
#    cab    실기 선회 토크: Cat M314F 33 · Case WX148 36 · Develon DX140W-7 47 kN·m → ≈ 40 kN·m [SPEC 추정].
#           **적용하지 않았다** — 지금 값은 200 kN·m [SIM], 이유는 JOINT_MAX_TORQUE 의 ⚠️ [TODO]
#  속도(무부하 최고): 선회 11.6 rpm = 1.21 rad/s [SPEC HW140]. 팔은 펌프 2 × 172 L/min 과 실린더 체적
#  (붐 2-Ø105×1075, 암 Ø115×1138, 버킷 Ø100×850)으로 전 행정 ≈ 3.2 / 2.1~4.1 / 2.3 s → 붐 ≈ 0.6, 암 ≈ 0.5~1.0,
#  버킷 ≈ 1.3 rad/s. ep_0044 가 쓴 최대(BB_RATE_MAX 0.45/0.90/1.35/0.99)가 이 범위라 그 값을 지령 속도로 두고,
#  드라이브 속도 한계는 조금 위에 둔다 [SPEC 추정].
#  "replay" = 예전 공통값(DRIVE_MAX_FORCE·DRIVE_MAX_VELOCITY). 데모 재생·FK 대조(view_demo)는 운동학 검증이라
#  기준선을 그대로 두려고 "replay" 가 기본이다(--actuator spec 로 바꿔 볼 수 있다).
#  ⚠️ 드라이브는 여전히 강한 위치 서보다(유압 밸브·관로 동특성 없음). 목표가 실측보다 τ_max/강성(arm_drive_deflection)
#  넘게 앞서면 토크가 한계에 붙은 채 움직인다 — 목표를 만드는 쪽이 앞섬을 묶는다(TeleopValves·BB_TGT_LEAD·
#  CX_MAX_LEAD_RAD). 실기 유압 응답은 [TODO].
# ─────────────────────────────────────────────────────────────────────
ACTUATOR_MODELS: tuple[str, ...] = ("spec", "replay")
ACTUATOR_MODEL: str = "spec"
JOINT_MAX_TORQUE: dict[str, float] = {      # N·m
    "boom": 3.0e5, "stick": 2.4e5, "bucket": 1.1e5, "cab": DRIVE_MAX_FORCE}
#   ⚠️ cab 은 아직 옛 200 kN·m 다 [TODO] — 실기 ≈ 40 kN·m(위 33~47)의 5 배. 강한 위치 서보에 40 kN·m 를 그대로 넣으면
#   목표를 속도로 적분하는 조작(0.6 rad/s 로 2 s 돌리고 놓기)에서 선회가 릴레이처럼 흔들렸다(11-10 Isaac 실측):
#   목표 그대로 → ±0.2 rad 로 10 s 넘게, 실측 ± 0.15 rad(BB_TGT_LEAD) → ±0.08 rad 로 10 s 넘게 (200 kN·m 는 1.6 s 정착).
#   목표를 '예측 위치(실측 + 속도·dt) ± 0.005 rad' 로 묶으면 0.6 rad/s 에선 섰지만 1 rad/s 이상에선 놓아도 계속
#   가속했다(폭주) → 쓰지 않았다. 실기 값으로 내리려면 선회를 속도형(속도 목표 + 감쇠 2.5e5 + 앞섬 제한)으로 바꿔야 한다.
JOINT_MAX_VELOCITY: dict[str, float] = {    # rad/s
    "boom": 0.6, "stick": 1.0, "bucket": 1.4, "cab": 1.21}


def _actuator_model(model: str | None) -> str:
    model = ACTUATOR_MODEL if model is None else model
    if model not in ACTUATOR_MODELS:
        raise ValueError(f"작동기 모델은 {ACTUATOR_MODELS}: {model}")
    return model


def arm_max_torque(model: str | None = None) -> np.ndarray:
    """관절 토크 한계 [boom, stick, bucket, cab] (N·m). model None = ACTUATOR_MODEL."""
    if _actuator_model(model) == "replay":
        return np.full(N_JOINTS, DRIVE_MAX_FORCE)
    return np.array([JOINT_MAX_TORQUE[n] for n in JOINT_NAMES], dtype=np.float64)


def arm_max_velocity(model: str | None = None) -> np.ndarray:
    """관절 속도 한계 [boom, stick, bucket, cab] (rad/s). model None = ACTUATOR_MODEL."""
    if _actuator_model(model) == "replay":
        return np.full(N_JOINTS, DRIVE_MAX_VELOCITY)
    return np.array([JOINT_MAX_VELOCITY[n] for n in JOINT_NAMES], dtype=np.float64)


def arm_drive_deflection(model: str | None = None, stiffness: float | None = None) -> np.ndarray:
    """드라이브 토크가 한계에 닿는 (목표 − 실측) 편차 [4] (rad) = τ_max / 강성."""
    return arm_max_torque(model) / (DRIVE_STIFFNESS if stiffness is None else float(stiffness))

# ─────────────────────────────────────────────────────────────────────
#  스케일 프리셋
#
#  v1 시뮬 모델과 실기(Fumotec PC-490, 1:14.5)는 크기가 다르다.
#  같은 코드를 쓰되 SCALE 하나로 구분한다. 섞이면 모든 숫자가 무의미해진다.
# ─────────────────────────────────────────────────────────────────────
SCALE_V1: float = 1.0
SCALE_FUMOTEC: float = 1.0 / 14.5        # [TODO] 실기 도착 후 링크 실측으로 교정

# ─────────────────────────────────────────────────────────────────────
#  실기 링크 기하 — Fumotec PC-490 (Komatsu PC490LC 1:14.5 무한궤도 RC 모형, 2026-11-18 실측)
#
#  ⚠️ 시뮬 에셋을 1/14.5 로 줄인 것과 다르다(붐 31.5 / 암 21.8 / 날끝 10.0 cm vs 실기 49 / 23.5 / 16.5 cm).
#     실기 FK·URDF 는 이 값만 쓴다(`kinematics.geom_real`, `urdf.build_real_urdf`, `tools/export_real_urdf.py`).
#  프레임 (실기 URDF): base_link = 선회축이 지면(궤도 바닥)과 만나는 점, x 앞 · z 위. cab 원점 = base_link.
#  관절각 0 = 다음 핀(날끝)이 앞 링크 방향으로 일직선 · 붐은 수평. 부호는 시뮬과 같다(y 축, + = 내림·말기).
#  → 엔코더 0 과의 차이(관절 offset)는 보정으로 구한다 [TODO].
#  영상 검산 (IMG_0507: 선회 없이 붐·암·버킷을 움직인 30 s, 링크마다 ArUco 4×4 2.5 cm — 이웃 마커의 상대 회전 중심 = 핀.
#  초점거리 1300~1800 px 로 바꿔도 붐 ±0.1 · 암 ±0.4 cm. 추정 핀은 관절 각도 센서 기판 한가운데에 떨어졌다):
#     붐 49.9 · 암 23.5~23.9 · 날끝 16.3~17.0 cm — 줄자보다 1~2 % 크다(마커 한 변이 2.46 cm 면 설명된다).
# ─────────────────────────────────────────────────────────────────────
REAL_BOOM_LEN_M: float = 0.490      # [REAL] 줄자: 붐 발 핀 → 붐–암 핀
REAL_STICK_LEN_M: float = 0.235     # [REAL] 줄자: 붐–암 핀 → 암–버킷 핀
REAL_TIP_LEN_M: float = 0.165       # [REAL] 줄자: 암–버킷 핀 → 버킷 날끝
# [REAL] 줄자(사용자, 11-18 재확인): 선회축은 붐 발 핀에서 수평으로 5.3 cm 뒤 평면에 있다.
#   영상 IMG_0524(선회 ±33°)은 1.6~2.5 cm 를 줬다 — 차체 마커 중심이 선회축 둘레로 그린 원(반경 11.7 cm)과 영상 1 의
#   핀 위치를 합친 값. 줄자를 다시 재 5.3 cm 로 확인했으므로 영상 쪽에 원인 모를 치우침이 있다(아래 높이도 영상이
#   1 cm 높았다) — 선회축처럼 안 보이는 점을 영상 하나로 정하지 말 것.
REAL_SWING_TO_BOOM_PIN_X_M: float = 0.053
REAL_BOOM_PIN_Y_M: float = 0.0      # [REAL] 사용자 확인: 붐이 차체 좌우 가운데에 달렸다
# [REAL] 줄자: 붐 발 핀 중심의 지면(궤도 바닥) 위 높이. (영상 추정은 18~19 cm 였다)
REAL_BOOM_PIN_Z_M: float = 0.175
# ── 실기 형상 (보기·질량용, 운동학과 무관) ──────────────────────────────────────────────
#  [SPEC] Komatsu PC490LC-11 사양서(호주판, 7000 mm 붐 · 3400 mm 암)의 치수 ÷ 14.5. 붐 7000 → 48.3 · 암 3400 → 23.4 cm 로
#    줄자(49 / 23.5)와 맞아 축척을 확인했다. 표 기호: G 카운터웨이트 지상고 1385, H 최저 지상고 568, K 궤도 길이 5385,
#    L 궤도 간격 2740, N 슈 폭 600, P 엔진 덮개 높이 3630, E 운전실 높이 3360, Q 상부 폭 3360, R 선회 중심→뒤끝 3605 mm.
#  [REAL 영상] 링크 외곽선은 IMG_0507 프레임 0 의 옆모습을 따서 마커 면 깊이로 되돌린 값(링크 좌표, 핀 사이 거리를 줄자에
#    맞춰 축척). 픽셀 읽기 ±5 px ≈ ±0.3 cm. 폭(옆 방향)은 영상으로 못 잰다 → 붐·암 폭 [추정], 버킷은 사양서 표준 버킷.
#  ⚠️ 영상의 상부 뒤끝은 붐 핀에서 25.9 cm 뒤다 — 선회축이 5.3 cm 뒤면 꼬리 반경 20.6 cm (사양 R 24.9 cm), 2 cm 뒤면 23.9 cm.
#  링크 좌표: 원점 = 그 링크의 핀, x = 다음 핀(날끝) 쪽, z = x 를 위로 90° 돌린 쪽 (관절각 0 에서 z 가 위). cab·base_link 는
#  선회축의 지면 점이 원점, x 앞 · z 위. 다각형은 (x, z) m, 반시계.
REAL_SHAPE_SCALE: float = 1.0 / 14.5
REAL_BOOM_PROFILE = np.array([                      # [REAL 영상] 붐 옆모습 (붐 좌표)
    (0.012, -0.024), (0.107, 0.033), (0.139, 0.040), (0.206, 0.035), (0.305, 0.018), (0.411, -0.001),
    (0.464, -0.013), (0.491, -0.020), (0.515, 0.003), (0.503, 0.038), (0.436, 0.044), (0.311, 0.082),
    (0.245, 0.105), (0.194, 0.109), (0.151, 0.100), (0.069, 0.058), (-0.006, 0.018), (-0.015, -0.005)])
REAL_STICK_PROFILE = np.array([                     # [REAL 영상] 암 옆모습 (암 좌표). 핀 위 8 cm 는 암 실린더 브래킷
    (-0.041, -0.004), (0.042, -0.011), (0.127, -0.017), (0.207, -0.018), (0.249, -0.015), (0.254, 0.009),
    (0.228, 0.017), (0.175, 0.023), (0.099, 0.047), (0.054, 0.055), (-0.006, 0.049), (-0.079, 0.018),
    (-0.078, 0.006)])
# 버킷 (버킷 좌표, 날끝 = (REAL_TIP_LEN_M, 0), z = 등 쪽). 사진 IMG_0503 의 모양: 옆판은 C 자(입 쪽 테두리가 등 쪽으로 오목),
#   판 한 장이 힌지 → 등 → 바닥 날까지 감싸고, 날에 톱니 5 개. 등 외곽은 [REAL 영상] (IMG_0507 옆모습), 입 테두리·날·톱니는
#   [REAL 사진 추정] (치수를 못 재서 사진 비율로 잡았다). [TODO] 모형 버킷 줄자.
REAL_BUCKET_BACK = np.array([                       # [REAL 영상] 등 외곽: 날 밑 → 등 → 힌지 → 윗날 (감싸는 판의 바깥 선)
    (0.145, 0.008), (0.140, 0.040), (0.124, 0.083), (0.090, 0.118), (0.058, 0.122), (0.016, 0.105),
    (-0.010, 0.078), (-0.017, 0.036), (-0.016, 0.001), (-0.006, -0.018), (0.012, -0.024)])
REAL_BUCKET_MOUTH = np.array([                      # [REAL 사진 추정] 옆판의 입 쪽 테두리: 윗날 → 날 밑 (등 쪽으로 오목)
    (0.012, -0.024), (0.030, 0.004), (0.060, 0.030), (0.095, 0.042), (0.125, 0.034), (0.145, 0.008)])
REAL_BUCKET_TEETH: int = 5                          # [REAL 사진]
REAL_BUCKET_TOOTH_SIZE_M: tuple[float, float] = (0.012, 0.010)   # [REAL 사진 추정] 톱니 폭·두께 (길이 = 날 밑 → 날끝)
REAL_BOOM_WIDTH_M: float = 0.055                    # [추정] ≈ 0.8 m 상자 단면 ÷ 14.5 [TODO] 줄자
REAL_STICK_WIDTH_M: float = 0.042                   # [추정] ≈ 0.6 m ÷ 14.5 [TODO] 줄자
REAL_BUCKET_WIDTH_M: float = 1.750 / 14.5           # [SPEC] 표준 2.5 m³ 버킷 폭 1750 mm [TODO] 모형 버킷 줄자 (영상 톱니 간격으론 10~11 cm 쯤)
REAL_BUCKET_PLATE_M: float = 0.004                  # [추정] 버킷 옆판·바닥판 두께 (보기용 속 빈 그릇)
REAL_UPPER_PROFILE = np.array([                     # [REAL 영상 + SPEC] 상부 선회체 옆모습 (cab 좌표). 아래 G, 엔진 덮개 위 P
    (-0.202, 1.385 / 14.5), (0.155, 0.103), (0.155, 0.206), (0.0, 0.206), (-0.03, 0.223), (-0.03, 3.630 / 14.5),
    (-0.14, 3.630 / 14.5), (-0.142, 0.214), (-0.174, 0.205), (-0.206, 0.195), (-0.206, 0.109)])
REAL_UPPER_HALF_WIDTH_M: float = 3.360 / 14.5 / 2   # [SPEC] Q (난간 포함)
REAL_OPERATOR_CAB_BOX = ((-0.06, 0.082), (0.047, 3.360 / 14.5 / 2), (0.12, 3.360 / 14.5))   # [추정 x·y, SPEC 높이 E] (x, y, z) 범위
# [REAL 사진 추정] 관절 둘레 형상 — 처음엔 상부를 폭 전체로 채우고 붐 끝을 꽉 찬 판으로 만들어 기본 자세에서부터 붐 발이 상부에,
#   암이 붐 끝에 묻혀 있었다(11-18 간섭 스캔). 실기처럼: 붐 발은 상부 앞 가운데 홈(운전실과 오른쪽 탱크 사이)에 들어가고,
#   붐 끝은 두 갈래(포크)로 암을 감싼다. 홈 = |y| < 반폭, 앞 끝 ~ 뒤벽 x, 바닥 z.
REAL_UPPER_CHANNEL_HALF_WIDTH_M: float = 0.040
REAL_UPPER_CHANNEL_BACK_X_M: float = 0.0
REAL_UPPER_CHANNEL_FLOOR_Z_M: float = 0.120
REAL_BOOM_FORK_X_M: float = 0.45                    # 붐 좌표 x 가 이보다 크면 포크 (암 핀 0.49)
REAL_JOINT_CLEARANCE_M: float = 0.0015              # 포크 안쪽 면 ↔ 암 옆면 틈
# [보기용 추정] 유압 실린더 (이름, 바닥 쪽 링크, 바닥 핀 [링크 좌표], 로드 쪽 링크, 로드 핀, 실린더 반경, 로드 반경) m.
#   형상·물리와 무관한 그림이다(URDF 로 못 나타낸다 — 두 링크 사이 길이가 변한다). Isaac 스크립트가 매 step 두 핀을 잇는다
#   (sim_isaac/real_visuals.py). 장착점은 사진 비율로 잡았다: 관절 범위에서 길이 비(최대/최소) 붐 1.81 · 암 1.36.
#   버킷 실린더 로드는 4 절 링크 장치가 만나는 핀 J 에 붙는다(REAL_BUCKET_LINKAGE, 11-19 부터 — 그 전엔 버킷에 바로 붙였다).
REAL_HYD_CYLINDERS: tuple = (
    ("boom_cyl_left", "cab", (0.105, 0.034, 0.128), "boom", (0.20, 0.034, 0.028), 0.0075, 0.0045),
    ("boom_cyl_right", "cab", (0.105, -0.034, 0.128), "boom", (0.20, -0.034, 0.028), 0.0075, 0.0045),
    ("arm_cyl", "boom", (0.17, 0.0, 0.118), "stick", (-0.072, 0.0, 0.014), 0.0080, 0.0050),
    ("bucket_cyl", "stick", (0.03, 0.0, 0.074), "linkage", None, 0.0065, 0.0040),   # 로드 = 링크 장치 핀
)
# [보기용] 디자인 상수 (core real_design — 보이는 형상만, 충돌·질량·운동학과 무관). 사양서 값은 [SPEC] ÷ 14.5, 나머지는 사진
#   (IMG_0503·IMG_0507) 비율 [추정]. 상표 글씨·로고 없음.
#   색은 Codex(gpt-6-astra) 디자인 검토(11-18) 제안값: 따뜻한 노랑 하나 · 숯색 창틀/덮개/난간 · 어두운 하부 · 금속은 작게.
REAL_COLORS: dict[str, tuple[float, float, float, float]] = {
    "paint": (0.92, 0.63, 0.03, 1.0), "charcoal": (0.055, 0.065, 0.065, 1.0), "rubber": (0.025, 0.028, 0.028, 1.0),
    "track": (0.105, 0.115, 0.120, 1.0), "wear": (0.22, 0.23, 0.24, 1.0), "glass": (0.11, 0.18, 0.20, 1.0),
    "glass2": (0.15, 0.22, 0.24, 1.0), "bucket": (0.075, 0.085, 0.090, 1.0), "teeth": (0.26, 0.28, 0.29, 1.0),
    "rod": (0.62, 0.65, 0.67, 1.0), "red": (0.65, 0.05, 0.04, 1.0), "lamp": (0.85, 0.85, 0.78, 1.0),
    "black": (0.04, 0.045, 0.045, 1.0), "slat": (0.16, 0.17, 0.17, 1.0), "seat": (0.09, 0.09, 0.10, 1.0),
}
REAL_DESIGN: dict[str, float] = {
    "bevel": 0.0025, "bevel_small": 0.0012, "fillet": 0.007,
    "shoes_per_side": 49,                 # [SPEC] 슈 수 (한쪽)
    "lower_rollers": 8, "carrier_rollers": 2,   # [SPEC] 하부·상부 롤러 수 (한쪽)
    "shoe_thickness": 0.0035, "grouser": 0.037 / 14.5,   # [SPEC] 그라우저 높이 37 mm
    "sprocket_teeth": 10,
    "hose_r": 0.0018, "rail_r": 0.0012,
}
# [보기용 추정] 검토 반영 치수 (보이는 형상 전용 — 충돌·질량 상수 REAL_UPPER_PROFILE 등은 그대로 둔다). 상부(cab 좌표) m.
#   꼬리 반경은 검토가 사양서 25 cm 를 제안했지만 쓰지 않는다: 영상의 모형 꼬리는 붐 핀 뒤 25.9 cm(= 선회축 5.3 cm 기준 20.6 cm)
#   — 보이는 형상이 실기보다 4 cm 길어진다. 꼬리 모양(층 없는 매끈한 원호)만 고쳤다.
REAL_DESIGN_GEOM: dict = {
    "engine_body": ((-0.177, -0.110, 0.1155), (-0.064, 0.110, 0.204)),     # 노란 아래 엔진룸
    "engine_cowl": ((-0.152, -0.099, 0.202), (-0.068, 0.099, 0.2503)),     # 어두운 위 덮개 (높이 = 사양 P)
    "tank_rear": ((-0.060, -0.112, 0.1155), (0.025, -0.044, 0.190)),
    "tank_front": ((0.025, -0.112, 0.1155), (0.130, -0.044, 0.172)),
    # 카운터웨이트 앞면: 검토 제안 −0.175 는 뒤끝(−0.206)이 짧아 모서리 두께가 0.8 cm 라 위 들임이 꼬였다 → −0.160
    "cw_front_x": -0.160, "cw_rings": ((0.0955, 0.004), (0.1035, 0.0), (0.194, 0.0), (0.207, 0.004)),   # (z, 안쪽 들임; 6 mm 는 꼬였다)
    "deck_front_bottom_z": 0.106,                                         # 앞 덱 아랫면 (궤도 위로 틈이 보이게)
    "cab_glass_bottom_z": 0.145, "cab_mullion_x": 0.018, "cab_glass_split_z": 0.166,
    # 보이는 버킷 윗판 (11-21, 사용자 "관절이 버킷 안으로 들어간다"): 등 외곽(REAL_BUCKET_BACK)은 힌지 핀을 1.7 cm 로 감싸
    #   핀·H 링크·만나는 핀이 버킷 속을 지났다 → PC490 처럼 윗판을 핀 아래(버킷 쪽)로 곧게 내리고 핀은 윗판 위 브래킷에 얹는다.
    #   윗판 = 등 (0.016, 0.105) 다음 → 윗날. 윗날은 버킷을 끝까지 폈을 때(−32°) 암 밑면과 2 mm (real_design 스윕).
    #   충돌·흙(REAL_BUCKET_BACK)은 그대로 — 보이는 형상만.
    "bucket_top": ((0.010, 0.084), (0.022, 0.032), (0.034, -0.020)),
    "bucket_mouth": ((0.034, -0.020), (0.046, 0.012), (0.066, 0.043), (0.093, 0.057), (0.120, 0.045), (0.145, 0.008)),
    "bucket_side_t": 0.0030, "bucket_wrap_t": 0.0028,
    "bucket_bracket": dict(r_arm=0.0105, r_link=0.0095, foot_extra=0.010, foot_sink=0.003),   # 브래킷 = 두 보스 + 윗판 발의 볼록 껍질
    # 담긴 흙 그림(sim BucketLoadVisual)을 줄이는 중심 = 버킷 등 안쪽. 오목한 C 옆모습을 흙 무게중심(0.050, 0.059)으로 줄이면
    #   ¼ 만 찼을 때 입 밖으로 20 mm 삐져나왔다(Astra 검토 11-21) → 채움 5~90 % 전부 옆모습 안에 드는 점을 격자로 찾았다.
    "bucket_heap_center": (0.078, 0.116),
    "idler_r": 0.041, "sprocket_r": (0.0415, 0.0345), "final_drive_r": 0.028, "lower_roller_r": 0.0115,
    "carrier_roller_r": 0.010, "rail": (0.004, 0.004), "rail_dy": 0.010, "upper_sag": 0.0025,
}
# 버킷 링크 장치 (암 좌표 가이드 링크 축 · 버킷 좌표 H 링크 핀). 버킷 실린더 로드 = 두 링크가 만나는 핀(4절 링크).
#   위치는 버킷 관절각 rest_bucket_q 일 때 암 좌표 (x, z) 로 잡고, 두 링크 길이는 그 자세에서 정한다.
#   **[보기용 근사 — PC490 배치 + 엔코더 보정식 FIT, 11-21]** ⚠️ 실측 기구학이 아니다(그림 전용, 유압 모델은 보정식을 그대로 쓴다).
#   가정: 엔코더 = 가이드 링크가 암에 대해 도는 각(부호·영점 모름 → 같이 맞춤, 고른 부호 −1). tools/fit_bucket_linkage.py.
#   제약: H 핀은 PC490 처럼 암–버킷 핀의 **등 쪽** 윗판 위 브래킷에 — 핀 간격 3.3 cm ≈ 480 mm(PC490 급 버킷 핀 중심 533 mm
#   [중고 매물 표기, 추정] ÷ 14.5 = 3.7 cm 의 −10 %), 링크 장치 전체(만나는 핀·가이드·H 판·웹·로드·H 핀 축)가 보이는 버킷·
#   브래킷·암에서 ≥ 2 mm(real_design.linkage_clearance, 실측 −32 ~ 119° 에서 최소 2.3 mm). 결과: 가이드 6.5 · H 링크 5.4 cm,
#   엔코더 RMS 1.54°(최대 3.7°) — 모형 엔코더값을 보정식으로 버킷각에 되돌리면 RMS 3.4° · 최대 10°(보정식 기울기가
#   작은 아래 끝에서 커진다 — Astra 검토가 짚은 점, 11-21 PC490 첫 후보는 검토 계산으로 6.7° · 23°). 가이드 축은 fit 하한(버킷 핀 6.5 cm 뒤)에 붙었다 — 8.5 cm 까지 풀면 1.26° 지만 PC490 답지 않아 안 썼다.
#   이력: 11-19 FIT(엔코더 RMS 0.53°, 가이드 4.5 · H 6.5 cm)은 H 핀이 입 쪽 1.6 cm 라 등 외곽이 힌지를 감싼 버킷과 함께 버킷을
#   펴면 만나는 핀이 버킷 속 1.3 cm 로, H 링크는 모든 각에서 등판을 지났다(사용자 11-21 "관절이 버킷 안으로 들어간다"). 처음 사진
#   추정(가이드 축 (0.205, 0.022))은 링크비 ≈ 1.05 로 −22° 에서 뒤집혔다. ⚠️ 줄자로 핀 위치를 재면 이 근사 대신 쓴다 [TODO].
REAL_BUCKET_LINKAGE = dict(guide_pivot_stick=(0.1700, 0.0051), h_pin_rest_stick=(0.2585, 0.0232),
                           joint_rest_stick=(0.2140, 0.0529), rest_bucket_q=0.9)
# [보기용 추정] 링크 장치 그림 치수 — sim_isaac/real_visuals 가 그리고 real_design.linkage_clearance 가 같은 값으로 틈을 잰다
#   (Astra 검토 11-21: 그림·검사가 따로 상수를 들고 있었다). bar = (폭, 두께), dy = 암 옆면(반폭) 바깥으로 띄운 거리,
#   web_half = H 가로 웹 반길이(y), web_off = 웹을 링크 선에서 팔 평면 안으로 비킨 거리, pin_dy = 만나는 핀 J 반길이 − 암 반폭,
#   h_pin_r · h_pin_half = 버킷 쪽 H 핀(축 반경 · y 반길이, 암 옆을 지나 양쪽 H 판을 꿴다).
REAL_LINKAGE_VISUAL = dict(guide_bar=(0.006, 0.0025), guide_dy=0.004, guide_eye_r=0.0055,
                           h_bar=(0.007, 0.0030), h_dy=0.008, h_eye_r=0.0060,
                           web_bar=(0.006, 0.004), web_half=0.029, web_off=0.010, gusset_bar=(0.004, 0.003),
                           pin_r=0.0040, pin_dy=0.011, h_pin_r=0.0050, h_pin_half=0.036, rod_eye_k=1.6)
REAL_TRACK_LENGTH_M: float = 5.385 / 14.5           # [SPEC] K
REAL_TRACK_CENTER_X_M: float = 0.045                # [REAL 영상] 궤도 앞뒤 중심 (선회축 5.3 cm 기준)
REAL_TRACK_HEIGHT_M: float = 0.095                  # [REAL 영상] 궤도 높이 (사양서에 없다)
REAL_TRACK_GAUGE_M: float = 2.740 / 14.5            # [SPEC] L (좌우 궤도 중심 간격)
REAL_TRACK_SHOE_WIDTH_M: float = 0.600 / 14.5       # [SPEC] N
REAL_CARBODY_BOX = ((-0.08, 0.08), (-0.074, 0.074), (0.568 / 14.5, 0.095))   # [SPEC 지상고 H, 추정 나머지]
# 질량: 전체 = 사용자 실측 18~20 kg 의 가운데 [REAL]. 링크별 배분은 사양서 부품 질량 비율 [SPEC 비율]: 붐 = 붐 조립 4017 +
#   붐 실린더 366, 암 = 암 조립(버킷 실린더·링크 포함) 2141, 버킷 1914 (인양표 조건) kg. 상부·하부는 운전 질량 48690 − 앞
#   작업장치를 [추정] 상부 21.5 t · 하부 18.8 t 로 나눴다(카운터웨이트 9570 kg 은 상부). [TODO] 부품별 저울.
#   사양서 ÷ 14.5³ 이면 16.0 kg — 모형은 그보다 19 % 무겁다(REAL_MASS_RATIO).
REAL_TOTAL_MASS_KG: float = 19.0
_REAL_SPEC_PART_KG = {"boom": 4383.0, "stick": 2141.0, "bucket": 1914.0, "cab": 21500.0, "base_link": 18800.0}
REAL_MASS_RATIO: float = REAL_TOTAL_MASS_KG / (sum(_REAL_SPEC_PART_KG.values()) * REAL_SHAPE_SCALE ** 3)
REAL_MASS_KG: dict[str, float] = {k: v * REAL_SHAPE_SCALE ** 3 * REAL_MASS_RATIO for k, v in _REAL_SPEC_PART_KG.items()}
# [SPEC 질량 · 추정 위치] 카운터웨이트 — 상부(cab) 질량 중 사양서 9570 kg 몫을 상부 뒤끝 상자에 몰아 둔다(예전 시뮬의
#   apply_machine_mass 처럼). 없으면 상부 질량이 고르게 퍼져 무게중심이 앞에 있어 팔을 뻗으면 앞으로 넘어간다.
#   상자 = 상부 옆모습의 뒤 칸 (x, y, z 범위, cab 좌표).
REAL_COUNTERWEIGHT_KG: float = 9570.0 * REAL_SHAPE_SCALE ** 3 * REAL_MASS_RATIO
REAL_COUNTERWEIGHT_BOX = ((-0.206, -0.150), (-3.360 / 14.5 / 2, 3.360 / 14.5 / 2), (1.385 / 14.5, 0.200))
# [SIM] free base — 궤도로 지면에 선다 (예전 바퀴 free base 와 같은 판정·마찰). 궤도는 하부에 붙은 채(브레이크 잠근 바퀴와
#   같다). 들림 판정 = 궤도 바닥 네 모서리(평평한 바닥의 앞뒤 끝 × 좌우 궤도 중심)의 지면 간격 > WHEEL_LIFT_EPS_M × 축척.
#   예전 문턱 2 cm 를 축척하면 1.4 mm 라 접촉 떨림(≈ 1 mm)에 걸린다 → 3 mm (원본 크기 4 cm).
REAL_TRACK_LIFT_EPS_M: float = 0.003
# 궤도 주행 (teleop_real Tab 이동 모드, 11-20). 궤도 속도 = PC490LC-11 사양 주행 속도 Lo 3.0 · Hi 5.5 km/h [SPEC] ×
#   Froude 시간 축척 √s (REAL_TIME_SCALE 와 같은 값) → 0.22 · 0.40 m/s. RC 모형의 실제 주행 속도는 모른다 [TODO 실측].
#   견인력은 지면 마찰(μ BASE_PAD_FRICTION)이 정한다 — 사양 견인력 328.6 kN 을 질량 축척하면 128 N ≈ 0.69 mg, μ 0.8 이면 0.8 mg.
REAL_TRAVEL_SPEED_MPS: tuple[float, float] = tuple(v / 3.6 * float(np.sqrt(REAL_SHAPE_SCALE)) for v in (3.0, 5.5))
REAL_TRAVEL_RAMP_S: float = 0.4                     # [SIM 추정] 0 → 최고 궤도 속도까지 (주행 모터 가속·감속)
REAL_TRAVEL_TURN_FRACTION: float = 0.5              # [SIM 추정] 제자리 선회(A·D 만) 때 궤도 속도 / 최고 속도
# [SIM] 텔레옵 시간 배율 단계 (sim 초 / 벽시계 초, teleop_real `--speed`·[ ] 키). 사람이 직접 조작해 시연을 모을 때 실시간이
#   너무 빨라 느리게 돌린다(사용자 11-23). 물리·밸브는 sim 시간 그대로라 기록(sim 시각)은 배율과 무관하다.
REAL_TELEOP_SPEEDS: tuple = (0.1, 0.25, 0.5, 0.75, 1.0)
#   [SIM] 궤도 접지판: 좌우 궤도 아래 절반 옆모습(평평한 바닥 + 앞뒤 반원 끝)을 DROP 만큼 키운 링크 둘(보이지 않음, 하부에
#   고정 관절) — 바닥·끝이 하부 메시보다 DROP 만큼 밖이라 차체가 크게 숙거나 기울어도 지면엔 이것만 닿는다(바닥판만 두면
#   ≈ 20° 넘게 숙을 때 하부 메시의 둥근 끝이 먼저 닿아 구동이 안 걸렸다 — 검토 11-20). 궤도마다 따로 PhysX 표면 속도를
#   건다 — 하부 링크 하나에 각속도 표면 속도를 걸면 차체가 돌지 않고 원을 그리며 미끄러졌다(11-20 Isaac 실측, 요 0°).
#   접지판 질량·1 차 모멘트·관성은 하부에서 빼 기계 전체(질량·무게중심·관성)를 그대로 둔다(travel.split_pad_mass).
REAL_TRACK_PAD_DROP_M: float = 0.003
REAL_TRACK_PAD_MASS_KG: float = 0.1
REAL_TRACK_PAD_SLAB_THICK_M: float = 0.006         # [SIM] 바닥판 두께 (모양만 — 접촉엔 바닥면만 쓴다)
REAL_TRACK_PAD_END_LIFT_M: float = 0.0003          # [SIM] 끝 조각을 바닥판보다 올리는 양 — 평지에선 바닥판만 닿게
#   [SIM] 표면 속도 방향 = 하부 앞 방향의 수평 성분. 그 크기가 이보다 작으면(차체가 ≈ 78° 넘게 서 있으면) 궤도가 지면을
#   굴릴 수 없다고 보고 0.
REAL_TRAVEL_MIN_HEADING_HORIZ: float = 0.2
#   [SIM 실측 11-20] PhysX 표면 속도 부호: 하부에 표면 선속도 v_s 를 걸면 정지한 지면 위에서 차체가 +v_s 쪽으로 갔다
#   (−0.219 m/s 를 걸어 −0.2189 m/s). 그래서 접지판 표면 속도 = 그 궤도의 바라는 지면 대비 속도 × 이 부호.
REAL_TRACK_SURFACE_VELOCITY_SIGN: float = +1.0

# ── 실기 작동기 · 드라이브 ("예전 시뮬 모델처럼", 사용자 11-18. 실기 보정 전 [TODO]) ────────────────────────────────
#  축척 (Froude, 중력이 같은 닮은꼴): 길이 s = 1/14.5, 질량 s³ × REAL_MASS_RATIO → 힘 ∝ 질량, 토크 ∝ s⁴ × 비, 시간 ∝ √s.
#  드라이브 강성(N·m/rad) ∝ 토크, 감쇠(N·m·s/rad) ∝ 토크 × 시간.
REAL_TORQUE_SCALE: float = REAL_SHAPE_SCALE ** 4 * REAL_MASS_RATIO
REAL_TIME_SCALE: float = float(np.sqrt(REAL_SHAPE_SCALE))
#  토크 한계 = Komatsu PC490LC-11 사양서 힘 × 팔 길이 × REAL_TORQUE_SCALE (예전 시뮬이 HW140 사양서로 정한 방식과 같다):
#    버킷: ISO 버킷 굴착력 275 kN × 날끝 반경(줄자 16.5 cm × 14.5 = 2.39 m) [SPEC]
#    암:   ISO 암 굴착력 214 kN × (암 + 날끝 = 3.41 + 2.39 m) [SPEC]
#    붐:   붐 실린더 2 × Ø160 mm × 37.3 MPa = 1.50 MN × 모멘트 팔 0.9 m [SPEC 실린더 · 추정 팔]
#    선회: 사양 선회 토크 13414 kgf·m = 131.6 kN·m 의 5 배 [SIM] — 예전 시뮬과 같은 이유(강한 위치 서보에 실기 토크를 그대로
#          넣으면 릴레이처럼 흔들렸다, 11-10 실측. 예전 시뮬도 실기 ≈ 40 의 5 배인 200 kN·m)
REAL_JOINT_MAX_TORQUE: dict[str, float] = {k: v * REAL_TORQUE_SCALE for k, v in {
    "boom": 1.50e6 * 0.9, "stick": 214e3 * (3.41 + 2.39), "bucket": 275e3 * 2.39, "cab": 5 * 131.6e3}.items()}
#  속도 한계 [REAL] = Jetson 실측 최대 (99.5 % 분위, 공중 동작, 워크스테이션 인계 11-19): 붐 24 · 암 28 · 버킷 78 °/s.
#    버킷은 링크 기구 때문에 각도에 따라 크게 변한다(아래 REAL_HYD). 선회는 실기 운용에서 안 쓴다 → 예전 시뮬 값 그대로 [추정].
#    (예전 추정 0.6 / 1.0 / 1.4 rad/s 보다 붐·암이 느리다.)
REAL_JOINT_MAX_VELOCITY: dict[str, float] = {"boom": 0.42, "stick": 0.49, "bucket": 1.37, "cab": JOINT_MAX_VELOCITY["cab"]}

# ── 실기 유압 응답 모델 [REAL] (Jetson 시스템 식별 2026-11-19, data/sysid_pumpfixed_20261119_131422, 공중 동작) ─────────────
#  실측 당시 운용 조건: 송신기 FlySky PL18EV Lite 설정 고정, 펌프 채널 0.0 고정(믹스 없음), 선회 안 씀.
#  명령 u = 송신기 HID 정규화값(±1 = ±100%). 스틱을 끝까지 밀어도 ≈ ±0.55~0.60 → 행동 범위 REAL_VALVE_U_RANGE.
#  부호 + = 붐 내림 / 암 접기 / 버킷 접기 (URDF 관절 + 와 같다). 붐 u 는 송신기 중립 오프셋 +0.082 를 뺀 값.
#  모형: v = 1차지연_τ( f(u(t − delay)) ),  f(u) = k⁺(u − d⁺) (u > d⁺) · k⁻(u + d⁻) (u < −d⁻) · 0.
#    붐·암 v = 관절 °/s.  버킷 v = **엔코더(링크) °/s** — 관절 공간 상수 이득은 R² 0.46 으로 안 맞았다. 관절각 q = calib_poly(x)
#    (x = 엔코더 deg, np.polyval 내림차순, 유효 x −4 ~ 40°), 관절 속도 = dq/dx · v_enc. 유효 범위 밖은 끝의 dq/dx 로 잡는다.
#  붐 + 암 동시 조작: 암 속도 × 0.82 (유량 분배), 붐 × 0.98. 지연엔 송신기 USB → 무선 → 수신기 → 밸브가 다 들어 있다
#    (자율 조작 경로가 생기면 다시 잴 것). 흙 부하에서의 속도 저하는 흙상자 뒤 [TODO].
REAL_HYD: dict = {
    "boom":   dict(delay_s=0.040, tau_s=0.023, k_pos=51.0, d_pos=0.211, k_neg=39.9, d_neg=0.039, r2=0.96),
    "stick":  dict(delay_s=0.035, tau_s=0.010, k_pos=57.2, d_pos=0.175, k_neg=50.1, d_neg=0.092, r2=0.95),
    "bucket": dict(delay_s=0.0, tau_s=0.073, k_pos=111.4, d_pos=0.168, k_neg=71.7, d_neg=0.130, r2=0.93,
                   space="encoder_deg", enc_valid_deg=(-4.0, 40.0), calib_wrap_center_deg=20.287,
                   calib_poly=(2.01364503e-06, -0.000255102955, 0.0118298654, -0.241942054, 3.88703805, 11.6753994)),
}
REAL_HYD_COUPLING: dict[str, float] = {"boom_with_stick": 0.98, "stick_with_boom": 0.82}
REAL_BOOM_U_NEUTRAL_OFFSET: float = 0.082          # [REAL] 원시 붐 명령의 중립 — REAL_HYD 의 u 는 이걸 뺀 값
REAL_VALVE_U_RANGE: dict[str, tuple[float, float]] = {   # [REAL] 행동 클리핑 (붐은 오프셋 뺀 값 기준)
    "boom": (-0.60, 0.55), "stick": (-0.60, 0.60), "bucket": (-0.60, 0.60)}
REAL_SWING_USED: bool = True                        # [SIM 사용자 11-20] 기본 선회 허용. teleop --no-swing 으로 잠금
REAL_CMD_HZ: float = 100.0                          # [REAL] 실기 밸브 명령 주기
REAL_JOINT_SENSE_HZ: float = 200.0                  # [REAL] 실기 관절각 주기 (정책은 10~20 Hz 로 내고 사이는 유지 권장)
#  도메인 랜덤화 권장 범위 [REAL 인계 11-19] — 실기 모형용 학습 환경(아직 없음)을 만들 때 쓴다.
REAL_DR: dict = {
    "delay_s": {"boom": (0.030, 0.050), "stick": (0.030, 0.050), "bucket": (0.0, 0.020)},
    "deadzone_abs": 0.03,                           # d⁺·d⁻ ± (방향별 차이·측정 산포)
    "gain_frac": 0.10,                              # k⁺·k⁻ ± 10 % (자세·하중)
    "obs_bias_deg": {"boom": 0.5, "stick": 1.5, "bucket": 2.0, "bucket_near_end": 4.0},   # 고정 편향 (보정 RMSE)
    "obs_noise_std_deg": 0.1,                       # 정지 상태 측정
    "bucket_full_curl_bias_deg": 10.0,              # 끝까지 접힘 근처 관측 편향 최대 (센서 고정부 유격, 수리 전까지)
}
#  드라이브 게인 [SIM] — 예전 시뮬처럼 **토크 한계에서의 처짐(τ_max / 강성)이 같게**: 강성 = 예전 강성 × (실기 붐 토크 한계 /
#    예전 붐 토크 한계) → 1.9e3 N·m/rad. 감쇠는 감쇠/강성 시간 상수(예전 1.6 ms)를 시간 축척 √s 로 → 0.8 N·m·s/rad.
#    처음엔 예전 강성을 그대로 s⁴ 축척(430)했는데, 예전 시뮬은 14 t 기계·실기는 49 t 기계를 줄인 것이라 상대적으로 물러
#    붐 추종 오차가 0.054 rad(예전 ≈ 0.006)였다(11-18 Isaac, view_urdf --physics).
REAL_DRIVE_STIFFNESS: float = DRIVE_STIFFNESS * REAL_JOINT_MAX_TORQUE["boom"] / JOINT_MAX_TORQUE["boom"]
REAL_DRIVE_DAMPING: float = REAL_DRIVE_STIFFNESS * (DRIVE_DAMPING / DRIVE_STIFFNESS) * REAL_TIME_SCALE


def _chord(p) -> float:
    """링크 좌표에서 다음 핀(날끝) 방향의 각 (x 에서 z 쪽 +). y 축 관절각 + 는 이 각을 줄인다."""
    return float(np.arctan2(p[2], p[0]))


#  관절 한계 = 예전 시뮬(JOINT_LIMITS)이 허용하던 **같은 물리 자세**를 실기 관절각으로 [SIM 환산] — 사용자 결정 11-18 "예전 시뮬
#    모델 기반, 나중에 보정". 실기 관절각 0 = 링크 일직선·붐 수평이고 시뮬은 링크마다 핀이 기울어 있어(붐 현 28.6° 위 등)
#    q_real = q_sim + (부모 현 각 − 자기 현 각). 붐 [−68.6, +36.4]° · 암 [+55.5, +158.5]° · 버킷 [−35.8, +153.5]°, cab 연속.
#    ⚠️ 실기 형상이 달라(링크 비율·간섭 위치) 실기에서 닿는 각은 다르다 [TODO] 엔코더로 끝에서 끝까지.
REAL_SIM_JOINT_OFFSET = np.array([0.0 - _chord(P_STICK), _chord(P_STICK) - _chord(P_BUCKET),
                                  _chord(P_BUCKET) - _chord(P_TIP_IN_BUCKET), 0.0])     # [boom, stick, bucket, cab]
REAL_JOINT_LIMITS_SIM: dict[str, tuple[float, float]] = {
    n: (JOINT_LIMITS[n][0] + REAL_SIM_JOINT_OFFSET[k], JOINT_LIMITS[n][1] + REAL_SIM_JOINT_OFFSET[k])
    for k, n in enumerate(JOINT_NAMES)}
#  [FIT 간섭 스캔 11-18] 이웃 링크가 닿는 관절각(도) — 사용자 "부딪히면 멈추게". PhysX 자기 충돌은 관절로 바로 이어진 두 링크를
#    검사하지 않으므로(핀 둘레는 원래 맞닿아 있다) 이웃 쌍은 닿는 각에서 멈추게 관절 한계를 둔다. 이웃이 아닌 쌍(버킷 ↔ 붐·상부·
#    궤도 등)은 자기 충돌로 부딪혀 멈춘다. 스캔: core real_shape.adjacent_contacts (옆모습, 옆으로 겹치는 부분끼리, 버킷 힌지
#    귀 반경 REAL_BUCKET_EAR_R_M 안 제외). 붐 위·아래, 암 펴기, 버킷 말기는 위 한계 안에서 닿지 않았다.
REAL_CONTACT_ANGLE_DEG: dict[str, tuple[float | None, float | None]] = {
    "stick": (None, 151.0),       # 암을 접으면 붐 몸통 밑면에 닿는다
    "bucket": (-34.5, None),      # 버킷을 펴면 힌지 뒤 등판이 암 끝 윗면에 닿는다 (귀 반경 아래 값으로)
}
REAL_CONTACT_MARGIN_DEG: float = 1.0
#  [FIT 실측 11-19] 버킷 힌지 브래킷(귀)이 암을 양옆에서 감싸는 반경 — 이 안의 버킷 등판은 암과 겹쳐도 닿은 것으로 보지 않는다.
#    처음 추정 0.028 이면 −16° 에서 닿았는데 실기는 −32° 까지 펴진다(아래 REAL_JOINT_LIMITS_MEASURED) → 간섭 스캔이 −34.5° 에서
#    처음 닿는 0.039 (PC490 버킷 브래킷 ≈ 0.6 m ÷ 14.5 = 0.041 과 비슷).
REAL_BUCKET_EAR_R_M: float = 0.039
#  [REAL] Jetson 실측 관절 범위 (워크스테이션 인계 11-19, 사람이 조작한 기록의 최소·최대 — 기계 한계보다 약간 안쪽일 수 있다).
#    버킷 −32 ~ 119° = 카메라 직접 측정, 119° 는 기계적 끝 → **한계로 쓴다**. 붐 −61 ~ 41° · 암 65 ~ 153° 는 보정 범위(붐
#    −42 ~ −9°, 암 82 ~ 133°) 밖을 외삽한 값이라 신뢰도가 낮다(암 마커가 유압 밸브에 가려졌다) → 참고만, 재보정 뒤 한계로 [TODO].
#  [REAL 영상 11-20] IMG_0547.MOV: 암만 구동(상부·붐·버킷 관절 고정). ArUco 0/1/2/3 = 4/3/2/3 cm.
#    평면 원근 보정 + 고정 버킷 마커의 회전 궤적으로 암 핀 추정. 끝 정지 구간 약 31.7 ~ 154.6° → 32 ~ 155°
#    (수동 핀 중심·마커 평면 차이로 약 ±2° 추정). 실측을 우선하며, 기존 근사 형상·간섭값은 바꾸지 않는다.
REAL_JOINT_LIMITS_MEASURED: dict[str, tuple[float, float]] = {
    "bucket": (np.radians(-32.0), np.radians(119.0)),
    "stick": (np.radians(32.0), np.radians(155.0)),
}
REAL_JOINT_RANGE_OBSERVED_LOWCONF: dict[str, tuple[float, float]] = {
    "boom": (np.radians(-61.0), np.radians(41.0)), "stick": (np.radians(65.0), np.radians(153.0))}
#  관절 한계 = 실측이 있는 관절은 실측, 없는 관절은 예전 시뮬 기반 ∩ 간섭 (이웃 링크 닿는 각 − 1°).
REAL_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    n: REAL_JOINT_LIMITS_MEASURED[n] if n in REAL_JOINT_LIMITS_MEASURED else
       (max(lo, np.radians(REAL_CONTACT_ANGLE_DEG[n][0] + REAL_CONTACT_MARGIN_DEG))
        if n in REAL_CONTACT_ANGLE_DEG and REAL_CONTACT_ANGLE_DEG[n][0] is not None else lo,
        min(hi, np.radians(REAL_CONTACT_ANGLE_DEG[n][1] - REAL_CONTACT_MARGIN_DEG))
        if n in REAL_CONTACT_ANGLE_DEG and REAL_CONTACT_ANGLE_DEG[n][1] is not None else hi)
    for n, (lo, hi) in REAL_JOINT_LIMITS_SIM.items()}
REAL_P_CAB = np.array([0.0, 0.0, 0.0])
REAL_P_BOOM = np.array([REAL_SWING_TO_BOOM_PIN_X_M, REAL_BOOM_PIN_Y_M, REAL_BOOM_PIN_Z_M])
REAL_P_STICK = np.array([REAL_BOOM_LEN_M, 0.0, 0.0])
REAL_P_BUCKET = np.array([REAL_STICK_LEN_M, 0.0, 0.0])
REAL_P_TIP = np.array([REAL_TIP_LEN_M, 0.0, 0.0])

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
CX_SAFE_Q_HI = (.20, .75, 2.4, 1.3)  # stick 1.0 → .75 (11-10): 새 stick 상한 0.768 안쪽. 1.0 은 스틱이 붐을 관통하던 자세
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
# [SIM] 굴착 작업 관절 목표 상한 — 관절 한계 안쪽으로 stick 만 줄인다. USD 에 팔-몸체 self-collision 이
#   없어 stick 을 접으면 버킷이 하부·운전실을 그대로 관통한다(GUI 확인 2026-10-25). FK 스캔(cab 0,
#   boom·bucket 전 범위 — 옛 한계 기준)에서 버킷이 몸체 bbox 와 겹치는 비율: stick 0.4 → 13%, 0.6 → 64%, 0.8 → 95%,
#   1.22 → 99%. 0.65 에서도 76% 가 겹치므로(뒤를 보면 stick 0 에서도 2%) 상한만으론 충돌을 다 막지 못한다.
#   11-10 메시 스캔: 버킷을 어떻게 두어도 cab·차체에 안 닿는 stick 은 붐 각에 따라 0.33~0.59 rad(19~34°) 까지,
#   관절 한계 0.768(44°)은 **붐**과의 간섭만 막는다 — cab·차체 간섭은 실기에도 있는 조합이라(간섭 방지 장치) 작업 상한으로 둔다.
#   관측 정규화는 관절 한계(JLIM_*) 그대로.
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
# 기본 흙 = **건조 모래와 축축한 모래의 중간(약간 축축한 모래)** (11-03 사용자 결정, 11-02 의 축축한 모래 c 3 kPa·
#   ρ 1900 에서 바꿈 — 그건 S.MOIST_SAND, 건조는 S.DRY_SAND). 공극 물의 표면장력(흡입력)이 겉보기 점착력을
#   만들어 흙이 뭉치고 덩어리로 담긴다. ⚠️ 실제 겉보기 점착력은 포화도에 단조가 아니라 중간 포화도에서 가장 크다 —
#   '중간'은 두 프리셋 값의 중간이라는 뜻이다(실험장 흙으로 교정할 [TODO]). 완전 포화(Sr = 1)면 흡입력이 사라져 점착력 0 + 간극수압 문제가 된다 —
#   그건 이 단상 Mohr-Coulomb 으로 못 푼다(2상 MPM 필요, CB-Geo 도 two-phase 는 미병합 브랜치뿐).
#   ⚠️ CB-Geo 의 변형 연화(peak → residual 점착력)는 이식하지 않았다: 한 번 깨진 흙도 점착력을 유지한다.
MPM_DRY_DENSITY: float = 1600.0        # [SPEC] 건조 모래 겉보기 밀도 kg/m³ (문헌 1400~1800). 이전 기본값(~11-01)
MPM_MOIST_DENSITY: float = 1900.0      # [SPEC] 축축한 모래: 건조 1600 + 공극률 0.40(= 1 − 1600/2650) × 포화도 ≈ 0.75 × 물 1000
MPM_DENSITY: float = 1750.0            # [SPEC] 기본(중간): 건조 1600 + 0.40 × 포화도 ≈ 0.375 × 물 1000 (= 건조·축축의 중간)
MPM_YOUNGS_PA: float = 2.0e6           # [SIM] 실시간용으로 낮춘 강성. 실제 느슨한 모래 1e7~5e7 (구속압 ≈ 100 kPa 기준 —
                                       #   더미 깊이 ≤ 1.5 m 의 낮은 구속압에선 Janbu 식으로 3~8 MPa).
                                       #   소성 유동이 지배적이라 흐름 모양엔 영향이 작고, 탄성파 속도
                                       #   (= 안정 dt)만 바뀐다. 1750 kg/m³ 에서 40 m/s. 반력 크기: 10 배(20 MPa)로 올리면
                                       #   수동토압 +15 %, substep 27 → 76 (11-10, tools/mpm_validate.py 4 번).
MPM_POISSON: float = 0.30              # [SPEC] 모래 문헌값
MPM_FRICTION_DEG: float = 33.0         # [SPEC/TODO] 모래 내부마찰각(물기로 거의 안 바뀜). 실험장 흙으로 교정
MPM_DILATION_DEG: float = 3.0          # [TODO] 팽창각 ψ (비연합 유동, CB-Geo `dilation`)
# [SPEC/TODO] 겉보기(모관) 점착력. 축축한 모래 문헌 1~5 kPa(포화도 중간에서 최대, 포화에 가까울수록 작다).
#   기본 1.5 kPa(건조 0 과 축축 3 kPa 의 중간) → 무지지 기둥이 서는 높이 2c·tan(45°+φ/2)/γ ≈ 0.32 m, 연직 절토 ≈ 0.64 m
#   (축축 3 kPa: 0.6 / 1.2 m).
MPM_COHESION_PA: float = 1.5e3
MPM_MOIST_COHESION_PA: float = 3.0e3
# [TODO] 인장 강도(CB-Geo `tension_cutoff`). 모관 인장 ≈ 수백 Pa~1 kPa. 꼭짓점 c·cot φ(1.5 kPa → 2.3 kPa) 이하여야 한다.
MPM_TENSION_CUTOFF_PA: float = 0.5e3
MPM_MOIST_TENSION_CUTOFF_PA: float = 1.0e3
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
#   관절 속도 × √(1 − |τ|/(관절 토크 한계 arm_max_torque() × 이 비율)), 0 이하면 정지. 아래 수치는 한계가 네 관절
#   공통 200 kN·m 였던 11-01 실측이다. 없으면 버킷 바닥을 흙에 빠르게 찍을 때
#   (팁 ≈ 2.5 m/s) 반력 316 kN 이 구동 한계(200 kN·m)를 넘어 붐이 4 m 튀었다(11-01 실측).
#   비율 0.7 은 스크립트 사이클 끌기(스틱 흙 토크 p90 164 kN·m)보다 낮아 텔레옵 끌기가 멈췄다 → 0.9.
#   안 된 것: MPM 버킷을 실측 쪽으로 당기기(거리 상한 5 cm) → 부가질량 불안정이 살아나 2.3 MN 충돌. 켜고 끄는
#   정지·릴리프(목표를 실측으로 점프) → 0.6 m 씩 통통 튐.
TELEOP_STALL_FRACTION: float = 0.9
# ── PhysX PBD 입자 흙 (비교용, sim_isaac/smoke_soil_pbd.py, 11-03) ─────────────────────
# Isaac Sim 내장 PhysX 입자(PBD, 위치 기반 동역학)로 같은 더미를 만들어 MPM 과 같은 스크립트 사이클로 비교한다.
# PBD 는 입자끼리 접촉·마찰·점착(cohesion)을 푸는 알갱이 모델이라 Mohr-Coulomb 강도(점착력 kPa·내부마찰각)가 없다 —
# 마찰·점착 계수는 단위 없는 PBD 값이고 흙 시험으로 맞출 길이 없다. 입자 위치는 텐서 API 가 없어 USD 점으로 읽는다
# (/physics/updateParticlesToUsd). 입자는 GPU 에서만 돈다(enableGPUDynamics) — 팔은 같은 씬에서 GPU 동역학으로 돈다.
# ⚠️ 11-03 실측(Isaac Sim 6.2.0): **PBD 입자는 굴착기(articulation) 링크에 힘을 되돌리지 않는다** — 버킷에 입자 958 kg 을 넣어도
#   붐 토크 변화 0.0 kN·m(같은 질량 강체 상자는 29 kN·m, 계산값과 일치). 일반 강체는 입자 위에 선다(양방향). 그래서 흙이
#   버킷을 못 막고(흙 속 처짐 0.005 rad, MPM 0.116), 퍼 담는 양이 MPM 의 1/10 이다. 알갱이 입자엔 cohesion·adhesion 이
#   결과를 바꾸지 않았다(0~1.0 같은 숫자). 자세한 표는 docs/soil_mpm.md 'PhysX 입자 비교'.
PBD_PARTICLE_SPACING_M: float = 0.05   # [SIM] = MPM 입자 간격 (같은 더미 = 같은 입자 수 8.8 만·같은 질량)
# [SIM] 입자 반지름(solid rest offset) / 간격. 0.5 면 놓는 순간 맞닿고, 흔든 격자(jitter)면 겹쳐 튀었다(probe 11-03: 1 s 에
#   입자가 5 m 솟음) → 흔들지 않은 격자 + 0.48.
PBD_REST_OFFSET_RATIO: float = 0.48
PBD_SOLVER_ITERATIONS: int = 16        # [SIM]
PBD_FRICTION: float = 0.65             # [SIM] 입자–입자·입자–강체 마찰 ≈ tan 33° (MPM_FRICTION_DEG 와 같은 각)
PBD_COHESION: float = 0.0              # [SIM] PBD 점착(단위 없음). 0 = 건조 모래. 축축한 모래와 맞출 값은 [TODO]
PBD_ADHESION: float = 0.0              # [SIM] 입자–강체 부착
PBD_MAX_VELOCITY: float = 20.0         # [SIM] 입자 속도 상한 (m/s)
PBD_MAX_DEPENETRATION_VELOCITY: float = 1.0   # [SIM] 겹침 풀 때 속도 상한 (m/s)
# [SIM] 흩어짐 판정: 처음 더미 중심에서 이 반경 밖이고 드롭존·버킷 밖인 입자 = 흩어진 흙(튄 흙 포함).
SOIL_SCATTER_R_M: float = 3.5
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
# ─────────────────────────────────────────────────────────────────────
#  실기 모형 흙 — 높이맵 + 경험식 (절토·터파기 씬, 11-20, core soil_height · sim_isaac/teleop_real.py --site)
#
#  흙 = 1 cm 격자 높이맵을 메시로 덮은 것(입자·MPM 아님). 반영하는 경험식은 셋뿐이다:
#    ① 절삭 저항 = McKyes(1985) 의 2 차원 쐐기식(기본 굴삭 방정식, FEE) F = w(γd²N_γ + c·d·N_c + q·d·N_q), 파괴면 각 β 는
#       F 를 최소로 하는 값. 매끈한 연직 벽(ρ 90°, δ 0)이면 Rankine 수동토압과 같다(테스트).
#    ② 안식각: 이웃 셀과의 경사가 tan(안식각)을 넘으면 넘친 흙이 흘러내린다(열 침식식 완화).
#    ③ 토량환산계수 L(흐트러진 / 자연 상태 부피): 원지반을 깎으면 L 배로 부푼다. 한 번 흐트러진 흙은 다시 안 부푼다.
#  흙은 버킷에만 힘을 준다(붐·암·차체는 흙을 지나간다). 굴착기는 단단한 바닥(PhysX 상자)에 선다 — 흙 메시는 보기·
#  깎기용이고, 충돌은 '파낼 수 없는 바닥'만 맡는다. 흙은 실제 크기 흙이다(모형을 실제 흙에서 쓰니 축척하지 않는다).
# ─────────────────────────────────────────────────────────────────────
REAL_SOIL_RES_M: float = 0.01                       # [SIM] 높이맵 셀 (버킷 폭 12 cm = 12 칸)
REAL_SOIL_EXTENT_M = ((-1.0, 1.3), (-1.0, 1.0))     # [SIM] 높이맵 범위 world (x, y). 밖은 평평한 지면 그림만.
#   11-25 (사용자 "굴착기 중심 1.8 × 1.8 m 는 흙처럼"): 선회축 둘레 ±0.9 m 에 날끝 도달 반경(지면 0.90 m) + 10 cm 여유 →
#   ±1.0 m(처음 x −0.6 ~ 1.6 · y ±0.9 라 굴착기 뒤 0.6 m 밖엔 흙이 없었다). 앞 끝 1.6 → 1.3 m(처음 큰 절토 더미용).
#   칸 230 × 200 = 4.6 만(처음 3.96 만).
# 작업장 공통 땅(11-25, 같은 요청): 높이맵 전체를 depth 까지 팔 수 있다(그 아래 단단한 바닥 상자). 굴착기 밑 pad 만
#   단단(z 0, 궤도가 선다)·덤프 상자 밑도 못 판다. 11-24 까지 절토는 바닥 전체가 z 0 이라 더미 말고는 못 팠다.
REAL_SITE_GROUND: dict = dict(depth=0.20, pad_x=(-0.30, 0.27), pad_half_width=0.17)
# 흙 프리셋 — 밀도·점착력은 MPM 흙과 같은 값(이름도 같다: dry · default · moist), 내부마찰각 MPM_FRICTION_DEG.
#   안식각 [SPEC 문헌]: 건조 모래 30~35°, 축축한 모래 40~45°(겉보기 점착력이 경사를 세운다). 중간은 그 사이.
#   토량환산계수 L [SPEC 표준품셈 토량환산계수]: 모래 1.10~1.20, 보통 흙 1.20~1.30.
#   흙–강판 마찰각 δ = atan(MPM_BUCKET_FRICTION) = 25°.
REAL_SOIL_MATERIALS: dict[str, dict] = {
    "dry": dict(density=MPM_DRY_DENSITY, cohesion_pa=0.0, friction_deg=MPM_FRICTION_DEG, repose_deg=33.0, swell=1.12),
    "default": dict(density=MPM_DENSITY, cohesion_pa=MPM_COHESION_PA, friction_deg=MPM_FRICTION_DEG, repose_deg=38.0,
                    swell=1.15),
    "moist": dict(density=MPM_MOIST_DENSITY, cohesion_pa=MPM_MOIST_COHESION_PA, friction_deg=MPM_FRICTION_DEG,
                  repose_deg=45.0, swell=1.20),
}
REAL_SOIL_WALL_FRICTION_DEG: float = float(np.degrees(np.arctan(MPM_BUCKET_FRICTION)))   # [TODO] 흙–강판 δ
REAL_SOIL_RAKE_CLIP_DEG = (30.0, 110.0)             # [SIM] 날 경사각 ρ 범위 (0° 쪽 = 판으로 미끄러지기 → 쐐기식이 cot ρ 로 커진다,
                                                    #   110° 넘으면 쐐기 없음). 버킷 날의 굴착 경사는 보통 30~60°
REAL_SOIL_NORMAL_RATIO: float = 0.2                 # [SPEC 문헌] 굴착 저항 법선/접선 ψ (Fedorov·Zelenin 0.1~0.45), 흙 밖으로
REAL_SOIL_MAX_DEPTH_M: float = 0.15                 # [SIM] 쐐기식에 넣는 절삭 깊이 상한 (버킷 깊이 ≈ 0.12 m)
REAL_SOIL_RING_M: float = 0.03                      # [SIM] 절삭 깊이 기준면 = 버킷 앞·뒤(팔 방향) 이만큼 안의 흙 높이
REAL_SOIL_PUSH_R_M: float = 0.06                    # [SIM] 밀린 흙(등으로 밀기·넘침)을 쌓는 버킷 둘레 고리 폭 (옆 포함, 가까울수록 많이)
REAL_SOIL_AHEAD_WEIGHT: float = 5.0                 # [SIM] 기준면 평균에서 움직이는 쪽(앞) 무게 = 1 + 이 값 × 그 쪽 성분
REAL_SOIL_SPEED_EPS_M_S: float = 0.01               # [SIM] 저항 = FEE × v / (v + ε) — 멈추면 저항이 사라진다(정지 마찰 없음)
REAL_SOIL_FORCE_ALPHA: float = 0.3                  # [SIM] 버킷에 거는 힘 저역통과 (물리 step 당)
REAL_SOIL_SEPARATE_V_M_S: float = 0.01              # [SIM] 소산 조건: 작용점이 흙에서 떨어지는 속도가 이 이상이면 그 쪽 힘 성분 0
                                                    #   (흙은 밀어내지 않는다 — 양의 일 금지), 아래는 비례
REAL_SOIL_CONTACT_TOL_M: float = 0.005              # [SIM] 버킷 아랫면 − 그 밑 흙 ≤ 이 값이면 접촉 (저항 그대로)
REAL_SOIL_CONTACT_BAND_M: float = 0.010             # [SIM] 틈이 tol 에서 tol + 이 값까지 늘면 저항이 0 으로 준다 (켜고 끄기 대신)
REAL_SOIL_LATERAL_MIN: float = 0.2                  # [SIM] 옆판 저항은 날끝 명령 속도의 옆 성분이 이 비율 넘을 때만 (선회 명령)
REAL_SOIL_PASSIVE_V_M_S: float = 0.02               # [SIM] 레버가 안 미는데 접촉한 버킷이 이 속도 넘게 내려가면 실측 속도로 받친다
# 담기(12-10, 사용자 "버킷을 고체로 — 윗부분(입)으로만 흙이 들어오게"): 버킷 = 입만 열린 고체. 깎인 흙 중 입 넓이 × 잠긴
# 입 비율 × 입 법선 방향 실측 속도 × dt 만 담고 나머지는 밀린다 (soil_height._mouth_intake). 예전 REAL_SOIL_MOUTH_IN_COS 0.1
# (입 방향 · 움직임 > 0.1 이면 옆모습 전체가 깎은 흙을 다 담음)은 묻힌 버킷을 거의 옆으로 쓸어도 가득 채워 지웠다.
REAL_SOIL_HOLD_DEG = (50.0, 140.0)                  # [SIM] 입 법선이 위에서 이 각 이하면 가득 담고, 이 각에서 다 쏟는다(사이는 직선)
REAL_SOIL_SPILL_RATE: float = 3.0                   # [SIM] 담을 수 있는 양을 넘으면 초당 버킷 용량 × 이 비율로 쏟는다
# 고봉·흘림(11-25 사용자 "실제로는 흙이 버킷 위로도 쌓이고, 옮기다 떨어뜨리기도 한다"): 버킷은 평적 용량(옆모습 × 안쪽 폭)
#   위에 입 직사각형을 덮는 안식각 경사의 고봉까지 담는다(soil_height.BucketGeom.heap_volume — 건조 +0.20 · 중간 +0.25 ·
#   축축 +0.32 L = 평적의 1.14 ~ 1.21 배, ISO 7451 산적 1:1 이면 1.21 배). 고봉은 겉보기 중력(g − 흙 가속도)에 대해 입이
#   기울면 1 − sin²θ / sin²φ 만 남고 나머지는 입의 아래쪽 가장자리로 흘러내린다 → 선회 시작·멈춤, 급한 붐 조작에서 떨어진다.
REAL_SOIL_ACC_TAU_S: float = 0.05                   # [SIM] 담긴 흙 가속도(위치 두 번 차분) 저역통과 시간 상수 — 물리 60 Hz 떨림 거르기
REAL_SOIL_ACC_MAX_G: float = 2.0                    # [SIM] 가속도 크기 상한 (× g) — 충돌 순간 튐이 버킷을 비우지 않게
REAL_SOIL_SPILL_R_M: float = 0.05                   # [SIM] 쏟은 흙이 떨어지는 원 반경 (입술 아래, 가운데가 많이)
REAL_SOIL_SPILL_MAX_RISE_M: float = 0.010           # [SIM] 쏟을 때 한 칸이 한 step 에 솟는 상한 (넘는 양은 버킷에 남아 다음 step 에).
                                                    #   반경 5 cm 원뿔이면 한 step 26 mL = 가득 찬 버킷을 ≈ 1 s 에 쏟는다 (4 mm 면 2.5 s 넘게 걸렸다)
REAL_SOIL_RELAX_ITERS: int = 4                      # [SIM] 물리 step 당 안식각 완화 반복 (한 번에 넘친 경사의 절반을 옮긴다).
                                                    #   1 이면 가득 찬 버킷이 미는 흙이 1~2 cm 폭 날개로 섰다(11-20 GUI)
# 절토(cut) 씬: 굴착기 앞에 흙 더미. 땅은 터파기와 같은 REAL_SITE_GROUND(원지반 z 0 아래 0.20 m 까지 흙, 굴착기 밑 pad
#   단단 — 11-24 까지는 원지반 전체가 단단해 더미만 팠다). 목표면은 원지반 z 0. 더미는 모든 프리셋 안식각보다 낮은
#   32° 로 쌓아 처음부터 안정. 위는 둥근 직사각형(반경 = 반폭; top_len = 2 × 반폭이면 원 → 둥근 봉우리, 둘 다 0 이면 원뿔).
#   11-23 (사용자 "10 스쿱 이내로 펄 수 있는 양 — 원뿔 모양으로"): 발치 0.28 m(궤도 앞끝 0.23 m 에서 5 cm) · 높이 0.14 m ·
#   32° 원뿔(밑 반경 0.224 m, 꼭짓점 x 0.50 m) → 7.36 L [SIM], x 0.30 ~ 0.71 m · y ±0.21 m. 부풀면 ≤ 8.8 L(L 1.20)
#   = 버킷(1.47 L) 가득 6 번 · GUI 한 번 평균 1.23 L 로 7~8 번, 덤프 상자(9.7 L) 하나에 다 들어간다.
#   (처음 11-21: 발치 0.40 · 높이 0.20 · 위 0.25 × ±0.20 m = 86.8 L, 먼 발치 1.29 m 로 날끝이 못 닿는 흙이 많았다.
#    11-23 오전: 실측 soilbox 앞 더미(31 L)에 맞춘 높이 0.15 · 위 원 반경 0.12 m = 29.1 L — 버킷 20 번 넘게 걸렸다.)
REAL_CUT_SITE: dict = dict(toe_x=0.28, height=0.14, slope_deg=32.0, top_len=0.0, top_half_width=0.0)
# 터파기(trench) 씬: 평지(z = 0) 를 depth 까지 팔 수 있다(그 아래는 단단한 바닥). 굴착기 밑 pad 는 단단(못 판다) — REAL_SITE_GROUND.
#   목표 = 폭 0.16 m(버킷 12 cm + 여유) × 길이 0.37 m × 깊이 target_depth 를 팔 평면 위에. 날끝 도달: z −0.20 에서 x 0.06~0.78 m.
#   target_depth 0.12 m(사용자 11-21, 처음 0.20 = 바닥과 같아 목표보다 깊게 팔 수 없었다) < depth 0.20 m(파낼 수 있는 깊이)
#   → 목표보다 8 cm 더 팔 수 있어 과굴착이 생길 수 있다(작업 모니터 파랑).
REAL_TRENCH_SITE: dict = dict(REAL_SITE_GROUND, target_depth=0.12, target_x=(0.33, 0.70), target_half_width=0.08)
# 터파기 덤프 상자(사용자 11-21 "흙을 투하할 수 있는 상자 … 덤프트럭의 상자 모양 … 터파기 장소로부터 45도 회전"): 위가 열린
#   직사각형 적재함(트럭은 없다). 안치수 = 덤프트럭 적재함 비율(24 t 급 5.2 × 2.3 × 1.25 m: 길이/폭 2.3, 높이/폭 0.54)을
#   부피에 맞게 키운 것 — 터파기 목표(0.37 × 0.16 × target_depth = 7.1 L, 원지반)가 가장 많이 부푼 흙(L 1.20)으로 8.5 L →
#   안치수 0.44 × 0.20 × 0.11 m = 9.7 L(벽 높이까지, 14 % 여유). (모형 1:14.5 로 줄인 진짜 적재함은 4.9 L 라 모자란다.)
#   놓는 곳: 선회축에서 터파기 목표(방위 0°) 기준 왼쪽 45°(운전석 쪽, U 키), 중심 반경 0.55 m. 긴 변 방향 = 방위 +
#   yaw_offset_deg: 0 = **반경 방향**(11-23 사용자 "선회해서 덤프할 때 방향과 일직선" — 트럭이 굴착기 쪽으로 후진해 선 자세,
#   뒷문이 굴착기 쪽, 붐 길이만 바꿔 상자 앞뒤로 나눠 쏟는다; 11-21 처음엔 하부 앞뒤(x)와 나란히 = −45). 상자 안 흙은 상자
#   좌표 격자라 벽이 칸 경계(돌아가 있어도 정확히 막힌다). 앞(먼 쪽) 벽은 운전석 보호판처럼 3 cm 높고 위에 바깥으로 4 cm 차양.
#   상자는 지면(z 0) 위에 놓인 고정 물체(PhysX 정적 콜라이더: 바닥판·벽).
REAL_DUMP_BOX: dict = dict(azimuth_deg=45.0, radius=0.55, inner_len=0.44, inner_w=0.20, inner_h=0.11, wall=0.01,
                           floor_t=0.005, front_extra_h=0.03, canopy=0.04, yaw_offset_deg=0.0)
REAL_DUMP_BOX_COLOR = (0.40, 0.42, 0.45)            # [보기] 적재함 강판 (회색 — 노란 굴착기·흙과 구분)
REAL_SOIL_COLOR = (0.47, 0.36, 0.25)                # [보기] 흙 (흐트러진 흙은 조금 밝게)
REAL_SOIL_LOOSE_COLOR = (0.60, 0.48, 0.35)
# ── 작업 모니터(머신 가이던스, teleop_real 옆 창 — excavator_core.guidance) ──────────────────────────────────
#  실기 3D 머신 가이던스(운전석 옆 모니터)처럼 목표면(설계면)과 지금 흙·버킷 날끝을 옆모습·평면도·라이트바로 비교한다.
REAL_GUIDE_ON_GRADE_M: float = 0.010                # [SIM] 날끝이 목표면 ± 이 안이면 '목표면'(초록). 실기 MG 흔한 허용 ±3 cm ÷ 14.5
                                                    #   ≈ 2 mm 지만 흙이 1 cm 칸이고 키보드 조작이라 1 cm
REAL_GUIDE_BAR_STEPS_M = (0.010, 0.030, 0.060)      # [보기] 라이트바 칸 경계 (목표면 위·아래 대칭, 칸 7 개)
REAL_GUIDE_CUTFILL_FULL_M: float = 0.10             # [보기] 평면도 깎기(빨강)·메우기(파랑) 색이 가장 진해지는 차이
REAL_GUIDE_PROFILE_VIEW = dict(s=(-0.30, 1.05), z=(-0.28, 0.62), px_per_m=230.0)   # [보기] 옆모습: 선회축에서 팔 방향 거리·높이
REAL_GUIDE_PLAN_VIEW = dict(x=(-0.35, 1.00), y=(-0.55, 0.55), px_per_m=150.0)      # [보기] 평면도: 하부 좌표(위 = 앞)
