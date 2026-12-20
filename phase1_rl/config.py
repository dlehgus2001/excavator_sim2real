"""
phase1_rl/config.py — **1차 연구(절토 학습 2계층 RL) 하이퍼파라미터 전부.** 고칠 곳은 여기 하나다.

명세서: `Phase1_IsaacLab_RL_Spec.md`. 기계·흙 물리 상수(실기 모형 1:14.5 기하·유압·흙 프리셋)는 계속
`excavator_core/interface.py`(`I.REAL_*`)에서 읽는다 — 여기엔 **학습이 고르는 값**(보상 가중치·PPO·신경망·
지형 랜덤화 범위·단계 전환 기준)만 둔다. 출처 태그는 interface 와 같다: [SPEC] 명세서 값, [SIM] 시뮬 판단, [TODO] 튜닝 대상.

고치는 법
  1. 이 파일의 기본값을 바로 고친다 (가장 쉬움).
  2. 실행 때 덮어쓰기: `--set low_ppo.learning_rate=1e-4 --set reward_low.w_f=2.0`
  3. JSON 파일: `--config my_cfg.json` ({"low_ppo": {"learning_rate": 1e-4}, ...} 처럼 일부만 써도 된다)
값을 바꾸면 체크포인트 폴더의 config.json 에 실제 쓴 값이 남는다.

단위: 길이 m, 시간 s, 각도 rad (이름이 _deg 면 도). 지형 오차 E 의 단위는 E_UNIT(아래) 참고.
"""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field


# ─────────────────────────────────────────────────────────────────────
#  시뮬레이션 (주기·병렬 수·백엔드)
# ─────────────────────────────────────────────────────────────────────
@dataclass
class SimCfg:
    backend: str = "torch"          # "isaaclab" = Isaac Lab PhysX 굴착기(명세서 기본 학습) | "torch" = 순수 torch 근사(빠른 디버깅·테스트)
    soil_model: str = "height"      # "grid" = main-2 soil_grid (Warp GPU 1 cm 격자, teleop_real --site 와 같은 흙·궤도–흙 접촉·트럭,
                                    #   12-13 사용자 "학습 흙·굴착기를 이거로") — 물리 60 Hz (I.PHYSICS_HZ) × 3 = 제어 0.05 s,
                                    #   분석 격자 terrain.grid_n_soil 칸 1 cm, 밸브 = WorksiteValves, 드라이브 = hydraulics.WORKSITE_*.
                                    # "height" = 예전 torch 높이맵 흙 (12-09 ~ 12-11 체크포인트·테스트). 새 학습(train_phase1)은 grid
    num_envs: int = 1024            # [SPEC] 1,000+ 병렬 환경 (Isaac Lab 은 VRAM 에 맞춰 줄인다)
    device: str = "cuda:0"
    physics_dt: float = 0.01        # [SPEC] 액추에이터 100~200 Hz → 100 Hz (실기 밸브 명령 주기 I.REAL_CMD_HZ 와 같다)
    decimation: int = 5             # [SPEC] 하위 정책 20 Hz = 0.05 s = physics_dt × decimation
    soil_every: int = 1             # 흙(높이맵) 갱신 주기 (물리 step 수). 1 = 매 물리 step
    soil_relax_iters: int = 2       # 흙 step(물리 step) 마다 버킷 둘레 창 안식각 완화 반복 (12-10: 예전 제어 step 당 2 회는
                                    # 텔레옵(물리 step 당 4 회)의 1/10 이라 밀린 흙이 높게 서 옆 저항이 컸다. 2 와 4 의 텔레옵 대조
                                    # 결과가 같아 2 — 1024 env 제어 step 194 → 245 ms, 4 면 284 ms)
    soil_relax_window: int = 24     # 그 창 (칸, 24 × 1.56 cm = 0.37 m — 버킷 0.18 m + 밀린 흙 고리 0.06 m 양쪽)
    relax_iters: int = 0            # 제어 step 끝에 더 하는 완화 반복 (relax_window 창, 예전 체크포인트 설정은 2)
    relax_window: int = 40          # 버킷 둘레 완화 창 (칸, 40 × 1.56 cm = 0.62 m)
    full_relax_every: int = 10      # 이 제어 step 마다 격자 전체도 완화 1 회 (창 밖으로 흘러야 할 흙)
    seed: int = 0
    headless: bool = True

    @property
    def control_dt(self) -> float:
        return self.physics_dt * self.decimation


# ─────────────────────────────────────────────────────────────────────
#  지형 격자 · 랜덤화 (학습 = 절토만)
# ─────────────────────────────────────────────────────────────────────
@dataclass
class TerrainCfg:
    grid_n: int = 128               # [SPEC 예] 원본 지형 격자 128 × 128 (흙·보상·RMSE 는 이 해상도)
    extent_m: float = 2.0           # 선회축 중심 정사각형 한 변 (날끝 지면 도달 0.9 m + 여유) → 칸 1.56 cm
    grid_n_soil: int = 192          # soil_model "grid": 분석 격자 = soil 격자(1 cm)에서 잘라 낸 192 × 192 칸 (±0.96 m, high_obs_n 배수)
    high_obs_n: int = 64            # [SPEC] 상위 관측 64 × 64 (평균 풀링)
    low_obs_n: int = 32             # [SPEC] 하위 관측 32 × 32 (회전 정렬·전방 크롭)
    low_r_min_m: float = 0.05       # [SPEC R_min] 하위 크롭: 선회축에서 앞으로 (실기 지면 날끝 도달 ≈ 0.06 m)
    low_r_max_m: float = 0.95       # [SPEC R_max] (지면 날끝 도달 ≈ 0.90 m + 여유)
    low_half_width_m: float = 0.30  # [SPEC 좌우 여유] 크롭 반폭
    bucket_window: int = 28         # 버킷–흙 계산 창 (칸). 버킷 대각 0.21 m + 밀린 흙 고리 0.06 m 를 덮어야 한다
    # ── 절토 더미 랜덤화 (사용자 12-09: 더미 모양·흙 재질·더미 위치를 굴착 가능 범위에서) ──
    n_mounds: tuple = (1, 3)        # 더미 개수 범위
    mound_height_m: tuple = (0.03, 0.16)    # [SPEC] 높은 흙더미 (터파기 깊이 0.12 상당 이상까지). ⚠️ 꼭대기는 흙 띠(soil_clear_r_m 0.50 ~
                                            # reach_r_m 0.85) 양쪽 30° 깎기로 0.175·tan 30° = 0.101 m 를 못 넘는다 (12-13, 그 전 0.35 땐 0.144)
    mound_slope_deg: tuple = (18.0, 34.0)   # 경사 (모든 흙 안식각 33~45° 이하 → 처음부터 안정. 더 가파르면 완화가 깎는다)
    mound_aspect: tuple = (0.6, 1.6)        # 타원 장단비 (비대칭 봉우리)
    mound_skew: tuple = (0.6, 1.4)          # 앞·뒤 경사 비 (비대칭)
    mound_top_m: tuple = (0.0, 0.12)        # 위 평평한 부분 반경
    mound_r_m: tuple = (0.55, 0.75)         # 더미 중심의 선회축 거리 (굴착 가능 범위 안). 12-11: 0.30 → 0.40, 12-13: → 0.55 (아래 clear 와 함께)
    design_noise_m: tuple = (0.0, 0.03)     # 절토 목표면 높이 범위 (12-11 사용자 — 목표면이 늘 z 0 이면 목표면 맵 채널이 상수라 쓰는 법을
                                            # 못 배운다). 매끄러운 무작위 면: design_smooth_m 간격 굵은 격자의 무작위 값을 bicubic 보간,
                                            # 지형마다 진폭 U(0, 폭)·기준 높이를 이 범위 안에서 (거의 평평 ~ 3 cm 굴곡). 지금 흙 표면보다 위로는
                                            # 두지 않는다 (흙 없는 땅 = 0 그대로 — 아니면 맨땅 전체가 과굴착·구역 밖 흙). (0, 0) = 예전 z 0.
                                            # 처음엔 칸마다 따로 뽑았다 — 버킷(폭 12 cm)으로 못 맞추는 1.6 cm 요철이라 바꿨다 (사용자 12-11)
    design_smooth_m: float = 0.30           # 목표면 굴곡 간격 (굵은 격자 칸, ≈ 버킷 폭 2.5 배)
    soil_clear_r_m: float = 0.50            # 흙은 선회축에서 이 거리 밖부터 (안쪽은 같은 경사로 걷어낸다). 12-11 사용자 "더미가 굴착기에
                                            # 너무 가깝다": 예전엔 받침(pad) 둘레만 걷어내 81 % 지형에서 흙(> 5 mm)이 0.30 m 안 → 0.35.
                                            # 12-13 사용자 "가까운 더미를 파면 흙이 굴착기 바로 앞에 떨어져(부풀어) 오차가 늘고, 거긴 너무
                                            # 가까워 못 판다" → 0.50. 측정(lab13 정책·grid·이어 파기, 지형이 끝날 때 남은 흙, 정체 종료):
                                            # 0.35 이면 0.35 ~ 0.45 m 흙이 처음 0.67 → 0.85 L 로 늘었다(안 파이고 쌓임), 0.45 면 0.40 ~ 0.50 m
                                            # 0.11 → 0.30 L, 0.50 이면 0.45 ~ 0.50 m 0 → 0.06 L. 받침 앞끝 x 0.27 m
    mound_az_deg: float = 40.0              # 더미 중심 방위 |θ| ≤ 이 값 (앞 작업 구역)
    reach_r_m: float = 0.85                 # 이보다 먼 흙은 경사로 깎아 낸다 (날끝 지면 도달 0.90 m 안)
    thin_layer_prob: float = 0.25           # [SPEC] 1~2 cm 마무리 박층 지형 확률
    thin_layer_m: tuple = (0.01, 0.02)
    nominal_prob: float = 0.10              # cut_nominal 과 같은 형상의 더미가 나올 확률 (목표면·물성·트럭 방위는 학습 분포)
    soil_materials: tuple = ("dry", "default", "moist")   # [SPEC 5.1.3] 흙 프리셋 (I.REAL_SOIL_MATERIALS) 사이를 보간
    soil_jitter: float = 0.15               # 프리셋 값에 곱하는 ±비율 (밀도·점착력·마찰각·안식각 각각)
    # ── 배토 상자(덤프트럭 적재함) 방위 랜덤화 [SPEC 5.1.2] ──
    dump_radius_m: float = 0.55             # [SPEC R_dump] = I.REAL_DUMP_BOX 반경
    dump_az_abs_deg: tuple = (60.0, 180.0)  # 좌·우·후방 원호 |θ_dump| (작업 구역 ±40° + 상자 반폭과 안 겹치게)
    eval_dump_az_deg: float | None = None   # 평가 고정 방위 (None = 검증 세트 시드로 랜덤)
    validation_size: int = 32               # [SPEC 5.3] 고정 검증 세트 지형 수
    validation_seed: int = 12345


# ─────────────────────────────────────────────────────────────────────
#  지형 오차 E (상·하위 공통) — 명세서 4.2
# ─────────────────────────────────────────────────────────────────────
E_UNIT = 1e-5   # m⁴ = (1 L × 1 cm). E = Σ_cells A·[w_u·max(0,ΔH)² + w_o·max(0,−ΔH)²] / E_UNIT


@dataclass
class ErrorCfg:
    w_under: float = 1.0            # [SPEC w_u] 덜 판 흙 (ΔH > 0)
    w_over: float = 4.0             # [SPEC w_o] 과굴착 (ΔH < 0), w_o > w_u (3~5 배)
    norm: str = "squared"           # [SPEC] "squared" (명세서) | "abs" (Σ|ΔH|·A — 흙을 펴기만 해선 줄지 않는다)
    # ⚠️ squared 는 흙을 밀어 넓게 펴기만 해도 E 가 준다(높이²의 합). 보상 해킹이 보이면 "abs" 로 바꿔 본다.
    work_tol_m: float = 0.005       # RMSE·완료 판정 구역 = |H0 − H_BIM| > 이 값인 칸을 아래만큼 넓힌 곳
    work_margin_m: float = 0.05


# ─────────────────────────────────────────────────────────────────────
#  하위 정책 π_low — MDP (명세서 4.2)
# ─────────────────────────────────────────────────────────────────────
@dataclass
class LowTaskCfg:
    action_history: int = 1         # [SPEC] 직전 행동 a_{t−1} (2~3 이면 최근 여러 step)
    scoop_timeout_s: float = 15.0   # 스쿱 제한 시간 (타임아웃 종료)
    enter_depth_m: float = 0.005    # '지면 아래 진입' 판정: 날끝이 흙 표면보다 이만큼 아래
    clear_height_m: float = 0.03    # [SPEC h_clear] 정상 이탈: 날끝이 흙 표면 + 이 높이 이상
    tilt_limit_deg: float = 15.0    # [SPEC θ_limit] 차체 피치·롤 한계 (넘으면 실패 리셋)
    slide_limit_m: float = 0.02     # [SPEC d_limit] 차체 밀림 한계
    speed_limit_m_s: float = 2.0    # 차체 속도 폭주(날아감) 판정
    lift_limit_m: float = 0.06      # 차체(선회축 바닥점) 들림 한계 — 15° 기울기에서 뒤 궤도 끝 기준 ≈ 0.05 m 보다 크게
    goal_sigma_deg: float = 15.0    # Step 1·3: θ_goal = 남은 흙 방향 + N(0, σ)
    goal_uniform_prob: float = 0.3  # Step 1: 이 확률로 θ_goal 을 ±goal_max_deg 에서 고르게 (흙 방향과 무관 — 사용자 12-10).
                                    # 흙 방향만 주면 하위가 지시를 안 읽어도 됐다 (반사실 시험 기울기 0.04)
    obs_abs_swing: bool = False     # 하위 actor 관측에 절대 선회각을 넣나 (사용자 12-10: 뺀다 — 방향은 Δθ_goal 로만 안다).
                                    # 넣으면 더미가 늘 정면 ±40° 라 "정면으로 돌다 흙이 보이면 멈춤" 으로 지시를 무시했다.
                                    # 예전 체크포인트는 True (Phase1Cfg.from_checkpoint)
    start_near_dump_prob: float = 0.5   # Step 1·3: 시작 선회각을 배토 방위로 (배토 직후 상황) 둘 확률
    global_obs_n: int = 64          # 하위 전용 전체 맵 한 변. 캐빈 정면 정렬, 현재·설계 높이 두 장. 0이면 전방 맵만 사용
    goal_max_deg: float = 60.0      # [SPEC θ_max] 상위 출력 범위 ±θ_max
    goal_soil_only: bool = True     # Step 1·3 학습 θ_goal 을 흙이 있는 방위에서만 (12-11 사용자): 지시 ±goal_soil_half_deg 부채꼴
                                    # (선회축 low_r_min_m ~ low_r_max_m) 안 흙 ≥ goal_soil_min_l. 예전엔 ±θ_max 고르게 뽑은 30 % 의
                                    # 25 %·흙 방향 + 잡음의 4 % 가 빈 땅이었다 (학습 지시의 ≈ 10 % — 따르면 팔 흙이 없고 안 따르면
                                    # 지시 묶음으로 파는 보상 0). 흙 있는 방위 폭은 ±60° 안 중앙 82° 라 지시는 여전히 고루 퍼진다.
                                    # 흙 있는 방위가 없으면 예전처럼 뽑는다
    goal_soil_half_deg: float = 10.0
    goal_soil_min_l: float = 0.15   # 버킷 평적 1.47 L 의 ≈ 10 %
    imu_noise_deg: float = 0.0      # actor 피치·롤(IMU) 측정 잡음 표준편차 (도). 실기 IMU 사양으로 [TODO]
    empty_exit_continue: bool = True    # Step 1·3 (low 모드): 빈 버킷(dump.min_fill 미만)으로 정상 이탈하면 지형·자세를 그대로 두고 새 지시로
                                    # 다음 스쿱 (hrl 에서 배토를 건너뛰고 그 자리에서 이어 가는 것과 같은 시작 상태를 하위가 배우게, 12-11)
    continue_terrain: float = 0.0   # Step 1·3 (low 모드): 흙을 담고 정상 이탈하면 이 확률로 지형을 그대로 두고 다음 스쿱 (12-13 사용자 —
                                    # Step 1 이 첫 스쿱(새 더미)만 배워 낮아지고 흐트러진 더미·마무리 평탄화가 부족했다). 버킷 흙은 실어 보낸
                                    # 것으로 센다(배토 동작은 건너뜀), 자세는 리셋 때처럼 준비 자세(배토 방위 시작 확률 그대로), 새 지시.
                                    # 지형을 새로 뽑는 때: 완수(high_task.done_rmse_m·done_outside_m3) · 이 지형 스쿱 high_task.max_scoops ·
                                    # 연속 무진전 high_task.stall_scoops · 실패·시간 초과. 빈 버킷 이탈도 이 계수기에 센다(Task._continue_masks).
                                    # 0 = 예전(흙을 담은 정상 이탈마다 새 지형)


@dataclass
class LowRewardCfg:
    mode: str = "common"            # "common" = 명세서 공통 보상 | "fill_time" = 비교용 작업별 보상(충전량·사이클 시간)
    stroke_m: float = 0.20         # 상·하위 공통. 버킷 폭으로 이 길이만큼 긁을 때의 유효 잔토를 방향별로 추정
    finish_layer_m: float = 0.01   # 설계면 위 이 두께는 정밀 평탄화 대상으로 남긴다
    bulk_fraction: float = 0.5     # 한 구간의 유효 잔토가 버킷 평적의 이 비율에 도달하면 대량 굴착을 우선
    w_g: float = 0.10               # [SPEC w_g] 지형 오차 감소 (E 단위 1 L·cm 당)
    w_f: float = 1.0                # [SPEC w_f] 정상 이탈 시 V_fill (버킷 평적 용량으로 나눈 값) — 가득 = 1
    w_d: float = 0.0                # [SPEC w_d] 매 step (Δθ_goal)² rad². 12-10 사용자: 0 — 아래 진입 벌점으로 바꿨다
                                    # (예전 0.002 는 30° 어긋나도 스쿱당 ≈ 0.04 = 점수의 2 % 라 무시됐고, 트럭 쪽에서 돌아오는
                                    # 동안의 피할 수 없는 벌점이 섞였다)
    w_entry: float = 1.0            # 흙에 처음 들어가는 순간 한 번: w_entry × (max(0, |Δθ_goal| − tol) / scale)²
    entry_tol_deg: float = 10.0     #   허용 각 (이 안은 0 — 지시 근처에서 흙 좋은 자리를 고를 자유)
    entry_scale_deg: float = 20.0   #   tol + scale (= 30°) 어긋나면 w_entry (= 가득 채움 보상 w_f 와 같은 크기)
    entry_cap: float = 1.0          #   벌점 상한 = w_entry × 이 값 (12-10: 상한이 없으니 학습 초기 아무 데나 박은 진입이 −6 ~ −10 을 받아
                                    #   "흙에 안 들어가고 버티기" 로 굳었다 — lab3 54 반복 정상 이탈 0, 엔트로피 3.7 → −0.2)
    entry_warmup_iters: int = 100   #   커리큘럼: 하위 반복 이 수까지 진입 벌점 0 (먼저 파는 법 — lab2 는 ≈ 75~100 반복에 이탈 ≈ 1)
    entry_ramp_iters: int = 100     #   그 뒤 이 반복 동안 0 → 1 로 선형 (검증 점수는 늘 전부 켠 값으로 잰다)
    goal_gate: bool = True          # 파는 보상(채움·지형 개선)을 지시 방위에 묶는다 (12-11 사용자). 이 스쿱 흙 진입 순간의 |Δθ_goal| 이
                                    #   entry_tol_deg 안이면 1, goal_gate_zero_deg 에서 0 (선형), 진입 전엔 지금 |Δθ_goal| 로.
                                    #   이게 없으면 지시를 무시하고 흙으로 가는 게 이득이었다: 진입 벌점 상한 1 < 파는 보상 ≈ 2
                                    #   (lab4 200 반복 반사실 기울기 0.06). 지형을 망친 몫(음의 ΔE)은 묶지 않는다
    goal_gate_zero_deg: float = 30.0
    w_p: float = 0.5                # [SPEC w_p] 피치²·롤² (rad²) + |v_base|² (m/s)²
    pitch_soft_deg: float = 2.0     # 차체 |피치| 가 이 각을 넘는 부분에 w_pitch_over 벌점을 더한다 (12-13 사용자 "2° 까지는 지금처럼,
    w_pitch_over: float = 10.0      # 넘으면 세게"). step 마다 −w_pitch_over·(|피치| − 2°)² (rad²). 초당(× 20): 3° 0.06 · 5° 0.55 ·
                                    # 8° 2.2 · 14° 8.8 — w_p 몫(5° 0.08/s)·시간 벌점(0.02/s)보다 훨씬 크다. 0 = 끔
    pitch_over_warmup_iters: int = 200   # 커리큘럼 (12-14 사용자 "처음부터 세니 학습이 잘 안 된다"): 하위 반복 이 수까지 0,
    pitch_over_ramp_iters: int = 100     #   그 뒤 이 반복 동안 0 → 1 선형 (200 → 300). 검증 점수는 늘 전부 켠 값
    w_t: float = 0.02               # [SPEC w_t] 시간 (× Δt)
    w_s: float = 0.002              # [SPEC w_s] ‖a_t − a_{t−1}‖²
    r_fail: float = 2.0             # [SPEC r_fail] 전복·밀림 실패 벌점
    r_timeout: float = 1.0          # 스쿱 시간 초과 벌점 (12-10 사용자). > 0 이면 시간 초과 = 과제 실패(종료, bootstrap 안 함).
                                    # 0 이면 예전처럼 벌점 없이 V(마지막 관측) 로 bootstrap — 그땐 공중에서 15 s 버티기가 스쿱당
                                    # ≈ −0.3 뿐이라 "흙에 안 들어가기" 함정에 4 번 중 3 번 굳었다 (lab3·check_entry·abl_C·abl_Cold).
                                    # r_fail 보다 작게: 같거나 크면 일부러 넘어져 빨리 끝내는 쪽이 낫다
    reward_clip: float = 10.0       # 수치 폭발 대비 step 보상 절대값 상한 (명세서: 벌점 클리핑)


# ─────────────────────────────────────────────────────────────────────
#  상위 정책 π_high — MDP (명세서 4.1)
# ─────────────────────────────────────────────────────────────────────
@dataclass
class HighTaskCfg:
    max_scoops: int = 40            # 최대 스쿱 → time_out ([SPEC] 20~25, 12-13 사용자 40 — 마무리 평탄화까지. Step 1·3 이어 파기의 지형당
                                    # 최대 스쿱도 이 값). 예전 체크포인트를 --resume 하면 그 설정(25)이라 --set high_task.max_scoops=40
    stall_scoops: int = 3           # [SPEC] 연속 무진전 스쿱 → 종료
    stall_eps: float = 0.5          # ΔE ≤ 이 값 (E 단위)이면 무진전. 평탄화 성공 이탈(순개선 ≥ 5 mL × 1 cm, 배토 뒤에도 남음)은 진전 (12-15)
    done_rmse_m: float = 0.01       # [SPEC ε] 작업 구역 RMSE ≤ 이 값이면 완수
    done_outside_m3: float = 0.15e-3   # 그리고 작업 구역 밖에서 목표면을 벗어난 흙 ≤ 이 부피 (버킷 평적 1.47 L 의 ≈ 10 %)
    deterministic_low: bool = True  # Step 2: 얼린 하위 정책을 평균 행동으로 돌린다


@dataclass
class HighRewardCfg:
    w_e: float = 0.10               # [SPEC w_e] (E_before − E_after)
    w_bulk: float = 1.0             # 공통 보상. 지시 방향에서 실제로 제거·출하한 유효 물량의 추가 보상 상한
    w_c: float = 0.01               # [SPEC w_c] T_cycle (s)
    r_done: float = 5.0             # [SPEC r_done] 완수 보너스
    r_fail: float = 2.0
    mode: str = "common"            # "common" = 명세서 공통 보상 | "fill_time" = 비교용 작업별 보상 (reward_low.mode 와 함께 바꾼다)
    w_fill: float = 1.0             # fill_time: 사이클에 실어 보낸 흙 (평적 용량 단위)


# ─────────────────────────────────────────────────────────────────────
#  규칙/IK 배토 (명세서 3.1) — 학습 대상 아님
# ─────────────────────────────────────────────────────────────────────
@dataclass
class DumpCfg:
    clearance_m: float = 0.10       # [사용자 12-09] 버킷–밑 땅(상자 위면 벽 위끝) 거리 ≥ 이 값으로만 움직인다
    min_fill: float = 0.10          # 하위가 끝났을 때 버킷 채움(평적 용량 대비)이 이보다 적으면 배토하지 않는다 (12-11 사용자 — 빈 버킷으로
                                    # 트럭까지 갔다 왔다): 사이클을 그 자리에서 끝내고 상위가 바로 다음 지시를 낸다. 0 = 늘 배토
    guard_margin_m: float = 0.015   # 간격 가드가 이 여유만큼 일찍 붐을 올린다
    lookahead_s: float = 0.3        # 지금 관절 속도로 이 시간 뒤 자세의 간격도 본다 (선회 관성·밸브 지연)
    carry_pitch_rad: float = 2.9    # 실을 때 버킷 절대 피치 (붐+암+버킷): 입이 위 (입 법선–위 ≈ 27°, 흙 안 쏟음; 3.0 은 버킷 한계 밖)
    open_pitch_rad: float = 0.75    # 쏟을 때 절대 피치: 입 법선–위 ≈ 150° (붙드는 양 0) — 입술 가운데가 트럭 중앙 위
    kp: float = 3.0                 # 관절 P 제어 이득 (rad 오차 → 밸브 비율)
    min_cmd: float = 0.35           # 오차가 tol/2 넘으면 더하는 최소 명령 (밸브 데드존 넘기)
    tol_rad: float = 0.05
    swing_lead: float = 0.75        # 선회만: 오차에서 '지금 속도로 멈출 때까지 더 갈 각'(ω × valves.slew_stop_s × 이 값)을 빼고 레버를 정한다
                                    # (12-13 사용자 "IK 덤프에서 좌우로 왔다갔다" — 새 선회 밸브(두 단 τ 0.165 s)는 놓은 뒤 0.33 s 를 더 가
                                    # P + 최소 명령이 목표를 지나쳐 덤프 한 번에 방향이 10.7 번 바뀌었다, 예전 밸브 3.1).
                                    # 규칙 상·하위 torch 16 env 실측: 0.75 → 0.58 번(최대 2) · 1.0 → 1.2 ~ 1.4 번(최대 11) · 1.5 → 8.2 번. 0 = 예전 그대로
    phase_timeout_s: float = 6.0
    open_hold_s: float = 1.2


# ─────────────────────────────────────────────────────────────────────
#  신경망 (명세서 3.2) — CNN + MLP 단일 결합망, 비대칭 Critic (5.1.4)
# ─────────────────────────────────────────────────────────────────────
@dataclass
class NetCfg:
    cnn_channels: tuple = (32, 64, 64)
    cnn_kernels: tuple = (5, 3, 3)
    cnn_strides: tuple = (2, 2, 2)
    map_feat_dim: int = 64          # [SPEC] 지형 요약 벡터 64 차원
    actor_hidden: tuple = (256, 256, 128)    # Actor 뒷단 MLP 은닉층 (사용자 12-10)
    critic_hidden: tuple = (512, 256, 128)   # Critic 뒷단 MLP 은닉층 (사용자 12-10)
    activation: str = "elu"
    squash_mean: bool = True        # 행동 평균 = tanh(MLP 출력) ∈ (−1, 1) (사용자 12-10). 끄면 예전처럼 env 가 자르기만 한다 —
                                    # 12-10 pilot 에서 평균이 40~140 으로 튀어 행동이 늘 +1 로 잘리고 학습 신호가 끊겼다
    init_log_std: float = -0.5
    log_std_min: float = -1.5       # 행동 표준편차 하한 = e^−1.5 ≈ 0.22 (12-10 사용자). 예전 −5 에선 엔트로피가 50 반복 만에 3.6 → 0.1 로
                                    # 떨어져 행동이 ±1 끝에 붙은 채 굳었다 (평가·배포는 평균 행동이라 하한과 무관)
    critic_privileged: bool = True  # [SPEC 5.1.4] Critic 에만 정답 입력: 토양 물성 · 3 축 흙 반력 · 버킷 적재량 · 차체 밀림 속도
    map_scale_m: float = 0.10       # 높이맵 채널 ÷ 이 값 (≈ ±1)


# ─────────────────────────────────────────────────────────────────────
#  PPO (learning/ppo 알고리즘은 phase1_rl/ppo.py — 따로 고칠 수 있다)
# ─────────────────────────────────────────────────────────────────────
@dataclass
class PPOCfg:
    rollout_steps: int = 64         # [SPEC] 고정 64 step 마다 수집 정지 (하위). 상위는 transitions_per_update
    transitions_per_update: int = 4096   # [SPEC] 상위: 4,000~8,000 스쿱 모이면 갱신
    num_epochs: int = 5
    num_minibatches: int = 8
    global_microbatch: int = 2048   # 전체 맵 사용 시 이 수만큼 나눠 기울기를 누적한다. PPO 미니배치당 갱신은 한 번. 0은 분할 안 함
    learning_rate: float = 3e-4
    lr_schedule: str = "adaptive"   # "adaptive" (KL 맞춤) | "fixed"
    desired_kl: float = 0.01
    lr_min: float = 1e-5            # 적응 학습률 하한
    lr_max: float = 1e-3            # 적응 학습률 상한 (사용자 12-10: 1e-2 → 1e-3). 12-10 pilot 은 KL 이 작은 초반에 학습률이
                                    # 1e-2 근처까지 올랐다가 갱신 한 번에 KL 110 으로 튀어 정책이 망가졌다
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_param: float = 0.2
    value_loss_coef: float = 1.0
    clip_value: bool = True
    entropy_coef: float = 0.005
    max_grad_norm: float = 1.0
    normalize_advantage: bool = True


def _high_ppo():
    return PPOCfg(rollout_steps=0, transitions_per_update=4096, num_epochs=5, num_minibatches=4,
                  learning_rate=3e-4, gamma=0.95, gae_lambda=0.95, entropy_coef=0.002)


# ─────────────────────────────────────────────────────────────────────
#  3 단계 학습 절차 · 전환 기준 (명세서 5.2·5.3)
# ─────────────────────────────────────────────────────────────────────
@dataclass
class ProtocolCfg:
    step1_max_iters: int = 3000     # Step 1 하위 단독 최대 반복 (rollout 1 회 = 1 반복)
    step2_max_iters: int = 300      # Step 2 상위 최대 갱신 횟수
    step1_high_goal_frac: float = 0.0   # Step 1 θ_goal 중 얼린 상위 정책(평균 행동)이 내는 비율, 나머지는 sample_goal (12-13 사용자 —
                                    # 새 흙에서 하위를 처음부터, 지시는 예전 Step 2 상위가: train_phase1 --init-high 와 함께). 0 = 명세서 Step 1
    step1_min_iters: int = 0        # 이번 실행의 Step 1 이 이만큼 돌기 전엔 전환 기준을 채워도 Step 2 로 안 넘어간다 (12-13 — 이어 학습할 때.
                                    # 검증은 첫 스쿱 지형이라 이어 파기를 배우는 동안에도 바로 통과할 수 있다)
    step3_rounds: int = 3           # [SPEC] 교대 라운드 (통상 2~3)
    step3_low_iters: int = 500
    step3_high_iters: int = 100
    step3_rollback_drop: float = 0.10    # 최고 조합 대비 완수율 10%p 하락 또는 RMSE·생산성 모두 10% 이상 악화 시 복구
    validate_every: int = 50        # 반복마다 고정 검증 세트 평가
    high_val_max_steps: int = 0     # 상위 검증 한 번의 제어 step 상한 (0 = 최대 스쿱이 다 끝날 만큼)
    low_success_rate: float = 0.90  # [SPEC] 하위→상위: 정상 이탈 성공률 ≥ 90~95 %
    val_follow_goals: int = 4       # Step 1 검증 지시 추종 시험 (12-11 사용자 — 검증 지시가 흙 무게중심 방향뿐이라 지시를 무시해도
                                    # 검증이 좋았다): 지형마다 흙 있는 방위(low_task.goal_soil_*)에서 무작위 지시 이 수만큼 — 검증 시드로
                                    # 처음 한 번 뽑아 늘 같다. 남는 env 슬롯에서 돌려 시간은 거의 그대로. 점수·성공률은 지금처럼 무게중심
                                    # 지시 몫만 (예전 검증과 비교되게). 0 = 안 함
    val_mid_cases: int = 0          # 하위 검증에 더할 '이어 파던 지형' 수 (12-13 사용자 — 검증이 첫 스쿱 지형뿐이었다). 이어 파기
                                    # (low_task.continue_terrain) 중 스쿱을 시작하는 상태(지형·시작 선회각)를 남은 흙 E/E0 구간
                                    # val_mid_bins 마다 모아 이번 실행의 첫 하위 검증 때 구간마다 고르게 뽑아 고정 → 체크포인트에 저장해
                                    # 이어 학습해도 같은 세트. 하위 검증 점수·성공률(전환 기준)은 첫 스쿱 + 이 지형 전체, 따로도 기록.
                                    # 상위 검증은 첫 스쿱 지형 그대로. 0 = 첫 스쿱 지형만
    val_mid_bins: tuple = (0.0, 0.35, 0.7, 1.0)
    val_mid_after: int = 300        # 이어 파던 지형은 하위 누적 반복이 이 값 − validate_every 부터 모으고, 이 값 이후 첫 하위 검증 중
                                    # 구간마다 몫이 다 찬 때 고정 (못 채워도 + val_mid_wait 반복이면 있는 만큼). 12-13 사용자 "처음부터
                                    # 학습하면 50 반복 동안은 별 차이가 없다" — 첫 검증에 고정하면 거의 못 파는 정책의 지형뿐이다.
                                    # 고정 전 검증은 첫 스쿱 지형만이고, 고정하면 정체 기록을 비운다. Step 1 → 2 전환은 고정 뒤에만.
                                    # 이미 그 반복을 넘은 체크포인트에서 이어 가면 바로 모아 첫 검증에 고정 (예전과 같다)
    val_mid_wait: int = 200
    low_follow_slope: float = 0.8   # 현황판 '지시 추종 기울기' 그래프의 기준선만 (0 = 선 없음). 전환 기준엔 안 쓴다 — 12-11 사용자
                                    # "기울기는 중단 기준에서 빼고 보기만" (학습 초반 오차 50° 인 정책이 1.09 로 나오기도 했다)
    plateau_rel: float = 0.02       # [SPEC] 개선율 1~2 % 미만이면 정체(plateau)
    plateau_window: int = 3         # 최근 검증 몇 번으로 정체를 보나
    high_removal_target: float = 0.80   # [SPEC] 상위→하위: (E0 − E_final)/E0 목표치
    replay_capacity: int = 20000    # [SPEC] 중간 지형 버퍼 크기 (스냅샷 수)
    replay_min_gain: float = 0.5    # [SPEC] ΔE_k > ε 인 지형만 저장 (E 단위)
    replay_mix: float = 0.6         # [SPEC] Step 3 하위: 버퍼 지형 비율 50~70 %
    checkpoint_every: int = 100
    require_pass: bool = True       # [SPEC 5.3] Step 1·2 전환 기준을 못 채우고 최대 반복이 끝나면 그 단계에서 멈춘다 (False = 그래도 진행)


@dataclass
class Phase1Cfg:
    sim: SimCfg = field(default_factory=SimCfg)
    terrain: TerrainCfg = field(default_factory=TerrainCfg)
    error: ErrorCfg = field(default_factory=ErrorCfg)
    low_task: LowTaskCfg = field(default_factory=LowTaskCfg)
    reward_low: LowRewardCfg = field(default_factory=LowRewardCfg)
    high_task: HighTaskCfg = field(default_factory=HighTaskCfg)
    reward_high: HighRewardCfg = field(default_factory=HighRewardCfg)
    dump: DumpCfg = field(default_factory=DumpCfg)
    low_net: NetCfg = field(default_factory=NetCfg)
    high_net: NetCfg = field(default_factory=lambda: NetCfg(init_log_std=-0.7))
    low_ppo: PPOCfg = field(default_factory=PPOCfg)
    high_ppo: PPOCfg = field(default_factory=_high_ppo)
    protocol: ProtocolCfg = field(default_factory=ProtocolCfg)

    # ── 입출력 ──
    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    def update(self, d: dict) -> "Phase1Cfg":
        """중첩 dict 로 일부만 덮어쓴다 (JSON 파일·체크포인트)."""
        for sec, vals in d.items():
            obj = getattr(self, sec)
            if not dataclasses.is_dataclass(obj):
                raise KeyError(f"unknown config section {sec!r}")
            for k, v in vals.items():
                if not hasattr(obj, k):
                    raise KeyError(f"unknown config key {sec}.{k}")
                cur = getattr(obj, k)
                setattr(obj, k, tuple(v) if isinstance(cur, tuple) and isinstance(v, list) else v)
        return self

    def set(self, expr: str) -> "Phase1Cfg":
        """'section.key=value' 하나. value 는 JSON 으로 읽고(숫자·true·[1,2]·null), 안 되면 문자열."""
        key, _, raw = expr.partition("=")
        sec, _, name = key.strip().partition(".")
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            val = raw
        return self.update({sec: {name: val}})

    @staticmethod
    def from_checkpoint(d: dict) -> "Phase1Cfg":
        """체크포인트에 저장된 설정. squash_mean 이 생기기 전(12-10) 체크포인트는 tanh 없이 학습됐으니 끈다.
        지시 추종 변경(12-10) 전 체크포인트는 절대 선회각 관측·흙 방향 목표만·매 step w_d 로 학습됐으니 그대로 둔다."""
        cfg = Phase1Cfg().update(d)
        for sec in ("low_net", "high_net"):
            if "squash_mean" not in d.get(sec, {}):
                getattr(cfg, sec).squash_mean = False
        lt, rw = d.get("low_task", {}), d.get("reward_low", {})
        if "obs_abs_swing" not in lt:
            cfg.low_task.obs_abs_swing = True
        if "goal_uniform_prob" not in lt:
            cfg.low_task.goal_uniform_prob = 0.0
        if "w_entry" not in rw:
            cfg.reward_low.w_entry = 0.0
        if "r_timeout" not in rw:
            cfg.reward_low.r_timeout = 0.0
        if "w_pitch_over" not in rw:                     # 12-13 전 체크포인트: 2° 넘는 피치 벌점 없이 학습
            cfg.reward_low.w_pitch_over = 0.0
        if "goal_gate" not in rw:
            cfg.reward_low.goal_gate = False
        for sec in ("low_net", "high_net"):
            if "log_std_min" not in d.get(sec, {}):
                getattr(cfg, sec).log_std_min = -5.0
        if "soil_model" not in d.get("sim", {}):
            cfg.sim.soil_model = "height"
        return apply_soil_model(cfg)

    @staticmethod
    def load(path) -> "Phase1Cfg":
        with open(path, encoding="utf-8") as f:
            return Phase1Cfg().update(json.load(f))


def apply_soil_model(cfg: Phase1Cfg) -> Phase1Cfg:
    """soil_model 이 정하는 값 맞추기 (여러 번 불러도 같다). grid: 물리 주기 = soil_grid 주기(I.PHYSICS_HZ), 제어 주기 0.05 s 에
    가장 가까운 decimation, 분석 격자 = grid_n_soil × 1 cm."""
    if cfg.sim.soil_model not in ("height", "grid"):
        raise ValueError(f"sim.soil_model {cfg.sim.soil_model!r} (height | grid)")
    if cfg.sim.soil_model == "grid":
        from excavator_core import interface as I
        ctrl = 0.05
        cfg.sim.physics_dt = 1.0 / float(I.PHYSICS_HZ)
        cfg.sim.decimation = max(1, round(ctrl / cfg.sim.physics_dt))
        cfg.sim.soil_every = 1
        cfg.terrain.grid_n = int(cfg.terrain.grid_n_soil)
        cfg.terrain.extent_m = cfg.terrain.grid_n * float(I.REAL_SOIL_RES_M)
    return cfg


def make_cfg(config_path=None, overrides=(), base: Phase1Cfg | None = None) -> Phase1Cfg:
    cfg = base if base is not None else (Phase1Cfg.load(config_path) if config_path else Phase1Cfg())
    for s in overrides or ():
        cfg.set(s)
    apply_soil_model(cfg)
    if cfg.sim.decimation < 1 or cfg.sim.physics_dt <= 0:
        raise ValueError("physics_dt > 0, decimation ≥ 1")
    if cfg.error.w_over <= cfg.error.w_under:
        raise ValueError("명세서: w_o > w_u")
    if cfg.low_task.global_obs_n < 0 or cfg.low_ppo.global_microbatch < 0:
        raise ValueError("low_task.global_obs_n·low_ppo.global_microbatch 는 0 이상")
    rw = cfg.reward_low
    if not (rw.stroke_m > 0 and rw.finish_layer_m >= 0 and 0 < rw.bulk_fraction <= 1 and cfg.reward_high.w_bulk >= 0):
        raise ValueError("stroke_m > 0, 0 < bulk_fraction ≤ 1, finish_layer_m·w_bulk 는 0 이상")
    if not 0 < cfg.protocol.step3_rollback_drop <= 1:
        raise ValueError("protocol.step3_rollback_drop 은 0 초과 1 이하")
    if not math.isclose(cfg.terrain.grid_n % cfg.terrain.high_obs_n, 0):
        raise ValueError("grid_n 은 high_obs_n 의 배수여야 한다 (평균 풀링)")
    return cfg
