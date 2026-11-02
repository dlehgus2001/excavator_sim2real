# MPM 흙 — Kumar lab(UT Austin) 코드 이식, Isaac Sim / Isaac Lab 양방향 결합

2026-11-01. 기존 흙 모델 세 가지(`soil` 강체 파셀, `soil_flow` 높이장, `bucket_payload` 운동학 적재)와
그 위의 병렬 PPO 스택은 사용자 요청으로 지웠다. 백업은
`../backups/soil_legacy_2026-11-01.zip`(미커밋 102 파일 + `git diff`)에 있다.

## 1. 무엇을 어디서 가져왔나

Krishna Kumar 교수 연구실(UT Austin CAEE, Geoelements / CB-Geo)의 공개 코드 셋 다 Isaac 코드가 아니다.
그대로 붙일 수 없어 알고리즘을 옮겼다.

| Kumar lab 원본 | 여기서 | 바꾼 점 |
|---|---|---|
| [cb-geo/mpm](https://github.com/cb-geo/mpm) `materials/mohr_coulomb.tcc` (C++) | `excavator_core/soil_mpm.py::mc_return_principal` (numpy 기준) + `soil_mpm/solver.py::mc_principal` (Warp) | 같은 입력(φ, ψ, c, σ_t, E, ν)과 항복면. CB-Geo 는 불변량 공간 1회 되돌림 + Menetrey-Willam 포텐셜, 여기는 **주응력 공간 정확 되돌림**(평면→모서리→꼭짓점). 무점착 모래의 인장(꼭짓점)이 GPU 에서 반복 없이 풀린다 |
| cb-geo/mpm `contacts/contact_friction.tcc` (Bardenhagen 2001) | `solver.py::coulomb` + `grid_kernel` | 다물체 접촉을 **움직이는 강체**(버킷 = USD 콜라이더 6 OBB, 차체·cab·붐·스틱 = 보이는 메시 껍질)용으로 줄였다. 절점 상대속도의 파고드는 법선 성분 제거 + 접선 μ 감속. 흙 운동량 변화의 반대 = 그 강체의 충격량 |
| [geoelements/diffmpm](https://github.com/geoelements/diffmpm) (JAX), [LearnMPM](https://github.com/geoelements/LearnMPM) | `soil_mpm/solver.py` | USL 순서(P2G → 절점 → G2P → 응력)를 **MLS-MPM**(2차 B-spline + APIC, Hu et al. 2018)으로 바꿨다(선형 형상함수의 셀 경계 잡음 회피). JAX 는 Windows GPU 미지원 → **NVIDIA Warp**(Isaac Sim 6.2 내장 1.17) |
| [geoelements/gns](https://github.com/geoelements/gns) | `soil_mpm/gns_export.py` | MPM 굴착 궤적을 GNS 학습 데이터(npz + metadata.json)로 내보낸다. 흙 = type 6, 버킷 표면 = type 3 (KINEMATIC_PARTICLE_ID) |

## 2. 구조 (3 층 규칙 유지)

```
excavator_core/soil_mpm.py   numpy: 버킷 패널 기하·SDF, 링크 FK(ARM_LINKS), Mohr-Coulomb 기준, 원뿔 더미,
                             버킷/드롭존 판정, 표면 높이장, MPMBucketPose(결합 필터), 링크별 흙 토크,
                             TeleopValves, dig_cycle_plan(스크립트 사이클)
soil_mpm/solver.py           Warp: MPMSoil (env 여러 개 배치, 격자 [E,gx,gy,gz]) — Isaac 불필요
soil_mpm/gns_export.py       numpy: GNS 데이터 내보내기
sim_isaac/soil_mpm_scene.py  Isaac Sim 단일 env (실제 articulation + MPM + 렌더)
sim_isaac/smoke_soil_mpm.py  Isaac Sim 스크립트 사이클 검증
sim_isaac/isaaclab_soil_mpm_env.py  Isaac Lab DirectRLEnv (N env 병렬, rate/position 행동)
sim_isaac/run_isaaclab_soil_mpm.py  Isaac Lab 병렬 검증
tools/mpm_validate.py        재료 물리 검증 (Warp 만)
tools/mpm_dig_offline.py     운동학 버킷 사이클 (Warp 만, 빠른 조정용) + --gns-out
```
상수는 `interface.py` 의 `MPM_*` 블록에만 있다(출처 태그 포함).

## 3. 결합 방식과 그 이유 (실측으로 정했다)

물리 1 step(60 Hz)마다: ① 관절 목표 + 흙 반력 wrench 를 건다 → ② PhysX step → ③ MPM 을 버킷 자세까지
진행(≈ 26 substep) → 새 반력. 반력은 다음 step 에 걸린다(명시적, 1 step 지연).

| 시도 | 결과 |
|---|---|
| 실측 버킷 자세 + 반력 그대로 | 반력이 매 step 50 kN ↔ 0 (30 Hz 나이퀴스트 떨림), 버킷 속도가 계획보다 평균 0.55 m/s 흔들려 흙을 털어냄 |
| + 반력 완화 α = 0.2 | Isaac Sim 은 통과. 그러나 8.6 Hz 로 0↔74 kN 진동이 남음. Isaac Lab 은 진폭이 매 주기 2 배 → 붐이 2.6 m 튐 |
| α = 0.05 | 위상 지연만 늘어 더 나쁨 (최대 4.6 MN) |
| **MPM 버킷 = FK(목표 + 저역통과(실측 − 목표), τ = 0.3 s)** | 빠른 되먹임 차단(8.6 Hz 이득 ≈ 0.06). Isaac Sim 통과. τ 0.1·0.2 는 Lab 에서 한계 순환 |
| **Lab: `PhysxCfg(enable_external_forces_every_iteration=False)`** | 두 씬의 physxScene 속성을 대조해 찾은 유일한 동역학 차이(Isaac Sim World 기본 False, Lab 기본 True). 맞추자 Lab = Sim |

분할 FSI 의 "부가질량 불안정"(흙 유효질량 ≳ 팔 유효질량 + 결합 지연)과 같은 현상이다. 반력은 그대로
팔에 걸리고(관절 토크로 측정됨), MPM 이 보는 버킷만 처짐을 느리게 반영한다 — 정적 처짐·멈춤은 τ 뒤에 반영된다.

그 밖의 실측 결정:
- **버킷 경계 절점 판정 `sdf < 0`** (`MPM_BUCKET_SKIN_M = 0`): skin 0.05 m 는 입자 복구 횟수를 4.5 배 줄였지만
  날이 처음 박힐 때 290 kN 가짜 충격이 났다.
- **입자 단위 관통 복구의 운동량도 버킷 충격량에 넣는다**: 빼면 운반 중 버킷 연직력이 흙 무게의 23 % 였다.
- **입자 부피비 J ∈ [0.7, 1.5]**: 혼자 날아가는 입자는 APIC 가 발산을 보존해 부피가 지수적으로 커져 NaN.
- **스크립트 굴착 자세**: 피치 0.6 은 입구가 위(0.92)를 봐 버킷 바닥이 흙을 미는 불도저(0.2 m³). 피치 0.05
  (입구가 cab 쪽 38° 위)에서 끌며 0.40 까지 말고, 제자리에서 1.4 로 만다.
- **흙은 굴착기 전체와 부딪힌다** (11-01, 사용자 요청 "다 부딪히게"): body 다섯 = `S.ARM_LINKS`
  (base_link·cab·boom·stick·bucket). 버킷은 USD 콜라이더 여섯 장 그대로. 나머지는 PhysX 콜라이더가 상자 하나씩이라
  보이는 모양과 다르다 — 붐은 곧은 상자(실물은 가운데가 1.4 m 솟은 굽은 붐), cab 은 운전석(높이 0.96 m 위)이 빠졌고,
  **스틱 콜라이더는 관절 부근 0.52 m 상자뿐**(보이는 스틱은 3.8 m). 그래서 이 넷은 **보이는 메시 삼각형**
  (`soil_mpm_scene.read_link_meshes`, 차체 8.4 만·cab 5.1 만·붐 6 천·스틱 9 천 개)을 Warp BVH 로 질의해 경계로 쓴다.
  닫힌 메시가 아니므로 삼각형에서 `MPM_LINK_SHELL_M` 0.05 m 안을 막힌 껍질로 본다. 자세는 버킷과 같은 걸러진
  관절각의 FK(`link_poses_fk`), 반력은 링크마다 그 PhysX 링크에 건다. 텔레옵 압력-유량은 다섯 링크 토크의 합.
  확인: 열린 메시 상자가 흙 무게를 받는다(테스트), 0.2 m 판 OBB 와 메시 판이 같은 결과, FK ↔ PhysX 링크 자세
  0.17 mm·0.0014°. 스틱을 더미에 꽂고 휘두르면 스틱 18.6 kN, 흙을 차체 앞에 쏟으면 cab 9.1·차체 2.7·붐 0.2 kN,
  2 cm 넘게 파고든 입자 최대 4 개 (`runs/soil_mpm_links/*.png`). 버킷만 닿는 스크립트 사이클 수치는 그대로.
  비용: Isaac Sim 헤드리스 실시간 ×1.60 → 1.43, GUI 텔레옵 ×1.0 → 0.9, Lab env 당 0.67 → 0.61.
  PhysX 쪽 스틱 콜라이더(brick·지면과의 충돌)는 USD 에셋 문제라 그대로 뒀다 [TODO].
- Windows 비 ASCII 사용자 경로: NVRTC 가 `invalid PCH directory` → `soil_mpm.use_ascii_temp()` 가 이 프로세스의
  TEMP·Warp 캐시만 ASCII 경로로 돌린다.

## 4. 검증 (2026-11-01, RTX 5070 12 GB, Isaac Sim 6.2.0 / Isaac Lab 3.0.0)

재료 (`tools/mpm_validate.py`, `runs/mpm_validate/summary.json`):

| 항목 | 값 | 판정 |
|---|---|---|
| MC Warp 커널 ↔ numpy | 상대오차 1.4e-5 (float32) | < 1e-4 |
| 31° 원뿔 (φ 33°) 2 s | 변위 p95 6.9 mm | 안 움직임 |
| 38° 원뿔 (> φ) 2 s | 꼭대기 0.16 m 내려앉음 | 흐름 |
| 53° 원뿔 붕괴 퇴적각 φ 25/33/40° | 17.0 / 24.7 / 30.7° | φ 순서·φ 아래 (동적 붕괴는 정적 안식각보다 낮다, Lube 2004) |

굴착 사이클 (35 s, 흙 4 만 입자 5.0 m³). 아래 표는 버킷 수정(11-01 오후, 아래 '버킷이 새는 것처럼 보인 문제') **전** 값이다.
수정 후: Isaac Sim 퍼 담음(최대) 0.575 m³(판정 영역에 윗판 아래가 들어가서), 하역 직전 0.352 m³, 드롭존 0.442 m³ =
707 kg(옆벽 inset 으로 버킷 안쪽 폭이 10 cm 줄어 −4.6 %), 운반 연직력 −6.98 kN / 버킷 안 흙 무게 5.99 kN, 추종 0.015 rad,
실시간 ×1.44 (`runs/soil_mpm_smoke_v4`). Isaac Lab 4 env 퍼 담음 0.579~0.581 m³, 하역 701~706 kg, env 당 ×0.60
(`runs/isaaclab_soil_mpm_v4`). GUI 텔레옵 손 조작 → 드롭존 0.259 m³, C 사이클 합 0.544 m³ (`runs/soil_mpm_teleop_v4`).

| | 오프라인(FK 버킷) | Isaac Sim | Isaac Lab 4 env |
|---|---|---|---|
| 퍼 담은 양 (최대) | 0.45 m³ | 0.46 m³ | 0.45 m³ (env 별 0.452~0.453) |
| 드롭존 도착 | 0.48 m³ | 0.47 m³ = 745 kg | 0.46 m³ = 736~743 kg |
| 운반 중 버킷 연직력 / 버킷 안 흙 무게 | −7.6 / 6.2 kN | −7.3 / 6.2 kN | −7.25 / 6.24 kN |
| 붐 관절 토크 (빈 버킷 → 운반) | — | −18.3 → −46.1 kN·m | — |
| 관절 추종 오차 최대 | — | 0.013 rad | 0.013 rad |
| MPM 버킷 ↔ PhysX 버킷 | — | 3.7 cm | 3.8 cm |
| 실시간 배율 | 2.0 | 1.63 (GUI 1.03) | env 당 0.70 (4 env, MPM 75 %) |

연직력이 "버킷 안" 무게보다 15~20 % 큰 것은 판정 영역(`in_bucket`) 밖에 얹힌 흙까지 버킷이 받치기 때문이다
(드롭존 도착량이 하역 직전 버킷 안 양보다 많은 것과 같은 이유). 판정 영역은 11-01 오후에 고쳤다(윗판 아래 + 입구 앞
고봉 0.3 m, |y| ≤ 0.85) — 그 전엔 입구를 뒤 윗날~날끝 현으로 잘못 봐 윗판 아래(최대 0.76 m 두께)를 밖으로 셌다.
GUI 확인: `runs/soil_mpm_gui/{carry,dump,after_dump}.png` — 버킷 안 흙, 파인 자국, 드롭존에 쏟긴 흙.

텔레옵 (`sim_isaac/teleop_soil_mpm.py`, GUI 60 s, 가상 키, `runs/soil_mpm_teleop/`): 손 조작(붐 내림 → 스틱 끌기 →
말기 → 들기 → 선회 → 쏟기)으로 0.31 m³ 퍼서 드롭존 0.26 m³, 이어 C 자동 사이클로 +0.27 m³, B 리셋 정상, 실시간
×1.0~1.07. 붐을 내려 버킷 바닥으로 더미를 계속 눌러도 붐 토크 ≈ 180 kN·m 에서 멈춰 버틴다(튀지 않음).

테스트: `python -m pytest tests` → 82 passed, 1 skipped (Warp 파일). Isaac 파이썬
(`C:\isaacsim\python.bat -m pytest tests`)에선 Warp 7 개 포함 **89 passed** (11-02, 축축한 모래 기둥이 서고 건조 기둥이
무너지는 시험 추가).

### 텔레옵에서 찾은 것 (11-01)
스크립트 사이클은 버킷을 부드럽게 넣어서 드러나지 않던 문제다. 키보드로 붐을 최대 속도(0.45 rad/s, 날끝 2.5 m/s)로
내려 버킷 바닥을 흙에 찍으면 반력이 316 kN(붐 토크로는 구동 한계 200 kN·m 의 몇 배)까지 치솟아 붐이 4 m 튀었다.
MPM 버킷은 목표를 따라가므로, 팔이 막혀도 흙 속 버킷은 계속 들어가 반력을 키운다.

| 시도 | 결과 |
|---|---|
| 목표를 실측 ± 0.15 rad 로 묶기 | 튄 팔이 목표까지 끌고 올라가 더 나쁨 |
| MPM 버킷 관절각을 실측 ± 0.03 rad 로 | 붐 끝에선 16 cm — 여전히 4 m 튐 |
| MPM 버킷을 실측에서 5 cm 안으로 당기기 | 부가질량 불안정이 살아나 2.3 MN 충돌 |
| 켜고 끄는 정지 + 릴리프(목표를 실측으로 점프) | 0.4~0.6 m 씩 통통 튐 |
| **유압 압력-유량 특성**: 반력을 거스르는 관절 속도 × √(1 − τ_흙/(0.9 × 구동 한계)) + 레버 놓으면 목표 = 실측 | 튀지 않고 멈춰 버팀, 끌기 정상 |

τ_흙 은 팔에 실제로 거는 완화된 wrench 로 계산한다(`soil_joint_torques`, 가상일 유한차분 테스트). 비율 0.7 은
스크립트 끌기의 스틱 흙 토크(p90 164 kN·m)보다 낮아 텔레옵 끌기가 멈췄다 → 0.9.

### 진동·튀는 입자 (11-01, 사용자 "굴착기 진동이 너무 심해, 입자가 날아다닌다")
헤드리스로 같은 가상 키를 넣고 매 물리 step 을 기록해 원인을 셋 찾았다(지표: PhysX 버킷 피벗 가속도 RMS,
MPM 버킷 가속도, 자유낙하 중이면서 위로 움직이는 입자 수 = 가속도 ≈ g 인 버킷 밖 입자).

| 원인 | 실측 | 고친 것 |
|---|---|---|
| 팔 드라이브 감쇠비 ≈ 0.03 (붐·cab 고유진동 4~6 Hz) | 흙이 없어도 키를 누르고 뗄 때 붐 속도 0.1↔0.76 rad/s, cab 키를 떼면 ±0.68 rad/s 로 1 s 출렁, 토크 ±200 kN·m | 흙 씬만 `MPM_DRIVE_DAMPING` 2.5e5(≈ 0.2) + 목표 속도를 드라이브 속도 목표로 같이 (Sim·Lab) |
| 흙에 눌린 팔: τ 필터·α 완화로 늦은 흙 반력 = 음의 감쇠(≈ 1.4e5 N·m·s/rad > 드라이브 2.5e4) | 버킷을 누른 채 키를 떼면 붐이 3.5 Hz 로 0.5 m 출렁 (피벗 가속도 RMS 82~100 m/s²) | 위 감쇠: 2.5e5 → 4.9, 6e5 → 2.0 m/s² (통과하는 가장 무른 값을 썼다) |
| 켜고 끄는 텔레옵 목표: 앞섬 한계 0.03 rad 를 넘으면 목표가 멈췄다 움직였다(6 Hz), 키를 떼면 목표가 실측으로 점프 | MPM 버킷이 0.1 ↔ 2.4 m/s 로 흙을 때리고 키를 뗄 때 4 m/s 로 튐 (가속도 > 50 m/s² 인 step 56 개) → 위로 날아가는 입자 최대 2065 개 | `TeleopValves`: 스풀(2 차, τ 0.1 s), 앞섬에 비례한 연속 감속, 키를 떼면 그때의 앞섬만 τ 로 풀기, 릴리프(드라이브 토크 > 한계면 목표가 물러남), 관절 한계 쿠션 |

같은 키 순서(붐 내림 → 스틱 3 s 끌기 → 말기 → 들기 → 선회 → 쏟기) 전후: 피벗 가속도 RMS 21 → 6.5 m/s²,
MPM 버킷 급가속 step 56 → 1, 위로 날아가는 입자 최대 2065 → 148, 퍼 담은 양 0.32 → 0.32 m³(2530 → 2541 입자).
누른 채 떼기 4.9 m/s² (전 82~100). 스크립트 사이클 피벗 가속도 1.7 → 0.7.

안 된 것: 키를 뗄 때 목표가 실측을 계속 따라가게 → 팔이 닻을 잃어 5 Hz 로 흙에 붙었다 떨어짐. 갇힌 압력을 그대로
두기(풀지 않음) → 릴리프 압력(한계의 90 %)으로 흙을 계속 눌러 4 Hz 떨림(18 m/s²). 감쇠 없이 릴리프만 → 17~46 m/s².

재검증(감쇠·속도 목표 적용 후): Isaac Sim 스크립트 사이클 퍼 담음 0.458 m³, 드롭존 0.463 m³ = 741 kg,
운반 연직력 −7.29 kN / 흙 무게 6.14 kN, 추종 오차 0.015 rad, MPM↔PhysX 3.5 cm (`runs/soil_mpm_smoke_v2`).
Isaac Lab 4 env 733.8 / 737.8 / 736.6 / 731.0 kg, 추종 0.014 rad (`runs/isaaclab_soil_mpm_v2`). GUI 텔레옵 60 s
(`runs/soil_mpm_teleop_v2`): 손 조작 0.298 m³ → 드롭존 0.269, C 사이클 +0.295 (합 0.564), B 리셋 정상, 실시간 ×1.0.

입자 질량은 맞다: 운반 중 버킷 연직력이 버킷 안 흙 무게와 맞는다(위 표). 남는 '가벼워 보임'은 건조 모래
(c = 0, 인장 0)라 버킷 윗면에 쌓인 알갱이가 최대 선회 속도(버킷 5 m/s, 원심 ≈ 0.5 g)에서 흘러내리고 쏟을 때
드롭존 테두리 밖으로 몇 개씩 흩어지는 것이다(위로 튀는 입자는 사이클 쏟기에서 0). → 11-02 기본 흙을 점착력 있는
축축한 모래로 바꿨다(아래 절).

### 축축한 모래 + 큰 더미 (11-02, 사용자 "젖은 모래로 — 포화 쪽", "흙을 더 많이")
**기본 흙 = 축축한 모래(거의 포화, 불포화)**: ρ 1900(건조 1600 + 공극 40 % × 포화도 0.75), 겉보기 점착력 3 kPa,
인장 1 kPa, φ 33°(물기로 거의 안 바뀜). 완전 포화(Sr = 1)는 흡입력이 사라져 점착력 0 + 간극수압 문제라 이 단상
Mohr-Coulomb 으로 못 푼다(사용자에게 선택지를 보이고 '축축한 모래'로 결정). 건조 모래는 `S.DRY_SAND` 로 남겼다
(테스트의 무점착 기준). ⚠️ CB-Geo 의 변형 연화(peak → residual)는 이식 안 함 — 깨진 흙도 점착력 유지.
더미는 원뿔 r 2.0 / h 1.2 (5 m³, 4 만 입자) → **r 2.6 / h 1.56 (11 m³, 8.8 만 입자)**, 경사 31° 그대로.

**스크립트 사이클을 바꿨다.** 예전 경로(tip 높이 0.22~0.37 고정으로 더미 꼭대기 밑을 2.65 m 밀기)는 큰 더미·축축한
모래에서 흙 저항(최대 227 kN)이 붐·스틱 구동 한계(`DRIVE_MAX_FORCE` 200 kN·m)를 넘어 팔이 0.38 rad 처졌다.
A/B: 축축한 모래 + 옛 더미 0.31 rad, 건조 + 큰 더미 0.25 rad — 둘 다 원인. 새 경로 = 표면 바로 아래(0.1 m)까지 내리고 →
표면 아래 `MPM_CYCLE_CUT_DEPTH_M`(0.35 m)를 따라 꼭대기 쪽으로 비스듬히 벗기고 → 말면서 들어 올린다(버킷을 흙에
수직으로 찍거나 묻힌 채 제자리에서 말면 붐이 한계에 걸렸다). 그래도 축축한 모래는 흙 속에서 붐이 한계에 닿아 0.06~0.1 rad
처진다(실기도 무거운 흙에선 느려진다; 0.25 m 층도 0.06, c 2 kPa 도 0.14 rad) → 판정을 둘로 나눴다: 흙 밖 추종 < 0.05 rad
(불안정·튐 검출), 흙 속 처짐 < 0.15 rad.

| | 건조 · 작은 더미 (11-01 v4) | 축축한 모래 · 큰 더미 (11-02 v5) |
|---|---|---|
| Isaac Sim 퍼 담음 최대 / 하역 직전 / 드롭존 | 0.575 / 0.352 / 0.442 m³ = 707 kg | 0.428 / 0.253 / 0.275 m³ = **523 kg** |
| 운반 연직력 / 버킷 안 흙 무게 | −6.98 / 5.99 kN | −5.13 / 4.80 kN |
| 끌기 최대 흙 반력 | 37 kN | 63 kN |
| 추종: 흙 밖 / 흙 속 | 0.015 rad (전체) | 0.004 / 0.085 rad (흙 속 붐 한계 도달 4 % step) |
| 실시간 배율 (헤드리스) | 1.44 | 0.82 |
| Isaac Lab 4 env 드롭존 | 701~706 kg, env 당 ×0.60 | **525~538 kg**, env 당 ×0.39 (MPM 65 %) |
| GUI 텔레옵 60 s | 실시간 ×0.95, 손 조작 드롭존 0.259 m³ | 실시간 ×0.95, 안정 (튐 없음). 같은 가상 키로는 흙 저항에 팔이 느려져 손 조작 드롭존 0.018, C 사이클 +0.067 m³ |

`runs/soil_mpm_smoke_v5`, `runs/isaaclab_soil_mpm_v5`, `runs/soil_mpm_teleop_v5`. 한 번에 담는 양이 준 건 층으로 얕게
벗기기 때문이다(경로 한계). 텔레옵 가상 키는 옛 흙에 맞춘 열린 루프 순서라 숫자 비교용이 아니다 — 사람이 조작하면 흙 저항에
맞춰 더 오래 끈다.

### 버킷이 새는 것처럼 보인 문제 (11-01, 사용자 "흙을 펄 때 뒤로·양 옆으로 빠져나간다")
매 step 입자가 버킷 판을 두께 방향으로 건너간 수, 버킷 안에서 윗면(z = 0)으로 나간 수, 화면에 그려진 입자 구(지름 6.5 cm)가
보이는 버킷 벽을 가로지르는 수를 셌다(같은 손 조작 키 · 스크립트 사이클).

| | 수정 전 | 수정 후 |
|---|---|---|
| 판을 건너간 입자 / 윗면으로 나간 입자 | 0 / 0 | 0 / 0 |
| 보이는 옆벽을 뚫고 나온 구 — 사이클 평균(최대) | 143 (260) | 0.4 (11) |
| 〃 — 손 조작 최대 (선회 중) | 127 | 3 |

흙은 실제로 새지 않았다 — **보이는 버킷과 흙이 보는 버킷이 달랐다**:
1. USD 콜라이더 옆판은 안쪽면 = 보이는 옆벽(평면 0.958|y| + 0.287 z = 0.479)이다(뒤판·바닥판은 보이는 면이 두께 가운데라
   10 cm 여유). 경계에 선 입자 구가 반쯤 벽 밖으로 그려지고 MPM↔PhysX 어긋남(≤ 6 cm)이 더해져 옆으로 뚫고 나와 보였다
   → MPM 옆판만 `MPM_BUCKET_WALL_INSET_M` 5 cm 안으로.
2. 보이는 버킷은 **윗판(z = 0, 1.0 × 1.0 m)이 막혀 있고 입구가 앞(x = 0 면)**인데 USD 콜라이더엔 윗판이 없다
   (`visuals/bucket_scoop` 면 104 개 대조) → MPM 에 윗판 추가(`S.BUCKET_MPM_PANELS`, 7 장). PhysX 콜라이더(USD)는 그대로.
3. 입자를 world.step **전**에 그려 흙이 한 step 옛 위치였다 — 선회 중 버킷 5 m/s 면 8 cm → MPM step 뒤 그리고
   `world.render()`(물리 멈춘 채 화면만 갱신)로 바꿨다.

## 5. 쓰는 법

```powershell
# 재료 검증 / 운동학 사이클 (Isaac 불필요, Warp 만)
C:\isaacsim\python.bat tools\mpm_validate.py --out runs/mpm_validate
C:\isaacsim\python.bat tools\mpm_dig_offline.py --out runs/mpm_offline [--gns-out runs/mpm_offline/gns]
# Isaac Sim (실제 굴착기)
C:\isaacsim\python.bat sim_isaac\smoke_soil_mpm.py --headless --out runs/soil_mpm_smoke
C:\isaacsim\python.bat sim_isaac\smoke_soil_mpm.py --hold-s 60 --out runs/soil_mpm_gui      # GUI 60 s
C:\isaacsim\python.bat sim_isaac\teleop_soil_mpm.py                                         # 키보드로 직접 조종
#   Q/E 붐 내림·올림  W/S 스틱  D/A 버킷 말기·펴기  U/O 선회  SPACE 정지  B 리셋  C 자동 사이클  P 캡처
# Isaac Lab 병렬
C:\isaacsim\python.bat sim_isaac\run_isaaclab_soil_mpm.py --num-envs 4 --out runs/isaaclab_soil_mpm [--gui]
# Warp 테스트 (Isaac 파이썬에 pytest 9.2.0 설치됨 11-01. 새 PC 면: C:\isaacsim\python.bat -m pip install pytest)
C:\isaacsim\python.bat -m pytest tests/test_soil_mpm_warp.py -q
```

학습에 쓸 땐 `SoilMPMEnvCfg.action_mode = 'rate'`(기본, stick 상한 `SOIL_TASK_JLIM_HI`). 관측 19 차원 중
버킷·드롭존 흙 양은 시뮬레이터 정답(특권)이다 — 실기 정책엔 LiDAR(`--lidar` 표면 메시)로 바꿔야 한다.
보상은 최소 골격(드롭존 증가 × 10 + 버킷 증가 × 1)이다.

## 6. 한계와 [TODO]

- **보정 안 됨.** φ 33°·ρ 1900·점착력 3 kPa 는 문헌 [SPEC], 인장 1 kPa·흙-강판 μ 0.47·팽창각 3° 는 [TODO]. 흙-강판 부착
  (젖은 흙이 버킷에 들러붙음)은 없다 — 접촉은 Coulomb 마찰뿐. E 2 MPa 는 실시간용 [SIM]
  (실제 1e7~5e7) — 탄성파 속도·안정 dt 만 바뀌고 소성 유동엔 영향이 작다. 실험장 흙으로 경사 붕괴·관입
  시험을 해서 맞춘다.
- 퍼 담는 양(스크립트 사이클 최대 0.43 m³, 11-02 층 벗기기)은 스크립트 경로의 한계(버킷 1.4 m³). 정책·텔레옵이 더 담을 수 있다.
- PhysX 버킷 콜라이더(USD)엔 윗판이 없다 — brick 이 버킷 위로 빠질 수 있다. 에셋 수정은 [TODO] (스틱 콜라이더와 함께).
- Isaac Lab GUI 는 아직 흙을 물리 step 전에 그린다(한 step 늦게 보임) — 수치엔 영향 없음.
- 텔레옵 키보드는 켜짐/꺼짐뿐이라(스풀이 0.3 s 남짓에 걸쳐 최대 속도까지 올린다) 섬세한 조작은 짧게 끊어
  누른다. 조이스틱 입력은 [TODO]. 스풀 응답·감쇠는 실기 로그로 확정할 [TODO].
- 감쇠 2.5e5·속도 목표는 MPM 흙 씬(Sim·Lab)에만 걸었다. 공용 `DRIVE_DAMPING`(감쇠비 ≈ 0.03)은 brick·LiDAR·데모
  재생 검증 때문에 그대로 — 실기 감쇠로 같이 맞출지 [TODO]. Isaac Lab `rate` 행동은 10 Hz 계단 속도라 팔을
  때리지만 감쇠로 바로 가라앉는다. 정책에도 스풀을 걸지는 학습 설계 때 정한다.
- 흙은 굴착기 다섯 링크와 닿지만 링크 메시 껍질 때문에 보이는 면에서 ≈ 5 cm 떨어져 멈춘다(버킷은 콜라이더 그대로).
  유압 실린더 링크(stick_cyl·bucket_cyl)는 보이는 메시가 붐·스틱에 들어 있어 따로 넣지 않았다. 지면은 z = 0 마찰
  평면, 드롭존 울타리는 MPM 에선 막힌 링. 흙 높이 방향으로 격자 2~3 칸 이하인 얇은 흙덩이는 해상도가 모자라
  액체처럼 퍼진다(평판 위 0.3 m 정육면체 흙이 한 겹으로 퍼져 흘러내림 — 판 종류와 무관, 11-01).
- 결합은 명시적(1 step 지연) + 처짐 필터. 드라이브 한계(200 kN·m, [TODO])를 넘는 저항에서 멈춤은 τ = 0.3 s 늦게
  흙에 반영된다.
- 입자 렌더(UsdGeom.Points)는 RTX LiDAR 가 못 볼 수 있어 `--surface/--lidar` 는 높이장 메시를 따로 그린다
  (`smoke_soil_mpm --lidar` 는 코드만 있고 이번엔 돌리지 않았다 — 온라인 에셋 필요).
- GNS 학습 자체는 하지 않았다. 궤적 1 개 ≈ 142 MB(308 프레임 × 4.2 만 입자).
- 더 빠르게: 격자 80 만 절점을 매 substep 다 지운다 → 희소 블록·CUDA graph 로 줄일 수 있다.
