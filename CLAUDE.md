# excavator_v2 — scaled excavator 자율 굴착 (Isaac Sim 6.0.1)

SNU 토목. Fumotec Komatsu PC-490 (1:14.5, 18~20 kg, 실유압 비례밸브) + Jetson Orin Nano
온보드 + (AS5048A 관절 엔코더 ×4 · ICM-42688-P IMU · RealSense D435if · RPLIDAR A2M12)
로 자율 scoop → dump 를 만든다.

이전 Isaac Sim 4.5 레포 `lunarsurface_excavator` (tag `v1-isaacsim45`) 의 후속.
그 레포의 `RESEARCH_LOG.md` 를 계속 이어 쓴다 — **이 프로젝트 최대 자산이다.**


## 📂 excavator_v2 vs excavator_v3 — 버전 교체가 아니라 역할 분담

`excavator_v3` 는 v2 의 다음 버전이 **아니다. 둘 다 현역이고, 축이 다르다.**

| 폴더 | 축 | 여기서 다루는 것 |
|---|---|---|
| **`excavator_v2` (이 폴더)** | **sim2real 센서 셋업** | 실기 계측, 엔코더·IMU·RGB-D·LiDAR, Jetson 온보드, sim2real 파이프라인 |
| `excavator_v3` | **흙(soil) surrogate** | 격자에 *흙 질량*을 담는 토질 모델, 굴착 정책 학습용 검증 |

센서·하드웨어·실기 계측 얘기면 이 폴더, 흙·surrogate·정책 학습 얘기면 `../excavator_v3`.
v3 가 따로 시작한 이유는 격자 데이터 구조(표면 높이 → 흙 질량)를 바꾸기 위해서지 v2 를 폐기한 게 아니다.
센서 셋업 전 하드웨어 사전 실험은 `../Arduino`.

## 노선

굴착 동작의 표현을 **우리 데모(ep_0044)에서 직접 유도한다.** 남의 수식을 뼈대로
삼지 않는다. 몇 개의 파라미터가 필요한지도 데이터가 답하게 한다. 결과가 기존
연구와 비슷해지더라도 근거가 우리 것이고, 다르면 그 자체가 발견이다.

## 아키텍처 — 3층 분리 (이 규칙이 프로젝트의 뼈대다)

```
excavator_core/   순수 파이썬 + numpy.  isaacsim/isaaclab/omni import 금지.  Jetson 동일 실행.
sim_isaac/        Isaac Sim 6.0.1 에만 의존.  씬·센서·물리·도메인 랜덤화.
hw_jetson/        실기에만 의존.  RealSense·SPI 엔코더·IMU·PWM.
tools/            분석·검증 스크립트.
tests/            Isaac 없이 전부 통과해야 한다.
```

### 골든 룰 (어기지 말 것)
1. **`excavator_core/` 는 Isaac 계열을 절대 import 하지 않는다.** 궤적 생성·IK·격자
   투영·밸브 모델은 Jetson 에서 똑같이 돌아야 한다. `test_no_isaac_imports` 가 자동 검사.
2. **`tests/` 는 Isaac Sim 없이 전부 통과한다.** CI 가 없어도 이 규칙이 경계를 지킨다.
3. 상수는 **`excavator_core/interface.py` 한 곳**에서만 정의. sim/hw 가 이 하나를 읽는다.
4. 상수에는 출처를 붙인다. `[URDF]` / `[FIT]` / `[TODO]`. 추정값을 확정값처럼 두지 않는다.

## 확정된 사실 (2026-07-20)

**운동학이 정확히 맞춰졌다.** URDF 체인으로 계산한 버킷 tip 이 v1 시뮬이 기록한
좌표와 **잔차 평균 2.7e-6 m** 로 일치한다. 추정 모델이 아니라 정확한 재현이다.

```
base_link --cab(z축)--> cab --boom(y축)--> boom --stick(y축)--> stick --bucket(y축)--> bucket
P_CAB   =(0.688, 0.000, 0.218)      boom   한계 [-0.6981, 0.5091]
P_BOOM  =(0.518,-0.138, 0.551)      stick  한계 [-0.7131, 1.2217]
P_STICK =(4.015, 0.000, 2.185)      bucket 한계 [-0.1000, 2.7800]
P_BUCKET=(0.226, 0.000,-3.150)      cab    한계 [-3.1416, 3.1416]
P_TIP_IN_BUCKET=(0.250, 0, -1.433)  ← URDF bucket collision[3] 중심과 정확히 일치
BASE_Z(v1 씬)=1.435                 관절 부호 전부 +1, zero offset 없음
링크: boom 4.571 m, stick 3.158 m, bucket 1.455 m
```

**ep_0044 특성** (`python tools/analyze_demo.py` 로 재현):
- 56 step @10Hz = 5.5 s. tip 반경 2.70~7.54 m, 방위 -49.3°~+46.6°, 높이 0.14~1.43 m
- **관절 궤적 PCA: 주성분 2개가 98.5%** (분산 기준). ⚠️ 단 이건 **분산**이지 정확도가
  아니다 — 2 선형모드로 재구성하면 **tip 오차 36 cm** 가 남는다(CP2, RESEARCH_LOG [24]).
  "사실상 2D 다양체"는 대략적 협응 구조일 뿐, 정밀 재현엔 더 필요하다.
- 관절 한계 사용률 26~47% — 여유가 많다
- `is_loaded` 0→1 은 t=1.5 s, 적재 유지 66%

### 아직 확정 안 된 것
- 국면(접근/관입/끌기/들기/선회/하역) 경계. 단순 지표로는 깔끔히 안 갈린다.
  r 이 한 번 바깥으로 나갔다 들어와서 "관입 중 끌기 길이"를 아직 정직하게 못 뽑았다.
- 실기 링크 실측 (Fumotec 도착 후). `SCALE_FUMOTEC` 은 1/14.5 명목값일 뿐이다.

## Isaac Sim 6.0.1 확정 사항 (2026-07-20 프로브 실측)

```
World                   <- isaacsim.core.api.World
add_reference_to_stage  <- isaacsim.core.utils.stage.add_reference_to_stage
Articulation            <- isaacsim.core.prims.SingleArticulation
```
- `get_dof_limits()` 는 6.0 에서 사라졌다. 관절 한계·드라이브는 **USD 스키마 직독**으로
  읽는다(`UsdPhysics.RevoluteJoint` / `DriveAPI` / `PhysxSchema.PhysxJointAPI`).
  파이썬 래퍼는 버전마다 바뀌지만 USD 는 안정적이다. → `sim_isaac/_bootstrap.py`
- **DOF 순서는 자연 순서가 아니다**: `[cab, wheel×4, boom, stick, bucket]`.
  `ARM_DOF_INDEX = (5,6,7,0)`. 런타임에서는 반드시 **이름으로 조회**할 것.
- USD 관절 한계 4 개 모두 `interface.py` 와 일치 확인.
- ⚠️ **회전 드라이브 속성은 도(degree) 기준이다** (2026-07-21 실측 정정). `dof_properties`
  는 라디안으로 되읽어 **57.296 배 차이**가 난다. 앞서 "max_joint_velocity ≈ 17.99 이므로
  0.314 rad/s 고착 버그는 없다"고 적었으나 **틀렸다**: 17.99 는 deg/s 이고 = **0.314 rad/s** —
  v1 이 겪은 그 고착값과 정확히 같은 숫자다. 버그는 사라진 적이 없고 단위 오독이었다.
  `set_arm_drive_gains()` 가 이제 변환을 담당한다(강성·감쇠 ÷57.296, 속도 ×57.296).
  RESEARCH_LOG [23].
- **base_link 높이는 씬 배치값이다.** 빈 씬 참조 시 0.7021 m, v1 데모 씬은 1.435 m.
  하드코딩하면 0.733 m 어긋난다. `K.geom_from_scene(base_pos)` 로 실행 시 읽어 쓴다.
- **USD 원본 드라이브 게인은 너무 물렁하다** (stiffness 625, damping 5~10).
  4.5 m 붐이 중력에 주저앉는다. Isaac Lab 을 안 쓰므로 우리가 직접 써 넣는다:
  `set_arm_drive_gains()` (**rad 기준** stiffness 1.6e7 / damping 2.5e4 / max_force 2e5 /
  max_vel 5.0). **`world.reset()` 전에 호출해야 먹는다.** 인자는 전부 rad 기준으로 받고
  함수 내부에서 USD 의 deg 기준으로 변환한다.
  - 강성 1.6e7 은 4e5 에서 올린 값이다. ep_0044 open-loop 스윕(2026-07-21)에서 4e5 는
    중력 처짐으로 추종오차 평균 0.214 rad, 1.6e7 에서 0.008 rad(무릎). 근거 표는
    `interface.py` DRIVE_STIFFNESS 주석에 있다.
- **재생 검증 시 base 는 월드에 고정한다** (`pin_base_to_world()`). USD 루트는 바퀴로 선
  free base 라 base_link 를 v1 씬 높이(1.435)로 올리면 공중에서 낙하한다(4 초에 0.84 m).
  FixedJoint 의 월드쪽 로컬 프레임(LocalPos0/Rot0)을 base 현재 자세로 채워야 한다 —
  비우면 PhysX 가 원점으로 끌어당겨 관절이 한계 밖으로 찢어진다. ⚠️ 이건 **검증용 지그**다.
  실제 굴착 반력에 의한 기체 들썩임은 별개 현상이며 나중에 풀어야 한다.
- **6.0.1 SingleArticulation 에는 `set_joint_position_targets` 가 없다.** 위치 타깃은
  `apply_action(ArticulationAction(joint_positions=...))` 로만 준다. `load_api()` 가
  ArticulationAction 도 함께 끌어온다.

## 실기 하드웨어 (구매 완료, 도착 대기)

| 품목 | 수량 | 역할 |
|---|---|---|
| Fumotec Komatsu PC-490 (1:14.5, 18~20 kg, 실유압) | 1 | 본체. 완성품 |
| Jetson Orin Nano Super + SSD | 1 | 온보드 추론 |
| RealSense **D435if** | 1 | RGB-D. 깊이 0.3~3 m, 750nm IR 패스 필터(깊이 이미저에만) |
| AS5048A 14bit 자기 엔코더 | 4 | boom/stick/bucket/cab 절대각, SPI |
| ICM-42688-P IMU | 1 | 버킷 자세 추정 |
| RPLIDAR A2M12 | 1 | **2D** 360° 12 m. 지형 높이맵은 못 만든다 — 위치추정·안전용 |

없는 것: **유압 압력 센서**. 포스터의 Reaction(촉각) 축이 비어 있다. 필수는 아니다.

## 체크포인트 (각각 "숫자"로 판정 — 이 프로젝트의 방식)

- **CP1 인터페이스 동결** — `interface.py` + FK/IK. 판정: `tests/` 전부 통과.  ✅ **완료 (6/6)**
- **CP2 굴착 동작 파라미터화** — ep_0044 에서 유도. 판정: **파라미터 k 개로 재생성한
  궤적의 tip RMS 오차 vs k 곡선.** 무릎이 생기는 k 가 답. 안 생기면 그것도 결과.  ← 진행 중
  - 착수 완료(RESEARCH_LOG [24]): `trajectory.py`+`param_sweep.py`. **전역 기저에선
    깨끗한 무릎 없음**(356→41→14→5 cm, 완만). task공간도 동일. 다음 가설: **구간별
    (국면별) 파라미터화** — 무릎이 생기는 국면 수 P 가 답. 아래 '아직 확정 안 된 것'의
    국면 경계 문제와 직결.
- **CP3 카메라 장착 위치** — 후보별 굴착영역 가시율 최저값 최대화. 굴착기 오기 전 필수.
  (v1 교훈: 팔이 고정 외부 센서를 가려 centroid 가 +3 m 빗나갔다.)
- **CP4 밸브 + 관절 PID** — 데드밴드/지연 하 웨이포인트 추적 오차 vs 웨이포인트 수.
- **CP5 격자 관측** — sim 가상카메라와 실제 D435if(모래상자)가 같은 `gridmap.py` 로 같은 형식.
- **CP6 tolerance map** — 파라미터 2D 스윕. 관용 고원 크기 → 학습 필요 구간 확정.
  (v1 Step 0/0.5 결과가 입력: residual 권한 ±0.45 m, delivered 32.8±16.2,
   분산 분해 repeat σ3.6 / cross-env σ15.75 / cross-depletion σ1.14. RESEARCH_LOG [22].)

## 실행

```powershell
# 코어 — Isaac 불필요. conda env: exc_core (python 3.12 + numpy + pytest)
conda activate exc_core
python tests\test_core.py            # 6/6 통과가 기준선
python tools\analyze_demo.py         # 참조 데모 분석 + FK 재검증

# sim — Isaac Sim 6.0.1 standalone 번들 파이썬
C:\isaacsim\python.bat sim_isaac\probe_excavator.py        # USD/DOF/드라이브 점검
C:\isaacsim\python.bat sim_isaac\view_demo.py --slow 2     # ep_0044 재생 (GUI)
```

환경
- `excavator_core` / `tests` / `tools` : conda env **`exc_core`** (python 3.12).
  numpy 외 의존성을 늘리지 말 것 — 이 환경이 Jetson 의 대역이자 골든 룰의 강제 장치다.
- `sim_isaac` : **`C:\isaacsim\python.bat`** (standalone 단독 설치).
  pip 설치와 **섞지 않는다** — 공식 문서가 소스/pip 버전 불일치 충돌을 경고한다.
- Isaac Lab 3.0 beta 보류 (Isaac Sim 6.0.0.1 의존성 충돌 #6200). 지금 필요 없다.
- 드라이버는 **581.42** 를 쓴다. 572.16 은 RTX 렌더러 차단 구간 `[570.00, 573.39)`,
  595.79 는 CUDA 미인식 보고(#537). 올리지 말 것.

## 현재 상태 (2026-07-31 갱신)

**Sim2Real 자율 루프 골격 완성 (RESEARCH_LOG [28], `PROCESS_SIM2REAL.md`).** 판단은
`excavator_core` 한 곳(estimator→planner→controller→agent), sim/실기는 센서계약을 채우는
껍데기. `agent.DigCycleAgent.step(SensorFrame)→명령` 이 sim/Jetson 동일 실행. 자동화 =
데모유도 국면 상태기계(APPROACH→SCOOP→SWING→DUMP), 팔=ep_0044 그대로/cab=목표방위 재타겟,
전이는 추정상태 게이팅. `tests/` **17/17**, Isaac 없는 닫힌루프 검증(`tools/auto_dig_rollout.py`).
sim 하네스 `sim_isaac/auto_dig.py`(사용자 실행 확인 — sim 물리에서 완주). CP4 seam=`controller.ValveModel`.
**CP5 인식 파이프라인 확정(RESEARCH_LOG [29]~[31]):** `excavator_core/gridmap.py`(순수 core)
depth→높이격자→파일검출, `Pile.as_target()`→agent 로 **인식→목표 폐루프**. RealSense 규약
RGB-D 데이터셋(`png_io`·`rgbd_io`, PIL 없이 16bit mm PNG+intrinsics+자세) — sim/실기 바이트 동일.
**survey→dig** 워크플로(`sim_isaac/survey_pile.py`: 팔 접고 cab 훑기+녹화+검출)로 파일을 **정답과
일치** 검출(방위·높이 정확, 최고점=파일중심). 오염 3겹(팔·기체몸통·vFOV) 벗김: self-filter
(`drop_robot_points`+`arm_joint_positions`), 기체 발자국 컷(`MACHINE_FOOTPRINT_R_M=5.0`,
detect_pile min_r), vFOV 종횡비 파생([27] TODO 해결). `tools/rgbd_replay.py` = 실기 데이터 경로.
**완전 자율 사이클(RESEARCH_LOG [32]):** `planner` 반경 재타겟(접근+스쿱 tip 반경 리매핑→IK,
말릴 때만 피치 강제) → agent `retarget_radius=True`. 통합 `sim_isaac/auto_cycle.py`(SURVEY 검출
→DIG 자율)로 **본다→정한다→판다** 한 루프. **sim 물리에서 완주 확인**(사용자 실행: SURVEY 검출
오차 0.15 m, DIG IK 잔차 0.000 m, scoop→swing→dump 완주).
**교수님 노선 합의 + BC 데이터 파이프라인(RESEARCH_LOG [33], 계획 4항목):** 논문 3단계
(sensor-faithful twin+surrogate+RL → 실물이식+gap 정량화 → Real2Sim2Real). `bc_dataset.py`
(순수, **obs/action 실센서 1:1**: heightmap·q·qd·tilt → q_cmd) + `gridmap.synthetic_cone`
(depth 없이 정답 지형) + `tools/gen_bc_dataset.py`(파일 az×r×h 스윕→이상화 롤아웃→npz+매니페스트).
기본 **81 ep/4536 쌍**, 검출-정답 일치 1.8 cm. **soil surrogate 전 지형 정적**이라 heightmap
에피소드당 1장(정직한 한계). BC *학습*은 torch→exc_core 밖.
**soil 저항 surrogate 구조(RESEARCH_LOG [34], track2/계획2):** `excavator_core/soil.py`(순수)
FEE(Reece/McKyes `γd²Nγ+cdNc+…`, IEEE FEE+PPO 선례)+RFT(3D-RFT 요소적분 축소커널, 3D반력+lift)를
**공통 인터페이스**(`ContactState`→`ResistanceWrench`) 뒤에. seed 상수 `interface.py` SOIL_*([SEED]),
보정 seam `fit_zeta_scale`. probe `tools/soil_probe.py` 숫자검증(FEE depth² 단조·RFT 관입 Fz>0·
rake날 lift). **고전 지반역학 정합(`SOIL_MODEL.md`):** FEE=Mohr-Coulomb+Terzaghi 3항, 파라미터
γ/c/φ/δ=직접전단시험 물성치 → 지반 연구원 수용 기준 충족. 물성은 실내시험으로 먼저 측정, 힘
로그는 검증용(RFT는 terradynamics 보조). sim 결합 프로브 `sim_isaac/soil_apply_probe.py`(6.0.1
버킷 외력 API 탐색+관절처짐 검증, 사용자 실행). ⚠️ **파라미터 문헌 seed**.
**soil→sim 결합 완료(RESEARCH_LOG [35]~[36], 사용자 실행):** `sim_isaac/soil_dig.py`(FEE 저항을
버킷에 인가하며 ep_0044 재생) — 유압 권한 스윕으로 "팔이 지반 이김↔지반이 팔 멈칫" **전이 ≈ 굴착
토크 수요 90 kN·m** 확정(권한은 실기 유압에 맞출 [TODO], 역튜닝 금지). `sim_isaac/base_reaction_probe.py`
(`get_measured_joint_forces` (11,6) 링크반력 읽기)로 **지반 하중이 팔→몸통 전달 확인**(구조링크만 반응,
바퀴 무반응, pin 드리프트 0.1mm=full-scale 기체 거의 무반응). 반력크기는 중력지배로 sim 계측 대신
`tools/base_reaction_calc.py` 해석값: **RFT 전복모멘트 115 kN·m(거의 전부 기울임) vs FEE 13(대부분 yaw)**
→ base 기울임엔 RFT, 굴착부하엔 FEE 확정. base 실제 기울임은 스케일(1:14.5) 이슈라 하드웨어 때.
test **38/38**. 남은: heightmap 스텝갱신(재료제거→BC 동적지형)·직접전단시험 c/φ/γ·Sim-Real gap 지표·
BC 학습 스크립트·실물 D435if·CP4.

**된 것**
- CP1 완료. `tests/` 17/17. FK 가 ep_0044 기록과 잔차 2.7e-6 m 로 일치.
- Isaac Sim 6.0.1 설치·검증 완료(물리/렌더/CUDA). API·DOF·드라이브 실측 확인.
- **`sim_isaac/view_demo.py` 실행·검증 완료** (2026-07-21, RESEARCH_LOG [23]). 세 개의
  버그(6.0.1 action API, 드라이브 단위 57배, base 낙하)를 잡은 뒤:
  **FK vs 시뮬 0.0003 m, 관절 추종오차 평균 0.008 / 최대 0.020 rad.** tip 범위가
  ep_0044 실측 포락선과 일치 → 운동학이 시뮬레이터에 대해서도 확정됐다.
  진단 스크립트 `sim_isaac/diag_tracking.py` (관절별 오차·base 자세·FK 분해) 신규.

**아직 안 한 것**
- **눈으로 본 검증.** 숫자만 봤다. GUI 는 블록되어 직접 안 띄웠다 —
  `C:\isaacsim\python.bat sim_isaac\view_demo.py --slow 2` 로 화면 확인 필요(프로젝트 습관).

## 다음 작업 — 두 갈래

view_demo 검증이 끝나 시뮬이 신뢰 가능해졌다. 여기서 두 실이 갈린다.

- **CP2 파라미터화 (지금 진행 중).** 시뮬이 믿을 만해졌으니 ep_0044 에서 굴착 동작을
  파라미터 k 개로 유도한다. 판정: tip RMS 오차 vs k 곡선의 무릎. 이번 세션의 작업.
- **CP3 카메라 위치 (시간 제약 있음).** 굴착기 도착 전 필수라 병렬로 살아 있다. 아래.

### CP3 (센싱 준비, 굴착기 도착 전 필수)

목표: **D435if 를 어디에 달지 숫자로 정한다.** 20 kg 모델에 구멍 뚫고 나면 되돌리기 어렵다.
v1 교훈: 고정 외부 센서를 팔이 가려 centroid 가 +3 m 빗나갔다(RESEARCH_LOG [17]).

작업 순서
1. ~~`sim_isaac/view_demo.py` 실행 검증~~ ✅ 완료 (2026-07-21, RESEARCH_LOG [23]).
2. D435if 가상 카메라를 `sim_isaac/` 에 추가.
   깊이 FOV 87°×58°, RGB 69°×42°, 유효거리 0.3~3 m 를 스펙대로 넣는다.
   Isaac Sim 6.0 의 **structured light 카메라** 지원을 검토할 것 — D435if 가 그 부류라
   이상화된 depth 렌더보다 실제에 가까운 노이즈를 얻을 수 있다.
3. 장착 후보(cab 상단 / 붐 기부 / 카운터웨이트 위)별로 ep_0044 한 사이클을 돌리며
   **굴착영역 가시율**을 매 프레임 측정. 판정: **사이클 전 구간 가시율의 최저값이
   가장 높은 위치.** 평균이 아니라 최저값이다 — 한 순간이라도 가리면 실패한다.
4. `excavator_core/gridmap.py` 작성: 점군 → 로봇 좌표계 → 2D 격자 → 셀당 최대높이
   → 결측 보간. **Isaac 을 import 하지 않는다.** sim 과 실기가 이 하나를 공유한다.

스케일 주의: v1 USD 는 실물 크기(붐 4.571 m)이고 실기는 1:14.5 다. 가림(occlusion)은
스케일 무관이지만 **D435if 의 최소거리 0.3 m 는 아니다.** 전체 크기 모델로 볼 때는
거리 스펙도 14.5 배로 환산해서 봐야 한다.

병렬로 가능: 굴착기 없이도 D435if 를 삼각대에 걸고 모래상자를 찍어 실제 depth 로
`gridmap.py` 를 검증할 수 있다. 시뮬 숫자만 믿지 않게 해준다.

## 습관 (이전 레포의 교훈)

- **물리가 이상한지 눈으로 본다.** 증분3 reward hacking, deposited 67 오염 모두
  "화면이 이상하다"에서 시작됐다. env 를 바꿀 때마다 학습 전 60초 GUI 확인.
- **지표를 먼저 의심한다.** deposited 67 은 버킷 용량 30 을 넘는 물리적 불가능값이었다.
  ever-carried 로 고쳐서 32.8 이 나왔다. 학습 전에 잡아야 편법을 안 배운다.
- **결과는 숫자로 판정한다.** 곡선 모양이 아니라 베이스라인 대비 유의미한 차이로.
  평가는 같은 env 슬롯 집합에서 짝지어(CRN) — σ 가 15.75 에서 3.6 으로 줄어든다.
