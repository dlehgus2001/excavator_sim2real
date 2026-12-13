# excavator_sim2real — 굴착기 sim 토대 (Isaac Sim 6.2.0)

SNU 토목 HRG Lab. 굴착기를 Isaac Sim 에 띄우고
**brick(boulder) 더미 상호작용 · MPM 흙–굴착기 상호작용 · 관절 각도 센싱 · 3D LiDAR(Ouster OS1) pile 검출**을
하는 공용 토대다. 각 연구원은 이 위에서 자기 연구를 새로 시작한다.

**기본 굴착기 = 실기 모형**(사용자 결정 11-19): Fumotec PC-490(Komatsu PC490LC 1:14.5 무한궤도 RC, 붐 49 cm · 19 kg).
모델 `assets/urdf_real/excavator_real.urdf`, 상수 `I.REAL_*`, 기본 실행 `sim_isaac/teleop_real.py`(보기만 `view_urdf.py`, 기본
`--model real`). 새 기능·질문에서 "굴착기"는 이것을 뜻한다. **실물 크기 시뮬 굴착기**(USD, 붐 4.571 m, 상수 `I.P_BOOM`·
`I.JOINT_LIMITS` 등 이름에 REAL 이 없는 것)는 brick·MPM 흙·LiDAR·Isaac Lab·데모 재생 씬이 쓰며, 아직 실기 모형으로 옮기지
않았다(옮기려면 brick 크기·흙 입자 간격·흙 상수·LiDAR 배치를 1:14.5 로 다시 잡는다). 기본 상수 이름은 바꾸지 않았다 —
실물 크기 씬·테스트·학습된 정책이 그대로 쓴다.

설치·실행은 `SETUP.md`. 이 파일은 규칙과 확정된 사실만 담는다.

## 아키텍처 — 3층 분리 (프로젝트의 뼈대)

```
excavator_core/   순수 파이썬 + numpy.  isaacsim/omni/pxr/carb import 금지.  실기(Jetson)와 공용.
soil_mpm/         GPU MPM 흙 (NVIDIA Warp). Isaac 불필요 — Isaac Sim·Lab·단독 공용. 수식 기준은 core.
sim_isaac/        Isaac Sim / Isaac Lab 에만 의존.  씬·센서·물리.
phase1_rl/        1차 연구 절토 2 계층 RL (torch, Isaac 불필요). Isaac Lab 몸체만 sim_isaac/phase1_isaaclab_backend.py.
tools/            분석 스크립트 (Isaac 불필요).
tests/            Isaac 없이 전부 통과해야 한다.
assets/           굴착기 USD(자체 완결) + URDF.
demos/            ep_0044.npz = 참조 데모(운동학 기준).
```

### 골든 룰
1. **`excavator_core/` 는 Isaac 계열을 절대 import 하지 않는다.** `test_no_isaac_imports` 가 검사.
2. **`tests/` 는 Isaac 없이 전부 통과한다.** 현재 기준선 **265 passed, 1 skipped** (12-11 + 보기 창 작업 모니터 1 · 높이·목표면 맵 분리 1 · 매끄러운 랜덤 목표면 1 · 지시 묶음 1 · 보상 바꾼 재개의 정체 기록 1 · 검증 지시 추종 시험 1 · 빈 땅 지시 없음 1 · 흙 최소 거리 1 · inference_mode 보기 창 1 · 빈 버킷 배토 건너뛰기 1, 12-10 + 하위 지시 추종 4 · 공중 버티기 함정 1 · Isaac Lab 선회 관절 유한 한계 1 · 버킷 입 담기·찍어 누르기·학습–core 흙 대조·빠른 완화 5 · 1차 연구 RL 34(그중 1 은 CUDA 필요) — torch 가 있는
   파이썬 기준, 없으면 그 파일 skip. 11-25 + 작업장 땅 흙 2 · 고봉·흘림 3, 2026-11-21 + 버킷 링크 관통 3 · 덤프 상자 4(절토·트럭 교대 포함) · 모니터 상자 모드 1, 11-20 + 작업 모니터 17 · 궤도 주행 7 — 그 직전 실측 173. 11-20 + 높이맵 흙 24. 11-19 + 실측 유압 모델 8. 11-18 + URDF 내보내기 6 · 실기 URDF 2 · 실기 형상·물리·궤도·간섭·디자인 14. 11-10: + 관절 한계 2 · 작동기 1 · 밸브 관절별 1 · 사이클 진입 5.
   11-03: free base 14 · 질량 4 · 흙 지표 1 · 흙 프리셋 1).
   skip 1 = `test_soil_mpm_warp.py`(warp 필요). Isaac 파이썬(`C:\isaacsim\python.bat -m pytest tests`)에선
   **173 passed** (11-20, pytest 는 `python.bat -m pip install pytest` 로 설치).
3. 상수는 **`excavator_core/interface.py` 한 곳**에서만 정의. sim 은 이걸 읽는다.
4. 상수에는 출처 태그: `[URDF]` `[SPEC]` `[SIM]` `[FIT]` `[TODO]`. 추정값을 확정처럼 두지 않는다.
5. 판단·기하(FK/IK·격자·pile 검출)는 core, sim 은 센서값을 채우는 껍데기.

## 확정된 사실 — 운동학 (버전 무관)

```
base_link --cab(z)--> cab --boom(y)--> boom --stick(y)--> stick --bucket(y)--> bucket
P_CAB=(0.688,0,0.218)  P_BOOM=(0.518,-0.138,0.551)  P_STICK=(4.015,0,2.185)
P_BUCKET=(0.226,0,-3.150)  P_TIP_IN_BUCKET=(0.250,0,-1.433)   관절 부호 +1, offset 없음
한계(11-10 부터, I.JOINT_LIMITS): boom[-0.6981,1.1345] stick[-1.0297,0.7679] bucket[-0.5236,2.7800] cab 연속(±10 바퀴)
에셋 원본(I.JOINT_LIMITS_USD):     boom[-0.6981,0.5091] stick[-0.7131,1.2217] bucket[-0.1000,2.7800] cab[±π]
```
URDF FK 가 ep_0044 기록 tip 과 **잔차 2.7e-6 m** 로 일치 (`tools/analyze_demo.py`).
**밖으로 넘길 URDF 는 `assets/urdf/excavator.urdf`**(+ `meshes/*.stl`) — `sim_isaac/export_urdf.py` 가 interface(운동학·위 한계·
작동기 한계·`bucket_tip`)와 USD(보이는 메시·spec 질량 13.5 t)로 만든다(11-18). interface 를 바꾸면 다시 실행한다
(`tests/test_urdf.py` 가 어긋남을 잡는다). `assets/excavator.urdf` 는 cab·스틱·버킷 원점부터 USD 와 달라 쓰지 않는다.
⚠️ **실기(Fumotec PC-490 = Komatsu PC490LC 1:14.5 무한궤도 RC 모형)는 이 에셋을 줄인 것이 아니다** — 실측(11-18 줄자)
붐 49 · 암 23.5 · 버킷 핀→날끝 16.5 cm 인데 에셋 ÷14.5 는 31.5 / 21.8 / 10.0 cm. 실기 URDF 는
**`assets/urdf_real/excavator_real.urdf`** + `meshes/*.stl`(`tools/export_real_urdf.py`, 값 `I.REAL_*`, FK `kinematics.geom_real`):
base_link = 선회축이 지면과 만나는 점, 관절각 0 = 링크 일직선·붐 수평(엔코더 offset 은 보정 대상), 한계·토크는 모름.
**Jetson 실측 반영(11-19, 워크스테이션 인계 `hydraulic_params.yaml`·README)** — 아래 "예전 시뮬처럼" 값보다 우선:
① 버킷 한계 **−32 ~ 119°** `[REAL]`(카메라 실측, 119° = 기계적 끝, `REAL_JOINT_LIMITS_MEASURED`). 붐 −61 ~ 41 · 암 65 ~ 153° 는
보정 범위 밖 외삽이라 참고만(`REAL_JOINT_RANGE_OBSERVED_LOWCONF`, 암 마커 옮겨 재보정 뒤 한계로 `[TODO]`). 처음 형상은 버킷이
−16° 에서 암에 닿았다 → 힌지 귀 반경 0.028 → **0.039 `[FIT]`**(간섭 첫 접촉 −34.5°, PC490 브래킷 ÷ 14.5 ≈ 0.041).
② 관절 속도 한계 **붐 0.42 · 암 0.49 · 버킷 1.37 rad/s**(실측 99.5 %, 예전 추정 0.6 / 1.0 / 1.4). 선회는 실기 운용에서 안 쓴다.
③ **유압 응답 모델 core `hydraulics`** (`I.REAL_HYD`): v = 1차지연_τ(f(u(t − 지연))), 데드존·방향별 이득(붐 40 ms·23 ms,
암 35·10, 버킷 0·73, R² 0.93~0.96), 버킷은 **엔코더(링크) 공간** + 보정 5 차식 `calib_poly`(유효 x −4 ~ 40°, 밖은 끝 기울기 —
5 차 외삽은 폭주), 붐+암 동시면 암 × 0.82. u 범위 붐 −0.60 ~ +0.55(중립 오프셋 0.082 뺀 값)·나머지 ±0.60. `MeasuredValves`
= 키 → 스틱 끝 u → 모델 → 예전 TeleopValves(앞섬·쿠션·릴리프). `teleop_real` 은 이걸 쓰고 **선회 기본 허용**(`--no-swing` 으로 잠금, 사용자 11-20).
Isaac 헤드리스(`runs/measured_valves_check`): 붐 올림 21.9 · 암 접기 24.3 °/s(모델 22.4 / 24.3), 버킷 ≤ 70.7 °/s.
④ **버킷 4 절 링크 = 보기용 근사(PC490 배치 + 엔코더 보정식 FIT, 11-21)**(`tools/fit_bucket_linkage.py`, 가정: 엔코더 = 가이드
링크 각, 부호 −1): 가이드 6.5 · H 링크 5.4 cm, H 핀은 PC490 처럼 암–버킷 핀의 **등 쪽 3.3 cm** 윗판 위 브래킷에, 엔코더 RMS
1.54°(버킷각으로 되돌리면 3.4° · 최대 10°) — 실측 기구학 아님, 그림 전용(유압 모델은 보정식 그대로). 11-19 FIT(RMS 0.53°, 가이드
4.5 · H 6.5 cm)은 H 핀이 입 쪽 1.6 cm 라 링크가 버킷 속을 지났다(아래 '버킷 링크 관통'). −32 ~ 119° 에서 닫힘. 사진 추정 링크는
링크비 1.05(실측 1.8~6)에 −22° 에서 뒤집혔다. H 웹은 J 쪽 0.8 로(`H_WEB_T`). 줄자로 핀을 재면 근사 대신 `[TODO]`.
⑤ 도메인 랜덤화 범위·주기(명령 100 / 관절 200 Hz) = `I.REAL_DR`·`REAL_CMD_HZ` — 실기 모형 학습 환경(아직 없음)용.
⚠️ 인계 문서는 "엔코더 −4 ~ 40° ≈ q −25 ~ 95°" 라 했지만 보정식은 q −8.6 ~ 90.3° 를 준다(Jetson 쪽 확인 `[TODO]`).
흙상자 제안(길이 0.9~1.0 × 폭 0.5~0.6 × 깊이 0.3 m, 날끝 범위 선회축 앞 0.05~0.86 m·지면 아래 0.5 m)은 흙 결합 때.
형상(`core real_shape`, 보이는 형상 = 충돌 형상) = Komatsu PC490LC-11 사양서 치수 ÷ 14.5(궤도·상부·높이·폭, 사양 붐 7000 /
암 3400 mm 가 줄자와 맞아 축척 확인) + 영상 옆모습을 민 메시(붐·암·버킷). 붐·암 폭은 PC490 추정 0.8 / 0.6 m ÷ 14.5(공개 자료 없음).
**물리는 "예전 시뮬 모델처럼"(사용자 11-18, 전부 나중에 보정)**: 질량 전체 19 kg(사용자 18~20 kg)을 사양서 부품 비율로 ·
관절 한계 = 예전 `JOINT_LIMITS` 와 같은 물리 자세를 실기 관절각으로 환산(`REAL_SIM_JOINT_OFFSET`, 붐 [−68.6, 36.4] · 암 [55.5,
158.4] · 버킷 [−35.8, 153.5]°, cab ±10 바퀴) · 토크 = PC490 사양서 힘 × 팔 길이 × Froude 축척(s⁴ × 질량비): 붐 36 · 암 33 ·
버킷 18 · 선회 18 N·m(선회는 예전처럼 실기의 5 배) · 속도 = 예전 값 그대로 · 드라이브 = 토크 한계에서의 처짐이 예전과 같게
강성 1936 / 감쇠 0.79(처음 s⁴ 축척 430 은 붐 추종 0.054 rad 로 물렀다). `view_urdf --physics`(중력·드라이브, 20 s 사인파):
실기 추종 최대 0.010/0.005/0.001/0.005 rad · 토크/한계 0.54/0.19/0.09/0.45, 같은 조건 시뮬 URDF 0.009/0.006/0.003/0.010.
**실기 텔레옵 `sim_isaac/teleop_real.py`**(11-18, 흙 없음 — 사용자 "흙은 일단 냅두고"): 예전 텔레옵과 같은 키·
`TeleopValves`(정지 토크 = 실기 토크 × 0.9, 강성 = 실기 강성) + **궤도로 지면에 선다**(`--stance ground` 기본, `pinned` 고정):
하부 비고정, 지면 μ 0.8(결합 max — 가져온 콜라이더는 instance 안이라 재질을 지면 쪽에 건다 `set_ground_friction`), 궤도는
하부에 붙은 채. 판정 core `base_state.track_state`(궤도 바닥 네 모서리, 문턱 3 mm) + `LiftTracker`. 카운터웨이트(사양 9570 kg
몫 = 3.7 kg)를 상부 뒤 상자에 — 없으면 상부 무게중심이 앞이라 팔을 뻗으면 넘어간다. 관절 범위 어디서도 정적으로 안 넘어진다
(앞 무게중심 최대 0.053 / 앞 궤도 끝 0.183 m, 옆 0.042 / 0.094 m — 테스트). 헤드리스 가상 키 점검(`runs/teleop_real_check`):
붐 4 s 내려 땅 누르기 → 앞 들림 0.24 m · 51°(예전처럼 버킷이 받친 채 차체가 들린다) → 올리면 복귀, 선회 4 s 밀림 0.4 mm,
토크/한계 최대 0.87/0.73/0.54/0.57. GUI 6 s(가상 키·한글 패널·캡처) 통과 — 눈으로 60 s 보기는 아직.
importer 공용 함수 `_bootstrap.use_ascii_tempdir`·`import_urdf_stage`(view_urdf·teleop_real 공용).
**관통 막기(11-18, 사용자 "부딪히면 멈추게")**: ① 처음 형상은 상부를 폭 전체로 채우고 붐 끝이 꽉 찬 판이라 기본 자세에서부터
붐 발이 상부에·암이 붐 끝에 묻혀 있었다 → 실기처럼 상부 앞 가운데 **홈**(붐 발 자리)·붐 끝 **포크**(암을 감쌈). ② PhysX 자기
충돌은 관절로 바로 이어진 두 링크를 검사하지 않는다 → 이웃 쌍은 간섭 스캔(core `real_shape.adjacent_contacts`, 옆으로 겹치는
부분끼리의 옆모습)으로 찾은 **닿는 각 − 1°** 에서 관절 한계로 멈춘다(`REAL_CONTACT_ANGLE_DEG`: 암 접기 151° · 버킷 펴기 −16°
(11-19 실측 뒤 귀 반경 0.039 로 −34.5°, 버킷 한계는 실측 −32°),
나머지는 시뮬 기반 한계 안에서 안 닿음 → `REAL_JOINT_LIMITS_SIM` 과 교집합). ③ 이웃이 아닌 쌍(버킷 ↔ 붐·상부·궤도 등)은
importer `allow_self_collision` 으로 부딪혀 멈춘다. 헤드리스 점검(`runs/teleop_real_collide`): 암 접기는 150° 에서 서고, 버킷을
말면 붐에 닿아 1.6 rad 에서 멈춘다(토크/한계 ≈ 1, 발산 없음). GUI 캡처로 눈으로 확인.
**디자인(보기용, 충돌·질량과 별개, 11-18 v6)**: core `real_design.visual_parts`(부품 268 개) → 링크·색마다 한 STL
(`meshes/visual/<링크>_<색>.stl`, 26 개). 실제 PC490LC-11 생김새: 슈 49 장·3 줄 그라우저·체인 레일·롤러 8+2·톱니 구동륜·
계단식 유동륜·처진 위 궤도, 선회 베어링, 노란 엔진룸 + 어두운 덮개(환기구), 매끈한 카운터웨이트·후미등, 두 단 탱크·난간·계단,
창틀·4 분할 유리·거울·작업등이 있는 운전실, 실린더 귀·받침, 붐 배관·클램프, 매끈한 버킷·가늘어지는 톱니. 상표 표시 없음.
상수는 `REAL_COLORS`·`REAL_DESIGN`·`REAL_DESIGN_GEOM`(보이는 형상 전용 — 충돌·질량 상수는 건드리지 않는다).
움직이는 그림(`sim_isaac/real_visuals`): 유압 실린더 4(끝 캡·글랜드·씰·로드 눈), 버킷 4 절 링크 장치(`real_design.
bucket_linkage`, 관절 범위 전체에서 닫힘), 붐–암 관절 호스 — URDF 로 못 나타내 매 step 다시 놓는다. 재질 거칠기·금속감은
`polish_materials`(가져온 보이는 형상만 instance 를 풀어 고친다). **Codex `gpt-6-astra`(effort high) 읽기 전용 디자인 검토 4 회**:
1 차 14 항목(엔진룸–운전실 2.5 cm 겹침·뒤집힌 상자·뜬 실린더 핀·유리 뚫은 와이퍼·지면 아래 그라우저 등) → v3, 2 차(H 링크 웹이
버킷 다 말 때 암 끝 관통·롤러 겹침·유동륜–레일 관통·뜬 계단·손잡이) → v4 (수치 결함은 `test_design_clearances_from_review`), 3 차(붐–암 관절 호스가 붐·암 몸체를 지남 → 양 끝 고정 엘보 +
움직이는 구간은 옆 y = ±0.036, 엔진룸 옆 가로 루버 세 칸, 트랙 프레임 이음새·볼트·유동륜 테두리, 덜 넓적한 날) → v5,
4 차(루버가 한 덩어리로 보임 → 밝은 판 0.8 mm 돌출, 떠 있던 볼트·경첩, 호스 길이가 관절각 따라 0.114~0.137 m 로 변함 →
`HOSE_LEN` 0.140 m 일정) → v6. v6 운전실은 **속이 비어 있다**(옆벽 = 창 둘레 띠, 좌석·조작대·조이스틱, 유리 불투명도 0.4 =
`real_visuals.OPACITY`). 검토자 최종 평: 비례·자세·카운터웨이트·버킷은 PC490LC-11 다운 시뮬 에셋, 균일한 표면·단순한
바퀴·프레임 디테일은 아직 CAD 모형 티가 난다. 호스는 `test_joint_hoses_stay_outboard`.
**버킷 링크 관통(11-21, 사용자 "버킷이 움직일 때 관절이 버킷 안으로 들어간다 — PC490LC 참고")**: 보이는 버킷 등 외곽
(`REAL_BUCKET_BACK`)이 힌지 핀을 1.7 cm 로 감싸 핀이 버킷 속에 있었고, H 핀이 입 쪽이라 −32 ~ −20° 에서 만나는 핀 J(가로 핀·
로드 눈)가 버킷 속 1.3 cm, H 링크는 모든 각에서 등판을 지났다. → PC490 버킷처럼 **윗판을 핀 아래로 곧게**(`REAL_DESIGN_GEOM
bucket_top`, 윗날은 버킷을 끝까지 폈을 때 암 밑면과 2 mm) + **두 핀을 얹는 브래킷 한 쌍**(`real_design.bucket_bracket`, 두 보스와
윗판 발의 볼록 껍질) + 링크 다시 맞춤(위 ④). 검사 `real_design.linkage_clearance`(링크 장치 각 부분 ↔ 보이는 버킷·브래킷·암,
y 띠 겹침으로 고른 쌍, 치수는 그림과 공용 `I.REAL_LINKAGE_VISUAL`): 최소 2.3 mm(H 핀 축 ↔ 암). 충돌·흙 버킷(`REAL_BUCKET_BACK`)은
그대로 — 보이는 옆모습 넓이는 0.0123 → 0.0092 m²(흙 용량 1.47 L 그대로). 담긴 흙 그림은 보이는 옆모습을 버킷 등 안쪽 점
(`bucket_heap_center`)으로 줄인다(흙 무게중심으로 줄이면 ¼ 채움에 입 밖 20 mm). **Codex `gpt-6-astra`(high) 읽기 전용 검토 1 회**:
high 없음, medium 3(H 핀 축이 −32° 에서 암에 0.22 mm 박힘 → 검사·fit 에 넣고 다시 맞춤 · 흙 그림 입 밖 20 mm → 위 · 엔코더 RMS 를
기구학 정확도처럼 쓰지 말 것 → 보기용 근사로 표기) · low 2(그림·검사 치수 중복 → `REAL_LINKAGE_VISUAL`·`cylinder_length_range`
core 로, 낡은 주석) 반영. 가이드 축을 8.5 cm 뒤까지 풀면 RMS 1.26° 지만 PC490 답지 않아 안 썼다. 브래킷 높이 2.8 cm(≈ 410 mm)는
핀 간격에 비해 크다(검토 — 암 끝이 핀 너머 1.9 cm 라 윗판을 그만큼 내려야 했다). 테스트 `test_bucket_linkage_stays_outside_visual_bucket`·
`test_bucket_top_plate_and_brackets_like_pc490`·`test_bucket_load_heap_stays_inside_visual_bucket`. GUI(`runs/bucket_linkage_gui`):
버킷 끝까지 펴기 → 끝까지 말기 → 펴기 옆 근접 캡처, 터파기 한 번 담아 든 버킷의 흙, 실시간 1.00.
꼬리 반경만 검토 제안(사양 25 cm)을 따르지 않았다 — 영상의 모형 꼬리 20.6 cm(선회축 5.3 cm 기준), 검토자도 2 차에서 수용.
`teleop_real --view iso|side|cab|rear|front|bucket`. GUI 는 **실시간 맞추기**가 기본(11-19): 물리 매 step 그리면 화면 ≈ 28 fps 에
묶여 실시간 0.46 배로 느렸다 → 따라잡았을 때만 그리고(최소 4 step 에 한 번) 앞서면 기다린다. 실측 sim/wall 1.00 · 26 fps
(`runs/realtime_check`). `--no-realtime` = 예전 방식. **느리게(11-23, 사용자 "직접 조작할 때 너무 빨라 시연 수집이 어렵다")**:
`--speed 0.5`·실행 중 `[ ]` 키 = 시간 배율(sim/벽시계) `I.REAL_TELEOP_SPEEDS` 0.1~1 — 물리 step 은 그대로, 벽시계 기다림만
늘린다(GUI 가상 키 0.5 → 0.75 전환 실측 sim/wall 0.59, 기대 0.60, `runs/speed_check`). 관절 속도 자체(`REAL_JOINT_MAX_VELOCITY` = 실물 값, Froude 면 ×3.8)는 실기 로그로 보정 `[TODO]`. ⚠️ PowerShell 5 의 `Get-Content -Raw | Set-Content` 로 파일을 고치지 말 것 —
UTF-8 한글을 CP949 로 읽어 깨뜨렸다(11-18, interface.py·real_design.py 를 복구했다).
**흙 작업장 `teleop_real --site cut|trench`(11-20, 사용자 "매쉬로 덮고 간단한 흙의 경험식(반력, 안식각)만")**: core
`soil_height`(MPM 아님) = 1 cm 높이맵(x −1.0 ~ 1.3 · y ±1.0 m — 11-25 선회축 둘레 ±0.9 m + 날끝 도달 여유, 처음 x −0.6 ~ 1.6 · y ±0.9 라 굴착기 뒤 0.6 m 밖엔 흙이 없었다) + 경험식 셋 — ① 절삭 저항 McKyes 2 차원 쐐기식(FEE, β 는 힘 최소;
매끈한 연직 벽이면 Rankine 수동토압과 같다 — 테스트), d = 버킷 최저점이 팔 방향 앞·뒤 3 cm 흙 높이(움직이는 쪽에 무게)보다
내려간 깊이, ρ = 버킷 바닥판 경사(30~110° 로 자름). 힘 = 접선 F_t = P sin(ρ+δ) 를 움직임 반대로 + 법선 ψ F_t(ψ 0.2,
Fedorov·Zelenin 0.1~0.45) 를 흙 밖으로 — 쐐기식의 연직 성분을 그대로 쓰면 바닥판이 진행선과 나란할 때 날 면의 '위' 가
뒤집혀 법선이 접선의 2.4 배로 위를 향했고 19 kg 모형의 앞이 6.5 cm 들리며 5.5 cm 밀렸다(11-20 GUI). 움직임 방향 = 명령
날끝 속도를 **차체 좌표에서**(관절 목표 FK 차분) 내 실측 차체 회전으로 돌린 것 — 실측 차체 자세로 FK 하면 차체 흔들림이
가짜 속도(옆 성분 포함)가 돼 힘↔차체 되먹임으로 3 cm 밀렸다. 들어 올리는 성분은 저항 없음 ② 흐트러진 흙은 안식각(건조 33 · 중간 38 · 축축 45°)으로 열 침식식 완화, **원지반 벽은 자립고
Hc = 4c/γ·tan(45°+φ/2)**(중간 0.64 · 축축 1.19 m, 건조 0) 보다 낮으면 선다 — 안식각만 쓰면 점착 흙의 20 cm 터파기 벽도
38° 로 무너졌다 ③ 토량환산계수 L(1.12/1.15/1.20, 원지반만 부푼다). 버킷 = 옆모습 다각형 + 날끝으로 깎아 **입으로 든 만큼만 담고**(12-10 사용자 "버킷을 고체로 — 윗부분(입)으로만": 입 넓이 ×
잠긴 입 비율 × 입 법선 방향 실측 속도 × dt × 날끝이 앞서는 비율(움직임 중 −blade_dir 성분 — 사용자 "꾹 누르면 흙이 들어온다"; 이 버킷은
입 법선과 날끝 방향이 13° 라 효과는 cos² 정도) · 입 선 5 점마다 따로 더함(가운데 한 점이면 말기에서 날끝 쪽 몫을 덜 셌다) · **핀이 아래로 가는 몫은 빼고**(말기 회전은 그대로; 사용자 선택 B — 날끝을 40° 숙여 찍어 누르는 관입으로 학습 정책이
흙의 45 % 를 담았다; 끌기·말기로만 담긴다, `test_stabbing_bucket_down_does_not_fill`), 나머지는 밀린다 `_mouth_intake` — 예전엔 입이 움직임 쪽을 조금만 봐도(cos > 0.1)
옆모습 전체가 깎은 흙을 다 담아, 묻힌 버킷을 거의 옆으로 18 cm 쓸면 고봉 1.71 L 까지 찼다(이제 0.33 L) — 학습 정책이 이걸
이용했다. 같은 키 스크립트 채움 1.19 ~ 1.50 L)(평적 용량 = 옆모습 × 안쪽 폭 1.47 L — 사양 2.5 m³(산적) ÷ 14.5³ = 0.82 L 보다 크다, 줄자 `[TODO]`; **고봉(11-25 사용자 "실제로는 흙이 버킷 위로도 쌓이고 옮기다 떨어뜨린다")**: 입 직사각형(두 입 가장자리 13.7 cm × 안쪽 폭 11.3 cm) 위 안식각 경사 모임지붕까지 더 담는다 `BucketGeom.heap_volume` = 건조 +0.20 · 중간 +0.25 · 축축 +0.32 L(ISO 7451 산적 1:1 과 같은 꼴, 산적/평적 1.14~1.21). 붙드는 양 `hold_volume` = 평적 몫(예전 50~140° 규칙) + 고봉 × (1 − sin²θ/sin²φ), θ = 입 법선과 **겉보기 위**(g − 담긴 흙 가속도, 위치 두 번 차분 저역통과 τ 0.05 s · 상한 2 g) 사이 각 → 넘친 흙은 겉보기 중력을 입 면에 투영한 쪽 입 가장자리로(선회 가속이면 버킷 옆). 그림 = 입 위 모임지붕 메시(`BucketLoadVisual`). GUI (`runs/heap_gui`, 터파기 한 사이클): 1.71 L 떠서, 끝까지 만 버킷으로 붐을 올리니 입이 뒤로 기울어 고봉 0.15 L 가 뒤로 흘렀고 선회 시작에 0.06 L, 상자에 1.56 L, 장부 오차 1e-18 m³, 18 fps. 오프라인 밸브 모델의 선회 가속은 버킷에서 0.4 m/s²(겉보기 중력 2°)라 고른 선회만으론 거의 안 흘린다) 아니면 앞으로
민다, 입이 기울면 넘친 만큼 입술 아래로 쏟는다. 힘(절삭 + 담긴 흙 무게)은 버킷 링크에 PhysX 텐서 API 로, 그 관절 토크는
`MeasuredValves(tau_soil)` 압력-유량으로. 흙은 버킷에만 힘을 준다(붐·암·차체는 메시를 지나간다). 굴착기는 보이지 않는
단단한 상자 위에 선다 — **두 작업장 땅 공통 `I.REAL_SITE_GROUND`**(11-25 사용자 "목표 말고는 딱딱해 안 파진다 — 굴착기 중심 1.8 × 1.8 m 는 흙처럼": 높이맵 전체가 z 0 아래 0.20 m 까지 흙, 굴착기 밑 pad·덤프 상자 밑만 단단 — 그 전엔 절토가 원지반 전체 z 0 단단이라 더미만 팠다. 오프라인 테스트: 두 작업장 모두 오른쪽 40°·뒤 180° 에서 버킷 가득. GUI `runs/site_ground_cut_gui`: 절토 오른쪽 40° 에서 원지반 11 cm 파서 1.47 L, 모니터 파랑 = 목표면 z 0 아래, 장부 오차 3e-18 m³, 19 fps. 칸 4.6 만(처음 3.96 만) — 흙은 CPU numpy, GPU 는 메시 그리기만): 절토 = 원지반 z 0(목표면, `progress` 의 `below_grade_m3` = 그 아래로 판 부피) + 앞 0.28 m 부터 높이 0.14 m·32° **원뿔** 더미 7.4 L(11-23 사용자 "10 스쿱 이내로 — 원뿔 모양으로": 부풀어도 8.8 L = 버킷 가득 6 번 · 상자 하나, 처음 0.40 m·0.20 m·86.8 L → 11-23 오전 실측 soilbox 앞 더미 크기 0.15 m·29 L), 터파기 = 바닥 −0.20 m +
굴착기 밑 pad(z 0) + 노란 목표 16 × 37 cm × 깊이 12 cm(11-21 사용자, 처음 20 cm = 바닥과 같아 과굴착 불가 →
`target_depth` 따로, `progress` 의 done 은 목표 깊이까지만 세고 더 판 건 `overdig_target_m3`, `I.REAL_CUT_SITE`·`REAL_TRENCH_SITE`, 날끝 도달 범위 안 — 테스트). 부피 장부
`BucketSoil.invariant()`(높이맵 + 버킷 − 부푼 양 = 처음). R 흙 리셋 · 1/2/3 재료. 담긴 흙은 버킷 안 덩어리로 그린다.
안식각 완화는 물리 step 당 4 회(1 회면 가득 찬 버킷이 미는 흙이 날개처럼 섰다). GUI 가상 키 한 사이클(중간 흙, 캡처 확인):
터파기(`runs/soil_height/trench_gui`) 1.47 L(2.2 kg) 담아 다 쏟음, 절삭 저항 최대 47 N, 흙 토크/한계 0.36/0.49/0.38, 붐
토크/한계 0.74, 밀림 0.008 mm, 장부 오차 4e-19 m³, 실시간 1.00 · 21 fps. 절토(`runs/soil_height/cut_gui`, 11-21 큰 더미) 저항 최대 65 N,
흙 토크/한계 0.47/0.56/0.39, 밀림 0.007 mm. 흙 step ≈ 1.2 ms(core, 완화 포함). 위 측정은 선회 잠금 상태라 쏟은 흙이 팔 평면(목표 위)에 떨어졌다.
현재는 기본 선회 허용(U/O, `--no-swing` 으로 잠금)이므로 옆에 쏟을 수 있다.
**'꾹 누르면 흙이 팍 튄다'(11-20, Codex `gpt-6-astra` high 읽기 전용 검토 2 회)**: 붐을 계속 누르면 차체 앞이 0 ↔ 28° 를 0.6 s
주기로 들썩이고 흙이 0.2 s 에 1.5~2 L 씩 밀려 30 cm 기둥으로 솟았다(`runs/soil_height/press_before_trench`). 원인 —
① 흙 저항이 **능동 힘**이었다(깊이로만 크기를 정해 버킷이 흙에서 빠져나가는 중에도 위로 94 N → 차체를 띄우고, 빠지면 0 →
떨어지며 박혀 한 번에 깎고 밀었다) ② 저항을 이미 흙 반력으로 줄인 밸브 목표 변화에서 정해 정지 토크에서 켜졌다 꺼졌다
③ 밀린 흙을 앞뒤 3 cm 띠에 몰아 한 step 에 16 cm ④ 묻힌 버킷의 쏟기 ↔ 도로 담기 순환 ⑤ 빈 구덩이 위 3 cm 에서도 주변 흙
깊이로 위 72 N(접촉이 아님). 고친 것 — 저항 방향은 레버 의도 유량(`TeleopValves.intent`, 흙으로 줄이기 전)·**접촉 판정**
(아랫면 − 그 밑 흙 5 mm 까지 그대로, 15 mm 에서 0)·**소산 조건**(실측 최저 꼭짓점 속도의 팔 평면 성분 쪽 힘을 깎는다 —
흙은 버킷을 밀어내지 않는다; 옆 성분까지 깎으면 옆 힘 ±30 N 이 생겨 선회 토크가 한계에 닿았다)·레버 중립에서 내려앉는 버킷은
연직으로 받침(ρ ≤ 90°, 버킷 말기 중에 켜면 뒤꿈치에 110° 쐐기로 위 89 N)·옆판 저항은 선회 명령(옆 성분 > 0.2)일 때만·
밀린 흙은 버킷 둘레 6 cm 고리에·쏟기는 반경 5 cm, 칸당 step 1 cm 상한, 입술 둘레가 묻혔거나 버킷 아랫면 2 cm 안 칸엔 안 쏟음·
버킷 띠 전체 cap + 떠날 때 완화 재개. 결과(v7): 누르기 기울기 진동 21 → 0 회, 0.1 s 밀린 흙 최대 2.07 → 0.56 L, 흙 최고 33 →
13 cm, 옆 힘 0.1 N, 밀림 7 mm. 꾹 누르면 차체 앞이 22° 까지 천천히 들려 멈춘다(흙 토크가 정지 토크를 넘음 — 단단한 땅은
51°). 굴착 사이클은 기울기·밀림 0, 저항 최대 41 / 54 N. 회귀 테스트 = `tests/test_soil_height.py` 끝 8 개(검토 재현 시나리오 — 기능을 끄면 실패하는 것 확인). 선회를 되돌릴 때 옆 힘도 따로 깎는다(옆 성분끼리만, 재검토: 34 W). 받을 칸 없는 밀린 흙은 깎은 칸으로 되돌린다(버킷 용량 초과 금지).
⚠️ **흙 힘 고치기 시도 → 되돌림(11-25, 사용자 "처음엔 저항해 안 파지다 나중에 파진다 — 밀리더라도 원래대로")**: 버킷을 박고 레버를 바꾸는 순간 ρ 가 110° 에 붙어 McKyes 가 발산(P 1350 N)하고 저항이 파괴 하중 그대로 외력으로 걸려 차체가 0.3 ~ 2.5 cm 밀리고 암이 역구동된다(검사 `runs/slide_check`, 지금도 그대로). 시도: (가) 반력 ≤ 관절 정지 토크 (나) ρ 상한 90° (다) 저항 램프 600 N/s → 밀림 0 이 됐지만 흙으로 차체가 안 들려 + 지지력(Terzaghi)·내려앉기 받침을 더했더니, 누르면 1 ~ 3 cm 에서 서고(정지 토크) 끌어야 파지는 조작감이 이상했다(`runs/slide_fix`·`lift_fix`·`lift_fix2`). 전부 되돌림 — 같은 키로 Isaac 수치가 고치기 전과 같다(`runs/revert_check`). 다시 고칠 땐 조작감(누르기 깊이)을 먼저 정할 것. ⚠️ 소산 조건은 뒤차분 속도라 양의 일을 다음 step 에 0 으로 만들 뿐 이산 안정성 증명은 아니다(검토 지적). 흙 상수는 실제 흙 값 그대로(모형을 실제 흙에서 쓴다 — 축척 안 함), 교정 `[TODO]`.
**이동 모드 = 궤도 주행 (Tab, 11-20, 사용자 "tab을 누르면 이동모드로 바뀌고 이동할 수 있게")**: core `travel`
(`TrackDrive`·`track_pads`·`split_pad_mass`). W/S 앞뒤 · A/D 선회 · SHIFT 빠르게, 팔·선회 키는 안 먹는다. 궤도 속도 = 사양
Lo 3.0 / Hi 5.5 km/h × √(1/14.5) = 0.22 / 0.40 m/s `[SPEC + Froude]`(RC 모형 실측 `[TODO]`), 램프 0.4 s · 제자리 선회 궤도 속도
0.5 배 `[SIM]`. 구현: 좌우 궤도마다 **접지판 링크**(보이지 않음, base_link 에 고정 관절 → Isaac 이 articulation 링크로 넣는다) =
바닥판(하부 메시 궤도 바닥보다 3 mm 아래) + 앞뒤 1/4 원 끝 조각(반경 궤도 + 3 mm, 0.3 mm 올림, 위끝 = 궤도 중간 높이), 각자
**PhysX 표면 속도**(PhysxSurfaceVelocityAPI, world 수평 방향을 로컬로 돌려 씀). 질량 0.1 kg × 2 는 하부에서 질량·1 차 모멘트·
관성까지 빼 기계 전체가 같다(테스트). 표면 속도 부호: 차체가 +v_s 쪽으로 간다(`REAL_TRACK_SURFACE_VELOCITY_SIGN`, 실측).
⚠️ 시행착오(헤드리스 `runs/teleop_real_drive*`): ① base_link 하나에 선속도 + **각속도 표면 속도** → 직진은 맞는데 선회는 요가
0° 그대로 원을 그리며 미끄러졌다 — 각속도 표면 속도로 차동 선회를 못 낸다. ② 바닥판만 → ≈ 20° 넘게 숙으면 하부 메시 둥근
끝이 먼저 닿는다(검토). ③ 끝을 원기둥 통째로 → 위끝이 상부를 뚫어 상부와 부딪혀 선회 토크/한계 34·운전실이 저절로 돌았다.
④ 옆모습 아래 절반을 볼록 껍질 하나로 → 평지 제자리 선회가 20 → 8 °/s 로 느려지고 뒤로 8.7 cm/s 끌렸다(바닥 근처 호 접촉).
⑤ 카메라 prim translate 직접 쓰기 → 뷰포트 조작기가 덮어써 안 따라갔다 → `ViewportCameraState`.
결과(`runs/teleop_real_drive6`): 직진 21.88 → 21.88 · 후진 −21.89 · Hi 40.12 → 40.11 cm/s, 제자리 선회 66(미끄럼 없는 값) →
**21.2 °/s**(옆 끌림 마찰, 뒤로 2.8 cm/s), W+A 13.8 cm/s · 18.1 °/s, 정지 중 흐름 < 0.1 mm, 선회 토크/한계 0.32. 붐으로 눌러 앞이
들린 채(0.178 m · 37°, 접지판 없을 때 0.177 m · 37° 와 같다) W → 뒤 끝 조각으로 0.22 m/s 밀고 가며 버킷을 끈다.
Tab 때 밸브 지연·1 차 지연·앞섬을 비운다(`valves.reset(tgt)`) — 안 비우면 이동 모드에서 버킷 5.5°·선회 10.5° 더 갔다(검토).
전속 선회 중 Tab 이면 그 자리에 세우느라 선회 토크가 잠깐 한계(1.0)에 닿는다(넘침 0.6°, `runs/teleop_real_drive_tabarm3`).
누르고 있던 W/S/A/D 등은 놓을 때까지 무시. 밀림 기준점은 궤도가 선 그 물리 step 에 다시 잡는다. GUI 가상 키(`runs/
teleop_real_drive_gui`) 캡처로 주행·카메라 따라가기 확인, 실시간 1.00. **Codex `gpt-6-astra`(high) 읽기 전용 검토 1 회**:
medium 3(둥근 끝·표면 속도 법선 성분·모드 전환 때 남은 유량) · low 3(밀림 기준 시점·접지판 질량중심/관성·부호 상수 위치)
전부 반영 → 재검토에서 주축 쿼터니언 직접 구현의 180° 부호 결함(medium, core `mass_props.principal` 재사용으로 해결)·튜닝 상수
위치(low) 지적 → 반영. 제한: 평지 전용(표면 속도가 world 수평), 흙 작업장(`--site`)에선 꺼짐(궤도가 높이맵 흙을 못 느끼고 단단한 바닥
상자 끝에서 떨어진다), 궤도는 그림상 안 돈다, 옆 끌림 마찰은 등방(실기 그라우저의 이방성 없음).
⚠️ **흙 작업장 주행 시도(11-20, 되돌림 — 사용자 "어려우면 원래대로")**: 흙 표면을 보이지 않는 정적 삼각형 메시 타일
(16 × 16 칸)로 만들고 충돌 그룹으로 접지판만 닿게 했다. 당시 프로브 구성(정적 삼각형 메시 + 상자 강체)에서 관찰한 것 —
① 정적 메시의 `points` 만 바꾸면 충돌 형상에 반영되지 않아 prim 을 지우고 다시 만들어 우회했다(타일 하나 ≈ 10 ms)
② 충돌 그룹 includes = 로봇 루트 + excludes = 접지판 경로로 instance 안 콜라이더(버킷·cab 등)까지 걸렀다(접촉 보고로 확인,
`invertFilteredGroups` 는 이 구성에서 효과를 못 봤다) ③ 표면 속도의 법선 성분은 거의 무시됐다(평지에서 연직 ±0.05 m/s →
높이 ±0.8 mm). 결과 — 평지 터파기 위·판 구덩이 쪽 주행, 팔을 앞으로 뻗은 채 절토 더미
(32°) 오르내리기는 됐지만, 시작 자세(붐 43° 들림)로 더미에 몰면 버킷이 밀려 암이 접히고 마루에서 뒤로 넘어졌고, 실측 지형은
차체 밑 마스크 경계의 7 cm 턱·좌우 비대칭 더미에서 넘어졌다. 1 cm 칸의 거의 연직인 턱(판 벽)에 접지판 끝이 박히면 튀었다
(받침 면을 경사 제한·다듬기로 깎아 줄였다). 재시도 후보(필수조건은 미확정): 받침 면·접촉 안정성, 주행 자세(무게중심),
궤도–흙 변형(침하·밀림)을 각각 따로 검증.
**덤프 상자(11-21, 사용자 "흙을 투하할 수 있는 상자 … 터파기 부피가 모두 들어갈 … 덤프트럭 상자 모양 … 45도")**: core `soil_height.DumpBox`(`I.REAL_DUMP_BOX`), 터파기 `Site.box`. 안치수 0.44 × 0.20 × 0.11 m = 9.7 L ≥ 목표 7.1 L × L 1.20 = 8.5 L(적재함 비율 길이/폭 2.2 · 높이/폭 0.55 — 1:14.5 실물 적재함 4.9 L 로는 모자란다), 중심 = 선회축에서 터파기 방향 왼쪽 45°·반경 0.55 m, **긴 변 = 반경 방향**(11-23 사용자 "선회해서 덤프할 때 방향과 일직선" — 트럭이 굴착기 쪽으로 후진해 선 자세: 뒷문 = 굴착기 쪽, 높은 앞 벽·차양 = 먼 쪽; 11-21 처음엔 긴 변 x = 옆에 나란히). 상자 안 흙은 **상자 좌표**(u 긴 변 · v 폭) 1 cm 격자라 돌아가 있어도 벽 = 칸 경계(축 정렬 격자에서 45° 벽을 만들면 계단 벽에서 대각선으로 샌다 — 그래서 상자 격자를 따로 돌렸다), `DumpBox.to_local/to_world`, 본 높이맵에선 칸 중심이 바깥 테두리 안인 칸(계단 모양)을 막고 벽 넘친 흙은 벽에서 한 칸 밖(막힌 칸이면 가까운 안 막힌 칸)으로. 씬은 상자 좌표로 만든 prim 에 이동 + z 회전. 같은 선회각에서 붐·암만 바꿔 뒷문 쪽 끝(암 접음)·앞 벽 쪽 끝(암 폄)까지 쏟을 수 있다(테스트). GUI(`runs/dumpbox_radial_gui`·`runs/dumpbox_radial_cut_gui`): 터파기 1.47 L 를 돌린 상자에 다 쏟음(위에서 본 캡처 `top/`), 장부 오차 6e-18 m³, 절토 T 교대, 실시간 1.00 · 20 fps. 앞(+x) 벽 3 cm 높게 + 차양. 상자 안 흙 = 상자 자기 높이맵(쏟은 원 · 안식각 완화는 상자 칸 안만, 벽에 붙은 칸이 벽 위끝을 넘으면 넘친 만큼 벽 바깥 칸으로 = 가운데 고봉 가능). 본 높이맵의 상자 자리 = `Site.blocked`(바닥 0 · `BucketSoil.cap0` = 받을 자리 0 → 완화·밀린 흙·쏟은 흙이 못 들어간다). 부피 장부에 상자 포함. 버킷은 상자 안 흙을 못 깎는다(쏟기 전용) — 상자 = 보이는 PhysX 정적 콜라이더(바닥판·벽·차양·윗테두리)라 부딪힌다. 씬: 상자 안 흙 메시는 칸 중심 + 안쪽 벽 면 테두리, 빈 칸·본 흙의 상자 자리는 바닥판 속으로 내려 숨긴다. 모니터: 버킷 최저점이 상자 테두리(+2 cm) 위면 **상자 모드**(기준 = 벽 위끝, '벽 위로 x cm — 버킷을 펴서 쏟기' / '벽보다 낮음 — 붐 올리기'), 옆모습·평면도에 상자·상자 흙, 글에 채움 %. GUI 한 사이클(`runs/dumpbox_gui`, 가상 키 Q 3 · W 2 · D 1.5 · E 4.5 · U 0.75 · A 3, `--view cab`): 1.47 L 를 상자에 다 쏟음, 장부 오차 7e-18 m³, 실시간 1.00 · 19 fps. ⚠️ 붐을 덜 올리면(E 3) 버킷이 벽 위끝에 걸려 펴지지 않고 0.2 L 만 쏟았다 — 모니터 상자 모드가 이걸 보여 준다. U 1 s ≈ 선회 68°.
**절토에도 같은 상자·모니터(11-21, 사용자 선택 '같은 상자 + 트럭 교대')**: 더미 86.8 L(부풀면 104 L)를 다 담는 적재함은 1.0 × 0.45 × 0.24 m 라 기계보다 크고 먼 끝이 안 닿는다 → 같은 9.7 L 상자를 같은 자리(왼쪽 45°)에 두고 **T = 트럭 교대**(`DumpBox.swap`: 비우고 대수·`shipped_m3` 를 센다, 장부에 보낸 흙 포함, R 이면 0). 상자 바깥 테두리에서 32° 로 더미를 걷어내는 규칙은 남겼지만, 긴 변을 반경 방향으로 돌린 뒤(11-23)엔 상자가 더미 발치에서 비켜나 걷어낼 것이 없다(긴 변 x 일 땐 86.8 → 82.8 L). 11-23 더미를 29 L → 7.4 L 원뿔(부풀어도 8.8 L < 상자 9.7 L — T 없이도 상자 하나)로 줄였다(위). GUI(`runs/cut_cone_gui`, 같은 가상 키): 한 번 0.89 L 떠서 상자에 0.67 L, 저항 최대 33 N, 키 스크립트가 붐을 원지반까지 눌러 앞 3.7 cm·7.6° 들렸다 복귀, 장부 오차 3e-18 m³, 실시간 1.00 · 21 fps. 29 L GUI(`runs/cut_small_gui`): 한 번 떠서(1.23 L) 상자에 0.7 L·T 교대, 저항 최대 98 N, 기울기 1.2°, 밀림 0.04 mm, 장부 오차 8e-17 m³, 실시간 1.00 · 19 fps. GUI(`runs/dumpbox_cut_gui`): 파서 상자에 쏟고 T, 장부 오차 6e-17 m³, 19 fps. 들어 올리며 선회하는 중 버킷 흙 0.97 → 0.67 L 가 입이 기울어 더미 위로 쏟아졌다(기존 쏟기 규칙, 가상 키 스크립트가 암을 편 탓).
**작업 모니터 = 머신 가이던스(11-20, 사용자 "옆에 목표치와 현재를 비교하는 모니터 … 조종하면서 볼 수 있게")**: core `guidance`(순수 numpy — 계산·그림·PNG, Jetson 에서도 쓸 수 있다) + `teleop_real.MonitorWindow`(뷰포트 **왼쪽**에 dock_in, 비율 0.40 — 0.27 이면 옆모습이 잘렸다; `--no-monitor`). 날끝 = 버킷 링크 자세 × `REAL_P_TIP`, 날 좌우 끝 = ± 버킷 폭/2(버킷 y), 팔 방향 = 버킷 y × 위. 목표면 `design_surface`: 터파기 = 목표 범위 안 −target_depth(0.12) · 밖 0, 절토 = 원지반 0, 실측 지형·흙 없음 = 없음 → 기준을 지금 흙으로. 허용 `REAL_GUIDE_ON_GRADE_M` 1 cm(실기 ±3 cm ÷ 14.5 = 2 mm 지만 1 cm 칸·키보드), 라이트바 1/3/6 cm. 그림: 옆모습(날끝 지나는 팔 평면 단면 — 흙·목표면·더 팔 흙 빨강·과굴착 파랑·파낼 수 없는 바닥·기계 옆모습 = `REAL_*_PROFILE`) · 평면도(하부 좌표, 흙 − 목표면 색) · 라이트바. 그림 ≈ 10 ms(numpy 래스터) → **그림 5 Hz · 글 10 Hz**: GUI 터파기 같은 가상 키 화면 19 → 16 fps(그림도 10 Hz 일 때 14 fps · 실시간 0.94), 실시간 비 1.00. ⚠️ Kit 한글 글꼴에 ↑↓ 화살표가 없어 '?' 로 나왔다 (— · ° 는 된다). 창 캡처 = `omni.kit.renderer_capture` `capture_next_frame_swapchain` — **영문 경로**여야 파일이 생긴다(한글 경로는 조용히 실패). 검증: 헤드리스 `--out` 2 s 마다 `monitor_*.png`(`runs/guidance_check` 터파기·`guidance_none` 평지 주행), GUI 창 캡처(터파기·절토+선회). 테스트 `tests/test_guidance.py`.
아직 없는 것: 흙(MPM) 결합(12 cm 버킷이면 입자 간격·흙 상수를 실제 크기 흙으로 다시 잡아야 한다), 흙 작업장 주행, brick 씬. 버킷은 사진(IMG_0503)대로 C 자 옆판 두 장(입 쪽 테두리가 등 쪽으로 오목) + 윗판→등→날을 감싸는 판(11-21 부터 윗판은 핀 아래, 핀은 브래킷 위) + 톱니 5 개
(처음엔 속 찬 사다리꼴이라 사용자가 "그렇게 안 생겼다"고 했다). 폭은 사양서 표준 2.5 m³ 버킷 1750 mm ÷ 14.5 = 12.1 cm —
모형 버킷 폭은 줄자 TODO(영상 톱니 간격으론 10~11 cm). 입 테두리·톱니 치수는 사진 비율 추정. 눈으로 보기: `python.bat sim_isaac\view_urdf.py --model real|sim` (TEMP 를 영문 경로로 바꿔 importer 를
돌리고 관절을 사인파로 움직인다. 빨간 점 = core FK 날끝 — Isaac 의 bucket_tip 과 0.00 mm, 11-18).
⚠️ 영상의 상부 뒤끝은 붐 핀 25.9 cm 뒤라 선회축 5.3 cm 면 꼬리 반경 20.6 cm(사양 24.9), 2 cm 면 23.9 cm — 선회 영상(1.6~2.5 cm)과
같은 쪽을 가리킨다. 줄자 5.3 cm(사용자 재확인)를 쓰지만 모순이 남아 있다.
영상 검산(ArUco 2.5 cm, 이웃 마커 상대 회전 중심 = 핀): 붐 49.9 · 암 23.5~23.9 · 날끝 16.3~17.0 cm.
선회축은 붐 핀 5.3 cm 뒤 평면 · 붐 핀 높이 17.5 cm · 붐은 좌우 가운데 (줄자·사용자 확인).
Isaac Sim 6.2 URDF importer(11-18 확인): ⚠️ 사용자 이름이 한글이라 `%TEMP%` 그대로면 `No mapping for the Unicode character` 로
실패 → `TEMP`·`TMP` 를 영문 경로로. 결과 USD 는 `Physics` variant 를 `physx` 로 골라야 관절·질량이 보인다. 가져온 드라이브 강성은
0 이고 cab 은 ±inf(PhysX 위치 감김) — 시뮬은 계속 `assets/excavator/excavator.usd` + `_bootstrap` 을 쓴다. 실기 URDF 는 형상·질량이
없어 열어도 화면에 아무것도 없다(Jetson·ROS 용). ⚠️ 선회 영상 분석은 선회축 거리
1.6~2.5 cm · 핀 높이 18~19 cm 로 둘 다 어긋났다 — 안 보이는 점(선회축)은 영상 하나로 정하지 말고 줄자로.

## 실기와 맞춘 것 — 관절 한계·작동기 (2026-11-10, 사용자 "현실과 다른 것들을 찾아서 수정")

실기 기준은 질량 모델과 같은 14 t 급 휠 굴착기 — **Hyundai HW140 사양서**(13.9 t, 4.6 m 모노 붐 + 3.0 m 암: 최대 도달
8.78 m · 굴착 깊이 5.75 m · 굴착 높이 9.07 m, 버킷 굴착력 87.3 kN, 암 굴착력 55.9 kN, 선회 11.6 rpm). 근거·수식은
`interface.py` 의 관절 한계·작동기 모델 주석, 수치 단언은 `tests/test_core.py`.

- **관절 한계는 에셋 값이 아니다.** USD/URDF 의 한계는 Unity 게임 컨트롤러 값(`assets/excavator.urdf` 머리말)이라 실기와 달랐다.
  `_bootstrap.set_arm_joint_limits`(= `set_arm_drive_gains` 가 부른다)가 `I.JOINT_LIMITS` 를 USD 관절에 써 넣는다. USD 파일은 그대로.

  | 관절 | 에셋 | 지금 | 근거 |
  |---|---|---|---|
  | stick 접기 | +70° | **+44°** `[SIM]` | 보이는 메시 간섭 스캔: 46.3° 에서 버킷이 붐 밑면에 닿고 55° 부터 스틱이 붐을 관통. 44° = 버킷–붐 0.125 m |
  | boom 내림 | +29.2° | **+65°** `[SPEC 추정]` | 붐이 수평 아래로 못 내려갔다. 지면 stance 최대 굴착 깊이 3.06 → 5.72 m (HW140 5.75) |
  | stick 펴기 | −40.9° | **−59°** `[SPEC 추정]` | 최대 도달 8.03 → 8.85 m (HW140 8.78). −72° 에서 스틱 윗귀가 붐에 닿는다 |
  | bucket 열기 | −5.7° | **−30°** `[SPEC 추정]` | 날끝 선이 스틱 연장선에서 11° → 36° 열림. −70° 에서 스틱에 닿는다 |
  | cab | ±180° | **연속** `[SPEC]` | ±10 바퀴 유한 한계. ⚠️ 한계를 없애면(±inf) PhysX 가 위치를 ±2π 에서 감아 위치 드라이브가 폭주(실측) |

  boom 올림 −40°·bucket 말기 +159.3° 는 그대로. **최대 굴착 높이는 7.67 m 로 실기 9.07 m 에 못 미친다** — 스틱 + 버킷이 실기보다
  0.36 m 길어 도달과 높이를 같이 못 맞춘다(에셋 형상). cab 은 폭으로 정규화하지 말고 (sin, cos) 로 넣는다. `[−1,1]` 위치 행동·표본
  추출처럼 폭이 필요하면 `I.JLIM_*_NOMINAL`(cab ±π). 스크립트 굴착 사이클은 하역 때 버킷을 −0.05 → −0.47 rad 까지 여는 것만 달라졌다.
  ⚠️ **cab 이 몇 바퀴 돌아 있을 수 있다**: 계획한 관절열(±π 가지)을 누적 각에서 그대로 이어 붙이면 그 바퀴 수만큼 되감는다
  (한 바퀴를 2 s 에 = 4.7 rad/s, 검토에서 찾음) → 텔레옵 C 자동 사이클은 `S.cycle_entry` 로 가까운 가지에 맞추고 진입 속도도
  관절 속도 한계 안으로 늘린다. 계획을 누적 각에 붙이는 새 코드는 같은 함수를 쓴다.
- **작동기 모델 `I.ACTUATOR_MODEL`**: `"spec"`(기본) = 관절별 토크·속도 한계 `I.arm_max_torque()`·`I.arm_max_velocity()` —
  붐 300 · 스틱 240 · 버킷 110 kN·m, 0.6 / 1.0 / 1.4 / 1.21 rad/s. `"replay"` = 예전 공통값(200 kN·m · 5 rad/s),
  `view_demo` 기본. `TeleopValves` 정지 토크·스모크 `dig_saturated_fraction` 도 관절별(`max_effort_fraction` 추가).
- ⚠️ **선회 토크는 아직 200 kN·m `[TODO]`** (실기 ≈ 40 kN·m, 33~47). 강한 위치 서보에 40 kN·m 를 그대로 넣으면 목표를 속도로
  적분하는 조작에서 릴레이처럼 흔들렸다(Isaac 실측, 0.6 rad/s 로 2 s 돌리고 놓기): 목표 그대로 → ±0.2 rad 로 10 s 넘게,
  실측 ± 0.15 rad(`BB_TGT_LEAD`) → ±0.08 rad 로 10 s 넘게 (200 kN·m 는 1.6 s 정착). 목표를 '예측 위치 ± 0.005 rad' 로 묶으면
  0.6 rad/s 에선 섰지만 1 rad/s 이상에선 놓아도 계속 가속했다 → 쓰지 않았다. 내리려면 선회를 속도형(속도 목표 + 감쇠 2.5e5 +
  앞섬 제한)으로 바꾸고 목표를 만드는 스크립트 전부를 같이 고친다.
- **남은 차이(안 고침)**: 스틱 PhysX 콜라이더 0.52 m 상자(보이는 스틱 3.8 m), 버킷 폭 1.9 m·≈ 1.4 m³(실기 표준 1.0 m·0.58 m³),
  팔–cab·차체 self-collision 없음(버킷을 어떻게 두어도 안 닿는 stick 은 붐 각에 따라 19~34° 까지 → `SOIL_TASK_JLIM_HI`),
  붐 내림 쪽 실린더 면적 절반(드라이브 한계는 양방향 같다), 유압 밸브·관로 동특성 없음.
- ⚠️ **옛 한계로 학습한 정책**(brick-box PPO·연속 굴착 추종기)은 관측 정규화(관절 한계 폭)와 구동 한계가 바뀌어 다시
  검증해야 한다. 옛 값은 `I.JOINT_LIMITS_USD` · 작동기 `"replay"`. brick·연속 굴착 스크립트는 이번에 Isaac 에서 다시 돌리지 않았다.
- **바꾼 뒤 기준선(11-10, `runs/reality_fix`, 중간 흙·실기 질량)** — 전부 판정 통과:
  smoke 고정 하역 **465 kg**(454), 흙 밖 추종 0.006 / 흙 속 처짐 0.035 rad(0.055), 관절 토크 최대/한계 0.61·0.60·0.44·0.03.
  ground stance 하역 **406 kg**(470)·기울기 2.2°·들림 0.08 m·밀림 0.07 m(1.25°·0.05·0.04 — 붐·스틱 토크 한계가 올라 차체가 더 들린다).
  Isaac Lab 4 env **458~463 kg**(447~453). `view_demo --headless`(replay): 추종 평균 0.053 / 최대 0.141 rad(cab — 질량 모델 절의
  이유 그대로), FK vs 시뮬 최대 0.0005 m — 한계를 덮어써도 11-03 과 같다. `--actuator spec` 는 버킷 추종 0.19 rad: ep_0044 버킷
  최고 속도 1.35 rad/s 가 속도 한계 1.4 에 붙어 한 번 뒤처지면 못 따라잡는다(토크는 54/110 kN·m, FK 0.0010 m).
  `tools/mpm_validate.py` 는 **수동토압** 세 항목이 늘었다(매끈한 판 6.4 vs Rankine 6.66 kN/m, 표는 `docs/soil_mpm.md`) — 흙 재료 상수는 그대로.
  연속 선회 + 자동 사이클(GUI 텔레옵 가상 키 `E:1.5,U:8,C:0.1`, `runs/reality_fix/teleop_turns`): cab −0.71 → 6.55 rad(2π 를 넘는다)
  를 0.92 rad/s 로 추종 오차 0.016 rad, C 진입은 가까운 가지(5.57 = −0.71 + 2π)로 최고 0.96 rad/s — 되감지 않는다.
  검토: Codex `gpt-6-astra`(effort high) 읽기 전용 검토 1 회 — 위 되감기 결함·검증 허점·출처 태그를 반영했다.

## Isaac Sim 6.2.0 확정 사항 (2026-10-19 실측, `6.2.0-rc.14+release.52805`)

6.0.1 과 같은 스크립트를 양쪽에서 돌려 A/B 로 확인했다. **수치가 소수 넷째 자리까지 같다.**

| 확인 | 결과 (6.2.0) |
|---|---|
| `probe_excavator.py` | DOF 순서·관절 한계 4개·드라이브 원본값 모두 6.0.1 과 동일 |
| `probe_sensors.py` | 관절 읽기 OK, IMU OK (6.0.1 과 동일값) |
| `view_demo.py --headless` | 추종오차 평균 0.0082 / 최대 0.0197 rad, FK vs 시뮬 최대 0.0003 m (USD 원본 질량 = `--mass-model usd`. 실기 질량은 아래 질량 모델) |
| `scene_bringup.py --headless` | 관절·IMU·RGB-D(848×480, 커버리지 65%) 모두 판독 |
| `collect_boulder_demo.py` (GUI) | 380 brick 더미·드롭존·키보드 조작 OK (10-20). R·B·X 는 키 이벤트 구독 + `Excavator Teleop` 패널 |
| `collect_boulder_demo.py --headless --lidar` | 기본 = 정면 고정 삼각대(world 12.7,0, 높이 3 m, 숙임 10°), 512×10 Hz: 약 2.4만 점/회전, 파일 중심 오차 **0.39 m**(앞면만 보여 센서 쪽 치우침), 높이 1.54 m. `--lidar-mount cab --lidar-res 1024`: 5.7만 점, cab 4 초 훑기 60 scan 누적 **0.27 m** (10-20) |

- ⚠️ **deprecated 경고:** 6.2.0 에서 `isaacsim.core.api` · `core.prims` · `core.utils` ·
  `sensors.camera` · `sensors.rtx` 가 `extsDeprecated/` 로 옮겨졌다. 지금은 그대로 로드된다.
  후속 버전에서 빠질 수 있다 — 대체는 `isaacsim.core.experimental.*`, `isaacsim.sensors.experimental.rtx`.
  `_bootstrap.load_api()` 가 후보 경로를 차례로 시도하니 이전 시 거기에 후보를 추가한다.
- API: `isaacsim.core.api.World`, `isaacsim.core.utils.stage.add_reference_to_stage`,
  `isaacsim.core.prims.SingleArticulation`. 위치 타깃은 `apply_action(ArticulationAction(...))`.
- IMU 는 `isaacsim.sensors.experimental.physics.{IMU, IMUSensor}` (6.0.1 과 동일, 신 API).
- Ouster 프로파일: `OS1_REV6/REV7_{32,128}ch{10,20}hz{512,1024,2048}res` 있음. **OS1 SR 전용은 없다**
  → 128ch 프로파일 + SR 거리 스펙으로 클리핑.
- LiDAR API: `isaacsim.sensors.experimental.rtx.{Lidar, LidarSensor, parse_generic_model_output_data}`
  (신 API). `Lidar.create(path, config="OS1", variant=...)` 의 센서 에셋은 **온라인 에셋 서버**에서
  받는다(인터넷 필요). `CARTESIAN`·`WORLD` 출력으로 받아 world 점군을 그대로 쓴다. 래퍼는
  `sim_sensors.OusterSim`. ⚠️ 내장 `draw-point-cloud` writer 는 `doTransform=True` 라 WORLD 점에 센서
  자세를 한 번 더 곱해 지면이 기울어진 벽으로 그려진다(10-20 GUI 실측) → 쓰지 않고 `OusterSim.show()` 가
  검출에 쓰는 점을 `isaacsim.util.debug_draw` 로 직접 그린다(자홍=지형, 회색=몸·팔 제거분).
- LiDAR 장착 기본은 **기체 정면 고정**(`LIDAR_MOUNT="front"`, 사용자 결정 10-20 — 파일·드롭존
  대칭축 위, 두 구역보다 멀리서 기체를 마주 봄). 스캔 밀도는 OS1 실제 모드만(`LIDAR_MODES`,
  `lidar_isaac_variant()`), GUI 표시는 `LIDAR_SHOW_MAX_POINTS` 로 솎는다(검출엔 전체 점).
- ⚠️ (cab 장착 시) **LiDAR 를 수평으로 달면 가까운 파일이 안 보인다.** 수직 FOV ±22.5° 라 높이 4.7 m 에서 지면이
  11.9 m 밖에서야 잡힌다(실측). 그래서 앞으로 40° 숙여 단다(`LIDAR_PITCH_DEG`). 그 대신 cab 이 향한
  쪽만 가까이 보므로 **한 scan 으론 파일 반쪽만 보여 중심이 치우친다**(실측 0.77 m) → cab 을 돌리며
  `LidarMap` 에 누적한다(0.27 m). 버킷(폭 1.9 m)은 팔 선분 반경 0.8 m 로 안 지워져 파일 높이가
  2.57 m 로 오염됐다 → 버킷 구간만 1.3 m.
- **DOF 순서는 자연 순서가 아니다** `[cab, wheel×4, boom, stick, bucket]`. 런타임엔 **이름으로 조회**.
- **회전 드라이브 USD 속성은 degree 기준.** `set_arm_drive_gains()` 가 rad↔deg 변환
  (강성·감쇠 ÷57.296, 속도 ×57.296). 인자는 rad 기준. **`world.reset()` 전에 호출.**
  USD 원본 게인(stiffness 625)은 너무 물러 붐이 중력에 주저앉는다 → 1.6e7 / 2.5e4 사용.
- **MPM 흙 결합 (11-01 실측, 자세한 건 `docs/soil_mpm.md`)**: MPM 버킷 = FK(관절 목표 + 저역통과(실측 − 목표),
  τ 0.3 s). 실측 자세를 그대로 쓰면 분할 결합의 부가질량 불안정으로 떤다. **Isaac Lab 은
  `PhysxCfg(enable_external_forces_every_iteration=False)` 필수**(Isaac Sim World 기본값과 같게) — Lab 기본 True 에선
  같은 흙 반력에 붐이 2.6 m 튀었다. 사용자 이름이 한글이라 NVRTC 가 임시 경로를 못 쓴다 →
  `soil_mpm.use_ascii_temp()` (warp 를 쓰기 전 import 만 하면 된다).
  사람·정책이 관절 속도를 직접 낼 땐 버킷을 흙에 찍는 반력이 구동 한계를 넘어 팔이 튄다 → 텔레옵은 흙 반력의
  관절 토크로 속도를 줄이는 유압 압력-유량 특성(`TELEOP_STALL_FRACTION`)을 쓴다. MPM 버킷을 실측 쪽으로
  당기는 방법은 더 나빴다(2.3 MN).
  **공용 드라이브 감쇠(2.5e4)는 감쇠비 ≈ 0.03** 이라 흙에 눌린 팔이 늦은 흙 반력(음의 감쇠)에 출렁였다 → MPM 흙 씬은
  `MPM_DRIVE_DAMPING`(2.5e5) + 목표 속도를 드라이브 속도 목표로 함께 건다. 텔레옵 키 → 목표는 계단으로 바꾸지
  말고 `soil_mpm.TeleopValves`(스풀·릴리프·한계 쿠션)를 거친다 — 계단·점프 목표는 MPM 버킷이 흙을 때려
  입자를 튀겼다(11-01).
  **흙은 굴착기 전체와 부딪힌다**: 버킷 = USD 콜라이더 여섯 장, 차체·cab·붐·스틱 = **보이는 메시** 껍질
  (`MPM_LINK_SHELL_M`). PhysX 콜라이더는 링크마다 상자 하나라 모양이 다르고, ⚠️ **USD 스틱 콜라이더는 관절 부근 0.52 m
  상자뿐**이다(보이는 스틱 3.8 m) — PhysX 충돌(brick·지면)에 스틱을 쓸 땐 에셋부터 고친다.
  ⚠️ **보이는 버킷은 윗판이 막혀 있고 입구가 앞(x = 0 면)**인데 USD 버킷 콜라이더엔 윗판이 없고 옆판 안쪽면이 보이는
  벽과 같다 → MPM 은 `S.BUCKET_MPM_PANELS`(옆판 5 cm 안으로 + 윗판)를 쓴다. 안 그러면 흙이 옆벽을 뚫고 나와 보였다(11-01).
  **PhysX 입자(PBD) 비교(11-03, `smoke_soil_pbd.py`)**: PBD 입자는 굴착기 articulation 링크에 **힘을 되돌리지 않는다**(버킷에
  입자 958 kg → 붐 토크 변화 0, 같은 질량 강체 상자 29 kN·m) → 흙 저항·담기는 양(MPM 의 1/10)·들림을 못 잰다. 보기용만.
  표는 `docs/soil_mpm.md`.
  **기본 흙 = 건조·축축한 모래의 중간**(ρ 1750, 겉보기 점착력 1.5 kPa, 인장 0.5 kPa, φ 33° — 사용자 결정 11-03),
  더미 11 m³(r 2.6/h 1.56). 프리셋: `S.DRY_SAND`(1600·0·0), `S.MOIST_SAND`(1900·3 kPa·1 kPa, 11-02~03 기본),
  이름표 `S.MATERIALS`·`material_from_name()` — smoke·텔레옵 `--material default|dry|moist`, 텔레옵 GUI 는 **1/2/3 키·패널 버튼**
  (건조/중간/축축)으로 실행 중 바꾼다(`MPMSoil.set_material` + 더미 리셋 — 파던 흙의 응력이 옛 재료 것이라 리셋한다, 11-03 확인). 완전 포화·수중 흙은 간극수압이 필요해 이 단상 모델로 못 푼다. 중간 흙 기준선
  (`runs/soil_damp`, 실기 질량): smoke 하역 **454 kg**(축축 572·건조 197), 흙 속 처짐 0.055 rad(축축 0.116), ground 470 kg·
  들림 0.05 m, Lab 447~453 kg. 스모크 판정은 흙 밖 추종 < 0.05 / 흙 속 처짐 < 0.15 rad.
  `tools/mpm_validate.py` 는 무점착 검증이라 `S.DRY_SAND` 를 명시한다(기본 재료로 돌려 11-02 부터 실패하던 것, 11-03 수정).
- **서는 방식 `--stance`(11-03, `I.BASE_STANCES`)**: `pinned` = base 고정·1.435 m(바퀴가 0.6 m 떠 보인다 — 재생·검증·
  기준선, smoke·Isaac Lab·view_demo 기본), `pad` = 0.6 m 지지대 위 바퀴(1.435 m, 옛 `--free-base`), `ground` = **지면에
  바퀴로**(0.835 m, 실기처럼 — `collect_boulder_demo`·`teleop_soil_mpm` 기본, 사용자 결정 11-03). 흙 더미·드롭존·brick 은
  지면 기준이라 그대로고 팔 경로는 IK 가 실측 base 로 푼다. ground 실측(`runs/stance_ground`): smoke 통과·하역 407 kg·
  흙 반력으로 말기 중 0.11 m·3.4° 들림·밀림 0.08 m, 텔레옵 붐 6 s 내리기 → 0.52 m·18° 들렸다가 붐을 올리면 네 바퀴 접지.
  brick 시작 자세는 1.435 m 기준이라 ground 에선 버킷이 더미 가장자리에 걸렸다 → tip world 위치·피치를 같게 IK 로 다시 푼다.
- base_link 높이는 씬 배치값(빈 씬 0.7021 m, ep_0044 씬 1.435 m). `K.geom_from_scene()` 으로 읽어 쓴다.
- **free base(`--free-base`, 11-02)**: 차체 들림·기울기 재현. `collect_boulder_demo.py`·`teleop_soil_mpm.py`·
  `smoke_soil_mpm.py`(Isaac Sim). Isaac Lab env 는 아직 고정만. `_bootstrap.mount_base()` → `stand_base_on_pad()`:
  바퀴로 서면 base 0.835 m(`BASE_Z_ON_WHEELS`)라 씬 기하를 지키려 바퀴 아래 **0.6 m 지지대**를 깔고 base 1.435 m 에
  세운다. 매 step `sim_sensors.BaseReader` 로 base 자세를 읽어 `geom.with_base_pose()` → FK·MPM 링크 껍질·흙 토크·
  LiDAR self-filter 가 기운 차체를 따라간다. 판정은 core `base_state.py`(바퀴 간격 > 2 cm = 들림).
  검증 `sim_isaac/probe_free_base.py`: 버킷으로 땅을 누르면 앞 0.17 m / 뒤 0.21 m 들리고 팔을 들면 돌아온다.
  ⚠️ `FilteredPairsAPI` 를 articulation 링크에 걸면 **articulation 전체**가 상대와 안 부딪힌다(지면 뚫고 낙하) →
  CollisionGroup 으로 거른다. ⚠️ 원기둥 바퀴의 점 접촉은 브레이크를 잡아도 0.1~0.25 mg 에 미끄러졌다 → 바퀴에
  접지면 상자(`WHEEL_PATCH_SIZE_M`)를 달아 그걸로만 지지대에 닿게 했다. ⚠️ **USD 바퀴는 20 kg·차체 8 t(질량비 400:1)라
  PhysX 접촉 마찰이 μ·mg 를 못 버텼다**(접지면 상자로도 0.4 mg 에 미끄러짐, GUI 굴착 한 번에 차체 0.36 m 끌려옴) →
  free base 는 바퀴를 실기 수준 `WHEEL_MASS_KG`(350 kg/코너)로 바꾸고 차체에서 빼 총질량·무게중심을 유지한다
  (`_bootstrap.set_wheel_mass`). 이제 μ 0.4/0.8/1.6 → 미끄럼 ≈ 0.45/0.8/> 0.94 mg, 스크립트 굴착 한 번에 밀림
  0.23 → 0.11 m(이 사이클의 흙 견인력 최대 125 kN > μmg 94 kN 이라 실기도 밀릴 수준), GUI 사이클 0.36 → 0.08 m (11-03).
  붐을 계속 내리면 버킷이 받친 채 차체가 0.6~1.2 m·20~28° 까지 들린다(cab 이 돌아 있으면 옆으로 구른다. 정적 전도각
  ≈ 36°, USD 원본 질량 기준 — 실기 질량 모델에선 ≈ 29°). 붐 구동 200 kN·m 가 앞 들림에 필요한 ≈ 120 kN·m 보다 커서다 — 실기도 붐으로 차체를 들어 올린다.
  들림 보고는 `base_state.LiftTracker`(사건이 끝날 때 최대값). GUI 패널 한글은 `korean_font_args()` 를 SimulationApp
  `extra_args` 로 준다(Kit 기본 글꼴 아틀라스엔 한글이 없어 '???' — omni.ui 스타일 font 만으론 안 됐다).
  MPM 흙은 지지대를 모른다(`[TODO]`).
- **질량 모델(11-03, `I.MASS_MODEL`, 고정·free 공통)**: USD 원본(하부 8 t · 상부 3 t · 앞 작업장치 0.85 t = 11.9 t)은
  14 t 급 실기(운전 질량 14.1~14.6 t, 앞 작업장치 ≈ 2.5 t, 카운터웨이트 ≈ 2.5~3 t)와 달랐고, **USD 스틱 질량중심이 스틱
  관절 위**(관성 7.9 kg·m², 0.5 m 상자 수준)·붐 질량중심이 굽은 붐이 아닌 관절 중점이었다. `"spec"`(기본):
  `_bootstrap.apply_machine_mass()` 가 붐 1100·암 실린더 150·스틱 600·버킷 실린더 100·버킷 500 kg(`ARM_LINK_MASS_KG`
  `[SPEC 추정]` — 부품 질량표는 공개 자료로 못 찾음)으로 바꾸고, 붐·스틱·버킷 질량중심·관성은 **보이는 메시를 균일 강판
  껍질**로 계산한다(core `mass_props`, 스틱 질량중심 (0.08, 0, −1.25)). 카운터웨이트 3 t 를 하부에서 cab 뒤로 옮긴다 → 총
  13.5 t, 무게중심은 휠베이스 가운데 앞 0.34 m·지지면 위 1.5 m(옆 정적 전도각 ≈ 29°). `mount_base()` 가 부르고, base 를 직접
  고정하는 스크립트는 따로 부른다(두 번 불러도 한 번만 적용). `"usd"` = 원본(옛 기준선·학습된 정책 재현, `view_demo --mass-model`).
  바뀐 기준선(`runs/mass_spec`): smoke 하역 572 kg, Lab 573~586 kg, free smoke 345~353 kg·기울기 ≈ 4°·밀림 0.1 m,
  probe 들림 앞 0.17 / 뒤 0.21 m(그대로). ⚠️ **데모 재생 cab 추종이 0.020 → 0.14 rad**: ep_0044 는 선회를 0.1~0.2 s 만에
  0 ↔ 0.9 rad/s 로 바꾼다(8 rad/s²). 상부 관성 ≈ 5 만 kg·m² 에선 ≈ 400 kN·m 가 필요해 구동 한계 200 kN·m 에 걸린다(원본 질량도
  이미 204 kN·m 로 한계에 닿아 있었다). 실기(선회 토크 수십 kN·m)도 못 내는 가속이라 게인으로 맞추지 않았다 — 감쇠 1e5~6e5
  A/B 도 0.09~0.10 rad. FK 대조(0.0005 m)는 그대로. 실기 선회 토크·질량 실측은 `[TODO]`.

## 기능의 현재 상태

| 기능 | 파일 | 상태 |
|---|---|---|
| **기본: 실기 모형 텔레옵** | `sim_isaac/teleop_real.py`, `assets/urdf_real/` | 궤도로 지면에 서기·유압 밸브·관통 막기·PC490LC-11 디자인 v6·실시간 맞추기·**Tab 이동 모드(궤도 주행, 평지)**·**작업 모니터**(머신 가이던스, `excavator_core/guidance.py`). `--site cut|trench` = 높이맵 흙 절토·터파기(`excavator_core/soil_height.py`, 절토·터파기 모두 왼쪽 45° 덤프 상자 + T 트럭 교대). MPM 흙·brick·LiDAR 없음. 한계·토크·속도 보정 `[TODO]` |
| **1차 연구: 절토 2 계층 RL** | `phase1_rl/`, `sim_isaac/phase1_isaaclab_backend.py`, `learning/train_phase1.py`·`eval_phase1.py` | 명세서 `Phase1_IsaacLab_RL_Spec.md` 구현(12-09). 학습·평가 = 절토(더미 모양·재질·위치 랜덤), 터파기 = 시험용. 하이퍼파라미터 `phase1_rl/config.py`, 알고리즘 `phase1_rl/ppo.py`. 백엔드 isaaclab(PhysX) / torch(근사). 규칙 배토(간격 10 cm·트럭 중앙·트럭 흙 리셋). **흙 = main-2 `soil_grid`(12-13, `phase1_rl/grid_soil.py`, `sim.soil_model`)** — 예전 체크포인트는 예전 높이맵 흙. 학습 현황판 `tools/phase1_dashboard.py`(실시간 그래프). 정책 보기 `learning/view_phase1.py`(Isaac GUI, 흙·트럭 메시 + teleop_real 과 같은 작업 모니터(`phase1_rl/guidance_bridge.py`, 12-11) · 보기 기본 더미는 학습 범위 위쪽 끝 0.12 ~ 0.16 m — 꼭대기는 흙 띠 0.35 ~ 0.85 m 양쪽 30° 깎기로 14.4 cm 상한(학습 지형도) — Lab 3.0 은 `visualizer=["kit"]` 라야 창이 열린다, env 1 개라 `--device cpu` 기본 — GPU 는 실시간 0.24 배; cpu + torch 스레드 1 + inference_mode + 뒤처지면 그리기 건너뛰기(최소 4 step 에 한 번)·흙 메시 5 Hz → 실측 ×0.96~1.0, 완화는 이웃 8 방향을 한 번 덧댄 조각으로 relax 25 → 10 ms). 학습 흙(`terrain.py`)은 core 흙과 같은 버킷 움직임에서 15 % 안(12-10 맞춤 — 옆판 폭·물리 step 마다 완화, 버킷 = 입만 열린 고체). Isaac Lab 1024 env = 10.4 GB·반복 17 s (RTX 5070). Codex `gpt-6.2-astra` high 검토 10 회(18 · 15 · 13 · 7 · 6 · 3 · 4 · 3 · 2 · 2 건) 반영. 학습 결과 아직 없음. **`docs/phase1_rl.md`** |
| brick(boulder) 상호작용 (실물 크기) | `sim_isaac/collect_boulder_demo.py` | 6.2.0 동작(GUI 확인). 키보드 텔레옵 scoop→swing→드롭존 dump, 데모 npz 저장 |
| 관절 각도 센싱 | `excavator_core/sensors.py`, `sim_isaac/sim_sensors.py` | **흉내 수준으로 고정**(sim 관절값 → `JointState`). 엔코더 모델링은 각자 확장 |
| 흙(MPM)–굴착기 상호작용 | `soil_mpm/solver.py`(Warp), `excavator_core/soil_mpm.py`, `sim_isaac/soil_mpm_scene.py`·`smoke_soil_mpm.py`·`teleop_soil_mpm.py`, `sim_isaac/isaaclab_soil_mpm_env.py`·`run_isaaclab_soil_mpm.py` | Kumar lab(UT Austin) CB-Geo Mohr-Coulomb·마찰 접촉 이식, 양방향 결합(버킷·스틱·붐·cab·차체 전부와 충돌, 11-01). Isaac Sim·Lab(4 env) 스크립트 사이클 통과(11 m³ 더미, 11-03 기본 = 건조·축축 중간 흙·실기 질량 ≈ 450 kg 하역). 키보드 텔레옵 GUI 확인(11-01, brick 과 같은 키 + B 리셋·C 자동 사이클·P 캡처·1/2/3 흙 재료). 재료 보정은 `[TODO]`. **`docs/soil_mpm.md`** |
| 3D LiDAR pile 검출 | `excavator_core/lidar.py`(self-filter·누적 지도·검출) + `gridmap.py`, `sim_sensors.OusterSim`, `collect_boulder_demo.py --lidar` | 6.2.0 동작(GUI 확인 10-20). 정면 고정(기본)/cab 장착 선택. 장착 위치·숙임·SR 최대거리는 `[TODO]` — 실험장 배치·데이터시트로 확정 |

brick 특성: 직육면체 5종(analytic box collider → 수백 개도 실시간), HCP 원뿔 더미 world(4,−3),
드롭존 world(4,3) r 1.5 m + 울타리 0.8 m. `--randomize` 로 최장변 분포(normal/rosin_rammler/
loguniform)·밀도·마찰 조절, 분포는 데모 npz `dist` 에 기록. 자세한 노브는 스크립트 docstring.

## 1차 연구 RL (12-09) — 확정 사항
- **흙·굴착기 = main-2 것(12-13, 사용자 "teleop_real --site trench 의 흙·굴착기로 바꿔줘", "새 흙·굴착기 모델은 수정하지 말고 이식,
  학습은 다시")**: main-2 를 merge(7bf0e58, main-2 워크트리는 안 건드린다). `sim.soil_model` "grid" = `soil_grid`(Warp GPU 1 cm) +
  `WorksiteValves` 배치판(`ValveBank(mode="worksite")`, core 와 1e-4 rad) + worksite 드라이브·PGS·60 Hz × 3 + 궤도–흙 접촉으로 선
  free base + 다섯 링크 렌치(`WorksiteContact`) + 트럭·apron 콜라이더. 트럭은 soil_grid 에 고정(왼쪽 45°)이라 **트럭 방위 무작위 =
  차체 시작 yaw**(`grid_soil.GridTerrain`, ψ = 45° − β; 커널은 안 고쳤다). 분석 격자 = soil 격자에서 잘라 낸 192²(±0.96 m).
  새 학습(`train_phase1`)은 grid, 예전 체크포인트는 height(`from_checkpoint`) — 새 흙으로 이으려면 `--set sim.soil_model=grid`,
  보기는 `view_phase1 --soil grid`(teleop_real `--site` 와 같은 PC490 외형·흙 그림). 자세한 표는 `docs/phase1_rl.md` '흙 모델'. 함께 고침: 예전 흙 스냅샷이 목표면을 버려 Step 3 재생·
  검증 지형의 목표면이 0 이었다. 검토 뒤(12-13): 리셋 env 의 남은 흙 렌치 비우기 · 흙 모델이 다른 Replay 항목 버리기 · 덩어리별
  덤프 방위 · `eval_phase1 --site cut` 지형을 env 하나씩 시드 seed + k 로(뷰어 `--case k` 와 같다 — 그 전 eval 결과와 지형 묶음이 다르다).
- 하이퍼파라미터는 `phase1_rl/config.py` 한 곳(물리 상수는 계속 interface). 알고리즘을 바꿀 땐 `phase1_rl/ppo.py` 만.
- Actor 에 적재량 없음(fill 은 정상 이탈 보상에만), Actor 에 IMU 피치·롤. **하위 Actor 에 절대 선회각 없음**(사용자 12-10 — 방향은
  Δθ_goal 로만; 넣었더니 더미가 늘 정면이라 지시를 무시했다, 반사실 기울기 0.04). Step 1 목표 30 % 는 ±60° 고르게, 방위 벌점은 흙 진입
  순간 한 번(`reward_low.w_entry` · 허용 10° · 30° 에서 1.0 · 상한 1.0, 매 step `w_d` = 0) + 커리큘럼(100 반복 0 → 100 반복 동안 1 로 —
상한·커리큘럼 없이 시작한 lab3 은 "흙에 안 들어가기" 로 굳었다). 예전 체크포인트는 `from_checkpoint` 가 예전 설정으로 읽는다.
- ⚠️ **Step 1 "공중에서 버티기" 함정**(12-10 원인 분리): lab2 와 완전히 같은 설정·선회 관절로 다시 돌려도 굳었다(4 번 중 3 번) — lab2 는 운.
  버티기가 스쿱당 −0.3(시간 초과 bootstrap)뿐이라 → 시간 초과 벌점 `reward_low.r_timeout` 1.0(종료 처리, `r_fail` 보다 작게) + 행동 표준편차 하한
  `NetCfg.log_std_min` −1.5. ⚠️ 진입 벌점(상한 1)만으론 지시를 무시했다(12-11 lab4 반사실 기울기 0.06 — 흙 없는 쪽 지시를 따르면 파는 보상 ≈ 2 를
  놓친다) → 파는 보상(+ΔE·채움)에 지시 묶음 `reward_low.goal_gate`(진입 순간 오차 10° → 1, 30° → 0). ⚠️ 정체 판정은 체크포인트에 든 검증 점수 기록과 비교한다 — 묶음을 켜고 재개한 lab5 는 묶음 전 최고 2.20 과 비교해 학습 보상이 아직 오르는(지시 오차 19 → 7°) 290 반복에 Step 2 로 넘어갔다 → 보상 설정이 바뀐 재개는 기록을 비우고, 같은 보상으로 더 학습할 땐 `--reset-plateau`. 검증 지시는 흙 방위라 검증 오차로 지시 추종을
  판정하지 말고 반사실 시험으로 → 12-11 부터 검증에 지시 추종 시험(지형마다 흙 있는 방위의 고정 무작위 지시 4 개, `follow_slope`)이 있다 — 기록·현황판만, 전환 기준은 아니다(사용자 12-11 "보기만" — 학습 초반 오차 50° 정책이 1.09 로 나오기도 했다). 학습 지시는 흙 있는 방위만(`low_task.goal_soil_only` — 예전엔 ≈ 10 % 가 빈 땅), 절토 흙은 선회축 0.35 m 밖(`terrain.soil_clear_r_m`). 둘 다 지형·지시 분포라 예전 체크포인트를 재개해도 켜진다. 하위가 빈 버킷(채움 < `dump.min_fill` 0.10)으로 끝나면 배토 없이 그 자리에서 사이클을 끝내 상위가 바로 다음 지시를 내고, Step 1·3 은 같은 경우 지형·자세를 그대로 두고 새 지시로 이어 간다(`low_task.empty_exit_continue`, 12-11 사용자). 맵 관측은 ΔH 한 장이 아니라 흙 높이·목표면 높이 두 장(차체 바닥점 기준 — 하위 4 × 32², 상위 2 × 64², 사용자 12-11); 예전 체크포인트는 첫 conv 의 ΔH 가중치 W 를 (+W, −W) 로 옮겨(Adam 상태 포함) 같은 출력으로 읽는다(`networks.split_height_channels`). 절토 학습 목표면은 0 ~ 3 cm 매끄러운 무작위 면(`terrain.design_noise_m`·`design_smooth_m` 0.30 m 굴곡 간격, 지형마다 진폭·기준 높이 랜덤; 흙 표면 위로는 안 둠 — 맨땅까지 올리면 맨땅 전체가 과굴착·구역 밖 흙이 된다, 사용자 12-11). 처음엔 칸마다 따로 뽑았지만 버킷(폭 12 cm)으로 못 맞추는 1.6 cm 요철이라(평평하게 고르면 RMSE ≥ 0.87 cm — 완수 기준 1 cm 경계) 매끄러운 면으로 바꿨다. 예전 체크포인트를 `--resume` 하면 꺼진 채 읽히니 `--set reward_low.goal_gate=true`. 새 설정은 시드 2 개 이상으로 확인하고, 정상 이탈률은 끝난 스쿱 수로 가중해 비교한다(한 반복 값은 스쿱 몇 개뿐). 하위 Critic 정답 = 토양 물성·3 축 흙 반력·적재량·밀림 속도. 상위 Critic 정답 = 토양 물성 5 개만(사용자 12-10 — 나머지는 결정 순간 ≈ 0).
- 배토 = 룰 베이스, 버킷–밑 땅(트럭 위면 벽 위끝) 10 cm 가드, 트럭 중앙, 덤프 뒤 트럭 흙 리셋.
- 행동 평균 = tanh(MLP 출력)(`NetCfg.squash_mean`), 적응 학습률 상한 `PPOCfg.lr_max` 1e-3 (사용자 12-10). 첫 확인 학습이 학습률
  1e-2 근처에서 KL 110 으로 튀어 행동 평균이 40~140 에 붙어 굳었다(`docs/phase1_rl.md`). 예전 체크포인트는 `Phase1Cfg.from_checkpoint`.
- ⚠️ 시스템 파이썬(Anaconda numpy MKL + pip torch)은 torch 를 numpy 선형대수보다 먼저 올리면 `OMP: Error #15` 로 죽는다 →
  `phase1_rl/__init__.py` 가 numpy 를 먼저 초기화한다. torch 를 쓰는 새 진입점은 `phase1_rl` 을 먼저 import.
- ⚠️ Isaac Lab 백엔드는 TEMP 와 **Warp 커널 캐시**도 영문 경로여야 한다(`phase1_isaaclab_backend.prepare_ascii_env`, AppLauncher 전).
  실기 URDF 의 암 한계(0.56~2.71)는 0 을 안 품어 Lab 기본 관절 자세를 한계 안으로 줘야 한다.

## 습관
- **물리가 이상한지 눈으로 본다.** 씬을 바꾸면 GUI 로 60 초 확인한 뒤에 숫자를 믿는다.
- **지표를 먼저 의심한다.** 물리적으로 불가능한 값(버킷 용량 초과 등)이 나오면 지표 버그다.
- **결과는 숫자로 판정한다.** 곡선 모양이 아니라 기준선 대비 차이로.

## 이력
이 토대 이전의 전체 연구 과정(soil surrogate, BC, 자율 사이클, RESEARCH_LOG 등)은
git tag **`archive-v2-6.0.1`** 에 그대로 남아 있다. 코드 주석의 `RESEARCH_LOG [n]` 은 그 태그의 문서를 가리킨다.
