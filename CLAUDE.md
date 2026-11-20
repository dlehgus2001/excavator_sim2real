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
tools/            분석 스크립트 (Isaac 불필요).
tests/            Isaac 없이 전부 통과해야 한다.
assets/           굴착기 USD(자체 완결) + URDF.
demos/            ep_0044.npz = 참조 데모(운동학 기준).
```

### 골든 룰
1. **`excavator_core/` 는 Isaac 계열을 절대 import 하지 않는다.** `test_no_isaac_imports` 가 검사.
2. **`tests/` 는 Isaac 없이 전부 통과한다.** 현재 기준선 **165 passed, 1 skipped** (2026-11-20 + 높이맵 흙 24. 11-19 + 실측 유압 모델 8. 11-18 + URDF 내보내기 6 · 실기 URDF 2 · 실기 형상·물리·궤도·간섭·디자인 14. 11-10: + 관절 한계 2 · 작동기 1 · 밸브 관절별 1 · 사이클 진입 5.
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
= 키 → 스틱 끝 u → 모델 → 예전 TeleopValves(앞섬·쿠션·릴리프). `teleop_real` 은 이걸 쓰고 **선회 잠금**(`--swing` 으로 풂).
Isaac 헤드리스(`runs/measured_valves_check`): 붐 올림 21.9 · 암 접기 24.3 °/s(모델 22.4 / 24.3), 버킷 ≤ 70.7 °/s.
④ **버킷 4 절 링크 = 엔코더 보정식에 FIT**(`tools/fit_bucket_linkage.py`, 가정: 엔코더 = 가이드 링크 각, RMS 0.53°): 가이드 4.5 ·
H 링크 6.5 cm, −32 ~ 119° 에서 닫힘(GUI `runs/measured_side` 실측 −32.0 ~ 119.0°). 사진 추정 링크는 링크비 1.05(실측 1.8~6)에
−22° 에서 뒤집혔다. H 웹은 J 쪽 0.8 로(`H_WEB_T`). 줄자로 핀을 재면 FIT 대신 `[TODO]`.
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
꼬리 반경만 검토 제안(사양 25 cm)을 따르지 않았다 — 영상의 모형 꼬리 20.6 cm(선회축 5.3 cm 기준), 검토자도 2 차에서 수용.
`teleop_real --view iso|side|cab|rear|front|bucket`. GUI 는 **실시간 맞추기**가 기본(11-19): 물리 매 step 그리면 화면 ≈ 28 fps 에
묶여 실시간 0.46 배로 느렸다 → 따라잡았을 때만 그리고(최소 4 step 에 한 번) 앞서면 기다린다. 실측 sim/wall 1.00 · 26 fps
(`runs/realtime_check`). `--no-realtime` = 예전 방식. 관절 속도 자체(`REAL_JOINT_MAX_VELOCITY` = 실물 값, Froude 면 ×3.8)는 실기 로그로 보정 `[TODO]`. ⚠️ PowerShell 5 의 `Get-Content -Raw | Set-Content` 로 파일을 고치지 말 것 —
UTF-8 한글을 CP949 로 읽어 깨뜨렸다(11-18, interface.py·real_design.py 를 복구했다).
**흙 작업장 `teleop_real --site cut|trench`(11-20, 사용자 "매쉬로 덮고 간단한 흙의 경험식(반력, 안식각)만")**: core
`soil_height`(MPM 아님) = 1 cm 높이맵(2.2 × 1.8 m) + 경험식 셋 — ① 절삭 저항 McKyes 2 차원 쐐기식(FEE, β 는 힘 최소;
매끈한 연직 벽이면 Rankine 수동토압과 같다 — 테스트), d = 버킷 최저점이 팔 방향 앞·뒤 3 cm 흙 높이(움직이는 쪽에 무게)보다
내려간 깊이, ρ = 버킷 바닥판 경사(30~110° 로 자름). 힘 = 접선 F_t = P sin(ρ+δ) 를 움직임 반대로 + 법선 ψ F_t(ψ 0.2,
Fedorov·Zelenin 0.1~0.45) 를 흙 밖으로 — 쐐기식의 연직 성분을 그대로 쓰면 바닥판이 진행선과 나란할 때 날 면의 '위' 가
뒤집혀 법선이 접선의 2.4 배로 위를 향했고 19 kg 모형의 앞이 6.5 cm 들리며 5.5 cm 밀렸다(11-20 GUI). 움직임 방향 = 명령
날끝 속도를 **차체 좌표에서**(관절 목표 FK 차분) 내 실측 차체 회전으로 돌린 것 — 실측 차체 자세로 FK 하면 차체 흔들림이
가짜 속도(옆 성분 포함)가 돼 힘↔차체 되먹임으로 3 cm 밀렸다. 들어 올리는 성분은 저항 없음 ② 흐트러진 흙은 안식각(건조 33 · 중간 38 · 축축 45°)으로 열 침식식 완화, **원지반 벽은 자립고
Hc = 4c/γ·tan(45°+φ/2)**(중간 0.64 · 축축 1.19 m, 건조 0) 보다 낮으면 선다 — 안식각만 쓰면 점착 흙의 20 cm 터파기 벽도
38° 로 무너졌다 ③ 토량환산계수 L(1.12/1.15/1.20, 원지반만 부푼다). 버킷 = 옆모습 다각형 + 날끝으로 깎아 입이 움직이는
쪽을 보면 담고(용량 = 옆모습 × 안쪽 폭 1.47 L — 사양 2.5 m³ ÷ 14.5³ = 0.82 L 보다 크다, 줄자 `[TODO]`) 아니면 앞으로
민다, 입이 기울면 넘친 만큼 입술 아래로 쏟는다. 힘(절삭 + 담긴 흙 무게)은 버킷 링크에 PhysX 텐서 API 로, 그 관절 토크는
`MeasuredValves(tau_soil)` 압력-유량으로. 흙은 버킷에만 힘을 준다(붐·암·차체는 메시를 지나간다). 굴착기는 보이지 않는
단단한 상자 위에 선다: 절토 = 원지반 z 0(더 못 판다) + 앞 0.40 m 부터 높이 0.20 m·32° 더미, 터파기 = 바닥 −0.20 m +
굴착기 밑 pad(z 0) + 노란 목표 16 × 37 cm(`I.REAL_CUT_SITE`·`REAL_TRENCH_SITE`, 날끝 도달 범위 안 — 테스트). 부피 장부
`BucketSoil.invariant()`(높이맵 + 버킷 − 부푼 양 = 처음). R 흙 리셋 · 1/2/3 재료. 담긴 흙은 버킷 안 덩어리로 그린다.
안식각 완화는 물리 step 당 4 회(1 회면 가득 찬 버킷이 미는 흙이 날개처럼 섰다). GUI 가상 키 한 사이클(중간 흙, 캡처 확인):
터파기(`runs/soil_height/trench_gui`) 1.47 L(2.2 kg) 담아 다 쏟음, 절삭 저항 최대 47 N, 흙 토크/한계 0.36/0.49/0.38, 붐
토크/한계 0.74, 밀림 0.008 mm, 장부 오차 4e-19 m³, 실시간 1.00 · 21 fps. 절토(`runs/soil_height/cut_gui`) 저항 최대 65 N,
흙 토크/한계 0.47/0.56/0.39, 밀림 0.007 mm. 흙 step ≈ 1.2 ms(core, 완화 포함). ⚠️ 선회가 잠겨 있어 쏟은 흙이 팔 평면(목표 위)에 떨어진다 — 더 앞(x > 0.75)
이나 `--swing`.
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
⚠️ 소산 조건은 뒤차분 속도라 양의 일을 다음 step 에 0 으로 만들 뿐 이산 안정성 증명은 아니다(검토 지적). 흙 상수는 실제 흙 값 그대로(모형을 실제 흙에서 쓴다 — 축척 안 함), 교정 `[TODO]`.
아직 없는 것: 흙(MPM) 결합(12 cm 버킷이면 입자 간격·흙 상수를 실제 크기 흙으로 다시 잡아야 한다), 궤도 주행, brick 씬. 버킷은 사진(IMG_0503)대로 C 자 옆판 두 장(입 쪽 테두리가 등 쪽으로 오목) + 힌지→등→날을 감싸는 판 + 톱니 5 개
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
| **기본: 실기 모형 텔레옵** | `sim_isaac/teleop_real.py`, `assets/urdf_real/` | 궤도로 지면에 서기·유압 밸브·관통 막기·PC490LC-11 디자인 v6·실시간 맞추기. `--site cut|trench` = 높이맵 흙 절토·터파기(`excavator_core/soil_height.py`). MPM 흙·brick·LiDAR 없음. 한계·토크·속도 보정 `[TODO]` |
| brick(boulder) 상호작용 (실물 크기) | `sim_isaac/collect_boulder_demo.py` | 6.2.0 동작(GUI 확인). 키보드 텔레옵 scoop→swing→드롭존 dump, 데모 npz 저장 |
| 관절 각도 센싱 | `excavator_core/sensors.py`, `sim_isaac/sim_sensors.py` | **흉내 수준으로 고정**(sim 관절값 → `JointState`). 엔코더 모델링은 각자 확장 |
| 흙(MPM)–굴착기 상호작용 | `soil_mpm/solver.py`(Warp), `excavator_core/soil_mpm.py`, `sim_isaac/soil_mpm_scene.py`·`smoke_soil_mpm.py`·`teleop_soil_mpm.py`, `sim_isaac/isaaclab_soil_mpm_env.py`·`run_isaaclab_soil_mpm.py` | Kumar lab(UT Austin) CB-Geo Mohr-Coulomb·마찰 접촉 이식, 양방향 결합(버킷·스틱·붐·cab·차체 전부와 충돌, 11-01). Isaac Sim·Lab(4 env) 스크립트 사이클 통과(11 m³ 더미, 11-03 기본 = 건조·축축 중간 흙·실기 질량 ≈ 450 kg 하역). 키보드 텔레옵 GUI 확인(11-01, brick 과 같은 키 + B 리셋·C 자동 사이클·P 캡처·1/2/3 흙 재료). 재료 보정은 `[TODO]`. **`docs/soil_mpm.md`** |
| 3D LiDAR pile 검출 | `excavator_core/lidar.py`(self-filter·누적 지도·검출) + `gridmap.py`, `sim_sensors.OusterSim`, `collect_boulder_demo.py --lidar` | 6.2.0 동작(GUI 확인 10-20). 정면 고정(기본)/cab 장착 선택. 장착 위치·숙임·SR 최대거리는 `[TODO]` — 실험장 배치·데이터시트로 확정 |

brick 특성: 직육면체 5종(analytic box collider → 수백 개도 실시간), HCP 원뿔 더미 world(4,−3),
드롭존 world(4,3) r 1.5 m + 울타리 0.8 m. `--randomize` 로 최장변 분포(normal/rosin_rammler/
loguniform)·밀도·마찰 조절, 분포는 데모 npz `dist` 에 기록. 자세한 노브는 스크립트 docstring.

## 습관
- **물리가 이상한지 눈으로 본다.** 씬을 바꾸면 GUI 로 60 초 확인한 뒤에 숫자를 믿는다.
- **지표를 먼저 의심한다.** 물리적으로 불가능한 값(버킷 용량 초과 등)이 나오면 지표 버그다.
- **결과는 숫자로 판정한다.** 곡선 모양이 아니라 기준선 대비 차이로.

## 이력
이 토대 이전의 전체 연구 과정(soil surrogate, BC, 자율 사이클, RESEARCH_LOG 등)은
git tag **`archive-v2-6.0.1`** 에 그대로 남아 있다. 코드 주석의 `RESEARCH_LOG [n]` 은 그 태그의 문서를 가리킨다.
