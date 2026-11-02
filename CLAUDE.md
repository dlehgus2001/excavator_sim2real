# excavator_sim2real — 굴착기 sim 토대 (Isaac Sim 6.2.0)

SNU 토목 HRG Lab. 실물 크기 굴착기 USD(붐 4.571 m)를 Isaac Sim 에 띄우고
**brick(boulder) 더미 상호작용 · MPM 흙–굴착기 상호작용 · 관절 각도 센싱 · 3D LiDAR(Ouster OS1) pile 검출**을
하는 공용 토대다. 각 연구원은 이 위에서 자기 연구를 새로 시작한다.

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
2. **`tests/` 는 Isaac 없이 전부 통과한다.** 현재 기준선 **82 passed, 1 skipped** (2026-11-02).
   skip 1 = `test_soil_mpm_warp.py`(warp 필요). Isaac 파이썬(`C:\isaacsim\python.bat -m pytest tests`)에선
   **89 passed** (pytest 는 `python.bat -m pip install pytest` 로 설치).
3. 상수는 **`excavator_core/interface.py` 한 곳**에서만 정의. sim 은 이걸 읽는다.
4. 상수에는 출처 태그: `[URDF]` `[SPEC]` `[SIM]` `[FIT]` `[TODO]`. 추정값을 확정처럼 두지 않는다.
5. 판단·기하(FK/IK·격자·pile 검출)는 core, sim 은 센서값을 채우는 껍데기.

## 확정된 사실 — 운동학 (버전 무관)

```
base_link --cab(z)--> cab --boom(y)--> boom --stick(y)--> stick --bucket(y)--> bucket
P_CAB=(0.688,0,0.218)  P_BOOM=(0.518,-0.138,0.551)  P_STICK=(4.015,0,2.185)
P_BUCKET=(0.226,0,-3.150)  P_TIP_IN_BUCKET=(0.250,0,-1.433)   관절 부호 +1, offset 없음
한계: boom[-0.6981,0.5091] stick[-0.7131,1.2217] bucket[-0.1000,2.7800] cab[±π]
```
URDF FK 가 ep_0044 기록 tip 과 **잔차 2.7e-6 m** 로 일치 (`tools/analyze_demo.py`).

## Isaac Sim 6.2.0 확정 사항 (2026-10-19 실측, `6.2.0-rc.14+release.52805`)

6.0.1 과 같은 스크립트를 양쪽에서 돌려 A/B 로 확인했다. **수치가 소수 넷째 자리까지 같다.**

| 확인 | 결과 (6.2.0) |
|---|---|
| `probe_excavator.py` | DOF 순서·관절 한계 4개·드라이브 원본값 모두 6.0.1 과 동일 |
| `probe_sensors.py` | 관절 읽기 OK, IMU OK (6.0.1 과 동일값) |
| `view_demo.py --headless` | 추종오차 평균 0.0082 / 최대 0.0197 rad, FK vs 시뮬 최대 0.0003 m |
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
  **기본 흙 = 축축한 모래**(ρ 1900, 겉보기 점착력 3 kPa, 인장 1 kPa — 사용자 결정 11-02), 더미 11 m³(r 2.6/h 1.56).
  건조 모래는 `S.DRY_SAND`. 완전 포화·수중 흙은 간극수압이 필요해 이 단상 모델로 못 푼다. 축축한 모래는 흙 속에서
  붐이 구동 한계에 닿아 스크립트 사이클이 0.06~0.1 rad 처진다 → 스모크 판정은 흙 밖 추종 < 0.05 / 흙 속 처짐 < 0.15 rad.
- base 는 바퀴로 선 free base. 검증·데모 수집 시 `pin_base_to_world()` 로 고정한다.
- base_link 높이는 씬 배치값(빈 씬 0.7021 m, ep_0044 씬 1.435 m). `K.geom_from_scene()` 으로 읽어 쓴다.

## 기능의 현재 상태

| 기능 | 파일 | 상태 |
|---|---|---|
| brick(boulder) 상호작용 | `sim_isaac/collect_boulder_demo.py` | 6.2.0 동작(GUI 확인). 키보드 텔레옵 scoop→swing→드롭존 dump, 데모 npz 저장 |
| 관절 각도 센싱 | `excavator_core/sensors.py`, `sim_isaac/sim_sensors.py` | **흉내 수준으로 고정**(sim 관절값 → `JointState`). 엔코더 모델링은 각자 확장 |
| 흙(MPM)–굴착기 상호작용 | `soil_mpm/solver.py`(Warp), `excavator_core/soil_mpm.py`, `sim_isaac/soil_mpm_scene.py`·`smoke_soil_mpm.py`·`teleop_soil_mpm.py`, `sim_isaac/isaaclab_soil_mpm_env.py`·`run_isaaclab_soil_mpm.py` | Kumar lab(UT Austin) CB-Geo Mohr-Coulomb·마찰 접촉 이식, 양방향 결합(버킷·스틱·붐·cab·차체 전부와 충돌, 11-01). Isaac Sim·Lab(4 env) 스크립트 사이클 통과(11-02 축축한 모래·11 m³ 더미, ≈ 530 kg 하역). 키보드 텔레옵 GUI 확인(11-01, brick 과 같은 키 + B 리셋·C 자동 사이클·P 캡처). 재료 보정은 `[TODO]`. **`docs/soil_mpm.md`** |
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
