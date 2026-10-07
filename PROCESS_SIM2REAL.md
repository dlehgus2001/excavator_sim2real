# Sim2Real + 자동화 프로세스 (v0, 2026-07-28)

> 이 문서는 **하나의 프로세스**를 정의한다: 센서를 읽어 자율로 굴착·하역하는
> 닫힌 루프. 내일 이 문서를 놓고 "지금 방향이 맞나"를 판단하기 위한 것이다.
> 오늘 밤 골격을 짓고 **Isaac 없이 숫자로 검증**했다(17/17 통과 + 롤아웃).

---

## 1. 한 문장

**센서 계약 하나를 사이에 두고, 판단(정책)은 순수 파이썬 한 곳에 모으고,
sim 과 실기는 그 정책에 센서를 먹이고 명령을 받는 껍데기로만 둔다.**
그러면 sim 에서 검증한 자동화가 실기에서 코드 한 글자 안 바뀌고 돈다. 이게
Sim2Real 이자 자동화다 — 같은 루프.

## 2. 파이프라인 (perceive → estimate → plan → control → act)

```
        ┌─────────────────── excavator_core (순수 파이썬, Jetson 동일) ───────────────────┐
        │                                                                                 │
 센서 ─▶│ sensors.py        estimator.py       agent.py(planner+controller)               │▶ 명령
        │ SensorFrame   →   RobotState     →   phase state machine   →   JointController   │
        │ (계약)            (FK·IMU 상태)       (국면 전이·재타겟)         (밸브 모델)       │
        │                                                                                 │
        └──▲──────────────────────────────────────────────────────────────────────┬──────┘
           │ 계약을 채우는 껍데기                                     명령을 내보내는 껍데기 │
     ┌─────┴──────┐                                                          ┌──────┴─────┐
     │ sim_isaac  │  read_joints / ImuSim / D435ifSim  ← Isaac 6.0.1         │ apply_action│
     │ hw_jetson  │  AS5048A SPI / ICM-42688-P / D435if ← 실기               │ 비례밸브 듀티 │
     └────────────┘                                                          └────────────┘
```

**핵심 경계**: 위 상자(`excavator_core`)는 isaacsim 을 import 하지 않는다(골든 룰,
`test_no_isaac_imports` 가 자동 검사). 그래서 이 상자가 **Sim2Real 의 불변 부분**이다.
바뀌는 건 아래 두 껍데기뿐.

## 3. 자동화 = 데모 유도 국면 상태기계

노선("남의 수식 안 쓴다")을 지킨다. ep_0044 를 원통좌표로 보면 굴착기는
**cab 이 방위를, 팔이 (반경·높이)를** 담당한다. 그래서:

| 국면 | steps(데모) | 팔(boom/stick/bucket) | cab | 전이 게이트(닫힌 루프) |
|---|---|---|---|---|
| APPROACH | 0–15 | **데모 그대로** | 파일 방위 | 타이밍 |
| SCOOP | 15–27 | **데모 그대로** ← 학습된 굴착 shape | 파일 방위 | 버킷 실제로 말리고(피치>0.6) tip 들림(z>1.0) |
| SWING | 27–46 | 데모(고정) | 파일→하역 보간 | cab 이 하역 방위 도달 |
| DUMP | 46–56 | 데모(버킷 열기) | 하역 방위 | 버킷 실제로 열림(피치<0.1) |

- **재타겟팅**: 팔 채널은 데모에서 그대로 가져오고 **cab 방위만** 파일/하역지로
  교체 → 임의 (파일 방위, 하역 방위)로 사이클 생성. 굴착 모양은 사람 데모 보존.
- **닫힌 루프**: 맹목적 재생이 아니다. 국면 전이를 **추정 상태로 게이팅**한다 —
  드라이브가 못 따라가 버킷이 안 말리면 SWING 으로 안 넘어가고 SCOOP 를 더 끈다.
- **안전**: IMU 기울기가 문턱(8°) 넘으면 abort. (굴착 반력에 기체 들림 감시)
- **정직**: 적재 여부 센서(유압압력)가 없다 — 실기도 없다. "적재"를 버킷 말림
  각으로 추정한다. sim/실기 동일 근사, is_loaded 라벨에 안 기댄다.

## 4. 오늘 밤 검증한 것 (Isaac 없이, 숫자로)

`tools/auto_dig_rollout.py` — 이상화 plant 로 정책 상태기계만 돌려 **논리**를 확인:

```
데모 방위 재현:  56스텝 완료, 국면 순서 approach→scoop→swing→dump,
                스쿱 관입 r=2.70 z=1.22 방위-49.3°(목표-46.4°), 하역 방위+46.5°
재타겟(0°,120°): 56스텝 완료, 스쿱 방위-2.9°(목표0°), 하역 방위+118.5°(목표120°)
안전:            기체 10° 기울임 → 즉시 abort
```
(방위 ~3° 편차 = 팔 측방 오프셋 p_boom.y=-0.138. 버그 아니라 기하적으로 정확.)

`tests/test_core.py` **17/17 통과** — 신규 7개(estimator/controller/planner/agent)
포함. `test_agent_completes_cycle_isaacless` 가 자동화의 회귀 테스트다.

## 5. 체크포인트와의 연결

- 이 골격이 **CP4(밸브+관절 PID)**의 자리를 만든다: `controller.ValveModel`
  (max_rate·deadband)이 그 seam. 실기 밸브 계단응답으로 교정만 하면 된다.
- **CP5(격자 관측)**의 소비자가 여기 있다: 지금 pile/drop 을 밖에서 주지만,
  gridmap 이 서면 `estimator` 가 점군에서 파일 (r,z)를 추정 → 반경 재타겟 완성.
- **CP2**의 느슨한 실을 실용적으로 매듭: "몇 파라미터"의 깨끗한 무릎은 없었지만,
  **국면 4개 + 방위 2개**로 재타겟 가능한 사이클을 얻었다(동작은 데모 유도).

## 5.5 진행 — 인식→목표 브리지 (CP5, 2026-07-28)

`auto_dig.py` 가 sim 물리에서 잘 돎(사용자 확인). 다음 갈래로 **인식**을 선택 —
지금까지 손으로 넣던 pile_xyz 를 카메라가 정하게. 신규 `excavator_core/gridmap.py`
(순수 core): depth → world 점군 → 높이격자 → 결측보간 → **파일 검출**(중심·높이·r·θ).
`Pile.as_target()` → `DigCycleAgent(pile_xyz=…)` 로 폐루프. test 17→22, sim 하네스
`perceive_pile.py`(파일 심고 D435if 로 찍어 정답과 비교). **실기 D435if 로도 같은 코드.**
남은 갭: planner 반경 재타겟([TODO], perceive_pile 확인 후).

## 6. 다음 (판단할 지점)

**바로 할 수 있는 것**
- `C:\isaacsim\python.bat sim_isaac\auto_dig.py` — 같은 정책을 **sim 물리로** 돌려
  드라이브가 국면 게이트를 실제로 여는지(추종 되는지) 눈+숫자로 확인. (오늘은
  Isaac 미실행 — GUI 는 사용자 몫. 문법·계약은 검증됨.)

**방향 질문 (이게 맞는 길인가)**
1. **재타겟 범위**: 지금은 방위만. 반경(파일 거리) 재타겟은 CP5(gridmap) 의존.
   먼저 gridmap 을 세울까, 아니면 방위-only 자동화를 sim 에서 끝까지 굳힐까?
2. **국면 게이트 문턱**(curl 0.6 / lift 1.0 / tilt 8°)은 ep_0044 실측 기반 [FIT].
   실기 밸브·반력이 오면 재교정 대상. 지금 sim 에서 스윕해 관용범위를 볼까?
3. **CP3(카메라)와의 순서**: 카메라 위치 확정(붐 우회 스윕)과 이 자동화 루프,
   굴착기 도착 전 무엇을 먼저 굳혀야 하나.

---

### 파일 지도 (오늘 신규/변경)
```
excavator_core/estimator.py   [신규] 계약 → RobotState (FK·IMU 상태추정)
excavator_core/controller.py  [신규] 밸브 모델(속도제한·데드밴드) — CP4 seam
excavator_core/planner.py     [신규] ep_0044 재타겟(팔=데모, cab=목표)
excavator_core/agent.py       [신규] 국면 상태기계 — Sim2Real 척추
excavator_core/gridmap.py     [신규] 점군→높이격자→파일검출 (CP5, 인식→목표)
tools/auto_dig_rollout.py     [신규] Isaac 없는 닫힌 루프 검증
sim_isaac/auto_dig.py         [신규] Sim2Real 하네스(정책을 Isaac 에 감쌈)
sim_isaac/perceive_pile.py    [신규] gridmap sim 검증(파일 심고 D435if 로 찾기)
tests/test_core.py            [변경] 10→22 (파이프라인+gridmap 회귀 12개 추가)
```
