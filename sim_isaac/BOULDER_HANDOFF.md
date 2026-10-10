# Boulder 데모 수집 — 인계 안내 (Isaac Sim 6.0.1)

**주제:** Sim 속 작업물체 분포에 따른 굴착 작업전략의 변화 (건설관리학회).
파일에서 벽돌을 퍼서 → cab 스윙 → 울타리 드롭존에 붓는 pick-and-place 데모를 사람이
키보드로 시연해 수집한다. 도구: `sim_isaac/collect_boulder_demo.py`.

---

## 1. 넘겨받을 파일

가장 간단한 방법은 **레포 폴더 전체**를 그대로 받는 것이다. 경로 구조만 유지하면 된다.
이 도구가 실제로 쓰는 최소 파일은 다음과 같다(폴더 구조 유지 필수):

```
excavator_v2/
├─ sim_isaac/
│   ├─ collect_boulder_demo.py     ← 도구 본체
│   └─ _bootstrap.py               ← Isaac 6.0.1 API 로더 + 경로/드라이브 설정
├─ excavator_core/                 ← 순수 numpy (interface.py, kinematics.py 등). 폴더째로
├─ assets/excavator/
│   ├─ excavator.usd               ← 굴착기 모델(자체 완결, 외부 메시 참조 없음)
│   └─ configuration/*.usd
├─ RESEARCH_LOG.md  [40][41][42]   ← 배경·설계 근거(읽어볼 것)
└─ (demos/ 는 실행 시 자동 생성 — 수집된 npz 가 여기 쌓인다)
```

- `assets/boulders/*.usda`(v1 메시)는 **미사용**이라 안 받아도 된다.
- 경로는 `_bootstrap.py` 위치 기준으로 자동 계산되므로 **어디서 실행하든** 동작한다.

## 2. 사전 준비

1. **Isaac Sim 6.0.1 standalone** 설치(이미 되어 있다면 OK). 기본 경로 예: `C:\isaacsim`.
2. **추가 pip 설치 불필요.** 이 도구는 Isaac 번들 파이썬(`python.bat`)만 쓰며 필요한 것
   (numpy·pxr·carb·omni·isaacsim)이 모두 그 안에 있다. `colorsys/json/math`는 표준 라이브러리.
3. **GPU 드라이버**: 581.42 권장. `[570.00, 573.39)`(예: 572.16)은 RTX 렌더러 차단 구간,
   595.79는 CUDA 미인식 보고 — 이 두 구간은 피한다.
4. (선택) 코어 테스트를 돌리려면 conda env `exc_core`(python 3.12 + numpy + pytest). 데모
   수집에는 **필요 없다.**

## 3. 실행

```powershell
# 균일 baseline (5종, 색은 크기별 5단계)
C:\isaacsim\python.bat C:\경로\excavator_v2\sim_isaac\collect_boulder_demo.py

# 랜덤 분포(정규분포 크기·색·질량) — 연구용 기본
C:\isaacsim\python.bat C:\경로\excavator_v2\sim_isaac\collect_boulder_demo.py --randomize
```
Isaac 설치 경로가 다르면 그쪽 `python.bat`을 쓴다. 시작 시 콘솔에 잡힌 API·DOF·드라이브가
출력된다(그게 6.0.1 실측 문서 역할).

## 4. 조작 & 목표

```
팔:  Q/E boom↓↑   W/S stick+-   A/D bucket-+   U/O cab+-   SPACE 팔정지
R:   녹화 시작 → 다시 R: 정지 + 자동저장(demos/boulder_<시각>.npz) + 배달/담김 보고
B:   돌더미 리셋(다음 에피소드)     X: 마지막 저장 삭제
```
- 시작: 버킷이 더미 옆 빈 땅 위(브릭 안 든 상태). GUI 뷰는 기체 뒤에서 파일·드롭존 동시.
- 흐름: `U/O`로 파일 쪽 스윙 → 내려서 퍼기 → 드롭존(초록, 울타리)으로 스윙 → 위에서 붓기.
- **목표 = 배달 수.** 울타리가 미끄러져 오는 브릭을 막아 **부어 넣은 것만** 집계된다.

## 5. 작업물체 분포 노브 (연구의 축)

`--randomize` 와 함께:

| 노브 | 뜻 | 기본 |
|---|---|---|
| `--size-dist` | `normal`(정렬골재·좁은편차) / `rosin_rammler`(발파·muck 넓은입도) / `loguniform` | normal |
| `--size-min` `--size-max` | 최장변 범위(m) | 0.42 ~ 0.60 |
| `--rr-xc` `--rr-n` | rosin_rammler 특성크기·균등지수 | 0.50 / 1.4 |
| `--brick-density` | 질량 = 밀도×부피 (kg/m³) | 700 |
| `--friction` | 벽돌 마찰(느슨함) | 0.7 |
| `--n` | 개수(GPU 부담 시 낮춤) | 380 |
| `--pile-spread` | 더미 퍼짐(작을수록 봉긋) | 11 |
| `--pack` | 촘촘함(낮을수록 뭉침, 튕기면 높임) | 1.1 |

색은 **최장변→색**(작을수록 고채도 갈색, 클수록 저채도 회색)이라 크기가 한눈에 보인다.
분포 파라미터는 저장되는 데모 npz 의 `dist` 필드(JSON)에 **자동 기록**된다.

## 6. 데모 저장 포맷 & 연구 워크플로

`demos/boulder_<시각>.npz` (ep_0044 와 호환 → `tools/analyze_demo.py` 재사용 가능):
- `acts` (T,4) [boom,stick,bucket,cab] @10Hz
- `obs` (T,22) v1 `DEMO_OBS_LAYOUT`: joint_pos/vel·tip_world·pile_rel·**drop_rel**·is_loaded·prev_action
- `boulder_init/final` (N,3)·`captured_*`·`delivered`·`moved`·`drop_xy`·`dist`(분포 JSON)

연구 흐름 제안:
1. 분포 축 2~3개 선택(예: 크기편차 = `--size-min/max` 폭, 더미형상 = `--pile-spread`, 느슨함 = `--friction`).
2. 축마다 3~5수준, 수준별 5~10 에피소드 수집(seed 바꿔가며).
3. 전략 지표(접근각·관입깊이·끌기길이·스윙타이밍·사이클시간·**배달수**)를 `obs`/FK 로 추출.
4. 분포↔전략·생산성(배달수/사이클) 회귀. → "분포가 바뀌면 전략이 이렇게 이동한다."

## 7. 문제 해결

- **동작이 느리다/슬로모션** = sim 이 실시간을 못 따라감. `--n` 낮춘다(300, 250, 200…).
- **벽돌이 튕겨 날아간다** = 초기 겹침. `--pack` 을 높인다(1.3~1.4).
- **더미가 흩어져 보인다** = `--pack` 을 낮춘다(0.9). `--pile-spread` 를 낮추면 봉긋해진다.
- **버킷이 울타리에 막혀 못 붓는다** = 더 높이 들고 붓거나 `--drop-wall-h` 를 낮춘다(0.5).
- **`excavator_core` import 오류** = 폴더 구조가 깨진 것. `sim_isaac/`·`excavator_core/`·
  `assets/` 가 같은 상위 폴더(레포 루트) 아래 있어야 한다.
- **화면이 안 뜬다** = `--headless` 를 빼고 실행(수집은 반드시 GUI). 드라이버 버전 확인.

배경·설계 근거는 `RESEARCH_LOG.md` [40](도구)·[41](크기분포·색·뭉침)·[42](드롭존)에 있다.
스크립트 상단 docstring 도 1차 문서다.
