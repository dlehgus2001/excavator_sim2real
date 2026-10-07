# excavator_v2 인계·설치 안내 (처음부터 세팅하는 공동연구자용)

> SNU 토목, scaled excavator 자율 굴착 (Isaac Sim 6.0.1). 이 문서 하나로 **Isaac Sim
> 설치부터** 프로젝트 검증까지 끝낼 수 있게 썼다. 이 레포를 처음 받는 사람 기준.
> 작성 기준일 2026-10-07. 핵심 배경은 `CLAUDE.md`·`RESEARCH_LOG.md` 에 있다(§7 읽는 순서).

---

## 0. 무엇을 받았고 무엇이 빠져 있나

**받은 것(이 압축 안):** 순수 파이썬 코어·Isaac 씬 스크립트·실기 코드 뼈대·분석도구·테스트·
굴착기 USD 에셋·참조 데모(ep_0044)·연구 문서 전부.

**안 들어 있는 것(각자 준비):**
1. **Isaac Sim 6.0.1 본체** — 용량·라이선스상 포함 못 한다. §2 에서 직접 설치.
2. **실기 하드웨어** — Fumotec 굴착기·Jetson·센서는 물리 장비(도착 대기). 코드만 있다.
3. **`runs/` 출력물** — 실행하면 재생성되는 RGB-D/로그라 뺐다(181MB).
4. **대용량 발표자료**(랩미팅 pptx 44MB) — 필요하면 원 소유자에게 따로 요청.

---

## 1. 요구사항 (OS·GPU·드라이버)

- **OS:** Windows 10/11 (이 프로젝트는 Windows 기준으로 검증됨).
- **GPU:** RTX 계열(RTX 렌더러 필요). VRAM 8GB 이상 권장.
- **GPU 드라이버: 581.42 를 쓴다.** 아래 두 구간을 **피한다**(실측 문제):
  - `[570.00, 573.39)` (예: 572.16) — RTX 렌더러 차단
  - 595.79 — CUDA 미인식 보고
  - → 드라이버를 **올리지도 내리지도 말고 581.42 로 맞춘다.**
- **디스크:** Isaac Sim 본체만 ~30GB. 여유 50GB 권장.
- **Anaconda/Miniconda** 설치(코어·테스트용 파이썬 환경에 사용).

---

## 2. Isaac Sim 6.0.1 설치 (standalone)

⚠️ **버전을 정확히 6.0.1 로 맞춘다.** API 가 버전마다 바뀌어, 다른 버전이면 `sim_isaac/`
스크립트가 안 돈다(이 프로젝트는 6.0.1 실측으로 API 를 고정했다 — `CLAUDE.md` 참조).

1. NVIDIA Isaac Sim **6.0.1 standalone** 패키지를 내려받아 `C:\isaacsim` 에 푼다.
   (Omniverse Launcher 가 아니라 standalone 단독 설치. 경로가 다르면 이후 명령의
   `C:\isaacsim` 를 네 경로로 바꿔 읽으면 된다.)
2. ⚠️ **pip `isaacsim` 설치와 섞지 않는다.** 공식 문서가 소스/pip 버전 충돌을 경고한다.
   이 프로젝트는 **번들 파이썬(`python.bat`)만** 쓴다.
3. 설치 확인:
   ```powershell
   C:\isaacsim\python.bat -c "import isaacsim; print('isaac ok')"
   ```
   처음 실행은 셰이더 컴파일로 수 분 걸릴 수 있다.
4. **Isaac Lab 은 설치하지 않는다.** 이 프로젝트는 Isaac Lab 없이 돈다(6.0.0.1 의존성
   충돌 #6200 회피). 필요 없다.

---

## 3. 폴더 배치

압축을 원하는 곳에 푼다. 예: `C:\Projects\excavator_v2`.
**내부 폴더 구조(`excavator_core/` · `sim_isaac/` · `assets/` 등)는 그대로 유지**해야
경로가 맞는다. 스크립트는 파일 위치 기준으로 루트를 잡으므로 어느 드라이브에 둬도 된다.

```
excavator_v2/
├─ excavator_core/   순수 파이썬+numpy. Isaac import 금지. Jetson 공용 (판단 로직)
├─ sim_isaac/        Isaac Sim 6.0.1 전용 (씬·센서·물리·도메인 랜덤화)
├─ hw_jetson/        실기 전용 뼈대 (RealSense·SPI 엔코더·IMU·PWM)
├─ tools/            분석·검증 스크립트 (Isaac 불필요)
├─ tests/            Isaac 없이 전부 통과해야 함
├─ assets/excavator/ 굴착기 USD (자체완결, 외부 메시 참조 없음)
├─ demos/ep_0044.npz 참조 데모 (운동학·국면의 기준)
├─ CLAUDE.md         프로젝트 규칙·확정사실 (가장 먼저 읽기)
└─ RESEARCH_LOG.md   연구 일지 — 이 프로젝트 최대 자산
```

---

## 4. 코어 환경 (exc_core) — Isaac 없이 도는 부분

`excavator_core/` · `tests/` · `tools/` 는 Isaac 이 필요 없다. 별도 conda 환경을 만든다.
**이 환경은 Jetson(실기)의 대역이자 골든 룰의 강제장치다 — numpy 외 의존성을 늘리지 말 것.**

```powershell
conda create -n exc_core python=3.12 numpy pytest -y
conda activate exc_core
```

(선택) 코어를 패키지로 설치하려면 레포 루트에서 `pip install -e .` — pyproject 가
`excavator_core` 만 설치한다. 테스트·도구 실행에는 없어도 된다.

> 분석 그림 등에 matplotlib 이 필요하면 **이 환경 말고** 별도 환경에서 쓴다.
> exc_core 는 numpy 전용으로 깨끗이 유지한다(골든 룰).

---

## 5. 설치 검증 (이 순서대로, 숫자로 확인)

### 5-1. 코어 테스트 — Isaac 불필요
```powershell
conda activate exc_core
python -m pytest tests\ -q
```
**기대값: `46 passed`.** 이게 기준선이다. 깨지면 폴더 구조/파이썬 버전부터 의심.

### 5-2. 참조 데모 분석 + FK 재검증 — Isaac 불필요
```powershell
python tools\analyze_demo.py
```
**기대값: `[FK 검증] 잔차 평균 2.71e-06 m`.** 운동학이 정확히 재현됨을 확인(추정 아님).

### 5-3. Isaac 씬 프로브 — Isaac 필요
```powershell
C:\isaacsim\python.bat sim_isaac\probe_excavator.py
```
USD/DOF 순서/드라이브가 콘솔에 출력된다(그게 6.0.1 실측 문서 역할). 에러 없이 뜨면 OK.

### 5-4. 데모 재생(눈으로 확인) — Isaac GUI
```powershell
C:\isaacsim\python.bat sim_isaac\view_demo.py --slow 2
```
ep_0044 가 GUI 에서 재생된다. **이 프로젝트의 습관: 물리가 이상한지 항상 눈으로 본다.**
FK vs 시뮬 0.0003 m, 관절 추종오차 평균 0.008 rad 가 확정값이다.

---

## 6. 골든 룰 (어기면 프로젝트가 무너진다)

1. **`excavator_core/` 는 isaacsim/isaaclab/omni 를 절대 import 하지 않는다.**
   궤적·IK·격자투영·밸브모델은 Jetson 에서 똑같이 돌아야 한다. `test_no_isaac_imports`
   가 자동 검사한다.
2. **`tests/` 는 Isaac 없이 전부 통과**(현재 46개). 이 규칙이 CI 없이 경계를 지킨다.
3. **상수는 `excavator_core/interface.py` 한 곳**에서만 정의. sim/hw 가 이 하나를 읽는다.
4. 상수엔 출처 태그를 붙인다: `[URDF]`/`[FIT]`/`[SEED]`/`[TODO]`. 추정값을 확정처럼 두지 않는다.

3층 분리: `excavator_core`(공용 판단) ↔ `sim_isaac`(Isaac 전용) ↔ `hw_jetson`(실기 전용).
sim 과 실기는 **센서 계약(`excavator_core/sensors.py`)을 채우는 껍데기**일 뿐, 판단은 코어에.

---

## 7. 읽는 순서 (문서 지도)

1. **`CLAUDE.md`** — 프로젝트 규칙·아키텍처·Isaac 6.0.1 확정사항·체크포인트(CP1~6)·현재상태.
   **가장 먼저.** 여기에 "하지 말 것"과 "이미 확정된 숫자"가 다 있다.
2. **`RESEARCH_LOG.md`** — 번호순 연구 일지. 왜 그렇게 했는지의 근거. **이 프로젝트 최대 자산.**
3. **`DIRECTION.md`** / **`PLAN_STAGE1.md`** — 연구 방향·단계 계획.
4. **`PROCESS_SIM2REAL.md`** — Sim2Real 자율 루프 골격 설명.
5. **`SOIL_MODEL.md`** — 흙 저항 surrogate(FEE/RFT) 설계. (심화: `PAPER1_*.md`, `VOLUME_*.md`)
6. 메모/습관: `CLAUDE.md` 맨 끝 "습관" 절 — 지표를 먼저 의심, 물리를 눈으로 본다.

---

## 8. 실행 명령 모음

```powershell
# --- 코어 (conda exc_core) ---
conda activate exc_core
python -m pytest tests\ -q              # 46 passed 기준선
python tools\analyze_demo.py            # FK 재검증(2.71e-6 m)
python tools\auto_dig_rollout.py        # 자율 사이클 로직 검증(Isaac 무관)

# --- sim (C:\isaacsim\python.bat) ---
C:\isaacsim\python.bat sim_isaac\probe_excavator.py     # USD/DOF/드라이브 점검
C:\isaacsim\python.bat sim_isaac\view_demo.py --slow 2  # ep_0044 재생(GUI)
C:\isaacsim\python.bat sim_isaac\auto_cycle.py          # SURVEY 검출→DIG 자율(본다→정한다→판다)
```
(sim_isaac/ 안에 survey_pile.py, soil_dig.py 등 더 있다 — 각 파일 상단 docstring 이 1차 문서.)

---

## 9. v2 / v3 / Arduino — 역할 분담 (버전 교체 아님)

| 폴더 | 축 | 다루는 것 |
|---|---|---|
| **excavator_v2 (이 레포)** | sim2real 센서 셋업 | 실기 계측·엔코더·IMU·RGB-D·LiDAR·Jetson·sim2real 파이프라인 |
| excavator_v3 | 흙(soil) surrogate | 격자에 흙 질량을 담는 토질 모델, 굴착 정책 학습 검증 |
| Arduino | 하드웨어 사전실험 | 센서 셋업 전 하드웨어 예비 테스트 |

**v3 는 v2 의 다음 버전이 아니라 축이 다른 현역이다.** 센서·하드웨어·실기 계측이면 이 레포,
흙·surrogate·정책 학습이면 v3. (v3 를 함께 받았다면 그쪽은 별도 환경·별도 문서를 따른다.)

---

## 10. 문제 해결

- **`import excavator_core` 실패** — 폴더 구조가 깨졌다. `excavator_core/`·`sim_isaac/`·
  `tests/` 가 같은 루트 아래 있어야 한다. 또는 exc_core 환경이 아님.
- **테스트 46개 미만/에러** — 파이썬이 3.12 가 아니거나 numpy 누락. §4 재확인.
- **Isaac 스크립트가 API 에러** — Isaac 버전이 6.0.1 이 아닐 확률이 높다. §2.
- **화면이 안 뜬다/렌더 이상** — 드라이버 버전(§1). 581.42 이외 구간이면 교체.
- **4.5m 붐이 중력에 주저앉는다** — 드라이브 게인 문제. `set_arm_drive_gains()` 를
  `world.reset()` **전에** 호출해야 먹는다(`CLAUDE.md` Isaac 6.0.1 절 참조).
- **base_link 가 공중에서 떨어진다** — 재생 검증 시 `pin_base_to_world()` 로 고정해야 한다.
- **콘솔 한글이 깨진다(cp949)** — `set PYTHONIOENCODING=utf-8` 후 실행.

---

## 11. 넘겨주는 사람 체크리스트 (전달 전 확인)

- [ ] 이 압축을 푼 뒤 §5-1(`46 passed`)·§5-2(`2.71e-06 m`) 가 받는 쪽에서도 나오는지 확인 요청.
- [ ] Isaac Sim **6.0.1** 임을 명확히 전달(버전이 생명).
- [ ] GPU 드라이버 **581.42** 권장 구간 전달.
- [ ] `CLAUDE.md` → `RESEARCH_LOG.md` 순으로 읽기를 권할 것.
- [ ] 실기 하드웨어는 물리 장비라 별도(코드 뼈대만 포함)임을 알릴 것.
