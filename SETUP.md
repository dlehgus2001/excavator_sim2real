# 설치 → 실행 step-by-step (Isaac Sim 6.2.0, Windows 11)

처음 받는 사람 기준으로, 위에서부터 순서대로 따라 하면 된다.
각 단계 끝의 **✅ 확인**이 나오지 않으면 다음 단계로 넘어가지 않는다.

> 2026-10-19~20 RTX 4070 Ti SUPER · Windows 11 PC 에서 Step 1~7-L 을 실제로 밟았다(GUI 포함, 화면 사진은 그때 찍은 것).
> GPU 는 PC 마다 달라도 된다. Step 0 사양만 넘으면 같은 결과가 나와야 한다.

| Step | 내용 | 소요 |
|---|---|---|
| 0 | 사양 확인 | 5분 |
| 1 | NVIDIA 드라이버 595.97 | 15분 + 재부팅 |
| 2 | Isaac Sim 6.2.0 내려받기·압축 해제 | 30분~ (네트워크) |
| 3 | Isaac Sim 첫 실행 (셰이더 캐시) | 5~10분 |
| 4 | Git·Conda·저장소 clone | 10분 |
| 5 | 코어 환경 + 테스트 (Isaac 불필요) | 5분 |
| 6 | Isaac 위에서 프로젝트 검증 | 15분 |
| 6-R | **기본 굴착기(실기 모형 1:14.5) 조종** | 5분 |
| 7 | brick 데모 수집 (실물 크기 시뮬) | - |
| 7-L | LiDAR 점군 + pile 검출 | 10분 |
| 8 | 이전 Isaac 버전 정리 | 5분 |

---

## Step 0. 사양 확인

| 항목 | 요구 (Isaac Sim 6.2.0 공식) | 확인 방법 |
|---|---|---|
| OS | **Windows 11** (Windows 10 미지원) | `winver` |
| GPU | RTX 계열, **VRAM 16 GB 이상** (최소 RTX 4080급) | 작업 관리자 → 성능 → GPU |
| RAM | 32 GB 이상 | 작업 관리자 → 성능 → 메모리 |
| 디스크 | SSD 여유 **50 GB 이상** | 파일 탐색기 |
| 인터넷 | Isaac 기본 에셋을 온라인으로 받는다 | - |

RT 코어 없는 GPU(A100/H100)는 지원 안 된다.

---

## Step 1. NVIDIA 드라이버 595.97 설치

6.2.0 은 Windows 드라이버 **595.97** 에서 테스트됐다. "최신"이 아니라 **이 버전**을 쓴다.

1. **현재 버전 확인.** PowerShell 을 열고:
   ```powershell
   nvidia-smi
   ```
   오른쪽 위 `Driver Version: xxx.xx` 를 본다. 이미 595.97 이면 Step 2 로.
2. **내려받기.** 브라우저에서 https://www.nvidia.com/Download/index.aspx
   - 제품 유형: GeForce (워크스테이션 GPU 면 NVIDIA RTX / Quadro)
   - 제품 시리즈 / 제품: 자기 GPU (예: RTX 40 Series → RTX 4070 Ti SUPER)
   - 운영체제: **Windows 11**
   - 다운로드 유형: Game Ready 또는 Studio (595.97 이 있는 쪽)
   - 검색 → 목록에서 **595.97** 선택 → 다운로드.
     맨 위가 다른 버전이면 페이지 하단 **"Beta and Older Drivers"** 에서 찾는다.
3. **설치.** 받은 `.exe` 실행
   - "NVIDIA 그래픽 드라이버" (NVIDIA App 은 선택 사항)
   - 설치 옵션 화면에서 기본값 '빠른 설치'가 아니라 **사용자 정의(고급)** 를 고른다
     → 다음 화면에서 **"새로 설치 수행(Perform a clean installation)"** 체크

     <img src="docs/img/driver_install.png" width="420">
   - 설치 중 화면이 몇 번 깜빡이는 건 정상
4. **재부팅.**
5. **✅ 확인:**
   ```powershell
   nvidia-smi
   ```
   `Driver Version: 595.97` 이고 GPU 이름·`CUDA Version` 이 보이면 성공.

> 주의: 드라이버를 올리면 이전 Isaac 버전(6.0.x 등)이 제대로 안 돌 수 있다. 6.2.0 으로
> 옮길 거라 상관없지만, 이전 버전은 Step 6 검증이 끝날 때까지 지우지 않는다.

---

## Step 2. Isaac Sim 6.2.0 내려받기·압축 해제

1. https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/download.html
   에서 **`isaac-sim-standalone-6.2.0-windows-x86_64.zip`** 을 내려받는다.
   - 같은 페이지의 WebRTC Streaming Client, Assets Complete pack(5분할)은 **받지 않아도 된다.**
2. **(권장) 무결성 확인.** 다운로드 폴더에서:
   ```powershell
   Get-FileHash .\isaac-sim-standalone-6.2.0-windows-x86_64.zip -Algorithm MD5
   ```
   다운로드 페이지에 적힌 MD5 와 같아야 한다 (`86dabd127e9e8c225c239b41a8e3909b`).
3. **설치 폴더를 정한다.** 이하 `<ISAAC>` 라고 부른다.
   - Isaac 이 처음인 PC: **`C:\isaacsim`** (공식 예시 경로)
   - 이미 다른 버전이 `C:\isaacsim` 에 있는 PC: **`C:\isaacsim-6.2.0`** 처럼 따로 둔다
   - 경로에 **공백·한글을 넣지 않는다.**
4. 폴더를 만들고 zip 을 **그 안에** 푼다. 풀고 나면 `<ISAAC>\isaac-sim.bat`,
   `<ISAAC>\python.bat` 이 바로 보여야 한다 (한 단계 더 들어가 있으면 내용물을 위로 옮긴다).
5. `<ISAAC>\post_install.bat` 더블클릭 (튜토리얼 예제 링크 생성).
   `"Symlink extension_examples created."` 가 나오면 된다.
6. **Visual C++ 재배포 패키지(x64) 최신판 설치:** https://aka.ms/vs/17/release/vc_redist.x64.exe
   설치하지 않으면 Isaac 실행 때마다 `Visual C++ runtime version 14.29... is older than build
   version 14.38...` 경고가 뜬다 (동작은 하지만 없애는 게 좋다).

- ⚠️ **pip 로 `isaacsim` 을 설치하지 않는다.** 이 프로젝트는 번들 `python.bat` 만 쓴다.
- Isaac Lab 은 설치하지 않는다 (필요 없음).

---

## Step 3. Isaac Sim 첫 실행

0. **(권장) 셰이더 캐시 예열:** `<ISAAC>\warmup.bat` 실행. 창 없이 5~10분 돌고 마지막에
   `"Shader cache is warmed up."` · `"Python app shader cache is warmed up."` 가 나온다.
   이걸 해두면 이후 첫 실행이 빨라진다. 도중에 재부팅하면 처음부터 다시 돌린다.
1. **호환성 검사:** `<ISAAC>\isaac-sim.compatibility_check.bat` 실행
   → GPU·드라이버·VRAM·RAM 항목이 통과인지 보고, **Test Kit** 버튼으로 실행 테스트.
   초록 = 통과, **주황 = 권장치 미달 경고(실행은 된다)**, 빨강 = 미달. 예시(RAM 32 GB 는 주황):

   <img src="docs/img/compat_check.png" width="360">
2. **GUI 실행:** `<ISAAC>\isaac-sim.bat`
   - 첫 실행은 **셰이더 캐시 때문에 2~10분** 걸린다. 창이 멈춘 것처럼 보여도 기다린다.
     콘솔 마지막에 `Isaac Sim Full App is loaded.` · `app ready` 가 나오면 다 뜬 것이다.
   - 그 전에 나오는 `[Warning]` 줄(`omniclient ... empty URL`, `fabric ... version incompatibility`,
     `mdl_list_cache is not complete`)은 무시해도 된다.
   - Omniverse 로그인을 요구하면 로그인한다.
3. **✅ 확인:** Isaac Sim 창이 뜨고 빈 스테이지가 보이면 닫는다. 그리고 PowerShell 에서:
   ```powershell
   <ISAAC>\python.bat -c "import isaacsim; print('isaac ok')"
   ```
   `isaac ok` 가 나오면 성공.

---

## Step 4. Git·Conda·저장소

1. 없으면 설치: **Git for Windows** (https://git-scm.com), **Miniconda** (https://docs.conda.io/en/latest/miniconda.html)
2. GitHub 저장소 초대를 수락한다 (private 저장소).
3. 원하는 폴더에서 (예: `C:\Projects`):
   ```powershell
   git clone https://github.com/gshs18/excavator_sim2real.git
   cd excavator_sim2real
   ```
4. **✅ 확인:** 폴더에 `CLAUDE.md`, `SETUP.md`, `excavator_core\`, `sim_isaac\`, `assets\` 가 있다.

---

## Step 5. 코어 환경 + 테스트 (Isaac 불필요)

**Anaconda Prompt** (또는 conda 가 잡힌 PowerShell) 에서 저장소 루트로 이동 후:
```powershell
conda create -n exc_core python=3.12 numpy pytest -y
conda activate exc_core
python -m pytest tests -q
python tools\analyze_demo.py
```
**✅ 확인:**
- 실패가 없어야 한다. USD, Warp 또는 CUDA가 필요한 테스트는 해당 환경에서만 실행된다.
- `[FK 검증]  잔차 평균 2.71e-06 m`

`exc_core` 는 numpy 전용으로 유지한다 (실기 Jetson 대역이자 골든 룰 강제 장치).
그림 등에 다른 패키지가 필요하면 별도 환경을 만든다.

---

## Step 6. Isaac 위에서 프로젝트 검증

저장소 루트에서, 이 순서대로. (`<ISAAC>` 는 Step 2 의 설치 폴더)
```powershell
$env:PYTHONIOENCODING = "utf-8"                              # 콘솔 한글 깨짐 방지
<ISAAC>\python.bat sim_isaac\probe_excavator.py              # 6-1
<ISAAC>\python.bat sim_isaac\probe_sensors.py                # 6-2
<ISAAC>\python.bat sim_isaac\view_demo.py --slow 2 --loops 3 # 6-3 (GUI)
<ISAAC>\python.bat sim_isaac\scene_bringup.py                # 6-4 (GUI)
```

| | 확인할 것 (2026-10-19, 6.2.0 실측 기대값) |
|---|---|
| 6-1 | `ARM_DOF_INDEX = [5, 6, 7, 0]` · `interface.ARM_DOF_INDEX 와 일치` · 관절 4개 모두 `OK` |
| 6-2 | `IMU 생성 성공` · `\|a\|≈9.8 m/s^2` · `gravity_ok=True` (기울기 ≈7° 는 정상 — base 를 고정하지 않은 자세) |
| 6-3 | `관절 추종오차 평균 0.046 최대 0.14 rad`(cab — 실기 질량에선 데모의 급선회가 구동 한계에 걸린다, CLAUDE.md 질량 모델. `--mass-model usd` 면 0.0082 / 0.0197) · `FK vs 시뮬 최대 0.0005 m`. GUI 에서 노란 굴착기가 밝게 보이고, ep_0044 를 3번 재생하는 동안 **팔이 처지지 않는지** 눈으로. 재생이 끝나도 창은 남는다 — 닫으면 종료 |
| 6-4 | `[RGB-D] rgb=(480, 848, 3) ... 유효커버리지` 가 0% 가 아니고 마지막에 `✅ 센서 로드 확인` |

창 없이 숫자만 보려면 6-3, 6-4 에 `--headless` 를 붙인다.
첫 줄에 `NativeCommandError` 나 `pxr.Semantics is deprecated` 경고가 보여도 정상이다
(PowerShell 이 stderr 경고를 그렇게 표시한다).

막히면 콘솔 출력 전체를 Claude Code 에 붙여넣고 물어본다 (`CLAUDE.md` 를 자동으로 읽는다).

---

## Step 6-R. 기본 굴착기 — 실기 모형(1:14.5) 조종

이 프로젝트의 **기본 굴착기는 연구실 실기 모형**(Fumotec PC-490 = Komatsu PC490LC 1:14.5 무한궤도 RC, 붐 49 cm · 19 kg)이다.
모델 파일은 `assets/urdf_real/excavator_real.urdf` (Jetson·ROS 에 넘길 파일도 이것).
```powershell
<ISAAC>\python.bat sim_isaac\teleop_real.py                 # 궤도로 땅에 서서 키보드 조종 (GUI)
<ISAAC>\python.bat sim_isaac\teleop_real.py --stance pinned # 하부 고정
<ISAAC>\python.bat sim_isaac\teleop_real.py --view side     # 시작 카메라: iso(기본)·side·cab·rear·front·bucket·work
<ISAAC>\python.bat sim_isaac\teleop_real.py --site cut      # 절토: 흙 위에 서서 앞 흙 더미(높이 14 cm, 약 7.4 L)를 깎는다
<ISAAC>\python.bat sim_isaac\teleop_real.py --site trench   # 터파기: 노란 선 안을 12 cm 깊이로 판다 (바닥 20 cm), 왼쪽 45° 덤프 상자에 쏟는다
<ISAAC>\python.bat sim_isaac\teleop_real.py --site trench --material dry   # 흙: dry · default(기본) · moist
<ISAAC>\python.bat sim_isaac\teleop_real.py --speed 0.5     # 시간을 절반 속도로 (직접 조작해 시연 모을 때, 실행 중 [ ] 키)
<ISAAC>\python.bat sim_isaac\view_urdf.py                   # 모델만 보기 (관절이 사인파로 움직임, --still = 정지)
```
**절토와 터파기**는 같은 1 cm 격자에서 원지반, 풀린 흙, 궤도 자국을 계산한다. 버킷이 지나간 만큼 흙을 깎고,
흙의 저항과 담긴 무게가 밸브 응답과 차체에 영향을 준다. 느슨한 흙은 재료별 안식각까지 흘러내린다.
차체 아래도 팔 수 있고, 양쪽 궤도는 바뀐 지면에서 각자 접지한다. 원래 작업장 밖은 단단한 지면이다.

**덤프 트럭**은 두 작업장 모두 처음 하부 정면에서 왼쪽 45°에 있다. 적재함 안쪽은 44 × 20 × 11 cm로 약 9.7 L다.
붐을 올리고(E) 왼쪽으로 선회해(U) 벽 위에서 버킷을 펴면(A) 흙이 낙하해 쌓인다. 가장자리가 차면 바닥으로 넘친다.
`T`로 트럭을 교대하면 적재량과 대수를 누적한다. `R`은 지형과 적재함, 버킷 속 흙과 누적 기록을 초기화한다.

**이동 모드**는 `--site trench`와 `--site cut`에서 **Tab**으로 켜고 끈다. 앞뒤는 하부 궤도 기준이다.
모드를 바꿀 때 누르고 있던 키는 놓았다가 다시 누른다. 예를 들어 암을 접던 `W`가 곧바로 왼쪽 주행으로 이어지지 않는다.

| 이동 모드 키 | 동작 |
|---|---|
| W / S | 왼쪽 궤도 전진 / 후진 |
| I / K | 오른쪽 궤도 전진 / 후진 |
| W + I / S + K | 직진 / 후진 |
| W + K / S + I | 오른쪽 / 왼쪽 제자리 선회 |
| Shift / Space | 빠르게 / 감속 정지 |

한쪽만 구동하면 반대쪽을 중심으로 돌아간다. 지면 높이와 미끄러짐에 따라 실제 회전 중심이 달라진다.
흙 없는 평지(`--site none`)에서는 기존 W/S 앞뒤, A/D 좌우 선회를 쓴다. `--stance pinned`와 `--heightmap`은 주행을 지원하지 않는다.
[흙 모델과 조작 방법](docs/soil_grid.md)에 지면 반력, 굴착과 상차, 궤도 접지와 검증 방법을 정리했다.

**작업 모니터**(뷰포트 왼쪽 `Machine Guidance` 창 — 실기 운전석 옆 머신 가이던스 모니터처럼, `--no-monitor` 로 끔):
큰 글씨 = 날끝이 목표면보다 위 / 도달(±1 cm) / 아래 몇 cm, 왼쪽 라이트바(위 빨강 3 칸 · 초록 · 아래 파랑 3 칸), 옆모습 =
날끝을 지나는 팔 평면 단면(흙 · 초록 목표면 선 · 빨강 = 더 팔 흙 · 파랑 = 목표보다 깊게 판 곳 · 기계), 평면도 = 칸마다
흙 − 목표면 색(위 = 하부 앞, 노란 테두리 = 목표 범위), 아래 글 = 날 좌우 끝 높이 · 남은 흙 · 날끝 거리·높이 · 버킷 각 ·
선회각 · 목표 범위 안/밖. 목표면은 터파기 = 노란 범위 안 −12 cm · 밖 0 (바닥은 −20 cm 라 더 파면 과굴착), 절토 = 원지반 z 0. 실측 지형·흙 없음은 목표면이
없어 지금 흙(지면) 기준. `P` 캡처 때 모니터 그림도 `*_monitor.png` 로 저장된다.

| 작업 모드 또는 공통 키 | 동작 |
|---|---|
| Tab | 작업 ↔ 이동 |
| R | 작업장 흙 초기화 |
| 1 / 2 / 3 | 흙 재료 건조 / 중간 / 축축 (지형은 그대로) |
| T | 트럭 교대 |
| Q / E | 붐 내림 / 올림 |
| W / S | 암 접기 / 펴기 |
| D / A | 버킷 말기 / 펴기 |
| U / O | 선회 좌 / 우 (기본 허용, `--no-swing` 으로 잠금) |
| SPACE | 누르는 동안 팔 정지 |
| B | 자세·차체 리셋 |
| P | 화면 캡처 → `runs/teleop_real/` |
| [ / ] | 시간 느리게 / 빠르게 — 0.1 · 0.25 · 0.5 · 0.75 · 1 배 (시작 값 `--speed`, 패널 제목에 표시). 물리는 sim 시간 그대로라 동작·기록은 같고 보기에만 느리다 |

**✅ 확인:** 1~2분 뒤 노란 PC490 모형이 지면 위에 서 있고, 오른쪽 `Real Excavator Teleop` 패널에 관절각·토크/한계·
들림이 바뀐다. 붐을 끝까지 내리면(Q) 버킷이 받친 채 차체 앞이 들리고, 올리면(E) 내려앉는다. 끝낼 때 콘솔에
`실시간 비 1.00` 근처가 찍힌다(화면이 느려도 시뮬 시간은 실제 시간과 같게 흐른다). 키가 안 먹으면 뷰포트를 한 번 클릭.

- 밸브 응답(지연·데드존·속도)·버킷 한계 −32 ~ 119°·관절 속도 한계는 **Jetson 실측**(11-19). **선회는 기본 허용**이며
  `--no-swing` 으로 잠글 수 있다. 붐·암 한계와 토크는 아직 예전 시뮬 기반 추정값(재보정 `[TODO]`).
- 흙(MPM)·brick·LiDAR 는 아직 **실물 크기 시뮬**(붐 4.6 m, Step 6~7-L)에서만 돈다.

---

## Step 7. brick 데모 수집 (실물 크기 시뮬)

```powershell
<ISAAC>\python.bat sim_isaac\collect_boulder_demo.py               # 균일 brick
<ISAAC>\python.bat sim_isaac\collect_boulder_demo.py --randomize   # 크기·질량 랜덤 분포
```
창이 뜨고 brick 더미가 가라앉으면(30초~1분) 아래 화면이 된다. 오른쪽 위에
**`Excavator Teleop` 패널**(녹화 상태 + 버튼 + 키 안내)이 따로 뜬다. 안 보이면 메뉴 `Window` 에서 찾는다.

<img src="docs/img/brick_demo.png" width="640">

**키는 Isaac 창에 포커스가 있어야 먹는다.** 먼저 뷰포트(3D 화면)를 마우스로 한 번 클릭한다.
관절 키는 **누르고 있는 동안** 움직인다.

| 키 | 동작 |
|---|---|
| `Q` / `E` | boom 내림 / 올림 |
| `W` / `S` | stick + / − |
| `D` / `A` | bucket 말기 / 펴기 |
| `U` / `O` | cab 좌 / 우 선회 |
| `SPACE` | **누르고 있는 동안** 팔 정지 (녹화와 무관) |
| `R` | **한 번** 누르면 녹화 시작, 다시 **한 번** 누르면 정지 + 자동 저장 |
| `B` | 더미 원위치 리셋 = 새 에피소드 (녹화 중에는 안 먹는다) |
| `X` | 방금 저장한 파일 삭제 (실수 취소) |

`R`·`B`·`X` 는 패널 버튼으로 눌러도 같다. **연타하지 않는다** — `R` 은 누를 때마다
시작/정지가 번갈아 걸리고, 0.3초 미만 녹화는 저장하지 않는다.

**에피소드 하나 = 이 순서:**
1. (두 번째부터) `B` → 더미 리셋, 패널이 `○ 대기` 인지 본다
2. `R` 한 번 → 패널이 `● 녹화 중  0.0 s` 로 바뀌고 초가 올라간다
3. 더미 쪽에서 퍼기(`Q`·`D`) → 들기(`E`) → `U`/`O` 로 드롭존(초록 원, 울타리)으로 선회 → 펴서 붓기(`A`)
4. `R` 한 번 → 콘솔에 `■ 저장 boulder_<시각>.npz (… step) 배달 N · 담김 최대 M` , 패널 `마지막 저장:` 갱신
5. 확인 (exc_core 환경, 저장소 루트):
   ```powershell
   python -c "import numpy as np,glob; f=sorted(glob.glob('demos/boulder_*.npz'))[-1]; d=np.load(f); print(f, d['acts'].shape, d['obs'].shape, 'delivered', d['delivered'])"
   ```
   → `(T, 4) (T, 22) delivered N` 이면 ep_0044 와 같은 포맷으로 저장된 것이다.

성과 = 배달 수. 저장 위치는 `demos\` (git 에는 안 올라간다 — `.gitignore`).
- 느리다 → `--n 250` (brick 개수 줄이기)
- brick 이 튄다 → `--pack 1.3`
- 노브 전체 → `sim_isaac\collect_boulder_demo.py` 상단 docstring

### Step 7-L. LiDAR 점군 + pile 검출 (Ouster OS1 SR 128 대역)

```powershell
<ISAAC>\python.bat sim_isaac\collect_boulder_demo.py --headless --lidar   # 숫자 검증 (창 없음, 2~3분)
<ISAAC>\python.bat sim_isaac\collect_boulder_demo.py --lidar              # GUI
```
- 센서 에셋을 Isaac 온라인 에셋 서버에서 받는다 → **인터넷 연결 필요.**
- **센서 위치:** 기본은 **기체 정면의 고정 삼각대**(회색 기둥). 더미(world 4,−3)와 드롭존(4,3)의
  대칭축 위, 두 구역보다 먼 world (12.7, 0) 높이 3 m 에서 기체를 마주 보고 10° 숙여 있다.
  `--lidar-mount cab` 이면 운전실 위에 달려 cab 과 같이 돈다(이전 방식).
- **✅ headless 확인 (기본 front):** 마지막 줄들이 대략
  `LiDAR 24xxx점 (몸·팔 제거 후 22xxx, 지도 64xx칸·60scan) | 파일 (4.4,-2.8) h 1.5 m … 오차 0.4 m`
  그리고 `◆ LiDAR 스냅샷 lidar_<시각>.npz` (저장 위치 `runs\`, git 제외).
  - 오차 0.4 m 는 고정 센서가 **더미의 앞면만** 보기 때문이다(중심이 센서 쪽으로 치우침).
    cab 장착(`--lidar-mount cab`)은 cab 을 돌려 여러 방향에서 보므로 0.27 m.
- **GUI:** 1초마다 점군이 다시 그려진다. **자홍 = 검출에 쓰는 지형 점**(지면·더미), **회색 = 기체
  몸·팔·버킷이라 걸러낸 점.** 패널 아래에 검출 결과(파일 위치·높이·정답과의 오차)가 함께 갱신된다.

  **정상 화면** — 센서(가운데 위 회색 기둥) 둘레로 지면 점이 바닥에 고리처럼 깔린다. 센서 바로
  아래 반경 ~5 m 는 수직 FOV 밖이라 빈 원으로 남는 게 정상이다. 더미·드롭존·굴착기 쪽 점이 촘촘하다:

  <img src="docs/img/lidar_front.png" width="640">

  **이상한 화면** — 지면이 공중에 기울어진 벽처럼 서 있으면 점군 좌표가 잘못 그려진 것이다
  (예전 버그, 지금 코드에선 안 나와야 한다. 보이면 `git pull` 이 됐는지 확인):

  <img src="docs/img/lidar_wrong.png" width="360">
  - 하단 경고 `MotionBVH for lidar model not enabled` 는 무시해도 된다 — 센서가 빨리 움직일 때의
    회전 중 왜곡을 넣지 않는다는 뜻이고, 고정 센서·느린 cab 에는 영향이 작다.
  - 퍼는 동안 팔이 더미를 가리면 그 부분은 갱신이 멈추고, 팔이 비키면(스윙·하역) 다시 채워진다.
  - `L` (또는 패널 버튼): 지금 점군·누적 지도·검출 결과를 `runs\lidar_<시각>.npz` 로 저장.
  - `B` 로 더미를 리셋하면 지도도 새로 시작한다.
- **바꿀 수 있는 것** (기본값은 `excavator_core\interface.py` 의 `LIDAR_*`, `[TODO]` = 실물로 확정할 값):

  | 옵션 | 뜻 | 기본 |
  |---|---|---|
  | `--lidar-res 512\|1024\|2048` · `--lidar-hz 10\|20` | **스캔 밀도 = OS1 동작 모드.** 512·1024·2048×10 Hz, 512·1024×20 Hz 만 있다(실물 설정과 맞춘다). 점 수 ≈ 128×해상도 | 512 × 10 Hz (약 2.4만 점) |
  | `--lidar-show N` | GUI 에 그릴 최대 점 수 — **표시만** 줄이고 검출은 전체 점을 쓴다. 0 = 전부. 느리면 낮춘다 | 8000 (센서 25 m 안) |
  | `--lidar-mount front\|cab` | 정면 고정 삼각대 / 운전실 위 | front |
  | `--lidar-front X Y H` | front 위치: X·Y 는 cab 회전축 기준(m), H 는 지면 위 높이 | 12 0 3 |
  | `--lidar-pitch 도` | 아래로 숙이는 각 | front 10 · cab 40 |

---

## Step 8. 이전 Isaac 버전 정리 (해당자만)

Step 6 이 전부 ✅ 인 뒤에만:
1. 이전 Isaac 폴더(예: `C:\isaacsim` 6.0.x, 6.1.x 폴더)를 삭제한다.
2. 이전 버전 캐시를 지우려면 지우기 **전에** 그 버전의 `clear_caches.bat` 을 먼저 실행한다.
3. 6.2.0 을 `C:\isaacsim-6.2.0` 에 뒀다면 그대로 써도 되고, 이름을 `C:\isaacsim` 으로 바꿔도 된다.

---

## 문제 해결

| 증상 | 조치 |
|---|---|
| `nvidia-smi` 가 595.97 이 아님 | Step 1 을 clean install 로 다시, 재부팅 |
| Isaac 창이 몇 분째 안 뜸 | 첫 실행은 5~10분 정상. 그 이상이면 `isaac-sim.compatibility_check.bat` |
| 설정이 꼬임 | `<ISAAC>\isaac-sim.bat --reset-user` / `<ISAAC>\clear_caches.bat` |
| 콘솔 한글 깨짐 | `$env:PYTHONIOENCODING = "utf-8"` |
| API/import 에러 | Isaac 버전이 6.2.0 인지 확인. 6-1 출력을 Claude Code 에 보여준다 |
| 붐이 주저앉음 | `set_arm_drive_gains()` 가 `world.reset()` **전**에 호출됐는지 |
| `import excavator_core` 실패 | 저장소 루트에서 실행했는지, 폴더 구조가 그대로인지 |
| `24 passed` 미만 | `conda activate exc_core` 했는지, python 3.12 인지 |

참고: [Isaac Sim 6.2.0 Requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html) ·
[Download](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/download.html) ·
[Workstation Installation](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_workstation.html)
