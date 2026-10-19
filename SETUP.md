# 설치 → 실행 (Isaac Sim 6.2.0, Windows 11)

> ⚠️ 작성 중: 6.2.0 실측 검증 전이다. 검증이 끝나면 이 줄을 지운다.

## 1. 요구사항
- **Windows 11** (6.2.0 은 Windows 10 미지원)
- RTX GPU, VRAM 16 GB 이상 (공식 최소 RTX 4080 16 GB)
- **NVIDIA 드라이버 595.97** (6.2.0 공식 요구값)
- 디스크 여유 50 GB, Anaconda/Miniconda, Git

## 2. 드라이버
1. 현재 버전 확인: PowerShell 에서 `nvidia-smi`
2. https://www.nvidia.com/Download/index.aspx 에서 GPU·Windows 11 선택 → **595.97** 내려받기
   (최신이 아니라 이 버전. 목록에 없으면 "Beta and Older Drivers" 에서 찾는다)
3. 설치 시 **사용자 정의 설치 → "새로 설치 수행(Clean install)"** 체크 → 재부팅
4. `nvidia-smi` 로 `595.97` 확인

## 3. Isaac Sim 6.2.0 (standalone)
1. https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/download.html 에서 Windows 판 다운로드
2. 공백 없는 경로에 설치/압축 해제. 예: `C:\isaacsim62` (이하 `<ISAAC>`)
3. 확인: `<ISAAC>\python.bat -c "import isaacsim; print('ok')"` (첫 실행은 셰이더 컴파일로 수 분)
- **pip `isaacsim` 과 섞지 않는다.** 번들 `python.bat` 만 쓴다. Isaac Lab 은 필요 없다.
- 이전 버전(6.0.x/6.1.x)은 6.2.0 검증이 끝난 뒤 지운다.

## 4. 저장소
```powershell
git clone https://github.com/gshs18/excavator_sim2real.git
cd excavator_sim2real
```

## 5. 코어 환경 (Isaac 불필요)
```powershell
conda create -n exc_core python=3.12 numpy pytest -y
conda activate exc_core
python -m pytest tests -q          # 기대: 19 passed
python tools\analyze_demo.py       # 기대: [FK 검증] 잔차 평균 2.71e-06 m
```
`exc_core` 는 numpy 전용으로 유지한다(실기 Jetson 대역 = 골든 룰 강제 장치).

## 6. Isaac 검증 (이 순서대로)
```powershell
<ISAAC>\python.bat sim_isaac\probe_excavator.py         # API·DOF 순서·드라이브 출력, 에러 없으면 OK
<ISAAC>\python.bat sim_isaac\probe_sensors.py           # IMU·카메라 API 경로 확인
<ISAAC>\python.bat sim_isaac\view_demo.py --slow 2      # ep_0044 재생(GUI) — 팔이 처지지 않는지 눈으로
<ISAAC>\python.bat sim_isaac\scene_bringup.py           # brick 더미 + 굴착기 + 센서 → "✅ 센서 로드 확인"
```

## 7. brick 데모 수집
```powershell
<ISAAC>\python.bat sim_isaac\collect_boulder_demo.py               # 균일 brick
<ISAAC>\python.bat sim_isaac\collect_boulder_demo.py --randomize   # 크기·질량 랜덤 분포
```
조작: `Q/E` boom · `W/S` stick · `A/D` bucket · `U/O` cab · `SPACE` 정지 ·
`R` 녹화 시작/정지(자동 저장 `demos/boulder_<시각>.npz`) · `B` 더미 리셋 · `X` 마지막 저장 삭제.
느리면 `--n 250`, brick 이 튀면 `--pack 1.3`. 노브 전체는 스크립트 상단 docstring.

## 8. 문제 해결
- 콘솔 한글 깨짐 → `$env:PYTHONIOENCODING="utf-8"`
- API/import 에러 → Isaac 버전 확인(6.2.0), `probe_excavator.py` 출력을 Claude Code 에 보여준다
- 붐이 주저앉음 → `set_arm_drive_gains()` 가 `world.reset()` **전**에 호출됐는지
- `import excavator_core` 실패 → 저장소 루트 구조(`excavator_core/`·`sim_isaac/`)가 깨졌는지
