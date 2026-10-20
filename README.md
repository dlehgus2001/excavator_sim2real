# excavator_sim2real

SNU 토목 HRG Lab — 굴착기 Isaac Sim **6.2.0** 공용 토대.
brick(boulder) 상호작용 · 관절 각도 센싱 · 3D LiDAR(Ouster OS1) pile 검출을 이 위에서 시작한다.

## 시작하기 (요약 — 자세한 단계는 [`SETUP.md`](SETUP.md))

1. **NVIDIA 드라이버 595.97** 설치 (clean install → 재부팅 → `nvidia-smi` 확인)
2. **Isaac Sim 6.2.0** standalone zip(`isaac-sim-standalone-6.2.0-windows-x86_64.zip`)을
   `C:\isaacsim` 에 풀고 `post_install.bat` → `isaac-sim.bat` 첫 실행(5~10분)
3. 저장소 clone
   ```powershell
   git clone https://github.com/gshs18/excavator_sim2real.git
   cd excavator_sim2real
   ```
4. 코어 테스트 (Isaac 불필요)
   ```powershell
   conda create -n exc_core python=3.12 numpy pytest -y
   conda activate exc_core
   python -m pytest tests -q        # 24 passed
   ```
5. Isaac 검증
   ```powershell
   C:\isaacsim\python.bat sim_isaac\probe_excavator.py
   C:\isaacsim\python.bat sim_isaac\scene_bringup.py      # ✅ 센서 로드 확인
   ```
6. brick 데모: `C:\isaacsim\python.bat sim_isaac\collect_boulder_demo.py --randomize`
7. LiDAR: `C:\isaacsim\python.bat sim_isaac\collect_boulder_demo.py --lidar` (Ouster OS1 점군 + pile 검출,
   기체 정면 고정. 스캔 모드·표시 점 수는 `--lidar-res`·`--lidar-show`)

요구 사양: Windows 11 · RTX GPU VRAM 16 GB+ · RAM 32 GB+ · SSD 여유 50 GB+

## 구조

```
excavator_core/   순수 numpy — FK/IK·센서 계약·격자/LiDAR pile 검출. Isaac import 금지
sim_isaac/        Isaac Sim 전용 — 씬·센서·brick 데모 수집
tools/ tests/     분석 · 테스트 (Isaac 불필요)
assets/ demos/    굴착기 USD/URDF · 참조 데모 ep_0044
```

## 문서

- [`SETUP.md`](SETUP.md) — 설치부터 실행까지 step-by-step
- [`CLAUDE.md`](CLAUDE.md) — 규칙·확정 사실 (Claude Code 가 자동으로 읽는다)
- 이전 연구 과정 전체 — git tag `archive-v2-6.0.1`
