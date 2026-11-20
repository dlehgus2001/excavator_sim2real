# 실측 soilbox 지형 (2026-11-20)

`soilbox_calib_20261120_120504`의 `capture.npz`와 `calib.yaml`로 복원한 지형이다.
PNG의 색을 높이로 변환하지 않고, 20개 LiDAR 스캔(약 260만 점)에 센서 외부보정과 상자 좌표 변환을 적용했다.

```powershell
$env:PYTHONIOENCODING = "utf-8"
C:\isaacsim\python.bat sim_isaac\teleop_real.py --heightmap assets\terrain\soilbox_20261120.npz --material default
```

흙은 기존 **중간(약간 축축), `default`** 재료다. 밀도 1750 kg/m³, 점착력 1500 Pa,
안식각 38°, 토량환산계수 1.15를 사용한다. 굴착기 형상·질량·유압·관절 한계·초기 자세·선회 잠금은 변경하지 않았다.
`R`로 복원 지형을 초기 상태로 되돌리고, 기존 조종 키로 굴착할 수 있다.

지형만 보정 파일의 차체 위치·yaw에 맞춰 변환했다. 시뮬레이터의 차체는 기존 원점에 그대로 두고,
상자의 실측 바닥을 기존 지지면 `z=0`에 맞췄다. `T_box_base`의 추정 높이 12.6 mm는 차체에 적용하지 않는다.
상자 크기는 1.8 × 1.8 m, 벽 혼합 반사를 빼기 위한 가장자리 여백은 4 cm다.
회전된 상자를 담는 243 × 243 격자(1 cm)를 사용하며 상자 밖은 평지다. 상자 벽은 흙으로 복원하지 않는다.

차체 영역과 팔 방향의 좁은 띠를 제거하고 셀별 높이 중앙값을 사용했다. 메시의 센서 노이즈 돌기를 줄이기 위해
3×3 셀 중앙값 필터와 σ=0.65 셀 가우시안 필터를 적용했다. 원본 관측 중앙값과 관측 대비 RMSE는 산출물에 보존한다.
알려진 관절값 중 암(stick)은
결측이므로 정밀한 로봇 메시 마스킹 대신 보수적인 영역 마스킹을 했다. 직접 관측한 지표면은 약 38%다.
가려진 부분은 주변 높이를 고정한 조화 보간으로 추정했으며, 차체 바로 아래의 미관측 지지면은 0 m로 둔다.
측정 하한의 작은 음수 노이즈는 단단한 상자 바닥 0 m로 제한한다. 보간은 숨은 지형의 실측값이 아니다.

산출물:

- `assets/terrain/soilbox_20261120.npz`: pickle 없이 로드하는 높이·격자·바닥·관측 상태·원본 관측 높이.
- `assets/terrain/soilbox_20261120.json`: 보정 출처·마스킹 범위·복원 통계.
- `assets/terrain/soilbox_20261120.png`: 관측/복원/보간 상태 비교. 빨간 화살표는 굴착기 전방이다.

재생성 (변환 도구에만 scipy, PyYAML, matplotlib 추가 필요):

```powershell
python tools\reconstruct_soilbox.py "C:\Users\이도현\Downloads\soilbox_calib_20261120_120504" --out assets\terrain\soilbox_20261120.npz
```

원본 recorder는 점군 목록을 object 배열로 저장하므로 변환 도구는 신뢰하는 로컬 `capture.npz`를 읽을 때만
`allow_pickle=True`를 사용한다. 시뮬레이터용 산출물 로더는 `allow_pickle=False`다.
