# 1차 연구 RL 학습 운영 가이드 (실행 · 현황판 · 하이퍼파라미터)

학습을 **돌리고, 지켜보고, 멈추고, 이어 가고, 결과를 보는** 데 필요한 것만 모았다. 구현·설계 배경은 `docs/phase1_rl.md`,
명세는 `Phase1_IsaacLab_RL_Spec.md`. 명령은 모두 저장소 루트(`taniwha\`)에서 PowerShell 로 친다.

---

## 1. 한눈에

| 하려는 것 | 명령 |
|---|---|
| 처음부터 학습 (Isaac Lab 헤드리스, 1024 env) | `C:\isaacsim\python.bat learning\train_phase1.py --backend isaaclab --num-envs 1024 --out runs\phase1\lab2` |
| 현황판 띄우기 | `python tools\phase1_dashboard.py` → 브라우저 http://127.0.0.1:8765 |
| 멈추기 | 학습 창에서 `Ctrl+C` (체크포인트는 이미 저장된 것까지 남는다) |
| 이어서 학습 | `... train_phase1.py --resume runs\phase1\lab2\step1.pt --steps 23 --out runs\phase1\lab2` |
| 정책 눈으로 보기 | `C:\isaacsim\python.bat learning\view_phase1.py --ckpt runs\phase1\lab2\low_best.pt` (학습 끈 뒤) |
| 숫자로 평가 | `C:\isaacsim\python.bat learning\eval_phase1.py --ckpt runs\phase1\lab2\final.pt --site cut` |

---

## 2. 학습 실행

### 2.1 기본 명령

```
C:\isaacsim\python.bat learning\train_phase1.py --backend isaaclab --num-envs 1024 --out runs\phase1\<폴더이름>
```

- **Isaac Lab 헤드리스**로 돈다(창 없음, PhysX GPU 물리 1024 env 병렬). `--gui` 를 주면 창이 뜨지만 1024 env 를 그리느라
  느려서 학습엔 쓰지 않는다.
- `--out` 폴더 이름은 실행마다 새로 짓는다(`lab2`, `lab3`, `lr1e-4` …). 현황판이 이 폴더 단위로 그래프를 보여 준다.
- 콘솔에 반복마다 `[step1/low] iter=… ret=… exit_rate=…` 한 줄씩 찍힌다(같은 내용이 `log.jsonl` 에도).

### 2.2 옵션

| 옵션 | 뜻 | 기본 |
|---|---|---|
| `--backend isaaclab\|torch` | `isaaclab` = PhysX 굴착기(본 학습). `torch` = Isaac 없는 근사 물리(빠른 디버깅) | isaaclab |
| `--num-envs N` | 병렬 env 수. VRAM 부족하면 512 로 | 1024 |
| `--out 폴더` | 결과 폴더 | `runs\phase1\train` |
| `--steps 123` | 돌릴 단계(1 · 2 · 3 조합). 예: `1` = 하위만, `23` = 상위부터 | 123 |
| `--resume x.pt` | 체크포인트에서 이어서(가중치·옵티마이저·설정·반복 수·검증 기록·Terrain Replay). 보상 설정(`reward_low`·`reward_high`)이 체크포인트와 다르면 그쪽 검증 기록(정체 판정용)은 비운다 | — |
| `--reset-plateau` | `--resume` 때 검증 기록을 비운다 — 보상은 같지만 정체 판정을 새로 시작할 때(예: 너무 일찍 넘어간 Step 1 을 더 학습) | 끔 |
| `--set sec.key=값` | 하이퍼파라미터 하나 덮어쓰기(여러 번 가능) | — |
| `--config x.json` | 하이퍼파라미터 여러 개를 JSON 으로(일부 키만 써도 됨) | — |
| `--gui` | 창 띄우기(디버깅용) | 꺼짐 |
| `--tmp C:/isaac_tmp` | 영문 임시 폴더(사용자 이름이 한글이라 URDF importer·Warp 가 필요) | `C:/isaac_tmp` |

### 2.3 3 단계 학습 절차

| 단계 | 무엇을 | 끝나는 조건 (`protocol.*`) | 저장 |
|---|---|---|---|
| **Step 1** 하위 단독 | 스쿱 한 번(진입 → 담기 → 정상 이탈)을 배운다. 상위 대신 "남은 흙 방향 + 잡음" 목표 | 검증 성공률 ≥ `low_success_rate`(0.90) **그리고** 점수 정체(최근 3 회 개선 < 2 %). 못 채우면 `step1_max_iters`(3000) 뒤 멈춤 | `low_100.pt`, `low_200.pt` …, `low_best.pt`, `step1.pt` |
| **Step 2** 상위 단독 | 하위를 얼리고, 어느 방향을 팔지 고르는 상위를 배운다 | 검증 제거율 ≥ `high_removal_target`(0.80) 그리고 생산성 정체. 못 채우면 `step2_max_iters`(300) 뒤 멈춤 | `high_N.pt`, `high_best.pt`, `step2.pt` |
| **Step 3** 교대 | 하위 `step3_low_iters`(500) ↔ 상위 `step3_high_iters`(100)를 `step3_rounds`(3) 라운드 | 최고 조합과 동률 이상이고 직전 대비 완수율이 0보다 큰 채 동일하며 RMSE·생산성 개선율이 각각 0 % 이상 2 % 미만이면 수렴 | `step3_round0..2.pt`, `final.pt` |

- 검증은 `validate_every`(50) 반복마다, 고정 절토 지형 32 개(`terrain.validation_size`)로 평균 행동을 돌린다. 상위 갱신은 마지막 반복도 검증한다.
- `high_best.pt`에는 Step 2·3을 통틀어 함께 검증한 상·하위 정책과 두 옵티마이저를 저장한다. 완수율이 높은 순, 동률이면 RMSE가 낮은 순, 다시 동률이면 생산성이 높은 순으로 고른다. 검증을 모두 마치고 수치 오류가 없는 결과만 후보가 된다.
- Step 3 시작과 매 라운드 끝에는 최고 조합보다 완수율이 10%p 이상 낮거나, 완수율이 늘지 않으면서 RMSE·생산성이 모두 10% 이상 악화되면 최고 조합으로 복구한다. `--set protocol.step3_rollback_drop=0.10`으로 두 기준을 함께 조정한다. 수치 오류가 나도 최고 조합이 있으면 복구한다. 시간 상한에 걸린 검증은 순위와 수렴 판정에서 제외한다.
- 복구 시 `step3/rollback`에 사유와 복구 회차를 기록하고 남은 라운드를 이어 간다. 누적 반복 수와 Terrain Replay는 유지한다. Step 3 종료 시 최고 조합이 있으면 `final.pt`에 그 조합과 최신 Replay를 저장한다. `step3/final_best`에 선택한 원래 회차와 성적이 남는다.
- 기준을 못 채우고 멈추면 **종료 코드 3**, `run_status.json` 의 `state: stopped_at_gate`. 그래도 다음 단계로 가려면
  `--set protocol.require_pass=false`.

### 2.4 시간·자원 (RTX 5070 12 GB, 1024 env 실측)

- Step 1 한 반복 ≈ **22 s**(rollout 64 step × 1024 env = 65,536 전이 + PPO 갱신). 100 반복 ≈ 37 분, 3000 반복 상한이면 ≈ 18 시간.
- GPU 메모리 ≈ 10.4 GB / 12 GB, 시스템 RAM ≈ 4.3 GB(`kit.exe`).
- ⚠️ **학습 중엔 `view_phase1`·`teleop_real`·다른 Isaac 을 켜지 말 것** — GPU 메모리가 모자란다.
  시스템 RAM 이 빠듯하면(12-10 에 메모리 부족으로 백그라운드 작업이 정리된 적 있음) 브라우저 탭 등 큰 프로그램을 닫는다.
- VRAM 이 모자라면 `--num-envs 512`(반복당 전이 수가 절반이라 학습 곡선의 x 축 의미가 바뀐다 — 비교할 땐 같은 수로).

### 2.5 결과 폴더 (`--out`)

| 파일 | 내용 |
|---|---|
| `config.json` | 이번 실행에서 **실제로 쓴** 하이퍼파라미터 전부 |
| `log.jsonl` | 반복·검증마다 한 줄(JSON). 현황판이 읽는다 |
| `run_status.json` | `running` / `finished` / `stopped_at_gate` / `error` + 시작 시각·오류 메시지 |
| `low_<N>.pt`, `high_<N>.pt` | `checkpoint_every`(100) 반복마다 |
| `low_best.pt`, `high_best.pt` | 각각 같은 하위 검증 세트의 최고 스쿱당 보상과 Step 2·3 전체의 최고 작업 성적을 기록한 모델 |
| `step1.pt`, `step2.pt`, `step3_roundK.pt`, `final.pt` | 단계 끝. step2 부터는 Terrain Replay(Step 3 용 중간 지형)를 파일 안에 담는다 |
| `.trainer.lock` | 같은 폴더에 두 학습이 동시에 쓰지 못하게 하는 잠금 |

종료 코드: `0` 완료 · `3` 전환 기준 미달로 멈춤 · `1` 오류(`run_status.json` 의 `error` 에 메시지).

### 2.6 멈추기 · 이어 가기

- **멈추기**: 학습 콘솔에서 `Ctrl+C`. 마지막으로 저장된 `low_<N>.pt`(100 반복 단위)·`low_best.pt` 까지 남는다.
  `run_status.json` 은 `error`(KeyboardInterrupt)로 남는데 정상이다.
- **이어 가기**:
  ```
  # Step 1 도중 멈췄을 때 — 마지막 주기 체크포인트에서 Step 1 계속, 같은 폴더
  C:\isaacsim\python.bat learning\train_phase1.py --resume runs\phase1\lab2\low_400.pt --steps 123 --out runs\phase1\lab2
  # Step 1 이 끝난 뒤 상위부터
  C:\isaacsim\python.bat learning\train_phase1.py --resume runs\phase1\lab2\step1.pt --steps 23 --out runs\phase1\lab2
  # Step 2 가 끝난 뒤 교대만
  C:\isaacsim\python.bat learning\train_phase1.py --resume runs\phase1\lab2\step2.pt --steps 3 --out runs\phase1\lab2
  ```
  - 반복 수·검증 기록이 이어지고, `log.jsonl` 에 덧붙으니 현황판 그래프도 이어진다.
  - 설정은 **체크포인트에 저장된 값**이 기본이고 `--config`·`--set` 으로 덮어쓴다. 학습률을 `--set` 으로 주면 옵티마이저 복원 뒤 적용된다.
  - 이어 간 단계는 최대 반복 예산을 **다시 처음부터** 받는다(예: Step 1 을 400 에서 이으면 최대 400 + 3000).
  - `low_N`·`low_best`·`high_N`·`high_best` 엔 Terrain Replay 가 없다 — Step 3 를 이을 땐 `step2.pt`·`step3_roundK.pt` 를 쓴다(아니면 경고).
  - 최고 조합을 포함한 체크포인트는 새 출력 폴더에서도 같은 검증 조건이면 그 기록을 이어 간다. 이 정보가 없는 예전 상위 체크포인트는 재개한 모델부터 다시 평가한다.
- **처음부터 다시**: 새 `--out` 폴더를 쓴다(예전 폴더는 비교용으로 남겨 두거나 지운다).
- 같은 `--out` 으로 학습이 이미 돌고 있으면 두 번째 실행은 잠금 때문에 바로 거절된다(코드 1, 돌고 있는 학습은 영향 없음).

### 2.7 지금 돌고 있는지 확인

```
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'train_phase1' } | Select ProcessId, CommandLine
Get-Content runs\phase1\lab2\log.jsonl -Tail 3
```
`kit.exe … train_phase1.py` 가 있으면 돌고 있다. 강제로 끄려면 `Stop-Process -Id <PID>`(Ctrl+C 와 같은 결과).

---

## 3. 학습 현황판

```
python tools\phase1_dashboard.py                    # 기본: runs\phase1 아래 폴더들, 포트 8765
python tools\phase1_dashboard.py --root runs\phase1 --port 8766
```
→ 브라우저 **http://127.0.0.1:8765**. 위쪽 "학습 폴더" 에서 `lab2` 를 고른다. 3 초마다 새 줄을 읽는다.

- 학습과 **따로** 띄운다. 파일만 읽으므로 학습 중·학습 뒤 아무 때나 켜고 꺼도 학습에 영향이 없다.
- 이 컴퓨터에서만 열린다. 표준 파이썬(Anaconda)이면 되고 Isaac·torch 가 필요 없다.
- 끄기: 현황판 콘솔에서 `Ctrl+C`. 포트가 이미 쓰이면 `--port` 를 바꾼다(현황판을 두 개 띄울 필요 없다).
- 상태 타일: **학습 중**(10 분 넘게 새 기록이 없으면 "응답 없음" 경고) · 완료 · 전환 기준 미달로 멈춤 · 오류.

### 3.1 그래프 읽는 법 — 하위 (`stepX/low`, 반복마다)

| 항목 | 뜻 | 건강한 모습 |
|---|---|---|
| `ret` | 에피소드(스쿱 한 번) 평균 보상 | 오르다 평평해짐 |
| `exit_rate` | 정상 이탈(흙을 담고 h_clear 위로 빠져나옴) 비율 | → 0.9 이상 |
| `fail_rate` | 전복·밀림·들림 실패 비율 | 0 근처 |
| `fill` | 이탈 때 버킷 흙 / 평적 용량(1.47 L) | 0.8~1.1. **고봉 포함 최대 ≈ 1.14(건조) ~ 1.17(중간) ~ 1.22(축축)** — 그보다 크면 지표·흙 버그를 의심 |
| `kl` | 갱신 전후 정책 차이 | `desired_kl`(0.01) 근처. **0.1 넘게 튀면 위험**(12-10 pilot 은 110 으로 튀어 망가졌다) |
| `lr` | 적응 학습률 | 1e-5 ~ 1e-3 사이에서 움직임 |
| `entropy` | 행동 분포 넓이 | 천천히 줄어듦. 급락 = 너무 일찍 굳음, 계속 오름 = 학습 안 됨 |
| `loss_v` | Critic 오차 | 작게 유지 |
| `sec` | 반복 한 번 걸린 시간 | ≈ 22 s(1024 env). 크게 늘면 메모리·다른 프로세스 확인 |
| `goal_err_deg` | 흙에 처음 들어간 순간 \|지시 − 선회각\| 중앙값(°) — 그래프 "지시 추종" | 학습 값이 **10° 근처로 내려가야** 하위가 지시를 따른다. 20~30° 에 머물면 `w_entry` ↑. 검증 값은 지시가 늘 흙 쪽이라 참고만 |

검증(`stepX/low_val`, 50 반복마다): `success`(정상 이탈 성공률, 전환 기준) · `fill` · `dE`(스쿱 한 번에 줄인 지형 오차) ·
`time`(스쿱 시간 s) · `score`(스쿱당 평균 보상 — `low_best.pt` 기준·정체 판정) · `invalid`(수치 실패, 0 이어야 함).
여기까지는 흙 무게중심 방향 지시 몫(예전 검증과 같은 값). **지시 추종 시험**(12-11): 같은 지형·시작 자세에 흙 있는 방위의 무작위 지시
`val_follow_goals`(4) 개씩 — 검증 시드로 처음 한 번 뽑아 늘 같다, 남는 env 슬롯에서 같이 돌아 시간은 거의 그대로 —
`follow_slope`(진입 방위를 지시에 회귀한 기울기, 1 = 따름·0 = 무시 — 보기만, 전환 기준 아님(12-11 사용자). 그래프 "지시 추종 기울기", 기준선 `low_follow_slope` 0.8) ·
`follow_err_deg`(무작위 지시의 진입 오차 중앙값, "진입 방위 오차" 그래프의 "검증 무작위") · `follow_success` · `follow_fill` · `follow_n`.

### 3.2 그래프 읽는 법 — 상위 (`stepX/high`, 갱신마다)

| 항목 | 뜻 |
|---|---|
| `r` | 사이클(스쿱 + 배토) 평균 보상 |
| `dE` | 사이클당 줄인 지형 오차 |
| `stroke_l` | 지시 방향에서 한 번에 긁을 범위에 들어오는 유효 잔토 추정량(L) |
| `best_stroke_l` | 모든 후보 중 가장 큰 유효 잔토 추정량(L). 직전 무진전 방향은 가중치를 낮춰 계산 |
| `bulk_bonus` | 지시 방향에서 실제 제거와 출하가 확인돼 받은 대량 굴착 추가점 |
| `cycles`, `episodes` | 이번 갱신에 모은 사이클·끝난 지형 수 |
| `replay` | Terrain Replay 에 쌓인 중간 지형 수(Step 3 에서 하위가 섞어 씀) |

검증(`stepX/high_val`): `removal`(처음 오차 대비 제거율, Step 2 전환 기준 0.80) · `rmse`(작업 구역 목표면 오차, 완수
≤ 1 cm) · `prod`(생산성 L/min) · `scoops` · `over`(과굴착 부피) · `done_ok`(완수 비율) · `finished`(고정 세트가 끝까지 돌았나 — 1 이어야
전환 판정에 씀).

### 3.3 이상 신호와 대처

| 보이는 것 | 의심 | 해 볼 것 |
|---|---|---|
| `kl` 이 0.1 ↑ 로 튀고 `ret` 급락 | 학습률 과다 | `--set low_ppo.lr_max=5e-4` 또는 `desired_kl=0.005` |
| `exit_rate` 는 높은데 `fill` 이 낮음 | 빈 버킷으로 빨리 빠져나오는 쪽으로 수렴 | `reward_low.w_f` ↑ (예 2.0) |
| `goal_err_deg` 가 안 내려감 | 하위가 상위 지시를 무시 — Step 2 에서 상위가 배울 게 없다 | `reward_low.w_entry` ↑ (예 2.0), `low_task.goal_uniform_prob` ↑ |
| `exit_rate` 가 떨어지며 `goal_err_deg` 만 낮음 | 진입 벌점이 너무 세서 흙에 안 들어감 | `w_entry` ↓ 또는 `entry_tol_deg` ↑ |
| `fill` 은 높은데 지형이 안 줄어듦(`dE` 작음) | 같은 자리만 파거나 흙을 펴기만 함 | `reward_low.w_g` ↑, `error.norm=abs` |
| `exit_rate` 가 0.1 아래에서 안 오르고 `timeout` 이 대부분 · 행동이 ±1 끝에 붙음 | "공중에서 버티기" 함정 | `r_timeout` 확인(0 이면 켜기), `log_std_min` ↑. 정상 이탈률은 끝난 스쿱 수로 가중해 볼 것 — 한 반복 값은 스쿱이 몇 개뿐이라 출렁인다 |
| `fail_rate` 가 안 줄어듦 | 붐으로 차체를 들거나 밀어 실패 | `reward_low.w_p` ↑, `r_fail` ↑ |
| 정책이 흙 모델 허점을 이용(뷰어로 확인) | 흙 담기·저항 규칙 결함 | 학습을 멈추고 흙 모델을 고친 뒤 **처음부터**(12-10 옆으로 쓸기·찍어 누르기 사례) |
| `sec` 가 갑자기 커짐 | 다른 GPU 프로그램, 메모리 부족 | Isaac·뷰어 끄기 |
| 상태 "응답 없음" | 프로세스가 죽었거나 멈춤 | 2.7 로 확인 → 마지막 체크포인트에서 이어 가기 |

---

## 4. 하이퍼파라미터

**전부 `phase1_rl/config.py` 한 곳**(물리 상수 — 기계 기하·유압·흙 프리셋 — 는 `excavator_core/interface.py`).

### 4.1 바꾸는 세 가지 방법

```
# ① 실행 때 하나씩 (가장 흔함)
... --set low_ppo.learning_rate=1e-4 --set reward_low.w_f=2.0
# ② JSON 으로 여러 개 — my.json: {"low_ppo": {"learning_rate": 1e-4}, "reward_low": {"w_f": 2.0}}
... --config my.json
# ③ config.py 기본값 직접 수정 (모든 새 학습에 적용)
```
우선순위(낮음 → 높음): 기본값(또는 `--resume` 체크포인트 설정) → `--config` → `--set` → `--num-envs`·`--backend`.
실제 쓴 값은 결과 폴더 `config.json` 에 남는다 — 실험을 비교할 땐 이 파일을 본다.
값 형식: 숫자·`true`/`false`·`null`·`[0.1,0.2]`(튜플) — JSON 으로 읽고, 안 되면 문자열.

### 4.2 자주 만지는 것

**하위 보상 `reward_low`** (스쿱 한 번)

| 키 | 기본 | 뜻 |
|---|---|---|
| `w_g` | 0.10 | 지형 오차 E 감소(1 L·cm 당) — "목표면에 가깝게 파라" |
| `w_f` | 1.0 | 정상 이탈 시 채움 비율(가득 = 1) — "많이 담아 나와라" |
| `stroke_m` | 0.20 | 한 스쿱으로 긁는 길이 추정값(m). 폭은 모델의 실제 버킷 폭을 쓴다 |
| `finish_layer_m` | 0.01 | 설계면 위에서 마무리 평탄화 대상으로 남길 두께(m) |
| `bulk_fraction` | 0.50 | 유효 잔토가 평적 용량의 이 비율 이상이면 채움을 최대로 반영 |
| `w_d` | 0.0 | 매 step 지시 방향(θ_goal)과의 각² — 12-10 부터 끔(아래 진입 벌점으로 바꿈, 예전 0.002) |
| `w_entry` | 1.0 | **흙에 처음 들어가는 순간 한 번** 지시와 어긋난 만큼 벌점 — 하위가 상위 지시를 따르게 |
| `entry_tol_deg` | 10 | 이 각 안으로 들어가면 벌점 0 |
| `entry_scale_deg` | 20 | 허용 + 이 각(= 30°) 어긋나면 벌점 = `w_entry`(가득 채움 보상과 같은 크기) |
| `entry_cap` | 1.0 | 벌점 상한 = `w_entry` × 이 값. 상한이 없으면 학습 초기에 "흙에 안 들어가기" 로 굳는다(12-10 lab3) |
| `entry_warmup_iters` / `entry_ramp_iters` | 100 / 100 | 커리큘럼: 처음 100 반복은 진입 벌점 0(파는 법부터), 다음 100 반복 동안 0 → 1. 현황판 로그 `entry_w`. 검증 점수는 늘 벌점을 다 켠 값이고, 다 켜지기 전엔 Step 1 → 2 로 안 넘어간다 |
| `w_p` | 0.5 | 차체 피치²·롤²·밀림 속도² — "차체를 흔들지 마라" |
| `w_t` | 0.02 | 시간 벌점(× Δt) — "빨리" |
| `w_s` | 0.002 | 행동 변화² — "부드럽게" |
| `r_fail` | 2.0 | 전복·밀림 실패 벌점 |
| `goal_gate` / `goal_gate_zero_deg` | true / 30 | 파는 보상(채움·지형 개선 +ΔE)에 지시 묶음 gate 를 곱한다: 이 스쿱 흙 진입 순간 방위 오차 10° 안 = 1, 30° = 0(선형), 진입 전엔 지금 오차. 커리큘럼 `entry_w` 만큼만 걸고 검증은 다 건다. 없으면 지시를 무시하고 흙으로 가는 게 이득이다(12-11 lab4 반사실 기울기 0.06). ⚠️ 이 필드가 없는 체크포인트(lab4 등)를 `--resume` 하면 꺼진 채 읽힌다 → `--set reward_low.goal_gate=true` |
| `r_timeout` | 1.0 | 스쿱 시간 초과(15 s) 벌점. > 0 이면 시간 초과 = 종료(bootstrap 안 함). 0 이면 공중에서 버티기가 스쿱당 −0.3 뿐이라 "흙에 안 들어가기" 로 굳기 쉽다(12-10, 4 번 중 3 번). `r_fail` 보다 작게 둘 것(같거나 크면 일부러 넘어지는 게 낫다) |
| `mode` | `common` | `fill_time` = 비교용 작업별 보상(상위 `reward_high.mode` 와 함께 바꾼다) |

**상위 보상 `reward_high`**은 사이클당 `w_e` 0.10(오차 감소) · `w_c` 0.01(사이클 시간 s 벌점) · `r_done` 5.0(완수 보너스) · `r_fail` 2.0 · `w_bulk` 1.0(유효 출하 추가점 상한)을 쓴다.

기본 공통 보상(`common`, `squared`)에서는 스쿱 직전에 선회축에서 30~90 cm 범위를 조사한다. 하위는 지시 방향에서 버킷 폭 × 20 cm 구간을 옮겨 가며 설계면보다 1 cm 넘게 쌓인 부분의 최대 부피를 구한다. 이 값이 작으면 채움 비중이 줄고 평탄화 비중이 커진다.

상위는 ±60°를 1° 간격으로 비교한다. 다른 방향에 큰 더미가 남은 동안에는 얇은 곳을 조금 다듬어서 받는 양의 평탄화 추가점을 줄인다. 지시 구역과 전체 지형이 함께 개선된 경우에만 실제 출하량과 두 영역의 제거량으로 대량 굴착 추가점을 제한한다. 새 과굴착분과 이전 스쿱의 잔량은 출하 실적에서 뺀다. 연속 무진전 동안 직전 지시 주변의 후보 가중치를 매번 절반으로 줄이고, 진전이나 새 지형에서 초기화한다.

**지형 오차 `error`**: `w_under` 1.0(덜 판 흙) · `w_over` **4.0**(과굴착, 반드시 w_under 보다 커야 함) ·
`norm` `squared`(명세서) | `abs`(흙을 펴기만 해서 E 를 줄이는 해킹이 보이면).

**PPO `low_ppo` / `high_ppo`**

| 키 | 하위 기본 | 상위 기본 | 뜻 |
|---|---|---|---|
| `rollout_steps` | 64 | — | env 당 이만큼 모으고 갱신(하위) |
| `transitions_per_update` | — | 4096 | 사이클 이만큼 모이면 갱신(상위) |
| `learning_rate` | 3e-4 | 3e-4 | 시작 학습률 |
| `lr_schedule` | adaptive | adaptive | KL 에 맞춰 자동 조절(`fixed` = 고정) |
| `desired_kl` | 0.01 | 0.01 | 적응 학습률이 맞추는 KL |
| `lr_min` / `lr_max` | 1e-5 / 1e-3 | 같음 | 적응 학습률 범위(상한 1e-3 은 12-10 pilot 붕괴 뒤 사용자 결정) |
| `num_epochs` / `num_minibatches` | 5 / 8 | 5 / 4 | 갱신당 반복·미니배치 |
| `global_microbatch` | 2048 | — | 전체 맵 사용 시 한 번에 역전파할 표본 수. 미니배치 내 기울기를 누적하고 Adam·학습률은 한 번 갱신. 0이면 분할 해제 |
| `gamma` / `gae_lambda` | 0.99 / 0.95 | 0.95 / 0.95 | 할인율 / GAE |
| `clip_param` | 0.2 | 0.2 | PPO 클립 |
| `entropy_coef` | 0.005 | 0.002 | 탐색 장려 |
| `max_grad_norm` | 1.0 | 1.0 | 기울기 자르기 |

**학습 절차 `protocol`**: `step1_max_iters` 3000 · `step2_max_iters` 300 · `step3_rounds` 3 · `step3_low_iters` 500 · `step3_high_iters` 100 ·
`validate_every` 50 · `checkpoint_every` 100 · `low_success_rate` 0.90 · `low_follow_slope` 0.8(현황판 기준선만, 전환에 안 씀) · `val_follow_goals` 4 · `high_removal_target` 0.80 · `plateau_rel` 0.02 · `plateau_window` 3 ·
`replay_mix` 0.6(Step 3 하위가 Replay 지형을 쓰는 비율) · `require_pass` true.

### 4.3 가끔 만지는 것

**하위 과제 `low_task`**: `scoop_timeout_s` 15 · `clear_height_m` 0.03(정상 이탈 높이) · `tilt_limit_deg` 15 · `slide_limit_m` 0.02 ·
`lift_limit_m` 0.06 · `goal_sigma_deg` 15 · `goal_max_deg` 60 · `imu_noise_deg` 0(실기 IMU 잡음 `[TODO]`) ·
`goal_uniform_prob` 0.3(Step 1 지시의 30 % 를 흙과 무관하게 ±60° 에서 고르게) · `goal_soil_only` true(학습 지시를 흙 있는 방위에서만 —
지시 ±`goal_soil_half_deg` 10° 부채꼴 안 흙 ≥ `goal_soil_min_l` 0.15 L. 예전엔 학습 지시의 ≈ 10 % 가 빈 땅) · `obs_abs_swing` false(하위가 절대 선회각을 안 본다 —
켜면 관측이 15 개가 되어 지금 체크포인트와 안 맞는다).

**상위 과제 `high_task`**: `max_scoops` 25 · `stall_scoops` 3(연속 무진전 스쿱이면 종료) · `done_rmse_m` 0.01(완수 RMSE) ·
`done_outside_m3` 0.15e-3.

**지형 랜덤화 `terrain`**: 더미 개수 `n_mounds` (1, 3) · 높이 `mound_height_m` (0.03, 0.16) · 경사 `mound_slope_deg` (18, 34) ·
거리 `mound_r_m` (0.40, 0.75) · 흙 최소 거리 `soil_clear_r_m` 0.35(선회축에서 이 안쪽 흙은 걷어낸다 — 12-11 전엔 궤도 옆 0.18 m 까지) ·
목표면 `design_noise_m` (0, 0.03) · `design_smooth_m` 0.30(매끄러운 무작위 면 — 30 cm 간격 굵은 격자 bicubic, 지형마다 진폭·기준 높이를
범위 안에서. 흙 표면 위로는 안 둠 — 맨땅은 0. 12-11 전엔 늘 z 0 → 깎을 흙 중앙 12.2 → 7.5 L) · 방위 ±`mound_az_deg` 40 · 박층 확률 `thin_layer_prob` 0.25 · 기본 원뿔 확률 `nominal_prob` 0.10 ·
흙 `soil_materials` (dry, default, moist) 보간 + `soil_jitter` ±15 % · 트럭 방위 `dump_az_abs_deg` (60, 180) · 검증 세트 32 개(시드 12345).

**신경망 `low_net` / `high_net`**: CNN (32, 64, 64) → 지형 요약 64 · Actor MLP (256, 256, 128) · Critic MLP (512, 256, 128) · ELU ·
`squash_mean` true(행동 평균 tanh) · `init_log_std` −0.5(상위 −0.7) · `log_std_min` −1.5(행동 표준편차 하한 0.22 — 엔트로피가 일찍 무너져 행동이 ±1 끝에 붙는 걸 막는다, 평가는 평균 행동이라 무관) · `critic_privileged` true(Critic 에만 흙 물성·흙 반력·적재량·밀림).

하위는 전방 4×32×32와 전체 2×64×64를 별도 CNN으로 처리한다. 전체 맵은 현재 높이와 설계 높이 두 채널이고 캐빈 정면이 위, 캐빈 왼쪽이 왼쪽이다. `low_task.global_obs_n=0`으로 새 학습에서 전방 맵만 사용하는 비교 실험도 가능하다.

기존 전방 맵 전용 체크포인트는 평가와 `--resume` 때 자동 변환한다. 이전 가중치와 Adam 상태를 유지하고 전체 맵 특징에 연결되는 가중치를 0으로 시작한다. 새 입력이 행동에 영향을 주려면 하위를 학습하는 Step 1 또는 Step 3이 필요하다. Step 2에서는 하위가 고정된다. 관측·보상이 바뀐 이전 모델의 점수와 최고 기록은 재개 후 다시 측정한다. 예전 ΔH 한 장 체크포인트의 첫 합성곱 변환도 유지된다.

**시뮬 `sim`**: `physics_dt` 0.01(100 Hz) · `decimation` 5(정책 20 Hz) · `soil_relax_iters` 2 · `soil_relax_window` 24 · `seed` 0.
⚠️ 흙 관련 값(`soil_*`, `relax_*`)은 텔레옵 흙과 맞춰 둔 것이다(`test_terrain_bucket_sweep_matches_core_soil`) — 바꾸면 그 테스트를 다시 돌린다.

**배토 `dump`**(규칙, 학습 대상 아님): `clearance_m` 0.10(버킷–밑 땅 간격) · `carry_pitch_rad` 2.9 · `open_pitch_rad` 0.75 · `open_hold_s` 1.2 ·
`min_fill` 0.10(하위가 끝났을 때 채움이 이보다 적으면 배토하지 않고 그 자리에서 사이클을 끝내 상위가 바로 다음 지시 — 12-11. 0 = 늘 배토).
IK 운반 중에는 굴착 종료 시 담긴 흙의 양을 고정하고 그 무게는 계속 반영한다. 적재함 위에서 버킷 입구 네 모서리가 안쪽에 들어오고
버킷이 펴기 목표각에 도달하면 흙이 물리적으로 쏟아진다. 하위 정책의 굴착 중이나 수동 조작에서는 원래의 흘림 모델을 쓴다.
Step 1·3(low 모드)은 `low_task.empty_exit_continue` true 면 빈 버킷 정상 이탈 뒤 지형·자세를 그대로 두고 새 지시로 다음 스쿱(같은 시작 상태를 배우게).

### 4.4 실험 비교 요령

- 한 번에 **한 가지만** 바꾸고, `--out` 이름에 그 값을 넣는다(예: `runs\phase1\wf2`, `runs\phase1\lr1e-4`).
- 같은 `num_envs`·`seed` 로 비교한다. 다른 시드로 2~3 번 돌려야 차이가 우연인지 안다(`--set sim.seed=1`).
- 판정은 곡선 모양이 아니라 **검증 숫자**(`low_val.success`·`score`, `high_val.removal`·`rmse`·`prod`)와 평가 스크립트 결과로.
- 짧게 먼저: `--set protocol.step1_max_iters=200` 으로 30~40 분 돌려 방향을 보고 본 학습을 건다.
- 흙 모델 등 **물리를 바꾸면 예전 체크포인트는 다시 학습**한다(12-10 사례: 흙 담기 규칙을 고쳐 `lab/step1.pt` 폐기).

---

## 5. 결과 보기

### 5.1 눈으로 — `view_phase1.py` (학습을 끈 뒤)

```
C:\isaacsim\python.bat learning\view_phase1.py --ckpt runs\phase1\lab2\low_best.pt
... --case 3            # 지형 번호
... --speed 0.5         # 느리게
... --policy learned    # 상위도 학습한 체크포인트(step2·step3·final). step1·low_* 는 기본이 '학습 하위 + 규칙 상위'
... --site cut_nominal | trench    # cut_nominal은 학습용 기본 더미 형상에 목표면 z=0, 기본 트럭 방위 왼쪽 45°
... --mound-height 0.03 0.16 --thin-prob 0.25   # 학습·평가와 같은 더미 (보기 기본은 0.12 0.16 · 박층 없음)
... --no-monitor        # 작업 모니터 끄기
```
CPU 로 env 하나를 실시간(HUD 의 `now x…` ≈ 1.0)으로 돌린다. 창을 닫으면 끝. 흙 허점(이상하게 담기는 동작)은 주로 여기서 찾는다.
뷰포트 왼쪽 **작업 모니터**는 `teleop_real --site` 와 같은 머신 가이던스 창(라이트바 · 날끝 지나는 옆모습 · 평면도, 12-11)이다 —
목표면은 학습 지형의 목표면(절토 = 매끄러운 무작위 면), 연결은 `phase1_rl/guidance_bridge.py`.
**보기 기본 더미는 학습 범위 위쪽 끝**(`--mound-height` 0.12 0.16, 박층 지형 없음 — 12-11 사용자 "흙더미가 너무 낮다"):
꼭대기 중앙 10.4 → 13.3 cm, 흙 중앙 ≈ 2 배. 그래서 같은 `--case` 라도 `eval_phase1 --site cut` 의 지형과 다르다(같게 하려면 위 줄).
⚠️ 꼭대기는 **14.4 cm 를 못 넘는다** — 흙 띠(선회축 0.35 ~ 도달 0.85 m) 양쪽을 30° 로 깎아 (0.85 − 0.35)/2 × tan 30° = 0.144 m.
학습 지형도 같다(`mound_height_m` 위끝 0.16 은 사실상 0.144).

### 5.2 숫자로 — `eval_phase1.py`

```
C:\isaacsim\python.bat learning\eval_phase1.py --ckpt runs\phase1\lab2\final.pt --site cut --num-envs 64
... --policy rule                    # 규칙 기반 상·하위 (기준선)
... --policy learned_low_rule_high   # 상위의 기여 분리
... --site trench                    # 터파기 제로샷 시험
```
결과는 `--out`(기본 `runs\phase1\eval`)의 `eval_<site>_<policy>.json`. 학습한 정책과 `--policy rule` 을 같은 지형으로 비교한다.

---

## 6. 자주 겪는 문제

| 증상 | 원인 · 해결 |
|---|---|
| `No mapping for the Unicode character` / Warp 컴파일 실패 | 한글 사용자 경로. `--tmp C:/isaac_tmp`(기본값)를 지우지 말 것 |
| 출력을 파일로 돌리면 `UnicodeEncodeError (cp949)` | `$env:PYTHONIOENCODING="utf-8"; $env:PYTHONUTF8="1"` 후 실행 |
| `OMP: Error #15` | 시스템 파이썬에서 torch 를 numpy 보다 먼저 올림 — 새 스크립트는 `phase1_rl` 을 먼저 import |
| 두 번째 학습이 바로 끝남(코드 1) | 같은 `--out` 이 잠겨 있다 — 다른 폴더를 쓰거나 앞 학습을 끈다 |
| `--gui` 인데 창이 안 뜸 | Isaac Lab 3.0 은 `visualizer=["kit"]` 가 필요 — 스크립트가 이미 처리. 그래도 안 되면 로그 확인 |
| CUDA out of memory | 뷰어·텔레옵 등 다른 Isaac 을 끄거나 `--num-envs 512` |
| 현황판에 폴더가 안 보임 | `log.jsonl` 이나 `run_status.json` 이 생겨야 보인다(시작 후 수십 초). `--root` 확인 |
| 현황판이 "응답 없음" | 학습 프로세스가 죽었는지 2.7 로 확인, `run_status.json` 의 `error` 확인 |
