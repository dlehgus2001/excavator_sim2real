# 1차 연구 — 절토 2 계층 RL (`phase1_rl/`)

명세서: `Phase1_IsaacLab_RL_Spec.md`. 실기 모형(Fumotec PC-490 1:14.5) + 높이맵 흙(`excavator_core/soil_height.py` 의 경험식) +
덤프트럭 상자 + 머신 가이던스 목표면(절토 z 0 / 터파기 −0.12 m)을 그대로 쓴다.

**학습·평가 = 절토(cut)뿐.** 터파기(trench)는 학습한 정책이 목표면만 바꿔 돌아가나 보는 시험용이다(사용자 12-09).
다른 맵(brick·MPM·실측 soilbox)은 쓰지 않는다.

## 파일

| 파일 | 내용 | 고칠 때 |
|---|---|---|
| `phase1_rl/config.py` | **하이퍼파라미터 전부** (보상 가중치·PPO·신경망·지형 랜덤화·배토·단계 전환) | 기본값 수정 / `--set sec.key=값` / `--config x.json` |
| `phase1_rl/ppo.py` | **RL 알고리즘** (PPO, RolloutBuffer, 비동기 HighBuffer) | 알고리즘 교체는 이 파일만 |
| `phase1_rl/networks.py` | CNN + MLP 단일 결합망, 비대칭 Actor–Critic | 구조 노브는 config.NetCfg |
| `phase1_rl/task.py` | MDP: 관측·보상·종료·사이클 상태 기계·규칙 배토 | |
| `phase1_rl/terrain.py` | 높이맵 흙 env 배치(torch, GPU): 절토 랜덤 생성·터파기·E·깎기/담기/밀기/쏟기·안식각·덤프트럭 | |
| `phase1_rl/valves.py` | 행동 → 관절 목표: core 실측 유압 모델(지연·1차 지연·데드존·방향별 이득) + 압력-유량 정지·앞섬·쿠션·릴리프, DR | |
| `phase1_rl/geometry.py` | 실기 FK/IK·질량중심·관절 토크 (torch) | |
| `phase1_rl/machine.py` | 몸체 백엔드 인터페이스 + `torch` 근사 백엔드 | |
| `sim_isaac/phase1_isaaclab_backend.py` | **Isaac Lab PhysX 백엔드** (실기 URDF, free base on pad, 흙 힘을 버킷에) | |
| `phase1_rl/trainer.py` | 3 단계 절차·검증 세트·Terrain Replay Buffer·전환 기준·체크포인트 | |
| `phase1_rl/evaluate.py`, `baselines.py` | 평가 지표, 규칙 기반 상·하위 | |
| `learning/train_phase1.py`, `eval_phase1.py` | 실행 | |
| `learning/view_phase1.py` + `sim_isaac/phase1_view_scene.py` | **Isaac GUI 로 정책 보기** (env 하나, 학습과 같은 PhysX, 흙·트럭·버킷 흙 메시) | 그림만 — 흙은 계속 torch 배열 |
| `tools/phase1_dashboard.py` + `.html` | 학습 현황판 (실시간 그래프, 표준 라이브러리만) | `log.jsonl`·`run_status.json`·`config.json` 을 읽기만 |
| `tests/test_phase1_rl.py` | Isaac 없이 16 개 (torch 없으면 skip) | |
| `phase1_rl/grid_soil.py` + `tests/test_phase1_grid.py` | soil_grid 흙 어댑터 (12-13) — 시험 8 개, 그중 3 개는 warp 필요(Isaac python) | 흙 수식은 `soil_grid/` (main-2, 안 고친다) |

## 실행

학습을 돌리고 관리하는 절차(멈추기·이어 가기·현황판 읽는 법·하이퍼파라미터 표)는 **`docs/phase1_training_guide.md`**.

```
# 학습 (Isaac Lab PhysX — 명세서 백엔드, --backend 생략 시 기본)
C:\isaacsim\python.bat learning\train_phase1.py --num-envs 1024 --out runs\phase1\lab
# 학습 현황판 (따로 띄우고 브라우저 http://127.0.0.1:8765 — runs\phase1 아래 학습 폴더를 고른다, 3 초마다 갱신)
python tools\phase1_dashboard.py
# 학습 (torch 근사 — Isaac 없이 디버깅)
python learning\train_phase1.py --backend torch --out runs\phase1\torch
# 단계만 / 이어서 / 덮어쓰기
... --steps 1        ... --steps 3 --resume runs\phase1\lab\step2.pt        ... --set reward_low.w_f=2
# 비교용 작업별 보상 RL (명세서 6) — 두 계층 함께
... --set reward_low.mode=fill_time --set reward_high.mode=fill_time
# 평가 (절토) · 규칙 기준선 · 터파기 시험
C:\isaacsim\python.bat learning\eval_phase1.py --ckpt runs\phase1\lab\final.pt --site cut
... --policy rule      ... --policy learned_low_rule_high      ... --site trench
# 정책 보기 (Isaac GUI, 실시간) — 학습 중엔 돌리지 말 것 (GPU 메모리)
C:\isaacsim\python.bat learning\view_phase1.py --ckpt runs\phase1\lab\step1.pt
... --case 3          ... --speed 0.5          ... --policy learned (상위도 학습한 체크포인트)
```
**정책 보기(12-10)**: 학습 백엔드는 흙(torch 높이맵)·트럭을 PhysX 물체로 만들지 않아 GUI 를 켜도 굴착기만 보였다 →
`view_phase1.py` 가 env 하나를 만들어 그 배열을 메시로 그린다(흐트러진 흙 밝게, 목표면 5 mm 넘게 판 칸 파랗게, 트럭 안 흙은
부피만큼 평평한 층, 버킷 흙 = 텔레옵 `BucketLoadVisual`, 유압 실린더 그림). 상위를 학습 안 한 체크포인트(step1·low_*)는 기본
`learned_low_rule_high`. 지형 번호 k = `eval_phase1 --site cut` 의 env k 와 같은 지형(시드 seed + k), 끝나면 다음 번호.
⚠️ **Isaac Lab 3.0 은 `visualizer=["kit"]` 를 줘야 창이 열린다** — `headless=False` 만으론 로그(info)만 남기고 조용히 헤드리스로
돈다(KitLauncher). `train/eval --gui` 도 그래서 창이 안 열렸다 → 셋 다 고침. 점검(`--seconds 40 --speed 2 --shot`, step1.pt, 절토 #0):
스쿱 3 번 정상 이탈(채움 1.20 · 1.20 · 1.08), 버킷이 더미 자리를 파고 과굴착 칸이 파랗게, 트럭에 쏟는 것을 캡처로 확인.
`--backend isaaclab` 은 TEMP·Warp 커널 캐시를 영문 경로(`--tmp C:/isaac_tmp`)로 돌린다(사용자 이름이 한글이라 URDF importer·
Warp 가 실패, URDF 변환 폴더는 프로세스마다 따로). 결과: `--out` 에 `config.json`(실제 쓴 값), `log.jsonl`,
`step1/2/3_roundK/final/low_best/high_best.pt` — 단계 체크포인트(step2·step3_roundK·final)는 Terrain Replay 를 **파일 안에** 담는다
(format 4, 옆 파일 없음 → 짝이 어긋날 수 없다). 저장은 임시 파일 `.<tag>.<12 hex>.pt.tmp` 후 원자적 교체라 끊겨도 예전 체크포인트가
온전하고, 강제 종료 잔여 임시 파일은 다음 Trainer 가 지운다. 같은 폴더에서 재개할 때는 `high_best.pt`에 담긴 `best_id`가 일치하면 그 최고 기록도 비교한다. 예전 형식(format ≤ 3, 옆 Replay
파일)은 읽기만 하고 id·항목 수·추가 횟수가 어긋나면 멈춘다. 체크포인트는 CPU 로 읽는다 — 망·옵티마이저는 학습 장치로 옮겨지고
Replay 는 스냅샷 규약대로 CPU 에 남는다(GPU 로 읽으면 예전 지형만 cuda 라 새 지형과 섞어 뽑을 때 장치가 어긋났다). 재개 CLI 는 설정을 읽은
dict 를 그대로 넘겨 한 번만 읽고, 평가 CLI 는 mmap 으로 읽어 설정·actor 만 남긴다(Replay 본문은 메모리에 안 올린다 — mmap 은 ZIP 저장만이라 예전 비-ZIP 저장은 일반 로드).
`Trainer.load(ck=…)` 로 미리 읽은 dict 를 넘겨도 Replay 는 CPU 로 옮긴다.
출력 폴더는 `.trainer.lock`(`phase1_rl/dirlock.py`, 표준 라이브러리만)으로 잠가 두 학습이 같은 `--out` 에 동시에 쓰지 못한다 — CLI 는
numpy·설정·체크포인트보다 먼저 잠그고 상태 파일을 쓰므로, 거절된 실행은 돌고 있는 학습의 `run_status.json` 을 건드리지 않고(stderr·코드 1)
그 뒤의 오류는 전부 error 로 남는다.
low/high_best·_N 엔 Replay 가 없어 재개하면 경고. `run_status.json`(이번 실행 id·상태
running / finished / stopped_at_gate / error · completed · converged — Step 3 를 안 돌렸으면(게이트에서 멈춘 경우 포함) converged = null. 설정·체크포인트를
읽기 전에 running 으로 쓰므로 그 단계의 오류도 error 로 남는다).
설정 우선순위(낮음 → 높음): 기본값(새 학습은 백엔드 isaaclab) 또는 `--resume` 체크포인트 설정 → `--config` JSON → `--set` →
`--num-envs`·`--backend`. 재개 때 명시한 학습률(`--set`·JSON)은 옵티마이저 복원 뒤 적용. 상위 Critic 정답이 11 개였던 체크포인트(12-09 ~ 12-10)는 상위를
학습한 적이 없으면(step1·low_*) 상위 망만 새로 만들어 이어 가고, 상위를 학습했으면 재개는 안 되고 평가(actor 만 읽음)만 된다.
본 학습 `runs/phase1/lab`(12-10): Step 1 300 회에서 전환(검증 성공 100 % · 채움 1.16 · 점수 2.90), Step 2 6 갱신에서 사용자 중단 →
Step 2 기록 삭제, `--resume runs/phase1/lab/step1.pt --steps 23` 으로 상위부터 다시.
⚠️ **이 step1.pt 는 흙 담기 허점으로 학습됐다(12-10)** — 보기(`view_phase1`)에서 사용자가 "흙 안에서 좌우로 움직이면 버킷 안으로
흙이 들어온다"를 찾았다. 옛 규칙은 입이 움직임 쪽을 조금만 봐도(cos > 0.1) 버킷 옆모습 전체가 깎은 흙을 다 담았고, 정책이 담은
흙의 80 % 가 옆 성분 50 % 넘는 쓸기에서 들어왔다. 고친 뒤(버킷 = 입만 열린 고체, core·terrain 같이) 같은 정책은 15 s 에 env 당
8.65 → 1.23 L 만 담는다 → **Step 1 부터 다시 학습**한다. 선회 반력은 원래 있었다: 흙 토크가 선회 정지 토크(15.9 N·m)를 넘는
step 은 다음 step 선회 속도 0, 흙 속 선회 평균 0.48 rad/s(공중 1.06) — 얕게 닿은 step(토크 < 0.3 × 정지)이 흙 속 선회의 42 %.
**학습 흙을 텔레옵 흙에 맞춤(12-10, 사용자)**: 같은 버킷 움직임(4 cm 묻고 0.6 s)에서 옆 저항이 core 보다 23~38 % 컸다 — ① 옆판 폭을
버킷 링크 x 길이 고정값(0.182 m)으로 썼다(core = 지금 옆모습의 수평 길이, 그 자세 0.144 m) → 지금 수평 길이로 ② 안식각 완화가
제어 step 당 2 회 = 텔레옵(물리 step 당 4 회)의 1/10 이라 밀린 흙이 높게 서 깊이가 7 vs 5 cm → `sim.soil_relax_iters` 2 회를
흙 step(물리 step)마다(버킷 둘레 `soil_relax_window` 24 칸), 제어 step 끝 `relax_iters` 0. 결과 core / 학습: 입으로 끌기 20 / 20 N ·
0.57 / 0.55 L, 거의 옆 164 / 159 N, 옆 192 / 206 N (`test_terrain_bucket_sweep_matches_core_soil`, 15 % 안). 4 회는 결과가 같고 더
느려 2 회. 비용: torch 1024 env 제어 step 194 → 245 ms(+26 %). 예전 체크포인트를 읽으면 `relax_iters` 2 가 그대로 더해진다.
**보기는 cpu 기본(`view_phase1 --device cpu`)**: env 1 개를 GPU 로 돌리면 제어 step(50 ms)에 206 ms 가 걸려 실시간 0.24 배였다
(작은 커널 실행 지연). cpu 29 ms. HUD 끝에 실측 배율(`now x…`). 그래도 GUI 에선 ×0.30 이었다(제어 step 정책+물리+흙 82~113 ·
흙 메시 40 · 렌더 25 ms) → 완화를 한 번 덧댄 조각으로(25 → 10 ms, 결과 같음 `test_relax_fields_fast_matches_reference`), torch 스레드 1 +
`inference_mode`(−27 %), 뒤처지면 그리기 건너뛰기(최소 4 step 에 한 번)·흙 메시 0.2 s 마다 → 34~43 · 7 · 4~6 ms, 실측 ×0.96~1.0.
**찍어 누르기로는 안 담긴다(12-10 사용자 선택 B)**: 학습 정책이 담은 흙의 45 % 가 날끝을 40° 숙여 아래로 누르는 동작이었다 → 입으로 드는 양에서
속도의 아래 성분을 뺀다(core·terrain 같이). → 사용자 텔레옵 시험(붐 내려 버킷 말기 5 회: 0.23~1.14 L)에서 말기가 덜 찼다 — 말기 처음 날끝이
아래·안쪽으로 깎는 몫까지 빼고, 입 가운데 한 점 속도로 재서 빠른 날끝 쪽을 덜 셌다 → 입 선 5 점마다 따로, 아래 성분은 **핀 속도에서만** 뺀다
(순수 말기 10 cm 깊이 1.34 L, 키 스크립트 1.29 ~ 1.71 L). 같은 정책 15 s 담은 흙 21.7 → 9.4 L(날끝 앞섬 비율까지), 키 스크립트 채움 1.19 ~ 1.49 L 그대로.
**선회 관절 2π 되감기(12-10, 사용자 — 보기에서 `setDriveTarget() only supports target angle in range [-2Pi, 2Pi]`)**: 실기 URDF 의
`cab_joint` 는 `continuous` 라 importer 가 한계 없는 관절로 만들고, PhysX 는 ① 위치를 ±360° 에서 되감고 ② 구동 목표는 [−2π, 2π] 만 받으며
(CPU 는 오류, GPU 학습은 조용히) ③ 백엔드가 쓰던 ±10 바퀴 한계도 `setDofLimits … not initially configured with limits` 로 거절됐다.
밸브 목표는 누적각이라 360° 를 넘는 순간 목표–실측이 평균 635° 벌어져 상부가 한 바퀴 넘게 돌았다(low_best, 규칙 상위 hrl 120 s ·
320 env 중 40). Step 1 은 스쿱마다 선회각을 리셋해 최대 358° 로 거의 안 걸렸고 Step 2·3(사이클 최대 25 번 연속)에서 자주 걸린다.
→ `phase1_isaaclab_backend.limit_cab_joint` 가 **변환용 복사본 URDF 만** revolute ±`I.CAB_TURNS` 바퀴로 바꾼다(원본은 Jetson·ROS·teleop 공용 그대로,
`test_isaaclab_cab_joint_gets_finite_multi_turn_limits`). 점검(GPU·CPU 각각, 목표 0 → +2.5 → −1.5 바퀴 1 rad/s): 실측 1027 ~ −573°, 추종 오차 최대 1.14°,
오류·경고 0.
같은 진단의 반사실 시험: 같은 지형·시작 자세에서 θ_goal 을 흙 중심 ± 40° 로 바꿔도 진입 방위는 −2.2 ~ +1.0° — 기울기 0.04(지시 무시).
학습 지형의 더미가 늘 정면 ±40° 안이고 하위가 절대 선회각을 관측해 "정면으로 돌다 흙이 보이면 멈춤" 으로 충분했다. Step 1 조건의 공중
선회는 낭비가 적다(진입 전 선회 중앙 62.6° = 출발–진입 직선 62.1°, 뒤집기 0 회, 낭비 90 % 지점 14°).
**지시 추종으로 바꿈(12-10 사용자, Step 1 부터 다시)**: ① 하위 actor 관측에서 절대 선회각을 뺐다(`low_task.obs_abs_swing` false, vec 15 → 14 —
방향은 Δθ_goal = wrap(θ_goal − q) ∈ (−π, π] 로만: 부호 = 도는 방향, 크기 = 짧은 쪽 남은 각. 선회 각속도는 남김) ② Step 1 목표의 30 %
(`low_task.goal_uniform_prob`)를 ±60° 고르게 ③ 매 step `w_d`(0.002 → 0) 대신 **흙에 처음 들어가는 순간 한 번** `w_entry` × (max(0, |Δθ| − 10°)/20°)²
(30° 어긋나면 1.0 = 가득 채움 보상과 같은 크기, 지금보다 ≈ 25 배). 학습·검증 로그 `goal_err_deg`(진입 순간 |Δθ| 중앙값), 현황판 "지시 추종" 그래프.
검증 목표는 그대로 흙 무게중심이라 검증 `goal_err_deg` 는 추종 시험이 아니다 — 추종은 학습 값(목표 30 % 가 흙과 무관)과 반사실 시험으로 본다.
예전 체크포인트는 `Phase1Cfg.from_checkpoint` 가 예전 설정(절대 선회각 관측·흙 방향 목표·`w_entry` 0)으로 읽어 보기·평가가 그대로 된다.
Isaac Lab 스모크(64 env, 2 반복 + 검증) 통과.
⚠️ **첫 학습 `lab3`(1024 env)이 굳었다**: 54 반복 동안 정상 이탈 ≈ 0 · 채움 0 · 스쿱 거의 전부 15 s 시간 초과인데 엔트로피는 3.7 → −0.2
(lab2 는 같은 때 이탈 0.6). 상한 없는 진입 벌점이 학습 초기 아무 데나 박은 진입에 −6 ~ −10(보상 상한)을 줘 "흙에 안 들어가고 버티기" 가 나았다.
→ 벌점 상한 `entry_cap` 1.0(= w_entry) + 커리큘럼(`entry_warmup_iters` 100 반복 동안 0, `entry_ramp_iters` 100 반복 동안 0 → 1, `Trainer` 가 반복마다
`env.entry_weight` 를 건다, 로그 `entry_w`). 검증은 늘 1(점수·`low_best`·정체 판정 = 최종 목표), 다 켜지기 전엔 Step 1 → 2 전환 안 함
(`test_entry_penalty_capped_and_ramped_in`).
⚠️ **진입 벌점은 원인이 아니었다(12-10 원인 분리)**: 진입 벌점 0 인 대조군(`abl_C` 선회 수정 후·옛 설정, `abl_Cold` 선회 수정까지 끈 = lab2 와
완전히 같은 설정)도 50 반복에 똑같이 굳었다 — 끝난 스쿱 수로 가중한 41~50 반복 정상 이탈 lab2 0.37 · abl_Cold 0.08 · abl_C 0.08 · check_entry 0.06,
30 반복까지는 lab2 도 0.07~0.09 로 같았다. 굳은 정책은 붐 들고·암 접고·버킷 만 채 행동 ±1 에 붙어 흙 위 9 cm 에서 15 s 를 버틴다.
원인 = 보상 구조: 공중에서 버티기는 스쿱당 ≈ −0.3(시간 벌점, 시간 초과는 bootstrap)인데 초기 파기는 채움 0.01~0.06 에 실패 −2 → 엔트로피가
50 반복 만에 3.6 → 0.1~0.8 로 떨어지기 전에 파는 법을 못 찾으면 굳는다(lab2 는 운). → 시간 초과 벌점 `r_timeout` 1.0(시간 초과 = 종료,
`r_fail` 보다 작게) + 행동 표준편차 하한 `log_std_min` −1.5 (`test_timeout_penalty_ends_hovering_and_std_floor`). 확인 실행은 시드 2 개로.
⚠️ **진입 벌점만으론 지시를 안 따른다(12-11, lab4)**: 시간 초과 벌점으로 Step 1 은 잘 배웠지만(200 반복 검증 성공 100 %·채움 0.97) 학습 중 진입 방위 오차가
벌점이 다 켜져도 20 → 19° 그대로였고, 반사실 시험(CPU 근사, 지시 = 흙 방위 ± 0·20·40°) 기울기 0.06 — 진입은 늘 흙 방위 ±4°.
흙 없는 쪽을 지시받으면 따라가 봐야 채움·지형 보상 ≈ 2 를 놓치는데 진입 벌점은 상한 1 이라 무시가 이득이었다. 검증 지시는 흙 무게중심 방위라 검증
오차(8°)는 지시 추종을 못 잰다. → `reward_low.goal_gate`: 파는 보상(+ΔE·채움) × gate(진입 순간 오차 10° → 1, 30° → 0), −ΔE 는 그대로
(`test_goal_gate_ties_dig_reward_to_instruction`). 검증 직후 한 반복의 점수 급락(예 150 → 151: 1.31 → 0.47, 스쿱 239 개)은 검증 뒤 1024 env 를 한꺼번에
리셋해 3.2 s 안에 끝난 짧은 스쿱만 세기 때문이다(측정 치우침, 정책은 그대로).
(앞서 "30 반복에 lab2 0.65" 같은 비교는 스쿱이 몇 개뿐인 한 반복 값이라 틀렸다 — 정상 이탈률은 스쿱 수로 가중해 본다.)
**Step 1·2 는 전환 기준(5.3)을 못 채우고 최대 반복이 끝나면 그 단계 체크포인트에서 멈춘다**(`protocol.require_pass=false` 면 그래도 진행)
— 종료 코드 3, `run_status.json` 의 `completed: false`. Step 3 라운드 예산을 다 써도 최종 종료 기준을 못 채우면
`final.pt` 는 저장하되 `converged: false`. 전환·최상 체크포인트·Step 3 최종 종료는 고정 세트가 **전부 끝까지 돌고
수치 실패가 없는** 검증만 쓴다(시간 상한에 걸린 검증은 기록만).

**Step 2·3의 최고 모델과 복구**

`high_best.pt`는 완수율, 낮은 RMSE, 생산성 순으로 비교한 최고 상·하위 조합이다. 각 체크포인트의 `best_high`에는
완주 검증 결과와 해당 시점의 두 망·두 PPO·반복 수가 함께 담긴다. 검증 조건이 바뀌면 이번 검증부터 다시 선정한다.
Step 3 시작 및 라운드 끝에 완수율이 최고점에서 10%p 이상 떨어지거나, 완수율이 늘지 않고 RMSE·생산성이 모두 10% 이상 악화되면
두 망과 Adam 상태·학습률을 함께 복구한다(`protocol.step3_rollback_drop`). 수치 실패도 최고 조합이 있으면 복구한다.
복구한 라운드는 수렴으로 세지 않는다. `step3_roundK.pt`는 다음 라운드 시작 상태이고, Step 3의 `final.pt`는 최고 조합이 있는 경우
그 가중치와 옵티마이저를 담는다. 둘 다 최신 지형 Replay와 누적 반복 수를 유지한다. 원래 선정 회차는 `best_high.state.iters`에 남는다.

### 캐빈 기준 전체 높이맵과 방향별 굴착 보상

하위의 `global_map`은 선회축 중심의 현재 높이와 설계 높이 두 장이다. grid에서는 1.92 m 정사각형을 64×64로 평균해 한 칸이 3 cm다. 두 채널 모두 차체 바닥점 높이를 빼고 `low_net.map_scale_m`로 나눈다. 전방 맵과 같은 수평 방위를 적용해 위쪽이 캐빈 정면, 왼쪽이 캐빈 왼쪽이다. 작업장 밖 모서리는 두 채널에 z=0을 사용한다. 상위 맵은 하부 차체 기준을 유지한다. 최초 작업 구역은 완료·보상 계산과 지형 복원에만 쓴다.

Actor와 Critic은 같은 맵 데이터를 읽고 서로 독립적인 CNN을 학습한다. 각 망은 기존 전방 특징과 벡터 뒤에 전체 맵 특징 64개를 붙인다. GPU에서는 전체 맵을 FP16으로 보관하고 합성곱 전에 FP32로 변환한다. 1,024 환경 × 64 제어 주기에서 추가 저장량은 1 GiB다. `RolloutBuffer`는 관측을 미리 할당하고 PPO는 `global_microbatch` 단위로 표본 수에 비례해 기울기를 누적한다.

공통 제곱 오차 보상에서 `_StrokeVolume`은 각 방위의 버킷 폭 안에서 길이 20 cm 구간을 옮겨 가며 `max(현재 높이 − 설계 높이 − 0.01 m, 0)`을 적분한 최댓값을 사용한다. 지시 방향의 유효량을 평적 용량의 절반으로 나눠 0~1로 제한한 값이 하위 채움 비중이다. 하위의 평탄화 보정은 나머지 비중을 쓴다.

상위는 1° 간격의 전체 후보에서 구한 최대 유효량도 보며, 다른 방향에 굴착할 흙이 많으면 양의 평탄화 보정만 줄인다. 방향별 가중치는 연속 무진전마다 해당 방향 주변에서 0.5배가 된다. 실제 대량 굴착 추가점은 지시 구역과 전체의 순개선이 모두 양수일 때만 지급한다. 실제 출하량에서 이전 잔량과 새 과굴착분을 빼고, 지시 구역 및 전체 잔토 감소량을 팽창 부피로 환산해 세 값 중 가장 작은 양으로 제한한다. 추가점에는 선택한 방향의 상대적 유효량도 반영한다. 완료 판정·무진전 판정·Replay 저장은 기존 지형 오차와 실제 평탄화 진전 기준을 유지한다.

## 명세서 ↔ 구현

| 명세서 | 구현 |
|---|---|
| 2.2 원본 격자 128² · 상위 64² 평균 풀링 · 하위 32² 정면 정렬 전방 크롭 | `TerrainCfg.grid_n 128`(2 m 정사각, 칸 1.56 cm), `high_obs`(avg_pool), `low_obs`(cab 방향 회전, R 0.05~0.95 m · 좌우 ±0.30 m, 쌍선형 표본) |
| 3.1 사이클 = 상위 1 step, 배토 규칙/IK, 배토 방위 랜덤 | `task.Phase1Env` mode `hrl`. 배토 상자 반경 0.55 m · 방위 \|θ\| 60~180° 랜덤 |
| 3.2 CNN → 64 차원 + MLP 단일 결합망 | `networks.ActorCritic`. CNN 32-64-64(5×5·3×3·3×3, stride 2) → 64, 뒷단 MLP: 상·하위 모두 Actor 256-256-128 · Critic 512-256-128 (사용자 12-10, `NetCfg.actor_hidden`·`critic_hidden`) |
| 4.1 상위 상태 ΔH(1×64×64) → **흙 높이·목표면 높이 2×64×64**(차체 바닥점 기준, 사용자 12-11 — 차 = ΔH, 트럭 자리 0) + [q_swing, θ_dump], 행동 θ_goal ∈ ±θ_max, 종료 4 가지, 보상 w_e ΔE − w_c T + r_done | `high_obs`, `set_goal`(선회 안 잠금), `_hrl_transitions` |
| 4.2 하위 상태 | `low_obs`의 전방 4×32×32 (H−z_tip, H, H_BIM, 버킷 마스크) 및 캐빈 기준 전체 2×64×64 (H, H_BIM). 기본 벡터 14개는 목표 방향 차이, 관절각, 각속도, 이전 행동, IMU 피치·롤이다. 절대 선회각을 켜면 15개다. |
| 4.2 행동 [swing, boom, arm, bucket] ∈ [−1,1]⁴ 20 Hz, 액추에이터 100 Hz | `valves.ValveBank` (물리 0.01 s × 5) |
| 4.2 종료: 진입 이력 + h_clear 상승 / 타임아웃 / 전복·밀림·NaN | `_post_step` |
| 4.2 보상 w_g ΔE + I_exit w_f V_fill − w_d Δθ² + r_stab − w_t Δt − w_s Δa² | `_post_step` (`reward_low.mode=fill_time` = 비교용 작업별 보상). 12-10: w_d Δθ² 매 step → 흙 진입 순간 한 번 `w_entry` 벌점 (명세서와 다름, 사용자 결정) |
| E 비대칭 (w_o > w_u) 상·하위 공유 | `Terrain.error` (덤프트럭 칸 제외 전체 격자, 단위 1e-5 m⁴) |
| 5.1 하위 고정 64 step · env 별 GAE · 셔플 / 상위 비동기 4000~8000 | `ppo.RolloutBuffer`, `ppo.HighBuffer`(env 별 사슬 GAE, time-out bootstrap) |
| 5.1 DR: 지상 지형(높은 더미·박층·비대칭), 배토 방위, 토양 물성 | `generate_cut`(더미 1~3 개 · 높이 3~16 cm · 경사·장단비·앞뒤 비·평탄 꼭대기 · 위치 r 0.30~0.75 m · ±40°, 1~2 cm 박층 25 %, 기존 원뿔 10 %; 흙 = 건조~축축 보간 ± 15 %) + 유압 DR(`I.REAL_DR`) |
| 5.1 비대칭 Critic | 하위 Critic 정답 = **토양 물성 5 · 실시간 3 축 흙 반력(상부 좌표) · 실시간 버킷 적재량 · 차체 밀림 속도(x, y)** (사용자 12-09). 상위 Critic = **토양 물성 5 개만**(사용자 12-10 — 반력·적재량·밀림 속도는 상위가 결정하는 순간(배토 뒤 버킷이 공중·빈 채·차체 정지) 늘 ≈ 0 이라 뺐다. 12-09 ~ 12-10 사이엔 하위와 같은 11 개였다) |
| 5.2 Step 1 / 2(Replay Buffer ΔE > ε) / 3(버퍼 50~70 % 혼합 1 스쿱 리셋, 교대) | `trainer.train_low` / `train_high` + `_store_replay` / `run` (`replay_mix 0.6`, θ_goal 은 얼린 상위가) |
| 5.3 고정 검증 세트, 전환 기준 | `_validation_set`(절토 32 개, 사례별 시드로 지형·물성·트럭·시작 선회각을 고정하고 병렬 환경 수에 맞춰 나눠 평가). 하위→상위는 성공률 ≥ 0.9 및 스쿱당 평균 보상 정체, 상위→하위는 제거율 ≥ 목표 및 생산성 ΔV/T 정체. Step 3은 최고 성적을 유지하거나 갱신하고, 완수 건수가 1건 이상으로 직전과 같고 RMSE·생산성 개선율이 각각 0 % 이상 2 % 미만이면 수렴 |
| 6 평가: RMSE · 과굴착 부피 · ΔV/T · 사이클 수, 규칙 기반 · 작업별 보상 RL 비교 | `evaluate.run_episodes`, `--policy rule`, `reward_low.mode=fill_time` + `reward_high.mode=fill_time`(실어 보낸 흙 − 사이클 시간)로 따로 학습 |
| 4.1 완수 | 작업 구역(에피소드 시작 때 고정) RMSE ≤ 1 cm **그리고** 구역 밖에서 목표면을 벗어난 흙 `outside_m3` ≤ 0.15 L (`high_task.done_outside_m3`) — 흙을 구역 밖으로 옮기거나 쌓아서 끝낼 수 없다 |
| 4.1·4.2 좌표 | 상위 ΔH = **하부 차체 고정 좌표**(실제 차체 위치·yaw 로 표본), 하위 크롭 = 실제 상부 정면·선회축, θ_goal·트럭 방위 = 하부 좌표 |
| 실패 | 피치·롤 > 15° · 밀림 > 2 cm · 들림 > 6 cm · 차체 속도 폭주 · q/q̇/차체 상태/흙/적재 NaN. 실패는 정상 이탈·완수보다 우선 |

### 사용자 결정 (12-09)
- 기반 = 절토 작업장 + 덤프트럭 상자 + 머신 가이던스 목표면. 맵은 절토·터파기만, 학습·평가 절토, 터파기 시험용.
- 더미 모양·흙 재질·더미 위치를 굴착 가능 범위 안에서 랜덤 (날끝 지면 도달 0.85 m 밖 흙은 30° 이하로 걷어 냄, 처음부터 안식각 이하).
- Actor 에 적재량(fill) 없음 — fill 은 정상 이탈 때 한 번 보상에만. Actor 에 IMU 피치·롤.
- **배토 = 룰 베이스**: 버킷(양 옆판의 옆모습 꼭짓점)과 그 밑 땅(덤프트럭 발자국 위면 벽 위끝)의 거리가 10 cm 보다 작거나
  0.3 s 뒤 예상 자세에서 작아지면 (펴는 중에도) 선회·암·버킷을 멈추고 붐만 올린다(들 때는 버킷을 함께 만다). **덤프트럭 중앙**에
  쏟는다 (펼친 버킷 입술 가운데 = 상자 중심, 펴는 동안 버킷 최저점 = 벽 위끝 + 10 cm — 실제 차체 위치·yaw·기울기로 IK 후 world
  FK 로 3 번 고쳐 맞춤, 펴기 전에 입술이 상자 안쪽 world 위치에 오는지 확인). 간격은 버킷 옆모습 둘레(≤ 2 cm 간격) × 폭 7 줄에서
  재고 땅은 3 × 3 칸 최대(한 칸 봉우리도). 각 단계(들기·선회·뻗기·펴기·되접기)가 제한 시간 6 s 안에 끝나지 않거나 다 쏟지 못하면
  배토 실패(사이클 실패) — 도달이 제한 시간보다 먼저. **덤프가 끝나면 트럭 흙 리셋** (실어 보낸 것으로 세어 부피 장부는 유지).

## 흙 모델 `sim.soil_model` (12-13 — main-2 흙·굴착기로 교체)
사용자 12-13 "우리 학습 모델의 흙이랑 굴착기를 main-2 것(`teleop_real --site trench`)으로", "새 흙·굴착기 모델은 수정하지 말고 이식 —
학습은 다시 한다". main-2 를 merge 커밋(7bf0e58)으로 들여왔고 `soil_grid/`·`excavator_core/hydraulics.py`·URDF 는 **그대로** 쓴다.

| | `grid` (새 학습 기본, `train_phase1`) | `height` (12-09 ~ 12-11 체크포인트·테스트 기본) |
|---|---|---|
| 흙 | `soil_grid` Warp GPU 1 cm 격자 (`phase1_rl/grid_soil.py` = `Terrain` 인터페이스 어댑터) | `terrain.py` torch 높이맵 1.56 cm |
| 물리·제어 | 60 Hz (`I.PHYSICS_HZ`) × 3 = 0.05 s | 100 Hz × 5 |
| 밸브 | `ValveBank(mode="worksite")` = `WorksiteValves` 배치판 (core 와 1e-4 rad) | `MeasuredValves` 배치판 |
| 드라이브 | `hydraulics.WORKSITE_STIFFNESS·DAMPING·TORQUE` (`set_worksite_drives` 와 같다), PGS | `I.REAL_DRIVE_*`, TGS |
| 차체 | 궤도–흙 접촉 힘으로 흙 위에 선다 (z 0.002), 단단한 것 = 지면 −0.20 · 패치 밖 apron · 트럭 적재함 콜라이더 | 보이지 않는 pad 위 |
| 흙 힘 | `WorksiteContact` 다섯 링크 렌치 (궤도 반력·상부 접촉·버킷 절삭+적재) | 버킷 핀 렌치 하나 |
| 트럭 | soil_grid 에 고정(왼쪽 45°) → **트럭 방위 무작위 = 차체 시작 yaw** ψ = 45° − β | 상자를 β 에 놓는다 |
| 분석 격자 | soil 격자에서 잘라 낸 192² (±0.96 m) — E·RMSE·관측·목표면 | 128² (±1.0 m) |

물리 step 순서는 teleop_real `--site` 와 같다: 밸브(직전 흙 토크) → 레버가 여는 날끝 속도 → soil_grid 한 step → 렌치 → PhysX.
밸브 흙 토크 = 버킷 렌치의 관절 성분 + 상부–흙 토크의 선회 축 성분. 지형 생성은 예전 생성기(더미 모양·재질·매끄러운 목표면)를
굴착기 좌표에서 돌려 ψ 만큼 돌려 쓴다(`grid_sample`). 스냅샷은 월드 격자 그대로(`frame: "world"`) + β + 목표면 — 예전 스냅샷도 읽는다.
⚠️ Replay 스냅샷이 3 장(h·loose·design) × 192² half = 221 KB 라 `replay_capacity` 20000 이면 RAM ≈ 4.4 GB.
torch 근사 몸체에서도 돈다(궤도 반력은 안 쓰고 버킷 렌치만). 예전 체크포인트를 새 흙에서 이어 가려면 `--set sim.soil_model=grid`
(망 입력 크기는 같다 — 하위 32², 상위 64²).

같은 날 고친 것: 예전 흙 `Terrain.snapshot/restore` 가 목표면을 버려 Step 3 재생·검증 지형의 목표면이 0 이었다 → 저장·복원.

같은 날 검토 뒤 고친 것 (`tests/test_phase1_grid.py` 끝 3 개):
- 보기 `view_phase1` = teleop_real `--site` 상세 그림: PC490 외형(`apply_pc490_appearance`, 단순 URDF 외형은 숨김)·실린더(같은 외형)·
  무한궤도 그림(안 돈다)·버킷 속 흙 `soil_render.BucketFill`(예전 `BucketLoadVisual(stage, bucket)` 호출은 main-2 의 새 서명과 안 맞아
  뷰어가 안 떴다). grid 흙 그림 = `phase1_view_scene.GridSoilView`(main-2 `HeightSoilScene(detail=True)`·`SoilDetail` 에 env 0 의
  soil_grid 상태를 비춤, 그림용 site 콜라이더는 끔). lab7 정책 30 s GUI 캡처: 담기·트럭에 쏟는 흙 줄기 보임, 실측 ×0.86 ~ 1.35.
- Isaac Lab 리셋 때 그 env 의 `permanent_wrench_composer` 를 먼저 비운다 — 안 비우면 `write_data_to_sim` 이 직전 흙 렌치를 다시 보냈다.
- Terrain Replay 를 흙 모델을 바꿔 이어 가면(128² 높이맵 ↔ 192² grid) 섞인 항목이 `sample` 에서 터졌다 → 재개 때 지금 흙과
  형식(`snap_key` = 좌표계·격자 크기)이 다른 항목은 버린다(로그에 수).
- `GridTerrain.generate_cut(ids, dump_az)` 가 생성기 덩어리(128 env)마다 늘 `dump_az` 앞 행을 썼다 → 덩어리의 행.
- 검증 절토 지형(`evaluate.site_source "cut"`)을 env 하나씩 시드 seed + env 번호로 만든다 — 예전엔 한 번에 뽑아 지형 k 가 함께
  리셋한 env 수에 따라 달라 `view_phase1 --case k` 와 달랐다. ⚠️ 그래서 이 날 전의 `eval_phase1 --site cut` 결과와는 지형 묶음이
  다르다(같은 시드라도). 학습 중 검증 세트(`trainer`)는 그대로.
- 규칙 배토 선회 앞섬 `dump.swing_lead`(사용자 "IK 덤프에서 좌우로 왔다갔다"): 새 선회 밸브(두 단 τ 0.165 s)는 레버를 놓은 뒤
  ≈ 0.33 s 를 더 가 관절 P + 최소 명령(0.35)이 목표를 지나치고 되돌았다 — 덤프 한 번에 선회 방향이 10.7 번 바뀜(예전 밸브 3.1, 규칙
  상·하위 torch 16 env). 선회 오차에서 ω × `valves.slew_stop_s`(2τ) × 0.75 를 빼고 레버를 정한다 → 0.58 번(최대 2, 뻗기 단계만),
  예전 흙·밸브 0 번, 덤프 시간 9.6 → 9.7 s. 1.0 은 1.2 ~ 1.4 번(최대 11), 1.5 는 8.2 번. 하위·상위 학습 정책엔 영향 없음(배토는 규칙,
  Step 2·3·평가·보기에서만 돈다). Isaac Lab(PhysX 드라이브)에선 아직 안 쟀다.

## 같은 지형 이어 파기 `low_task.continue_terrain` (12-13)
사용자: "Step 1 은 첫 스쿱만 학습했다 — 낮아지고 흐트러진 더미·평탄화가 부족하다". Step 1 은 정상 이탈마다 새 지형이라 하위가 늘 새
더미의 첫 스쿱만 봤다. `continue_terrain` = p 면 흙을 담고 정상 이탈한 env 가 확률 p 로 **지형을 그대로 두고** 다음 스쿱: 버킷 흙은 실어
보낸 것으로 세고(배토 동작 생략, `Terrain/GridTerrain.ship_bucket` — 장부 그대로), 자세는 리셋처럼 준비 자세(배토 방위 시작 확률 그대로),
새 지시. 새 지형으로 바꾸는 때 = 완수(`high_task.done_rmse_m`·`done_outside_m3`) · 이 지형 스쿱 `max_scoops` · 연속 무진전 `stall_scoops` ·
실패·시간 초과. Step 3 하위 재적응에도 같이 걸린다. `protocol.step1_min_iters` = 이번 실행의 Step 1 최소 반복 (검증은 첫 스쿱 지형이라
이어 학습하면 바로 통과할 수 있다).
실측 (lab10 low_best, grid, torch 16 env, 160 s, p = 1): 스쿱 555 중 첫 스쿱 63 (11 %), 스쿱 시작 때 남은 E/E0 0~0.25 · 0.25~0.5 ·
0.5~0.75 · 0.75~1 = 14 · 44 · 21 · 21 %, 지형당 최대 22 스쿱, 평균 채움 0.52 (첫 스쿱 위주 검증은 1.13 — 낮아진 더미에서 덜 담는다),
시간 초과 44, 실패 0, 장부 step 변화 8e-10 m³.

**이어 파던 지형 검증 `protocol.val_mid_cases`** (사용자 "검증이 첫 지형뿐 — 학습 중 나온 흙 모양으로 다양하게"): 이어 파기 중 다음
스쿱을 시작한 상태(지형 스냅샷·시작 선회각)를 남은 흙 E/E0 구간 `val_mid_bins`(0 ~ 0.35 · 0.35 ~ 0.7 · 0.7 ~ 1)마다 저수지 표본으로
모았다가 이번 실행의 첫 하위 검증 직전에 구간마다 고르게 골라 고정한다(`Trainer._freeze_mid`). 체크포인트에 `val_mid` 로 저장해 이어
학습해도 같은 사례(흙 형식이 다르면 버리고 다시 모은다). 하위 검증 점수·성공률(전환 기준·정체 판정)은 첫 스쿱 32 + 이 사례 전체,
`score_first/mid`·`success_*`·`fill_*`·`dE_*` 따로 기록. 세트가 바뀌면 하위 정체 기록을 비운다. 상위 검증은 첫 스쿱 지형 그대로.
실측 (lab10 step1.pt + 이어 파기 20 반복, grid torch 64 env, 32 사례 = 11 · 11 · 10): 첫 스쿱 점수 2.15 · 채움 1.09 · 성공 1.00,
이어 파던 지형 점수 1.29 · 채움 0.71 · 성공 0.97.

**빈 버킷 이탈도 계수 · 최대 스쿱 40** (사용자 — "채움이 낮은 정상 이탈도 평탄화로 지형을 바꿨을 수 있으니 같은 지형에서 이어 파기", "25 → 40,
Step 1·2·3 모두"): 예전엔 빈 버킷(채움 < `dump.min_fill`) 정상 이탈이 스쿱 수·연속 무진전·완수 판정을 거치지 않아 흙이 거의 없는 지형에
검증 리셋(≤ 50 반복)까지 머물렀다. 이제 low 모드의 정상 이탈은 빈 버킷이어도 이 지형의 스쿱 수에 세고, ΔE ≤ `stall_eps` 면 무진전
(평탄화로 지형을 바꿨으면 진전), 완수 · `max_scoops` · `stall_scoops` 면 새 지형 (`Phase1Env._continue_masks`). 빈 버킷이면 자세 그대로,
흙을 담았으면 준비 자세에서 이어 판다. `high_task.max_scoops` 25 → 40 (상위 에피소드 상한과 이어 파기 지형당 상한 공용) — 예전
체크포인트로 이어 갈 땐 `--set high_task.max_scoops=40`. 실측 (lab10 low_best, grid torch 16 env, 160 s): 스쿱 593 · 새 지형 49 · 지형당
최대 26 스쿱, 시작 때 남은 E/E0 0 ~ 0.25 · ~ 0.5 · ~ 0.75 · ~ 1 = 15 · 43 · 22 · 20 %.

**검증이 이어 파기를 끊지 않게** (사용자 — "50 반복마다 처음으로 초기화?"): 하위 검증은 학습 env 를 빌려 검증 지형을 덮어써서, 예전엔
검증 뒤 모든 env 를 새 지형(첫 스쿱)으로 리셋했다 — 이어 파기 줄기가 50 반복(≈ 160 s, 16 ~ 20 스쿱)에서 끊겨 큰 더미는 평탄화까지 못
갔다. 이제 `continue_terrain` > 0 이면 검증 직전 `Phase1Env.hold_low_state()`(지형 전부를 CPU 로 — `Terrain.hold_state`: 앞 차원이 env
수인 텐서 속성 전부(작업 구역·E0·장부·트럭) + 흙 물성 · grid 는 soil_grid 격자·퇴적·적재함·적재량 뷰 + 비행 중 흙·장부; env 공유 상수는
빼고) + 이 지형 계수기를 들고 있다가 검증 뒤 `resume_low_state()` 로 되살린다 (grid 는 reset_device 로 궤도·속도 기록을 비운 뒤 덮어쓰기,
버킷 흙은 실어 보냄, 준비 자세·새 지시 — 이어 파기와 같은 시작). 장부 그대로(테스트). 128 env 실측: 들기 0.03 s · 되살리기 0.11 s ·
CPU 163 MB (1024 env ≈ 1.3 GB).

**흙은 선회축 0.50 m 밖부터** (12-13 사용자 — "가까운 더미를 파면 흙이 굴착기 바로 앞에 떨어져(부풀어) 목표면 오차가 늘고, 거긴 너무
가까워 못 판다"): `terrain.soil_clear_r_m` 0.35 → **0.50**, `mound_r_m` (0.40, 0.75) → **(0.55, 0.75)**, 기존 절토장 원뿔은 꼭대기를 흙 띠
가운데(0.675 m)로. 측정 — lab13 `low_best`, grid, 이어 파기 64 env × 6000 step, 지형이 끝날 때(정체 종료) 남은 흙의 선회축 거리별 부피:

| `soil_clear_r_m` | 처음 흙 (평균) | 안쪽 띠 처음 → 끝 | 남은 흙 / 처음 | 완수 / 끝난 지형 |
|---|---|---|---|---|
| 0.35 | 10.2 L | 0.35 ~ 0.45 m: 0.67 → **0.85 L** (늘어남) | 3.74 / 10.2 L | 65 / 352 |
| 0.45 | 7.9 L | 0.40 ~ 0.50 m: 0.11 → 0.30 L | 3.06 / 7.9 L | 36 / 392 |
| 0.50 | 6.2 L | 0.45 ~ 0.50 m: 0 → **0.06 L** | 2.75 / 6.2 L | 64 / 432 |

(정책은 0.35 분포로 학습한 것.) 흙 띠가 0.50 ~ 0.85 m 로 좁아져 꼭대기 상한이 0.144 → **0.101 m**, 평균 흙 부피도 준다. ⚠️ 바깥 끝도
남는다: 세 경우 모두 0.70 ~ 0.90 m 흙이 지형 끝에 ≈ 1.2 L 남고 0.80 ~ 0.90 m 는 처음보다 늘었다(밀려 나간 흙) — `reach_r_m` 0.85 는 아직
그대로. 예전 체크포인트를 `--resume` 하면 그 설정(0.35)이라 `--set terrain.soil_clear_r_m=0.5 --set terrain.mound_r_m=[0.55,0.75]`;
terrain 설정이 체크포인트와 다르면 검증 기록을 비우고 Terrain Replay·이어 파던 검증 사례를 버린다(예전 분포 지형).

**이어 파던 지형 검증은 정책이 팔 줄 알게 된 뒤에** (사용자 — "처음부터 학습하면 50 반복 동안은 별 차이가 없다"): 처음부터 학습하면 첫
검증(50 반복)의 정책은 거의 못 파 모인 지형이 거의 안 파인 것뿐이다. `protocol.val_mid_after`(300) − `validate_every` 반복부터 모으고,
`val_mid_after` 이후 하위 검증 중 남은 흙 구간마다 몫이 다 찬 첫 검증에 고정(못 채워도 `val_mid_wait` 200 반복 더 지나면 있는 만큼).
고정 전 검증은 첫 스쿱 지형만, 고정하면 정체 기록을 비우고, Step 1 → 2 전환은 고정 뒤에만. 반복 수는 하위 누적(`iters["low"]`)이라 그
반복을 넘은 체크포인트에서 이어 가면 예전처럼 바로 모아 첫 검증에 고정한다.

**차체 피치 2° 넘는 부분은 세게** (사용자 — "2° 까지는 지금처럼, 넘으면 세게"): 하위 보상에 step 마다
−`reward_low.w_pitch_over`(10)·(|피치| − `pitch_soft_deg` 2°)² (rad²) 를 더한다 (예전 `w_p` 0.5·(피치² + 롤² + 속도²) 는 그대로).
초당(step × 20): 3° 0.06 · 5° 0.55 · 8° 2.2 · 14° 8.8 — 예전 w_p 몫은 5° 0.08 /s, 시간 벌점 0.02 /s. 15° 실패(−2)·들림 6 cm 실패는
그대로. 예전 체크포인트는 0 으로 읽는다 (`--set reward_low.w_pitch_over=10` 이면 보상이 달라 정체 기록이 저절로 비워진다).
**커리큘럼**(12-14 사용자 "처음부터 세니 학습이 잘 안 된다"): 하위 반복 `pitch_over_warmup_iters`(200)까지 0, 그 뒤
`pitch_over_ramp_iters`(100) 동안 0 → 1 선형(300 반복에 다 켜짐). 진입 벌점 커리큘럼과 같은 방식 — 검증 점수는 늘 다 켠 값으로 재고,
다 켜지기 전엔 Step 1 → 2 로 안 넘어간다. 학습 로그 `pitch_w` 가 지금 배율.

**검토 반영 (12-15, 세 가지)**
- **평탄화 성공은 진전**: 평탄화 성공 기준(평탄화로 옮긴 흙 ≥ 5 mL · 순개선 ≥ 5 mL × 1 cm, `task.GRADE_MIN_*`)과 무진전 기준(ΔE ≤
  `stall_eps` 0.5)이 100 배 달라, 18 mm 흙 띠 넷을 고르는 실험에서 매번 RMSE 가 0.2 mm 씩 줄고 상위 보상 +1.1 ~ +1.5 인데도 세 번째에
  강제 종료됐다(네 번째까지 두면 완수). lab14 4,276 스쿱 중 날끝 진입 없는 평탄화 성공 39 회 중 37 회가 무진전. → 스쿱이 평탄화
  성공으로 정상 이탈하면(`_graded_exit`, 흙 진입 여부 무관) 연속 무진전을 0 으로: low 모드 이어 파기 계수기는 그대로, hrl 사이클 끝은
  배토 뒤에도 순개선(ΔE_k ≥ 5 mL × 1 cm)이 남고 실패가 아닐 때만. 지형당 최대 스쿱(40)은 그대로라 끝없이 이어지지 않는다.
- **스냅샷에 처음 작업 구역**: 지형 스냅샷(Terrain Replay·이어 파던 검증 세트)에 `work` 가 없어 되살릴 때 남은 흙으로 작업 구역을
  다시 정했다 — 구역 밖으로 밀어낸 흙이 새 구역에 들어가 구역 밖 흙·RMSE·평탄화 보상이 바뀌었다(1,360 사이클 지형 964 개 중 347 개
  구역 10 % 넘게 다름, 같은 관측·같은 동작 70 가지 중 23 가지가 보상 부호 반대). → `snapshot` 이 `work` 를 비트로 묶어(192² = 4.6 kB,
  `terrain.pack_mask`) 저장하고 `restore` 가 그대로 쓴다. 예전 스냅샷(없음)이 섞이면 `_snap_cat` 이 `work_valid` 로 표시해 그 행만 예전처럼
  다시 정한다. 예전 체크포인트의 Replay·이어 파던 검증 세트는 다시 정한 구역 그대로 — 새로 모인 것부터 맞다.
- **트럭 방향 시작 = 배토 끝 자세**: 예전 준비 자세(버킷 피벗 r 0.40 · z 0.25)는 날끝 ≈ 93 mm 로 트럭 테두리 120 mm 보다 낮아,
  관측에 없는 트럭 벽에 걸려 선회가 최대 40° 뒤처졌다(평지 256 사례 중 71). → 트럭 방향 시작은 규칙 배토가 끝나는 자세(`_dump_pose` =
  D_CLOSE 목표, 실을 때 피치, 리셋할 차체 자세로 풀어 관절 한계 안으로): 날끝 0.366 m, 버킷–트럭 벽 위끝 ≥ `dump.clearance_m`. 작업 방향
  시작은 그대로.

## 두 백엔드
- `isaaclab`: 실기 URDF 를 importer 로 USD 변환 → N 대 복제. 궤도가 보이지 않는 단단한 pad(윗면 z 0, μ 0.8) 위에 서고 지면
  평면은 z −0.20(파낼 수 없는 바닥). 높이맵 흙은 충돌체 없이 버킷에 힘으로만 (teleop_real `--site` 와 같다). 흙 힘·담긴 흙 무게는
  `permanent_wrench_composer`(world, 버킷 핀). 드라이브 = `I.REAL_DRIVE_*`·토크·속도 한계. 덤프트럭 콜라이더 없음.
- `torch`: PhysX 없이 관절 = 밸브 목표, 차체 = 준정적 전도(받침 다각형 밖 CoP)·미끄럼(μN 초과) 근사, 단단한 바닥은 반력 흉내.
  빠른 디버깅·테스트용 — ⚠️ 동역학 근사라 최종 결과는 isaaclab 로.

## core `soil_height` 와 다른 점 (배치·속도용)
레버 중립 내려앉기 받침 없음 · 고봉 흘림에 흙 가속도(겉보기 중력) 안 씀 · 상자 안 흙은 부피만 · 안식각 완화는 매 제어 step 버킷
둘레 40 칸 창 + 10 step 마다 전체 1 회 · 깎기 창 28 칸. 수식(FEE·접촉·소산·밀기 고리·쏟기 규칙)은 같다 — FEE 는 core 와
2 % 안(`test_fee_force_matches_core`), FK 는 2e-6 m, 밸브는 core `MeasuredValves` 와 2e-3 rad.

## 실측 (12-09, RTX 5070)
- torch 백엔드 1024 env: 제어 step 0.18 s (≈ 5.7 천 env-step/s). 커널 실행 수에 묶여 64 env 도 0.16 s. Windows 에 triton 이 없어
  `torch.compile` 못 씀.
- Isaac Lab 4 env, 규칙 상·하위 2 스쿱: 전 env 완료, 스쿱 가득(fill 1.00), 트럭 2.46 L, 기울기 < 1e-4 rad, 밀림 < 0.06 mm, 유한,
  제어 step 0.155 s.
- **Isaac Lab 병렬 수(12-10, RTX 5070 12.2 GB, Step 1 짧게, torch 시험이 같이 돌아 총 사용량에서 뺀 값)**: 64 env +2.8 GB · 반복 15 s,
  256 env +3.6 GB · 15 s, 1024 env +8.2 GB(총 10.4 GB) · 17 s — 반복 시간은 거의 그대로라 1024 가 처리량 ≈ 15 배. 메모리는 env 당
  4 → 6 MB 로 늘어 (선형보다 빠름) 상한 ≈ 1,200 추정(시험 안 함). **권장 1024**(명세서 기본). Step 2·3 버퍼는 이 측정에 없다.
- 규칙 배토 한 사이클(torch): 들 때 간격 10 cm 확보 뒤 선회·뻗기·펴기·접기 내내 ≥ 10 cm, 1.3 L 전부 트럭으로, 배토 ≈ 8 s.

## 검토 (12-09, Codex `gpt-6.2-astra` high, 읽기 전용, 범위 = 동작 · 명세서/지시 차이)
high 5 · medium 11 · low 2 — 전부 반영: 평가 CLI OpenMP 종료 · 배토 펴기 중 간격 9.6 cm 와 도착 확인 없는 개방 · 구역 밖으로 옮긴
흙에 RMSE 0 · 기준 미달 단계 전환 · 차체 yaw 에서 크롭·트럭 중앙 25 cm 오차 / 갱신 경계 낡은 상위 전이 · NaN·들림 놓침과 실패 우선 ·
재개 때 Replay·설정 유실 · 리셋 뒤 남은 반력과 상위 Critic 정답 · 배토 뒤 a_{t−1} · 검증 미완주 부분집합 · 작업별 보상 상위 ·
soil_every 시계 · 기본 백엔드 · URDF 변환 경로 충돌 · 병렬 수에 따라 바뀐 검증 세트 / 검증 스쿱 수 0 · 검증 ΔE 마지막 step.
회귀 테스트: `test_dump_pose_over_truck_center`(yaw 25°·밀림), `test_rmse_counts_soil_moved_out_of_initial_work_area`,
`test_critic_force_cleared_on_reset`.
**재검토**: 고쳐짐 11 · 덜 고쳐짐 7 + 남은·새 결함 15 → 전부 반영: 버킷 폭 가운데 봉우리를 놓친 간격 · 흙을 더 쌓으면 RMSE 가 줄던
동적 분모 · 완주 0 검증으로 최종 종료 · 재개·JSON 에서 바뀌던 백엔드 · 배토 단계(들어온 step 의 낡은 목표, 도달 ↔ 시간 초과,
되접기 시간 초과) · 기울기에서 배토 IK(8° 에서 4 cm) · 병렬 수에 따라 바뀐 검증 사례 · 리셋 직후 남은 물리 힘 · Replay 참조 누락 ·
예전 체크포인트 평가 · 재개 학습률 · 규칙 기준선의 world 방위 · 평가 사이클 시간 · NaN 검증 · 게이트 종료 코드. 회귀 테스트 추가:
기울기 8° 배토 자세·펴는 동안 간격, 버킷 가운데 봉우리, 흙 추가로 RMSE 안 줄기, 병렬 수와 무관한 검증 세트.

**재검토 2 차**: 고쳐짐 10 · 덜 고쳐짐 5 + 새 결함 8 → 반영: RMSE 분자·분모를 같은 고정 구역으로 + 구역 밖 흙 조건 따로 ·
Replay 를 단계 체크포인트에만 짝 파일 + 버전 확인 · 수치 실패 마스크(`info["nonfinite"]`)로 검증·평가 무효 처리, 로그 NaN → null ·
배토 IK 높이를 양 옆판으로 (옆 기울기 14° 시험) · 들기·선회 운반 피치는 지금 팔 방향 기울기 · 새 학습 기본 isaaclab 위에 JSON ·
평가 보조 지표도 무효 제외 · 실행 상태 파일(시작·게이트·예외) · Step 3 예산 소진 ≠ 수렴 · 재개 학습률 JSON.
**재검토 3 차**: 고쳐짐 9 · 덜 고쳐짐 4 + 새 결함 3 → 반영: Replay 짝 id(다른 실행 파일 거부, 예전 형식은 개수만 확인하고 경고) ·
Step 3 를 안 돌리면 converged = null · 하위 검증 측정은 유효 슬롯 평균(없으면 null) · 평가 finished·episodes 도 유효만(`ended` = 물리 종료) ·
상태 파일을 설정·체크포인트 읽기 전에 시작. 회귀: `test_replay_pairing_with_checkpoint`.
**재검토 4 차**: 고쳐짐 4 · 덜 고쳐짐 3 + 새 결함 3 → 반영: 원자적 체크포인트 저장 + id 이름 Replay · 예전 형식 Replay 는 항목 수·추가
횟수를 각각 비교 · 재개 메시지 인코딩 안전 출력 · 하위 검증 fill = 유효 슬롯 전체(정상 이탈만은 fill_exit) · 게이트 멈춤 converged = null.
회귀: `test_interrupted_resave_keeps_previous_checkpoint`.
**재검토 5 차**: 6 건 모두 고쳐짐 + 새 결함 3 (같은 폴더 동시 저장이 서로의 Replay 삭제 · 구형 공유 Replay 삭제 · 실패 재시도마다 파일 누적)
→ 출력 폴더 잠금, 예전 체크포인트가 가리키던 새 형식 파일만 삭제, 실패 저장 정리.
**재검토 6 차**: 고쳐짐 2 · 덜 고쳐짐 1(강제 종료 잔여물) + 새 결함 3(다른 태그가 공유한 Replay 삭제 · 교체 직후 중단 시 공개된 Replay 삭제 ·
거절된 CLI 가 상태 파일 덮어씀) → 참조 확인 정리 `_gc_files` 하나로 통일, CLI 는 상태 파일 전에 잠금. 회귀: `test_checkpoint_files_survive_crashes_and_shared_refs`.
**재검토 7 차**: 4 건 모두 고쳐짐 + 새 결함 3(이름을 바꾼 체크포인트·대소문자 다른 Replay 를 정리가 삭제 · 정리가 폴더의 남의 .pt 를
pickle 로 읽음 · numpy 초기화 실패 때 옛 성공 상태 남음) → Replay 를 단계 체크포인트 안으로 옮겨 옆 파일·참조 정리를 없앰(임시 파일만 지움),
CLI 는 잠금 모듈을 패키지 초기화 없이 읽는다.
**재검토 8 차**: 3 건 모두 고쳐짐 + 새 결함 2(GPU 재개 뒤 예전·새 지형 혼합에서 장치 불일치 · 재개 CLI 가 Replay 두 벌, 평가가 안 쓰는 Replay 보유)
→ CPU 로 읽기, 재개 dict 재사용·pop, 평가 mmap + 설정·actor 만. 회귀: `test_gpu_resume_mixes_old_and_new_replay_terrains`(CUDA 필요, 예전 코드로 실패 확인).
**재검토 9 차**: 2 건 모두 고쳐짐 + 새 Medium 2(GPU 로 미리 읽은 dict 를 `ck=` 로 넘기면 장치 불일치 · 비-ZIP 저장 체크포인트 평가에서 mmap 실패)
→ Replay 항목을 항상 CPU 로, ZIP 일 때만 mmap. 회귀: 같은 GPU 테스트가 GPU 로 미리 읽은 dict 를 넘긴다. 회귀: `test_replay_saved_inside_stage_checkpoint`·`test_interrupted_saves_keep_checkpoints_and_never_touch_other_files`.
검토 밖에서 찾은 것: PPO 적응 학습률의 근사 KL `mean(logp_old − logp)` 가 음수가 될 수 있어 학습률이 내리기만 해 1e-5 바닥에
붙었다 → `E[(r − 1) − log r]` (≥ 0) 로 (`test_adaptive_lr_rises_when_kl_small`).

**확인 학습 pilot 붕괴(12-10, Isaac Lab 1024 env, Step 1, `runs/phase1/pilot`)**: 초반 스쿱 대부분이 시간 초과라 KL 이 작아
적응 학습률이 상한 1e-2 근처까지 올랐고, 20 번째 반복에서 갱신 한 번에 KL 110 → Actor 은닉층 값이 층마다 ≈ 5 배씩 커져
행동 평균이 40~140(관측은 최대 ≈ 3 으로 정상). env 가 [−1, 1] 로 자르니 모든 행동이 늘 +1 → 행동과 보상의 관계가 끊겨
되돌아오지 못했다(40 반복부터 157 까지 보상 −3.9 · 정상 이탈 5 % · 실패 90 % 고정, 검증 세 번이 끝자리까지 같음).
→ 사용자 결정: ① `NetCfg.squash_mean`(기본 켬) 행동 평균 = tanh(MLP 출력), 표본은 그 위 가우스 잡음을 env 가 자른다
(log-prob 은 자르기 전 가우스 — `ppo.py` 그대로) ② `PPOCfg.lr_max` 1e-3(·`lr_min` 1e-5). tanh 만으론 안쪽 값이 튀면 기울기가 0 이
돼 또 굳으므로 ②가 핵심. KL 조기 중단은 넣지 않았다. squash_mean 이 없는 예전 체크포인트는 `Phase1Cfg.from_checkpoint` 가 끈다.
테스트 `test_adaptive_lr_capped`·`test_actor_mean_squashed_by_tanh`·`test_old_checkpoint_cfg_keeps_unsquashed_actor`.
현황판에서 이 붕괴는 KL 한 점이 크게 튀고(로그 눈금이 아님에 주의) 학습률이 바닥으로 떨어진 뒤 모든 곡선이 평평해지는 모양이다.

## 알려진 한계
- **흙 저항 발산(core 와 같다)**: 버킷을 박은 채 레버를 바꾸면 ρ 가 110° 에 붙어 McKyes P 가 커진다(CLAUDE.md 11-25 '되돌림').
  RL 이 이걸 이용·회피할 수 있다 — torch 백엔드 스크립트 굴착에서 저역통과 저항 최대 ≈ 760 N.
- 덤프트럭에 충돌체가 없다(env 마다 방위가 바뀜). 규칙 배토의 10 cm 간격 가드가 대신 막는다.
- 터파기 오라클(터파기에서 직접 학습)은 만들지 않았다 — 사용자: 학습은 절토만.
- 규칙 기준선(`--policy rule`)의 하위는 단순하다: torch 백엔드 절토 12 개 · 최대 3 스쿱에서 충전율 0.82, 트럭 2.8 L,
  제거율 0.02(흘린 흙·과굴착이 E 를 올린다), 배토 실패·수치 실패 0. 더미에 따라 무진전 3 회로 끝나기도 한다.
