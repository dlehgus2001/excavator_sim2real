# IL/RL 연구 시도 기록

굴착기 scooping 자동화 — 시도별 방법, 결과, 실패 원인 누적 기록.

---

## 2026-05-20

### [1] IL 파이프라인 설계 및 데모 수집 환경 구축

**방법:** Behavioral Cloning (BC)
- `collect_demos.py`: 키보드 조작으로 인간 데모 수집
- obs_dim=14: joint_pos(4) + joint_vel(4) + bucket_world_pos(3) + pile_center_const(3)
- action: ARM 4 관절의 target joint position (absolute)
- 10Hz 기록 (매 6 sim steps)

**주요 설정:**
- N_BOULDERS=600, HCP pile at (4.0, -3.0)
- Drop zone: (4.0, +3.0), 반경 1.5m
- actuator: stiffness=4e5, damping=4e3, effort_sim=200000, vel_sim=5.0

**버그 수정:**
- Ctrl+C 데이터 손실 → SPACE마다 즉시 HDF5 append 저장으로 해결
- `velocity_limit_sim=None` → URDF baked 0.314 rad/s 고착 → 명시적 설정 필수

---

## 2026-05-21

### [2] 데모 수집 완료 (30 episodes)

**결과:**
- 30 episodes, 총 2,237 transitions
- reward 분포: avg=12.2, max=40 (ep21), 0개짜리 5개
- episode 길이: 평균 74 steps (7.4초 @ 10Hz)

**데이터 품질 관찰:**
- boom: 71.8% 정지 (키 안 누름)
- cab: 65.3% 정지
- stick/bucket: 19-22% 정지 (주로 사용됨)

---

### [3] BC 학습 v1 — Absolute Target

**방법:** MLP (14→256→256→4), weighted MSE, 300 epoch
- `train_bc.py`: weighted BC (reward 비례 가중치, min=0.1)
- loss: 0.032 → 0.000005 (완전 수렴)

**평가 결과:** 실패
- `eval_bc.py` 첫 실행: 관절이 허우적거림

**원인 분석:**
- eval에서 policy를 60Hz로 실행 → 데모는 10Hz 수집 → 6배 빠른 이상 동작
- `eval_bc.py`의 N_BOULDERS=100 (collect=600) → pile 모양 불일치

**수정:** eval_bc.py → 10Hz inference, N_BOULDERS=600, SETTLE_SEC=10s

---

### [4] BC 학습 v1 재평가 — Fixed Eval

**평가 결과:** 여전히 실패
- 5초까지 소량 움직임 후 완전 고착
- joint 값 고정: boom=-0.25, stick=0.19, bkt=-0.10, cab=0.10

**원인 분석 (정밀):**
- policy 예측 MAE=0.002~0.004 rad → 학습 자체는 완벽
- 문제는 action 표현: absolute target 학습
- 정지 비율: boom 71.8%, cab 65.3% → BC가 "현재 위치 유지"를 주로 학습
- bkt 출력이 JLIM 하한(-0.10) 이하로 클램핑 → 버킷 항상 완전 열림

---

### [5] BC 학습 v2 — Delta Action + Static Frame Filtering

**방법 변경:**
- action: absolute target → delta (target - current_pos)
- 정지 프레임(delta≈0) 85% 제거 (STATIC_KEEP_RATIO=0.15)
- 남은 transitions: 2,237 → ~700

**평가 결과:** 부분 개선, 여전히 실패
```
ps001-006: stick 전진 (0→0.2) ← 올바른 방향
ps007+:    stick 즉시 후퇴 + cab 회전 시작 ← 잘못된 시퀀스
ps060+:    stick=-0.713 고착, delta_stick=-0.013 지속
```

**근본 원인 — BC의 구조적 한계:**
- scooping은 순차적 phase 필요:
  `[접근] → [스쿱] → [붐 올리기] → [cab 회전] → [드롭]`
- obs (joint pos/vel + bucket pos + pile center)만으로 현재 phase 판별 불가
- BC는 obs→action을 독립 매핑: 같은 joint_pos가 "접근 중" or "귀환 중" 구분 못함
- 데이터 30개 × 74 steps = 2,237 transitions: phase별 coverage 부족
- 결론: 데모 수를 늘려도 phase 정보가 obs에 없으면 동일 현상 반복

---

### [6] 방향 전환: BC init → RL Fine-tuning (진행 중)

**전략:**
- BC policy를 RL 탐색의 출발점으로 사용
- PPO로 drop zone reward 최적화
- obs에 없는 "버킷 내 brick 수" 정보를 reward로 간접 제공

**계획:**
1. `train_rl_finetune.py` 작성
   - BC 체크포인트로 policy 초기화
   - skrl PPO 학습
   - reward: drop_zone_count + (선택) bucket_near_pile 중간 보상
2. obs 확장 검토: bucket_near_pile_bonus, in_bucket_count
3. 결과 평가: eval_bc.py 재사용 (정책 로드 경로만 변경)

**구현 (2026-05-21):**
```
scoop_tasks/
  __init__.py
  excavator_scoop/
    __init__.py                 — gym.register("Isaac-ExcavatorScoop-Direct-v0")
    excavator_scoop_env.py      — DirectRLEnv, obs=14, act=4(delta), dense reward
train_scoop_rl.py               — skrl PPO, ScoopPolicy(LayerNorm) + BC weight init
```

**환경 설계:**
- num_envs=1, decimation=6(10Hz), episode=60s
- N_BOULDERS_RL=100 (RL 속도용 축소)
- reward: exp(-dist_to_pile)×0.3 + clamp(bkt_z-1.5)×0.5 + drop_count×2.0 + smooth×0.005
- obs 정규화: BC checkpoint의 obs_mean/obs_std 그대로 사용 (skrl scaler 비활성화)

**BC 초기화:**
- ScoopPolicy 구조 = BCPolicy와 동일 (LayerNorm 포함) → 가중치 직접 이식
- `--no_bc_init` 플래그로 랜덤 초기화 비교 실험 가능

**실행:**
```powershell
& $py train_scoop_rl.py              # BC init + GUI
& $py train_scoop_rl.py --headless   # BC init + headless
& $py train_scoop_rl.py --no_bc_init # 비교용 랜덤 init
```

---

## 2026-05-22 ~ 2026-05-26

### [7] LiDAR 시도 및 포기 — 관측 설계 방향 전환

**시도:** RTX LiDAR(Ouster OS1-128)를 굴착기에 장착, 포인트 클라우드를 32×32 elevation map으로 압축하여 obs에 포함.

**문제:**
- LiDAR 시각화 자체가 동작하지 않음 (`omni.debugdraw` import 경로 오류)
  - 수정: `from omni.isaac.debug_draw import _debug_draw as _dd_mod` + try/except 래핑
- 32×32 elevation map의 근본적 한계: 3D 포인트 클라우드를 2D 격자로 압축하면 공간 구조 정보를 과도하게 손실

**결론 및 인사이트:**
> 32×32 elevation map은 의미가 없다. 적절한 3D 표현을 위해서는 PointNet 계열 아키텍처가 필요하다.
> 지금 당장 BC 성공이 목표라면, 기하학적 정보를 직접 obs로 사용하는 것이 훨씬 효율적이다.

**행동:** LiDAR 방향 포기, obs 완전 재설계.

---

### [8] Observation Space 재설계 (14D → 22D)

기존 14D obs에는 phase 정보가 없어 BC가 "지금 접근 중인지, 귀환 중인지"를 구별할 수 없었다. 22D로 확장.

**22D 구성:**
```
joint_pos(4)   boom, stick, bucket, cab
joint_vel(4)   동일 4관절의 각속도
bkt_pos(3)     버킷의 월드 좌표 (x, y, z)
pile_rel(3)    pile_center - bkt_pos (버킷→파일 상대 벡터)
drop_rel(3)    drop_center - bkt_pos (버킷→하역지점 상대 벡터)
is_loaded(1)   버킷 내 boulder 유무 (0 or 1)
prev_action(4) 직전 10Hz step에서 출력한 target joint position
```

**이전 시도 (phase one-hot)와의 비교:**
- 이전: APPROACH_DIST, LIFT_Z, DROP_DIST 임계값으로 4개 phase를 one-hot 레이블링
- 문제: 임계값을 시뮬레이션 실제 동작과 맞추기 어려움. bucket_z > 1.4m가 되어야 phase 2로 전환되는데, scooping 중 bucket은 오히려 낮아짐 → phase 레이블 오분류
- 해결: 임계값 없이 `is_loaded` binary만 사용. 물리적으로 측정 가능하고 자연스럽게 작업 단계를 구분.

> **인사이트:** 복잡한 phase one-hot보다 `is_loaded` 같은 물리적 binary 상태가 BC 학습에 더 안정적이다. 임계값 튜닝 없이 데이터에서 자연스럽게 단계가 드러난다.

---

### [9] 데모 재수집 및 BC v2 학습

**데모:** 22D obs 기준 15 에피소드 수집 (모두 reward > 0, mean=10.9, max=17)

**BC v2 핵심 변경 (vs v1):**
- action 표현: delta → 절대 joint position target (std가 0.002에서 0.3~0.6으로 증가, 학습 신호 안정화)
- obs: 22D (prev_action 포함, phase one-hot 제거)
- normalization: obs는 z-score, acts는 joint limit 기반 → 이것이 나중에 버그로 밝혀짐
- 모델: Linear(22→256→128→4) + LayerNorm + ELU + Tanh

> **인사이트:** Delta 예측은 std ≈ 0.002로 너무 작아 학습 신호가 약하다. 절대값 예측이 BC에서 더 안정적인 경우가 많다.

---

### [10] 평가 실패 — "완전 랜덤" 움직임 진단

**증상:** eval_bc_v2.py 실행 시 팔이 일관성 없이 무작위로 움직임. 어떤 단계도 완수 못함.

**진단 도구:** `debug_eval.py` 작성 — Isaac Sim 없이 실행 가능, 체크포인트와 데모 파일만 사용.

**발견된 버그: Tanh + limit-based normalization의 충돌**

```
act_mean  (limit 중점): [-0.265  0.175  1.340  0.000]
act_scale (limit 반폭): [ 0.785  1.395  1.440  3.140]

bucket 데모 실제 범위: [-0.100, 1.068]
→ limit-based 정규화 후: [-1.000, -0.189]
   Tanh 공간 [-1, +1] 중 데모가 커버하는 구간: 41%

Tanh 출력 = 0.0 (완전 중립)
→ 역정규화 → bucket target = 1.34 rad
   ← 데모 최댓값 1.068 초과. 학습 데이터에 한 번도 없던 값.
```

Bucket joint의 limit 중점(1.34 rad)이 데모에서 한 번도 방문하지 않은 영역에 있었다. Tanh가 조금이라도 0에 가까운 출력을 내면 존재하지 않는 joint 위치를 target으로 출력.

**확인:** 학습 데이터 MAE는 낮음(boom=0.0016, bucket=0.0124 rad) → 네트워크는 데모를 완벽히 암기. 문제는 eval obs와 train obs의 분포 차이.

---

### [11] 수정 — 데이터 기반 정규화 + Tanh 제거

**변경 (train_bc_v2.py → runs_v4):**
```python
# 이전 (limit 기반):
act_mean  = (JLIM_LOW + JLIM_HIGH) / 2.0
act_scale = (JLIM_HIGH - JLIM_LOW) / 2.0

# 이후 (데이터 기반 z-score):
act_mean  = acts_arr.mean(0)
act_scale = acts_arr.std(0) + 1e-6
```

모델에서 `nn.Tanh()` 제거. z-score 정규화 후 출력을 [-1, 1]에 국한할 이유가 없으며, Tanh는 데이터 분포가 중점을 기준으로 대칭일 때만 의미 있음.

체크포인트: `runs_v4/bc_v4_best.pt`

> **인사이트:** Action normalization 기준은 "이론적 관절 한계"가 아닌 "학습 데이터의 실제 분포"여야 한다. Tanh를 쓸 때는 출력 범위와 target 정규화 범위가 정확히 일치해야 하며, 불일치 시 Tanh의 대부분 구간이 훈련되지 않은 상태가 된다.

---

### [12] 재학습 후 평가 — Covariate Shift 발견

**개선:** 이제 "랜덤 움직임"은 사라짐. 팔이 일관되게 pile 방향으로 이동 (3.24m → 1.41m, 2초 내).

**새로운 문제:** pile에 1.41m까지 접근 성공 후 팔이 다시 물러나 2.15m에 영구 고착.

**원인:**
- 데모에서 pile 거리 ~1.4m 시점은 항상 `is_loaded 0→1` 전환이 일어나는 순간
- eval에서는 bucket이 정확한 위치가 아니어서 boulder를 퍼 올리지 못함 → `is_loaded=0` 지속
- `(pile 가깝고, is_loaded=0)` 조합 = 데모에 존재하지 않는 obs 분포
- 정책이 이 미지의 obs에서 학습된 궤적의 가장 가까운 상태로 끌려가 2.15m 지점에 deadlock

이것이 Behavioral Cloning의 구조적 한계인 **covariate shift**: 정책이 한 번 데모 궤적에서 이탈하면 obs 분포가 학습 분포 밖으로 나가 복구 불가능한 상태로 빠진다.

> **인사이트:** 15개 demo로는 critical scooping moment의 다양한 상황을 커버할 수 없다. BC는 데모 궤적을 암기하는 것이지 일반화하는 것이 아니기 때문에, 궤적에서 조금만 벗어나도 실패한다.

---

### [13] Open-loop 검증 — 문제 원인 분리

**질문:** "BC 정책이 잘못된 것인가, 시뮬레이션 자체가 잘못된 것인가?"

**방법:** `replay_demo.py` 작성. 정책/obs 없이 데모 action sequence를 시간순 재생.

**4단계 체크포인트:**
```
[STEP 1] 팔 추적   : max_err < 0.05 rad   → actuator 설정 정상?
[STEP 2] Pile 도달 : min_pile_dist < 1.0m  → 데모가 pile에 실제 도달?
[STEP 3] Boulder 획득: max_in_bucket > 0   → 물리/충돌 설정 정상?
[STEP 4] 하역      : drop_zone > 0         → 전체 작업 완료 가능?
```

**결과 (ep_0000, demo_reward=6):**
```
[STEP 1] max_err=0.0072 rad   ✓ PASS
[STEP 2] min_pile=0.889m      ✓ PASS
[STEP 3] max_in_bucket=5개    ✓ PASS  (t=20, pile_dist=1.65m에서 첫 획득)
[STEP 4] drop_zone=5개        ✓ PASS
```

**결론:** 시뮬레이터와 데모는 완벽하다. 문제는 순수하게 BC 정책의 covariate shift.

> **인사이트:** Open-loop 검증은 "시뮬레이터 문제 vs 정책 문제"를 명확히 분리하는 강력한 디버깅 방법론이다. 이 단계 없이 정책 튜닝에만 집중했다면 잘못된 방향으로 시간을 낭비했을 것이다.

---

### [14] Smooth Motion — 10Hz keyframe을 60Hz lerp로 연결

**문제:** Open-loop 재생이 동작하나 팔이 뚝뚝 끊기며 움직임.

**원인:** 데모가 10Hz(매 6 physics step)로 기록되었으나, 재생 시 각 keyframe을 6 step 동안 같은 target으로 고정 → 팔이 step 함수처럼 점프.

**해결:** 연속 keyframe 사이를 선형 보간(linear interpolation, lerp):
```python
for sub in range(action_repeat):
    alpha  = (sub + 1) / action_repeat   # 1/6, 2/6, ..., 6/6=1.0
    interp = act_prev + alpha * (act - act_prev)
    apply_arm(interp)
act_prev = act.copy()
```

BC eval에도 동일 적용: 10Hz 정책 출력 사이를 60Hz lerp로 연결.

> **인사이트:** 정책 주파수(10Hz)와 물리 시뮬레이션 주파수(60Hz)의 불일치는 lerp로 bridge해야 자연스러운 움직임이 나온다. 이는 실제 로봇 제어의 trajectory interpolation과 동일한 개념이다.

---

### [15] 현재 상태 및 남은 과제

**현재 성능:**
```
Open-loop  (데모 직접 재생): drop_zone=5개  ← 시뮬레이터/데모 정상
Closed-loop (BC 정책):      drop_zone=0개  ← covariate shift로 실패
```

**남은 과제 (covariate shift 해결):**

| 방법 | 설명 | 난이도 |
|------|------|--------|
| 데모 추가 (50개+) | 다양한 접근 각도/위치에서 수집 | 낮음 |
| DAgger | 정책 실패 시점에서 human이 개입, correction demo 추가 후 재학습 | 중간 |
| RL fine-tuning | BC로 초기 정책 획득 후 PPO로 fine-tune (기존 scoop_rl 인프라 활용) | 높음 |

---

## 2026-07-06 ~ 07 — 졸업 후 연구 재개

졸업논문(포스터) 마무리. 목표를 **실물 scaled excavator 자동화**로 전환
(유압 비례밸브 구동, Jetson 온보드, LiDAR/인코더). 전략: **경로 A** — joint 기반
phase 인식 + FSM(scripted)으로 빠르게 실물 자율 사이클을 만든 뒤 realizable하게 개선.

### [16] S1 — realizable perception 모듈

**동기:** 기존 obs 는 GT pile 좌표(하드코딩 상수)에 의존 → 실물 취득 불가.
LiDAR point cloud 만으로 pile 위치를 추정하는 재사용 부품이 필요.

**구현:**
- `perception.py` — `PilePerception`. world-frame box-filter segmentation →
  single-frame centroid + streaming(온라인) robust median. late-approach 오염을
  막는 freeze 로직. segmentation 은 `_segment()` 로 격리(향후 clustering 교체).
- `validate_perception.py` — GT 대비 검증.

**결과:**
- CLEAN 서브셋(pile_count 21ep): offline **+0.22±0.36s (포스터와 정확히 일치)**,
  online streaming+freeze **-0.24±0.53s (median 0.10s)** → 실시간 trigger 가능.
- FULL 51ep: centroid bias +1.5m, timing -0.6~-0.8s로 나쁨.

> **인사이트:** 포스터의 깔끔한 수치는 큐레이션된 서브셋에서만 성립. box-filter 는
> work-zone 사전지식에 의존 → 임의 현장엔 ground removal + clustering 필요.

### [17] 핵심 발견 — LiDAR occlusion (센서 배치)

접근 중 버킷이 x≈7.5 로 **센서(9,0,2)와 pile(x=4) 사이에 위치 → 팔이 pile 을 가림**.
box 가 pile 대신 팔을 잡아 centroid 가 +3m 빗나감(첫 scoop 트리거 t=6 조기 발동
vs GT t=17). arm self-filter 시 pile 점이 <50개라 부족.

> **실물 시사점:** scaled excavator LiDAR 를 **cab 상단 높이에 장착**해 arm
> occlusion 을 피해야 한다. 이번 sim 데이터의 고정 외부 센서는 가려지는 나쁜 위치.

### [18] FSM 프로토타입 — phase-gated demo replay

**개념:** 검증된 데모(ep_0044)를 detect_phases 로 4단계 자동 분할, 각 단계 primitive
를 재생하되 **전환은 시간이 아니라 감지(trigger)로**. replay 와의 차이는 이음매뿐이나,
배치가 달라지면 감지가 적응. (연속 사이클 반복도 replay 는 불가, FSM 은 가능)

**구현:**
- `fsm_controller.py` — FSMController. 트리거: Approach→Scoop = pile_dist<2.0(감지,
  LiDAR 자리), Scoop/Carry/Dump = primitive 완주.
- `validate_fsm.py` — 오프라인 전환 검증. GT-driven 이 인간 타임라인 정확 재현(17/31/52).
- `run_fsm_scoop.py` — Isaac Sim 러너(replay_demo.py 씬 기반). v1 은 GT-oracle 거리.

**sim 실행 결과 (loop=3):**
```
1차 시도:  drop 4개.  Dump 4스텝→'던지기', Carry 조기중단→운반 중 흘림.
개선:      Dump 4→12 resample(붓기), Carry 완주 후 덤프(흘림↓).
2차 시도:  drop 10개.  사이클1 =9, 사이클2~3 =+1 (WARN: not loaded).
```

> **핵심 한계 (다음 과제의 동기):** 고정 replay 는 **항상 같은 자리를 판다.** 1차에
> 그 자리가 비면 2차부터 빈 곳을 허우적(not loaded). robust 하려면 **현재 pile 형상을
> 인식해 어디를 팔지 적응**해야 함 → perception 을 trigger 뿐 아니라 **targeting** 에
> 쓰고, 나아가 학습 policy 로 전환하는 근거.

### [19] 현재 상태 및 다음 방향

**자산:** perception.py(검증됨), FSM 파이프라인(sim 자율 사이클 동작, yield 10/21).
**막힌 곳:** ① perception occlusion(센서 배치), ② 고정 primitive 의 pile 적응 불가.
**다음:** 아래 [로버스트 policy] 방향 — perception 을 obs 로 scoop env 에 통합
(센서 재배치로 occlusion 회피) → 적응형 targeting / RL policy.

---

### [20] 적응형 FSM 실험 → heuristic 천장 확인 → RL 결정

**시도:** 매 사이클 남은 pile 중심(GT)을 인식해 cab 을 그 방위로 재조준(`run_fsm_scoop.py
--aim gt`). pile depletion 에 적응하려는 heuristic.

**결과 (loop=3):**
```
사이클1 중심(4.01,-3.05) offset -0.007 → drop 15
사이클2 중심(2.74,-1.89) offset +0.038 → drop +0 (not loaded)
사이클3 중심(2.27,-1.83) offset -0.034 → drop +0 (not loaded)
```

> **핵심 인사이트:** 남은 pile 중심이 (4,-3)→(2.3,-1.8)로 ~2m 이동했으나 **방위가 아니라
> 반경(reach) 방향** 이라 cab 오프셋은 ~0. 굴착기가 파낸 자리 대신 base 에 더 가까운
> 재료가 남음 → **cab(방위) 은 틀린 knob, boom/stick(reach)+깊이가 동시 적응돼야 함.**
> 손으로 짠 heuristic 의 천장을 데이터로 확인. → **학습 정책(RL) 필요.**

**결정:** 경로 B(RL robust policy)로 전환. FSM+perception 은 발판으로 남김.

**RL 의 구조적 과제 3가지 (train_scoop_rl.py / excavator_scoop_env.py 검토):**
1. obs 가 상수 PILE_CENTER 사용 → **정책이 depletion 을 볼 수 없음**. 실현가능한
   남은-pile 요약(perception centroid+spread)으로 교체 필요.
2. reward(approach/lift)가 고정 pile 중심 참조 → **빈 자리로 유도**. 실제 재료 기준으로.
3. num_envs=1 → PPO 표본효율 최악. **병렬화(boulder 축소 + 다envs)** 필요.

**계획:** (0) 기존 파이프라인 smoke test → (1) pile-aware & realizable obs+reward 재설계
→ (2) env 병렬화 → (3) 학습·반복.

---

### [21] clean 병렬 dig env → 순수 RL 편법 → FSM/데모 유도 residual RL

**새 파일:** `dig_tasks/excavator_dig/excavator_dig_env.py`(ExcavatorDigEnv, DirectRLEnv),
`train_dig.py`(skrl PPO), `play_dig.py`(GUI+진단), `check_dig_env.py`(정착 검증).
휠 env 병렬 구조 + scoop env 물리 재사용. 증분 개발.

**증분 1~2:** 팔 reach(reward -2→+6 검증) → RigidObjectCollection per-env boulder pile
(z>0.3 ~340개, centroid≈(4,-3) 검증). prim_path 는 env 바로 아래(`env_.*/b{i}`).

**증분 3 순수 RL 의 편법 (핵심 교훈):**
- reward=담고 들어올림(n_lift). 학습은 됨(total reward −2→+558) 그러나 **시각 검증 시
  reward hacking**: ① 버킷을 pile 에 처박고 진동(부들거림), ② 버킷을 **cab(몸체) 쪽으로
  끌어와 몸체를 선반 삼아** 벽돌을 받쳐 듦 → cab 회전·하역 때 다 흘림(운반 불가).
- 손보상(curl gate, dense shaping)으로 편법 하나 막으면 다음 편법 등장(두더지잡기).
  → **손보상 누적은 틀린 방향. 데모가 아는 동작을 재사용**하기로 결정.

**결정: FSM/데모 유도 residual RL.** 데모 ep_0044 의 검증된 scoop 궤적(approach+scoop
+carry-hold)을 nominal 로 매 스텝 재생, 정책은 **제한된 보정(residual)만** 출력. RL 이
scooping 을 0 에서 발견할 필요 없음(떨림·탐색절벽 회피) → **줄어드는 pile 적응만** 학습.
obs 17D(관절+남은 pile 요약+궤적 진행), reward=n_secured 중심+jerk/residual 패널티.

**담김 판정 정정 (cavity):** 초기엔 버킷 body 원점(피벗) 구로 셌으나 실제 그릇은 피벗에서
앞0.5/아래0.75 오프셋 → **버킷 로컬 cavity 프레임**으로 검출(scoop env 와 동일). 이걸로
cab 선반 편법도 자연 배제. CURL_THRESH 는 데모(오므림 유지 ~0.91)로 0.6 보정.

**크래시 디버깅 (긴 삽질, 결론이 중요):** nominal 재생이 매 에피소드 리셋에서 CUDA
device-side assert(GpuArticulationView / index out of bounds)로 죽음. boulder 수
600→300, dump 제거, GPU 접촉버퍼 확장, boulder 속도 상한, 리셋 위치타깃 정렬 — **전부
무효.** `torch.cuda.synchronize()` 계측 + env_ids/shape 출력으로 격리:
> **진짜 원인:** reward 의 jerk 패널티 버퍼 `_prev_act = _actions.clone()` 가 어느 스텝의
> (1,4) action 을 물려받아 shape 이 (2,4)→(1,4)로 축소 → 다음 리셋의 `_prev_act[env_ids]`
> 가 범위 초과. **물리·boulder·dump·GPU 전부 무죄. 순수 버퍼 shape 버그.**
- 교훈: CUDA async assert 는 엉뚱한 곳(물리 write)에서 터진 것처럼 보임 → synchronize
  계측으로 실제 커널을 잡아야 함. 물리 현상으로 지레짐작 금지.

**수정:** jerk 를 shape-guard, 리셋에서 `_prev_act` 전체 재생성. 디버깅용 변경(600→300,
GPU/속도 상한)은 **원상복구**. 유지: cavity 검출, CURL 0.6, jerk fix, 리셋 타깃 정렬,
loaded-hold nominal(dump 는 증분 4).

**nominal 토대 확인 (GUI 600스텝, ~10 사이클, 크래시 없음):**
```
매 사이클 bkt_ang 0.91(오므림) + cav_z 0.95(들어올림) + n_secured 3~9, peak 18.
사이클마다 n_secured 들쭉날쭉(2~9) — 고정 nominal 이 pile 변화 미적응 → residual 이 채울 여지.
```
> **다음:** residual PPO 학습(train_dig.py) → 적응형 robust policy → 이후 dump 추가(증분4)
> → LiDAR realizable obs 로 교체. 관찰: 에피소드마다 pile 리셋 후 remaining 소폭 감소
> (완전 복원 여부 학습 후 확인).

---

### [22] 증분4 dump 완결 + Step 0 측정(권한·베이스라인) → 파라미터화 nominal 아키텍처 결정

**증분 4 (dump 완결):** nominal 을 loaded-hold(45 step)에서 **1사이클 완주**로 확장 —
approach+scoop+carry(끝에서 버킷 열어 쏟음)+dump. `NOMINAL_SLOW=2`로 선형보간 재샘플
(56→112 step, 실물 유압속도·물리안정·관찰성). 물리 튜닝: boulder linear_damping 0.1→1.5,
max_depenetration_velocity 1.0→0.5, friction 0.9/0.8→1.0/0.9 (과도한 흩어짐 억제).

**Step 0 = "학습 전 두 가지를 잰다"** (곡선에 속지 않으려고):

**0a — residual 의 task-space 권한** (`measure_residual_authority.py`, boulder 없이 순수 FK):
dig 정점에서 각 관절 ±RESIDUAL_SCALE 시 버킷 cavity 변위 —
```
stick ±0.10rad → reach 0.40m   boom+stick → ±0.45m(양방향 0.90m)
cab ±0.12rad → 0.42m(방위, reach 아님)   bucket 0.08m   boom 0.06m(+수직 0.19m)
```
> **결론:** residual reach 권한 ≈ ±0.45m = full depletion 필요량(~2m, [20])의 **~1/4**.
> 가장 큰 값 cab 0.42m 은 방위라 무용([20]과 동일). **residual 만으론 최종 목표로 가는
> 경로가 없다** — "과제를 작게 잡기"는 버려질 중간물이 됨 → **파라미터화 nominal 필요.**

**0b — nominal-only(residual=0) 베이스라인** (`baseline_nominal.py`, 결정론적 env):
- 최초 deposited **67±41(max134)** — 버킷 최대적재 ~30 인데 하역 67은 불가 → **scatter 가
  지표 오염**(drop존에 흘러든 pile 오검출).
- **지표 수정:** "한 번이라도 버킷에 실려 들려 올라갔던(ever-carried) boulder 만 하역 인정"
  = `n_delivered`. 보상도 deposited→delivered 로 교체. 재측정 **delivered 32.8±16.2**
  (≈secured 32.6, 실린 건 거의 다 도달). 오염 ~34 제거.
> **베이스라인-먼저의 성과:** 이 수정 없이 학습했으면 PPO 가 "깨끗한 하역"이 아니라
> **drop존으로 밀어내기(scatter-hacking)** 를 최적화했을 것. → 학습 성공 기준 = **delivered 32.8 넘기.**

**핵심 관찰 — 물리 chaos 바닥이 크다:** 0b 는 **고정 seed** 였는데도 σ=16.2(μ의 49%).
depletion 변동 없이 나온 σ 이므로 **거의 전부 감축불가 물리 non-determinism/chaos**.
secured(pour 이전)도 σ=15 → chaos 가 **scoop 접촉 자체**에 있음.
> **함의:** ① CRN(paired)이 완전 상쇄 못 할 수 있음(chaos 가 초기조건 아닌 dynamics). ②
> delivered 지표가 0.7m 구 경계 민감. → **분산 분해(repeat vs cross-env vs cross-depletion)
> 를 파라미터화 구현보다 먼저** 측정해야 Step 2 판정이 성립. repeat 작으면 CRN 산다;
> repeat 크면 지표를 덜 민감하게(질량·히스테리시스) 하거나 k_max 로 신호를 chaos 위로.

**아키텍처 결정 (명시적 기록):** nominal 을 **굴착점 (r,θ)로 파라미터화**.
- θ: cab 오프셋(approach/scoop) → carry/dump blend 0 (= FSM aim).
- r: [Δboom,Δstick] 를 **0a Jacobian 2×2 선형해**로 구해 dig 점을 반경 이동(IK 불필요, 1차).
- target dig 점 = pile centroid (GT→perception). → **perception→dig점→retarget→residual**
  이 곧 최종 시스템. residual(±0.45m)=선형 retarget 의 비선형 잔차·미세 적응.
- **retarget 정확도 측정 필수**(Δr 명령이 dig 점을 Δr 옮기는지, 0a 식 measure-first).

**방법론 동결 (학습 전에):**
- 평가 프로토콜 파일로 박제: 고정 eval seed 목록, **paired CRN**(baseline·policy 동일 seed),
  seed별 delta bootstrap/paired 검정, N. (학습 후 결정 금지 — 사후 유리 기준 회피.)
- obs 노이즈: **학습=CLEAN(+0.22±0.36s), 평가=FULL(centroid+1.5m) 스트레스** → perception
  교체 시 절벽 방지.

**신규 파일:** `measure_residual_authority.py`(0a), `baseline_nominal.py`(0b).
env 변경: nominal dump 포함+SLOW, deposited→delivered(ever_carried), DROP/DEPOSIT 상수.
> **다음:** (Step 0.5) 분산 분해 측정 → (Step 1) 파라미터화 nominal + pile seed 랜덤 +
> near-side depletion k~U(0,k_max) + obs 노이즈 + eval 프로토콜 파일 → 랜덤 env nominal
> 베이스라인 재측정 → (Step 2) residual PPO, delivered 로 baseline 초과 판정.

---

## 2026-07-21 — excavator_v2 (Isaac Sim 6.0.1 후속 레포)

### [23] view_demo.py 첫 실행 — 버그 3개, 그중 하나는 v1 이 두 번째로 밟은 함정

**목표:** CP1 이후 처음으로 시뮬을 돌린다. ep_0044 를 Isaac Sim 6.0.1 에서 open-loop
재생해 **① 관절 추종오차 ② FK 가 시뮬 프림과 일치하는가**를 숫자로 확인. v1 의 [13]
open-loop 검증(시뮬 문제 vs 정책 문제 분리)을 6.0.1 에서 다시 세우는 작업.

**첫 실행은 죽었고, 고친 뒤에도 숫자가 거짓이었다. 원인을 관절별로 분해**
(`sim_isaac/diag_tracking.py` 신규 — 한 자세를 정착시킨 뒤 관절별 (타깃-실제), base
자세, FK-vs-시뮬 tip 을 각각 출력)**해 셋을 격리했다.**

**버그 1 — 6.0.1 action API.** `SingleArticulation` 에 `set_joint_position_targets`
가 없다(첫 실행 크래시). 위치 타깃은 `apply_action(ArticulationAction(joint_positions=))`
로만 준다. `_bootstrap.load_api()` 에 ArticulationAction 사다리 추가.

**버그 2 — 드라이브 단위 57.296배 (핵심).** rad 기준 stiffness 4e5 / max_vel 5.0 을
USD 에 그대로 써 넣었더니 `dof_properties` 가 stiffness 2.29e7 / **maxVelocity
0.0873 rad/s** 로 되읽었다. **회전 드라이브 속성은 도(degree) 기준**이고 dof_properties
는 라디안으로 읽는다. 즉 관절이 **5°/s 로 묶여** 데모를 못 따라갔다.
```
              USD 기록(deg 기준)   Isaac 읽음(rad 기준)
stiffness  x  /57.296       ->     쓴 값의 57배로 보임
maxVel     x  *57.296       ->     쓴 값의 1/57 로 묶임
```
> **v1 이 두 번째로 밟은 함정.** USD 원본 maxJointVelocity 17.99 는 **deg/s** = 0.314
> rad/s — RESEARCH_LOG [1] 의 "URDF baked 0.314 rad/s 고착"과 **정확히 같은 값**이다.
> CLAUDE.md 에는 "17.99 rad/s 이므로 고착 버그 없다"고 적혀 있었다. 버그는 사라진 적
> 없고 단위 오독이었다. `set_arm_drive_gains` 가 이제 변환(강성·감쇠 ÷57.296, 속도
> ×57.296)을 담당하고, 인자는 전부 rad 기준으로 받는다.

**버그 3 — base 낙하.** base_link 를 v1 씬 높이 1.435 m 로 올렸으나(USD 기본 0.60 m)
USD 루트가 바퀴로 선 free base 라 공중에서 낙하 — 4 초에 0.84 m 까지 내려앉고 기울었다.
FK 는 고정·수평 base 를 가정하므로 FK 오차 0.6 m 는 전부 여기서 나왔다.
`pin_base_to_world()` 로 월드에 FixedJoint. **주의:** 월드쪽 로컬 프레임(LocalPos0/Rot0)
을 base 현재 자세로 채워야 한다 — 비우면 PhysX 가 원점으로 끌어당겨("disjointed body
transforms ... snap") 관절이 한계 밖으로 찢어진다(bucket 하한 -0.1 을 넘어 -2.2 까지).

**단위 수정 후 남은 오차는 중력 처짐 — 강성 스윕으로 재측정** (속도 한계 아님을 먼저
확인: 데모 최대 요구 1.35 rad/s < 5.0 이라 캡 미접촉):
```
stiffness   추종 평균   최대
4.0e5       0.214      0.446 rad
1.0e6       0.071      0.172
4.0e6       0.029      0.118
1.6e7       0.008      0.020   <- 채택 (기준 0.05 미만의 가장 무른 값)
6.4e7       0.007      0.036   (더 굳혀도 최대오차는 되레 나빠짐)
```
`interface.DRIVE_STIFFNESS` 4e5 → **1.6e7**, DAMPING 4e3 → 2.5e4(감쇠비 유지). 근거
표를 상수 주석에 함께 박음. v1 의 "4e5 로 최대 0.0072 rad"([13] STEP1)은 이 씬에서
재현되지 않는다 — Isaac Lab actuator 와 우리 USD 직접기입의 차이로 추정.

**최종 (셋 다 고친 뒤, 56 step open-loop):**
```
관절 추종오차   평균 0.0082  최대 0.0197 rad   (판정 기준 0.05 미만)
FK vs 시뮬      평균 0.0001  최대 0.0003 m
tip 범위        r 2.76~7.52,  θ -48.1°~+46.0°,  z 0.25~1.35
```
tip 범위가 CLAUDE.md 의 ep_0044 실측 포락선(r 2.70~7.54, θ -49.3~+46.6°, z 0.14~1.43)과
일치. **FK 가 기록된 데모뿐 아니라 시뮬레이터 프림과도 0.0003 m 로 맞으므로 운동학이
시뮬레이터에 대해서도 확정됐다.**

> **인사이트 1 — 단위는 물리 gap 으로 위장한다.** 이걸 모르고 CP2 를 했다면 "기어가는
> 로봇"에서 파라미터화 곡선을 뽑아 "파라미터가 더 필요하다"는 **틀린 결론을 데이터로
> 확신**했을 것이다. Sim2Real 에서 위험한 건 gap 이 아니라 gap 의 출처를 모르는 것.
> 실기에서 안 될 때 "흙이 달라서"인지 "단위를 틀려서"인지 구별 못 하면 못 고친다.
> → 층마다 숫자로 못을 박고 올라가는 이유. v1 [13] 방법론의 재확인.

> **인사이트 2 — CLAUDE.md 의 확정값도 의심 대상이다.** "17.99 rad/s 고착 없음"은 프로브
> 실측으로 적힌 "확정 사실"이었는데 단위 오독이었다. 되읽은 숫자의 **단위를 항상 같이
> 적을 것**(dof_properties=rad, USD 회전 드라이브=deg).

**정직하게 남길 것:** base 고정은 **검증용 지그**다. 실제 굴착 반력에 의한 기체 들썩임·
기울어짐은 실기에서 진짜 중요한 현상이며, 지금은 운동학/드라이브만 보려고 묶어둔 것.
나중에 반드시 푼다. 그리고 **눈으로 본 검증(GUI)은 아직** — 숫자만 봤다.

**신규/변경:** `sim_isaac/diag_tracking.py`(신규). `_bootstrap.py`(ArticulationAction,
단위 변환, `pin_base_to_world`, `align_base_z`). `view_demo.py`(apply_action, base 정렬·
고정, 게인 스윕 플래그). `interface.py`(DRIVE_STIFFNESS/DAMPING, 단위 주석). CLAUDE.md
(17.99 정정, 드라이브 게인·base·action API 항목).
> **다음:** CP2 파라미터화 — ep_0044 에서 굴착 동작을 파라미터 k 개로 유도.

---

### [24] CP2 착수 — tip RMS vs k 곡선. 깨끗한 무릎은 없다(그게 결과다)

**질문:** ep_0044 굴착 동작을 몇 개의 파라미터로 재생성할 수 있는가. 관절 궤적 q(56,4)
를 k 파라미터로 재구성 → FK → 원본 tip 과 RMS(m). k 를 키우며 무릎을 찾는다. 남의 수식
없이 데이터가 답하게 한다. 기준 동작 = obs joint_pos (FK 가 기록 tip 과 잔차 2.7e-6 m).

**신규 파일:** `excavator_core/trajectory.py`(순수 numpy, Jetson 공유) — 세 파라미터화 계열
(keyframes=균등웨이포인트+lerp, dct=저주파 계수/관절, pca_joint=관절공간 주성분) + `tip_rms`
지표 + `sweep` + kneedle 무릎검출. `tools/param_sweep.py` — 곡선 생성·표·임계도달·CSV.
test_core +2 (8/8). golden rule 유지.

**결과 (tip RMS, cm):**
```
관절공간 분산 스펙트럼 PC%: [63.7 34.8 1.2 0.2]  누적 [63.7 98.5 99.8 100]

joint/keyframes:  k=2..20  →  416 → (k6)63 → (k12)18 → (k20)13 cm   임계 10cm 도달 못함
joint/dct:        k=1..24  →  356 → (k6)41 → (k11)14 → (k24)4.8 cm  5cm@k=23
joint/pca_joint:  k=1..4   →  192 → (k2)36 → (k3)27 → (k4)0.0 cm
task/dct(직접):   k=1..24  →  338 → (k6)51 → (k11)16 → (k24)4.8 cm  ≈ joint/dct
```

**발견 1 — 분산 98.5% ≠ tip 정확도.** PCA 2성분이 관절 **분산**은 98.5% 담지만 그 재구성의
**tip 오차는 36 cm**. 3성분도 27 cm. 남은 1.5% 분산(PC3/4)이 tip 에선 큰 오차다 — tip 이
관절의 비선형 함수라, 붐이 7.5 m 뻗은 자세에서 작은 관절 분산이 큰 tip 변위가 된다.
> CLAUDE.md 의 "PC 2개=98.5% → 4-DOF 가 사실상 2D" 는 **분산 기준으로만 참**이다.
> 정확도 기준으로는 2 선형모드로 36 cm 가 남는다. 지표를 먼저 의심하라는 습관의 실례.

**발견 2 — 깨끗한 무릎이 없다.** 어느 계열도 cm 급 공차에서 급격한 elbow 를 안 만든다.
곡선이 완만히 내려갈 뿐(356→41→14→5 cm). kneedle 이 찍는 k=11~12 는 약한 굴곡이고,
10 cm 아래로 가려면 16+ 계수가 든다. **동작이 본질적으로 풍부하다**(tip 경로 20 m,
접근→관입→끌기→들기→선회→하역 한 사이클).

**발견 3 — task공간 파라미터화도 공짜가 아니다.** tip 경로(T,3)를 직접 파라미터화해도
(task/dct) 관절 파라미터화(joint/dct)와 거의 동일(k=6 둘 다 41/51 cm, k=24 둘 다 4.8 cm).
어려움은 관절 비선형성이 아니라 **공간 곡선 자체의 복잡도**다. 관절↔task 표현 선택으로는
파라미터를 못 줄인다.

**해석 — 왜 무릎이 없나 (다음 가설):** 전역 기저(global DCT/PCA)로 **사이클 전체를 한 번에**
맞추는 중이다. 굴착은 국면(phase)이 뚜렷하고 각 국면은 개별적으로 단순할 수 있는데,
이어 붙이면 전역 기저엔 고주파로 보인다. → **구간별(piecewise) 파라미터화**로 P 국면 ×
소수 웨이포인트면 같은 정확도를 훨씬 적은 파라미터로 담을 수 있다는 가설. 이때 무릎이
생기는 **국면 수 P** 가 "굴착은 몇 개의 primitive 인가"의 정직한 답이 된다. CLAUDE.md 의
미해결 "국면 경계" 문제와 정확히 만나고, v1 FSM/primitive 노선의 데이터적 근거가 된다.
> **또 하나 의심할 것:** 고k 잔차가 실제 굴착 조작인가 사람 조이스틱 노이즈인가.
> obs joint_pos 2차차분 RMS 0.0247 rad — 무시 못 할 스텝간 떨림이 있다. 잔차가 노이즈면
> ~8 파라미터 gross 동작이 곧 "굴착"이고 그 아래를 좇는 건 노이즈 적합이다. 구간별
> 분석과 함께 판별해야 한다.

**신규 파일:** `excavator_core/trajectory.py`, `tools/param_sweep.py`, `runs/param_sweep.csv`.
> **다음:** (a) 국면 분할 → 구간별 파라미터화로 무릎/국면수 P 측정. (b) 고k 잔차의
> 노이즈 여부 판별(예: 데모 여러 개 있으면 재현되는 성분만 신호). (c) 곡선 시각화.

---

### [25] 주행 시도 — v1 USD 는 굴러가는 기계가 아니다 (정적 굴착 플랫폼)

**목표:** 실물(Fumotec) 도착 전, 바퀴로 세워 주행 + 작업하는 자동화를 sim 에서 준비.
view_demo 는 base 를 월드에 고정한 지그였는데, 주행은 정반대 — 고정을 빼고(USD 가 이미
fix_base:false) 바퀴 4 개에 속도 드라이브를 걸어 굴린다. 좌/우 차동 = skid-steer(궤도차 조향).

**신규:** `sim_isaac/drive_base.py`(GUI 키보드 주행 / headless 시퀀스+숫자검증),
`_bootstrap.set_wheel_drive_gains`(속도 드라이브, stiffness 0, 단위변환 동일),
`disable_link_collision`, `sim_isaac/diag_drive.py`(접지·질량·기울기 진단).

**1차 실행 — 바퀴는 명령대로 도는데 기체는 안 움직임:**
```
바퀴속도 좌+12 우+12 rad/s (명령대로)  BUT  수평이동 0.00 m,  방위변화 0°,  기울기 10°
```
진단(diag_drive)으로 격리: **base_link(8 톤 섀시) 콜라이더가 바퀴 밑바닥까지 내려와
배(belly)로 지면에 주저앉음** (belly 콜라이더 최저 z≈0.001 = 지면). 바퀴가 하중을 못 받아
헛돈다. 질량: base 8000 / cab 3000 / boom·bucket 300 / stick 200 / 바퀴 각 20 kg.

**belly 콜라이더 끄니 굴러감:**
```
수평이동 10.73 m,  방위변화 -12°,  바퀴속도 부하로 12->9.6 (실접지)   그러나 여전히 기울기 11°
```

**남은 11° 기울기의 정체 — 순수 pitch, 뒤로 넘어감:**
```
diag: roll +0.0°  pitch -11.2°  (좌우 대칭, 앞뒤로만 기욺)
뒤 바퀴 bl/br 축 z=0.470 (콜라이더 접지),  앞 바퀴 fl/fr 축 z=0.984 (콜라이더 0.43 m 공중)
```
URDF 상 네 바퀴 모두 base 기준 z=-0.365 로 **수평 대칭 장착**(장착 문제 아님).
base_link 관성 CoM = **(-0.50, 0, 0.10)** — 뒤쪽(카운터웨이트). 짧은 축거(±1.3 m)에
뒤로 쏠린 무게 → **뒤 바퀴 2 개로만 서고 앞은 들림.** 실물 굴착기가 전장 궤도를 쓰는
바로 그 이유(뒤 CoM 을 긴 접지면으로 받친다)를 4 바퀴 모델이 못 한다.

> **결론:** v1 USD 는 **실물 크기의 카운터웨이트 정적 굴착 모델**이다. 바퀴 4 개는 장식에
> 가깝고(20 kg, 앞뒤 접지 불일치) 주행용으로 만들어지지 않았다. belly 를 끄면 "굴러가긴"
> 하나 11° 뒤로 누운 채다 — 팔 FK(수평 base 가정)·센서 장착이 다 오염된다. 그리고 **실물
> PC-490 은 애초에 궤도차다.** 이 모델을 굴리려 수술하는 건 곧 버릴 대상에 투자하는 것.

> **인사이트:** "바퀴가 명령대로 도는데 안 움직인다"는 제어 버그처럼 보였지만 원인은
> **콜라이더 기하**였다. drive_base 스크립트·드라이브·단위는 전부 정상 — 숫자(이동 0 +
> 바퀴 정상회전 + belly 접지)가 모델 기하로 범인을 몰았다. v1 습관(지표를 먼저 의심)의 실례.

**결정 대기(사용자):** ① 이 tilted 바퀴 프록시를 그대로 dev 플랫폼으로 수용,
② 축거 확장/휠 재배치로 세우는 USD 수술, ③ 실물 궤도 모델을 도착 후 제대로,
④ 굴착=고정base / 주행=별도 단순 이동체로 분리. drive_base 하네스는 어느 쪽이든 재사용.
> **다음:** 방향 확정 후 진행. 스크립트·드라이브·검증 하네스는 완성돼 재사용 가능.

**정정 (같은 날, 사용자 GUI 주행 피드백 + tuck 자세):** 사용자가 4.5 에서 이 모델로 주행이
잘 됐고 주행 RL 도 했다고 확인 → [25] 의 "주행 불가" 는 과했다(4.5→6.0.1 마이그레이션 차이).
그리고 **11° tilt 의 진범은 팔 자세였다.** 주행 시작자세를 뻗은 [0.40,0.60,1.00] 에서
접은 [0.30,0.70,2.00](FK 로 tip 지면 위 ~1.9 m 확인)으로 바꾸니:
```
belly 콜라이더 off + tuck 자세:  기울기 0.00°,  수평이동 17.2 m,  선회 -22°  (headless)
```
뻗은 팔+바닥에 닿은 버킷이 기체를 뒤로 눕히던 것(사용자가 본 "bucket 껴 있음"이 tilt 의
원인). 팔을 접으니 CoM 이 축거 안으로 들어와 **네 바퀴로 수평 주행.** → v1 USD 는 belly
콜라이더만 끄고 팔만 접으면 6.0.1 에서 **수평으로 잘 굴러간다.** ([25] 결론 완화)

**drive_base 업데이트:** 전관절 텔레옵으로 확장. 조작은 v1 collect_demos_v2 계승 —
팔 Q/E·W/S·A/D·U/O (증분 위치, 폴링), 주행은 충돌 회피 위해 방향키로 이동. (GUI 키보드는
사용자 검증 대기 / headless 주행은 확인됨.)

**추가 튜닝 (사용자 GUI 피드백 반영):**
- 방향키 좌/우 선회 부호 뒤집음, 키보드 속도 1/3 (전진 spin 4, 팔 증분 ÷3).
- 조명: `add_dome_light`(돔+방향광) — standalone 씬이 어두워서. 지면·바퀴 마찰 상향.
- **선회 물리 발견:** skid-steer 제자리 선회는 **마찰이 높을수록 나빠진다**(측정: 마찰 2.0
  → 바퀴 stall, 방위 -0.9°; 마찰 1.0 → -22°). 제자리 회전은 네 바퀴가 옆으로 긁혀야(scrub)
  하는데 고마찰이 그 lateral slide 를 막는다. 토크 5배(1e6)도 무효 → 토크 아닌 마찰 문제.
  해법: 마찰 1.2(적당) + **전진/선회 속도 분리**(`--turn-spin` 10, 전진 4) 로 scrub 손실 보상.
  근본적으로 4바퀴는 완전 제자리회전 구조가 아님(접지·들뜸) — particle 바닥이면 완화. 보류.

### [26] 센서 기반 — sim2real 계약 + IMU + 관절 엔코더 (관절+IMU 착수)

**아키텍처 결정 (핵심):** 센서마다 하드웨어 중립 **계약**을 `excavator_core` 에 정의하고
sim(Isaac)·실물(Jetson)이 같은 형식을 채운다. 그 아래 모든 처리는 센서가 아니라 계약을
본다 → 파이프라인을 sim 에서 검증, 실물에선 리더 층만 교체(Orin Nano 는 같은 core 를 실제
센서로 돌리는 컴퓨터일 뿐). 골든 룰(3층 분리)의 센서 확장.

**신규 파일:**
- `excavator_core/sensors.py` (순수 numpy) — 계약 `JointState`(q,qd,t; AS5048A 대역)/
  `ImuReading`(accel,ang_vel,quat,t; ICM-42688-P 대역)/`SensorFrame` + 해석 헬퍼
  (`imu_gravity_ok`, `imu_tilt_deg`). 단위·프레임·관절순서 규약 고정.
- `sim_isaac/sim_sensors.py` — Isaac→계약 리더 층. `read_joints`, `ImuSim`.
- `sim_isaac/read_sensors.py` — 검증 러너 (정지→전진→선회, 계약으로 읽어 sanity+npz 로그).
- `sim_isaac/probe_sensors.py` — IMU API 탐침.
- test_core +2 (10/10).

**Isaac 6.0.1 IMU API 실측:** 4.5 의 `omni.isaac.sensor.IMUSensor` 는 없다. 6.0.1 은
`isaacsim.sensors.experimental.physics.{IMU, IMUSensor}`. 생성 `IMUSensor(IMU.create(path,
translations=[[x,y,z]]))`, 읽기 `get_data()` → `{linear_acceleration, angular_velocity,
orientation(wxyz), time}`. 프림 생성은 reset 전, 읽기는 reset 후.

**검증 (headless, 300 프레임):**
```
정지: |accel| 9.81 m/s²(중력 정확), 각속도z ~0, 기울기 0.1°
전진: |accel| 9.98, 기울기 5.4°
선회: |accel| 10.92, 각속도z 0.117 rad/s(회전 감지), 기울기 22.5°
관절 300프레임 전부 한계 내.  판정: 계약이 물리와 일치 = OK.  npz 저장(t,q,qd,accel,ang_vel,quat).
```
> **교차검증:** IMU 가 선회 중 기체 들뜸(22.5°)을 측정 — 사용자가 눈으로 본 "선회 시 충돌·
> 들뜸"을 센서가 숫자로 재현. 눈↔센서 일치.

> **다음:** (a) GUI 로 라이브 센서 스트림 사용자 관찰. (b) 다음 센서 — D435if 카메라
> (CP3, 시간제약) → depth·가시율, 이어서 2D LiDAR + gridmap(CP5).

**drive_base 라이브 센서 HUD 추가:** 수동 텔레옵 중 IMU 4개(base/boom/stick/bucket) 각속도를
한 줄로 실시간 표시(`--hud-hz`). 관절 움직이면 해당 링크(+하류) ω 가 뜬다 — 사용자가 각 IMU
반응을 눈으로 확인. 실물 IMU 는 1개(버킷)지만 검증·배치근거용으로 4개.

**AS5048A 확인 (사용자 질문):** AS5048A 는 **위치(절대각)만** 측정, 속도 레지스터 없음
(그건 AS5047 계열). qd 는 호스트에서 각도 미분(노이즈). → 계약의 qd 는 sim=엔진 직접값 /
실물=미분 파생(노이즈)로 **채워지는 방식이 다르다**. 나중에 sim qd 도 미분+노이즈로 실물화 고려.

### [27] CP3 착수 — D435if 카메라 + depth, cab_top 첫 캡처

**Isaac 6.0.1 Camera API 실측:** `isaacsim.sensors.camera.Camera`. 생성
`Camera(prim_path, position, orientation, frequency, resolution)` → `initialize()` →
`add_distance_to_image_plane_to_frame()`. 읽기 `get_rgb()`(H,W,3 uint8)/`get_depth()`(H,W f32).
FOV 는 `set_focal_length`+aperture 로, `set_clipping_range` 로 거리. headless 도 렌더됨.

**신규:** `excavator_core/sensors.py` 에 `RgbdFrame`(rgb,depth,fov + coverage/valid_mask).
`interface.py` 에 D435if 사양(CAM_DEPTH_FOV 87×58, RANGE 0.3~3 m, 장착후보 3곳). ⚠️ **스케일**:
v1 USD 는 실물크기라 유효거리를 ×14.5 환산(≈4.35~43.5 m)해 클리핑 — **FOV(각도)는 스케일
무관**. `sim_sensors.D435ifSim`(사양대로 세워 RgbdFrame). `sim_isaac/capture_camera.py`,
`probe_camera.py`.

**cab_top 첫 캡처 (검증 + 이미지):**
```
FOV 실측 87.0° × 50.8°  (가로 정확 / 세로는 목표 58 보다 좁음 — 아래 캘리브 TODO)
depth 4.35~20.3 m 클리핑,  커버리지 94.4%.  버킷·팔·지면 다 보임.
depth 이미지: 팔/버킷 근거리 밝게, 지면 그라데이션, 위·아래 검은띠=유효거리 밖 클리핑
→ D435if 유효거리 거동 정확 재현.
```
> **캘리브 TODO:** vFOV 가 87:58 종횡비 해상도(822×480)에서도 Isaac 이 50.8° 로 보고
> (기하식은 58 예측, ~7° 계통 오차). 정사각픽셀 처리 방식 확인 필요. hFOV 는 정확.

**near 클리핑 버그 (사용자 관찰로 발견) — CP3 의 핵심 함정.** 초기엔 렌더 near clip 을
유효거리 4.35 m 로 뒀더니 **카메라 4.35 m 안의 기계 구조가 렌더에서 통째로 사라져**
버킷만 "공중에 떠 보였다"(사용자: "일부만 보이고 일부는 없는 것처럼"). 이러면 가까운 팔이
뒤 굴착영역을 **가리는 걸 못 잡아 가시율 과대평가**. → 수정: **렌더 near 를 0.05 로(전부
그림)** + depth 만 유효거리로 소프트웨어 마스킹. 그러니 진짜가 드러남 — 후보 위치들이
카메라를 붐 뒤/기계 중심에 둬서 **기계 자신이 굴착영역을 가린다**(커버리지 94→59 / 70→26 /
49→**0**%). 이게 바로 CP3 가 푸는 문제(v1 [17] 팔 occlusion 교훈)이고, near-clip 이 그걸
숨기고 있었다.
> **인사이트:** 이상화 클리핑이 물리를 숨긴다. occlusion 측정은 **전부 렌더**하고 센서 범위는
> 값 마스킹으로 분리해야 한다. 사용자의 "왜 일부만 보이지"가 아니었으면 잘못된 가시율로 CP3 판정할 뻔.

**가시율 측정 완성 (`camera_visibility.py`):** ep_0044 한 사이클, 카메라를 cab 에 리지드
부착(θ_cab 로 매 프레임 world pose 계산), 굴착영역=파는 발자국 지면격자(144점), 매 프레임
Isaac world→pixel 투영 + 렌더 depth 로 **가림 검사**. 인식 필요 구간=is_loaded==0(파일 접근·굴착).
```
후보            인식최저   인식평균   전사이클평균
cab_top          0.0%     46.5%      32.9%   <- 최선
counterweight    0.0%      8.1%      10.1%
boom_base        0.0%      0.0%       0.8%
```
> **결과:** cab_top 이 압도적(인식평균 46.5% vs 8% vs 0%). 단 **하드 최저(min)는 셋 다 0%** —
> 접근 초기 cab 이 파일 쪽으로 아직 안 돌았거나 팔이 순간 가리는 **전이 프레임** 때문. min 이
> 변별을 못 하니 여기선 평균/중앙값이 실질 지표. CLAUDE.md 의 "최저값" 기준은 전이 순간에
> 과민 → 지표 정의(퍼센타일? 인식창 더 좁힘?) 재고 필요.
> **한계:** cab_top 도 최고 ~46% — 붐이 굴착영역을 많이 가린다. → **붐을 우회하는 위치**
> (cab 측면 오프셋/전방 고위치)로 스윕해 가시율을 올려야. 후보 위치는 [TODO] 대략값.
> **다음:** 최선 후보 주변 위치 스윕(실기 장착 가능 지점 반영) → gridmap(CP5).

### [28] Sim2Real 자율 루프 골격 — 정책 하나, 껍데기 둘 (`PROCESS_SIM2REAL.md`)

**동기(사용자 지시):** 방향이 Sim2Real+자동화이니 프로세스 하나를 세워 검증하고 보고.
내일 이걸 놓고 방향 판단. → 조각(운동학·센서계약·궤적·sim하네스)은 다 있는데 **꿰는 실**이
없었다. 그 실 = 센서→판단→명령 닫힌 루프. 이번에 골격을 짓고 **Isaac 없이** 검증했다.

**아키텍처 (골든 룰의 자연스러운 귀결):** 판단은 `excavator_core` 순수 파이썬 한 곳,
sim/실기는 센서 계약을 채우고 명령을 받는 껍데기. `excavator_core` 가 Sim2Real 의 **불변
부분**이고 `test_no_isaac_imports` 가 경계를 자동으로 지킨다. 신규 4모듈:
- `estimator.py` — 계약(SensorFrame) → `RobotState`(FK tip·원통좌표·버킷피치·IMU기울기).
  카메라는 아직 안 씀(관절+IMU). gridmap 서면 파일 (r,z) 추정을 여기 붙인다.
- `controller.py` — `ValveModel`(max_rate·deadband) + `JointController`. **CP4 의 seam** —
  실기 밸브 계단응답으로 교정만 하면 되는 자리.
- `planner.py` — ep_0044 재타겟. **팔 채널=데모 그대로**(학습된 굴착 shape), **cab=목표
  방위로 교체**. 원통좌표로 보면 cab=방위/팔=(반경·높이)라 이 분리가 깨끗하다.
- `agent.py` — 국면 상태기계(APPROACH→SCOOP→SWING→DUMP). **Sim2Real 척추**,
  `step(SensorFrame)→명령`. 실기서 한 글자도 안 바뀐다.

**닫힌 루프인 이유(맹목적 재생 아님):** 국면 전이를 **추정 상태로 게이팅** — 버킷이 실제로
말리고(피치>0.6) tip 이 들려야(z>1.0) SWING 으로 넘어감. 드라이브가 못 따라가면 여기서
막혀 드러난다. 안전: IMU 기울기>8° → abort. 적재센서 없음(실기도) → 버킷 말림으로 추정.

**검증 (Isaac 없이, `tools/auto_dig_rollout.py` — 논리를 물리보다 먼저):**
```
데모 방위 재현:  56스텝 완료, approach→scoop→swing→dump 순서, 스쿱 관입 방위-49.3°(목표-46.4°)
재타겟(0°,120°): 56스텝 완료, 스쿱 방위-2.9°(목표0°), 하역 방위+118.5°(목표120°)  ← 방위 재타겟 동작
안전:            기체 10° 기울임 → 즉시 abort
```
방위 ~3° 편차 = 팔 측방 오프셋 p_boom.y=-0.138, 기하적으로 정확(버그 아님).
`test_core.py` **10→17 통과**(estimator/controller/planner/agent 회귀 7개). 자동화 회귀는
`test_agent_completes_cycle_isaacless`.

**신규 sim 하네스:** `sim_isaac/auto_dig.py` — 같은 agent 를 Isaac 에 감쌈. 매 제어스텝
시뮬 달성관절 읽기→계약→agent→apply_action, **루프를 sim 물리로 닫음**. 문법·계약 검증됨,
Isaac 실행은 사용자 몫(습관: `C:\isaacsim\python.bat sim_isaac\auto_dig.py`).

> **CP 연결:** CP4(밸브 seam) 자리 생성, CP5(gridmap) 소비자 확정, CP2 의 느슨한 실을
> 실용적으로 매듭(국면4+방위2 로 재타겟, 동작은 데모 유도).
> **열린 질문(내일 판단):** ① 반경 재타겟은 gridmap 의존 — gridmap 먼저 vs 방위-only sim 굳히기.
> ② 국면 게이트 문턱 sim 스윕으로 관용범위 볼까. ③ CP3(카메라 위치)와 이 루프 중 굴착기
> 도착 전 우선순위. → `PROCESS_SIM2REAL.md` 에 전체 프로세스 정리.

**사용자 확인(2026-07-28):** `auto_dig.py` 를 Isaac 에서 실행 — **닫힌 루프가 sim 물리에서
잘 움직임**(드라이브 추종 OK, 국면 게이트 열려 완주). 정책 로직이 이상화 plant 뿐 아니라
실제 드라이브에서도 돈다. → 다음 갈래로 **인식→목표 브리지(CP5)** 선택.

### [29] CP5 gridmap — 인식이 "어디를 팔지"를 정한다 (인식→목표 폐루프)

**동기:** [28] 의 자율 루프는 돌지만 pile_xyz 를 **손으로** 넣어준다 = 스크립트 재타겟이지
자동화가 아니다. 카메라가 파일을 보고 스스로 목표를 정하게 해야 진짜 자동화. 그리고
gridmap 은 순수 core라 **실기 D435if 로도 그대로** 돈다 = Sim2Real 레버리지 최대.

**신규 `excavator_core/gridmap.py`** (순수 numpy, isaac-free, 골든 룰 자동검사 통과):
depth+카메라자세 →(deproject)→ world 점군 →(binning, 셀당 max z)→ 높이격자 →(확산 inpaint)→
결측보간 →(최대 연결성분, scipy 없이 BFS)→ **파일 검출**(중심 xy·높이·cab축 기준 r·θ).
`Pile.as_target()` 이 agent 의 pile_xyz 를 바로 채운다. GridSpec(res·n·origin, `centered()`).
카메라 규약: 자세를 광학축 프레임 열 [forward,left,up] world 로 받음(sim=우리가 세운 R,
실기=캘리브 외부파라미터). depth=image-plane(Isaac add_distance_to_image_plane 규약 일치).

**검증 (Isaac 없이, test_core 17→22):**
- `test_deproject_flat_plane` 수직평면→균등 depth→점군 전부 z≈0 (핀홀·스케일 정확)
- `test_heightmap_max_and_fill` 셀당 최대높이 + 결측 전부 보간
- `test_detect_pile_centroid_and_bearing` 융기부 중심·반경·방위 정확
- `test_gridmap_feeds_agent_target` **검출 파일→DigCycleAgent 방위 재타겟** = 폐루프 증명

**신규 sim 하네스 `sim_isaac/perceive_pile.py`:** 씬에 콘(파일 정답) 심고 cab_top D435if 로
찍어 gridmap 이 재구성한 위치를 **정답과 비교**. depth→rgbd_to_world→heightmap→detect_pile.
문법·계약 검증됨, Isaac 실행은 사용자(`C:\isaacsim\python.bat sim_isaac\perceive_pile.py`).
실기 병렬검증 가능: 삼각대 D435if 로 모래상자 → 같은 gridmap.

> **남은 갭(정직히):** planner 는 아직 **방위만** 재타겟. 파일 반경이 데모(2.76m)와 다르면
> cab 은 맞게 조준해도 팔은 데모 반경을 판다. → 다음: 스쿱 tip 경로를 Δr 만큼 반경 평행이동
> 후 IK(inverse_path)로 되풀어 **반경 재타겟** 완성. shape 는 보존(평행이동)이라 노선 유지.
> **순서:** 사용자가 perceive_pile 로 gridmap 이 sim 에서 파일을 맞게 찾는지 확인 → 반경 재타겟.

### [30] 카메라 장착 확정 + 텔레옵 카메라 + RealSense 규약 RGB-D 데이터셋

**사용자 루프(2026-07-28):** perceive_pile 실행 → depth 에 파일이 밝은 융기로 선명(높이 1.5m
정상). 단 카메라가 루트에 놓여 독립 조준 = **"공중에 뜬 카메라"**(사용자 관찰). 실기처럼
**cab 링크 자식**으로 붙이고 cab 을 파일 쪽으로 돌리게 고침. 이후 카메라 위치를 텔레옵으로
직접 옮겨 **운전실 지붕(전방+좌측)** 확정: `CAM_MOUNT_CANDIDATES["operator_roof"]=(1.2,0.9,2.9)`.

**신규 `sim_isaac/teleop_camera.py`:** 운전실 지붕 D435if + 전관절 키보드 텔레옵. cab 을 돌리면
카메라도 함께 회전(매 프레임 cab 각으로 pose 계산, camera_visibility 방식). HUD 에 관절각 +
**픽셀 depth 9×6 격자(m)** + 중심 depth 실시간. 방향키로 카메라 오프셋 미세조정, Viewport 2 로
실시간 카메라 화면. 해상도 D435if 제원 반영 → interface.CAM_RESOLUTION **848×480**(Intel 권장).

**RealSense 규약 RGB-D 데이터셋 (사용자 요청: "real world 처럼 저장"):**
- `excavator_core/png_io.py` (신규, **numpy+zlib 만** — PIL 안 씀, 골든 룰): 16bit grayscale /
  8bit RGB PNG 자체 코덱. sim(Isaac)·Jetson 이 같은 코덱을 써 데이터가 어긋나지 않는다.
  RealSense 가 만든 PNG 도 읽는다(필터 0~4 복원).
- `excavator_core/rgbd_io.py` (신규): depth **16bit mm**(RS_DEPTH_SCALE_M=0.001, invalid=0) 인코딩
  = RealSense 규약. `intrinsics_from_fov`(fx,fy,cx,cy,model,coeffs), 세션 로더
  (`load_rgbd_frame`→계약 RgbdFrame + 카메라 자세).
- `gridmap.deproject_intrinsics`(fx,fy,cx,cy) 추가 — 실물 intrinsics 그대로 역투영. FOV 경로가 위임.
- teleop 에서 **R 키로 녹화**(10fps): `runs/rgbd/<ts>/{intrinsics.json, frames.jsonl,
  color/NNNNNN.png, depth/NNNNNN.png}`. 프레임별 카메라 자세(cab 각 유래)·관절 기록 —
  실기는 이 자세를 AS5048A cab 엔코더 + 장착오프셋에서 똑같이 얻는다.
- `tools/rgbd_replay.py` (신규): 저장 세션 되읽어 멀티뷰 융합 → gridmap 파일 검출. **실기 데이터 경로.**

**검증 (Isaac 없이, test_core 22→26):** PNG 16bit/RGB 무손실 왕복 · depth mm 인코딩 왕복 ·
intrinsics↔deproject 일치 · **디스크 왕복 회귀**(depth→16bit PNG 쓰기→읽기→디코딩→deproject→
gridmap 이 융기 검출). 저장 포맷이 소비 가능함을 디스크 왕복까지 못박음.

> **의미:** 이제 sim 에서 모은 RGB-D 가 실물 RealSense 덤프와 **바이트 규약이 같다** →
> 지각 파이프라인(gridmap·향후 학습)을 sim 데이터로 개발하고 실기선 세션 폴더만 갈아끼운다.
> **다음:** 텔레옵으로 굴착 사이클 데이터 녹화 → rgbd_replay 로 융합맵 확인 → 반경 재타겟.

### [31] 인식 파이프라인 정답 검증 — survey 로 파일을 정확히 찾다 (오염 3겹을 벗김)

사용자 루프(2026-07-30)로 녹화→검출을 반복하며 **오염 세 겹을 차례로 벗겨** 파일을 정답과
일치시켰다. 각 단계가 다음 오염을 드러냈다 — "지표를 먼저 의심한다" 습관의 실사례.

1. **자유 텔레옵 → 팔 오염.** 208프레임 자유조작 융합맵에서 파일 높이 3.23 m(정답 1.5).
   팔이 굴착반경까지 휘둘려 융합맵을 오염. `q`(저장된 관절각)로 FK→팔 체인 근처 점 제거
   (`kinematics.arm_joint_positions`+`gridmap.drop_robot_points`). 그래도 3.17 m — 부족.
2. **기체 몸통 오염 + fill_gaps 과연결.** 봉우리가 팔이 아니라 **기체 자기 몸통**이었다.
   검출을 **보간 전 raw 격자**로(fill_gaps 가 기체·파일을 잇지 않게) + 반경창(min_r/max_r).
3. **vFOV 오보고 → 반경 왜곡(부산물).** Isaac `get_vertical_fov` 가 정사각픽셀 강제 후에도
   조정 전 aperture 로 vFOV 를 49°로 오보고(실제 56.5°) → deproject 의 fy 틀림. [27] 이 미뤄둔
   **vFOV TODO 를 해결**: `D435ifSim.actual_fov_deg` 가 hFOV+종횡비로 vFOV 파생(fy=fx).
   이 데이터셋엔 영향 작았지만(기체가 지배) 정확도엔 필요.

**결정타(반경 히스토그램):** 융기 셀을 반경별로 보니 **r3~5 기체(max 1.86 m)** / **r5~7 파일
(max 1.47~1.50 = 정답 1.5!)** 로 갈렸다 → 인식은 이미 정확했고 기체가 더 커서 덮었을 뿐.
기체 발자국 반경 5 m 로 컷:
```
survey_pile (팔 접고 cab ±30° 훑기 25프레임, min_r=5):
  방위 -20.0°(정답 -20.0)  높이 1.50 m(정답 1.5)  최고점 (6.34,-2.05)=파일 중심(6.33,-2.05)
  r 5.80(정답 6.0, 근측면 편향 0.2 m)
```
**녹화→RealSense 포맷→gridmap 검출이 실측 정답을 재현.** 인식 파이프라인 확정.

**신규/변경:**
- `sim_isaac/survey_pile.py` — survey→dig 의 survey. 팔 carry(발자국 안) 고정 + cab 자동 훑기
  + 즉시 검출 + RealSense 데이터셋 저장. 자유 텔레옵 오염을 원천 차단(실 굴착기의 관측 단계).
- `gridmap.detect_pile` — raw 격자 + `min_r_m`/`max_r_m`(기체 발자국·도달범위 창). `drop_robot_points`
  (self-filter). `kinematics.arm_joint_positions`(팔 체인).
- `interface.MACHINE_FOOTPRINT_R_M=5.0` [FIT-SIM] — 기체 반경. survey/replay 기본 min_r.
- `sim_sensors.D435ifSim.actual_fov_deg` — vFOV 종횡비 파생(정사각픽셀, [27] TODO 해결).
- `tools/rgbd_replay.py` — 반경 히스토그램 진단 + `--square-pixels`(옛 데이터 fy 보정).
- test_core **28**(self-filter, 기체 발자국 제외 회귀 추가).

> **한계(정직히):** min_r 하드컷은 이 파일 위치(r6)용 근사. **가까운 파일(r<5)은 못 가린다** —
> 일반해는 기체를 **카메라 프레임 마스크**로 빼는 것(상부구조는 카메라 고정픽셀, 섀시는 별도).
> 실물 자기가림 처리와 같은 문제. 지금은 survey+footprint 로 충분.
> **다음:** 검출 pile_xyz(방위+**반경**)를 agent 에 물려 **반경 재타겟**(planner 가 데모 스쿱을
> Δr 평행이동+IK) → "본 파일을 실제로 판다". 그러면 본다→정한다→판다 사슬이 닫힌다.

### [32] 반경 재타겟 + 완전 자율 한 사이클 (본다→정한다→판다 닫힘)

**반경 재타겟 (`planner.build_reference(pile_r=)`):** 방위만이던 재타겟에 반경을 더했다.
접근+스쿱의 tip 반경을 리매핑(데모 관입 r_ref→pile_r, 스쿱끝 carry 반경 고정 — 적재물은
늘 몸쪽 이송) 후 **IK 로 되풀어** 관절을 얻는다. z 는 데모 보존. 노선 유지(shape=데모).

- **발견(IK 피치 실현성):** 데모 z+피치를 그대로 두고 반경만 줄이니 접근 IK 잔차 0.88 m.
  분해해 보니 **버킷이 열린(pitch<0) 접근·관입에선** 당겨진 반경에서 그 피치가 위치와 동시
  실현 불가(위치만 풀면 잔차 0). **버킷이 말리는(pitch>0) 드래그(채우기 본질)는** 피치 강제
  해도 잔차 0. → **말릴 때만 피치 강제, 여는 접근은 위치 우선**(초기값=데모 팔+목표 방위).
  잔차 0 로 수렴. 데모의 채우기 곡선은 정확히 보존된다.
- **검증(롤아웃, Isaac 없이):** 파일 r6.5→스쿱 관입 r=6.50, 파일 r4.5→관입 r=4.50 (정확),
  둘 다 드래그로 몸쪽(r2.7) 이송→선회→목표 방위 하역, 관절 한계 위반 없음.
  agent 기본 `retarget_radius=True`. test_core **29**(반경 재타겟 회귀 추가).

**완전 자율 사이클 (`sim_isaac/auto_cycle.py`):** 세 조각을 하나로 이었다 —
```
PHASE 1 SURVEY(본다): 팔 접고 cab 훑기 → D435if depth → gridmap → 파일 검출(손 안 씀)
PHASE 2 DIG(정한다→판다): 검출 pile_xyz 로 DigCycleAgent → 방위+반경 재타겟 자율 scoop→dump
```
판단은 전부 `excavator_core`(순수), Isaac 은 센서 읽기·명령 쓰기 껍데기. 실기는 껍데기만 교체.
문법·계약 검증됨, Isaac 실행은 사용자.

> **의미:** 인식(CP5)·계획(CP2 국면+재타겟)·제어(CP4 seam)가 하나의 자율 루프로 닫혔다.
> "굴착기가 스스로 파일을 보고, 그 방위·거리에 맞춰, 데모에서 유도한 동작으로 판다"가 sim 에서
> 돈다. **다음:** ① auto_cycle GUI 눈 검증(사용자). ② 실물 D435if 병렬 검증. ③ 밸브/PID(CP4)
> 실측 교정. ④ 굴착 반력에 의한 기체 들썩임(base 고정 해제) — 안전 게이트의 진짜 무대.

---

### [33] auto_cycle sim 완주 + 교수님 노선 정렬 + BC 데이터 파이프라인 (계획 4항목)

**auto_cycle 이 sim 물리에서 완주했다** (사용자 실행, [32]의 ① 해결). SURVEY 검출 방위
−19.7° r=5.85 h=1.50 (**정답 −20°/6.0/1.5, 오차 0.15 m**) → DIG **IK 잔차 0.000 m**,
approach→scoop(관입 r≈6.2)→swing(+91°)→dump(+118°) 완주. 본다→정한다→판다가 Isaac
물리에서 한 프로세스로 돌았다.

**교수님과 노선 합의 → sim 준비물 매핑.** 논문 3단계(① sensor-faithful twin + surrogate +
dig 자동화(RL) · ② 실물 이식 + Sim-Real gap 정량화 · ③ Real2Sim2Real 로 gap 축소). 실물 전
계획 4항목에 지금 상태를 정직히 매핑: **1 Isaac+데이터수집 거의 됨 · 2 soil surrogate 최대
공백 · 3 obs/action 1:1 절반 · 4 scripted 수백→BC 씨앗만.** 세 정직한 지점을 기록:
- **① surrogate 는 Isaac Lab 불요.** 저항모델은 core(순수)+sim(버킷 외력)으로 3층 규칙대로
  가능. Isaac Lab 은 *벡터화 RL* 에만 필요 → 계속 보류(충돌 #6200 유지), surrogate 는 선행.
- **② surrogate 파라미터는 실물로만 보정된다.** ep_0044 는 kinematic(힘/압력 데이터 없음,
  유압 압력센서 부재). 실물 전엔 구조+피팅 하네스+seed 까지만 정직하게. 형태도 FEE 안 빌리고
  데이터가 파라미터 수를 답하게(CP2 방식).
- **③ Sim-Real gap 지표를 먼저 정의**해야 stage 2 가 공짜로 시작(습관: 지표 먼저).

**BC 데이터 파이프라인 (계획 4항목, 사용자 선택 — 지금 100% 가능한 트랙):**
- `excavator_core/bc_dataset.py`(순수): (obs,action) 규약 = **실센서 1:1**. obs=heightmap
  (D435if→gridmap)·q(AS5048A)·qd·tilt(IMU), action=q_cmd(비례밸브). Episode npz IO +
  매니페스트 jsonl(실물 데이터도 같은 형식). 정직한 한계: **soil surrogate 전 지형은 정적**
  이라 heightmap 은 에피소드당 1장(재료가 안 줄어듦) — kinematic BC baseline 용으론 정당.
- `excavator_core/gridmap.synthetic_cone`: depth 없이 만드는 **정답 지형**(원뿔). Isaac-free
  로 수백 사이클을 뽑는 근거. 나중에 sim/실물 depth→heightmap 이 이것에 얼마나 가까운지가
  곧 인식 gap.
- `tools/gen_bc_dataset.py`: 파일 (az×r×h) 스윕 → 이상화 plant 롤아웃 → (obs,action) 로깅 +
  합성 heightmap + 검출 일치 검증. 기본 스윕 **81 에피소드 / 4536 쌍** 생성:
  IK 도달실패 0, 사이클 미완 0, **검출-정답 일치 평균 1.8 cm/최대 6.1 cm**.
  (min_r 관찰: 합성 지형엔 기체가 없어 발자국 컷 불요 — min_r=5 로 r4.5 파일이 잘려 41 cm
  오차 나던 것을 min_r=0 로 순수 검출 정확도 측정. 실물의 발자국 컷 필요성은 [32] ④ 그대로.)
- BC *학습*은 torch 필요 → exc_core 밖(별도/Jetson). 여기 core 는 numpy 만(골든 룰·Jetson 대역).
- test_core **33**(synthetic_cone 검출·Episode 왕복·길이불일치 거부·obs↔action 정렬 회귀).

> **의미:** 계획 4항목의 데이터 *생산자*가 섰다 — scripted 정책이 실센서 형식의 학습데이터를
> 배치로 뽑는다. obs/action 을 실센서 1:1 로 잠근 게 계획 3항목을 같이 접었다. **다음:**
> ① auto_cycle GUI 눈 검증(사용자, [32]①은 물리 완주로 사실상 됨). ② soil surrogate 골격
> (계획 2항목, track 2) — 저항모델 core + 버킷 외력 sim + 실물 피팅 하네스. ③ Sim-Real gap
> 지표 정의. ④ BC 학습 스크립트(torch, exc_core 밖). ⑤ 실물 D435if 병렬 검증.

---

### [34] soil 저항 surrogate 구조 (track 2, 계획 2항목) — FEE + RFT 공통 인터페이스

교수님·토질 자문 후보 두 모델을 조사해(문헌 확인) 공통 인터페이스 뒤에 세웠다. **노선 정합:**
굴착 *동작*은 데모에서 유도하나 저항 *힘*은 데모에 없다(kinematic + 유압 압력센서 부재) → 힘만
구조적 prior + 실물 보정([33] 결정 ②). 어느 모델·몇 파라미터가 실물 힘을 설명하는지는 데이터가
답한다(CP 방식). ⚠️ **아직 sim 물리에 안 붙였다. 파라미터는 전부 문헌 seed — 값 검증은 실물 후.**

**두 후보 (조사 결과)**
- **FEE** (Reece/McKyes, arXiv:2505.19330): `F/w = γd²Nγ + cdNc + QNQ + cₐdNca`.
  Nγ=(cotρ+cotβ)sin(α+φ+β)/2sin(δ+ρ+φ+β), Nc·NQ·Nca 동형. 파괴각 β*=argmin Nγ(격자탐색,
  특이점 δ+ρ+φ+β≥π 회피). quasi-static 스칼라 절삭력, 저렴·검증 가능. **선례: IEEE
  *Adaptive Excavation Automation*(FEE+PPO, TERA/Unity+AGX) — 저항 18.1%↓** (사용자 제보).
- **RFT** (3D-RFT, Agarwal/Kamrin/Goldman PNAS 2023): 요소적분, 응력 σ=ζ·depth, leading
  (v̂·n̂>0)·submerged 면만. 3D 반력+lift → base 들썩임([32]④)까지 잇는다. ⚠️ 여기 커널은
  **축소형** `dF=−ζ·depth·A·(k_n(v̂·n̂)₊n̂ + k_t v̂_tan)` — 완전한 generic α(β,γ,ψ) Fourier
  표가 이 자리에 꽂힌다(추출 실패했으나 어차피 보정 대상이라 형태만 고정).

**구현 (`excavator_core/soil.py`, 순수 numpy)**
- 공통 계약: `ContactState`(우리가 아는 kinematic 만 — 절삭점 자세·속도·깊이·rake) →
  `ResistanceWrench`(force·torque·ref_point, world). 두 모델이 같은 입력·출력.
- `FEEModel`·`RFTModel` + 독립 물리함수(`fee_force_per_width`·`fee_n_factors`·`rft_wrench`·
  `blade_elements`) 별도 테스트. seed 상수는 `interface.py`(SOIL_*, [SEED]/[TODO] 태그).
- **보정 seam** `fit_zeta_scale(model, states, measured_F)`: 실물 힘 로그로 스칼라 배율 최소제곱.
- probe `tools/soil_probe.py`(숫자 검증): FEE 깊이 단조·≈depth²(2×깊이→4×힘, β33.9° Nγ1.44),
  RFT 수직관입 Fz>0 단조, 방향 — rake 135° 날 수평 드래그 시 **RFT F=(−54813,0,+22157) N**
  (저항 Fx<0 + lift Fz>0). full-scale USD 기준.
- test_core **38**(FEE 지표위 0·depth² 단조·점착·방향, RFT leading·submerged·후퇴면 0·깊이비례,
  공통 인터페이스, 보정 seam).

**지반 자문 + 고전 지반역학 정합 (`SOIL_MODEL.md`).** 지반 연구원: Terzaghi·Mohr-Coulomb 등
고전 계산 + 물성치(γ, c, φ)에 기반하면 순수 수치검증 없이도 지반 쪽이 수용. → **FEE 가 정확히
그것**임을 문서화: FEE = Mohr-Coulomb 파괴기준 + 흙쐐기 극한평형 = Terzaghi 3항(무게·점착·상재)
+ 계면항. 파라미터 γ/c/φ/δ 는 **직접전단시험 등 표준 실내시험**으로 재는 고전 물성치. **보정
재정리:** 물성은 실내시험으로 *먼저 측정* → FEE 확정(여기까지 고전, 수용) → 굴착 힘 로그는
*검증*용(stage2 gap). `fit_zeta_scale` 은 스케일 흡수 보조 노브일 뿐 물성 대체 아님. RFT 는
terradynamics(고전 아님) — 빠른 3D 반력 보조, 지반 수용엔 FEE 앞세움.

**sim 결합 프로브 (`sim_isaac/soil_apply_probe.py`).** 6.0.1 에서 버킷 강체 외력 인가 API 를
사다리로 탐색(RigidPrim.apply_forces_and_torques_at_pos 후보) + **기능 검증**(base 고정·팔 정지
상태서 하향력 → 관절 처짐 Δ 측정, ≠0 이면 먹힘). 컴파일 확인, **Isaac 실행은 사용자**.

> **의미:** track 2 의 *구조*가 섰고 **고전 지반역학에 정확히 얹혔다**(연구원 수용 기준 충족).
> FEE·RFT 를 한 인터페이스에 둬 실물 물성/힘 데이터가 모델 선택까지 판정하게 했다.
> **다음:** ① **sim 물리 결합** — soil_apply_probe 로 API 확정 후 하네스(매 물리스텝 버킷 자세·
> 속도 읽어 wrench 인가). base 고정 해제와 함께 [32]④ 기체 들썩임을 이 힘이 실제로 일으키는지
> 검증. ② surrogate 결합 후 heightmap 스텝별 갱신(재료 제거) → BC 데이터가 kinematic 을 넘어섬.
> ③ 모래상자 흙 **직접전단시험**으로 c/φ/γ 측정 → seed 교체. ④ 실물 힘 로그로 검증(stage2).

---

### [35] soil→sim 물리 결합 확정 + 강성 마스킹 발견 → 현실적 유압 권한 (사용자 실행)

**힘 인가 API 확정 (`soil_apply_probe.py`, 사용자 실행):** 6.0.1 버킷 외력 =
`isaacsim.core.prims.RigidPrim(path).apply_forces_and_torques_at_pos(forces,[torques],is_global=True)`.
매 물리스텝 재인가 필요(외력은 스텝마다 리셋). 검증: 50 kN 하향력 → tip z −0.092 m(붐/스틱
드라이브 토크 포화), 관절각은 강성 1.6e7 로 거의 불변. **먹혔다.**

**FEE 저항 결합 (`sim_isaac/soil_dig.py`, 사용자 실행):** ep_0044 재생 중 매 물리스텝 tip
깊이·속도 읽어 `soil.FEEModel` wrench 계산→버킷 인가(판단은 순수 core, sim 은 껍데기). ground_z
0.6, 관입 최대 0.44 m 에서 **저항 최대 11,877 N / 관입평균 4,327 N**(깊이따라 변하는 고전 지반
역학 힘이 실제 동작에 들어감).
- **발견(강성 마스킹):** soil ON 추종오차(관입 0.0168 vs 공중 0.0138)가 soil OFF(평균 0.0143,
  최대 0.0354)와 사실상 구분 안 됨. 관입 깊이도 0.44 vs 0.45 로 동일. **드라이브가 너무 뻣뻣해서
  (max_force 200 kN·m ≫ 굴착토크, stiffness 1.6e7) 팔이 지반을 그냥 뚫는다.** 버그 아님 —
  무한강성 + base 고정 조합이 물리적으로 너무 뻣뻣해 지반이 안 보이는 것.
- **의미 재정립:** ① **저항력 자체가 이미 목표 신호**(FEE+PPO 보상·Sim-Real gap 은 힘 비교) —
  깊이반응 지반역학 저항을 굴착 동작에 결합한 track2 목표는 달성. ② 저항이 *동작*에 보이려면
  시스템이 반응 가능해야 함(지금은 pin+강성이 흡수).

**방향(사용자 선택): 현실적 유압 권한 (twin 충실도).** 작동기 권한(max_force=유압 토크 한계)을
실제로 낮추면 굴착토크+중력이 권한을 넘을 때 관절이 멈칫 = 굳은 흙에서 버킷 느려지는 실물 거동.
`soil_dig` 에 `--max-force`·`--stiffness` 노브 + 붐관절 굴착토크/권한 비율·포화 판정 리포트 추가.
⚠️ 물리: 팔은 중력만으로도 큰 붐토크 요구 → max_force 하한(중력)이 있다. 권한↓ 또는 관입↑ 로
굴착토크가 그 헤드룸을 넘겨야 멈칫이 보인다. **권한은 실물(Fumotec 유압)에 맞출 [TODO] 파라미터.**

**권한 스윕 — 전이 확정 (사용자 실행, ground_z 0.9, 관입 0.73 m):**

| max_force | 저항 최대/평균 | 붐토크 최대 | 비율 | 추종오차 관입/공중 | 판정 |
|---|---|---|---|---|---|
| 200 kN·m | 32214 / 12181 N | 90322 | 0.45 | 0.0202 / 0.0134 (1.5×) | 팔이 이김 |
| 80 kN·m | 17074 / 10889 N | 88100 | 1.10 | 0.3772 / 0.0517 (7.3×) | ⚠️ 멈칫(포화) |
| 80 kN·m soil OFF | — | — | — | 평균 0.0543 최대 0.219 | 중력엔 버팀 |

- **전이점 ≈ 굴착토크 수요(~90 kN·m).** 붐 굴착토크는 권한과 무관하게 두 경우 88–90 kN·m 로
  거의 같다(지반·깊이·자세가 정함). 권한 > 수요 → 팔 우세(비율 0.45), 권한 < 수요 → 지반 우세
  (비율 1.10, 오차 7.3×). 전이는 권한이 수요를 지나는 곳.
- **격리 증명:** 같은 80 kN·m 에서 soil OFF 오차는 0.0543(중력만) → Run 2 의 0.377 멈칫은
  **중력 처짐이 아닌 순수 지반 반력.** "굳은 흙에서 버킷 느려짐"을 재현하고 그게 지반 효과임을 확인.
- **정직한 한계:** 90 kN·m 는 full-scale USD + seed 물성(건조모래 φ30°) + 관입 0.73 m 가 정한
  값. 셋 다 미확정([SEED]/1:14.5). **이 값을 twin 기본값으로 박으면 안 됨** — 원하는 현상이 나오게
  권한을 역튜닝하는 꼴(노선 위반). **결론: 권한은 보정 대상.** twin 충실도 = 실기 PC-490 유압 권한
  (실린더력×모멘트암, 1:14.5 환산)을 넣는 것. `DRIVE_MAX_FORCE`(200 kN·m)는 kinematic replay 검증용
  stiff 기본으로 유지, 권한은 `--max-force` 노브로 노출, 전이점(=굴착토크 수요)을 문서화해 실기
  스펙이 오면 어느 국면인지 즉시 판정.

> **다음:** base 반력([32]④, pin 해제/반력 읽기)·heightmap 스텝갱신(재료제거→BC 가 kinematic 넘어섬)·
> 모래상자 직접전단시험으로 c/φ/γ 측정(seed 교체)·실기 유압 권한 실측(전이 판정 입력).

---

### [36] base 반력 읽기 — 굴착 반력이 몸통으로 전달됨 확인 (사용자 실행)

**`sim_isaac/base_reaction_probe.py`:** ep_0044 재생 중 soil wrench(FEE/RFT) 를 버킷에 인가하고
`get_measured_joint_forces()` 로 링크별 반력을 읽는다. soil OFF/ON 두 phase 로 순수 지반몫 분리.

**6.0.1 반력 API 확정:** `isaacsim.core.prims.SingleArticulation.get_measured_joint_forces()`
→ **(11,6) 링크별 incoming-joint 반력** [fx,fy,fz,tx,ty,tz]. `body_names` None. **row 0 = 0**
(base 를 붙잡은 별도 `UsdPhysics.FixedJoint` pin 은 이 배열에 안 잡힌다 — articulation 외부 관절).

**정성 결과(견고):** 지반 하중이 **팔→몸통으로 전달**된다. 중력을 지는 구조 링크(row 1·6·8·10 =
base/cab/붐/스틱 체인, 중력몫 60~97 kN)만 soil 에 반응하고 **바퀴(row 2-5)는 지반ΔF 160~524 N ≈
잡음**. base_link 드리프트 ~0.1 mm(soil OFF 0.18 / ON 0.10, ON 이 오히려 작음=잡음) → **pin 이
완전히 버틴다, full-scale 기체는 사실상 안 움직임.**

**정량 한계(정직):** 측정반력이 **중력에 지배**당한다(구조링크 ~90 kN). soil-only 크기를 두 phase
차분으로 뽑는 두 추정 다 편향: `max‖·‖−max‖·‖` 는 peak 시점 어긋나 **과소**(9 kN), `max‖on−off‖`
는 과도상태 desync 로 **과대**(88 kN; row8 지반ΔT 260 kN·m 가 그 행 ON 값 206 kN·m 보다 커짐 =
차분 artifact 확증). ⇒ sim 반력-읽기는 **메커니즘 확인용**이지 깨끗한 크기 계측이 아니다.
믿을 값: 주입 tip |F| **RFT 49 kN / FEE 32 kN**(계산 정확); 해석적 base 전복모멘트(`base_reaction_calc`)
**RFT 115 kN·m / FEE 13 kN·m**(FEE 는 대부분 yaw — 수평력이라). 간이 전복: 무게 97 kN, 모멘트
115 kN·m → 발자국 반폭 >1.18 m 면 안정(궤도 반폭 ~1.5 m ⇒ ≈1.3× 여유, 크진 않음).

**통찰:** ① full-scale USD(~10 t)는 ~49 kN 하중에 거의 무반응 — base 반력이 *실제로 문제되는 건*
**실기 스케일(1:14.5, 18~20 kg)** 이다. **sim-real 스케일 갭**으로 하드웨어 때 검증할 항목.
② RFT 전복모멘트가 FEE 의 **8배**(115 vs 13 kN·m) — "base 기울임엔 RFT(3D+lift), 굴착부하엔
FEE" 가 숫자로 확정.

> **다음:** ① base 실제 기울임은 free base(pin 해제)+스케일 고려 필요 — full-scale sim 은 거의
> 안 움직여 정보량 낮다(0.1 mm). ② **heightmap 스텝 갱신(재료 제거)** 이 BC 품질을 직접 올리므로
> (kinematic→동적 지형) 그쪽을 먼저 권함. base tilt 는 스케일 모델/실기 때 재개.

---

### [37] 재료 제거 carve + soil 이 보이는 굴착 + 힘 로그 (사용자 실행)

**carve (core, `gridmap.carve_bucket`/`carve_path`, `heightmap_to_mesh`):** height-field 굴착 —
버킷 발자국의 흙을 tip 높이까지 걷어내고 제거부피 반환(재료 보존 검증). 격자→삼각망 변환.
**soil.py 힘과 독립**(힘=저항, carve=지형변화). test **42/42**.

**`sim_isaac/dig_soil_visible.py` (사용자 실행):** 파일을 heightmap 구동 mesh 로 세우고 ep_0044
굴착 중 매 스텝 FEE 힘 인가 + carve + mesh 정점 z 갱신 → **D435if 가 지형이 파이는 걸 렌더링.**
soil.py 힘 · carve 지형 · D435if 관측을 한 루프에 결합. 3 스쿱 cab ±6° 로 다른 자리를 판다.
- **검증:** 격자 최고 1.45→0.92 m, **카메라 관측 Δ 0.48 m ≈ 격자 진실 Δ 0.53 m** — D435if 가
  carve 지형을 실제 관측(인식↔지형 폐루프). 제거 4.32 m³/초기 7.60.
- **힘 로그(`forces.jsonl` 990행 @60Hz):** soil 저항 |F|(peak 11.6 kN) + 관절 액추에이터 토크
  (`get_measured_joint_efforts`, boom/stick ~205 kN·m = 드라이브 한계 근처, 중력지배).
  굴착 중 RGB-D 165 프레임. **포스터의 Reaction(촉각) 축 데이터를 채운다.**
- **일관성 관찰:** loop3(+6°) soil peak 1 N — 그 자리가 앞 스쿱(0° 중앙 carve 폭 겹침)에 이미
  낮아져 tip 위 흙 없음 → 힘·carve 결합이 일관됨(버그 아님). 제거량 loop당 2.6→1.2→0.5 로 감소.

> **의미:** "본다(RGB-D)→판다(force+carve)→줄어든 걸 다시 본다" 가 sim 에서 한 루프로 닫혔다.
> 힘·지형이 실센서 형식으로 남아 real2sim 비교 준비 완료. **다음:** 실물 RGB-D(하드웨어)로
> carve/soil 보정 · 권한 낮춰 액추에이터에 지반 실기 · BC 다중스쿱 데이터.

---

## 2026-08-06

### [38] 논문 범위 확정 + sim-real gap 지표를 코어에 심음

**범위 확정(교수님 노선, 사용자 선택 "보정+관측 gap"):** 첫 논문은 *자율 정책*이 아니라
그 전제인 **믿을 수 있는 트윈**을 세운다. 주장 = "실내시험으로 보정한 간단한 고전 지반역학
흙 모델로 sim 거동이 실제와 **관측 가능한 결과**에서 일치하며, 필요한 흙 모델 충실도의
**무릎**을 정량화한다." 실험 = 같은 스크립트 동작을 L0(강체)~L4(보정)로 sim/실기에서 돌려
gap 측정. 평가는 온보드 센서가 보는 것만(힘센서 없음 = 제약이 곧 기여의 각도). IN: 스크립트
동작·간단 surrogate·실내보정·관측 gap·무릎. OUT(후속): RL 정책·완전 자율·힘센서 검증·실물크기.

**gap 지표를 `excavator_core/gap.py` 로 (순수, isaac-free):** sim/실기가 같은 자로 재는 게
골든 룰이라 코어에. 논문 3 평가축:
- **M1 지형** `grid_rmse`(heightmap 차, 둘 다 유효셀만) · `terrain_delta` · `removed_volume`
  (되메움 제외). removed_volume == carve 제거부피로 정합 검증(테스트).
- **M2 거동** `trajectory_gap`(관절각 (T,D) 차, per-joint RMS, 짧은 쪽 절단) · `tilt_gap`(IMU).
- **M3 생산성** `productivity_gap`(스쿱당 m³ 상대오차).
- **무릎** `fidelity_knee`: 한계 개선이 첫 큰 개선의 rel_tol 배 미만으로 떨어지는 첫 단계 =
  "충분한 최소 충실도". `SimRealGap.scalar` 로 3 축 종합(가중은 [TODO] 데이터로).

test **46/46**(gap 4개 추가). 논문 평가축이 코드로 존재하고 테스트로 잠김.

**충실도 ablation 하네스 `sim_isaac/ablation_dig.py`:** 같은 ep_0044 동작을 L0(강체)/L1(+FEE)/
L2(+carve)/L3(+RFT)로 스위치해 돌리고 M1(지형RMSE)·M2(관절궤적RMS)·M3(제거부피 상대오차)를
`gap.py` 로 계산 → gap-vs-충실도 곡선 + `fidelity_knee` 무릎. **최상위 레벨을 잠정 기준**(실기
오면 실측으로 교체). `--max-force` 로 유압 권한 스윕(낮추면 지반이 팔을 밀어 M2 가 살아남 —
[35] 전이 90 kN·m 와 연결). L3 RFT 는 `bucket_frame_R` 로 버킷 프레임 유도. json+npz(격자·궤적
원자료) 저장. ⚠️ 사용자 실행 대기(Isaac 번들).

> **예상 판독:** 현재 pinned·강권한에선 carve 가 지형 관측을 지배하고(L1→L2 급감), RFT 의
> tilt 효과는 full-scale pinned 에서 안 보여 L2→L3 미미 → 무릎 L2 예상. 그게 나오면 "믿을
> 트윈엔 carve 가 최소 필수, base 반력은 스케일/하드웨어 이슈"가 sim 숫자로 확정된다.

### [39] ablation 실행 결과 — carve 가 지형 관측의 무릎, 권한이 M2 를 켠다 (사용자 실행)

첫 곡선(기준=L3, pile h=1.5). **예상 확정 + 두 발견.**

| level | M1 지형RMSE(m) 200k / 90k | M2 관절RMS(rad) 200k / 90k | M3 부피상대오차 | peak저항 200k / 90k |
|---|---|---|---|---|
| L0 강체 | 0.200 / 0.199 | 0.002 / 0.017 | 1.00 | 0 / 0 |
| L1 +FEE | **0.200 / 0.199** | 0.029 / **0.086** | 1.00 | 82 kN / 30 kN |
| L2 +carve | 0.013 / 0.088 | 0.000 / 0.017 | 0.00 | 17 kN / 23 kN |
| L3 +RFT | 0(기준) | 0(기준) | 0 | — |

**발견 1 — 지형 결과의 무릎은 carve(L2).** `L0==L1` 이 지형·부피에서 **완전 동일**: FEE 저항력을
82 kN 넣어도 heightmap 은 한 셀도 안 변한다. 흙을 걷는 건 힘이 아니라 carve. L1→L2 에서 지형RMSE
0.200→0.013(200k), 부피 0→3.1 m³. **믿을 트윈에 필요한 최소 흙 충실도 = carve.** (곧을 논문 그림 1.)

**발견 2 — 유압 권한이 M2(관절거동)를 켜는 스위치.** 권한 200k→90k 로 낮추니 L1 관절RMS
0.029→**0.086 rad(3배)**, peak 저항 82→30 kN(팔이 못 뚫고 밀림). 강권한에선 팔이 흙을 뚫어
동작이 힘-무관, 90k 부근(=[35] 전이 토크)에서 지반이 궤적을 실제로 바꾼다. **동작 충실도는
'권한×힘'이 함께 있어야 관측에 나타난다** — 실기 유압 권한 보정이 M2 gap 의 핵심.

**버그 2개 잡음:** ① `fidelity_knee` 가 무릎을 L0 로 오판 — 낙차 *전* 평평구간(L0==L1)을 "개선
미미"로 집었다. 정의를 "gap 이 바닥권(최소+rel_tol·낙차)에 처음 드는 단계"로 교체 → L2. 실측
패턴 `[1.20,1.23,0.015,0]→2` 를 테스트에 박음. ② L3 RFT peak |F|=0 — 접선끌기만이라 면 법선
관입속도 0 → 요소 전부 걸러짐. 버킷 회전 omega(이전 프레임 대비)를 넘기게 수정(굴착 중 버킷이
말리며 면이 흙을 민다). test **46/46**.

> **정직한 한계:** ① 기준이 sim 최상위라 이 곡선은 **충실도 민감도**지 절대 sim-real gap 이
> 아니다(실기·직접전단시험 후 기준 교체 + L4 보정 진입). ② L3(RFT)는 full-scale pinned 에서
> 지형·동작 관측을 거의 안 바꿈 — [36] 해석(전복모멘트는 크나 full-scale 기체는 0.1mm)과 정합.
> RFT 의 값어치는 **모델 스케일(1:14.5) base tilt** 에서 나온다 → 하드웨어 때.

**재실행 결과(수정 후, 사용자):** 200k 에서 **무릎=L2 확정**(knee 수정 검증). 두 추가 발견:
- **RFT 힘 여전히 0 (omega 넣어도).** 원인=버그 아니라 **물리**: `rft_wrench` 는 면 법선이
  운동을 마주할 때만(v·n̂>0) 힘을 낸다. ep_0044 은 버킷이 **날을 따라 접선 슬라이싱**이라
  평판 요소가 운동을 안 마주함 → 저항 0. 칼처럼 저미면 평판 저항이 작다(정상). **이 궤적의
  저항은 FEE(깊이² 절삭력)가 대표**, RFT 는 이 관측축(지형·평면동작)에 안 맞는다. RFT 값어치는
  base tilt(모델 스케일) — 별 축. ⇒ RFT 를 지형-결과 ablation 의 기준으로 쓰는 게 부적절.
- **권한 60k 는 생산성을 죽인다.** 팔이 흙을 못 뚫어 관입 실패 → carve 3.1→**0.36 m³**, 격자
  최고 1.45 유지(거의 못 팜). 저권한에선 L0 조차 (거의 안 판)기준과 가까워 전 곡선이 압축,
  무릎이 흐려진다(60k knee=L3, M3 부피 10% wobble 이 scalar 를 밀어냄). **저권한=생산성 붕괴 +
  힘이 동작에 개입 시작**이 동시에 일어남 — 실기 유압 권한이 이 창을 어디 두느냐가 핵심.

**설계 정정:** 단일 기준·무릎에 매달리지 않는다(sim-쪽 기준은 순환적). `ablation_dig.py` 에
**증분 표**(각 충실도가 이전 대비 관측을 얼마나 바꾸나: ΔM1/ΔM2/ΔM3) 추가 — 기준 없이 정직하게
"어느 요소가 결과를 움직이나"를 읽는다. 예상 판독: L0→L1 ΔM1=0(힘은 지형 안 바꿈)·ΔM2>0,
L1→L2 ΔM1 큼(carve 가 지형을 만듦), L2→L3 ΔM1≈0(RFT 무효). 진짜 무릎(실기 일치에 필요한
충실도)은 실기 기준 있어야 나온다 — 하네스는 그 순간 바로 계산할 준비 완료.

> **다음:** ① 증분표 실행 확인. ② **권한 스윕(200k→60k)으로 M2·생산성 vs 권한 곡선** —
> 실기 PC-490 유압 권한 [TODO] 지점에 세로선. 이게 '동작 충실도' 논문 그림. ③ `tools/` 순수
> 분석 스크립트로 npz→gap 곡선 그림. ④ 실기 RGB-D·직접전단 오면 기준 교체 + L4.

**권한 스윕 완료 + 집계 도구(사용자 실행, `tools/ablation_summary.py` 순수 stdlib):**
증분표(권한 무관 견고): **L0→L1 ΔM1=0**(FEE 힘은 지형 안 바꿈)·ΔM3=0, **L1→L2 ΔM1=0.20·ΔM3=3.1**
(carve 가 지형·부피를 만듦), L2→L3 ΔM≈0(RFT 무효). ⇒ *관측 지형 결과의 필수 최소 충실도 = carve*.

| 권한(kN) | L1 peak저항(kN) | L2 제거(m³) | 굴착률(%) | ΔM2 힘효과(rad) |
|---|---|---|---|---|
| 200 | 82.1 | 3.13 | 41.1 | 0.029 |
| 120 | 39.5 | 3.31 | 43.5 | 0.072 |
| 90  | 30.2 | 3.15 | 41.4 | 0.086 |
| 60  | 15.1 | **0.36** | **4.8** | 0.076 |

**두 발견 확정:** ① **생산성 절벽** — 굴착률이 90k 까지 ~41% 로 평평하다 60k 에서 4.8% 로 붕괴
(팔이 흙 못 뚫어 관입 실패). 절벽이 **90~60k 사이** = [35] ≈90 kN·m 굴착토크수요 전이와 일치.
② **힘의 동작효과(ΔM2)는 권한 낮출수록 커짐**(0.029→0.086) — 고권한선 팔이 흙을 뚫어 동작이
힘-무관, 저권한선 지반이 궤적을 바꾼다. ⇒ **실기 PC-490 유압 권한이 이 창의 어디 있느냐가
'동작 충실도' gap 의 결정자** — [TODO] 실측 지점에 세로선(논문 그림). CSV `runs/ablation/summary.csv`.

> **다음:** ① 스윕 그림(Artifact/tools). ② 실기 유압 권한 실측 → 스윕 세로선. ③ 실기 RGB-D·
> 직접전단 오면 기준 교체 + L4 보정 → 진짜 sim-real gap 곡선.

---

## 2026-08-31

### [40] boulder 데모 수집 도구 — 키보드 텔레옵으로 돌덩이 퍼올리기 (프로젝트 인계용)

지금까지 데모는 v1 이 남긴 ep_0044(연속체 흙) **하나뿐**이었다. 새 작업(강체 돌덩이 scoop)의
데모를 사람이 직접 모을 첫 도구를 만들었다. `sim_isaac/collect_boulder_demo.py`.

**무엇을 하나:** **v1(lunarsurface_excavator)의 boulder 산더미를 그대로 계승**해 쌓고, 사람이
키보드로 boom/stick/bucket/cab 을 몰아 퍼 담는다. R 로 녹화 시작/정지, 정지 시 **자동 저장**.
B 로 더미 원위치 리셋(다음 에피소드), X 로 마지막 저장 취소. 여러 에피소드를 연속 수집.

**돌더미 = v1 자산 계승 (직육면체 brick):** v1 'Brick' 박스 5종(치수 layout_scale×
(2,1,0.6)…(2.4,1.2,0.7), 3 kg — v1 `collect_demos.py` CuboidCfg 분기 그대로)을 v1 의 HCP
산더미 레이아웃(`make_pile`, 육각최밀·겹침없음·완만한 원뿔)으로 쌓는다. 기본 600개·중심
world(4,-3)·layout_scale 0.189 = v1 그대로. **박스 콜라이더는 analytic 이라 convex-hull
메시보다 GPU 부담이 훨씬 작다 → 600개 interactive OK**(사용자 실측: 메시 600은 GPU 감당
불가, brick 으로 전환). 스폰은 **raw USD**(Cube+RigidBody+Collision+Mass+마찰재질) — v1 은
Isaac Lab 이었으나 v2 는 안 쓴다(CLAUDE.md). 메시 에셋(`assets/boulders/*.usda`)도 복사해
뒀으나 미사용(원하면 되살릴 수 있음).

**설계 원칙(기존 하네스와 동결):**
- sim 껍데기만(씬·강체·키보드·물리). 판단·기하는 `excavator_core`(`K.forward`·
  `arm_joint_positions`·`geom_from_scene`). base 고정·드라이브 게인은 `_bootstrap` 재사용.
  키보드는 `teleop_camera.py` 의 `carb.input` 방식.
- **저장 포맷 = ep_0044 와 동일**: `acts`(T,4)[boom,stick,bucket,cab]@10Hz + `obs`(T,22)
  v1 `DEMO_OBS_LAYOUT`(joint_pos/vel·tip_world·pile_rel·is_loaded·prev_action, drop_rel=0).
  → `view_demo.py`·`analyze_demo.py`·`trajectory.load_reference` 가 그대로 읽는다.
  추가로 `boulder_init/final`(N,3)·`captured_final`·`captured_max`·`pile_xy`·meta 동봉.
- 파일명 `demos/boulder_<시각>.npz`. 참조 데모(ep_0044)와 프리픽스로 구분.

**견고성 선택:** ① 600개를 매 프레임 읽으므로 `BoulderIO` 가 **배치 RigidPrim 뷰**를
먼저 쓰고(`get_world_poses`), 버전차로 안 되면 개별 폴백, 전부 실패해도 위치 None(담김 0)
으로 저하 — **궤적 녹화는 계속**. ② B(리셋)는 프림 삭제 없이 원위치+속도0 으로 되돌린다
(도는 PhysX 씬에서 프림 재생성은 위험).

> **아직 눈으로 안 봄(인계 시 확인할 것):** ① 600 brick 산더미가 (4,-3)에 안정적으로 쌓이는가
> (무거우면 `--n` 낮춰라 — 더미 모양 유지). ② 스쿱 중 brick 이 버킷에 담기는가(마찰
> 0.7/0.6 — 미끄러지면 `--cap-radius`·버킷 자세·`make_brick_material` 조정). ③ 배치 뷰
> `RigidPrim("/World/Boulders/b.*").get_world_poses/set_world_poses` 6.0.1 시그니처(guard 됨 —
> 실패 시 개별 폴백/담김 0, 크래시 없음). ④ **담김 판정은 휴리스틱**(캐비티 반경+들림,
> 보고용) — 정밀 집계는 저장된 `boulder_init/final` 로 오프라인 재계산. 실행:
> `C:\isaacsim\python.bat sim_isaac\collect_boulder_demo.py --n 600 --pile-x 4 --pile-y -3`.
> py_compile 통과, GUI 미검증.

> **다음:** ① 사용자 GUI 실행으로 스쿱 물리 눈검증(습관: env 바꿀 때마다 60초 확인). ②
> 여러 에피소드 수집 후 `analyze_demo.py` 로 boulder 데모 포락선 확인. ③ 인계받는 사람용
> README/사용법(이 엔트리 + 스크립트 docstring 이 1차 문서).

### [41] boulder 텔레옵 세팅 다듬기 + 랜덤 분포 환경 → 인계 주제 확정 (사용자 실행 피드백)

[40] 도구를 사용자가 GUI 로 돌려 세 가지 실전 문제를 잡았다. **인계 대상 정해짐: 건설관리학회
'작업물체 분포에 따른 작업전략 변화'.**

**세팅 다듬기(사용자 피드백 반영):**
- **시작 자세 = 뻗은 작업대기.** 접힌 자세(stick 0.90)는 펴기 힘들었다. FK 로 재탐색해
  `START_ARM=[-0.50,0.25,0.90]`(tip r≈3.31·z≈1.75) — 팔은 뻗고 버킷만 적당히 말려 heap
  앞비탈 위에 떠 있어 내리면 바로 파진다. cab 은 더미를 향해 스윙 불필요.
- **흩어짐 → 봉긋한 heap.** base 반경 `scale*12→scale*10`(`--pile-spread`, taper 0.06).
  300개로도 더미가 위로 쌓인다(footprint r≈1.77·10층). ⚠️ 오프라인 검증: spread<8 은
  원뿔이 300개를 못 담아 얇은 스파이크(163/300)가 된다 → 10 이 최적. near flank r≈2.70.
- **개수 300 기본**(600은 GPU 과부하 → delay·슬로모션). 박스 콜라이더라 300은 실시간권.
- **날아다님 = 초기 겹침 depenetration.** `MaxDepenetrationVelocity=3.0`+각감쇠 1.5+안정화
  스텝 220 으로 잡음. 중력 명시(-9.81). '천천히 낙하'는 sim<실시간 슬로모션이었고 개수↓로 해소.

**랜덤 분포 환경(인계 주제의 뼈대):** `--randomize` 로 벽돌 최장변을 **construction 입도분포**
에서 샘플(`--size-dist`). 기본 **normal**(정렬/스크리닝 골재 = 좁은 편차, 중앙집중; 기본
0.42~0.60 m·평균 0.51·σ0.04 → 편차 작고 매끈). **rosin_rammler**(Weibull, Kuz-Ram — 발파암·
muck pile 의 넓은 입도) 는 옵션. ⚠️ RR 은 좁은 고구간에선 양끝 클램프로 bimodal 이 되어
좁은 편차엔 normal 이 맞다. 클램프 `[--size-min,--size-max]`. 형상은
5종 aspect, 질량=`--brick-density`×부피(큰 돌 무거움, ~수십 kg). **색을 최장변에 매핑**(작을수록
고채도 갈색→클수록 저채도 회색) → 크기가 한눈에. **뭉침(밀도) 핵심**: hex 간격을 **평균 벽돌
크기×`--pack`**(기본 1.1)에 맞춘다 — 이전엔 size_max×1.15(=1.0 m 큰 gap)라 흩어져 보였다.
큰 벽돌(상한 10% 몰림)은 살짝 겹치고 **부드러운 depenetration(vel 1.0)+z_step 1.5(층 분리)+
solver 12+안정화 200스텝**으로 뭉치게 풀린다(좁은 편차라 겹침비 1.07 → 튕김 거의 없음, 200
충분). `--pile-spread`·`--n`·`--friction` 로 조절. **데모 npz 에 `dist` 기록**. (검증: normal
평균 0.51·σ0.04·96% 중앙·간격 0.56·380개 spread 11 꽉 참.)

> **인계 노트(다음 사람용):** 저장 포맷은 ep_0044 호환(`acts`(T,4)·`obs`22D)이라
> `view_demo.py`·`analyze_demo.py`·`trajectory.py` 재사용 가능, 추가로 `dist`·`boulder_init/final`·
> `captured_*`. 연구 흐름 제안: ① 분포 축을 2~3개 고른다(예: 크기분산·마찰·더미봉긋함).
> ② 축마다 3~5 수준으로 데모 N개씩 수집. ③ 전략 지표(접근각·관입깊이·끌기길이·스윙타이밍·
> 담김수)를 `analyze_demo.py` 확장으로 뽑아 분포↔전략 회귀. 담김 판정은 휴리스틱(캐비티
> 반경+들림)이니 정밀 집계는 `boulder_init/final` 로 오프라인 재계산 권장.
> 남은 검증: 랜덤 크기 벽돌의 스쿱 물리 눈검증, `--friction` 낮출 때 미끄러짐 정도.
> 실행: `C:\isaacsim\python.bat sim_isaac\collect_boulder_demo.py --randomize --seed <k>`.

### [42] drop zone 계승 — 태스크가 '퍼서 붓기'(pick-and-place)로 완성 (v1 4.5 → 6.0.1)

사용자가 "예전에 drop zone 세팅했었다"고 지적. v1 `rl_training/collect_demos_v3.py` 에 있던
**DropZone**(파일 반대편 원통 마커 + `drop_rel` obs + 배달 수 목표)를 6.0.1 로 가져왔다.
지금까지 불편했던 이유 = **목표(드롭존)가 없어 더미를 쑤시기만** 했던 것. v1 태스크는
**파일에서 퍼서 → cab 스윙 → 드롭존에 붓기**였다.

- **드롭존 마커**: `add_drop_zone`(raw USD 반투명 원반, 물리 없음). 기본 world(4,3)·r 1.5
  = v1 값(파일 (4,-3) 반대편). cab기준 파일 az −42°↔드롭 az +42° → **스윙 84°(대칭)**.
- **`drop_rel` 채움**: obs 의 `DEMO_OBS_LAYOUT["drop_rel"]`(=드롭존−tip)을 v1 처럼 채운다.
  → 지금까지 0 이던 슬롯이 살아나 **v1 obs 와 완전 1:1**. `analyze_demo.py`·BC 재사용성 완성.
- **성과 지표 = 배달 수**(`count_delivered`: 드롭존 반경 안·지면 안착). 저장 시 `delivered`·
  `moved`(0.2 m 이상 이동한 돌 수)·`drop_xy` 기록. HUD·저장 로그에 '담김·배달' 표시.
- **울타리(속 빈 실린더)**: 정적 박스 패널 48개를 원주에 링으로 둘러 벽(두께 6cm·높이
  `--drop-wall-h` 0.8 m). 지면으로 **미끄러져 오는 브릭을 차단** → 버킷으로 위에서 **부어
  넣은 것만** 집계(부정 유입 제거, 지표 정직성). 버킷은 벽 위로 붓는다.
- **인계 문서** `sim_isaac/BOULDER_HANDOFF.md`: 넘겨받을 파일·Isaac 6.0.1 세팅(추가 pip
  불필요)·실행·조작·분포 노브·연구 워크플로·문제해결. 다른 데스크탑 인계용 1차 문서.

인계 주제와의 연결: '분포→전략'의 **전략 성과**가 이제 명확해졌다 — 같은 분포에서
**배달 수/사이클시간**(생산성)과 궤적(전략)을 함께 비교. 굴착만 할 때보다 태스크가
완결적이라 시연이 자연스럽고 지표가 관리학회 친화적(생산성).

> py_compile 통과, GUI 미검증. 확인: 스윙해서 드롭존에 부으면 초록 원반 위 배달 수가
> 오르는지, `drop_rel` 이 obs 에 제대로 들어가는지. 실행 동일:
> `C:\isaacsim\python.bat sim_isaac\collect_boulder_demo.py`(기본 파일+드롭존).
