# PAPER 1 측정 설계 — σ_real, 변수 집합, 빌려올 엄밀성

> 2026-08-16. `PAPER1_DESIGN.md` §원리1·§6 의 상세판. 조사 근거 포함.

---

## 0. 가장 중요한 발견 — Aoshima & Servin 이 우리 논지를 써놓고 실행을 안 했다

Aoshima & Servin (2025), *Multibody System Dynamics* 64(1):121–148 원문:

> *"the reality gap may be considered small when it is **less than the natural variations in different instances of the real system**"*

**그리고 그 natural variation 을 전혀 정량화하지 않았다.** 한 번의 현장시험, 세 번의 적재 작업,
적재 사이클당 단일 측정으로 "~10% gap" 을 보고했다.

> ⇒ **논문 서론의 첫 문단은 이 인용으로 시작한다.** 이 분야 선두 그룹이 목표로 진술했으나 실행하지
> 않은 것을 우리가 실행한다. 발명이 아니라 **완성**으로 프레이밍된다 — 훨씬 방어하기 쉽다.

---

## 1. σ_real 은 하나의 변수가 아니다

**정의:** 지표 m 마다 따로 존재한다. `σ_real(m)` = **같은 공칭 조건**을 실기에서 반복 실행했을 때
m 의 표준편차.

### 1.1 ⚠️ 핵심 함정 — "같은 조건" 을 어느 층에서 정의하느냐

분산은 **중첩 구조**를 갖는다. 어느 층을 σ_real 로 부르느냐에 따라 분모가 10배씩 달라진다.

| 층 | 무엇을 반복하나 | 포함되는 변동 | 크기 |
|---|---|---|---|
| **V1 계측** | 같은 흙, 같은 동작, **재측정만** | D435if 노이즈, 엔코더 양자화 | 최소 |
| **V2 실행** | 같은 흙 상태, **동작 재실행** | 밸브 스틱션, 오일 온도, 백래시 | 중 |
| **V3 흙 준비** ⭐ | **모래상자 재조성 후** 반복 | 다짐도, 입자 재배열, 습도 | **최대** |
| **V4 세션** | 다른 날, 다른 배치 | 모래 열화·편석, 계절 습도 | 표류 |

**σ_real 은 V3 에서 정의한다.** 이유: sim 에게 예측하라고 요구하는 층이 바로 V3 이기 때문이다.
V1 로 정의하면 분모가 인위적으로 작아져 어떤 모델도 실패하고, V4 로 정의하면 분모가 부풀어
**아무 모델이나 통과한다**(Type II error).

> **이 선택을 논문에 명시적으로 선언하고 정당화해야 한다.** 리뷰어가 공격할 곳이 정확히 여기다.
> 방어: **중첩 분산분해(nested ANOVA)로 σ²_V1, σ²_V2, σ²_V3, σ²_V4 를 각각 보고**하고 어느 것을
> 분모로 썼는지 밝힌다. 그러면 공격이 불가능해진다. (Shrout & Fleiss 1979 ICC; Chen et al. 2018 *HBM*)

### 1.2 세 층 구조 — 이게 결과 해석의 전부다

```
σ_between  (25개 후보 사이의 실기 성능 산포)   ← 구별하고 싶은 신호
    ≫
gap(sim, real)                                 ← 우리가 줄이는 것
    ≥
σ_real  (V3 반복 표준편차)                     ← 넘을 수 없는 바닥
```

- `gap ≫ σ_between` → sim 이 후보를 구별할 수 없음. 쓸모없다.
- `σ_real ≳ σ_between` → **실기 자체가 후보를 구별 못 한다.** 격자를 다시 설계해야 한다.
  ⚠️ **P4 전에 반드시 확인할 것.** 이게 아니면 실험 전체가 무의미하다.
- `gap → σ_real` → 데이터가 허용하는 한계 도달. **여기가 정지점.**

---

## 2. 빌려올 엄밀성 — 순위대로

### 2.1 ⭐ ASME V&V 20-2009 (R2021) — **이걸 먼저 인용하고 논문 구조를 여기 맞춘다**

*Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer.*
(개괄: Coleman, H. W., ASME V&V 20 Overview)

```
E = S − D                                  검증 비교오차 (sim − 실험)  ← 우리의 gap
u_val = sqrt(u_D² + u_num² + u_input²)     검증 불확실성              ← 우리의 분모
    u_D    = 실험 불확실성  ← 우리의 σ_real. 우리 경우 지배항.
    u_num  = 수치/이산화 불확실성 (격자 셀 크기, 적분 스텝)
    u_input= 입력 파라미터 불확실성 (c, φ, γ 의 측정 오차)
```

**해석 규칙 (= 우리 논지가 2009년에 이미 표준화되어 있음):**
- `|E| ≫ u_val` → `δ_model ≈ E`. 모델 오차가 분해 가능하다.
- `|E| ≲ u_val` → **모델 오차가 검증 실험의 노이즈 바닥과 구별 불가능하다.**

> **논문 문장:** "We follow ASME V&V 20-2009, reporting the validation comparison error E alongside
> the validation uncertainty u_val, of which the dominant component u_D is estimated from n replicate
> real-world trials. We report |E|/u_val as our primary fidelity metric."
>
> **⇒ 이 순간 "우리가 만든 지표" 가 아니라 "표준을 따랐다" 가 된다.**

**선제 방어:** V&V 20 은 명목상 CFD/열전달 범위다. 정면으로 다룰 것 — 프레임워크는 도메인 무관이고,
**ASME V&V 10-2019** 가 계산 고체역학을 다룬다. 범위 논의 문헌: "On the Interpretation and Scope of
the V&V 20 Standard," *ASME J. Verification, Validation and Uncertainty Quantification* 7(2):021005.

**보너스 — V&V 10 의 검증 계층이 우리 실험 사다리와 정확히 일치한다:**
```
unit problem  →  benchmark   →  subsystem   →  complete system
평판 관입 시험 →  블레이드 드래그 →  단일 스쿱   →  전체 굴착 사이클
```
**§P2(원시동작에서 보정, 과제에서 평가)의 구조적 정당화가 표준에서 나온다.**

### 2.2 ⭐ Oberkampf & Barone (2006) — 분포 비교가 필요할 때
*"Measures of agreement between computation and experiment: Validation metrics."*
*J. Computational Physics* 217(1):5–36.
검증 지표는 **반복 횟수를 반영한 신뢰구간을 반드시 동반해야 하고, 실험 산포가 커서 얻어진 일치를
보상해서는 안 된다**고 명시적으로 주장. 우리가 피하려는 병리 그 자체.

- **Ferson, Oberkampf & Ginzburg (2008)**, *CMAME* 197 — **area metric**(모델 CDF vs 경험 CDF 의 L1
  거리) + u-pooling. **평균이 아니라 분포**를 비교할 때 (힘 요동 축) 올바른 도구.
- *Structural and Multidisciplinary Optimization* (2021), "A comparative study of statistical
  validation metrics with consideration of variance to address type II errors" —
  **"실험 분산이 크면 검증을 손쉽게 거짓 통과한다"** 의 인용처.

### 2.3 노이즈 실링 (Noise ceiling) — 최고의 개념 프레이밍과 최고의 그림
**Schoppe, O., Harper, N. S., Willmore, B. D. B., King, A. J., & Schnupp, J. W. H. (2016).
"Measuring the Performance of Neural Models." *Frontiers in Computational Neuroscience* 10:10.**
코드: github.com/OSchoppe/CCnorm

```
CC_norm = CC_abs / CC_max
    CC_max = 시행간 변동성을 고려했을 때 "완벽한 모델"이 달성 가능한 상관의 상한
    추정법 (a) split-half — 반복을 반으로 갈라 절반↔절반 상관, 무한 시행으로 외삽
           (b) signal power / noise power 해석적 분해 (리샘플링 불필요)
```

**한 문장:** *"어떤 모델도, 아무리 완벽해도, 검증 대상 데이터 자신의 신뢰도를 넘을 수 없다."*
- **Nili et al. (2014)**, *PLOS Comput Biol* 10(4):e1003553 — RSA 노이즈 실링의 **상·하한 밴드**
  플로팅 관례. 그림에 음영 밴드를 깔고 모델 점수가 그 안에 드는지 보여주는 방식.
- 고전 연결: Spearman–Brown split-half 신뢰도 보정. "이건 그냥 신뢰도 이론 아니냐" 는 반문에
  "맞다, 그게 요점이다" 로 답할 수 있게 해준다.

⚠️ **로보틱스 선례 없음.** 계산신경과학에서 명시적으로 수입한다고 밝힐 것. **선두로 내세우지 말고**
V&V 20 으로 시작한 뒤 설명·그림 용도로 쓴다.

### 2.4 ISO 9283 — 로보틱스 native 선례 (한 문장짜리 방탄복)
*Manipulating industrial robots: performance criteria and related test methods.*
**pose accuracy 와 pose repeatability 를 별개의 필수 보고 항목으로 이미 표준화**하고 있다.
우리 비율은 같은 개념적 수를 자세 대신 힘/흙 과제에 적용한 것.
→ **"이건 지어낸 지표 아니냐" 는 반문을 한 문장으로 무력화한다.**

### 2.5 분산분해 — 실제 추정 기계
설계가 중첩(흙 준비 배치 → 굴착 위치 → 반복 시행)이므로 one-way/two-way random-effects ANOVA 로
σ²_batch, σ²_site, σ²_trial 을 분리한다. **§1.1 의 함정(흙 준비 표류가 반복성으로 위장)을 막는 유일한 장치.**
- Shrout, P. E., & Fleiss, J. L. (1979). *Psychological Bulletin* 86(2):420–428. (ICC 분류)
- Chen, G., et al. (2018). *Human Brain Mapping* 39(3):1187–1206. (혼합효과 ICC)

### 2.6 Gauge R&R / AIAG MSA — 어휘는 유용, 선례는 약함
%GRR, precision-to-tolerance, **ndc = 1.41 × σ_part/σ_GRR** ("측정계가 구별 가능한 등급 수").
ndc 개념이 특히 유용: **"우리 실험 장치가 실제로 분해할 수 있는 sim 충실도 등급이 몇 개인가."**
- **ISO 22514-7:2021** (AIAG 보다 학술 인용에 적합)
- 다리 인용: **Li, Y. et al. (2019). "Quantifying Repeatability, Reproducibility, Sources of Error
  and Capacity of a Measurement: Demonstrated Using Laboratory Soil Plasticity Tests."
  *Advances in Civil Engineering* 2019:4539549.** ← **흙 시험에 Gauge R&R 적용.** 우리와 한 걸음 거리.

⚠️ 로봇 실험·시뮬레이션 검증에 MSA 를 적용한 논문은 못 찾음. **빌려온 용어**로 제시할 것.

---

## 3. 변수 집합 — 무엇을 잴 것인가

`[std]`=문헌 표준 · `[cheap]`=값쌈 · `[novel]`=우리가 처음

### 축 1 — 힘/촉각 (주축)
| 변수 | 단위 | 비고 |
|---|---|---|
| **평균 저항력** | N | `[std][cheap]` 지반역학·경운·굴착에서 가장 많이 보고. FEE 가 직접 예측 |
| 첨두 저항력 | N | `[std][cheap]` 표준이나 평균보다 훨씬 시끄럽다. 둘 다 보고 |
| ⭐ **힘–깊이 곡선의 d² 계수** `F = a·d² + b·d + c` 의 **a** | N/m² | `[std]` **곡선이 아니라 계수 a 를 지표로 보고할 것.** 결과 시험이 아니라 **메커니즘 시험** — 가진 것 중 가장 강한 단일 검증 표적. Albert et al. 1999; Reece 1964 γN_γd² 항 |
| 힘 방향비 (접선/법선) | – | `[std]` 크기는 맞고 방향이 틀린 건 실재하는 진단 가능한 실패 모드 |
| 충격량 ∫F dt | N·s | `[cheap]` 시간 정렬 오차에 훨씬 강건. 값싼 보험 |
| ⭐ **고역통과 힘 잔차의 RMS** `σ_fluct` | N | `[novel][cheap]` 물리는 확립(Albert 2001; Pugnaloni 2022), **검증 표적으로 쓴 사례 없음.** 아래 §3.1 |
| 힘 신호 PSD 기울기 (stick-slip 대역) | dB/dec | `[novel]` 한 단계 더. 센서 대역폭 ≫ stick-slip 대역이어야 하고 팔 구조 공진과 분리 필요 |

### 축 2 — 지형/물질 상태 (관측이자 **통제변수**)
| 변수 | 단위 | 비고 |
|---|---|---|
| ⭐ **매 시행 전 벌크밀도 / 패킹분율 φ** | kg/m³ | `[std][cheap]` **타협 불가.** Li et al. 2009 *PNAS*: **φ 5% 미만 변화가 성능을 극적으로 바꾼다.** 통제·측정 안 하면 σ_real 이 "고유 노이즈" 가 아니라 **흙 준비 표류**를 재고 비율 전체가 해석 불능 |
| 콘 관입 저항 (CPT/DCP) | MPa | `[std][cheap]` 흙 상태의 표준 대리지표 |
| 굴착 후 높이장 (고랑/berm 기하) | m | `[std][cheap]` Isaac 높이장과 직접 대응. 가장 값싸고 자연스러운 지형측 관측 |
| 결과 파일의 안식각 | ° | `[std][cheap]` **단, 방법 의존성이 크다**(Al-Hashemi & Al-Amoudi 2018). 방법 고정·명시 + 자체 반복성 측정 |
| 함수비, 입도분포 | %, mm | `[std][cheap]` 고정 조건으로 보고. 수 % 습기만으로 apparent cohesion 이 생겨 비점착 FEE 가정이 깨진다 |
| (선택) PIV 흙 변형장 | m/s | `[std]` 유리 측벽 2D 상자. 비싸지만 메커니즘 검증의 정답 |

### 축 3 — 동작
| 변수 | 단위 | 비고 |
|---|---|---|
| **버킷 tip 궤적, 정규화 DTW** | – | `[std][cheap]` Aoshima & Servin `E_x^DTW = d_φ(x,x̂)/(N·L_norm)`. **점별 유클리드는 타이밍 오프셋에 지배당한다** |
| 관절각 / 실린더 신장 | rad, m | `[std][cheap]` 정규화 MAE |
| 명령 대비 **달성 절삭깊이** | m | `[cheap]` 흙 모델의 *결과*라 단순 기구학 재생이 아니라 진짜 정보를 준다 |
| IMU tilt RMS | ° | `[novel]` 토공 sim2real 관측축으로 미사용 |

### 축 4 — 생산성
| 변수 | 단위 | 비고 |
|---|---|---|
| 사이클당 굴착 부피 | m³ | `[std][cheap]` 높이장 차분 |
| 버킷 적재질량 / fill factor | kg, – | `[std][cheap]` fill factor = 적재부피 ÷ **SAE J296** 정격 버킷 용량. **측정 프로토콜 표준은 없다 — 우리가 정의하고 명시** |
| 사이클당 기계일 | J | `[std][cheap]` ∫τ·ω. Aoshima & Servin 헤드라인 지표(gap 17~21%) |
| ⭐ **비에너지 = W / V_굴착** | **J/m³** | `[std(광업)][cheap]` **단일 헤드라인 스칼라로 추천.** 힘 축과 생산성 축의 자연스러운 결합이고, **스케일 불변**이라 축소 모형에서 특히 정당하다(절대 힘은 외삽에 무의미) |
| 사이클 시간 | s | `[std][cheap]` 완결성용. 제어기가 결정하므로 충실도 신호로는 약함 |

**자원이 빠듯할 때 최소 집합:** 평균 저항력 · **d² 계수 a** · **비에너지 J/m³** · 굴착 부피 ·
굴착 후 높이장 RMS · tip DTW **+ 매 시행 벌크밀도·CPT 를 공변량으로 기록.**
여기에 `σ_fluct` 하나만 novel 로 추가.

### 3.1 ⭐ 힘 요동 통계 — 가장 유망한 novelty 틈

- **Albert, R., Pfeifer, M. A., Barabási, A.-L., & Schiffer, P. (1999). "Slow Drag in a Granular
  Medium." *Physical Review Letters* 82(1):205–208.** — 드래그력이 **깊이에 대해 명백히 2차**.
  그리고 **측정 불확실도 ±1~5% 가 힘 요동 자체에서 나온다** — 즉 *요동이 곧 노이즈 바닥이다.*
  우리 논지를 물리 쪽에서 직접 지지한다.
- **Albert, I., et al. (2001). "Stick-slip fluctuations in granular drag." *Physical Review E*
  64:031307.** — **평균 드래그력도 요동도 입자–물체 표면 접촉 성질과 무관하다.**
  ⇒ 요동 signature 는 **버킷의 트라이볼로지 잡음이 아니라 벌크 물질 성질**이다. 검증 표적으로 정당.
- **Pugnaloni, L. A., et al. (2022). "Universal features of the stick-slip dynamics of an intruder
  moving through a confined granular medium." *Physical Review E* 105(4):L042902.** —
  **슬립당 평균 에너지 방출이 마찰계수와 무관**, φ/φ₀ 로 데이터 붕괴.

> **정직하게 예상되는 결과:** FEE + 높이장 carve 에는 force chain 물리가 **없다.** 이 시험을 크게
> 실패할 것이 거의 확실하다. **그게 요점이다** — "평균은 맞추는가" 와 "메커니즘을 맞추는가" 를
> 분리하는 진단이 된다. 실패를 결과로 보고하면 유효범위(validity envelope) 기여가 된다.

---

## 4. P4 격자 — 구체화

### 4.1 두 축

**축 1: 관입 깊이 `d₀`** — 관입 종료 시점의 tip 이 국소 지표면 아래로 들어간 깊이.
- 모델 스케일 범위 예: **1, 2, 3, 4, 5 cm** (5수준)
- 물리: 얕으면 버킷이 안 차고, 깊으면 저항이 유압 권한을 넘어 스톨. **고전적 굴착 트레이드오프.**
- 구현: `planner` 의 반경 재타겟과 같은 방식으로 ep_0044 tip 경로를 수직 워프.

**축 2: 컬 개시 시점 `τ_curl`** — 끌기 구간의 몇 % 지점에서 버킷 회전을 시작하는가.
- 범위: **0.0, 0.25, 0.5, 0.75, 1.0** (끌기 길이 대비 분율, 5수준)
- 물리: 일찍 컬하면 얕게 퍼서 흘리고, 늦게 컬하면 이미 저항이 커져 스톨하거나 버킷이 이미 참.
- 구현: FSM SCOOP 국면 안에서 버킷 관절 궤적의 위상만 이동. **가장 작은 코드 변경.**

**⇒ 5 × 5 = 25 후보.** 둘 다 ep_0044 궤적의 워프로 구현되므로 새 궤적 생성기가 필요 없다.

### 4.2 성능 스칼라 (ρ_s 를 계산하려면 하나여야 한다)
- **1차 (힘 계측 전에도 가능):** **스쿱당 굴착 부피** [m³] — 저울 정답으로. 해석 직관적.
- **2차 (압력센서 후):** **비에너지 J/m³** — 더 좋은 스칼라. §3 축4 참조.
- 스톨해서 못 판 후보는 부피 ≈ 0 → 자연스럽게 최하위. 별도 처리 불필요.

### 4.3 실험량 견적
| 항목 | 회수 | 시간 |
|---|---|---|
| σ_real (기준 조건 반복) | 10~15 | 1~2 시간 |
| 25 후보 × 1 반복 | 25 | ~3 시간 |
| 25 후보 × 3 반복 (권장) | 75 | ~1일 |
| 표류 감시 (k회마다 기준 조건 삽입) | +8 | 포함 |

굴착 1분 + 모래상자 재조성 5분 가정. **하루면 끝난다.**

---

## 5. ρ_s 와 regret — 그리고 노이즈 실링

### 5.1 정의
25 후보 각각에 대해 sim 예측 성능 `s_i` 와 실기 측정 성능 `r_i` 를 얻는다.

**순위상관 ρ_s (Spearman):** `s` 를 1~25 로 순위매기고, `r` 도 1~25 로 순위매긴 뒤 두 순위벡터의
Pearson 상관. **왜 순위인가:** sim 이 계통적으로 20% 더 많이 판다고 예측해도 *고르는* 데는 아무
문제가 없다. 순위상관은 **단조변환에 불변**이라 "절대값을 맞추는가" 와 "어느 쪽이 나은지 아는가" 를
분리한다.

**전이 후회 (transfer regret):** sim 이 17번을 최고라고 한다 → 실기에서 17번을 돌려 0.42 L 을 얻었다
→ 그런데 실기 실제 최고는 9번의 0.55 L 이었다 → **regret = 0.13 L (상대 24%).**
**sim 을 믿은 대가.** 엔지니어가 실제로 신경 쓰는 숫자다.

**둘은 상보적이다.** ρ_s 는 전역 순서 품질, regret 은 꼭대기만. 중간 순위를 헷갈려도 최고점만 찾으면
ρ_s 는 나쁘고 regret 은 0 일 수 있다. **둘 다 보고.**

**⚠️ 기준선을 반드시 함께 보고:** ① 무작위 선택의 기대 regret ② L0(미보정 sim)의 regret.
이 둘이 없으면 우리 숫자에 의미가 없다.

### 5.2 ⭐ 노이즈 실링 — 여기가 우리 기여

`r_i` 자체가 유한 반복의 표본평균이라 **잡음이 있다.** 따라서 완벽한 sim 도 ρ_s = 1 을 달성할 수 없다.
Kadian(2020)은 이걸 다루지 않고 암묵적 목표를 1.0 으로 둔다.

```
split-half 실링:  실기 반복을 무작위로 반씩 갈라 두 세트의 순위를 매기고
                  ρ_s(real_A, real_B) 를 계산 → Spearman–Brown 으로 전체 반복 수에 보정
                  = ρ_max  (달성 가능한 상한)

정규화 예측성:    ρ̂ = ρ_s(sim, real) / ρ_max
```

**ρ̂ = 1 이면 sim 이 데이터가 허용하는 한계까지 예측한다.** 이게 §원리1 의 σ_real 아이디어를
순위 지표에 적용한 것이고, **Kadian 의 SRCC 에 없는 바로 그 부분**이다.
(추정법·코드: Schoppe et al. 2016 `CC_norm`; 밴드 플로팅: Nili et al. 2014)

**⚠️ 사전 점검 (P4 전 필수):** `σ_real ≳ σ_between` 이면 실기 자신이 후보를 구별 못 한다 →
ρ_max 가 낮아 어떤 sim 도 좋아 보일 수 없다. **격자 범위를 σ_between 이 충분히 커지도록 잡아야 한다.**
→ P3 의 σ_real 측정이 P4 격자 설계의 입력이다. 순서를 지킬 것.

---

## 6. 미검증 항목
- Shrout & Fleiss (1979) — 재확인 안 함 (고전, 안전)
- Ferson et al. (2008) *CMAME* 197 쪽수 미확인
- Kondic et al. (2019) *PRE* 100:032905 저자 목록 미추출
- 광업 비에너지(specific digging energy) 문헌 — 존재는 확인, 저자·게재지 미확인
- Gauge R&R 로보틱스 적용 사례 — **없음**(부정 결과)
- 노이즈 실링 로보틱스 적용 사례 — **없음**(부정 결과)
- 힘 요동 통계를 sim 검증 표적으로 쓴 사례 — **없음**(부정 결과)
