# SOIL_MODEL — 우리가 쓰는 토양 저항 모델 (고전 지반역학 기반)

> 연구원 기준: **Terzaghi·Mohr-Coulomb 같은 고전 지반역학 계산과 물성치(단위중량 γ,
> 점착력 c, 내부마찰각 φ)에 기반하면, 순수 수치검증이 없어도 지반 쪽에서 합리적으로
> 받아들인다.** — 우리 1차 모델(FEE)은 **바로 그것에 정확히 부합한다.** 아래가 그 근거.

구현: `excavator_core/soil.py` · seed 상수: `interface.py` `SOIL_*` · 숫자검증: `tools/soil_probe.py`

---

## 한 줄 답

우리가 쓰는 1차 모델 **FEE(Fundamental Equation of Earthmoving, Reece 1964)** 는
**Terzaghi 지지력 이론 + Mohr-Coulomb 파괴기준을 굴착 날에 적용한 것**이다. 파라미터가
곧 고전 물성치(γ, c, φ, 그리고 토양-강재 계면마찰 δ)다. 새 물리를 지어낸 게 아니다.

---

## 1. 토대: Mohr-Coulomb 파괴기준

흙이 전단으로 파괴되는 조건 (지반역학의 근간):

```
τ_f = c + σ_n · tan(φ)
```

- `τ_f` 파괴면 전단강도, `σ_n` 파괴면 수직응력
- `c` 점착력(cohesion), `φ` 내부마찰각(internal friction angle)

이게 **모든** 고전 굴착/지지력 해석의 출발점이다.

## 2. Terzaghi 지지력 → FEE (같은 뼈대)

Terzaghi 극한지지력 (3항 구조):

```
q_ult = c·Nc + q·Nq + ½·γ·B·Nγ
```

세 항 = **점착 · 상재하중(surcharge) · 흙무게**, 각 항에 무차원 계수 `N*`(φ의 함수).

**Reece FEE 는 정확히 같은 뼈대를 "날이 흙쐐기를 미는 문제"에 적용한다.** 날 앞의 흙이
Mohr-Coulomb 파괴면을 따라 쐐기로 파괴된다고 보고 **극한평형(limit equilibrium)** 힘균형을
풀면, 날에 걸리는 절삭력이 나온다:

```
F/w = γ·d²·Nγ  +  c·d·Nc  +  Q·Nq  +  cₐ·d·Nca
       └무게┘     └점착┘     └상재┘    └계면점착┘
```

- `w` 날 폭, `d` 관입깊이
- 네 항 = 흙무게 · 점착 · 상재하중 · **토양-강재 부착(adhesion)** (Terzaghi 3항 + 계면항)

무차원 계수 (rake각 ρ, 파괴각 β, φ, δ 의 함수 — `soil.fee_n_factors`):

```
Nγ = (cotρ + cotβ)·sin(α+φ+β) / [2·sin(δ+ρ+φ+β)]
Nc = cos(φ) / [sin(β)·sin(δ+ρ+φ+β)]
Nq = sin(α+φ+β) / sin(δ+ρ+φ+β)
Nca = −cos(ρ+φ+β) / [sin(ρ)·sin(δ+ρ+φ+β)]
```

파괴각 `β` 는 극한평형 그대로 **임계 파괴면**(무게항 최소)으로 정한다: `β* = argmin_β Nγ`
(`soil.fee_failure_angle`, 평지 근사 β=π/4−φ/2 와 정합). = 사면·지지력에서 임계 slip면 찾는 것과 동일 논리.

## 3. 파라미터 = 표준 실내시험으로 재는 고전 물성치

| 기호 | 의미 | 단위 | 어떻게 얻나 (고전 지반역학) |
|---|---|---|---|
| γ | 단위중량 (=ρ·g) | N/m³ | 벌크밀도 측정 |
| c | 점착력 | Pa | **직접전단시험** / 삼축시험 |
| φ | 내부마찰각 | ° | **직접전단시험** / 삼축시험 |
| δ | 토양-강재 계면마찰각 | ° | 계면전단시험 (경험칙 δ≈(0.5~0.8)φ) |
| Q | 상재하중/폭 | N/m | 날 앞 축적 흙 (기하) |
| cₐ | 토양-강재 부착 | Pa | 계면시험 |

**→ 이 표가 연구원이 말한 바로 그 내용이다.** γ, c, φ 는 모래상자 흙을 직접전단시험 한 번
돌리면 나온다. 모델은 그 순간 **측정된 고전 물성치만으로 완전히 확정**된다.

## 4. "실물 힘 데이터"의 역할 — 재정리 (연구원 의견 반영)

앞서 내가 "실물 힘 로그로 파라미터를 맞춘다"고 했는데, 연구원 기준에 맞춰 **더 정확히**:

- **파라미터는 실내시험(직접전단 등)으로 먼저 잰다** — γ, c, φ, δ. 힘 로그로 "지어내는" 게 아니다.
- 그 물성치를 FEE 에 넣으면 모델이 확정된다. (여기까지가 고전 지반역학, 수용됨)
- **굴착 힘 로그는 *검증*용** — "측정 물성치로 예측한 절삭력이 실제 측정력과 맞는가."
  맞으면 모델이 우리 흙·스케일에 유효함을 *입증*(논문 stage 2 gap 정량화).
- `soil.fit_zeta_scale` 는 스케일(1:14.5) 흡수용 **보조 노브**일 뿐, c/φ/γ 를 대체하지 않는다.

즉 **모델의 정당성은 실내시험 물성치에서 나오고, 힘 로그는 검증**이다. 이게 지반 쪽이 받는 순서.

## 5. RFT 는 어디에 있나 (고전 아님, 빠른 3D 보조)

`RFTModel`(3D Resistive Force Theory)은 **terradynamics(입자물리 경험식)** 이지 고전 지반역학이
아니다. 저항응력 σ=ζ·depth 를 버킷면 요소마다 적분해 **3D 반력+lift** 를 준다 (FEE 스칼라론
못 주는 기체 들썩임 반력용). 장점은 빠르고 3D, 단점은 계수 ζ 가 c/φ 같은 고전 물성치가 아님.

**따라서 지반 수용이 필요한 곳엔 FEE 를 앞세우고, RFT 는 FEE 가 거친 3D 반력을 보완**하는
역할로 둔다. 둘을 공통 인터페이스(`ContactState`→`ResistanceWrench`) 뒤에 둔 이유: 실물 힘·
물성 데이터가 어느 쪽을(혹은 둘 다) 언제 쓸지 판정하게.

## 6. 지금 코드 상태 (정직히)

- `soil.py` : FEE·RFT 구현 + 공통 인터페이스 + 보정 seam. **순수 numpy(골든 룰).**
- seed 값(interface.py `SOIL_*`)은 **문헌값**(건조모래 γ≈15.7 kN/m³, φ=30°, δ=20°, c=0).
  전부 `[SEED]` 태그 — 확정 아님. **모래상자 흙 실내시험 오면 교체.**
- 아직 **sim 물리에 미결합** — `soil.py` 는 힘을 *계산*만. Isaac 결합은 `soil_apply_probe.py`
  로 외력 인가 API 확정 후.
- 숫자검증(`tools/soil_probe.py`): FEE 깊이 단조·≈depth²(무게항 지배), RFT 관입 저항·rake날 lift.

---

### 더 공부할 키워드 (claude chat 용)
Mohr-Coulomb failure criterion · Terzaghi bearing capacity (Nc, Nq, Nγ) · passive earth
pressure · limit equilibrium · Reece 1964 fundamental earthmoving equation · McKyes soil
cutting · direct shear test (c, φ) · soil-tool interface friction δ · (비교군) resistive
force theory / terradynamics (Li·Zhang·Goldman, Agarwal·Kamrin).
