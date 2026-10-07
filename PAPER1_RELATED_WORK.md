# PAPER 1 선행연구 — novelty 경계와 위협

> 2026-08-16 웹 조사. **⚠️ 서지정보 일부 미검증** — §5 참조. 투고 전 Scopus/WoS 로 재확인 필수.

---

## 0. 요약 — 무엇이 살아남고 무엇이 죽었나

| 우리가 하려던 주장 | 판정 |
|---|---|
| FEE 계열 해석적 흙 모델을 실시간 굴착 sim 의 surrogate 로 | **이미 있음** (Egli & Hutter 2022, ExT 2025) |
| 높이장 carve + active zone 지형 변형 | **이미 있음** (Servin 2021, agxTerrain) |
| RGB-D 높이맵 오차를 굴착 sim-real 지표로 | **이미 있음** (Liu·Li·Hauser 2025, L-GBND) |
| 실기 굴착의 sim-real gap 을 정량화 | **이미 있음** (Aoshima & Servin 2025, "~10%") |
| **sim-실기 순위상관(ρ_s)을 전이 지표로** | **이미 있음 — SRCC (Kadian et al. 2020).** ❌ 내가 novel 이라 한 건 오류 |
| **gap 을 실기 자신의 반복 변동성으로 정규화** | ✅ **선례 없음.** 8가지 질의로 못 찾음 |
| **기계 밖 독립 실험으로만 보정 → 고정 → 과제 예측** | ✅ **굴착 분야에 선례 없음** |
| **1:14.5 실유압 굴착기를 실제 모래에서 + 1g 스케일 문제 정면 처리** | ✅ **공백** (Karanfil & Ravani 2025 가 정확히 이 구멍을 남김) |
| **{높이맵 + 엔코더 + IMU tilt + 부피} 동시 검증** | ✅ 조합은 미청구. 특히 **IMU tilt 축은 완전 미사용** |

**⇒ novelty 를 "모델"에서 "측정 방법론"으로 옮겨야 한다.** 우리 기여는 분자(더 좋은 흙 모델)가
아니라 **분모(무엇으로 나눌 것인가)** 와 **보정의 비순환성**이다.

---

## 1. 최대 위협 3개

### RISK 1 — Aoshima & Servin (2025), *Multibody System Dynamics* 64(1):121–148
DOI [10.1007/s11044-024-10005-5](https://link.springer.com/article/10.1007/s11044-024-10005-5) · [arXiv:2310.05765](https://arxiv.org/html/2310.05765v3)

Komatsu WA320-7 휠로더(15.2 t) 실제 자갈 굴착 vs AGX 시뮬레이터 8종. 지표: 힘·속도 정규화 MAE,
**버킷 궤적 DTW**, 적재질량·기계일 상대오차. 결론 **"평균 gap ~10%"**.

**방어:** ① 관측이 전부 **기계 내부·로드핀 기반 힘**이지 온보드 인지가 아니다. ② **반복 변동성을
보고하지 않았다** — 즉 그 10% 가 좋은 건지 나쁜 건지 해석 불가능하다. ③ 흙 모델이 상용 멀티스케일
DEM 하이브리드이지 고전 해석 모델이 아니다. ④ full-scale.
**⇒ 이들을 "우리가 확장하는 state of the art" 로 인용하고, 우리 기여는 분자가 아니라 분모라고 명시.**

### RISK 2 — Karanfil & Ravani (2025), "Scaling Digital Twin Models", [arXiv:2509.16209](https://arxiv.org/abs/2509.16209)

EVERUN ER12(3.3 t)·Komatsu WA475(26 t)·**Kabolite 11 kg 미니어처**(~300× 질량 스케일)를 AGX +
Buckingham-Pi + 신경망 보정으로 연결. 오차 42.0% → 4.29%.

**방어(강력하고 사실적):** **미니어처 검증에 입상 매질을 전혀 쓰지 않았다 — 정적 기지 하중뿐이고,
흙 물성 스케일링은 다루지 않는다고 본인들이 명시했다.** 우리 논문이 정확히 그 구멍에 들어간다.
**⇒ 반드시 눈에 띄게 인용할 것.** 안 하면 아는 리뷰어는 "놓쳤다" 고 판단한다.

### RISK 3 — Kadian et al. (2020), *IEEE RA-L* 5(4):6670–6677, **SRCC**
DOI [10.1109/LRA.2020.3013848](https://ieeexplore.ieee.org/document/9158349/) · [arXiv:1912.06321](https://arxiv.org/abs/1912.06321)

**Sim-vs-Real Correlation Coefficient** — 여러 에이전트에 대해 sim 성능과 실기 성능의 상관.
"시뮬레이터의 가치는 절대 정확도가 아니라 **예측성/순위 보존**" 이라는 주장 자체가 이미 논문이다.

**⇒ 내 이전 제안 수정.** ρ_s 를 novel 로 내세우면 안 된다. **"확립된 sim2real 예측성 지표(SRCC)를
토공 분야에 처음 도입"** 으로 위치시키고, **novel 은 반복 변동성 정규화** 쪽에 둔다.
(Kadian 도 평균 성능으로 SRCC 를 계산하고 실기 분산으로 정규화하지 않는다 — 여기가 우리 틈.)

### 기타 위협
- **Egli, Gaschen, Kerscher, Jud & Hutter (2022)**, RA-L 7(4):9778–9785, "Soil-Adaptive Excavation
  Using RL" — RaiSim + **FEE 기반 해석 흙 모델**, 입자법은 느려서 배제, **c·φ·γ 를 도메인 랜덤화**.
  **정량 sim-real 숫자 없음(궤적 비교가 시각적)**, 흙 물성 독립 측정 없음.
  ⇒ 우리 축: **랜덤화 대신 식별, 정성 대신 정량.**
- **Karanfil, Lindmark, Servin, Torick & Ravani (2025)**, *Digital Twin* — 로드핀 힘에 수동 시행착오
  보정, 오차 74%→10%. **기계 자신의 데이터로 보정 = 순환적.** 우리 보정은 실패할 수 있고 저들은 없다.
- **Aluckal et al. (2025) TERA**, [arXiv:2501.01430](https://arxiv.org/abs/2501.01430) — 실기 조이스틱
  입력 재생 + **온보드 경사계 관절속도 비교**, 경로 RMSE 1.376 m. 단일 시행, 지형·부피 없음.
- **Liu, Li & Hauser (2025) L-GBND**, [arXiv:2503.23270](https://arxiv.org/html/2503.23270) — UR5e +
  RGB-D **높이맵 L1** 을 sim-real 지표로. 학습 GNN, 탁상 로봇팔, 실기 100 궤적을 *피팅*에 사용.
- **Servin, Berglund & Nystedt (2021)**, AMSES 8:11 — agxTerrain. 높이장+유동화질량+active zone.
  **"실제 데이터 검증 결여" 를 본인들이 명시.** 상용 폐쇄.
- **Brown, Treers & Daltorio (2026) RFT-SiM** — MuJoCo 안의 3D-RFT, 하드웨어 검증.
  ⇒ RFT 를 **보조/선택**으로만 두면 충돌 없음(저쪽은 보행, 재료 제거 없음).

---

## 2. 살아남은 기여 (이 순서로 쓴다)

1. **반복성 정규화 gap.** 토공은 물론 로보틱스 전반에서 선례를 못 찾았다. 모두가 "10%, 5%, 15%"
   라고만 쓰고 그것이 실험 자체의 노이즈 바닥보다 위인지 아래인지 말하지 않는다.
   → **"기계의 반복성 포락선을 디지털트윈 충실도의 분모이자 정지 기준으로 도입한다."**
2. **비순환 보정.** Egli=랜덤화, Karanfil=기계 자신의 로드핀(순환), Abdolmohammadi=sim 힘,
   달 DEM 계열=실내시험으로 보정하되 검증도 실내 힘. **"직접전단 + 직선 블레이드 드래그 → 파라미터
   동결 → 굴착 사이클 관측 예측"** 은 미청구. **블레이드 드래그를 보정 프리미티브로 쓰는 게 핵심 수.**
3. **다중모달 온보드 관측 집합.** TERA=관절+경로, Aoshima=힘+질량+일, L-GBND=높이맵.
   **넷을 한 기계에서 한 모델로 동시에 검증한 사례 없음.** 특히 **IMU tilt(가벼운 기체가 굴착 반력에
   기울어지는 것)는 토공 sim2real 관측축으로 전혀 안 쓰였다.**
4. **축소 스케일 실유압 굴절 굴착기 + 실제 입상토 + 1g 스케일 문제 정면 처리.**
   Karanfil & Ravani 는 흙을 피했고, Abdeldayem & Tekeste 는 인공토 블레이드였다.
   **포지셔닝 문장:** "우리는 프로토타입 스케일로의 외삽을 주장하지 않는다. **파라미터를 독립 측정한
   바로 그 응력 수준에서 모델 형식이 유효함**을 주장한다."
5. Isaac Sim 상의 개방형 GPU-경량 고전 지반역학 surrogate (공학적 기여, 약함 — 부차로).

**권장 포지셔닝 문장 (초록용):**
> 선행연구는 FEE 계열 해석적 흙 모델이 정책 학습에 충분히 빠르며(Egli 2022), 상용 멀티스케일 지형
> 모델이 full-scale 휠로더 굴착을 ~10% 로 재현함(Aoshima & Servin 2025)을 확립했다. 확립되지 않은
> 것은 (a) **기계 외부의 독립 벤치 실험만으로 보정한** surrogate 가 **온보드 센서로 관측되는** 굴착
> 결과를 예측하는가, (b) 보고된 sim-real 오차가 **실기 자신의 반복성** — 디지털트윈에 의미 있는
> 유일한 바닥 — 대비 어디에 있는가 이다.

---

## 3. 저구속압 — 우리가 발명한 게 아니다 (중요한 정정)

- **Bolton (1986)**, *Géotechnique* 36(1):65–78 — `I_R = I_D(Q − ln p′) − R`, `φ′_pk − φ′_cv = 3I_R`
  (삼축) / `5I_R` (평면변형). **Bolton 본인이 I_R ≤ 4 로 상한을 두고 p′ ≳ 150 kPa 보정이라 경고.**
- **Chakraborty & Salgado (2010)**, *JGGE* 136(3):527–532 — **핵심 현대 참고문헌.** Toyoura 모래
  저구속압 삼축시험, **Bolton 의 I_R ≤ 4 상한이 저압에서 지지되지 않음**을 보이고 저압 영역 Q 를 수정.
  → 우리의 ~0.5 kPa 운용점을 "얼버무림" 이 아니라 **알려진 특성화된 문제**로 정당화해주는 인용.
- **Rousé (2018)**, *Soils and Foundations* 58(5) — **저연직응력 직접전단시험**에서 φ′_cv.
  우리가 쓸 바로 그 장비·응력대. 방법론 필수 인용.

**⇒ "저구속압 전단시험을 우리가 개척한다" 고 쓰면 안 된다.** Chakraborty·Salgado 와 Rousé 소유.
**우리 몫은:** 표준 프로토콜이 부재한 상태에서 **두 독립 경로(저압 직접전단 + 블레이드 드래그
역식별)를 병기하고 차이를 정직하게 보고**하는 것. 그게 방법론 기여다.

---

## 4. MUST-CITE (15 + 3)

**기초**
1. Reece, A. R. (1964). *Proc. IMechE Conf. Proc.* 179(6), 16–22. DOI 10.1243/PIME_CONF_1964_179_134_02
2. McKyes, E. (1985). *Soil Cutting and Tillage*. Elsevier, Dev. in Agric. Eng. Vol. 7.
3. Bolton, M. D. (1986). *Géotechnique* 36(1), 65–78. DOI 10.1680/geot.1986.36.1.65
4. Blouin, S., Hemami, A., & Lipsett, M. (2001). *J. Aerospace Eng.* 14(3), 102–111.

**저응력 흙 강도 (우리 보정 영역)**
5. Chakraborty, T., & Salgado, R. (2010). *JGGE* 136(3), 527–532.
6. Rousé, P. C. (2018). *Soils and Foundations* 58(5). DOI 10.1016/j.sandf.2018.06.005

**스케일링**
7. Karanfil, D., & Ravani, B. (2025). "Scaling Digital Twin Models." arXiv:2509.16209
8. Abdeldayem & Tekeste (2024). *J. Terramechanics* 116, 101001.
9. Garnier, J., et al. (2007). *Int. J. Phys. Modelling in Geotechnics* 7(3), 1–23.
10. Wood, D. M., et al. "On the use of 1g physical models…" *JRMGE*. ← **1g 소형모델의 방법론적 명분**

**시뮬레이터 내 흙 surrogate**
11. Servin, M., Berglund, T., & Nystedt, S. (2021). *AMSES* 8, 11.
12. Agarwal, S., Goldman, D. I., & Kamrin, K. (2023). *PNAS* 120(4), e2214017120.

**굴착 sim2real / 디지털트윈**
13. Aoshima, K., & Servin, M. (2025). *Multibody System Dynamics* 64(1), 121–148.
14. Egli, P., Gaschen, D., Kerscher, S., Jud, D., & Hutter, M. (2022). *IEEE RA-L* 7(4), 9778–9785.
15. Karanfil, D., Lindmark, D., Servin, M., Torick, D., & Ravani, B. (2025). *Digital Twin*.
16. Jud, D., et al. (2021). *Automation in Construction* 129, 103783. ← **투고지 앵커**

**평가 방법론 (생략 불가)**
17. Kadian, A., et al. (2020). *IEEE RA-L* 5(4), 6670–6677. ← SRCC
18. Aluckal, C., et al. (2025). "TERA." arXiv:2501.01430
19. Luengo, O., Singh, S., & Cannon, H. (1998). *IEEE/RSJ IROS* 3, 1900–1906.

---

## 5. ⚠️ 미검증 서지 (투고 전 반드시 확인)

- Blouin·Hemami·Lipsett (2001) — 저자명이 검색 질의 일치로만 확인됨
- Bolton (1986) DOI — ICE 라이브러리 403, 저자 PDF 헤더에서 권·호·쪽 확인
- Egli & Hutter (2022) "A General Approach…" 권 번호 (7(2) 로 추정)
- ExT (arXiv:2509.14992) 연도 (HTML 은 2024, arXiv ID 는 2025-09)
- Liu·Li·Hauser L-GBND 게재지·연도 미기재
- Abdolmohammadi et al. — 게재지 추정, preprint 로 취급
- Mahajan et al. (2025) RA-L 10(4) — 저자·DOI 미확인
- Tan et al. (2005/2012) — 2012 논문 저자·권·쪽 미확인
- "Physical similarity and scale effects in soil-machine systems" (1968) — **저자 미상**
- Garnier et al. (2007) — 2차 출처 기반

**추가 권장 스윕:** *Journal of Terramechanics* 2018–2026 + ISTVS proceedings 를 Scopus/WoS 로
직접 훑을 것 (웹 검색이 잘 색인하지 못하는 영역). 2026년 ETH RSL preprint 도 확인.

**정직한 부정 결과:** "sim-real gap 을 실기 반복성으로 정규화" 는 8가지 질의 형태로 검색했으나
토공·로보틱스 어디서도 못 찾았다. 부재의 증거이지 비존재의 증명은 아니다.
