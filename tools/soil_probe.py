"""
soil_probe.py — 토양 저항 surrogate 를 **숫자로** 훑는다 (Isaac 없이).

두 모델(FEE·RFT)의 힘이 깊이·각도에 대해 물리적으로 말이 되는지 학습/통합 전에 확인한다
(습관: 논리 이상은 숫자로 먼저). 곡선 모양·크기·단조성·모델 간 비교를 찍는다.

실행:  conda activate exc_core && python tools/soil_probe.py
"""

from __future__ import annotations

import numpy as np

from excavator_core import interface as I
from excavator_core import soil as SOIL

R_DOWN = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])   # 로컬+z → world−z(아래로 관입)


def Ry(deg):
    t = np.radians(deg); c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])       # y축 회전


def main():
    p = SOIL.SoilParams()
    fee = SOIL.FEEModel(p)
    rft = SOIL.RFTModel(p)
    print("=" * 68)
    print("  토양 저항 surrogate probe  (⚠️ 파라미터는 문헌 seed — 실물 보정 대상)")
    print("=" * 68)
    print(f"  seed: γ={p.unit_weight:.0f} N/m³  φ={p.phi_deg}° δ={p.delta_deg}° "
          f"c={p.cohesion} ζ={p.rft_zeta:.0e}  width={I.BUCKET_WIDTH_M} m (full-scale)")

    # ── FEE: 깊이 스윕 (수평 절삭, rake 45°) ──────────────────────────
    print("\n  [FEE] 수평 절삭력 vs 깊이  (rake 45°, N-계수·파괴각 포함)")
    rake = np.pi / 4
    print(f"  {'d(m)':>6} {'β(°)':>7} {'Nγ':>7} {'Nc':>7} {'F/w(N/m)':>10} {'F_tot(N)':>10}")
    prev = -1.0
    mono = True
    for d in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        fpw, beta = SOIL.fee_force_per_width(d, p, rake)
        ng, nc, nq, nca = SOIL.fee_n_factors(rake, np.radians(p.phi_deg),
                                             np.radians(p.delta_deg), beta)
        ftot = fpw * I.BUCKET_WIDTH_M
        print(f"  {d:6.2f} {np.degrees(beta):7.1f} {ng:7.2f} {nc:7.2f} "
              f"{fpw:10.0f} {ftot:10.0f}")
        mono &= (ftot > prev); prev = ftot
    print(f"  깊이 단조증가: {'예' if mono else '아니오'}")

    # ── RFT: 수직 관입 스윕 (평판, 아래로 이동) ───────────────────────
    print("\n  [RFT] 수직 관입 반력 vs 깊이  (평판 아래로 1 m/s, 요소 6×8)")
    print(f"  {'d(m)':>6} {'|F|(N)':>10} {'Fz(N)':>10} {'Fx(N)':>8}")
    prev = -1.0
    mono = True
    for d in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        st = SOIL.ContactState(p=[3.0, 0.0, -d], v=[0.0, 0.0, -1.0], R=R_DOWN,
                               ground_z=0.0)
        w = rft.wrench(st)
        print(f"  {d:6.2f} {w.magnitude:10.0f} {w.force[2]:10.0f} {w.force[0]:8.1f}")
        mono &= (w.magnitude > prev); prev = w.magnitude
    print(f"  깊이 단조증가: {'예' if mono else '아니오'}  (Fz>0 = 관입 저항, 위로 밂)")

    # ── 방향 확인: 수평 드래그 → 저항이 운동 반대 ─────────────────────
    #    RFT 는 날을 rake 135°(법선 전방+하향)로 기울여야 v·n̂>0(전진면) — 실제 굴착 자세.
    print("\n  [방향] 수평 드래그(+x) 시 저항 힘 방향  (RFT 날 rake 135°)")
    st = SOIL.ContactState(p=[3.0, 0.0, -0.5], v=[1.0, 0.0, 0.0], R=Ry(135),
                           rake_rad=np.pi / 4, ground_z=0.0)
    wf = fee.wrench(st); wr = rft.wrench(st)
    print(f"  FEE  F=({wf.force[0]:.0f},{wf.force[1]:.0f},{wf.force[2]:.0f}) N  "
          f"→ Fx<0? {wf.force[0] < 0}")
    print(f"  RFT  F=({wr.force[0]:.0f},{wr.force[1]:.0f},{wr.force[2]:.0f}) N  "
          f"→ Fx<0? {wr.force[0] < 0}")

    print("\n  ⚠️ 스케일: 위 힘은 full-scale USD 기준. 실기(1:14.5)는 다르다 — "
          "실물 힘 로그로 fit_zeta_scale 등으로 보정한다(seam 준비됨).")


if __name__ == "__main__":
    main()
