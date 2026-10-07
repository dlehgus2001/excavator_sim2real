"""
param_sweep.py — CP2: 굴착 동작을 몇 개의 파라미터로 재생성할 수 있는가.

ep_0044 관절 궤적을 세 가지 파라미터화 계열로 k 를 키우며 재구성하고,
FK tip RMS(m) vs k 곡선을 뽑아 **무릎**을 찾는다. 남의 수식이 아니라 데이터가
파라미터 수를 답하게 한다.

실행:
    python tools/param_sweep.py
    python tools/param_sweep.py --csv runs/param_sweep.csv   # 곡선 원자료 저장(플롯용)
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from excavator_core import interface as I          # noqa: E402
from excavator_core import kinematics as K         # noqa: E402
from excavator_core import trajectory as TR        # noqa: E402

THRESH_M = [0.20, 0.10, 0.05, 0.02]      # 무릎을 못 믿을 때의 물리적 판정 보조
FAMILY_KS = {
    "keyframes": list(range(2, 21)),
    "dct": list(range(1, 25)),
    "pca_joint": [1, 2, 3, 4],
}
FAMILY_DESC = {
    "keyframes": "균등 웨이포인트 + 선형보간 (시간축: 몇 개의 자세인가)",
    "dct": "저주파 DCT 계수/관절 (주파수: 얼마나 매끄러운가)",
    "pca_joint": "관절공간 주성분 (공간: 몇 개의 협응 자유도인가)",
}


def first_below(rows, thr):
    """(k, params, rms) 목록에서 rms<thr 를 처음 만족하는 k. 없으면 None."""
    for k, _p, rms in rows:
        if rms < thr:
            return k
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default=None)
    args = ap.parse_args()

    q = TR.load_reference()
    T = len(q)
    tip = K.forward(q, K.GEOM_V1)
    path_len = float(np.linalg.norm(np.diff(tip, axis=0), axis=1).sum())

    print("=" * 66)
    print(f"  CP2 파라미터화 — {I.REFERENCE_DEMO}: {T} step, tip 경로 {path_len:.2f} m")
    print("  기준: FK(obs joint_pos), 참 tip 과 잔차 2.7e-6 m")
    print("=" * 66)

    # 참고: 관절공간 분산 스펙트럼 (analyze_demo 의 PCA 를 여기서도 근거로)
    xc = q - q.mean(0)
    sv = np.linalg.svd(xc, compute_uv=False)
    ev = sv ** 2 / (sv ** 2).sum()
    print(f"\n[관절공간 분산 스펙트럼]  PC%: {np.round(ev * 100, 1)}  "
          f"누적: {np.round(np.cumsum(ev * 100), 1)}")

    csv_rows = [("space", "family", "k", "n_params", "tip_rms_m")]

    def report(space, fam, rows):
        knee = TR.knee_kneedle([r[0] for r in rows], [r[2] for r in rows])
        for k, p, rms in rows:
            mark = "  <- 무릎" if k == knee else ""
            print(f"  {k:>3} {p:>7} {rms:>9.4f}m {rms*100:>7.2f}{mark}")
            csv_rows.append((space, fam, k, p, f"{rms:.6f}"))
        cross = [f"{thr*100:.0f}cm@k={first_below(rows, thr)}" for thr in THRESH_M]
        print(f"  무릎 k={knee}  |  임계 도달: {'  '.join(cross)}")

    # ── 관절공간 파라미터화: q(t) 를 k 파라미터로 → FK → tip RMS ──────
    print("\n" + "-" * 66)
    print("  관절공간 파라미터화 (q 를 파라미터화, FK 로 tip)")
    print("-" * 66)
    for fam, ks in FAMILY_KS.items():
        rows = TR.sweep(q, fam, ks, K.GEOM_V1)
        print(f"\n[joint/{fam}]  {FAMILY_DESC[fam]}")
        print(f"  {'k':>3} {'params':>7} {'tip RMS':>10}   {'(cm)':>7}")
        report("joint", fam, rows)

    # ── task공간 파라미터화: tip 경로(T,3) 를 직접 파라미터화 → RMS ────
    #    관절 비선형성을 배제하고 "공간 곡선 자체의 복잡도" 만 본다.
    #    관절 vs task 어느 쪽으로 파라미터화할지의 근거.
    print("\n" + "-" * 66)
    print("  task공간 파라미터화 (tip 경로를 직접 파라미터화, 비선형성 배제)")
    print("-" * 66)
    for fam in ("keyframes", "dct"):
        ks = FAMILY_KS[fam]
        recon = TR.RECONSTRUCTORS[fam]
        rows = []
        for k in ks:
            rms = float(np.sqrt(((recon(tip, k) - tip) ** 2).sum(-1).mean()))
            rows.append((int(k), 3 * (len(np.unique(np.round(np.linspace(0, T - 1, k)).astype(int)))
                                      if fam == "keyframes" else k), rms))
        print(f"\n[task/{fam}]  tip 경로 직접")
        print(f"  {'k':>3} {'params':>7} {'tip RMS':>10}   {'(cm)':>7}")
        report("task", fam, rows)

    if args.csv:
        out = ROOT / args.csv
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for r in csv_rows:
                f.write(",".join(str(x) for x in r) + "\n")
        print(f"\n곡선 원자료 저장: {out}")

    print("\n" + "=" * 66)
    print("  읽는 법: 세 계열의 무릎이 비슷한 k 로 모이면 그게 동작의 실질 복잡도.")
    print("  keyframes 는 웨이포인트 제어로, pca_joint 는 협응 자유도로 곧장 해석된다.")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
