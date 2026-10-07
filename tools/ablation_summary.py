"""
ablation_summary.py — ablation_dig 결과(runs/ablation/*.json)를 집계한다. (순수 stdlib)

두 가지를 뽑는다:
  1) 충실도 증분 — 어느 흙 모델 요소가 어느 관측(M1 지형·M2 관절·M3 부피)을 움직이나.
  2) 유압 권한 스윕 — 권한을 낮출수록 생산성(제거부피)·동작 힘의존(ΔM2)이 어떻게 변하나.
     실기 PC-490 유압 권한 [TODO] 지점에 세로선을 그을 곡선.

matplotlib 없이(exc_core 규칙) 표 + CSV. 그림은 별도 Artifact 로.

    python tools/ablation_summary.py
    python tools/ablation_summary.py --dir runs/ablation
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

try:                                                   # cp949 콘솔에서 한글·em-dash 출력
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def load_runs(d: str):
    """디렉토리의 ablation json 을 읽어 max_force 별 최신 1개만 남긴다."""
    files = sorted(glob.glob(os.path.join(d, "*.json")))
    by_force = {}                                       # max_force -> (파일명, dict)
    for f in files:
        try:
            js = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        if "max_force" not in js or "rows" not in js:
            continue
        by_force[js["max_force"]] = (os.path.basename(f), js)   # 정렬상 뒤=최신이 덮어씀
    return by_force


def rows_by_level(js):
    return {r["level"]: r for r in js["rows"]}


def incr_by_pair(js):
    return {(i["from"], i["to"]): i for i in js.get("increments", [])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("runs", "ablation"))
    ap.add_argument("--out", default=None, help="CSV 경로(기본 <dir>/summary.csv)")
    args = ap.parse_args()

    by_force = load_runs(args.dir)
    if not by_force:
        print(f"  ablation json 없음: {args.dir}")
        return 1
    forces = sorted(by_force.keys(), reverse=True)     # 높은 권한부터

    # ── 1) 충실도 증분 (가장 높은 권한 run 기준, 대표) ────────────────
    top_f = forces[0]
    _, top = by_force[top_f]
    inc = incr_by_pair(top)
    print("=" * 70)
    print(f"  충실도 증분 — 각 요소가 관측을 얼마나 바꾸나  (권한 {top_f/1000:.0f} kN 대표)")
    print("=" * 70)
    print(f"  {'전이':<22} {'ΔM1 지형(m)':>12} {'ΔM2 관절(rad)':>14} {'ΔM3 부피(m³)':>13}")
    label = {(0, 1): "L0->L1 (FEE 힘)", (1, 2): "L1->L2 (carve)", (2, 3): "L2->L3 (RFT)"}
    for pair in [(0, 1), (1, 2), (2, 3)]:
        if pair in inc:
            i = inc[pair]
            print(f"  {label.get(pair, str(pair)):<22} {i['dM1_terrain_m']:>12.4f} "
                  f"{i['dM2_traj_rad']:>14.5f} {i['dM3_vol_m3']:>13.3f}")
    print("  => 지형(M1·M3)을 만드는 건 carve, 힘(FEE)은 지형을 안 바꾼다. RFT 는 이 궤적에 무효.")

    # ── 2) 유압 권한 스윕 ─────────────────────────────────────────────
    print()
    print("=" * 70)
    print("  유압 권한 스윕 — 권한이 생산성·동작 힘의존을 어떻게 바꾸나")
    print("=" * 70)
    print(f"  {'권한(kN)':>9} {'L1 peak저항(kN)':>15} {'L2 제거(m³)':>12} "
          f"{'굴착률(%)':>9} {'ΔM2 힘효과(rad)':>16} {'무릎':>7}")
    table = []
    for f in forces:
        fname, js = by_force[f]
        rl = rows_by_level(js)
        inc = incr_by_pair(js)
        vol0 = js.get("initial_pile_volume_m3", float("nan"))
        l1F = rl.get(1, {}).get("peakF_N", float("nan")) / 1000.0
        l2v = rl.get(2, {}).get("removed_m3", float("nan"))
        dug = 100.0 * l2v / vol0 if vol0 and vol0 == vol0 else float("nan")
        dm2 = inc.get((0, 1), {}).get("dM2_traj_rad", float("nan"))
        knee = js.get("knee_level")
        print(f"  {f/1000:>9.0f} {l1F:>15.1f} {l2v:>12.3f} {dug:>9.1f} "
              f"{dm2:>16.5f} {('L'+str(knee)) if knee is not None else '-':>7}")
        table.append({"max_force_N": f, "L1_peakF_kN": l1F, "L2_removed_m3": l2v,
                      "dug_pct": dug, "dM2_force_effect_rad": dm2,
                      "knee_level": knee, "source": fname})
    print("  => 생산성은 고권한서 평평하다 저권한서 절벽(팔이 흙 못 뚫음). ΔM2 는 권한 낮출수록 커짐.")
    print("     실기 PC-490 유압 권한 [TODO] 을 이 축에 표시하면 어느 영역인지 안다.")

    out = args.out or os.path.join(args.dir, "summary.csv")
    with open(out, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    print(f"\n  저장(CSV): {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
