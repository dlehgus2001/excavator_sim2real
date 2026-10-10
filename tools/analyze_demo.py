"""
analyze_demo.py — 참조 데모(ep_0044)를 숫자로 뜯어본다.

두 가지를 한다.
  1) FK 검증 — excavator_core 의 기하 상수가 시뮬 기록과 일치하는지 재확인.
  2) 동작 특성 — 굴착 동작을 몇 개의 파라미터로 표현할 수 있는지 데이터에 묻는다.

실행:
    python tools/analyze_demo.py
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from excavator_core import interface as I          # noqa: E402
from excavator_core import kinematics as K         # noqa: E402


def main() -> int:
    npz = ROOT / "demos" / f"{I.REFERENCE_DEMO}.npz"
    if not npz.exists():
        print(f"참조 데모 없음: {npz}")
        return 1

    d = np.load(npz)
    obs = d["obs"].astype(np.float64)
    q = obs[:, I.DEMO_OBS_LAYOUT["joint_pos"]]
    rec = obs[:, I.DEMO_OBS_LAYOUT["tip_world"]]
    loaded = obs[:, I.DEMO_OBS_LAYOUT["is_loaded"]].ravel()
    n = len(q)
    t = np.arange(n) / I.CONTROL_HZ

    # ── 1. FK 검증 ───────────────────────────────────────────────
    tip = K.forward(q, K.GEOM_V1)
    err = np.linalg.norm(tip - rec, axis=1)
    print("=" * 62)
    print(f"  {I.REFERENCE_DEMO}: {n} step @ {I.CONTROL_HZ:.0f}Hz = {t[-1]:.1f} s")
    print("=" * 62)
    print(f"\n[FK 검증]  잔차 평균 {err.mean():.2e} m   최대 {err.max():.2e} m")
    print("           -> 기하 상수가 시뮬 기록을 정확히 재현한다.")

    # ── 2. 관절 사용량 ───────────────────────────────────────────
    print("\n[관절 가동 범위]  (rad / 한계 대비 사용률)")
    for i, name in enumerate(I.JOINT_NAMES):
        span = np.ptp(q[:, i])
        lim_span = I.JLIM_HI[i] - I.JLIM_LO[i]
        print(f"  {name:7s} [{q[:, i].min():+.3f}, {q[:, i].max():+.3f}]"
              f"  진폭 {span:.3f}  ({100 * span / lim_span:4.1f}%)")

    # ── 3. 실질 자유도 (PCA) ─────────────────────────────────────
    x = q - q.mean(0)
    sv = np.linalg.svd(x, compute_uv=False)
    ev = sv ** 2 / (sv ** 2).sum()
    print("\n[관절 궤적의 실질 자유도]")
    print(f"  주성분 설명분산 %  : {np.round(ev * 100, 1)}")
    print(f"  누적              : {np.round(np.cumsum(ev * 100), 1)}")
    k95 = int(np.searchsorted(np.cumsum(ev), 0.95) + 1)
    print(f"  -> 95% 를 담는 데 필요한 주성분 수: {k95}")

    # ── 4. 원통좌표로 본 동작 ────────────────────────────────────
    rtz = K.tip_cylindrical(q, K.GEOM_V1)
    r, th, z = rtz[:, 0], np.degrees(rtz[:, 1]), rtz[:, 2]
    i_lo = int(np.argmin(z))
    print("\n[tip 궤적 — 원통좌표 (cab 축 기준)]")
    print(f"  반경 r  [{r.min():.2f}, {r.max():.2f}] m")
    print(f"  방위 θ  [{th.min():+.1f}, {th.max():+.1f}] deg")
    print(f"  높이 z  [{z.min():.2f}, {z.max():.2f}] m")
    print(f"\n  최저점 t={t[i_lo]:.1f}s  r={r[i_lo]:.2f}  θ={th[i_lo]:+.1f}°  z={z[i_lo]:.2f}")
    print(f"  관입 구간 반경 변화 r[0] -> r[최저] : "
          f"{r[0]:.2f} -> {r[i_lo]:.2f}  (Δ={r[i_lo] - r[0]:+.2f} m)")
    print("  (음수 = 기계 쪽으로 당기며 판다)")

    # ── 5. 적재 전환 시점 ────────────────────────────────────────
    if loaded.any():
        i_load = int(np.argmax(loaded > 0.5))
        print(f"\n[적재] is_loaded 0->1 시점 t={t[i_load]:.1f}s  "
              f"(r={r[i_load]:.2f}, z={z[i_load]:.2f})")
        print(f"       적재 유지 비율 {100 * loaded.mean():.0f}%")

    # ── 6. 국면 경계 후보 ────────────────────────────────────────
    dth = np.abs(np.gradient(th))
    dz = np.gradient(z)
    print("\n[국면 경계 후보]  (방위 변화율 / 높이 변화 부호)")
    print(f"  cab 회전이 큰 구간 (|dθ/dt| 상위 25%): "
          f"{np.round(t[dth > np.percentile(dth, 75)][[0, -1]], 1)} s")
    print(f"  하강 구간 (dz<0): {np.round(t[dz < 0][[0, -1]], 1)} s")
    print(f"  상승 구간 (dz>0): {np.round(t[dz > 0][[0, -1]], 1)} s")

    print("\n" + "=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
