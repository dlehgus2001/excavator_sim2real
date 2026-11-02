"""MPM 흙 물리 검증 (Isaac 불필요, Warp 만). 결과는 숫자로 판정한다.

1. Mohr-Coulomb Warp 커널 ↔ numpy 기준 (excavator_core.soil_mpm.mc_return) 일치
2. 정적 안정 경계: 경사 31° (< φ 33°) 원뿔은 2 s 동안 거의 안 움직이고, 38° (> φ) 원뿔은 흘러내린다
3. 붕괴 퇴적각: 53° 원뿔을 무너뜨려 남은 사면 경사가 φ 순서대로 커지고 φ 아래 12° 안에 든다.
   동적 붕괴는 관성으로 더 멀리 퍼져 정적 안식각보다 낮게 쌓인다(Lube et al. 2004) — 2026-11-01
   실측 φ 25/33/40° → 17.0/24.7/30.7°.

    C:\\isaacsim\\python.bat tools\\mpm_validate.py --out runs/mpm_validate
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from excavator_core import interface as I, soil_mpm as S  # noqa: E402


def repose_angle(x, center, h_spacing):
    """무너진 더미의 사면 경사(deg): 반경별 최고 높이의 25~75 % 높이 구간 직선 기울기."""
    r = np.hypot(x[:, 0] - center[0], x[:, 1] - center[1])
    bins = np.arange(0, r.max() + .1, .1)
    idx = np.digitize(r, bins)
    top = np.array([x[idx == k, 2].max() if (idx == k).any() else np.nan for k in range(1, len(bins))])
    rc = (bins[:-1] + bins[1:]) / 2
    ok = np.isfinite(top)
    rc, top = rc[ok], top[ok]
    hmax = top.max()
    band = (top > .25 * hmax) & (top < .75 * hmax)
    if band.sum() < 3:
        return float('nan')
    slope = -np.polyfit(rc[band], top[band], 1)[0]
    return float(np.degrees(np.arctan(slope)))


def run(args):
    import soil_mpm  # noqa: F401
    import warp as wp
    from soil_mpm.solver import MPMSoil, mc_tensor_kernel
    out = {}
    # 1. MC 커널
    m = S.Material()
    rng = np.random.default_rng(1)
    A = rng.normal(-1e4, 2e4, (5000, 3, 3))
    A = (A + A.transpose(0, 2, 1)) / 2
    got = wp.zeros(len(A), dtype=wp.mat33)
    wp.launch(mc_tensor_kernel, dim=len(A), inputs=[wp.array(A.astype(np.float32), dtype=wp.mat33), got, m.lame,
              m.shear, np.sin(np.radians(m.friction)), np.sin(np.radians(m.dilation)), 0., 0., 0.])
    ref = np.stack([S.mc_return(a, m) for a in A])
    err = float(np.abs(got.numpy() - ref).max() / np.abs(A).max())
    out['mc_kernel_rel_err'] = err
    # 2. 정지 더미
    pts, pv = S.sample_cone((4., 0.), seed=1)
    soil = MPMSoil(pts, pv, drop_zone=None)
    t = time.perf_counter()
    soil.settle(2.0)
    wp.synchronize()
    x = soil.positions()[0]
    disp = np.linalg.norm(x - pts, axis=1)
    out['static_pile'] = dict(slope_deg=float(np.degrees(np.arctan(I.MPM_PILE_HEIGHT_M / I.MPM_PILE_RADIUS_M))),
                              disp_p95_m=float(np.quantile(disp, .95)), disp_max_m=float(disp.max()),
                              top_drop_m=float(pts[:, 2].max() - x[:, 2].max()), wall_s=time.perf_counter() - t)
    pts, pv = S.sample_cone((4., 0.), radius=1.6, height=1.6 * np.tan(np.radians(38.)), seed=1)
    soil = MPMSoil(pts, pv, drop_zone=None)
    soil.settle(2.0)
    x = soil.positions()[0]
    disp = np.linalg.norm(x - pts, axis=1)
    out['steep_pile'] = dict(slope_deg=38., disp_p95_m=float(np.quantile(disp, .95)),
                             top_drop_m=float(pts[:, 2].max() - x[:, 2].max()))
    # 3. 붕괴 퇴적각
    rows = []
    for phi in args.phis:
        pts, pv = S.sample_cone((4., 0.), radius=1.5, height=2.0, seed=2)
        soil = MPMSoil(pts, pv, material=S.Material(friction=phi, dilation=min(3., phi)), drop_zone=None)
        soil.settle(args.collapse_s)
        x = soil.positions()[0]
        rows.append(dict(friction_deg=phi, repose_deg=repose_angle(x, (4., 0.), S.particle_spacing()),
                         runout_m=float(np.quantile(np.hypot(x[:, 0] - 4, x[:, 1]), .99)),
                         height_m=float(x[:, 2].max()),
                         max_speed=float(np.linalg.norm(soil.velocities()[0], axis=1).max())))
        print(rows[-1], flush=True)
    out['repose'] = rows
    rep = [r['repose_deg'] for r in rows]
    checks = dict(mc_kernel=err < 1e-4,
                  static_pile=out['static_pile']['disp_p95_m'] < .03,
                  steep_pile_flows=out['steep_pile']['top_drop_m'] > .10,
                  repose_monotonic=bool(np.all(np.diff(rep) > 0)),
                  repose_settled=all(r['max_speed'] < .2 for r in rows),
                  repose_below_phi=all(r['friction_deg'] - 12 < r['repose_deg'] < r['friction_deg'] for r in rows))
    out['checks'] = checks
    out['status'] = 'passed' if all(checks.values()) else 'failed'
    p = Path(args.out)
    p.mkdir(parents=True, exist_ok=True)
    (p / 'summary.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=2))
    return 0 if out['status'] == 'passed' else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default=str(ROOT / 'runs/mpm_validate'))
    p.add_argument('--phis', type=float, nargs='+', default=[25., 33., 40.])
    p.add_argument('--collapse-s', type=float, default=4.0)
    return run(p.parse_args(argv))


if __name__ == '__main__':
    sys.exit(main())
