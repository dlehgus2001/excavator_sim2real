"""MPM 흙 물리 검증 (Isaac 불필요, Warp 만). 결과는 숫자로 판정한다.

1. Mohr-Coulomb Warp 커널 ↔ numpy 기준 (excavator_core.soil_mpm.mc_return) 일치
2. 정적 안정 경계: 경사 31° (< φ 33°) 원뿔은 2 s 동안 거의 안 움직이고, 38° (> φ) 원뿔은 흘러내린다
3. 붕괴 퇴적각: 53° 원뿔을 무너뜨려 남은 사면 경사가 φ 순서대로 커지고 φ 아래 12° 안에 든다.
   동적 붕괴는 관성으로 더 멀리 퍼져 정적 안식각보다 낮게 쌓인다(Lube et al. 2004) — 2026-11-01
   실측 φ 25/33/40° → 17.0/24.7/30.7°.
4. 수동토압(11-10): 연직 강체판을 평평한 흙 층(높이 0.5 m, 평면변형)에 수평으로 밀어 넣을 때 판이 받는 수평력.
   흙이 굴착기에 주는 **반력의 크기**가 토질역학 이론과 맞는지 본다(1~3 은 흐르는 모양만 본다).
   매끈한 판(μ 0) ↔ Rankine ½·K_p·γ·H² (K_p = tan²(45° + φ/2)): 실측 6.4 / 이론 6.66 kN/m (−4 %).
   거친 판(μ 0.47, δ 25°)은 매끈한 판·Rankine 보다 크고 Coulomb(벽마찰을 과대평가하는 상한)보다 작아야 한다: 실측 9.8,
   Rankine 6.66 · 대수나선(Caquot-Kerisel) ≈ 12.8 · Coulomb 17.0 kN/m. 판을 계속 밀면 앞에 흙이 쌓여 힘이 커지므로
   변위 4~6 cm(H 의 10 %)에서 잰다. E 를 10 배(20 MPa)로 올리면 +15 %, 팽창각 0° 는 −3 %, 높이 1.0 m 는 34 / 26.6 kN/m.
전부 **무점착 건조 모래(S.DRY_SAND)** 기준 검증이다 — 점착력이 있으면 38° 원뿔이 서 있고 안식각이 φ 를 넘는 게 맞다.
기본 흙(점착력 있음, 11-02~)으로 돌리면 실패했다(11-03 수정: 재료를 명시).

    C:\\isaacsim\\python.bat tools\\mpm_validate.py --out runs/mpm_validate
"""
import argparse
import json
from pathlib import Path
import sys
import time

from dataclasses import replace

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


def passive_push(MPMSoil, material, mu, height=.5, width=1., speed=.1, push_m=.06, window=(.04, .06)):
    """연직 강체판(폭 = 도메인 폭 → 평면변형)을 높이 height 의 평평한 흙 층에 speed 로 밀어 넣는다.
    반환: 변위 window 구간에서 판이 받은 평균 수평 저항 (kN/m), 연직/수평 힘 비(벽마찰 동원)."""
    h = S.particle_spacing()
    g = [np.arange(a + h / 2, b, h) for a, b in ((1., 4.), (0., width), (0., height))]
    pts = np.stack([a.ravel() for a in np.meshgrid(*g, indexing='ij')], 1)
    plate = (((.9, width / 2, .75), (0., 0., 0.), (.2, width + .6, 1.5)),)      # 앞면 x = 1.0 (흙 층 끝)
    soil = MPMSoil(pts, h ** 3, material=material, lo=(0., 0., 0.), hi=(4., width, 2.), drop_zone=None, panels=plate)
    soil.set_bucket(np.zeros((1, 3)), np.eye(3)[None])
    old, I.MPM_BUCKET_FRICTION = I.MPM_BUCKET_FRICTION, mu                      # 솔버가 step 마다 읽는다
    try:
        soil.settle(1.)
        dt = 1 / I.PHYSICS_HZ
        n = int(round(push_m / speed / dt))
        F = np.array([soil.step(np.array([[speed * k * dt, 0., 0.]]), np.eye(3)[None], dt).force[0]
                      for k in range(1, n + 1)])
    finally:
        I.MPM_BUCKET_FRICTION = old
    d = speed * dt * np.arange(1, n + 1)
    m = (d >= window[0]) & (d <= window[1])
    fx = float(-F[m, 0].mean() / width / 1e3)
    return fx, float(F[m, 2].mean() / width / 1e3 / fx)


def passive_theory(material, mu, height):
    """(Rankine, Coulomb 수평 성분) 수동 저항 kN/m — 무점착, 연직 벽, 수평 지표."""
    phi, delta = np.radians(material.friction), np.arctan(mu)
    gamma = material.density * I.G_ACCEL / 1e3
    rankine = .5 * np.tan(np.pi / 4 + phi / 2) ** 2 * gamma * height ** 2
    kp = np.cos(phi) ** 2 / (np.cos(delta) * (1 - np.sqrt(np.sin(phi + delta) * np.sin(phi) / np.cos(delta))) ** 2)
    return float(rankine), float(.5 * kp * gamma * height ** 2 * np.cos(delta))


def run(args):
    import soil_mpm  # noqa: F401
    import warp as wp
    from soil_mpm.solver import MPMSoil, mc_tensor_kernel
    out = {}
    # 1. MC 커널
    m = S.DRY_SAND                                  # 커널 인자 k·apex·tcut = 0 (무점착)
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
    soil = MPMSoil(pts, pv, material=S.DRY_SAND, drop_zone=None)
    t = time.perf_counter()
    soil.settle(2.0)
    wp.synchronize()
    x = soil.positions()[0]
    disp = np.linalg.norm(x - pts, axis=1)
    out['static_pile'] = dict(slope_deg=float(np.degrees(np.arctan(I.MPM_PILE_HEIGHT_M / I.MPM_PILE_RADIUS_M))),
                              disp_p95_m=float(np.quantile(disp, .95)), disp_max_m=float(disp.max()),
                              top_drop_m=float(pts[:, 2].max() - x[:, 2].max()), wall_s=time.perf_counter() - t)
    pts, pv = S.sample_cone((4., 0.), radius=1.6, height=1.6 * np.tan(np.radians(38.)), seed=1)
    soil = MPMSoil(pts, pv, material=S.DRY_SAND, drop_zone=None)
    soil.settle(2.0)
    x = soil.positions()[0]
    disp = np.linalg.norm(x - pts, axis=1)
    out['steep_pile'] = dict(slope_deg=38., disp_p95_m=float(np.quantile(disp, .95)),
                             top_drop_m=float(pts[:, 2].max() - x[:, 2].max()))
    # 3. 붕괴 퇴적각
    rows = []
    for phi in args.phis:
        pts, pv = S.sample_cone((4., 0.), radius=1.5, height=2.0, seed=2)
        soil = MPMSoil(pts, pv, material=replace(S.DRY_SAND, friction=phi, dilation=min(3., phi)), drop_zone=None)
        soil.settle(args.collapse_s)
        x = soil.positions()[0]
        rows.append(dict(friction_deg=phi, repose_deg=repose_angle(x, (4., 0.), S.particle_spacing()),
                         runout_m=float(np.quantile(np.hypot(x[:, 0] - 4, x[:, 1]), .99)),
                         height_m=float(x[:, 2].max()),
                         max_speed=float(np.linalg.norm(soil.velocities()[0], axis=1).max())))
        print(rows[-1], flush=True)
    out['repose'] = rows
    rep = [r['repose_deg'] for r in rows]
    # 4. 수동토압
    H = .5
    smooth, _ = passive_push(MPMSoil, S.DRY_SAND, 0., H)
    rough, ratio = passive_push(MPMSoil, S.DRY_SAND, I.MPM_BUCKET_FRICTION, H)
    rankine, coulomb = passive_theory(S.DRY_SAND, I.MPM_BUCKET_FRICTION, H)
    out['passive'] = dict(height_m=H, smooth_kN_m=smooth, rough_kN_m=rough, rough_vertical_over_horizontal=ratio,
                          rankine_kN_m=rankine, coulomb_horizontal_kN_m=coulomb, wall_friction=I.MPM_BUCKET_FRICTION)
    print(out['passive'], flush=True)
    checks = dict(mc_kernel=err < 1e-4,
                  passive_smooth_matches_rankine=abs(smooth - rankine) < .15 * rankine,
                  passive_rough_between_rankine_and_coulomb=rankine < rough < coulomb,
                  passive_rough_above_smooth=rough > 1.1 * smooth,      # 벽마찰이 저항을 키운다 (실측 1.53 배)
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
