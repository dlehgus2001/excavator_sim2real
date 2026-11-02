"""MPM 흙 + 운동학 버킷 굴착 사이클 (Isaac 불필요, Warp 만). 흙 모델을 빠르게 검증·조정하는 도구.

버킷 자세는 스크립트 관절 목표의 FK (팔 동역학 없음 — Isaac 에서의 추종 오차 0.008 rad 수준은 무시).
제어 주기(10 Hz)마다 버킷 안 부피·드롭존 부피·버킷 반력·관통 복구 수를 기록한다.

    C:\\isaacsim\\python.bat tools\\mpm_dig_offline.py --out runs/mpm_offline
    ... --gns-out runs/mpm_offline/gns   # GNS(geoelements/gns) 학습 데이터 형식으로도 저장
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


def run(args):
    import soil_mpm  # noqa: F401  (ASCII temp 먼저)
    import warp as wp
    from soil_mpm import MPMSoil
    from soil_mpm.gns_export import GNSRecorder
    dt = 1 / I.PHYSICS_HZ
    mat = S.Material(friction=args.friction, youngs_modulus=args.youngs)
    pts, pvol = S.sample_cone(I.PILE_NOMINAL[:2], args.pile_radius, args.pile_height, seed=args.seed)
    soil = MPMSoil(pts, pvol, material=mat, device=args.device, skin=args.skin)
    phases, Q = S.dig_cycle_plan(dt, radius=args.pile_radius)
    poses = [S.bucket_pose_fk(q) for q in Q]
    recorder = GNSRecorder(dt * I.ACTION_REPEAT) if args.gns_out else None
    t0 = time.perf_counter()
    soil.settle(args.settle_s, dt)                     # 버킷 없이 자중 응력장
    soil.set_bucket(*poses[0], enabled=True)
    wp.synchronize()
    settle_wall = time.perf_counter() - t0
    rows, forces = [], []
    t0 = time.perf_counter()
    for k, ((piv, R), phase) in enumerate(zip(poses, phases)):
        rep = soil.step(piv, R, dt)
        forces.append(np.r_[rep.force[0], rep.torque[0]])
        if k % I.ACTION_REPEAT == 0 or k == len(poses) - 1:
            x = soil.positions()[0]
            inb = S.in_bucket(x, piv, R)
            drop = S.in_drop_zone(x) & ~inb
            f = np.mean(forces[-I.ACTION_REPEAT:], axis=0)
            rows.append(dict(step=k, t=k * dt, phase=str(phase), bucket_m3=float(inb.sum() * pvol),
                             drop_m3=float(drop.sum() * pvol), force_N=f[:3].tolist(), torque_Nm=f[3:].tolist(),
                             substeps=rep.substeps, fixups=int(rep.fixups[0]),
                             max_speed=float(np.linalg.norm(soil.velocities()[0], axis=1).max()),
                             min_sdf=float(S.bucket_sdf(x, piv, R).min()), nan=int(np.isnan(x).sum())))
            if recorder is not None:
                recorder.add(x, piv, R)
            if k % (I.ACTION_REPEAT * 10) == 0:
                r = rows[-1]
                print(f"t={r['t']:5.1f} {r['phase']:10s} bucket={r['bucket_m3']:.3f} drop={r['drop_m3']:.3f} "
                      f"|F|={np.linalg.norm(r['force_N']):8.0f} N sub={r['substeps']} fix={r['fixups']} "
                      f"vmax={r['max_speed']:.2f}", flush=True)
    wp.synchronize()
    wall = time.perf_counter() - t0
    by = {p: [r for r in rows if r['phase'] == p] for p in dict.fromkeys(phases)}
    peak = max(r['bucket_m3'] for r in rows)
    hold = by['carry_hold']
    summary = dict(
        status='passed', particles=soil.N, particle_volume_m3=pvol, pile_m3=soil.N * pvol,
        material=mat.__dict__, skin_m=args.skin, sim_s=len(poses) * dt, wall_s=wall, realtime_factor=len(poses) * dt / wall,
        settle_wall_s=settle_wall,
        scooped_peak_m3=peak, scooped_after_curl_m3=by['curl'][-1]['bucket_m3'],
        carry_start_m3=hold[0]['bucket_m3'], carry_end_m3=hold[-1]['bucket_m3'],
        carry_spill_fraction=(hold[0]['bucket_m3'] - hold[-1]['bucket_m3']) / max(hold[0]['bucket_m3'], 1e-9),
        before_dump_m3=by['dump'][0]['bucket_m3'], after_dump_bucket_m3=rows[-1]['bucket_m3'],
        delivered_m3=rows[-1]['drop_m3'], delivered_kg=rows[-1]['drop_m3'] * mat.density,
        max_drag_force_N=float(max(np.linalg.norm(r['force_N']) for r in by['drag'])),
        carry_force_z_N=float(np.mean([r['force_N'][2] for r in hold])),
        carry_weight_N=float(hold[-1]['bucket_m3'] * mat.density * I.G_ACCEL),
        total_fixups=int(sum(r['fixups'] for r in rows)), min_bucket_sdf_m=min(r['min_sdf'] for r in rows),
        nan=int(sum(r['nan'] for r in rows)), max_substeps=max(r['substeps'] for r in rows))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (out / 'trace.json').write_text(json.dumps(rows), encoding='utf-8')
    if recorder is not None:
        recorder.save(Path(args.gns_out), split='train')
    print(json.dumps(summary, indent=2))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default=str(ROOT / 'runs/mpm_offline'))
    p.add_argument('--device', default=None, help='cuda:0 (기본, 있으면) 또는 cpu')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--settle-s', type=float, default=1.0)
    p.add_argument('--friction', type=float, default=I.MPM_FRICTION_DEG)
    p.add_argument('--youngs', type=float, default=I.MPM_YOUNGS_PA)
    p.add_argument('--pile-radius', type=float, default=I.MPM_PILE_RADIUS_M)
    p.add_argument('--pile-height', type=float, default=I.MPM_PILE_HEIGHT_M)
    p.add_argument('--skin', type=float, default=I.MPM_BUCKET_SKIN_M, help='버킷 경계 절점 판정 sdf < skin (m)')
    p.add_argument('--gns-out', default=None, help='GNS 학습 데이터(npz + metadata.json) 저장 디렉터리')
    return run(p.parse_args(argv))


if __name__ == '__main__':
    sys.exit(main())
