"""Isaac Lab: N 개 env 에서 MPM 흙 굴착 사이클을 병렬로 돌려 검증한다 (학습 없음).

모든 env 가 같은 스크립트 사이클(excavator_core.soil_mpm.dig_cycle_plan)을 `--stagger-s` 씩 늦게 시작한다
→ 같은 시각에 env 마다 다른 단계에 있어 흙·반력이 서로 섞이지 않는지(독립성)도 본다.
판정: 전 env 유한, 전 env 드롭존 도착 ≥ 0.2 m³, 같은 시각 env 간 버킷 흙 양이 다름(독립), 운반 중 연직
반력 ≈ 버킷 흙 무게(±35 %), 흙 밖 추종 < 0.05 rad, 흙 속 처짐 < 0.15 rad.

    C:\\isaacsim\\python.bat sim_isaac\\run_isaaclab_soil_mpm.py --num-envs 4 --out runs/isaaclab_soil_mpm
    ... --gui    # env 0 흙 입자를 보며 확인
"""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'sim_isaac'))


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--num-envs', type=int, default=4)
    p.add_argument('--gui', action='store_true')
    p.add_argument('--stagger-s', type=float, default=1.0)
    p.add_argument('--out', default=str(ROOT / 'runs/isaaclab_soil_mpm'))
    p.add_argument('--max-wall-s', type=float, default=900.)
    p.add_argument('--physx-device', default='cuda:0', help="팔 PhysX 장치 (cpu = Isaac Sim 과 같은 CPU PhysX)")
    p.add_argument('--tau', type=float, default=None, help='MPM 버킷 처짐 필터 τ (s), 0 = 실측 자세 그대로')
    p.add_argument('--no-wrench', action='store_true', help='진단: 흙 반력을 팔에 걸지 않는다')
    p.add_argument('--hold-s', type=float, default=0., help='GUI: 끝난 뒤 화면 유지')
    return p


def run(args, report):
    import torch
    from excavator_core import interface as I, soil_mpm as S
    from isaaclab_soil_mpm_env import SoilMPMEnv, SoilMPMEnvCfg
    phases, Q = S.dig_cycle_plan()
    lo, hi = np.asarray(I.JLIM_LO_NOMINAL), np.asarray(I.JLIM_HI_NOMINAL)   # env 의 'position' 행동 범위와 같다 (cab ±π)
    stagger = int(round(args.stagger_s * I.CONTROL_HZ))
    n_ctrl = int(np.ceil(len(Q) / I.ACTION_REPEAT)) + stagger * (args.num_envs - 1) + 5
    cfg = SoilMPMEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.action_mode = 'position'
    cfg.apply_wrench = not args.no_wrench
    cfg.sim.device = args.physx_device
    if args.tau is not None:
        cfg.deflection_tau_s = args.tau
    cfg.episode_length_s = (n_ctrl + 10) / I.CONTROL_HZ
    if args.gui:
        from isaaclab_visualizers.kit import KitVisualizerCfg
        cfg.sim.default_visualizer_cfg = KitVisualizerCfg(eye=(-6., -14., 9.), lookat=(4., 0., 1.),
                                                          origin_type='env', origin_env_index=0)
    t0 = time.perf_counter()
    env = SoilMPMEnv(cfg, max_wall_s=args.max_wall_s)
    report.update(build_s=time.perf_counter() - t0, num_envs=env.num_envs, particles_per_env=env.soil.N,
                  grid_nodes_per_env=int(np.prod(env.soil.shape)))
    env.reset()
    env.soil.settle(cfg.settle_s)          # reset 이 새로 깐 더미를 자중으로 가라앉힌다 (Isaac Sim 스모크와 같은 조건)
    rows = []
    t0 = time.perf_counter()
    env.mpm_wall_s = 0.
    for k in range(n_ctrl):
        idx = np.clip((k - stagger * np.arange(env.num_envs)) * I.ACTION_REPEAT + I.ACTION_REPEAT - 1, 0, len(Q) - 1)
        q = Q[idx]
        a = np.clip(2 * (q - lo) / (hi - lo) - 1, -1, 1)
        obs, rew, term, trunc, _ = env.step(torch.tensor(a, device=env.device, dtype=torch.float32))
        o = obs['policy'].detach().cpu().numpy()
        piv, R = env.bucket_pose_env()
        qm = env.robot.data.joint_pos.torch[:, env.arm].detach().cpu().numpy()
        fk = [S.bucket_pose_fk(qq) for qq in qm]
        pose_err = max(float(np.linalg.norm(piv[i] - fk[i][0])) for i in range(env.num_envs))
        rot_err = max(float(np.degrees(np.linalg.norm(S.rotation_log(R[i] @ fk[i][1].T)))) for i in range(env.num_envs))
        track = np.abs(qm - q).max(1)              # env 별
        rows.append(dict(k=k, phase=[str(phases[i]) for i in idx], bucket_m3=o[:, 17].tolist(),
                         fk_pivot_err_m=pose_err, fk_rot_err_deg=rot_err, track_err_rad=track.tolist(),
                         mpm_vs_physx_m=float(env.mpm_vs_physx_m.max()),
                         drop_m3=o[:, 18].tolist(), force_kN=o[:, 11:14].tolist(), finite=bool(np.isfinite(o).all()),
                         reward=rew.detach().cpu().numpy().tolist(), term=term.detach().cpu().numpy().tolist()))
        if k % 50 == 0:
            print(f"[LAB MPM] k={k:4d} phases={rows[-1]['phase']} bucket={np.round(o[:, 17], 2)} "
                  f"drop={np.round(o[:, 18], 2)}", flush=True)
    wall = time.perf_counter() - t0
    B = np.array([r['bucket_m3'] for r in rows])
    D = np.array([r['drop_m3'] for r in rows])
    Fz = np.array([[f[2] for f in r['force_kN']] for r in rows]) * 1e3
    P = np.array([r['phase'] for r in rows])
    hold = P == 'carry_hold'
    Tr = np.array([r['track_err_rad'] for r in rows])
    dig = np.isin(P, ('lower', 'drag', 'curl'))      # 흙 속 구간: 붐 구동 한계에 닿아 처질 수 있다 (smoke_soil_mpm 과 같은 기준)
    rho_g = S.Material().density * I.G_ACCEL
    carry = [dict(env=i, force_z_N=float(Fz[hold[:, i], i].mean()), weight_N=float(B[hold[:, i], i].mean() * rho_g))
             for i in range(env.num_envs)]
    sim_s = n_ctrl / I.CONTROL_HZ
    res = dict(sim_s=sim_s, wall_s=wall, env_steps_per_s=sim_s * env.num_envs / wall,
               realtime_factor_per_env=sim_s / wall, mpm_share=env.mpm_wall_s / wall,
               peak_bucket_m3=B.max(0).tolist(), delivered_m3=D[-1].tolist(),
               delivered_kg=(D[-1] * S.Material().density).tolist(), carry=carry,
               mid_bucket_spread_m3=float(np.ptp(B[len(B) // 3])),
               max_fk_pivot_err_m=max(r['fk_pivot_err_m'] for r in rows),
               max_fk_rot_err_deg=max(r['fk_rot_err_deg'] for r in rows),
               max_track_err_rad=float(Tr[~dig].max()), max_dig_lag_rad=float(Tr[dig].max()),
               max_mpm_vs_physx_m=max(r['mpm_vs_physx_m'] for r in rows))
    checks = dict(finite=all(r['finite'] for r in rows) and not np.any([r['term'] for r in rows]),
                  delivered=bool((D[-1] >= .2).all()),
                  independent=res['mid_bucket_spread_m3'] > .02,
                  carry_force=all(abs(-c['force_z_N'] - c['weight_N']) <= .35 * c['weight_N'] for c in carry),
                  tracking=res['max_track_err_rad'] < .05,
                  dig_lag=res['max_dig_lag_rad'] < .15)
    report.update(res, checks=checks, status='passed' if all(checks.values()) else 'failed')
    out = Path(args.out)
    (out / 'trace.json').write_text(json.dumps(rows), encoding='utf-8')
    if args.gui and args.hold_s > 0:
        end = time.monotonic() + args.hold_s
        a_end = torch.tensor(np.clip(2 * (Q[-1] - lo) / (hi - lo) - 1, -1, 1), device=env.device,
                             dtype=torch.float32).repeat(env.num_envs, 1)
        while time.monotonic() < end:
            env.step(a_end)
    env.close()


def main(argv=None):
    args = parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(status='starting', training=False)
    import soil_mpm  # noqa: F401  (ASCII temp 를 Kit 보다 먼저)
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=not args.gui, visualizer=['kit'] if args.gui else None, device=args.physx_device)
    app = launcher.app
    code = 1
    try:
        run(args, report)
        code = 0 if report['status'] == 'passed' else 1
    except Exception as exc:
        report.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        (out / 'summary.json').write_text(json.dumps(report, indent=2, default=float), encoding='utf-8')
        print(json.dumps({k: v for k, v in report.items() if k != 'traceback'}, indent=2, default=float))
        app.close()
    return code


if __name__ == '__main__':
    sys.exit(main())
