"""Isaac Sim: 실제 굴착기 + MPM 흙 스크립트 굴착 사이클 (scoop → carry → swing → dump) 검증.

학습 없음. 관절 위치 목표는 excavator_core.soil_mpm.dig_cycle_plan (원통좌표 경로 + IK).
판정(summary.json `checks`):
  scooped        퍼 담은 양 ≥ 0.25 m³
  carry_spill    운반 정지 2 s 동안 흘린 비율 ≤ 10 %
  delivered      드롭존에 들어간 양 ≥ 하역 직전 버킷 양의 80 %
  carry_force    운반 중 버킷이 받은 연직력 ≈ 실린 흙 무게 (±30 %) — 양방향 결합 증거
  boom_effort    운반 중 붐 관절 토크가 빈 버킷 때보다 커진다 — 흙 무게가 관절까지 전달
  pose_vs_fk     PhysX 링크 원점 ↔ FK 최대 차 < 0.10 m (흙 경계로 쓰는 다섯 링크 전부: 차체·cab·붐·스틱·버킷)
  tracking       흙 밖 구간(접근·들기·운반·스윙·하역) 관절 추종 오차 < 0.05 rad — 불안정·튐 검출
  dig_lag        흙 속 구간(내리기·끌기·말기) 처짐 < 0.15 rad. 축축한 모래(11-02)는 흙 저항이 붐 구동 한계
                 (DRIVE_MAX_FORCE)에 닿아 실기처럼 느려진다 — 한계에 닿은 비율은 dig_saturated_fraction
  finite         NaN 없음

    C:\\isaacsim\\python.bat sim_isaac\\smoke_soil_mpm.py --headless --out runs/soil_mpm_smoke
    C:\\isaacsim\\python.bat sim_isaac\\smoke_soil_mpm.py --hold-s 60 --out runs/soil_mpm_gui   # GUI 눈 확인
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
from excavator_core import interface as I, kinematics as K, soil_mpm as S  # noqa: E402

DIG_PHASES = ('lower', 'drag', 'curl')


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--headless', action='store_true')
    p.add_argument('--out', default=str(ROOT / 'runs/soil_mpm_smoke'))
    p.add_argument('--device', default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--settle-s', type=float, default=1.0)
    p.add_argument('--hold-s', type=float, default=0., help='GUI: 끝난 뒤 이 시간만큼 화면 유지 (60 s 확인 습관)')
    p.add_argument('--surface', action='store_true', help='LiDAR·depth 용 흙 표면 메시도 만든다')
    p.add_argument('--lidar', action='store_true', help='정면 OS1 으로 흙 더미를 검출한다 (온라인 에셋 필요)')
    p.add_argument('--max-wall-s', type=float, default=600.)
    return p


def screenshot(scene, path):
    if scene.headless:
        return
    try:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        capture_viewport_to_file(get_active_viewport(), str(path))
    except Exception as exc:
        print('[SOIL MPM] screenshot unavailable: ' + repr(exc), flush=True)


def run(args, app, publish, report):
    from soil_mpm_scene import SoilMPMScene
    deadline = time.monotonic() + args.max_wall_s
    out = Path(args.out)
    t0 = time.perf_counter()
    scene = SoilMPMScene(app, headless=args.headless, device=args.device, seed=args.seed,
                         surface=args.surface, lidar=args.lidar)
    report.update(build_s=time.perf_counter() - t0, particles=scene.soil.N, particle_volume_m3=scene.pvol,
                  pile_m3=scene.soil.N * scene.pvol, panel_usd_error_m=scene.panel_error_m,
                  device=str(scene.soil.device), material=scene.soil.material.__dict__,
                  link_mesh_triangles={S.ARM_LINKS[b]: len(t) for b, _, t in scene.link_meshes})
    publish('scene built')
    phases, Q = S.dig_cycle_plan(geom=scene.geom)
    scene.teleport(Q[0])
    scene.settle_soil(args.settle_s)
    for _ in range(30):                                   # 팔이 목표에 자리 잡게
        scene.step(Q[0])
    if scene.ouster is not None:
        report['lidar_before'] = lidar_detect(scene)
        publish(f"LiDAR before dig: {report['lidar_before']}")
    rows, shots = [], {'carry_hold': 'carry.png', 'dump': 'dump.png', 'dump_hold': 'after_dump.png'}
    t0 = time.perf_counter()
    for k, (phase, q) in enumerate(zip(phases, Q)):
        if time.monotonic() > deadline or not app.is_running():
            raise TimeoutError('bounded runtime expired or app closed')
        rep = scene.step(q)
        if k % I.ACTION_REPEAT == 0 or k == len(Q) - 1:
            pivot, R = scene.bucket_pose()
            fk_m, fk_deg = scene.link_fk_error()
            x = scene.soil.positions()[0]
            inb = S.in_bucket(x, pivot, R)
            rows.append(dict(step=k, phase=str(phase), bucket_m3=float(inb.sum() * scene.pvol),
                             drop_m3=float((S.in_drop_zone(x) & ~inb).sum() * scene.pvol),
                             force_N=rep.force[0].tolist(), torque_Nm=rep.torque[0].tolist(),
                             effort=scene.efforts().tolist(), q=scene.q().tolist(), q_target=q.tolist(),
                             fk_error_m=fk_m, fk_error_deg=fk_deg, substeps=rep.substeps,
                             link_force_N=np.linalg.norm(rep.body_force[0], axis=1).tolist(),
                             mpm_vs_physx_m=scene.mpm_vs_physx_m,
                             fixups=int(rep.fixups[0]), nan=int(np.isnan(x).sum())))
            if scene.surface is not None and k % (I.ACTION_REPEAT * 2) == 0:
                scene.update_surface(pivot, R)
        if phase in shots and (k + 1 == len(Q) or phases[k + 1] != phase):
            screenshot(scene, out / shots.pop(phase))
        if k % (I.ACTION_REPEAT * 30) == 0:
            r = rows[-1]
            print(f"[SOIL MPM] t={k / I.PHYSICS_HZ:5.1f} {phase:10s} bucket={r['bucket_m3']:.3f} m3 "
                  f"drop={r['drop_m3']:.3f} Fz={r['force_N'][2]:8.0f} N boom_effort={r['effort'][0]:9.0f}", flush=True)
    wall = time.perf_counter() - t0
    by = {p: [r for r in rows if r['phase'] == p] for p in dict.fromkeys(phases)}
    hold, dump = by['carry_hold'], by['dump']
    empty_effort = float(np.mean([r['effort'][0] for r in by['lower'][:3]]))
    carry_v = hold[-1]['bucket_m3']
    weight = carry_v * scene.soil.material.density * I.G_ACCEL
    fz = float(np.mean([r['force_N'][2] for r in hold]))
    res = dict(sim_s=len(Q) / I.PHYSICS_HZ, wall_s=wall, realtime_factor=len(Q) / I.PHYSICS_HZ / wall,
               scooped_peak_m3=max(r['bucket_m3'] for r in rows), carry_start_m3=hold[0]['bucket_m3'],
               carry_end_m3=carry_v, carry_spill_fraction=(hold[0]['bucket_m3'] - carry_v) / max(hold[0]['bucket_m3'], 1e-9),
               before_dump_m3=dump[0]['bucket_m3'], delivered_m3=rows[-1]['drop_m3'],
               delivered_kg=rows[-1]['drop_m3'] * scene.soil.material.density,
               carry_force_z_N=fz, carry_weight_N=weight,
               boom_effort_empty=empty_effort, boom_effort_carry=float(np.mean([r['effort'][0] for r in hold])),
               max_fk_error_m=max(r['fk_error_m'] for r in rows), max_fk_error_deg=max(r['fk_error_deg'] for r in rows),
               max_link_force_N=dict(zip(S.ARM_LINKS, np.max([r['link_force_N'] for r in rows], 0).tolist())),
               max_substeps=max(r['substeps'] for r in rows),
               max_mpm_vs_physx_m=max(r['mpm_vs_physx_m'] for r in rows),
               total_fixups=int(sum(r['fixups'] for r in rows)), nan=int(sum(r['nan'] for r in rows)),
               max_drag_force_N=float(max(np.linalg.norm(r['force_N']) for r in by['drag'])),
               tracking_error_rad=float(np.max([np.abs(np.subtract(r['q'], r['q_target'])).max() for r in rows
                                                if r['phase'] not in DIG_PHASES])),
               dig_lag_rad=float(np.max([np.abs(np.subtract(r['q'], r['q_target'])).max() for r in rows
                                         if r['phase'] in DIG_PHASES])),
               dig_saturated_fraction=float(np.mean([np.abs(r['effort']).max() >= .9 * I.DRIVE_MAX_FORCE
                                                     for r in rows if r['phase'] in DIG_PHASES])))
    checks = dict(scooped=res['scooped_peak_m3'] >= .25,
                  carry_spill=res['carry_spill_fraction'] <= .10,
                  delivered=res['delivered_m3'] >= .8 * res['before_dump_m3'],
                  carry_force=abs(-fz - weight) <= .3 * weight,
                  boom_effort=abs(res['boom_effort_carry']) > abs(empty_effort),
                  pose_vs_fk=res['max_fk_error_m'] < .10,
                  tracking=res['tracking_error_rad'] < .05,
                  dig_lag=res['dig_lag_rad'] < .15,
                  finite=res['nan'] == 0)
    report.update(res, checks=checks, force_error=scene.force_error, lidar_error=scene.lidar_error)
    (out / 'trace.json').write_text(json.dumps(rows), encoding='utf-8')
    if scene.ouster is not None:
        report['lidar_after'] = lidar_detect(scene)
    if not args.headless and args.hold_s > 0:
        publish(f'GUI hold {args.hold_s:.0f} s')
        end = time.monotonic() + args.hold_s
        q_end = Q[-1]
        while time.monotonic() < end and app.is_running():
            scene.step(q_end)
    report['status'] = 'passed' if all(checks.values()) else 'failed'
    return report


def lidar_detect(scene, settle_steps=int(3 * I.PHYSICS_HZ / I.LIDAR_HZ)):
    """정면 OS1 → excavator_core.lidar.detect_pile_lidar. LiDAR 는 흙 표면 메시를 본다.
    정답 = 드롭존 밖·버킷 밖 MPM 입자의 xy 중심과 최고 높이."""
    from excavator_core import lidar as LD
    pivot, R = scene.bucket_pose()
    x = scene.soil.positions()[0]
    ground = ~S.in_bucket(x, pivot, R) & ~S.in_drop_zone(x)
    scene.update_surface(pivot, R)
    for _ in range(settle_steps):                 # 한 회전 이상 렌더해 새 scan 을 받는다
        scene.world.step(render=True)
    scan = scene.ouster.read(scene.sensor_pos)
    if scan is None or len(scan.points) == 0:
        return dict(points=0)
    res = LD.detect_pile_lidar(scan, scene.q(), scene.geom)
    truth_xy = x[ground, :2].mean(0)
    out = dict(points=int(len(scan.points)), stats=res.stats, truth_xy=truth_xy.tolist(),
               truth_height_m=float(x[ground, 2].max()))
    if res.pile is not None:
        c = np.asarray(res.pile.centroid_xy, float)
        out.update(center_xy=c.tolist(), center_error_m=float(np.linalg.norm(c - truth_xy)),
                   height_m=float(res.pile.height))
    return out


def main(argv=None):
    args = parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(status='starting', training=False)
    started = time.monotonic()

    def publish(msg=None):
        if msg:
            print('[SOIL MPM] ' + msg, flush=True)
            report['last_stage'] = msg
        report['elapsed_s'] = time.monotonic() - started
        (out / 'summary.json').write_text(json.dumps(report, indent=2, default=float), encoding='utf-8')

    publish('starting')
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': args.headless})
    code = 1
    try:
        run(args, app, publish, report)
        code = 0 if report['status'] == 'passed' else 1
    except Exception as exc:
        report.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        publish('done')
        print(json.dumps({k: v for k, v in report.items() if k != 'traceback'}, indent=2, default=float))
        app.close()
    return code


if __name__ == '__main__':
    sys.exit(main())
