"""Isaac Sim: 실제 굴착기 + **PhysX PBD 입자 흙** — MPM smoke(smoke_soil_mpm.py)와 같은 더미·같은 스크립트 사이클로 비교.

Isaac Sim 내장 PhysX 입자(위치 기반 동역학 PBD, GPU)로 같은 원뿔 더미(8.8 만 입자, 간격 0.05 m, 같은 질량)를 만든다.
흙과 굴착기는 PhysX 가 직접 부딪힌다(MPM 처럼 반력을 따로 계산해 거는 결합이 없다). 상수는 interface PBD_* 블록.

MPM 과 다른 점(공정한 비교를 위해 맞춘 것 / 못 맞춘 것):
  맞춤   더미 모양·입자 수·질량, 스크립트 관절 경로(S.dig_cycle_plan), 팔 질량·드라이브(MPM_DRIVE_DAMPING + 속도 목표),
         버킷 윗판(보이는 버킷은 막혀 있다 — USD 콜라이더에 없어 이 씬에만 단다), 드롭존 = 막힌 링(MPM 처럼)
  다름   흙 모델(PBD 접촉·마찰·단위 없는 점착 vs Mohr-Coulomb 강도), 링크 경계(PhysX 링크 콜라이더 상자 vs MPM 보이는
         메시 껍질 — 스틱 콜라이더는 관절 0.52 m 뿐), 흙 반력을 직접 못 읽는다(붐 토크로 본다)

지표(summary.json) — MPM smoke 와 같은 이름: scooped_peak_m3, carry_spill_fraction, delivered_m3/kg, boom_effort_*,
tracking_error_rad, dig_lag_rad, realtime_factor, pile_after_settle(더미가 자중에 얼마나 퍼졌나), scattered_fraction_end
(더미에서 3.5 m 밖·드롭존 밖으로 흩어진 흙), particle_speed_p999_max(튀는 입자). `tools/compare_soil.py` 로 나란히 본다.

    C:\\isaacsim\\python.bat sim_isaac\\smoke_soil_pbd.py --headless --out runs/soil_pbd_smoke
    C:\\isaacsim\\python.bat sim_isaac\\smoke_soil_pbd.py --hold-s 30 --out runs/soil_pbd_gui      # GUI 눈 확인
    C:\\isaacsim\\python.bat sim_isaac\\smoke_soil_pbd.py --headless --cohesion 0.05 --out runs/soil_pbd_c005
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'sim_isaac'))
from excavator_core import interface as I, kinematics as K, soil_mpm as S  # noqa: E402

DIG_PHASES = ('lower', 'drag', 'curl')
TAG = '[SOIL PBD]'


def parser():
    from _bootstrap import add_stance_arg
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--headless', action='store_true')
    p.add_argument('--out', default=str(ROOT / 'runs/soil_pbd_smoke'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--settle-s', type=float, default=1.0)
    p.add_argument('--hold-s', type=float, default=0., help='GUI: 끝난 뒤 이 시간만큼 화면 유지')
    p.add_argument('--max-wall-s', type=float, default=900.)
    p.add_argument('--friction', type=float, default=I.PBD_FRICTION)
    p.add_argument('--cohesion', type=float, default=I.PBD_COHESION)
    p.add_argument('--adhesion', type=float, default=I.PBD_ADHESION, help='입자–강체 부착. 입자끼리는 × --adhesion-scale')
    p.add_argument('--adhesion-scale', type=float, default=1.0, help='입자–입자 부착 배율 (알갱이 입자의 "점착")')
    p.add_argument('--fluid', action='store_true', help='유체 입자(진흙처럼) — cohesion·--viscosity 가 걸린다')
    p.add_argument('--viscosity', type=float, default=0.0)
    p.add_argument('--iterations', type=int, default=I.PBD_SOLVER_ITERATIONS)
    p.add_argument('--density', type=float, default=I.MPM_DENSITY, help='건조 모래와 비교할 땐 I.MPM_DRY_DENSITY(1600)')
    add_stance_arg(p, 'pinned')
    return p


def closed_drop_zone(stage, x, y, radius, wall_h, thickness=0.10, n_seg=72, path='/World/DropZone'):
    """드롭존 = 바닥 마커 + **틈 없는** 링 울타리(겹치는 패널). brick 용 울타리(add_drop_zone)는 패널 사이가 40 % 비어 있어
    입자가 샌다 — MPM 도 드롭존을 막힌 링으로 본다(I.MPM_DROP_WALL_T_M)."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics
    pad = UsdGeom.Cylinder.Define(stage, Sdf.Path(path + '/pad'))
    pad.CreateRadiusAttr(float(radius))
    pad.CreateHeightAttr(0.04)
    pad.CreateAxisAttr('Z')
    pad.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.75, 0.35)])
    pad.CreateDisplayOpacityAttr([0.4])
    UsdGeom.Xformable(pad.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(float(x), float(y), 0.02))
    rc = radius + thickness / 2
    chord = 2 * math.pi * rc / n_seg * 1.15
    for k in range(n_seg):
        a = 2 * math.pi * k / n_seg
        c = UsdGeom.Cube.Define(stage, Sdf.Path(path + f'/wall_{k:02d}'))
        c.CreateSizeAttr(1.0)
        c.CreateDisplayColorAttr([Gf.Vec3f(0.20, 0.45, 0.28)])
        xf = UsdGeom.Xformable(c.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(x + rc * math.cos(a), y + rc * math.sin(a), wall_h / 2))
        yaw = a + math.pi / 2
        xf.AddOrientOp().Set(Gf.Quatf(math.cos(yaw / 2), Gf.Vec3f(0, 0, math.sin(yaw / 2))))
        xf.AddScaleOp().Set(Gf.Vec3f(chord, thickness, wall_h))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())


def bucket_top_plate(stage, bucket_path):
    """보이는 버킷의 윗판(z = 0)을 PhysX 콜라이더로 단다 — USD 버킷 콜라이더엔 없다(S.BUCKET_MPM_PANELS 마지막 판과 같은 상자)."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics
    center, _, size = S.BUCKET_MPM_PANELS[-1]
    c = UsdGeom.Cube.Define(stage, Sdf.Path(bucket_path + '/pbd_top_plate'))
    c.CreateSizeAttr(1.0)
    c.CreatePurposeAttr('guide')
    xf = UsdGeom.Xformable(c.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    xf.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())


class SoilPBDScene:
    """굴착기 + 드롭존 + PhysX PBD 입자 더미. `step(q_target)` 이 물리 1 step."""

    def __init__(self, app, headless=True, stance='pinned', seed=0, friction=I.PBD_FRICTION,
                 cohesion=I.PBD_COHESION, adhesion=I.PBD_ADHESION, iterations=I.PBD_SOLVER_ITERATIONS, render_every=2,
                 adhesion_scale=1.0, fluid=False, viscosity=0.0,
                 density=I.MPM_DENSITY):
        import carb
        from omni.physx.scripts import particleUtils, physicsUtils
        from pxr import Gf, Sdf, Vt
        from _boulder_scene import load_scene_helpers
        from _bootstrap import (load_api, get_stage, USD_PATH, align_base_z, mount_base, set_arm_drive_gains,
                                add_dome_light)
        carb.settings.get_settings().set_bool('/physics/updateParticlesToUsd', True)   # 입자 위치 = USD 점
        self.app, self.headless, self.render_every = app, headless, max(1, int(render_every))
        h = load_scene_helpers(app)
        self.api = load_api(verbose=False)
        self.world = self.api['World'](stage_units_in_meters=1., physics_dt=1 / I.PHYSICS_HZ,
                                       rendering_dt=1 / I.PHYSICS_HZ)
        self.world.scene.add_default_ground_plane()
        pc = self.world.get_physics_context()
        pc.set_gravity(-abs(I.G_ACCEL))
        pc.enable_gpu_dynamics(True)                       # PhysX 입자는 GPU 에서만 돈다
        pc.set_broadphase_type('GPU')
        self.stage = stage = get_stage()
        add_dome_light(stage, intensity=h.args.light)
        self.pp = '/World/excavator'
        self.api['add_reference_to_stage'](usd_path=str(USD_PATH), prim_path=self.pp)
        self.stance = stance
        self.free_base, self.base_z = I.stance_base(stance)
        align_base_z(stage, self.pp, self.pp + '/base_link', self.base_z, verbose=False)
        self.support_z = mount_base(stage, self.pp, self.free_base, self.base_z, verbose=False)
        set_arm_drive_gains(stage, I.DRIVE_STIFFNESS, I.MPM_DRIVE_DAMPING, I.arm_max_torque(), I.arm_max_velocity(),
                            verbose=False)
        self.geom = K.geom_from_scene([0, 0, self.base_z])
        closed_drop_zone(stage, *I.DROP_NOMINAL[:2], 1.5, I.BB_BOX_WALL_TOP)
        bucket_top_plate(stage, self.pp + '/bucket')
        # 입자
        sp = I.PBD_PARTICLE_SPACING_M
        r_solid = I.PBD_REST_OFFSET_RATIO * sp
        scene_path = getattr(pc, 'prim_path', '/physicsScene')
        ps_path = '/World/SoilPBD/system'
        particleUtils.add_physx_particle_system(
            stage, ps_path, simulation_owner=Sdf.Path(scene_path), particle_contact_offset=sp,
            contact_offset=sp, rest_offset=r_solid, solid_rest_offset=r_solid, fluid_rest_offset=0.99 * r_solid,
            solver_position_iterations=int(iterations), max_velocity=I.PBD_MAX_VELOCITY,
            max_depenetration_velocity=I.PBD_MAX_DEPENETRATION_VELOCITY)
        mat = '/World/SoilPBD/material'
        particleUtils.add_pbd_particle_material(stage, mat, friction=float(friction), particle_friction_scale=1.0,
                                               damping=0.0, cohesion=float(cohesion), adhesion=float(adhesion),
                                               particle_adhesion_scale=float(adhesion_scale), viscosity=float(viscosity),
                                               density=float(density))
        physicsUtils.add_physics_material_to_prim(stage, stage.GetPrimAtPath(ps_path), mat)
        self.pile0, self.pvol = S.sample_cone(I.PILE_NOMINAL[:2], spacing=sp, seed=seed, jitter=0.0)
        self.N = len(self.pile0)
        self.points = particleUtils.add_physx_particleset_points(
            stage, Sdf.Path('/World/SoilPBD/sand'), Vt.Vec3fArray.FromNumpy(self.pile0.astype(np.float32)),
            Vt.Vec3fArray.FromNumpy(np.zeros_like(self.pile0, np.float32)), [2 * r_solid] * self.N, Sdf.Path(ps_path),
            self_collision=True, fluid=bool(fluid), particle_group=0, particle_mass=float(density) * self.pvol, density=0.0)
        self.points.CreateDisplayColorAttr([Gf.Vec3f(0.76, 0.64, 0.45)])
        self.material = dict(friction=float(friction), cohesion=float(cohesion), adhesion=float(adhesion),
                             adhesion_scale=float(adhesion_scale), fluid=bool(fluid), viscosity=float(viscosity),
                             iterations=int(iterations), density=float(density), spacing=sp, solid_rest_offset=r_solid)
        if not headless:
            h.set_start_view(I.PILE_NOMINAL[:2], I.DROP_NOMINAL[:2], (self.geom.base_xyz + self.geom.p_cab)[:2])
        self.robot = self.world.scene.add(self.api['Articulation'](prim_path=self.pp, name='excavator'))
        self.world.reset()
        names = list(self.robot.dof_names)
        self.arm = [names.index(n + '_joint') for n in I.JOINT_NAMES]
        view = self.robot._articulation_view
        self.bucket_index = view.get_body_index('bucket')
        self.physics_view = view._physics_view
        self.full = np.asarray(self.robot.get_joint_positions()).ravel().copy()
        self._attr = self.points.GetPointsAttr()
        self.steps = 0

    def positions(self):
        return np.asarray(self._attr.Get(), float)

    def q(self):
        return np.asarray(self.robot.get_joint_positions()).ravel()[self.arm]

    def efforts(self):
        try:
            return np.asarray(self.robot.get_measured_joint_efforts()).ravel()[self.arm]
        except Exception:
            return np.full(4, np.nan)

    def bucket_pose(self):
        tf = np.asarray(self.physics_view.get_link_transforms()).reshape(-1, self.physics_view.max_links, 7)
        row = tf[0, self.bucket_index]
        return row[:3].astype(float), S.quat_xyzw_to_matrix(row[3:])

    def teleport(self, q):
        self.full[self.arm] = q
        self.robot.set_joint_positions(self.full)
        self.robot.set_joint_velocities(np.zeros_like(self.full))
        self.robot.apply_action(self.api['ArticulationAction'](joint_positions=self.full,
                                                               joint_velocities=np.zeros_like(self.full)))
        self.world.step(render=False)

    def step(self, q_target):
        """관절 목표 + 그 속도(목표 차분)를 드라이브에 건다 — MPM 씬(SoilMPMScene.step)과 같은 구동."""
        q_target = np.asarray(q_target, float)
        prev = self.full[self.arm].copy()
        self.full[self.arm] = q_target
        vel = np.zeros_like(self.full)
        vel[self.arm] = (q_target - prev) * I.PHYSICS_HZ
        self.robot.apply_action(self.api['ArticulationAction'](joint_positions=self.full, joint_velocities=vel))
        self.world.step(render=False)
        if not self.headless and self.steps % self.render_every == 0:
            self.world.render()
        self.steps += 1


def screenshot(scene, path):
    if scene.headless:
        return
    try:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        capture_viewport_to_file(get_active_viewport(), str(path))
    except Exception as exc:
        print(f'{TAG} screenshot unavailable: {exc!r}', flush=True)


def run(args, app, publish, report):
    from _bootstrap import stance_from_args
    deadline = time.monotonic() + args.max_wall_s
    out = Path(args.out)
    t0 = time.perf_counter()
    scene = SoilPBDScene(app, headless=args.headless, stance=stance_from_args(args), seed=args.seed,
                         friction=args.friction, cohesion=args.cohesion, adhesion=args.adhesion,
                         adhesion_scale=args.adhesion_scale, fluid=args.fluid, viscosity=args.viscosity,
                         iterations=args.iterations, density=args.density)
    report.update(model='physx_pbd', build_s=time.perf_counter() - t0, particles=scene.N,
                  particle_volume_m3=scene.pvol, pile_m3=scene.N * scene.pvol, material=scene.material,
                  stance=scene.stance, pile_initial=S.pile_shape(scene.pile0))
    publish('scene built')
    phases, Q = S.dig_cycle_plan(geom=scene.geom)
    scene.teleport(Q[0])
    for _ in range(int(round(args.settle_s * I.PHYSICS_HZ)) + 30):     # 흙 가라앉히기 + 팔 자리 잡기
        scene.step(Q[0])
    report['pile_after_settle'] = S.pile_shape(scene.positions())
    publish(f"settled: {report['pile_after_settle']}")
    rows, shots = [], {'carry_hold': 'carry.png', 'dump': 'dump.png', 'dump_hold': 'after_dump.png'}
    x_prev, speed_p999 = scene.positions(), []
    t0 = time.perf_counter()
    for k, (phase, q) in enumerate(zip(phases, Q)):
        if time.monotonic() > deadline or not app.is_running():
            raise TimeoutError('bounded runtime expired or app closed')
        scene.step(q)
        if k % I.ACTION_REPEAT == 0 or k == len(Q) - 1:
            pivot, R = scene.bucket_pose()
            x = scene.positions()
            inb = S.in_bucket(x, pivot, R)
            v = np.linalg.norm(x - x_prev, axis=1) * I.PHYSICS_HZ / I.ACTION_REPEAT
            x_prev = x
            speed_p999.append(float(np.percentile(v, 99.9)))
            rows.append(dict(step=k, phase=str(phase), bucket_m3=float(inb.sum() * scene.pvol),
                             drop_m3=float((S.in_drop_zone(x) & ~inb).sum() * scene.pvol),
                             scattered=float(S.scattered_mask(x, pivot, R).mean()),
                             effort=scene.efforts().tolist(), q=scene.q().tolist(), q_target=q.tolist(),
                             speed_p999=speed_p999[-1], speed_max=float(v.max()),
                             nan=int(np.isnan(x).sum())))
        if phase in shots and (k + 1 == len(Q) or phases[k + 1] != phase):
            screenshot(scene, out / shots.pop(phase))
        if k % (I.ACTION_REPEAT * 30) == 0:
            r = rows[-1]
            print(f"{TAG} t={k / I.PHYSICS_HZ:5.1f} {phase:10s} bucket={r['bucket_m3']:.3f} m3 drop={r['drop_m3']:.3f} "
                  f"scattered={r['scattered']:.3f} v99.9={r['speed_p999']:.2f} m/s boom={r['effort'][0]:9.0f}", flush=True)
    wall = time.perf_counter() - t0
    by = {p: [r for r in rows if r['phase'] == p] for p in dict.fromkeys(phases)}
    hold, dump = by['carry_hold'], by['dump']
    loaded = float(np.mean([r['effort'][0] for r in by['swing'][-2:]]))
    empty = float(np.mean([r['effort'][0] for r in by['dump_hold'][-3:]]))
    res = dict(sim_s=len(Q) / I.PHYSICS_HZ, wall_s=wall, realtime_factor=len(Q) / I.PHYSICS_HZ / wall,
               scooped_peak_m3=max(r['bucket_m3'] for r in rows), carry_start_m3=hold[0]['bucket_m3'],
               carry_end_m3=hold[-1]['bucket_m3'],
               carry_spill_fraction=(hold[0]['bucket_m3'] - hold[-1]['bucket_m3']) / max(hold[0]['bucket_m3'], 1e-9),
               before_dump_m3=dump[0]['bucket_m3'], delivered_m3=rows[-1]['drop_m3'],
               delivered_kg=rows[-1]['drop_m3'] * args.density,
               boom_effort_empty=empty, boom_effort_loaded=loaded,
               boom_effort_carry=float(np.mean([r['effort'][0] for r in hold])),
               scattered_fraction_end=rows[-1]['scattered'],
               scattered_fraction_max=max(r['scattered'] for r in rows),
               particle_speed_p999_max=max(speed_p999), particle_speed_max=max(r['speed_max'] for r in rows),
               nan=int(sum(r['nan'] for r in rows)),
               tracking_error_rad=float(np.max([np.abs(np.subtract(r['q'], r['q_target'])).max() for r in rows
                                                if r['phase'] not in DIG_PHASES])),
               dig_lag_rad=float(np.max([np.abs(np.subtract(r['q'], r['q_target'])).max() for r in rows
                                         if r['phase'] in DIG_PHASES])),
               dig_saturated_fraction=float(np.mean([(np.abs(r['effort']) >= .9 * I.arm_max_torque()).any()
                                                     for r in rows if r['phase'] in DIG_PHASES])))
    checks = dict(scooped=res['scooped_peak_m3'] >= .25,
                  carry_spill=res['carry_spill_fraction'] <= .10,
                  delivered=res['delivered_m3'] >= .8 * res['before_dump_m3'],
                  boom_effort=abs(loaded) > abs(empty),
                  tracking=res['tracking_error_rad'] < .05,
                  dig_lag=res['dig_lag_rad'] < .15,
                  finite=res['nan'] == 0)
    report.update(res, checks=checks)
    (out / 'trace.json').write_text(json.dumps(rows), encoding='utf-8')
    if not args.headless and args.hold_s > 0:
        publish(f'GUI hold {args.hold_s:.0f} s')
        end = time.monotonic() + args.hold_s
        while time.monotonic() < end and app.is_running():
            scene.step(Q[-1])
    report['status'] = 'passed' if all(checks.values()) else 'failed'
    return report


def main(argv=None):
    args = parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(status='starting', training=False)
    started = time.monotonic()

    def publish(msg=None):
        if msg:
            print(f'{TAG} {msg}', flush=True)
            report['last_stage'] = msg
        report['elapsed_s'] = time.monotonic() - started
        (out / 'summary.json').write_text(json.dumps(report, indent=2, default=float), encoding='utf-8')

    publish('starting')
    from isaacsim import SimulationApp
    from _bootstrap import korean_font_args
    app = SimulationApp({'headless': args.headless, 'extra_args': [] if args.headless else korean_font_args()})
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
