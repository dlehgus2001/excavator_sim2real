"""Isaac Sim 단일 env: 실제 굴착기 articulation + GPU MPM 흙(soil_mpm) 양방향 결합.

흙은 굴착기 전체와 부딪힌다: 버킷 = USD 콜라이더 여섯 장, 차체·cab·붐·스틱 = 보이는 메시 껍질
(I.MPM_LINK_SHELL_M). 반력은 링크마다 그 링크에 건다.

물리 1 step 순서 (명시적 결합, 1 step 지연):
  1. 관절 위치 목표 + 흙 반력(버킷 링크 wrench, I.MPM_WRENCH_ALPHA 로 완화)을 건다
  2. world.step()  — PhysX 가 팔을 움직인다
  3. MPM 버킷 자세 = FK(관절 목표 + 저역통과(실측 − 목표)) 까지 MPM 을 진행 → 새 반력
     (실측 자세를 그대로 쓰면 부가질량 불안정으로 떨린다 — I.MPM_DEFLECTION_TAU_S 설명)
stance(I.BASE_STANCES): pinned = base 고정, pad = 0.6 m 지지대 위에 바퀴로(base 1.435 m), ground = 지면에 바퀴로
(base 0.835 m, 실기처럼). pad·ground 는 free base(_bootstrap.stand_base_on_pad).
매 step base_link 실측 자세를 geom 에 넣어 MPM 링크 껍질(차체 포함)·흙 토크가 들리고 기운 차체를 따라간다.
PhysX 버킷 링크 자세는 지표·검증용으로 읽는다. 흙은 렌더 전용 UsdGeom.Points
(+ 선택: LiDAR·depth 가 볼 수 있는 표면 높이장 메시, 충돌 없음)로 보인다.

SimulationApp 을 먼저 만든 뒤 생성한다.
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'sim_isaac'))
from excavator_core import interface as I, kinematics as K, soil_mpm as S  # noqa: E402

SOIL_COLOR = (.42, .30, .18)


def read_bucket_panels(stage, path='/World/excavator/bucket'):
    """USD 버킷 콜라이더 6 개를 bucket 프레임으로 읽어 S.BUCKET_PANELS 와 1 mm 로 대조한다."""
    from pxr import Usd, UsdGeom
    bucket = stage.GetPrimAtPath(path)
    cache, rows = UsdGeom.XformCache(), []
    for prim in Usd.PrimRange(bucket, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Cube) and '/collisions/' in str(prim.GetPath()):
            m = np.array(cache.ComputeRelativeTransform(prim, bucket)[0])
            lengths = np.linalg.norm(m[:3, :3], axis=1)
            rows.append(dict(path=str(prim.GetPath()), center=m[3, :3], axes=m[:3, :3] / lengths[:, None],
                             size=lengths * float(UsdGeom.Cube(prim).GetSizeAttr().Get())))
    if len(rows) != 6:
        raise ValueError(f'expected six bucket collider panels, got {len(rows)}')
    worst = 0.
    for center, rpy, size in S.BUCKET_PANELS:
        row = min(rows, key=lambda r: np.linalg.norm(r['center'] - center))
        err = max(np.abs(row['center'] - center).max(), np.abs(row['size'] - size).max(),
                  np.abs(np.abs(row['axes']) - np.abs(S.euler_rotation(rpy).T)).max())
        if err > 1e-3:
            raise ValueError(f'bucket panel differs from S.BUCKET_PANELS by {err:.4f}: {row["path"]}')
        worst = max(worst, err)
    return worst


def read_link_meshes(stage, robot_path, links=S.ARM_LINKS[:-1]):
    """링크마다 보이는 메시(콜라이더 제외, 자식 강체 제외)를 그 링크 프레임 삼각형으로 모은다.

    반환: [(body 번호 = S.ARM_LINKS 순서, verts [V,3], tris [T,3])]. 흙 경계(MPMSoil meshes)로 쓴다.
    """
    from pxr import Usd, UsdGeom, UsdPhysics
    cache, out = UsdGeom.XformCache(), []
    for name in links:
        link = stage.GetPrimAtPath(f'{robot_path}/{name}')
        if not link:
            raise ValueError(f'link prim not found: {robot_path}/{name}')
        verts, tris, n = [], [], 0
        it = iter(Usd.PrimRange(link, Usd.TraverseInstanceProxies()))
        for prim in it:
            if prim != link and (prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.GetName() == 'collisions'):
                it.PruneChildren()
                continue
            if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).GetPurposeAttr().Get() == 'guide':
                continue
            mesh = UsdGeom.Mesh(prim)
            pts = np.asarray(mesh.GetPointsAttr().Get() or [], float)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], int)
            idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], int)
            if len(pts) == 0 or len(counts) == 0:
                continue
            m = np.array(cache.ComputeRelativeTransform(prim, link)[0])
            verts.append(np.c_[pts, np.ones(len(pts))] @ m[:, :3])
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            for c in np.unique(counts[counts >= 3]):          # 다각형 → 부채꼴 삼각형
                s0 = starts[counts == c]
                for k in range(1, c - 1):
                    tris.append(np.stack([idx[s0], idx[s0 + k], idx[s0 + k + 1]], 1) + n)
            n += len(pts)
        if not verts:
            raise ValueError(f'no visual mesh under {link.GetPath()}')
        out.append((S.ARM_LINKS.index(name), np.vstack(verts), np.vstack(tris)))
    return out


class ParticleRender:
    """흙 입자 = UsdGeom.Points (렌더 전용). 지름 = 입자 간격 × 1.3 (빈틈 없이 보이게)."""

    def __init__(self, stage, n, path='/World/SoilMPM/particles', spacing=S.particle_spacing()):
        from pxr import Gf, UsdGeom, Vt
        self.points = UsdGeom.Points.Define(stage, path)
        self.points.CreateWidthsAttr(Vt.FloatArray([spacing * 1.3] * n))
        self.points.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        self.points.CreateDisplayColorAttr([Gf.Vec3f(*SOIL_COLOR)])
        self.attr = self.points.CreatePointsAttr()

    def update(self, x):
        from pxr import Vt
        self.attr.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x, np.float32)))


class SurfaceMesh:
    """흙 윗면 높이장 메시 (렌더 전용, 콜라이더 없음) — RTX LiDAR·depth 가 흙을 보게 한다."""

    def __init__(self, stage, lo=I.MPM_DOMAIN_LO, hi=I.MPM_DOMAIN_HI, res=I.MPM_SURFACE_RES_M,
                 path='/World/SoilMPM/surface'):
        from pxr import Gf, UsdGeom
        self.lo, self.hi, self.res = np.asarray(lo, float), np.asarray(hi, float), res
        self.shape = tuple(np.maximum(np.ceil((self.hi[:2] - self.lo[:2]) / res).astype(int), 1))
        nx, ny = self.shape
        X, Y = np.meshgrid(self.lo[0] + (np.arange(nx) + .5) * res, self.lo[1] + (np.arange(ny) + .5) * res,
                           indexing='ij')
        self.xy = np.stack([X.ravel(), Y.ravel()], 1)
        ids = np.arange(nx * ny).reshape(nx, ny)
        a, b, c, d = ids[:-1, :-1].ravel(), ids[1:, :-1].ravel(), ids[1:, 1:].ravel(), ids[:-1, 1:].ravel()
        faces = np.stack([a, b, c, a, c, d], 1).ravel().astype(np.int32)
        self.mesh = UsdGeom.Mesh.Define(stage, path)
        self.mesh.CreateFaceVertexCountsAttr(np.full(len(faces) // 3, 3, np.int32))
        self.mesh.CreateFaceVertexIndicesAttr(faces)
        self.mesh.CreateSubdivisionSchemeAttr('none')
        self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.CreateDisplayColorAttr([Gf.Vec3f(*SOIL_COLOR)])
        self.attr = self.mesh.CreatePointsAttr()

    def update(self, x, exclude=None):
        """exclude: 버킷 안 입자 마스크 — 버킷에 실린 흙이 지형으로 그려지지 않게 뺀다."""
        from pxr import Vt
        p = x if exclude is None else x[~exclude]
        h = S.surface_heightfield(p, self.lo, self.hi, self.res) - .01   # 지면과 z-fighting 방지
        pts = np.c_[self.xy, h.ravel()].astype(np.float32)
        self.attr.Set(Vt.Vec3fArray.FromNumpy(pts))


class SoilMPMScene:
    """굴착기(stance: 고정 / 지지대 위 / 지면에 바퀴로) + 드롭존 + MPM 흙. `step(q_target)` 이 물리 1 step.
    free_base=True 는 옛 이름(= stance "pad")."""

    def __init__(self, simulation_app, headless=True, device=None, seed=0, render_every=2,
                 surface=False, lidar=False, material: S.Material | None = None, free_base: bool = False,
                 stance: str | None = None):
        import soil_mpm  # noqa: F401  (ASCII temp → Warp)
        from soil_mpm import MPMSoil
        from _boulder_scene import load_scene_helpers
        from _bootstrap import (load_api, get_stage, USD_PATH, align_base_z, mount_base,
                                set_arm_drive_gains, add_dome_light)
        self.app, self.headless, self.render_every = simulation_app, headless, max(1, int(render_every))
        self.helpers = h = load_scene_helpers(simulation_app)
        self.api = load_api(verbose=False)
        self.world = self.api['World'](stage_units_in_meters=1., physics_dt=1 / I.PHYSICS_HZ,
                                       rendering_dt=1 / I.PHYSICS_HZ)
        self.world.scene.add_default_ground_plane()
        self.world.get_physics_context().set_gravity(-abs(I.G_ACCEL))
        self.stage = stage = get_stage()
        add_dome_light(stage, intensity=h.args.light)
        self.pp = '/World/excavator'
        self.api['add_reference_to_stage'](usd_path=str(USD_PATH), prim_path=self.pp)
        self.stance = stance or ('pad' if free_base else 'pinned')
        self.free_base, self.base_z = I.stance_base(self.stance)
        align_base_z(stage, self.pp, self.pp + '/base_link', self.base_z, verbose=False)
        self.support_z = mount_base(stage, self.pp, self.free_base, self.base_z, verbose=False)
        set_arm_drive_gains(stage, I.DRIVE_STIFFNESS, I.MPM_DRIVE_DAMPING, I.arm_max_torque(), I.arm_max_velocity(),
                            verbose=False)
        self.geom = self.geom0 = K.geom_from_scene([0, 0, self.base_z])   # free base 면 매 step 실측 자세
        h.add_drop_zone(stage, *I.DROP_NOMINAL[:2], 1.5, wall_h=I.BB_BOX_WALL_TOP)
        self.panel_error_m = read_bucket_panels(stage, self.pp + '/bucket')
        # 흙
        pts, self.pvol = S.sample_cone(I.PILE_NOMINAL[:2], seed=seed)
        self.pile0 = pts                                   # 리셋용 초기 더미
        # 흙 경계 = 굴착기 전체: 버킷은 USD 콜라이더 여섯 장(위에서 1 mm 대조), 나머지 링크는 보이는 메시 껍질
        self.link_meshes = read_link_meshes(stage, self.pp)
        self.soil = MPMSoil(pts, self.pvol, material=material, device=device, panel_body=S.BUCKET_BODY,
                            meshes=self.link_meshes, num_bodies=len(S.ARM_LINKS), primary_body=S.BUCKET_BODY)
        self.render = None if headless else ParticleRender(stage, self.soil.N)
        self.surface = SurfaceMesh(stage) if (surface or lidar) else None
        self.ouster, self.lidar_error = None, None
        if lidar:
            from excavator_core import lidar as LD
            from sim_sensors import OusterSim
            self.sensor_pos, rot = LD.lidar_pose_fixed(self.geom)
            try:
                self.ouster = OusterSim('/World/os1_front', translation=self.sensor_pos, rot=rot,
                                        variant=I.LIDAR_ISAAC_VARIANT, draw=not headless)
                h.add_lidar_stand(self.sensor_pos)
            except Exception as exc:          # 온라인 에셋 서버가 필요하다
                self.lidar_error = repr(exc)
        if not headless:
            h.set_start_view(I.PILE_NOMINAL[:2], I.DROP_NOMINAL[:2], (self.geom.base_xyz + self.geom.p_cab)[:2])
        self.robot = self.world.scene.add(self.api['Articulation'](prim_path=self.pp, name='excavator'))
        self.world.reset()
        names = list(self.robot.dof_names)
        self.arm = [names.index(n + '_joint') for n in I.JOINT_NAMES]
        view = self.robot._articulation_view
        self.bucket_index = view.get_body_index('bucket')
        self.link_index = [view.get_body_index(n) for n in S.ARM_LINKS]
        self.physics_view = view._physics_view
        self.full = np.asarray(self.robot.get_joint_positions()).ravel().copy()
        self.base_reader, self.base = None, None
        if self.free_base:
            from sim_sensors import BaseReader
            self.base_reader = BaseReader(self.robot, support_z=self.support_z, ref_z=self.base_z)
            self._update_base()
        self._zero_wrench()
        self.mpm_pose = S.MPMBucketPose(1, self.geom)
        self.mpm_vs_physx_m = 0.
        self.force_error, self.steps = None, 0
        self.last_report = None

    # ── 상태 ────────────────────────────────────────────────────────────────────
    def _update_base(self):
        """free base: 실측 base 자세 → self.geom (MPM 링크 자세·흙 토크·FK 가 쓴다), self.base = BaseState."""
        if self.base_reader is None:
            return
        p, R, self.base = self.base_reader.state()
        self.geom = self.geom0.with_base_pose(p, R)
        if hasattr(self, 'mpm_pose'):
            self.mpm_pose.geom = self.geom

    def q(self):
        return np.asarray(self.robot.get_joint_positions()).ravel()[self.arm]

    def efforts(self):
        try:
            return np.asarray(self.robot.get_measured_joint_efforts()).ravel()[self.arm]
        except Exception:
            return np.full(4, np.nan)

    def bucket_pose(self):
        """PhysX 버킷 링크 world 자세 (pivot, R). 쿼터니언은 (x, y, z, w)."""
        tf = np.asarray(self.physics_view.get_link_transforms()).reshape(-1, self.physics_view.max_links, 7)
        row = tf[0, self.bucket_index]
        return row[:3].astype(float), S.quat_xyzw_to_matrix(row[3:])

    def link_poses(self):
        """PhysX 의 S.ARM_LINKS 링크 world 자세 [5,3], [5,3,3]."""
        tf = np.asarray(self.physics_view.get_link_transforms()).reshape(-1, self.physics_view.max_links, 7)[0]
        rows = tf[self.link_index].astype(float)
        return rows[:, :3], np.stack([S.quat_xyzw_to_matrix(r[3:]) for r in rows])

    def link_fk_error(self):
        """실측 관절각의 FK(S.link_poses_fk) 와 PhysX 링크 자세의 최대 차 (m, deg) — 흙 경계 자세가 맞는지."""
        P, R = self.link_poses()
        Pf, Rf = S.link_poses_fk(self.q(), self.geom)
        ang = max(np.degrees(np.linalg.norm(S.rotation_log(a @ b.T))) for a, b in zip(R, Rf))
        return float(np.linalg.norm(P - Pf, axis=1).max()), float(ang)

    def soil_joint_torques(self):
        """팔에 지금 거는(완화된) 링크별 흙 wrench 의 관절 토크 [boom, stick, bucket, cab] (N·m)."""
        F, T, P = self.link_wrench
        return S.arm_soil_joint_torques(self.q(), P, F, T, self.geom)

    def teleport(self, q):
        """관절을 순간이동 (정지). MPM 버킷 자세도 같이 옮긴다 — 순간이동은 굴착이 아니다."""
        self.full[self.arm] = q
        self.robot.set_joint_positions(self.full)
        self.robot.set_joint_velocities(np.zeros_like(self.full))
        self.robot.apply_action(self.api['ArticulationAction'](joint_positions=self.full,
                                                               joint_velocities=np.zeros_like(self.full)))
        self.world.step(render=False)
        self._update_base()
        self.mpm_pose.reset()
        self.soil.set_bucket(*S.link_poses_fk(q, self.geom))

    def settle_soil(self, seconds=1.0):
        """팔을 멈춘 채 흙만 자중으로 가라앉힌다 (초기 응력장)."""
        self.soil.settle(seconds)

    def reset_soil(self, q, settle_s=1.0):
        """흙을 처음 더미로 되돌리고 팔을 q 로 옮긴 뒤 가라앉힌다. 남아 있던 흙 반력도 지운다.
        free base 면 들리거나 밀린 차체도 처음 자리로 돌린다."""
        self.soil.reset_envs([0], self.pile0)
        if self.base_reader is not None:
            self.base_reader.reset()
        self.teleport(q)
        self._zero_wrench()
        self.settle_soil(settle_s)
        if self.render is not None:
            self.render.update(self.soil.positions()[0])

    # ── 물리 1 step ─────────────────────────────────────────────────────────────
    def _zero_wrench(self):
        nb = len(S.ARM_LINKS)
        self.link_wrench = (np.zeros((nb, 3)), np.zeros((nb, 3)), np.zeros((nb, 3)))   # 힘, 토크, 작용점
        self.wrench = (np.zeros(3), np.zeros(3), np.zeros(3))                           # 버킷 (지표용)

    def _apply_wrench(self):
        force, torque, pos = self.link_wrench
        F = np.zeros((1, self.physics_view.max_links, 3), np.float32)
        T, P = np.zeros_like(F), np.zeros_like(F)
        F[0, self.link_index], T[0, self.link_index], P[0, self.link_index] = force, torque, pos
        try:
            ok = self.physics_view.apply_forces_and_torques_at_position(F, T, P, np.array([0], np.uint32), True)
            if ok is False:
                raise RuntimeError('apply_forces_and_torques_at_position returned False')
        except Exception as exc:
            self.force_error = repr(exc)
            raise

    def step(self, q_target):
        """관절 목표 + 그 속도(목표 차분)를 드라이브에 건다 — 감쇠(I.MPM_DRIVE_DAMPING)가 움직임을 끌지 않게."""
        q_target = np.asarray(q_target, float)
        prev = self.full[self.arm].copy()
        self.full[self.arm] = q_target
        vel = np.zeros_like(self.full)
        vel[self.arm] = (q_target - prev) * I.PHYSICS_HZ
        self.robot.apply_action(self.api['ArticulationAction'](joint_positions=self.full, joint_velocities=vel))
        self._apply_wrench()
        render = (not self.headless) and self.steps % self.render_every == 0
        self.world.step(render=False)
        self._update_base()
        piv, R = self.mpm_pose(q_target, self.q(), links=True)       # [1,5,3]: 링크 전부
        rep = self.soil.step(piv, R)
        measured, _ = self.bucket_pose()
        self.mpm_vs_physx_m = float(np.linalg.norm(measured - piv[0, S.BUCKET_BODY]))
        a = I.MPM_WRENCH_ALPHA
        f0, t0, _ = self.link_wrench
        self.link_wrench = (f0 + a * (rep.body_force[0] - f0), t0 + a * (rep.body_torque[0] - t0), piv[0])
        b = S.BUCKET_BODY
        self.wrench = (self.link_wrench[0][b], self.link_wrench[1][b], piv[0, b])
        if render:
            # 흙을 이번 step 의 MPM 결과로 그린 뒤 화면을 갱신한다(물리는 멈춘 채). 예전처럼 world.step 전에 그리면
            # 흙이 한 step 옛 위치라 선회 중(버킷 5 m/s) 8 cm 어긋나 버킷 옆벽을 뚫고 나와 보였다(11-01).
            if self.render is not None:
                self.render.update(self.soil.positions()[0])
            self.world.render()
        self.last_report = rep
        self.steps += 1
        return rep

    def update_surface(self, pivot=None, R=None):
        if self.surface is None:
            return
        x = self.soil.positions()[0]
        self.surface.update(x, None if pivot is None else S.in_bucket(x, pivot, R))
