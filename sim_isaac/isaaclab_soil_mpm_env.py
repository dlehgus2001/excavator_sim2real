"""Isaac Lab 병렬 env: N 대의 굴착기(base 고정) + env 마다 독립된 GPU MPM 흙 더미.

DirectRLEnv 한 물리 step (decimation 안의 각 step) 마다 `_apply_action` 에서:
  1. 지난 물리 step 의 관절 목표·실측으로 MPM 버킷 자세 = FK(목표 + 저역통과(실측 − 목표)) 를 만들어
     MPM 을 그 자세까지 진행 → 흙 반력 (I.MPM_DEFLECTION_TAU_S: 실측 자세를 그대로 쓰면 GPU PhysX 에서
     부가질량 불안정으로 붐이 튄다)
  2. 반력을 완화(I.MPM_WRENCH_ALPHA)해 permanent_wrench_composer 로 링크마다 건다 (흙은 굴착기 전체와
     부딪힌다: 버킷 콜라이더 여섯 장 + 차체·cab·붐·스틱의 보이는 메시 껍질)
  3. 관절 목표를 쓴다
Isaac Sim 단일 env (`soil_mpm_scene.SoilMPMScene`)와 같은 결합 순서·지연(1 물리 step)이다.

행동 (cfg.action_mode):
  'rate'      a ∈ [−1,1]⁴ × I.BB_RATE_MAX → 관절 목표 적분 (학습용, stick 상한 I.SOIL_TASK_JLIM_HI)
  'position'  a ∈ [−1,1]⁴ → URDF 한계 안 절대 관절 목표 (스크립트 검증용)
관측 (19): q 4, qd 4, 버킷 tip 위치 3 (env 프레임), 버킷 반력 6 (kN, kN·m), 버킷 흙 m³, 드롭존 흙 m³.
  버킷·드롭존 흙 양은 시뮬레이터 정답(특권 관측)이다 — 실기 정책엔 LiDAR 로 바꿔야 한다.
보상: 드롭존 흙 증가량(m³) × 10 + 버킷 흙 증가량 × 1 (최소 골격 — 연구별로 바꾼다).
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'sim_isaac'))
from excavator_core import interface as I, kinematics as K, soil_mpm as S  # noqa: E402
from sim_isaac._bootstrap import (USD_PATH, align_base_z, apply_machine_mass, pin_base_to_world,  # noqa: E402
                                 set_arm_drive_gains)

OBS_DIM = 19


@configclass
class SoilMPMEnvCfg(DirectRLEnvCfg):
    decimation = I.ACTION_REPEAT
    episode_length_s = 40.0
    observation_space = OBS_DIM
    action_space = 4
    state_space = 0
    action_mode = 'rate'
    apply_wrench = True       # False: 흙 → 팔 반력 끔 (진단용, 흙은 여전히 버킷에 밀린다)
    deflection_tau_s = I.MPM_DEFLECTION_TAU_S
    mpm_device = 'cuda:0'     # MPM 은 PhysX 장치(sim.device)와 따로 GPU 에서 돈다
    seed = 0
    settle_s = 1.0
    wait_for_textures = False
    ui_window_class_type = None
    # 외력은 TGS 첫 반복에만: Isaac Sim World 기본값과 같게 한다. Lab 기본(매 반복 True)에선 같은 흙 반력에
    # 팔이 더 크게 출렁여 결합이 불안정했다(2026-11-01, 두 씬의 physxScene 속성 대조로 찾은 유일한 동역학 차이).
    sim = sim_utils.SimulationCfg(dt=1 / I.PHYSICS_HZ, render_interval=I.ACTION_REPEAT, device='cuda:0',
                                  physics=PhysxCfg(enable_external_forces_every_iteration=False))
    # MPM 도메인이 env 원점 기준 x∈[0,8], y∈[−6.5,6.5] → 간격 20 m 면 env 끼리 안 겹친다
    scene = InteractiveSceneCfg(num_envs=4, env_spacing=20., replicate_physics=False, clone_in_fabric=False)


class SoilMPMEnv(DirectRLEnv):
    cfg: SoilMPMEnvCfg

    def __init__(self, cfg: SoilMPMEnvCfg, render_mode=None, max_wall_s=float('inf'), **kw):
        self.deadline = time.monotonic() + max_wall_s
        super().__init__(cfg, render_mode, **kw)
        if self._physics_handles_decimation:
            raise RuntimeError('MPM coupling needs one _apply_action per physics step')
        self.arm, _ = self.robot.find_joints([n + '_joint' for n in I.JOINT_NAMES], preserve_order=True)
        self.bucket_id = self.robot.find_bodies('bucket')[0][0]
        self.link_ids = [self.robot.find_bodies(n)[0][0] for n in S.ARM_LINKS]   # 흙 반력을 거는 링크 전부
        self.geom = K.GEOM_V1
        dev = self.device
        # 'position' 은 [−1,1] 을 관절 범위에 편다 → cab 은 한 바퀴 대표 범위(±π). 'rate' 는 한계로만 쓴다(cab 연속 회전).
        position = cfg.action_mode == 'position'
        self.lo = torch.tensor(I.JLIM_LO_NOMINAL if position else I.JLIM_LO, device=dev, dtype=torch.float32)
        self.hi = torch.tensor(I.JLIM_HI_NOMINAL if position else I.SOIL_TASK_JLIM_HI,
                               device=dev, dtype=torch.float32)
        self.rates = torch.tensor(I.BB_RATE_MAX, device=dev, dtype=torch.float32)
        _, Q = S.dig_cycle_plan()
        self.start_q = torch.tensor(Q[0], device=dev, dtype=torch.float32)
        self.target = self.start_q.repeat(self.num_envs, 1)
        self.actions = torch.zeros((self.num_envs, 4), device=dev)
        self.origins = self.scene.env_origins.detach().cpu().numpy().astype(np.float64)
        self.link_f = np.zeros((self.num_envs, len(S.ARM_LINKS), 3))      # 링크별 완화된 흙 반력
        self.link_t = np.zeros((self.num_envs, len(S.ARM_LINKS), 3))
        self.wrench_f = self.link_f[:, S.BUCKET_BODY]                       # 관측용 버킷 반력 (view)
        self.wrench_t = self.link_t[:, S.BUCKET_BODY]
        self.bucket_m3 = np.zeros(self.num_envs)
        self.drop_m3 = np.zeros(self.num_envs)
        self.prev_bucket = np.zeros(self.num_envs)
        self.prev_drop = np.zeros(self.num_envs)
        self.mpm_wall_s = 0.
        self.mpm_steps = 0
        self.reset_count = np.zeros(self.num_envs, int)
        self.mpm_pose = S.MPMBucketPose(self.num_envs, self.geom, tau=cfg.deflection_tau_s)
        self.mpm_vs_physx_m = np.zeros(self.num_envs)
        # MPM 시작 자세 + 자중 정착 (팔 정지)
        piv, R = S.link_poses_fk(Q[0], self.geom)
        self.soil.set_bucket(np.tile(piv, (self.num_envs, 1, 1)), np.tile(R, (self.num_envs, 1, 1, 1)))
        self.soil.settle(cfg.settle_s)

    # ── 씬 ──────────────────────────────────────────────────────────────────────
    def _setup_scene(self):
        import soil_mpm  # noqa: F401  (ASCII temp → Warp)
        from pxr import Gf, UsdGeom
        from soil_mpm import MPMSoil
        stage = self.sim.stage
        origins = self.scene.env_origins.detach().cpu().numpy()
        self.paths = self.scene.env_prim_paths
        for i, path in enumerate(self.paths):          # 독립 참조: 복제된 고정 joint 프레임을 피한다
            env = UsdGeom.Xform.Define(stage, path)
            env.ClearXformOpOrder()
            env.AddTranslateOp().Set(Gf.Vec3d(*map(float, origins[i])))
            robot = stage.DefinePrim(path + '/excavator', 'Xform')
            robot.GetReferences().AddReference(str(USD_PATH))
            align_base_z(stage, path + '/excavator', path + '/excavator/base_link', I.BASE_Z_V1, verbose=False)
            apply_machine_mass(stage, path + '/excavator', verbose=i == 0)
            pin_base_to_world(stage, path + '/excavator/base_link', verbose=False)
            self._drop_zone(stage, path + '/DropZone')
        set_arm_drive_gains(stage, I.DRIVE_STIFFNESS, I.MPM_DRIVE_DAMPING, I.arm_max_torque(), I.arm_max_velocity(),
                            verbose=False)
        self.robot = Articulation(ArticulationCfg(
            prim_path='/World/envs/env_.*/excavator', spawn=None,
            actuators={'original': ImplicitActuatorCfg(joint_names_expr=['.*'], stiffness=None, damping=None)}))
        self.scene.articulations['excavator'] = self.robot
        size = float(max(200., 2. * (np.abs(origins[:, :2]).max() + 20.)))
        ground = sim_utils.GroundPlaneCfg(size=(size, size))
        ground.func('/World/ground', ground)
        light = sim_utils.DomeLightCfg(intensity=2000.)
        light.func('/World/light', light)
        self.scene.filter_collisions(global_prim_paths=['/World/ground'])
        piles = [S.sample_cone(I.PILE_NOMINAL[:2], seed=self.cfg.seed + i) for i in range(self.num_envs)]
        self.pvol = piles[0][1]
        # 흙 경계 = 굴착기 전체 (soil_mpm_scene 과 같다): 버킷 콜라이더 여섯 장 + 나머지 링크의 보이는 메시 껍질
        from soil_mpm_scene import read_link_meshes
        self.soil = MPMSoil(np.stack([p for p, _ in piles]), self.pvol, device=self.cfg.mpm_device,
                            panel_body=S.BUCKET_BODY, meshes=read_link_meshes(stage, self.paths[0] + '/excavator'),
                            num_bodies=len(S.ARM_LINKS), primary_body=S.BUCKET_BODY)
        self.points = None
        if self.sim.has_gui:                              # env 0 의 흙만 그린다 (env 프레임 = 로컬)
            from pxr import Vt
            self.points = UsdGeom.Points.Define(stage, self.paths[0] + '/SoilMPM')
            self.points.CreateWidthsAttr(Vt.FloatArray([S.particle_spacing() * 1.3] * self.soil.N))
            self.points.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            self.points.CreateDisplayColorAttr([Gf.Vec3f(.42, .30, .18)])

    @staticmethod
    def _drop_zone(stage, path, n_seg=24):
        """드롭존 표시(바닥 패드 + 울타리 링, 렌더 전용). 흙에게 울타리는 MPM 링 경계다."""
        from pxr import Gf, UsdGeom
        pad = UsdGeom.Cylinder.Define(stage, path + '/pad')
        pad.CreateRadiusAttr(1.5)
        pad.CreateHeightAttr(.04)
        pad.CreateAxisAttr('Z')
        pad.CreateDisplayColorAttr([Gf.Vec3f(.15, .75, .35)])
        UsdGeom.Xformable(pad).AddTranslateOp().Set(Gf.Vec3d(*map(float, I.DROP_NOMINAL[:2]), .02))
        ring = UsdGeom.Cylinder.Define(stage, path + '/ring')
        ring.CreateRadiusAttr(1.5 + I.MPM_DROP_WALL_T_M / 2)
        ring.CreateHeightAttr(float(I.BB_BOX_WALL_TOP))
        ring.CreateAxisAttr('Z')
        ring.CreateDisplayColorAttr([Gf.Vec3f(.20, .45, .28)])
        ring.CreateDisplayOpacityAttr([.35])
        UsdGeom.Xformable(ring).AddTranslateOp().Set(Gf.Vec3d(*map(float, I.DROP_NOMINAL[:2]),
                                                              float(I.BB_BOX_WALL_TOP) / 2))

    # ── 버킷 자세·MPM ───────────────────────────────────────────────────────────
    def bucket_pose_env(self):
        """env 프레임 버킷 링크 자세 (pivot [N,3], R [N,3,3]) — PhysX 실제값."""
        pose = self.robot.data.body_link_pose_w.torch[:, self.bucket_id].detach().cpu().numpy().astype(np.float64)
        R = np.stack([S.quat_xyzw_to_matrix(q) for q in pose[:, 3:7]])
        return pose[:, :3] - self.origins, R

    def _mpm_step(self):
        t = time.perf_counter()
        q_meas = self.robot.data.joint_pos.torch[:, self.arm].detach().cpu().numpy()
        pivot, R = self.mpm_pose(self.target.detach().cpu().numpy(), q_meas, links=True)   # [N,5,3]
        rep = self.soil.step(pivot, R)
        self.mpm_vs_physx_m = np.linalg.norm(self.bucket_pose_env()[0] - pivot[:, S.BUCKET_BODY], axis=1)
        a = I.MPM_WRENCH_ALPHA
        self.link_f += a * (rep.body_force - self.link_f)
        self.link_t += a * (rep.body_torque - self.link_t)
        dev = self.device
        composer = self.robot.permanent_wrench_composer
        composer.reset()
        if self.cfg.apply_wrench:
            composer.add_forces_and_torques_index(
                torch.tensor(self.link_f, device=dev, dtype=torch.float32),
                torch.tensor(self.link_t, device=dev, dtype=torch.float32),
                positions=torch.tensor(pivot + self.origins[:, None], device=dev, dtype=torch.float32),
                body_ids=self.link_ids, is_global=True)
        self.mpm_wall_s += time.perf_counter() - t
        self.mpm_steps += 1
        self.last_report = rep

    def soil_metrics(self):
        """버킷 안·드롭존 안 흙 부피 [N] (m³) — 시뮬레이터 정답."""
        x = self.soil.positions()
        pivot, R = self.bucket_pose_env()
        for i in range(self.num_envs):
            inb = S.in_bucket(x[i], pivot[i], R[i])
            self.bucket_m3[i] = inb.sum() * self.pvol
            self.drop_m3[i] = (S.in_drop_zone(x[i]) & ~inb).sum() * self.pvol
        return self.bucket_m3, self.drop_m3

    # ── DirectRLEnv 훅 ──────────────────────────────────────────────────────────
    def _pre_physics_step(self, actions):
        if time.monotonic() > self.deadline:
            raise TimeoutError('bounded runtime expired')
        if actions.shape != (self.num_envs, 4) or not torch.isfinite(actions).all():
            raise ValueError('expected finite [num_envs, 4] actions')
        self.actions = actions.clamp(-1, 1).clone()
        if self.cfg.action_mode == 'position':     # 제어 구간 안에서 직선 보간 (10 Hz 계단 목표는 팔을 튕긴다)
            self.goal_from = self.target.clone()
            self.goal = self.lo + (self.actions + 1) / 2 * (self.hi - self.lo)
            self.sub = 0

    def _apply_action(self):
        self._mpm_step()
        prev = self.target.clone()
        if self.cfg.action_mode == 'position':
            self.sub += 1
            self.target = self.goal_from + min(1., self.sub / self.cfg.decimation) * (self.goal - self.goal_from)
        else:
            q = self.robot.data.joint_pos.torch[:, self.arm]
            self.target = (self.target + self.actions * self.rates / I.PHYSICS_HZ).clamp(self.lo, self.hi)
            self.target = torch.maximum(torch.minimum(self.target, q + I.BB_TGT_LEAD), q - I.BB_TGT_LEAD)
        self.robot.set_joint_position_target(self.target, joint_ids=self.arm)
        # 목표 속도도 같이: 감쇠(I.MPM_DRIVE_DAMPING)가 움직임을 끌지 않게 (soil_mpm_scene.step 과 같다)
        self.robot.set_joint_velocity_target((self.target - prev) * I.PHYSICS_HZ, joint_ids=self.arm)
        if self.points is not None and self._sim_step_counter % self.cfg.sim.render_interval == 0:
            from pxr import Vt
            self.points.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(self.soil.positions()[0].astype(np.float32)))

    def _get_observations(self):
        bucket, drop = self.soil_metrics()
        q = self.robot.data.joint_pos.torch[:, self.arm]
        qd = self.robot.data.joint_vel.torch[:, self.arm]
        tip = np.stack([K.forward(qq, self.geom)[0] for qq in q.detach().cpu().numpy()])
        extra = np.c_[tip, self.wrench_f / 1e3, self.wrench_t / 1e3, bucket, drop]
        obs = torch.cat([q, qd, torch.tensor(extra, device=self.device, dtype=torch.float32)], dim=1)
        return {'policy': obs}

    def _get_rewards(self):
        bucket, drop = self.soil_metrics()
        r = 10. * (drop - self.prev_drop) + 1. * (bucket - self.prev_bucket)
        self.prev_bucket, self.prev_drop = bucket.copy(), drop.copy()
        return torch.tensor(r, device=self.device, dtype=torch.float32)

    def _get_dones(self):
        x = self.soil.positions()
        bad = torch.tensor(~np.isfinite(x).all(axis=(1, 2)), device=self.device)
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        return bad, timeout

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        ids = env_ids.long()
        idx = ids.detach().cpu().numpy()
        self.reset_count[idx] += 1
        piles = [S.sample_cone(I.PILE_NOMINAL[:2], seed=self.cfg.seed + 1000 * int(self.reset_count[i]) + int(i))[0]
                 for i in idx]
        self.soil.reset_envs(idx, np.stack(piles))
        full = self.robot.data.default_joint_pos.torch[ids].clone()
        full[:, self.arm] = self.start_q
        self.robot.write_joint_position_to_sim_index(position=full, env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(full), env_ids=ids)
        self.target[ids] = self.start_q
        self.robot.set_joint_position_target(self.target[ids], joint_ids=self.arm, env_ids=ids)
        self.robot.set_joint_velocity_target(torch.zeros_like(self.target[ids]), joint_ids=self.arm, env_ids=ids)
        self.mpm_pose.reset(idx)
        if self.soil._pose is not None:
            piv, R = S.link_poses_fk(self.start_q.cpu().numpy(), self.geom)
            self.soil.set_bucket_envs(idx, np.tile(piv, (len(idx), 1, 1)), np.tile(R, (len(idx), 1, 1, 1)))
        self.link_f[idx] = 0
        self.link_t[idx] = 0
        self.prev_bucket[idx] = 0
        self.prev_drop[idx] = 0
