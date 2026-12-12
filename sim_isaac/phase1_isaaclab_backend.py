"""
phase1_isaaclab_backend.py — 1차 연구 RL 의 Isaac Lab PhysX 몸체 백엔드 (`phase1_rl.machine.MachineBackend`).

실기 모형 URDF(assets/urdf_real/excavator_real.urdf)를 Isaac URDF importer 로 USD 로 바꿔(영문 임시 폴더) N 대 복제한다.
  - free base: 궤도가 env 마다 보이지 않는 단단한 pad 상자(I.REAL_SITE_GROUND pad, 윗면 z 0, μ 0.8) 위에 선다.
    지면 평면은 z = −depth(−0.20 m, 파낼 수 없는 바닥) — 높이맵 흙은 충돌체가 없고 버킷에 힘으로만 작용한다
    (teleop_real --site 와 같다: "흙은 버킷에만 힘을 준다").
  - 관절 = 위치 드라이브 (강성 I.REAL_DRIVE_STIFFNESS · 감쇠 I.REAL_DRIVE_DAMPING · 토크 I.REAL_JOINT_MAX_TORQUE ·
    속도 I.REAL_JOINT_MAX_VELOCITY), 목표는 task 의 유압 밸브 모델이 낸다. cab 은 ±10 바퀴 유한 한계.
  - 흙 힘 = 버킷 링크에 permanent_wrench_composer (world, 작용점 = 버킷 핀), 담긴 흙 무게 포함.
  - 덤프 상자는 콜라이더 없음 (env 마다 방위가 바뀐다) — 쏟은 흙만 상자 발자국으로 센다.
  - PhysxCfg(enable_external_forces_every_iteration=False): Lab 기본 True 에선 흙 반력에 팔이 튀었다 (CLAUDE.md MPM 결합).

SimulationApp(AppLauncher) 은 호출하는 쪽(learning/train_phase1.py)이 먼저 띄운다. TEMP 는 영문 경로여야 한다
(_bootstrap.use_ascii_tempdir — 사용자 이름이 한글이면 importer 가 실패).
"""
from __future__ import annotations

import math
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from excavator_core import interface as I  # noqa: E402
from phase1_rl.geometry import quat_wxyz_to_matrix  # noqa: E402
from phase1_rl.machine import MachineBackend  # noqa: E402

URDF = ROOT / "assets" / "urdf_real" / "excavator_real.urdf"
JOINTS = [n + "_joint" for n in I.JOINT_NAMES]                      # boom, stick, bucket, cab


def prepare_ascii_env(tmp) -> pathlib.Path:
    """**AppLauncher 전에.** TEMP(URDF importer)와 Warp 커널 캐시(Isaac Lab 이 쓴다)를 영문 경로로. 사용자 이름이 한글이면
    둘 다 실패한다 ('No mapping for the Unicode character', Warp 'Failed to open file …ptx')."""
    import os
    from _bootstrap import use_ascii_tempdir
    tmp = use_ascii_tempdir(tmp)
    os.environ["WARP_CACHE_PATH"] = str(tmp / "warp")
    try:
        import warp
        warp.config.kernel_cache_dir = str(tmp / "warp")
    except ImportError:
        pass
    return tmp


def limit_cab_joint(urdf_path) -> None:
    """복사본 URDF 의 선회 관절 `continuous` → `revolute` ±I.CAB_TURNS 바퀴 (그 파일만 고친다 — 원본은 Jetson·ROS·teleop 공용).

    12-10 실측: continuous 그대로면 PhysX 가 한계 없는 eREVOLUTE 로 만들어 ① 위치를 ±360° 에서 되감고 ② 구동 목표는
    [−2π, 2π] 만 받으며(CPU 에선 setDriveTarget 오류, GPU 에선 조용히) ③ 나중에 한계를 쓰려 해도 'not initially
    configured with limits' 로 거절된다. 밸브 목표는 누적각이라 360° 를 넘는 순간 목표–실측 차가 평균 635° 로 벌어져
    상부가 한 바퀴 넘게 돌았다(hrl 120 s, 320 env 중 40). 2π 보다 넓은 유한 한계면 감지 않는다 (CLAUDE.md 11-10 cab)."""
    import xml.etree.ElementTree as ET
    tree = ET.parse(urdf_path)
    lim = 2.0 * math.pi * I.CAB_TURNS
    found = False
    for j in tree.getroot().iter("joint"):
        if j.get("name") != "cab_joint":
            continue
        found = True
        j.set("type", "revolute")
        el = j.find("limit")
        if el is None:
            el = ET.SubElement(j, "limit")
        el.set("lower", f"{-lim:.6f}")
        el.set("upper", f"{lim:.6f}")
    if not found:
        raise SystemExit(f"cab_joint 가 없다: {urdf_path}")
    tree.write(urdf_path, encoding="utf-8", xml_declaration=True)


def convert_urdf(tmp: pathlib.Path) -> str:
    """URDF → USD (free base, 볼록 분해 충돌, 자기 충돌 — teleop_real 과 같은 설정). 반환: USD 경로.
    선회 관절은 복사본에서 ±I.CAB_TURNS 바퀴 revolute 로 (`limit_cab_joint`)."""
    import shutil

    import omni.kit.app
    tmp = pathlib.Path(tmp)
    if not str(tmp).isascii():
        raise SystemExit(f"영문 경로여야 한다: {tmp}")
    src = tmp / "src" / "excavator_real"
    if src.exists():
        shutil.rmtree(src)
    shutil.copytree(URDF.parent, src)
    limit_cab_joint(src / URDF.name)
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    c = URDFImporterConfig()
    c.urdf_path, c.usd_path, c.fix_base = str(src / URDF.name), str(tmp / "usd" / "excavator_real"), False
    c.collision_type = "Convex Decomposition"
    c.allow_self_collision = True
    return str(URDFImporter(c).import_urdf())


class IsaacLabMachine(MachineBackend):
    load_in_com = False
    rigid_floor_in_task = False

    def __init__(self, cfg, arm, app=None, tmp_dir=None, env_spacing: float = 3.0):
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg, AssetBaseCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.utils import configclass
        from isaaclab_physx.physics import PhysxCfg

        self.cfg, self.arm = cfg, arm
        self.num_envs = cfg.sim.num_envs
        self.device = torch.device(cfg.sim.device)
        self.dt = cfg.sim.physics_dt
        import tempfile
        import os
        tmp = pathlib.Path(tmp_dir or tempfile.gettempdir()) / f"phase1_urdf_{os.getpid()}"   # 동시 실행(학습+평가) 충돌 방지
        usd = convert_urdf(tmp)
        g = I.REAL_SITE_GROUND
        pad_len = g["pad_x"][1] - g["pad_x"][0]
        pad_cx = (g["pad_x"][0] + g["pad_x"][1]) / 2
        pad_t = 0.05
        mu = float(I.BASE_PAD_FRICTION)
        stiff = {j: float(I.REAL_DRIVE_STIFFNESS) for j in JOINTS}
        damp = {j: float(I.REAL_DRIVE_DAMPING) for j in JOINTS}
        effort = {j: float(I.REAL_JOINT_MAX_TORQUE[n]) for j, n in zip(JOINTS, I.JOINT_NAMES)}
        vel = {j: float(I.REAL_JOINT_MAX_VELOCITY[n]) for j, n in zip(JOINTS, I.JOINT_NAMES)}
        mat = sim_utils.RigidBodyMaterialCfg(static_friction=mu, dynamic_friction=mu, restitution=0.0,
                                             friction_combine_mode="max", restitution_combine_mode="min")

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg(physics_material=mat),
                                  init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -float(g["depth"]))))
            light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
            pad = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/Pad",
                spawn=sim_utils.CuboidCfg(size=(pad_len, 2 * g["pad_half_width"], pad_t),
                                          collision_props=sim_utils.CollisionPropertiesCfg(), physics_material=mat,
                                          visible=False),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(pad_cx, 0.0, -pad_t / 2)))
            robot = ArticulationCfg(
                prim_path="{ENV_REGEX_NS}/Robot",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=usd, variants={"Physics": "physx"},
                    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                        enabled_self_collisions=True, solver_position_iteration_count=8,
                        solver_velocity_iteration_count=1)),
                init_state=ArticulationCfg.InitialStateCfg(          # 한계 안 기본 자세 (실기 암 한계는 0 을 안 품는다)
                    pos=(0.0, 0.0, 0.003),
                    joint_pos={"boom_joint": -0.6, "stick_joint": 1.5, "bucket_joint": 0.5, "cab_joint": 0.0}),
                actuators={"arm": ImplicitActuatorCfg(joint_names_expr=JOINTS, stiffness=stiff, damping=damp,
                                                      effort_limit_sim=effort, velocity_limit_sim=vel)})

        sim_cfg = sim_utils.SimulationCfg(dt=self.dt, device=str(self.device),
                                          physics=PhysxCfg(enable_external_forces_every_iteration=False))
        self.sim = sim_utils.SimulationContext(sim_cfg)
        self.scene = InteractiveScene(SceneCfg(num_envs=self.num_envs, env_spacing=env_spacing))
        self.sim.reset()
        self.robot = self.scene["robot"]
        self.jid, _ = self.robot.find_joints(JOINTS, preserve_order=True)
        self.bucket_body = self.robot.find_bodies("bucket")[0][0]
        self.origins = self.scene.env_origins.clone()
        n = self.num_envs
        cab_lim = 2 * math.pi * I.CAB_TURNS
        lim = torch.tensor([[I.REAL_JOINT_LIMITS[nm][0], I.REAL_JOINT_LIMITS[nm][1]] for nm in I.JOINT_NAMES],
                           device=self.device, dtype=torch.float32)
        lim[3] = torch.tensor([-cab_lim, cab_lim], device=self.device)
        self.robot.write_joint_position_limit_to_sim_index(limits=lim.expand(n, 4, 2).clone(), joint_ids=self.jid)
        self.q = torch.zeros(n, 4, device=self.device)
        self.qd = torch.zeros(n, 4, device=self.device)
        self.base_p = torch.zeros(n, 3, device=self.device)
        self.base_R = torch.eye(3, device=self.device).repeat(n, 1, 1)
        self.base_v = torch.zeros(n, 3, device=self.device)
        self._read()

    def _read(self):
        d = self.robot.data
        self.q = d.joint_pos.torch[:, self.jid].clone()
        self.qd = d.joint_vel.torch[:, self.jid].clone()
        pose = d.root_link_pose_w.torch
        self.base_p = pose[:, :3] - self.origins
        qxyzw = pose[:, 3:7]
        self.base_R = quat_wxyz_to_matrix(torch.cat([qxyzw[:, 3:4], qxyzw[:, :3]], -1))     # Lab 쿼터니언 = (x, y, z, w)
        self.base_v = d.root_link_vel_w.torch[:, :3].clone()

    def reset(self, ids, q):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        m = len(ids)
        pose = torch.zeros(m, 7, device=self.device)
        pose[:, :3] = self.origins[ids]
        pose[:, 2] += 0.003
        pose[:, 6] = 1.0                                                     # (x, y, z, w)
        self.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(m, 6, device=self.device), env_ids=ids)
        self.robot.write_joint_position_to_sim_index(position=q, joint_ids=self.jid, env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), joint_ids=self.jid, env_ids=ids)
        self.robot.set_joint_position_target_index(target=q, joint_ids=self.jid, env_ids=ids)
        self.robot.set_joint_velocity_target_index(target=torch.zeros_like(q), joint_ids=self.jid, env_ids=ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(0.0)
        self._read()

    def step(self, q_target, qd_target, wrench):
        F, T, P = wrench
        comp = self.robot.permanent_wrench_composer
        comp.reset()
        comp.add_forces_and_torques_index(F[:, None, :], T[:, None, :], positions=(P + self.origins)[:, None, :],
                                          body_ids=[self.bucket_body], is_global=True)
        self.robot.set_joint_position_target_index(target=q_target, joint_ids=self.jid)
        self.robot.set_joint_velocity_target_index(target=qd_target, joint_ids=self.jid)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(self.dt)
        self._read()

    def close(self):
        pass
