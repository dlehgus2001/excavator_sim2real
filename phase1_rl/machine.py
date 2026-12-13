"""
machine.py — 굴착기 몸체 백엔드. 작업 로직(task.py)은 이 인터페이스만 쓴다:

    reset(ids, q, yaw=None)            관절·차체를 놓는다 (속도 0). yaw [m] = 차체 시작 방위 (soil_model grid — 트럭 방위 무작위)
    step(q_target, qd_target, wrench)  물리 1 step (physics_dt). wrench = (힘 [N,3], 그 점 기준 토크 [N,3], 작용점 [N,3]) world
                                       — 버킷 링크에 (작용점 = 버킷 핀). 또는 [N,5,3] 세 개 = real_shape.LINKS 다섯 링크
                                       (soil_grid WorksiteContact 출력, 작용점은 env 원점을 더한 전역 좌표)
    link_poses()                       [N,5,7] 링크 자세 (전역 xyz + 쿼터니언 xyzw, LINKS 순서) — soil_grid 입력
    origins                            [N,3] env 원점 (전역)
    set_load_mass(m)                   담긴 흙 질량 [N] (torch 근사의 전도 판정용; isaaclab 은 힘으로 이미 건다)
    q, qd                              관절 [N,4] (boom, stick, bucket, cab)
    base_p, base_R, base_v             차체(base_link) 자세·속도 world (env 원점 기준)

백엔드 두 개:
  - `isaaclab`  sim_isaac/phase1_isaaclab_backend.py — Isaac Lab PhysX 굴착기(실기 모형 URDF, 궤도로 단단한 pad 위에 선 free base,
                드라이브 강성·감쇠·토크 한계). 명세서의 학습 백엔드.
  - `torch`     아래 TorchMachine — PhysX 없이 관절이 목표를 그대로 따르고(유압 밸브 모델은 task 쪽 공용), 차체는 준정적
                전도·미끄럼 근사. Isaac 없이 돌아 테스트·디버깅·빠른 예비 학습에 쓴다. ⚠️ 동역학 근사라 최종 결과는 isaaclab 로.
"""
from __future__ import annotations

import math

import torch

from excavator_core import interface as I
from .geometry import RealArm, rot_x, rot_y, rot_z

G = 9.81


class MachineBackend:
    num_envs: int
    device: torch.device
    q: torch.Tensor
    qd: torch.Tensor
    base_p: torch.Tensor
    base_R: torch.Tensor
    base_v: torch.Tensor

    origins: torch.Tensor

    def reset(self, ids: torch.Tensor, q: torch.Tensor, yaw: torch.Tensor | None = None):
        raise NotImplementedError

    def link_poses(self) -> torch.Tensor:
        raise NotImplementedError

    load_in_com: bool = False        # True 면 담긴 흙 무게를 백엔드가 질량으로 다룬다 (task 가 힘으로 또 걸지 않는다)
    rigid_floor_in_task: bool = False  # True 면 단단한 바닥(pad·−0.2 m)을 task 가 반력으로 흉내 낸다 (충돌체가 없는 백엔드)

    def step(self, q_target: torch.Tensor, qd_target: torch.Tensor, wrench):
        raise NotImplementedError

    def set_load_mass(self, m: torch.Tensor):
        pass

    def close(self):
        pass


class TorchMachine(MachineBackend):
    """PhysX 없는 근사 몸체.

    관절: q ← 목표 (위치 드라이브가 완벽히 따른다고 본다; 흙에 막히는 효과는 밸브의 압력-유량 정지가 낸다).
    차체: 궤도 접지 사각형(I.REAL_TRACK_*)을 받침 다각형으로, 중력(링크 질량중심 + 담긴 흙) + 버킷 흙 저항의 합력 작용선이
      받침 밖으로 나가면 그 모서리로 들린다(피치·롤, 넘친 모멘트에 비례하는 각속도, 1 차 복귀). 수평 흙 저항이 마찰 μN 을
      넘으면 넘친 만큼 밀린다(점성 근사). 원래 물리(관성·충돌·지면 접촉)는 isaaclab 백엔드가 맡는다.
    """

    load_in_com = True
    rigid_floor_in_task = True

    def __init__(self, num_envs: int, device, dt: float, arm: RealArm, mu: float = I.BASE_PAD_FRICTION,
                 tip_rate: float = 2.0, settle_tau: float = 0.2, slide_c: float = 400.0):
        self.num_envs, self.device, self.dt, self.arm = num_envs, torch.device(device), float(dt), arm
        n = num_envs
        self.q = torch.zeros(n, 4, device=self.device)
        self.qd = torch.zeros(n, 4, device=self.device)
        self.base_p = torch.zeros(n, 3, device=self.device)
        self.base_v = torch.zeros(n, 3, device=self.device)
        self.roll = torch.zeros(n, device=self.device)
        self.pitch = torch.zeros(n, device=self.device)
        self.base_R = torch.eye(3, device=self.device).repeat(n, 1, 1)
        self.load_mass = torch.zeros(n, device=self.device)
        x0 = I.REAL_TRACK_CENTER_X_M
        self.sx = (x0 - I.REAL_TRACK_LENGTH_M / 2, x0 + I.REAL_TRACK_LENGTH_M / 2)
        yw = (I.REAL_TRACK_GAUGE_M + I.REAL_TRACK_SHOE_WIDTH_M) / 2
        self.sy = (-yw, yw)
        self.mu, self.tip_rate, self.settle_tau, self.slide_c = mu, tip_rate, settle_tau, slide_c
        self.yaw = torch.zeros(n, device=self.device)
        self.origins = torch.zeros(n, 3, device=self.device)

    def reset(self, ids, q, yaw=None):
        self.q[ids] = q
        self.qd[ids] = 0.0
        self.base_p[ids] = 0.0
        self.base_v[ids] = 0.0
        self.roll[ids] = 0.0
        self.pitch[ids] = 0.0
        self.yaw[ids] = 0.0 if yaw is None else torch.as_tensor(yaw, dtype=torch.float32, device=self.device)
        self.base_R[ids] = rot_z(self.yaw[ids])
        self.load_mass[ids] = 0.0

    def link_poses(self):
        return self.arm.link_poses(self.arm.fk(self.q, self.base_p, self.base_R))

    def step(self, q_target, qd_target, wrench):
        dt = self.dt
        q_new = q_target.clone()
        self.qd = (q_new - self.q) / dt
        self.q = q_new
        F, T, P = wrench                                           # 힘 · 그 점(P) 기준 토크 · 작용점 (world)
        if F.dim() == 3:                                           # 다섯 링크 렌치 → 버킷 것만 (근사 몸체는 궤도–흙 반력을 안 쓴다)
            F, T, P = F[:, 4], T[:, 4], P[:, 4] - self.origins
        fr = self.arm.fk(self.q, self.base_p, self.base_R)
        com, mass = self.arm.com_world(fr, self.load_mass)
        # 받침 사각형은 하부 좌표 — 차체 yaw 만큼 되돌려 잰다 (yaw 0 이면 world 그대로)
        cy, sy = torch.cos(self.yaw), torch.sin(self.yaw)

        def to_base(v, origin=True):
            if origin:
                v = v - self.base_p * torch.tensor([1.0, 1.0, 0.0], device=self.device)
            return torch.stack([cy * v[:, 0] + sy * v[:, 1], -sy * v[:, 0] + cy * v[:, 1], v[:, 2]], -1)
        F_w = F
        com, P, F, T = to_base(com), to_base(P), to_base(F, False), to_base(T, False)
        Wz = -mass * G
        Fz = Wz + F[:, 2]                                          # 지면에 걸리는 연직 합력 (−: 누름)
        # 합력의 지면 작용점 (CoP): 원점 모멘트 평형. 중력은 com 에, 흙 힘은 P 에 (+ 토크 T).
        Mx = com[:, 1] * Wz + (P[:, 1] * F[:, 2] - P[:, 2] * F[:, 1]) + T[:, 0]
        My = -(com[:, 0] * Wz) - (P[:, 0] * F[:, 2] - P[:, 2] * F[:, 0]) + T[:, 1]
        press = Fz < -1e-6
        safe = torch.where(press, Fz, -torch.ones_like(Fz))
        cop_x = torch.where(press, -My / safe, com[:, 0])
        cop_y = torch.where(press, Mx / safe, com[:, 1])
        ex_f = torch.relu(cop_x - self.sx[1])                         # 앞으로 넘침 (m)
        ex_b = torch.relu(self.sx[0] - cop_x)
        ex_l = torch.relu(cop_y - self.sy[1])
        ex_r = torch.relu(self.sy[0] - cop_y)
        lifted = ~press
        k = self.tip_rate
        dp = k * (ex_f - ex_b) / 0.05                               # 5 cm 넘치면 k rad/s
        dr = k * (ex_r - ex_l) / 0.05
        dp = torch.where(lifted, torch.sign(F[:, 0] + 1e-9) * k, dp)
        relax = dt / self.settle_tau
        self.pitch = torch.where(dp != 0, self.pitch + dp * dt, self.pitch * (1 - relax))
        self.roll = torch.where(dr != 0, self.roll + dr * dt, self.roll * (1 - relax))
        self.pitch = torch.clamp(self.pitch, -1.2, 1.2)
        self.roll = torch.clamp(self.roll, -1.2, 1.2)
        self.base_R = rot_z(self.yaw) @ rot_y(self.pitch) @ rot_x(self.roll)
        # 미끄럼: 수평 흙 저항 > μ N
        Fh = F_w[:, :2]
        fmag = Fh.norm(dim=-1)
        lim = self.mu * torch.relu(-Fz)
        over = torch.relu(fmag - lim)
        v_xy = over[:, None] * Fh / fmag[:, None].clamp(min=1e-9) / self.slide_c
        self.base_v = torch.cat([v_xy, torch.zeros_like(v_xy[:, :1])], -1)
        self.base_p = self.base_p + self.base_v * dt

    def set_load_mass(self, m: torch.Tensor):
        self.load_mass = m


def make_backend(cfg, arm: RealArm, app=None) -> MachineBackend:
    if cfg.sim.backend == "torch":
        return TorchMachine(cfg.sim.num_envs, cfg.sim.device, cfg.sim.physics_dt, arm)
    if cfg.sim.backend == "isaaclab":
        from sim_isaac.phase1_isaaclab_backend import IsaacLabMachine
        return IsaacLabMachine(cfg, arm, app)
    raise ValueError(f"unknown backend {cfg.sim.backend!r} (torch | isaaclab)")
