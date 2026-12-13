"""
geometry.py — 실기 모형(1:14.5) 팔 기구학을 env 여러 개에 한 번에 (torch).

기준은 `excavator_core.kinematics.forward(q, geom_real())` 와 같은 체인이다 (테스트가 1e-6 m 로 대조):
  base_link --cab(z)--> cab --boom(y)--> boom --stick(y)--> stick --bucket(y)--> bucket --> tip
  base_link = 선회축이 지면과 만나는 점. 관절 순서 q = [boom, stick, bucket, cab] (I.JOINT_NAMES).
버킷 링크 좌표: x = 날끝 쪽, z = 등 쪽. 버킷 옆모습 다각형은 core `soil_height.bucket_polygon()`.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from excavator_core import interface as I
from excavator_core import soil_height as SH

BOOM, STICK, BUCKET, CAB = 0, 1, 2, 3
# 명세서 행동 순서 [Swing, Boom, Arm, Bucket] ↔ 내부 관절 순서 [boom, stick, bucket, cab]
SPEC_TO_JOINT = (CAB, BOOM, STICK, BUCKET)

# [URDF] assets/urdf_real/excavator_real.urdf 의 링크 질량(kg)·질량중심(링크 좌표) — torch 근사 백엔드의 전도 판정용
LINK_MASS = {k: float(v) for k, v in I.REAL_MASS_KG.items()}
LINK_COM = {"base_link": (0.0303822, 0.0, 0.0538624), "cab": (-0.101205, 0.00483572, 0.155858),
            "boom": (0.234242, 0.0, 0.0467186), "stick": (0.0832928, 0.0, 0.0136616),
            "bucket": (0.0548175, 0.0, 0.0602281)}


def rot_z(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def rot_y(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([c, z, s], -1), torch.stack([z, o, z], -1), torch.stack([-s, z, c], -1)], -2)


def rot_x(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([o, z, z], -1), torch.stack([z, c, -s], -1), torch.stack([z, s, c], -1)], -2)


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def quat_wxyz_to_matrix(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def matrix_to_quat_xyzw(R: torch.Tensor) -> torch.Tensor:
    """회전 행렬 [...,3,3] → 단위 쿼터니언 (x, y, z, w) [...,4] (soil_grid·Isaac Lab 순서). 가지는 대각합 최대 쪽."""
    m = R
    t0 = 1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    t1 = 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2]
    t2 = 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2]
    t3 = 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]
    cand = torch.stack([
        torch.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1], t0], -1),
        torch.stack([t1, m[..., 0, 1] + m[..., 1, 0], m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] - m[..., 1, 2]], -1),
        torch.stack([m[..., 0, 1] + m[..., 1, 0], t2, m[..., 1, 2] + m[..., 2, 1], m[..., 0, 2] - m[..., 2, 0]], -1),
        torch.stack([m[..., 0, 2] + m[..., 2, 0], m[..., 1, 2] + m[..., 2, 1], t3, m[..., 1, 0] - m[..., 0, 1]], -1)], -2)
    k = torch.stack([t0, t1, t2, t3], -1).argmax(-1)
    q = torch.gather(cand, -2, k[..., None, None].expand(*k.shape, 1, 4)).squeeze(-2)
    return q / q.norm(dim=-1, keepdim=True)


def roll_pitch(R: torch.Tensor):
    """base 회전 → (roll, pitch) rad (Rz·Ry·Rx 분해, 작은 각에서 차체 들림·기울음)."""
    pitch = torch.asin(torch.clamp(-R[..., 2, 0], -1.0, 1.0))
    roll = torch.atan2(R[..., 2, 1], R[..., 2, 2])
    return roll, pitch


class RealArm:
    """실기 모형 팔 FK (env 배치). 상수는 interface.REAL_P_*."""

    def __init__(self, device):
        self.device = torch.device(device)
        t = lambda v: torch.as_tensor(np.asarray(v, float), dtype=torch.float32, device=self.device)  # noqa: E731
        self.p_cab, self.p_boom = t(I.REAL_P_CAB), t(I.REAL_P_BOOM)
        self.p_stick, self.p_bucket, self.p_tip = t(I.REAL_P_STICK), t(I.REAL_P_BUCKET), t(I.REAL_P_TIP)
        lim = np.array([I.REAL_JOINT_LIMITS[n] for n in I.JOINT_NAMES], float)
        self.lo, self.hi = t(lim[:, 0]), t(lim[:, 1])
        self.v_max = t([I.REAL_JOINT_MAX_VELOCITY[n] for n in I.JOINT_NAMES])
        self.tau_max = t([I.REAL_JOINT_MAX_TORQUE[n] for n in I.JOINT_NAMES])
        self.com = {k: t(v) for k, v in LINK_COM.items()}
        self.mass = dict(LINK_MASS)
        self.total_mass = float(sum(LINK_MASS.values()))
        # 버킷 옆모습 (x, z) — 깎기·덮기
        self.bucket = SH.BucketGeom.real()
        self.poly = t(self.bucket.poly)                           # [K,2]
        self.blade_dir = t(self.bucket.blade_dir)
        self.mouth_normal = t(self.bucket.mouth_normal)
        self.lip = t(self.bucket.lip)                             # [2,2]
        self.load_center = t(self.bucket.load_center)
        self.width = float(self.bucket.width)

    def fk(self, q: torch.Tensor, base_p: torch.Tensor | None = None, base_R: torch.Tensor | None = None) -> dict:
        """q [N,4] → 링크 자세 world. 반환 dict: R_cab, cab(p), boom_pin, R_boom, stick_pin, R_stick, bucket_pin,
        R_bucket, tip — 모두 [N,3] / [N,3,3]."""
        n = q.shape[0]
        if base_p is None:
            base_p = torch.zeros(n, 3, device=q.device)
        if base_R is None:
            base_R = torch.eye(3, device=q.device).expand(n, 3, 3)
        Rc = base_R @ rot_z(q[:, CAB])
        p0 = base_p + base_R @ self.p_cab
        p1 = p0 + Rc @ self.p_boom
        Rb = Rc @ rot_y(q[:, BOOM])
        p2 = p1 + Rb @ self.p_stick
        Rs = Rb @ rot_y(q[:, STICK])
        p3 = p2 + Rs @ self.p_bucket
        Rk = Rs @ rot_y(q[:, BUCKET])
        tip = p3 + Rk @ self.p_tip
        return dict(base_p=base_p, base_R=base_R, R_cab=Rc, cab=p0, boom_pin=p1, R_boom=Rb, stick_pin=p2,
                    R_stick=Rs, bucket_pin=p3, R_bucket=Rk, tip=tip)

    def tip(self, q, base_p=None, base_R=None) -> torch.Tensor:
        return self.fk(q, base_p, base_R)["tip"]

    def bucket_to_world(self, fr: dict, xz: torch.Tensor) -> torch.Tensor:
        """버킷 링크 (x, z) 점 [K,2] 또는 [N,K,2] → world [N,K,3]."""
        R, p = fr["R_bucket"], fr["bucket_pin"]
        if xz.dim() == 2:
            xz = xz.unsqueeze(0).expand(R.shape[0], -1, -1)
        return p[:, None, :] + xz[..., :1] * R[:, None, :, 0] + xz[..., 1:2] * R[:, None, :, 2]

    def com_world(self, fr: dict, load_mass: torch.Tensor | None = None):
        """전체 질량중심 world [N,3] 와 질량 [N] (담긴 흙 포함)."""
        Rs = {"base_link": fr["base_R"], "cab": fr["R_cab"], "boom": fr["R_boom"], "stick": fr["R_stick"],
              "bucket": fr["R_bucket"]}
        ps = {"base_link": fr["base_p"], "cab": fr["cab"], "boom": fr["boom_pin"], "stick": fr["stick_pin"],
              "bucket": fr["bucket_pin"]}
        tot = torch.zeros_like(fr["base_p"])
        m = 0.0
        for k, mk in self.mass.items():
            tot = tot + mk * (ps[k] + Rs[k] @ self.com[k])
            m += mk
        mass = torch.full_like(tot[:, 0], m)
        if load_mass is not None:
            lc = self.bucket_to_world(fr, self.load_center[None])[:, 0]
            tot = tot + load_mass[:, None] * lc
            mass = mass + load_mass
        return tot / mass[:, None], mass

    def joint_torques(self, fr: dict, point: torch.Tensor, force: torch.Tensor) -> torch.Tensor:
        """버킷에 걸린 힘 (작용점·힘 world [N,3]) → 관절 일반화 힘 [N,4] (boom, stick, bucket, cab).
        core soil_height.joint_torques 와 같은 부호 (+ = 관절각을 키우는 쪽)."""
        ay = fr["R_cab"][:, :, 1]
        az = fr["base_R"][:, :, 2]
        tau = [torch.sum(torch.cross(point - fr[k], force, dim=-1) * ay, -1)
               for k in ("boom_pin", "stick_pin", "bucket_pin")]
        tau.append(torch.sum(torch.cross(point - fr["cab"], force, dim=-1) * az, -1))
        return torch.stack(tau, -1)

    def wrench_torques(self, fr: dict, point: torch.Tensor, force: torch.Tensor, torque: torch.Tensor) -> torch.Tensor:
        """버킷 링크 렌치 (작용점·힘·그 점 기준 토크 world) → 관절 일반화 힘 [N,4]. 순수 토크는 관절 축 성분이 그대로 든다."""
        ay = fr["R_cab"][:, :, 1]
        az = fr["base_R"][:, :, 2]
        ty, tz = (torque * ay).sum(-1), (torque * az).sum(-1)
        return self.joint_torques(fr, point, force) + torch.stack([ty, ty, ty, tz], -1)

    @staticmethod
    def link_poses(fr: dict) -> torch.Tensor:
        """FK 프레임 → 링크 자세 [N,5,7] (real_shape.LINKS 순서 base_link·cab·boom·stick·bucket, xyz + 쿼터니언 xyzw).
        URDF 링크 원점 = 관절 원점이라 FK 의 각 핀이 곧 링크 원점이다 (PhysX 없는 백엔드가 soil_grid 에 넘긴다)."""
        ps = [fr["base_p"].expand_as(fr["cab"]), fr["cab"], fr["boom_pin"], fr["stick_pin"], fr["bucket_pin"]]
        Rs = [fr["base_R"].expand_as(fr["R_cab"]), fr["R_cab"], fr["R_boom"], fr["R_stick"], fr["R_bucket"]]
        return torch.cat([torch.stack(ps, 1), matrix_to_quat_xyzw(torch.stack(Rs, 1))], -1)

    def ik_pivot(self, r: torch.Tensor, z: torch.Tensor, pitch: torch.Tensor):
        """팔 평면 IK: 버킷 피벗을 선회축에서 수평 r, 높이 z 에, 버킷 절대 피치 = pitch (boom+stick+bucket)
        로 놓는 (boom, stick, bucket). 팔꿈치는 위(stick > 0). 닿지 않으면 가장 가까운 자세."""
        dx = r - self.p_boom[0]
        dz = z - self.p_boom[2]
        L1, L2 = float(self.p_stick[0]), float(self.p_bucket[0])
        d = torch.clamp(torch.sqrt(dx * dx + dz * dz), abs(L1 - L2) + 1e-4, L1 + L2 - 1e-4)
        cs = torch.clamp((d * d - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1.0, 1.0)
        stick = torch.acos(cs)                                    # 접기 + (y 축 + 는 아래로 도는 쪽)
        # y 축 회전 a 에서 링크 x 축 = (cos a, −sin a) (팔 평면 x, z) → 붐 x 축 방향각 = −boom
        phi = torch.atan2(dz, dx)
        alpha = torch.atan2(L2 * torch.sin(stick), L1 + L2 * torch.cos(stick))
        boom = -(phi + alpha)
        bucket = pitch - boom - stick
        q = torch.stack([boom, stick, bucket], -1)
        return torch.maximum(torch.minimum(q, self.hi[:3]), self.lo[:3])
