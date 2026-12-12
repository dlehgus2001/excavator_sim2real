"""
baselines.py — 명세서 6 장 비교 기준: 규칙 기반 상·하위 (학습 없음). 학습 정책과 같은 인터페이스(행동 텐서)를 낸다.

  RuleHigh  θ_goal = 남은 흙(ΔH⁺·칸 넓이)이 가장 많은 방위 구간(±θ_max 를 n_bins 로 나눔)의 가운데.
  RuleLow   스크립트 굴착: ① 팔 뻗기·선회 맞추기 → ② 붐 내려 관입 → ③ 끌기(암 접기, 깊이 유지 붐 P 제어, 버킷 조금씩 말기)
            → ④ 말고 들어 올리기 (가득 차거나 암 한계 근처). 행동 순서 [swing, boom, arm, bucket].
"""
from __future__ import annotations

import math

import torch

from .geometry import BOOM, BUCKET, CAB, STICK, wrap
from .task import Phase1Env


class RuleHigh:
    def __init__(self, env: Phase1Env, n_bins: int = 13):
        self.env, self.n = env, n_bins
        self.tm = math.radians(env.cfg.low_task.goal_max_deg)

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        t = self.env.terrain
        w = (torch.relu(t.h[ids] - t.design[ids]) * ~t.blocked[ids]).flatten(1)
        m = len(ids)
        ang = self.env.az_in_base(t.X[None].expand(m, -1, -1), t.Y[None].expand(m, -1, -1), ids).flatten(1)  # 하부 좌표
        b = torch.clamp(((ang + self.tm) / (2 * self.tm) * self.n).long(), -1, self.n)
        ok = (b >= 0) & (b < self.n)
        onehot = torch.nn.functional.one_hot(torch.clamp(b, 0, self.n - 1), self.n).float() * ok[..., None]
        vol = (w[..., None] * onehot).sum(1)                               # [m, n_bins]
        k = vol.argmax(1)
        return -self.tm + (k.float() + 0.5) * (2 * self.tm / self.n)


class RuleLow:
    def __init__(self, env: Phase1Env, depth: float = 0.03, kp: float = 4.0):
        self.env, self.depth, self.kp = env, depth, kp
        self.state = torch.zeros(env.N, dtype=torch.long, device=env.device)
        self.r_target = torch.zeros(env.N, device=env.device)

    def reset(self, ids):
        self.state[ids] = 0
        t, env = self.env.terrain, self.env
        w = torch.relu(t.h[ids] - t.design[ids]) * ~t.blocked[ids]
        # 목표 방위 ±15° 안 남은 흙의 반경 무게중심 (먼 쪽부터 끌어오게 +0.1)
        m = len(ids)
        ang = env.az_in_base(t.X[None].expand(m, -1, -1), t.Y[None].expand(m, -1, -1), ids)    # 하부 좌표 방위
        near = (wrap(ang - env.goal[ids, None, None]).abs() < math.radians(15)).float()
        ax = env.swing_axis_xy()[ids]
        R = torch.hypot(t.X[None] - ax[:, 0, None, None], t.Y[None] - ax[:, 1, None, None])
        s = (w * near).sum((1, 2)).clamp(min=1e-9)
        self.r_target[ids] = torch.clamp((w * near * R).sum((1, 2)) / s + 0.10, 0.35, 0.80)

    def __call__(self, obs=None) -> torch.Tensor:
        env = self.env
        m = env.machine
        fr = env.frames()
        tip, h_tip, d_tip = env._tip_heights(fr)
        q = m.q
        N = env.N
        new = (env.scoop_steps == 0) & (env.phase == 0)
        if bool(new.any()):
            self.reset(torch.nonzero(new).flatten())
        a = torch.zeros(N, 4, device=env.device)
        dgoal = wrap(env.goal - q[:, CAB])
        a[:, 0] = torch.clamp(3.0 * dgoal, -1, 1)
        ax = env.swing_axis_xy()
        r_tip = torch.hypot(tip[:, 0] - ax[:, 0], tip[:, 1] - ax[:, 1])
        st = self.state
        floor_z = torch.maximum(h_tip, d_tip) - self.depth
        # ① 뻗기
        s0 = st == 0
        a[:, 2] = torch.where(s0, torch.clamp(-4.0 * (self.r_target - r_tip), -1, 1), a[:, 2])
        a[:, 3] = torch.where(s0, torch.clamp(3.0 * (0.2 - q[:, BUCKET]), -1, 1), a[:, 3])
        a[:, 1] = torch.where(s0, torch.clamp(3.0 * (tip[:, 2] - (h_tip + 0.06)), -1, 1), a[:, 1])   # 붐 + = 내림
        go1 = s0 & ((r_tip - self.r_target).abs() < 0.04) & (dgoal.abs() < 0.1)
        # ② 관입
        s1 = st == 1
        a[:, 1] = torch.where(s1, torch.full_like(a[:, 1], 0.8), a[:, 1])
        go2 = s1 & (tip[:, 2] < floor_z + 0.005)
        # ③ 끌기: 암 접기 + 깊이 유지
        s2 = st == 2
        a[:, 2] = torch.where(s2, torch.full_like(a[:, 2], 0.9), a[:, 2])
        a[:, 1] = torch.where(s2, torch.clamp(self.kp * (tip[:, 2] - floor_z) * 10, -1, 1), a[:, 1])
        a[:, 3] = torch.where(s2, torch.full_like(a[:, 3], 0.25), a[:, 3])
        full = env.terrain.load >= 0.9 * env.terrain.cap_struck
        near_lim = q[:, STICK] > env.valves.hi[STICK] - 0.15
        go3 = s2 & (full | near_lim | (r_tip < 0.25))
        # ④ 말고 들기
        s3 = st == 3
        a[:, 3] = torch.where(s3, torch.ones_like(a[:, 3]), a[:, 3])
        a[:, 1] = torch.where(s3 & (q[:, BUCKET] > 1.2), -torch.ones_like(a[:, 1]), torch.where(s3, torch.zeros_like(a[:, 1]), a[:, 1]))
        a[:, 2] = torch.where(s3, torch.zeros_like(a[:, 2]), a[:, 2])
        self.state = st + go1.long() + go2.long() + go3.long()
        return a
