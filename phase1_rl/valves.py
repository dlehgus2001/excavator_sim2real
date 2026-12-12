"""
valves.py — 정책 행동(조이스틱 기울기 ±100 %) → 관절 위치·속도 목표 (env 배치, torch).

core `hydraulics.RealValveModel`(실측 유압: 지연 · 1 차 지연 · 데드존 · 방향별 이득 · 붐+암 유량 분배 · 버킷 엔코더 보정)
+ `soil_mpm.TeleopValves` 의 목표 적분(압력-유량 정지 · 앞섬 제한 · 한계 쿠션 · 릴리프)을 그대로 옮겼다. 다른 점:
  - 행동이 연속값이다: 팔 u = a × 행동 범위 끝(I.REAL_VALVE_U_RANGE, 키보드 lever_to_u 의 연속판).
  - 선회는 실측 모델이 없어 예전 스풀(2 차 임계감쇠, τ = I.TELEOP_VALVE_TAU_S)로 a × 최고 선회 속도.
  - 도메인 랜덤화(I.REAL_DR): env 마다 지연·데드존·이득을 reset 때 뽑는다.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from excavator_core import interface as I
from excavator_core.hydraulics import BucketCalib

ARM = ("boom", "stick", "bucket")


class ValveBank:
    def __init__(self, n: int, dt: float, device, randomize: bool = True, seed: int = 0):
        self.n, self.dt, self.device = n, float(dt), torch.device(device)
        self.randomize = randomize
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        t = lambda v: torch.as_tensor(np.asarray(v, float), dtype=torch.float32, device=self.device)  # noqa: E731
        P = [I.REAL_HYD[a] for a in ARM]
        self.nom = {k: t([p[k] for p in P]) for k in ("delay_s", "tau_s", "k_pos", "d_pos", "k_neg", "d_neg")}
        self.u_lo = t([I.REAL_VALVE_U_RANGE[a][0] for a in ARM])
        self.u_hi = t([I.REAL_VALVE_U_RANGE[a][1] for a in ARM])
        lim = np.array([I.REAL_JOINT_LIMITS[nm] for nm in I.JOINT_NAMES], float)
        self.lo, self.hi = t(lim[:, 0]), t(lim[:, 1])
        self.v_max = t([I.REAL_JOINT_MAX_VELOCITY[nm] for nm in I.JOINT_NAMES])
        tau_max = t([I.REAL_JOINT_MAX_TORQUE[nm] for nm in I.JOINT_NAMES])
        self.stall = I.TELEOP_STALL_FRACTION * tau_max
        self.relief_dev = self.stall / I.REAL_DRIVE_STIFFNESS
        self.lead = float(I.TELEOP_TARGET_LEAD_RAD)
        self.k_spool = min(1.0, self.dt / I.TELEOP_VALVE_TAU_S)
        self.k_relief = self.k_spool
        # 버킷 엔코더 보정: 관절각(deg) → dq/dx 표 (보간)
        cal = BucketCalib(I.REAL_HYD["bucket"])
        qs = np.linspace(-60.0, 160.0, 2201)
        self.cal_q0, self.cal_dq = float(qs[0]), float(qs[1] - qs[0])
        self.cal_tab = t(cal.dq_dx(qs))
        self.n_hist = int(math.ceil(0.06 / self.dt)) + 2       # REAL_DR 지연 최대 50 ms + 여유
        self.coupling = I.REAL_HYD_COUPLING
        self.target = torch.zeros(n, 4, device=self.device)
        self.hist = torch.zeros(n, self.n_hist, 3, device=self.device)
        self.v_arm = torch.zeros(n, 3, device=self.device)
        self.spool = torch.zeros(n, device=self.device)
        self.rate_cab = torch.zeros(n, device=self.device)
        self.intent = torch.zeros(n, 4, device=self.device)   # 흙 반력으로 줄이기 전 관절 속도 (흙 저항 방향)
        self.v_cmd = torch.zeros(n, 4, device=self.device)    # 마지막 관절 속도 목표
        self.p = {k: v.expand(n, 3).clone() for k, v in self.nom.items()}
        self.gain_scale = torch.ones(n, 3, device=self.device)

    # ── 도메인 랜덤화 ──
    def _rand(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, generator=self.gen).to(self.device)

    def reset(self, ids: torch.Tensor, q: torch.Tensor):
        self.target[ids] = q
        self.hist[ids] = 0.0
        self.v_arm[ids] = 0.0
        self.spool[ids] = 0.0
        self.rate_cab[ids] = 0.0
        self.intent[ids] = 0.0
        self.v_cmd[ids] = 0.0
        m = len(ids)
        if not self.randomize or m == 0:
            for k, v in self.nom.items():
                self.p[k][ids] = v
            self.gain_scale[ids] = 1.0
            return
        dr = I.REAL_DR
        lo = torch.tensor([dr["delay_s"][a][0] for a in ARM], device=self.device)
        hi = torch.tensor([dr["delay_s"][a][1] for a in ARM], device=self.device)
        self.p["delay_s"][ids] = self._rand((m, 3), 0.0, 1.0) * (hi - lo) + lo
        self.p["tau_s"][ids] = self.nom["tau_s"]
        g = 1.0 + self._rand((m, 3), -dr["gain_frac"], dr["gain_frac"])
        g2 = 1.0 + self._rand((m, 3), -dr["gain_frac"], dr["gain_frac"])
        self.p["k_pos"][ids] = self.nom["k_pos"] * g
        self.p["k_neg"][ids] = self.nom["k_neg"] * g2
        self.gain_scale[ids] = (g + g2) / 2
        for k in ("d_pos", "d_neg"):
            self.p[k][ids] = torch.clamp(self.nom[k] + self._rand((m, 3), -dr["deadzone_abs"], dr["deadzone_abs"]), 0.0)

    def privileged(self) -> torch.Tensor:
        """Critic 용 유압 정답 [N,6]: 지연(s/0.05) · 이득 배율."""
        return torch.cat([self.p["delay_s"] / 0.05, self.gain_scale], -1)

    # ── 행동 → u ──
    def action_to_u(self, a_arm: torch.Tensor) -> torch.Tensor:
        a = torch.clamp(a_arm, -1.0, 1.0)
        return torch.where(a > 0, a * self.u_hi, -a * self.u_lo)

    def _arm_rate(self, u: torch.Tensor, q_bucket: torch.Tensor) -> torch.Tensor:
        self.hist = torch.roll(self.hist, 1, dims=1)
        self.hist[:, 0] = u
        s = self.p["delay_s"] / self.dt                             # [N,3] 지연 (step)
        k0 = torch.clamp(torch.floor(s).long(), 0, self.n_hist - 2)
        f = s - k0
        h0 = torch.gather(self.hist, 1, k0.unsqueeze(1)).squeeze(1)
        h1 = torch.gather(self.hist, 1, (k0 + 1).unsqueeze(1)).squeeze(1)
        ud = (1 - f) * h0 + f * h1
        p = self.p
        fv = torch.where(ud > p["d_pos"], p["k_pos"] * (ud - p["d_pos"]),
                         torch.where(ud < -p["d_neg"], p["k_neg"] * (ud + p["d_neg"]), torch.zeros_like(ud)))
        both = (fv[:, 0] != 0) & (fv[:, 1] != 0)
        fv = fv.clone()
        fv[:, 0] = torch.where(both, fv[:, 0] * self.coupling["boom_with_stick"], fv[:, 0])
        fv[:, 1] = torch.where(both, fv[:, 1] * self.coupling["stick_with_boom"], fv[:, 1])
        alpha = torch.where(p["tau_s"] > 0, 1 - torch.exp(-self.dt / torch.clamp(p["tau_s"], 1e-6)),
                            torch.ones_like(p["tau_s"]))
        self.v_arm = self.v_arm + alpha * (fv - self.v_arm)
        qd = self.v_arm.clone()
        qdeg = torch.rad2deg(q_bucket)
        idx = torch.clamp(((qdeg - self.cal_q0) / self.cal_dq).long(), 0, self.cal_tab.numel() - 1)
        qd[:, 2] = qd[:, 2] * self.cal_tab[idx]
        return torch.deg2rad(qd)

    def step(self, action_spec: torch.Tensor, q: torch.Tensor, tau_soil: torch.Tensor | None = None):
        """action_spec [N,4] = 명세서 순서 [swing, boom, arm, bucket] ∈ [−1,1] (밸브 1 주기 = dt).
        q [N,4] 실측 관절 (boom, stick, bucket, cab). tau_soil [N,4] 흙 반력의 관절 토크.
        반환: (관절 위치 목표 [N,4], 관절 속도 목표 [N,4])."""
        a = torch.clamp(action_spec, -1.0, 1.0)
        u = self.action_to_u(a[:, 1:4])
        v = torch.zeros_like(q)
        v[:, :3] = torch.clamp(self._arm_rate(u, q[:, 2]), -self.v_max[:3], self.v_max[:3])
        # 선회: 2 차 임계감쇠 스풀
        self.spool = self.spool + self.k_spool * (a[:, 0] * self.v_max[3] - self.spool)
        self.rate_cab = self.rate_cab + self.k_spool * (self.spool - self.rate_cab)
        v[:, 3] = self.rate_cab
        self.intent = v.clone()
        if tau_soil is not None:
            against = v * tau_soil < 0
            red = torch.sqrt(torch.clamp(1 - tau_soil.abs() / self.stall, 0.0, 1.0))
            v = torch.where(against, v * red, v)
        ahead = (self.target - q) * torch.sign(v)
        v = v * torch.clamp(1 - ahead / self.lead, 0.0, 1.0)
        cushion = 2 * self.dt / self.k_spool
        v = torch.maximum(torch.minimum(v, (self.hi - self.target) / cushion), -(self.target - self.lo) / cushion)
        tgt = self.target + v * self.dt
        dev = tgt - q
        excess = dev - torch.maximum(torch.minimum(dev, self.relief_dev), -self.relief_dev)
        self.target = torch.maximum(torch.minimum(tgt - self.k_relief * excess, self.hi), self.lo)
        self.v_cmd = v
        return self.target.clone(), v
