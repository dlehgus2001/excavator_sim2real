"""
valves.py — 정책 행동(조이스틱 기울기 ±100 %) → 관절 위치·속도 목표 (env 배치, torch).

core `hydraulics.RealValveModel`(실측 유압: 지연 · 1 차 지연 · 데드존 · 방향별 이득 · 붐+암 유량 분배 · 버킷 엔코더 보정)
+ `soil_mpm.TeleopValves` 의 목표 적분(압력-유량 정지 · 앞섬 제한 · 한계 쿠션 · 릴리프)을 그대로 옮겼다. 다른 점:
  - 행동이 연속값이다: 팔 u = a × 행동 범위 끝(I.REAL_VALVE_U_RANGE, 키보드 lever_to_u 의 연속판).
  - 선회는 실측 모델이 없어 예전 스풀(2 차 임계감쇠, τ = I.TELEOP_VALVE_TAU_S)로 a × 최고 선회 속도.
  - 도메인 랜덤화(I.REAL_DR): env 마다 지연·데드존·이득을 reset 때 뽑는다.

mode "worksite" (12-13, soil_grid 흙 작업장 — main-2 `hydraulics.WorksiteValves` 의 배치판): 한 물리 step 안에서 지연된 입력이
바뀌는 시점마다 구간을 나눠 유량을 적분하고(데드존은 구간마다 실제 입력에), 버킷은 엔코더 공간 이동을 보정식으로 바꾼다.
선회는 두 단 1 차 감속 모터 + 가속 토크 한계, 압력-유량은 '추가로 거스르는 흙 하중'만, 릴리프는 넘친 처짐만 물러난다.
위치 목표와 함께 속도 목표(드라이브 감쇠용)를 낸다. 드라이브 게인은 hydraulics.WORKSITE_* (백엔드가 같은 값을 쓴다).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from excavator_core import hydraulics as H
from excavator_core import interface as I
from excavator_core.hydraulics import BucketCalib

ARM = ("boom", "stick", "bucket")
MODES = ("measured", "worksite")


def _interp(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """1 차원 선형 보간 (xp 증가). 범위 밖은 끝 구간 기울기로 연장."""
    i = torch.clamp(torch.searchsorted(xp, x.contiguous()) - 1, 0, xp.numel() - 2)
    x0, x1, f0, f1 = xp[i], xp[i + 1], fp[i], fp[i + 1]
    return f0 + (f1 - f0) * (x - x0) / (x1 - x0)


class ValveBank:
    def __init__(self, n: int, dt: float, device, randomize: bool = True, seed: int = 0, mode: str = "measured"):
        if mode not in MODES:
            raise ValueError(f"valve mode {mode!r} (measured | worksite)")
        self.n, self.dt, self.device = n, float(dt), torch.device(device)
        self.mode = mode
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
        if mode == "worksite":
            self._init_worksite(cal, t)

    def _init_worksite(self, cal: BucketCalib, t):
        """main-2 WorksiteValves 상수 (hydraulics.WORKSITE_*, 선회 모터 _SLEW_*)."""
        self.stiff = t(H.WORKSITE_STIFFNESS)
        self.damp = t(H.WORKSITE_DAMPING)
        self.stall = I.TELEOP_STALL_FRACTION * t(H.WORKSITE_TORQUE)
        self.stall[3] = float(H._SLEW_RATED)
        self.relief_dev = self.stall / self.stiff
        self.k_relief = min(1.0, self.dt / I.TELEOP_VALVE_TAU_S)
        self.cushion = 2.0 * I.TELEOP_VALVE_TAU_S
        h = self.dt / H._SLEW_TAU
        self.slew_decay = math.exp(-h)
        self.slew_mean = (1.0 - self.slew_decay) / h
        self.slew_h = h
        self.slew_accel = float(H._SLEW_ACCEL_TORQUE)
        # 지연 표: max(REAL_DR 지연, 공칭 지연) 을 담을 길이
        dmax = max(max(v[1] for v in I.REAL_DR["delay_s"].values()), float(self.nom["delay_s"].max()))
        self.n_hist = int(math.ceil(dmax / self.dt)) + 2
        self.hist = torch.zeros(self.n, self.n_hist, 3, device=self.device)
        # 버킷 엔코더 x(deg) ↔ 관절 q(deg) — core BucketCalib 과 같은 식 (범위 밖 끝 기울기 직선)
        xs = np.linspace(cal.x_lo, cal.x_hi, 4001)
        self.cal_x = t(xs)
        self.cal_qx = t(np.polyval(cal.c, xs))
        self.cal_poly = [float(c) for c in cal.c]
        self.cal_lo = (float(cal.x_lo), float(cal.q_lo), float(np.polyval(cal.dc, cal.x_lo)))
        self.cal_hi = (float(cal.x_hi), float(cal.q_hi), float(np.polyval(cal.dc, cal.x_hi)))
        self.last_slew = torch.zeros(self.n, device=self.device)

    def _q_of_x(self, x):
        x0, q0, s0 = self.cal_lo
        x1, q1, s1 = self.cal_hi
        poly = torch.zeros_like(x)
        for c in self.cal_poly:                                   # Horner (계수 높은 차수부터 — np.polyval 과 같다)
            poly = poly * x + c
        return torch.where(x < x0, q0 + s0 * (x - x0), torch.where(x > x1, q1 + s1 * (x - x1), poly))

    def _x_of_q(self, q):
        x0, q0, s0 = self.cal_lo
        x1, q1, s1 = self.cal_hi
        mid = _interp(q, self.cal_qx, self.cal_x)
        return torch.where(q < q0, x0 + (q - q0) / s0, torch.where(q > q1, x1 + (q - q1) / s1, mid))

    # ── 도메인 랜덤화 ──
    def _rand(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, generator=self.gen).to(self.device)

    @property
    def slew_stop_s(self) -> float:
        """레버를 놓은 뒤 선회가 더 가는 각 ≈ 지금 선회 속도 × 이 시간 [s] (같은 τ 의 1 차 지연 두 단 → 2τ).
        worksite = 2 × hydraulics._SLEW_TAU (0.33 s), measured = 예전 스풀 2 × TELEOP_VALVE_TAU_S (0.2 s). 규칙 배토가 쓴다."""
        return 2.0 * (H._SLEW_TAU if self.mode == "worksite" else I.TELEOP_VALVE_TAU_S)

    def reset(self, ids: torch.Tensor, q: torch.Tensor):
        self.target[ids] = q
        self.hist[ids] = 0.0
        self.v_arm[ids] = 0.0
        self.spool[ids] = 0.0
        self.rate_cab[ids] = 0.0
        self.intent[ids] = 0.0
        self.v_cmd[ids] = 0.0
        if self.mode == "worksite":
            self.last_slew[ids] = q[:, 3]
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
        if self.mode == "worksite":
            return self._step_worksite(action_spec, q, tau_soil)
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

    # ── worksite (main-2 hydraulics.WorksiteValves 배치판) ──
    def _arm_mean_rate(self, u: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """한 물리 step 동안의 평균 팔 관절 속도 rad/s [N,3] (RealValveModel.mean_rate).
        지연된 세 채널이 step 안에서 바뀌는 시점(지연 / dt 의 소수부)으로 구간을 나눠, 구간마다 실제 입력의 정상 속도와
        1 차 지연을 정확히 적분한다."""
        p = self.p
        self.hist = torch.roll(self.hist, 1, dims=1)
        self.hist[:, 0] = torch.maximum(torch.minimum(u, self.u_hi), self.u_lo)
        s = p["delay_s"] / self.dt                                   # [N,3] 지연 (step)
        cuts, _ = torch.sort(s - torch.floor(s), dim=1)
        z = torch.zeros_like(cuts[:, :1])
        bounds = torch.cat([z, cuts, z + 1.0], 1)                     # [N,5] → 구간 4 개 (길이 0 구간은 기여 0)
        tau = torch.clamp(p["tau_s"], min=1e-15)
        disp = torch.zeros_like(s)
        for k in range(4):
            start, end = bounds[:, k], bounds[:, k + 1]
            period = ((end - start) * self.dt)[:, None]               # [N,1]
            idx = torch.clamp(torch.ceil(s - (0.5 * (start + end))[:, None]).long(), 0, self.n_hist - 1)
            ud = torch.gather(self.hist, 1, idx.unsqueeze(1)).squeeze(1)
            f = torch.where(ud > p["d_pos"], p["k_pos"] * (ud - p["d_pos"]),
                            torch.where(ud < -p["d_neg"], p["k_neg"] * (ud + p["d_neg"]), torch.zeros_like(ud)))
            both = (f[:, 0] != 0) & (f[:, 1] != 0)
            f = torch.stack([torch.where(both, f[:, 0] * self.coupling["boom_with_stick"], f[:, 0]),
                             torch.where(both, f[:, 1] * self.coupling["stick_with_boom"], f[:, 1]), f[:, 2]], 1)
            alpha = -torch.expm1(-period / tau)
            change = f - self.v_arm
            disp = disp + period * f - tau * alpha * change
            self.v_arm = self.v_arm + alpha * change
        # 버킷: 엔코더 공간 이동을 보정식으로 (60 Hz 한 주기에도 링크 기울기가 꽤 바뀐다)
        qb = torch.rad2deg(q[:, 2])
        x = self._x_of_q(qb)
        dq_b = self._q_of_x(x + disp[:, 2]) - self._q_of_x(x)
        delta = torch.stack([disp[:, 0], disp[:, 1], dq_b], 1)
        return torch.deg2rad(delta) / self.dt

    def _slew_rate(self, lever: torch.Tensor) -> torch.Tensor:
        """두 단 1 차 감속(τ _SLEW_TAU) 선회: 구간 끝 상태와 구간 평균 속도 (짧게 두드린 각도·제동 꼬리 보존)."""
        cmd = self.v_max[3] * lever
        a, b = self.spool - cmd, self.rate_cab - cmd
        self.spool = cmd + self.slew_decay * a
        self.rate_cab = cmd + self.slew_decay * (b + a * self.slew_h)
        return cmd + self.slew_mean * b + (self.slew_mean - self.slew_decay) * a

    def _step_worksite(self, action_spec, q, tau_soil):
        a = torch.clamp(action_spec, -1.0, 1.0)
        lever = torch.cat([a[:, 1:4], a[:, :1]], 1)                  # (boom, stick, bucket, swing)
        intent = torch.zeros_like(q)
        intent[:, :3] = self._arm_mean_rate(self.action_to_u(a[:, 1:4]), q)
        intent[:, 3] = self._slew_rate(lever[:, 3])
        intent = torch.maximum(torch.minimum(intent, self.v_max), -self.v_max)
        self.intent = intent
        # 무부하 보정에 팔 무게가 이미 들어 있다 — 움직임을 거스르는 '추가' 흙·적재 하중에만 오리피스 유량 감소
        tau = torch.zeros_like(q) if tau_soil is None else tau_soil
        direction = torch.sign(intent)
        pressure = torch.relu(-tau * direction) / self.stall
        flow = torch.sqrt(torch.relu(1.0 - pressure))
        dev = self.target - q                                         # 목표를 옮기기 전에 압축량을 잰다
        ratio = dev[:, :3] * direction[:, :3] / self.relief_dev[:3]
        head = torch.clamp((1.0 - ratio) / 0.33, 0.0, 1.0)
        head = head * head * (3.0 - 2.0 * head)
        flow = torch.cat([torch.minimum(flow[:, :3], head), flow[:, 3:]], 1)
        vel = intent * flow
        vel = torch.maximum(torch.minimum(vel, (self.hi - self.target) / self.cushion), (self.lo - self.target) / self.cushion)
        # 닫힌 밸브는 갇힌 부피를 지킨다 — 넘친 압력만 빼고, 풀거나 뒤집을 때 속도 충격을 넣지 않는다
        excess = dev - torch.maximum(torch.minimum(dev, self.relief_dev), -self.relief_dev)
        tgt = self.target.clone()
        tgt[:, :3] = tgt[:, :3] - self.k_relief * excess[:, :3]
        turning = (self.rate_cab.abs() >= 5e-4) | (lever[:, 3] != 0)
        tgt[:, 3] = torch.where(turning, tgt[:, 3] - excess[:, 3], tgt[:, 3])
        # 버킷이 둑·바닥에 박혔을 때 속도 항이 늘 최대 제동 토크를 요구하지 않게 — 구동 쪽만 가속 토크로 제한
        speed = (q[:, 3] - self.last_slew) / self.dt
        self.last_slew = q[:, 3].clone()
        kp = float(self.stiff[3])
        gain = float(self.damp[3]) + kp * self.dt
        v = vel[:, 3]
        demand = kp * (tgt[:, 3] - q[:, 3]) + gain * (v - speed)
        over = torch.relu(torch.sign(v) * demand - self.slew_accel)
        vel = torch.cat([vel[:, :3], (v - torch.sign(v) * torch.minimum(v.abs(), over / gain))[:, None]], 1)
        self.target = torch.maximum(torch.minimum(tgt + vel * self.dt, self.hi), self.lo)
        self.v_cmd = vel
        return self.target.clone(), vel
