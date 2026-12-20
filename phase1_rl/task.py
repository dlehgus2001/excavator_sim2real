"""
task.py — 1차 연구 MDP (명세서 2~4 장): 상·하위 관측, 공통 보상, 종료, 1 사이클(하위 굴착 → 규칙/IK 배토) 상태 기계.

`Phase1Env` 하나가 두 가지로 돈다:
  mode "low"  (Step 1·3 하위 학습) — 모든 env 가 하위 굴착만. 1 스쿱이 끝나면(정상 이탈·타임아웃·전복) 바로 새 지형으로 리셋.
  mode "hrl"  (Step 2·3 상위 학습, 평가) — 사이클 = [상위 θ_goal 1 회] → 하위 20 Hz → 정상 이탈/타임아웃 → 배토(규칙) →
              사이클 끝(상위 보상). env 마다 따로(비동기) 진행한다. 상위 결정이 필요한 env 는 `need_high` 로 알린다.

제어 1 step (0.05 s) = 물리 decimation 회(기본 5 × 0.01 s): 매 물리 step 마다 흙(깎기·저항) → 유압 밸브(흙 토크로
압력-유량 정지) → 몸체. 제어 step 끝에 안식각 완화, 관측·보상·종료.

sim.soil_model "grid"(12-13, main-2 soil_grid — teleop_real --site 와 같은 흙·밸브): 물리 3 × 1/60 s. 물리 step 마다 teleop_real
과 같은 순서 — 유압 밸브(WorksiteValves, 직전 흙 토크) → 링크 자세로 soil_grid 한 step(버킷 깎기·담기·쏟기, 궤도–흙 접촉,
상부–흙 접촉) → 다섯 링크 렌치를 몸체에 → 물리. 완화는 soil_grid 가 한다. 트럭 방위 무작위 = 차체 시작 yaw (grid_soil).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from excavator_core import interface as I
from .config import E_UNIT, Phase1Cfg, apply_soil_model
from .geometry import BOOM, BUCKET, CAB, STICK, RealArm, roll_pitch, rot_z, wrap
from .machine import MachineBackend, make_backend
from .terrain import Terrain
from .valves import ValveBank

LOW, DUMP = 0, 1
GRADE_MIN_M3 = 5e-6                                  # 평탄화 성공: 평탄화로 옮긴 흙 ≥ 5 mL
GRADE_MIN_GAIN = GRADE_MIN_M3 * 0.01 / E_UNIT        #   그리고 순개선 ≥ 5 mL × 1 cm (E 단위)
D_LIFT, D_SWING, D_REACH, D_OPEN, D_CLOSE, D_DONE = range(6)


@dataclass
class StepOut:
    low_reward: torch.Tensor       # [N]
    low_done: torch.Tensor         # [N] bool — 하위 에피소드 끝 (low 모드: 리셋됨)
    low_timeout: torch.Tensor      # [N] bool — 그 중 시간 초과 (bootstrap)
    low_exit: torch.Tensor         # [N] bool — 정상 이탈
    low_active: torch.Tensor       # [N] bool — 이 step 에 하위 정책이 조종했다 (hrl 모드에서 배토 중이면 False)
    cycle_done: torch.Tensor       # [N] bool — 사이클 끝 (상위 전이 하나 완성, hrl)
    high_reward: torch.Tensor      # [N]
    high_done: torch.Tensor        # [N] bool — 상위 에피소드 끝 (리셋됨)
    high_timeout: torch.Tensor     # [N] bool
    delta_E: torch.Tensor          # [N] 이번 사이클 E 감소
    final_low_obs: dict | None     # 리셋 직전 하위 관측 (bootstrap 용, low_done 인 env 만 의미)
    final_high_obs: dict | None
    info: dict


class _StrokeVolume:
    """한 번에 긁을 수 있는 버킷 폭 × 굴착 길이의 구간을 거리별로 옮겨 가장 큰 유효 부피(m³)를 구한다."""

    def __init__(self, t, cfg):
        rw, tc = cfg.reward_low, cfg.terrain
        self.layer = rw.finish_layer_m
        self.full = rw.bulk_fraction * t.cap_struck
        self.half = math.radians(cfg.low_task.goal_soil_half_deg)
        gm = cfg.low_task.goal_max_deg
        self.angles = torch.deg2rad(torch.linspace(-gm, gm, 2 * math.ceil(gm) + 1, device=t.device))
        self.weights = torch.ones(t.N, len(self.angles), device=t.device)
        # 실제로 버킷을 끌어올 수 있는 전방 30~90 cm. 격자와 폭이 맞지 않아도 적분 면적은 정확히 맞춘다.
        near, far = max(0.30, tc.low_r_min_m), min(0.90, tc.low_r_max_m)
        if near >= far:
            raise ValueError("굴착 구간과 하위 관측 범위가 겹치지 않는다")
        length = min(rw.stroke_m, far - near)
        self.window = max(1, round(length / t.res))
        self.nr = max(self.window, round((far - near) / length * self.window))
        self.nw = max(1, round(t.arm.width / t.res))
        dr, dw = length / self.window, t.arm.width / self.nw
        r = near + (torch.arange(self.nr, device=t.device) + 0.5) * dr
        y = (torch.arange(self.nw, device=t.device) + 0.5) * dw - t.arm.width / 2
        x, y = torch.meshgrid(r, y, indexing="ij")
        self.x, self.y, self.area = x.flatten(), y.flatten(), dr * dw

    def estimate(self, t, dh, ax, az):
        """az [환경, 방향]은 world 방위. 목표면 아래와 마무리층은 대량 굴착량에서 제외한다."""
        c, s = torch.cos(az)[..., None], torch.sin(az)[..., None]
        x = ax[:, 0, None, None] + c * self.x - s * self.y
        y = ax[:, 1, None, None] + s * self.x + c * self.y
        grid = torch.stack([y, x], -1).mul_(2 / t.cfg.extent_m)
        strips = F.grid_sample(torch.relu(dh - self.layer)[:, None], grid, align_corners=False)
        strips = strips.view(*az.shape, self.nr, self.nw).sum(-1)
        prefix = F.pad(strips.cumsum(-1), (1, 0))
        return (prefix[..., self.window:] - prefix[..., :-self.window]).amax(-1) * self.area

    def start(self, env, ids, dh, ax):
        goal = env.goal[ids, None]
        search = env.mode == "hrl" and env.cfg.reward_high.mode == "common"
        directions = torch.cat([goal, self.angles.expand(len(ids), -1)], 1) if search else goal
        vol = self.estimate(env.terrain, dh, ax, env.base_yaw()[ids, None] + directions)
        chosen = vol[:, 0]
        if not search:
            return chosen, chosen, torch.zeros_like(chosen)
        # 상위가 어느 방향을 골라도 같은 전체 후보를 비교한다. 무진전이 끝나거나 새 지형이면 감쇠를 지운다.
        weights = torch.where(env.stall[ids, None] == 0, 1.0, self.weights[ids])
        self.weights[ids] = weights
        nearest = (goal - self.angles).abs().argmin(1, keepdim=True)
        available = (vol[:, 1:] * weights).amax(1)
        effective = chosen * weights.gather(1, nearest).squeeze(1)
        # 평적을 넘는 큰 더미끼리는 동등하게. 보상은 실제 출하·지형 개선이 있어야만 지급한다.
        cap = env.terrain.cap_struck
        priority = (effective.clamp_max(cap) / available.clamp(self.full, cap)).clamp_max(1.0)
        return chosen, available, priority

    def record(self, ids, goal, stalled):
        # 직전에 못 판 구간의 중요도를 낮춰 다른 방향의 실제 성과를 더 인정한다.
        close = wrap(self.angles - goal[:, None]).abs() <= self.half
        self.weights[ids] *= torch.where(stalled[:, None] & close, 0.5, 1.0)


class _GradingReward:
    """공통 보상 전용. 지시를 받은 순간의 부채꼴과 기준값을 배토가 끝날 때까지 유지한다."""

    def __init__(self, t, cfg):
        lt = cfg.low_task
        self.stroke = _StrokeVolume(t, cfg)
        # 부채꼴을 감싸는 사각형의 칸 수 상한. 회전한 격자 한 칸의 대각선만큼 여유를 둔다.
        self.half = math.radians(max(0.0, min(180.0, lt.goal_soil_half_deg)))
        radius = t.cfg.low_r_max_m / t.res
        width = 2 * radius * math.sin(self.half)
        count = min(t.n ** 2, math.ceil((radius + 2) * (width + 2))) if self.half <= math.pi / 2 else t.n ** 2
        self.cells = torch.zeros(t.N, count, dtype=torch.long, device=t.device)
        self.invalid = torch.ones_like(self.cells, dtype=torch.bool)
        self.local0 = torch.zeros_like(t.E0)
        self.load0 = torch.zeros_like(t.E0)
        self.over0 = torch.zeros_like(t.E0)
        self.outside0 = torch.zeros_like(t.E0)
        self.peak0 = torch.zeros_like(t.E0)
        self.bulk = torch.zeros_like(t.E0)
        self.selected = torch.zeros_like(t.E0)
        self.available = torch.zeros_like(t.E0)
        self.priority = torch.zeros_like(t.E0)
        self.volume0 = torch.zeros_like(t.E0)
        self.remaining0 = torch.zeros_like(t.E0)
        self.local_removed = torch.zeros_like(t.E0)
        self.high_adjustment = torch.zeros_like(t.E0)
        self.progress = torch.zeros_like(t.E0)
        self.adjustment = torch.zeros_like(t.E0)

    @staticmethod
    def _local(t, dh):
        # Terrain.error 의 비대칭 제곱 오차를 같은 단위로 계산한다.
        error = t.err.w_under * torch.relu(dh).square() + t.err.w_over * torch.relu(-dh).square()
        return error.sum(1) * t.area / E_UNIT

    def begin(self, env, low_active):
        # 물리 갱신 직전, 새 스쿱인 환경만 기록한다. 일괄 리셋 때도 임시 격자는 128대씩만 만든다.
        first = torch.nonzero(low_active & (env.scoop_steps == 0)).flatten()
        for ids in first.split(32 if env.mode == "hrl" else 128):
            if len(ids):
                self.start(env, ids)

    def start(self, env, ids):
        t = env.terrain
        ax = env.swing_axis_xy()[ids]
        az = (env.base_yaw()[ids] + env.goal[ids])[:, None, None]
        x = t.X - ax[:, 0, None, None]
        y = t.Y - ax[:, 1, None, None]
        r = torch.hypot(x, y)
        forward = x * torch.cos(az) + y * torch.sin(az)
        sector = forward >= r * math.cos(self.half)
        mask = sector & (r >= t.cfg.low_r_min_m) & (r <= t.cfg.low_r_max_m) & ~t.blocked[ids]
        # 스쿱당 한 번만 원본 격자 번호를 모은다. 매 제어 스텝에는 그 칸만 읽는다.
        valid, cells = mask.flatten(1).byte().topk(self.cells.shape[1], sorted=False)
        invalid = valid == 0
        self.cells[ids], self.invalid[ids] = cells, invalid
        dh = (t.h[ids] - t.design[ids]).masked_fill(t.blocked[ids], 0.0)
        local = dh.flatten(1).gather(1, cells).masked_fill(invalid, 0.0)
        above = local.clamp_min(0.0)
        self.volume0[ids] = above.sum(1) * t.area
        self.remaining0[ids] = dh.clamp_min(0).sum((1, 2)) * t.area
        self.local0[ids] = self._local(t, local)
        self.load0[ids] = t.load[ids]
        self.over0[ids] = (-dh).clamp_min(0.0).sum((1, 2)) * t.area
        self.outside0[ids] = (dh.abs() * ~t.work[ids]).sum((1, 2)) * t.area
        chosen, available, priority = self.stroke.start(env, ids, dh, ax)
        self.selected[ids], self.available[ids], self.priority[ids] = chosen, available, priority
        self.bulk[ids] = (chosen / self.stroke.full).clamp_max(1.0)
        self.peak0[ids] = above.amax(1)
        self.adjustment[ids] = 0.0

    def score(self, t, gain, outside):
        """보정량(E 단위), 보상 대상 적재율, 평탄화 종료 판정에 쓸 순개선량(E 단위)을 반환한다."""
        dh = t.h.flatten(1).gather(1, self.cells) - t.design.flatten(1).gather(1, self.cells)
        dh = dh.masked_fill(self.invalid, 0.0)
        local = self._local(t, dh)
        over = torch.relu(t.over_m3() - self.over0)
        spill = torch.relu(outside - self.outside0)
        # a² − b² = (a − b)(a + b). 밖으로 옮긴 부피가 만들 수 있는 제곱 오차 감소의 상한만큼 차감한다.
        # 새 과굴착에는 기존 제곱 벌점에 깊이 1 cm 상당을 더한다.
        spill_cost = t.err.w_under * (self.peak0 + dh.amax(1).clamp_min(0.0))
        loss = (spill * spill_cost.clamp_min(0.01) + over * 0.01) / E_UNIT
        # 구역과 전체가 함께 개선한 몫만 인정. 악화 시에도 분모를 대칭으로 둔다.
        scale = torch.maximum(self.local0, local).clamp_min(0.05)  # 50 mL × 1 cm
        progress = torch.minimum(self.local0 - local, gain - loss)
        ratio = (progress / scale).clamp(-1.0, 1.0)
        # 기본 가중치 0.1에서 마무리 20% 개선은 최대 1.5점(15초 시간 비용과 타임아웃 합계 1.3점),
        # 100%는 최대 3점. 같은 크기의 악화에도 대칭으로 적용한다.
        relative = 4.0 * ratio / (1.0 + 3.0 * ratio.abs())
        adjustment = 30.0 * (1.0 - self.bulk) * relative - loss
        # 하위는 지시 방향만, 상위는 다른 방향에 아직 남은 굵은 더미도 고려한다. 음의 보상과 손실은 보존한다.
        global_bulk = (self.available / self.stroke.full).clamp_max(1.0)
        self.high_adjustment.copy_(adjustment - 30.0 * torch.relu(global_bulk - self.bulk) * torch.relu(relative))
        self.local_removed.copy_(self.volume0 - dh.clamp_min(0).sum(1) * t.area)
        self.progress.copy_(progress)
        # 배토를 건너뛴 잔량과 목표면 아래에서 나온 흙은 적재량 보상에서 제외한다.
        load = torch.relu(t.load - self.load0 - over * t.soil.v["swell"])
        return adjustment, self.bulk * load / t.cap_struck, progress

    def useful_fill(self, t, ids, shipped, remaining, over):
        """지시 구역·전체 지형에서 사라지고 실제 출하된 양의 교집합을 보수적으로 추정한다."""
        removed = torch.minimum(self.local_removed[ids], self.remaining0[ids] - remaining[ids])
        swell = t.soil.v["swell"][ids]
        # 직전 스쿱 잔량과 새 과굴착분을 이번 출하 실적에서 뺀다.
        net = shipped - self.load0[ids] - torch.relu(over[ids] - self.over0[ids]) * swell
        useful = (torch.minimum(removed * swell, net) / t.cap_struck).clamp(0, 1)
        return torch.where(self.progress[ids] > 0, self.priority[ids] * useful, 0.0)


class Phase1Env:
    def __init__(self, cfg: Phase1Cfg, backend: MachineBackend | None = None, app=None):
        self.cfg = apply_soil_model(cfg)
        s = cfg.sim
        self.N, self.device = s.num_envs, torch.device(s.device)
        self.dt, self.dec = s.physics_dt, s.decimation
        self.ctrl_dt = s.control_dt
        self.arm = RealArm(self.device)
        self.grid = s.soil_model == "grid"
        if self.grid:
            from .grid_soil import GridTerrain, _wp
            self.terrain = GridTerrain(self.N, cfg.terrain, cfg.error, self.arm, self.device, seed=s.seed)
            # 평탄화 종료 판정용 읽기 전용 뷰. SPREAD는 날·바닥이 얕게 민 양 / 칸 넓이,
            # NORM은 밀어 넣을 공간 제한까지 반영해 실제로 옮겨진 비율이다.
            sums = _wp().to_torch(self.terrain.batch.s.sums)
            self._spread = sums[:, self.terrain.K.SPREAD]
            self._spread_fraction = sums[:, self.terrain.K.NORM]
        else:
            self.terrain = Terrain(self.N, cfg.terrain, cfg.error, self.arm, self.device, seed=s.seed)
        self.valves = ValveBank(self.N, self.dt, self.device, randomize=True, seed=s.seed + 1,
                                mode="worksite" if self.grid else "measured")
        self.machine = backend if backend is not None else make_backend(cfg, self.arm, app)
        if self.grid:
            self.terrain.attach(self.machine.link_poses, self.machine.origins)
        self.gen = torch.Generator(device="cpu").manual_seed(s.seed + 2)
        N, dev = self.N, self.device
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, device=dev, dtype=dtype)  # noqa: E731
        self.mode = "low"
        self.phase = z(N, dtype=torch.long)
        self.goal = z(N)
        self.hist = z(N, 4 * cfg.low_task.action_history)
        self.prev_action = z(N, 4)
        self.scoop_steps = z(N, dtype=torch.long)
        self.entered = z(N, dtype=torch.bool)
        self._graded_m3 = z(N)
        self._pre_grade_E = z(N)
        self._graded_exit = z(N, dtype=torch.bool)       # 이번 스쿱이 평탄화 성공으로 정상 이탈했다 (연속 무진전 판정 — 12-15)
        self.entry_gerr = torch.full((N,), float("nan"), device=self.device)   # 이 스쿱 흙 진입 순간 |Δθ_goal| (진입 전 NaN)
        self.E = z(N)
        self.E_prev = z(N)
        self.cycle_E0 = z(N)
        self.cycle_t = z(N)
        self.scoop_idx = z(N, dtype=torch.long)
        self.stall = z(N, dtype=torch.long)
        self.need_high = torch.ones(N, dtype=torch.bool, device=dev)
        self.dphase = z(N, dtype=torch.long)
        self.dtimer = z(N)
        self.dump_goal = z(N, 4)
        self.ep_time = z(N)
        self.dumped_ep = z(N)
        self.removed_ep = z(N)
        self.base_p0 = z(N, 3)
        self.fail_reason = z(N, dtype=torch.long)
        self.terrain_source = self._default_source       # (ids) → 지형을 놓는다 (trainer 가 replay 혼합으로 바꾼다)
        self.goal_source = None                           # low 모드 θ_goal (None = 남은 흙 방향 샘플)
        self.entry_weight = 1.0                           # 진입 방위 벌점 배율 (Trainer 커리큘럼이 0 → 1 로, 검증은 1)
        self.pitch_over_weight = 1.0                      # 2° 넘는 피치 벌점 배율 (Trainer 커리큘럼 200 → 300 반복, 검증은 1)
        self.start_cab_source = None                      # (ids) → 시작 선회각 (None = 랜덤)
        self.tip_force = z(N, 3)
        self._last_wrench = (z(N, 3), z(N, 3), z(N, 3))
        self._tau = z(N, 4)
        self.q_prev = z(N, 4)                             # 직전 제어 step 관절각 (ω_t)
        self.omega = z(N, 4)                              # 직전 제어 step 동안의 관절 각속도 (규칙 배토 선회 앞섬)
        self.on_continue = None                           # 이어 파기로 다음 스쿱을 시작한 env 를 알려 받는 함수 (ids) — 검증 지형 모으기
        self.clearance = torch.full((N,), float("inf"), device=dev)   # 버킷–밑 땅 거리 (배토 중 갱신)
        self.clearance_ahead = self.clearance.clone()
        self._n_ctrl = 0
        self._tick = 0                                     # 누적 물리 tick (흙 갱신 예약 — soil_every)
        self.dump_fail = z(N, dtype=torch.bool)            # 이번 사이클 배토 실패 (도착 못 함·덜 쏟음)
        self.cycle_ship0 = z(N)                            # 사이클 시작 때 실어 보낸 흙 (작업별 보상 비교용)
        self._dump_new = z(N, dtype=torch.bool)            # 이번 step 에 배토로 들어온 env
        self._dpose = z(N, 5)                              # 배토 자세 캐시 (boom, stick, bucket, az, α)
        self._dpose_ok = z(N, dtype=torch.bool)
        self._dpose_step = -1
        common = cfg.reward_low.mode == "common" or cfg.reward_high.mode == "common"
        self._grading = _GradingReward(self.terrain, cfg) if common and cfg.error.norm == "squared" else None
        self.reset_all()

    # ─────────────────────────── 리셋 ───────────────────────────
    def _default_source(self, ids):
        self.terrain.generate_cut(ids)

    def _rand(self, *shape, lo=0.0, hi=1.0):
        return (lo + (hi - lo) * torch.rand(*shape, generator=self.gen)).to(self.device)

    def ready_pose(self, ids, cab: torch.Tensor, jitter: bool = True) -> torch.Tensor:
        """작업 방향은 흙 시작 거리에 맞춰 팔을 뻗고, 트럭 방향은 실제 배토가 끝난 자세(규칙 배토 D_CLOSE 목표 — 실을 때 피치로
        트럭 중앙 위, 버킷이 벽 위끝 + clearance_m 위)에서 시작한다 (12-15 검토: 예전 준비 자세는 날끝 ≈ 93 mm 로 트럭 테두리
        120 mm 보다 낮아, 관측엔 없는 트럭 벽에 걸려 선회가 최대 40° 뒤처졌다 — 71/256)."""
        m = len(ids)
        j = 1.0 if jitter else 0.0
        dr = j * self._rand(m, lo=-0.06, hi=0.06)
        r = 0.40 + dr
        zz = 0.25 + j * self._rand(m, lo=-0.04, hi=0.04)
        pitch = 1.3 + j * self._rand(m, lo=-0.25, hi=0.25)
        t = self.terrain
        yaw = t.yaw0[ids]
        truck = wrap(cab + yaw - t.box_az[ids]).abs() <= 1e-5
        if bool(truck.any()):
            # 리셋할 차체(수평, 원점, yaw0)로 배토 자세를 푼다. 선회각은 받은 cab (= 트럭 방위) 그대로
            k = torch.nonzero(truck).flatten()
            q3_dump, _, _ = self._dump_pose(ids[k], torch.zeros(len(k), 3, device=self.device), rot_z(yaw[k]))
            q3_dump = torch.maximum(torch.minimum(q3_dump, self.valves.hi[:3]), self.valves.lo[:3])   # 배토 목표와 같은 한계
        if t.cfg.soil_clear_r_m > 0.35:
            # 고정 검증·이어 파기도 실제 시작 선회각으로 구분한다. grid에서는 차체 yaw가 바뀐다.
            yaw = t.yaw0[ids]
            work = wrap(cab + yaw - t.box_az[ids]).abs() > 1e-5
            # 예전 흙 경계 35 cm → 피벗 40 cm의 간격을 유지한다. 지터를 줘도 경계 안으로는 가지 않는다.
            r = torch.where(work, t.cfg.soil_clear_r_m + 0.05 + dr * (0.05 / 0.06), r)
            # 더미나 트럭 벽에 겹치지 않게 버킷 폭 전체에 최소 5 mm의 여유를 둔다.
            q = torch.cat([self.arm.ik_pivot(r, zz, pitch), cab[:, None]], -1)
            fr = self.arm.fk(q, base_R=rot_z(yaw))
            lift = torch.relu(0.005 - t.bucket_clearance(fr, ids))
            zz = torch.where(work, zz + lift, zz)
        q3 = self.arm.ik_pivot(r, zz, pitch)
        if bool(truck.any()):
            q3 = q3.clone()
            q3[k] = q3_dump
        return torch.cat([q3, cab[:, None]], -1)

    def soil_sectors(self, ids):
        """후보 방위 θ_k (±goal_max_deg, 1° 간격, 하부 차체 좌표) [K] 와 각 θ_k ± goal_soil_half_deg 부채꼴
        (선회축 low_r_min_m ~ low_r_max_m) 안 남은 흙 부피 L [m, K]."""
        t, lt = self.terrain, self.cfg.low_task
        gm, step = math.radians(lt.goal_max_deg), math.radians(1.0)
        K = int(round(2 * gm / step)) + 1
        hw = int(round(lt.goal_soil_half_deg))
        soil = (torch.relu(t.h[ids] - t.design[ids]) * ~t.blocked[ids]) * t.area * 1e3      # 칸별 L
        ax, yaw = self.swing_axis_xy()[ids], self.base_yaw()[ids]
        dx, dy = t.X[None] - ax[:, 0, None, None], t.Y[None] - ax[:, 1, None, None]
        r = torch.hypot(dx, dy)
        az = wrap(torch.atan2(dy, dx) - yaw[:, None, None])
        lo = -gm - hw * step - step / 2
        nb = K + 2 * hw
        b = torch.floor((az - lo) / step).long()
        ok = (r >= self.cfg.terrain.low_r_min_m) & (r <= self.cfg.terrain.low_r_max_m) & (b >= 0) & (b < nb)
        hist = torch.zeros(len(ids), nb, device=soil.device).scatter_add_(
            1, b.clamp(0, nb - 1).flatten(1), (soil * ok).flatten(1))
        cs = torch.cat([torch.zeros(len(ids), 1, device=soil.device), hist.cumsum(1)], 1)
        k = torch.arange(K, device=soil.device)
        return -gm + k.float() * step, cs[:, k + 2 * hw + 1] - cs[:, k]

    def soil_goal(self, ids, u: torch.Tensor):
        """흙 있는 방위(soil_sectors ≥ goal_soil_min_l) 중 u ∈ [0, 1) 분위의 것 [m] 과 그런 방위가 있었나 [m] bool."""
        th, L = self.soil_sectors(ids)
        ok = L >= self.cfg.low_task.goal_soil_min_l
        n = ok.sum(1)
        pick = torch.floor(u.to(L.device) * n).long().clamp(max=(n - 1).clamp(min=0))
        hit = ok & ((ok.long().cumsum(1) - 1) == pick[:, None])
        return th[hit.float().argmax(1)], n > 0

    def sample_goal(self, ids) -> torch.Tensor:
        """[SPEC Step 1] 남은 흙 방향 주변 θ_goal: 남은 흙(ΔH⁺·칸 넓이)에 비례해 칸 하나를 뽑아 그 방위 + N(0, σ).
        low_task.goal_uniform_prob 확률로는 ±goal_max_deg 에서 고르게 (12-10 — 흙 쪽이 아닌 지시도 따르게)."""
        t = self.terrain
        w = (torch.relu(t.h[ids] - t.design[ids]) * ~t.blocked[ids]).flatten(1)
        none = w.sum(1) <= 0
        w = torch.where(none[:, None], torch.ones_like(w), w)
        k = torch.multinomial(w.cpu(), 1, generator=self.gen)[:, 0].to(self.device)
        x, y = t.X.flatten()[k], t.Y.flatten()[k]
        sig = math.radians(self.cfg.low_task.goal_sigma_deg)
        th = self.az_in_base(x, y, ids) + sig * torch.randn(len(ids), generator=self.gen).to(self.device)
        gm = math.radians(self.cfg.low_task.goal_max_deg)
        p = self.cfg.low_task.goal_uniform_prob
        if p > 0:
            uni = torch.rand(len(ids), generator=self.gen).to(self.device) < p
            th = torch.where(uni, self._rand(len(ids), lo=-gm, hi=gm), th)
        th = torch.clamp(wrap(th), -gm, gm)
        if self.cfg.low_task.goal_soil_only:              # 빈 땅 지시는 흙 있는 방위에서 고르게 다시 (12-11)
            tk, L = self.soil_sectors(ids)
            k = torch.round((th - tk[0]) / (tk[1] - tk[0])).long().clamp(0, len(tk) - 1)
            empty = L.gather(1, k[:, None])[:, 0] < self.cfg.low_task.goal_soil_min_l
            if bool(empty.any()):
                alt, has = self.soil_goal(ids, torch.rand(len(ids), generator=self.gen))
                th = torch.where(empty & has, alt, th)
        return th

    def reset_envs(self, ids: torch.Tensor, new_terrain: bool = True):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        if len(ids) == 0:
            return
        if new_terrain:
            self.terrain_source(ids)
        t = self.terrain
        m = len(ids)
        lt = self.cfg.low_task
        gm = math.radians(lt.goal_max_deg)
        near = torch.rand(m, generator=self.gen).to(self.device) < lt.start_near_dump_prob
        # 선회각은 하부 좌표: 트럭 방위 − 차체 시작 yaw (예전 흙은 yaw 0, grid 는 트럭 방위 무작위를 yaw 로 낸다)
        cab = torch.where(near, wrap(t.box_az[ids] - t.yaw0[ids]), self._rand(m, lo=-gm, hi=gm))
        if self.start_cab_source is not None:              # 고정 검증 사례: 사례마다 정해 둔 시작 선회각
            cab = self.start_cab_source(ids).to(self.device)
        q0 = self.ready_pose(ids, cab, jitter=self.valves.randomize)
        self.machine.reset(ids, q0, t.yaw0[ids])
        self.valves.reset(ids, q0)
        t.reset_bucket(ids)
        self.phase[ids] = LOW
        self.hist[ids] = 0.0
        self.prev_action[ids] = 0.0
        self.q_prev[ids] = self.machine.q[ids]
        self.omega[ids] = 0.0
        for w in self._last_wrench:                       # 직전 에피소드 흙 힘이 다음 흙 계산 전 물리에 걸리지 않게
            w[ids] = 0.0
        self._tau[ids] = 0.0
        self.scoop_steps[ids] = 0
        self.entered[ids] = False
        self._graded_exit[ids] = False
        self.entry_gerr[ids] = float("nan")
        self.cycle_t[ids] = 0.0
        self.scoop_idx[ids] = 0
        self.stall[ids] = 0
        self.ep_time[ids] = 0.0
        self.dumped_ep[ids] = 0.0
        self.removed_ep[ids] = 0.0
        self.fail_reason[ids] = 0
        self.dump_fail[ids] = False
        self.cycle_ship0[ids] = t.shipped_m3[ids]
        E = t.error()
        self.E[ids] = E[ids]
        self.E_prev[ids] = E[ids]
        self.cycle_E0[ids] = E[ids]
        self.base_p0[ids] = self.machine.base_p[ids]
        if self.mode == "low":
            self.goal[ids] = self.goal_source(ids) if self.goal_source is not None else self.sample_goal(ids)
            self.need_high[ids] = False
        else:
            self.need_high[ids] = True

    def next_scoop_in_place(self, ids):
        """low 모드: 지형·자세·버킷을 그대로 두고 새 지시로 다음 스쿱 (빈 버킷 이탈 — hrl 의 배토 건너뛰기와 같은 시작 상태)."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        if len(ids) == 0:
            return
        self.scoop_steps[ids] = 0
        self.entered[ids] = False
        self._graded_exit[ids] = False
        self.entry_gerr[ids] = float("nan")
        self.cycle_E0[ids] = self.E[ids]
        self.cycle_t[ids] = 0.0
        self.goal[ids] = self.goal_source(ids) if self.goal_source is not None else self.sample_goal(ids)
        self.need_high[ids] = False

    def _continue_masks(self, done, out, info, fail):
        """low 모드에서 스쿱이 끝난 env 를 셋으로 나눈다 → (keep, cont). 나머지(done & ~keep & ~cont)는 새 지형.
          keep = 빈 버킷(dump.min_fill 미만) 정상 이탈 → 지형·자세 그대로 새 지시 (low_task.empty_exit_continue — hrl 배토 건너뛰기)
          cont = 흙을 담은 정상 이탈 → 확률 low_task.continue_terrain 로 같은 지형, 준비 자세에서 다음 스쿱
        정상 이탈은 빈 버킷이어도 이 지형의 스쿱 수·연속 무진전(ΔE ≤ stall_eps — 평탄화 성공 이탈은 진전, 12-15)에 세고, 완수
        (작업 구역 RMSE·구역 밖 흙) · high_task.max_scoops · stall_scoops 면 새 지형 (12-13 사용자 — 예전엔 빈 버킷 이탈이 계수기를
        안 거쳐 흙이 거의 없는 지형에 검증 리셋(≤ 50 반복)까지 머물렀다). 실패·시간 초과는 늘 새 지형."""
        lt, ht = self.cfg.low_task, self.cfg.high_task
        z = torch.zeros_like(done)
        ex = done & out["low_exit"] & ~fail
        if not bool(ex.any()):
            return z, z
        empty = ex & (info["fill"] < self.cfg.dump.min_fill) if (lt.empty_exit_continue and self.cfg.dump.min_fill > 0) else z
        loaded = ex & ~empty
        # 이 지형의 스쿱 수·연속 무진전 (low 모드에선 hrl 계수기를 이 용도로 쓴다 — 새 지형이면 reset_envs 가 0 으로)
        self.scoop_idx = torch.where(ex, self.scoop_idx + 1, self.scoop_idx)
        progress = ((self.cycle_E0 - self.E) > ht.stall_eps) | self._graded_exit   # 평탄화 성공도 진전 (12-15)
        self.stall = torch.where(ex, torch.where(progress, torch.zeros_like(self.stall), self.stall + 1), self.stall)
        finished = (info["rmse"] <= ht.done_rmse_m) & (info["outside_m3"] <= ht.done_outside_m3)
        alive = ~finished & (self.scoop_idx < ht.max_scoops) & (self.stall < ht.stall_scoops)
        p = lt.continue_terrain
        lucky = (torch.rand(self.N, generator=self.gen).to(self.device) < p) if p > 0 else z
        return empty & alive, loaded & alive & lucky

    def continue_terrain(self, ids):
        """같은 지형에서 다음 스쿱: 버킷 흙은 실어 보낸 것으로 세고 리셋 때처럼 준비 자세·새 지시 (지형·지형 계수기는 그대로)."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        if len(ids) == 0:
            return
        self.terrain.ship_bucket(ids)
        n, st = self.scoop_idx[ids].clone(), self.stall[ids].clone()
        self.reset_envs(ids, new_terrain=False)
        self.scoop_idx[ids], self.stall[ids] = n, st
        if self.on_continue is not None:
            self.on_continue(ids)

    def hold_low_state(self) -> dict:
        """low 모드 학습 상태 (지형 전부 + 이 지형 계수기) — 검증이 env 를 빌려 쓰기 전에 (12-13 사용자: 예전엔 검증마다 모든 env 를
        새 지형으로 리셋해 이어 파기 줄기가 50 반복(≈ 160 s)에서 끊겼다)."""
        return {"terrain": self.terrain.hold_state(), "scoop_idx": self.scoop_idx.clone(), "stall": self.stall.clone()}

    def resume_low_state(self, held: dict):
        """hold_low_state 되살리기: 지형·계수기 그대로, 버킷 흙은 실어 보낸 것으로 세고 준비 자세·새 지시 (이어 파기와 같은 시작)."""
        self.terrain.resume_state(held["terrain"])
        ids = torch.arange(self.N, device=self.device)
        self.terrain.ship_bucket(ids)
        self.reset_envs(ids, new_terrain=False)
        self.scoop_idx.copy_(held["scoop_idx"])
        self.stall.copy_(held["stall"])

    def reset_all(self, mode: str | None = None):
        if mode is not None:
            self.mode = mode
        self.reset_envs(torch.arange(self.N, device=self.device))

    def set_goal(self, ids, theta: torch.Tensor):
        """상위 정책 행동 θ_goal 을 넣는다 (선회는 잠그지 않는다 — 하위 나침반 상태로만)."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        gm = math.radians(self.cfg.low_task.goal_max_deg)
        self.goal[ids] = torch.clamp(theta, -gm, gm)
        self.need_high[ids] = False
        self.cycle_E0[ids] = self.E[ids]
        self.cycle_t[ids] = 0.0
        self.cycle_ship0[ids] = self.terrain.shipped_m3[ids]
        self.phase[ids] = LOW
        self.scoop_steps[ids] = 0
        self.entered[ids] = False
        self._graded_exit[ids] = False
        self.entry_gerr[ids] = float("nan")

    # ─────────────────────────── 차체(하부) 좌표 ───────────────────────────
    def base_yaw(self) -> torch.Tensor:
        R = self.machine.base_R
        return torch.atan2(R[:, 1, 0], R[:, 0, 0])

    def swing_axis_xy(self) -> torch.Tensor:
        """선회축의 world xy [N,2] (자유 차체가 밀려도 따라간다)."""
        m = self.machine
        return (m.base_p + (m.base_R @ self.arm.p_cab))[:, :2]

    def az_in_base(self, x: torch.Tensor, y: torch.Tensor, ids=None) -> torch.Tensor:
        """world 점 (x, y) [m,…] 의 선회축 기준 방위를 하부 차체 좌표로 (q_swing·θ_goal 과 같은 좌표)."""
        ax = self.swing_axis_xy() if ids is None else self.swing_axis_xy()[ids]
        yaw = self.base_yaw() if ids is None else self.base_yaw()[ids]
        shp = (-1,) + (1,) * (x.dim() - 1)
        return wrap(torch.atan2(y - ax[:, 1].view(shp), x - ax[:, 0].view(shp)) - yaw.view(shp))

    def box_in_base(self, ids=None):
        """덤프트럭 중심의 (반경, 하부 좌표 방위) — 실제 차체 자세 기준."""
        t = self.terrain
        c = t.box_c if ids is None else t.box_c[ids]
        ax = self.swing_axis_xy() if ids is None else self.swing_axis_xy()[ids]
        return (c - ax).norm(dim=-1), self.az_in_base(c[:, 0], c[:, 1], ids)

    # ─────────────────────────── 관측 ───────────────────────────
    def frames(self):
        m = self.machine
        return self.arm.fk(m.q, m.base_p, m.base_R)

    def _tip_heights(self, fr):
        tip = fr["tip"]
        xy = tip[:, None, :2]
        return tip, self.terrain.sample(self.terrain.h, xy)[:, 0], self.terrain.sample(self.terrain.design, xy)[:, 0]

    def _cab_map(self, ax, cc, sc, zb, k):
        """선회축 중심·캐빈 정면 위·왼쪽이 왼쪽인 전체 지형. 기울기에 따라 높이 기준이 돌아가지 않게 yaw만 적용."""
        t, n = self.terrain, self.cfg.low_task.global_obs_n
        # 원본의 행은 world x, 열은 world y. 출력의 행은 전방 → 후방, 열은 좌 → 우.
        # 원본에서 먼저 평균해 1024개 환경의 원본 해상도 회전 격자를 매 제어 주기마다 만들지 않는다.
        def pooled(field):
            if t.n % n == 0:
                return F.avg_pool2d(field[:, None], t.n // n)
            return F.adaptive_avg_pool2d(field[:, None], (n, n))

        heights = torch.cat([pooled(t.h), pooled(torch.where(t.blocked, t.h, t.design))], 1)
        c, s = cc.flatten(), sc.flatten()
        xy = ax * (2.0 / t.cfg.extent_m)
        transform = torch.stack([-c, -s, xy[:, 1], s, -c, xy[:, 0]], 1).view(self.N, 2, 3)
        grid = F.affine_grid(transform, heights.shape, align_corners=False)
        # 회전한 모서리가 작업장 밖이면 두 채널 모두 기준 평지 z=0. 가장자리 흙이 바깥까지 연장되지 않는다.
        img = F.grid_sample(heights, grid, padding_mode="zeros", align_corners=False)
        img = torch.nan_to_num((img - zb[:, None]) / k)
        # GPU에서는 rollout 저장량을 절반으로 줄인다. 행동 선택과 PPO 재평가가 똑같이 양자화된 맵을 쓴다.
        return img.half() if img.is_cuda else img

    def low_obs(self) -> dict:
        """[SPEC 4.2] map 4 × 32 × 32 (상부 정면 12 시 정렬 전방 크롭) + global_map 2 × 64 × 64 + vec + priv.
        채널: 흙 높이 − 날끝 높이 · 흙 높이 · 목표면 높이 (둘 다 차체 바닥점 기준, 12-11 사용자 — 예전엔 ΔH 한 장) · 버킷이 덮는 칸."""
        cfg, t, m = self.cfg, self.terrain, self.machine
        tc = cfg.terrain
        fr = self.frames()
        tip, _, _ = self._tip_heights(fr)               # 날끝 높이는 맵 채널 1 에만 (벡터엔 안 넣는다 — 사용자 12-10)
        n = tc.low_obs_n
        Rc = fr["R_cab"]
        c = torch.atan2(Rc[:, 1, 0], Rc[:, 0, 0])                      # 상부 정면의 world 방위 (차체 yaw 포함)
        s = tc.low_r_max_m - (torch.arange(n, device=self.device) + 0.5) * (tc.low_r_max_m - tc.low_r_min_m) / n
        lat = tc.low_half_width_m - (torch.arange(n, device=self.device) + 0.5) * (2 * tc.low_half_width_m) / n
        S, L = torch.meshgrid(s, lat, indexing="ij")                    # 행 = 먼 쪽(위) → 가까운 쪽, 열 = 왼쪽 → 오른쪽
        cc, sc = torch.cos(c)[:, None, None], torch.sin(c)[:, None, None]
        ax = fr["cab"][:, :2]                                           # 선회축
        X = ax[:, 0, None, None] + S * cc - L * sc
        Y = ax[:, 1, None, None] + S * sc + L * cc
        xy = torch.stack([X, Y], -1).view(self.N, -1, 2)
        hc = t.sample(t.h, xy).view(self.N, n, n)
        hd = t.sample(t.design, xy).view(self.N, n, n)
        # 채널 3: 버킷(양 끝 폭 포함)이 덮는 칸
        R, pb = fr["R_bucket"], fr["bucket_pin"]
        ay = R[:, :, 1]
        ah = torch.stack([torch.cos(c), torch.sin(c), torch.zeros_like(c)], -1)
        P = self.arm.bucket_to_world(fr, self.arm.poly)
        sp = ((P - pb[:, None]) * ah[:, None]).sum(-1)
        rx, ry = X - pb[:, 0, None, None], Y - pb[:, 1, None, None]
        sb = rx * ah[:, 0, None, None] + ry * ah[:, 1, None, None]
        yb = rx * ay[:, 0, None, None] + ry * ay[:, 1, None, None]
        mask = ((sb >= sp.min(1).values[:, None, None]) & (sb <= sp.max(1).values[:, None, None])
                & (yb.abs() <= self.arm.width / 2)).float()
        k = cfg.low_net.map_scale_m
        zb = m.base_p[:, 2, None, None]                                  # 차체 바닥점 높이 (선회축이 지면과 만나는 점)
        img = torch.stack([(hc - tip[:, 2, None, None]) / k, (hc - zb) / k, (hd - zb) / k, mask], 1)
        lo, hi = self.valves.lo, self.valves.hi
        # 절대 선회각은 low_task.obs_abs_swing 일 때만 (12-10 기본 끔 — 방향은 Δθ_goal 로만. 선회 각속도는 아래 qd 에 남는다)
        qn = torch.stack(([wrap(m.q[:, CAB]) / math.pi] if self.cfg.low_task.obs_abs_swing else [])
                         + [2 * (m.q[:, j] - lo[j]) / (hi[j] - lo[j]) - 1 for j in (BOOM, STICK, BUCKET)], -1)
        # [SPEC 4.2] 실제 각속도 ω_t = (q_t − q_{t−1}) / Δt (제어 주기 0.05 s)
        omega = (m.q - self.q_prev) / self.ctrl_dt
        qd = omega[:, [CAB, BOOM, STICK, BUCKET]] / self.valves.v_max[[CAB, BOOM, STICK, BUCKET]]
        dgoal = wrap(self.goal - m.q[:, CAB])
        # IMU (사용자 12-09: 연구실 IMU) — 차체 피치·롤 [rad], 선택적 측정 잡음
        roll, pitch = roll_pitch(m.base_R)
        sd = math.radians(self.cfg.low_task.imu_noise_deg)
        if sd > 0:
            roll = roll + sd * torch.randn_like(roll)
            pitch = pitch + sd * torch.randn_like(pitch)
        lt = self.cfg.low_task
        # vec 14 = Δθ_goal 1 · 관절각 3 (붐·암·버킷, obs_abs_swing 이면 + 선회 = 15) · 각속도 4 · a_{t−1} 4 · IMU 피치·롤 2.
        # Δθ_goal = wrap(θ_goal − q_swing) ∈ (−π, π]: 부호가 도는 방향(+ = 반시계, 위에서 볼 때), 크기가 남은 각 (짧은 쪽).
        # 명세서 4.2 의 두 수직 간격(날끝 − 땅, 날끝 − 목표면)은 사용자 결정(12-10)으로 actor·critic 모두에서 뺐다 (맵 채널 1·2 엔 그대로).
        vec = torch.cat([dgoal[:, None], qn, qd.clamp(-3, 3), self.hist,
                         torch.stack([pitch, roll], -1) / math.radians(lt.tilt_limit_deg)], -1)
        # ⚠️ actor 에는 적재량(fill)을 넣지 않는다 — fill 은 정상 이탈 때 한 번만 계산해 보상에만 쓴다.
        priv = self.critic_priv(fr)
        obs = {"map": torch.nan_to_num(img), "vec": torch.nan_to_num(vec), "priv": torch.nan_to_num(priv)}
        if lt.global_obs_n:
            obs["global_map"] = self._cab_map(ax, cc, sc, zb, k)
        return obs

    def critic_priv(self, fr) -> torch.Tensor:
        """[SPEC 5.1.4 · 사용자 12-09] 비대칭 Critic 전용 정답 [N,11]:
        토양 물성 정답 5 (밀도·점착력·마찰각·안식각·부피팽창) · 실시간 3 축 흙 반력 3 (버킷에 걸린 힘, 상부(cab) 좌표 x 앞·y 옆·z 위,
        ÷ 50 N) · 실시간 버킷 적재량 1 (÷ 평적 용량) · 차체 밀림 속도 2 (하부 좌표 x·y, ÷ 0.05 m/s)."""
        t, m = self.terrain, self.machine
        Fw = (t.last or {}).get("force", torch.zeros(self.N, 3, device=self.device))
        F_cab = (fr["R_cab"].transpose(1, 2) @ Fw.unsqueeze(-1)).squeeze(-1) / 50.0
        v_base = (m.base_R.transpose(1, 2) @ m.base_v.unsqueeze(-1)).squeeze(-1)[:, :2] / 0.05
        return torch.cat([t.soil.privileged(), F_cab, (t.load / t.cap_struck)[:, None], v_base], -1)

    def high_obs(self) -> dict:
        """[SPEC 4.1] 전체 높이맵 2 × 64 × 64 = 흙 높이 · 목표면 높이 (차체 바닥점 기준, 하부 차체 고정 좌표, 클리핑 없음;
        12-11 사용자 — 예전엔 ΔH 한 장. 트럭 자리는 목표면 = 흙 높이라 차이 0) + [q_swing, θ_dump]."""
        t = self.terrain
        f = t.cfg.grid_n // self.cfg.terrain.high_obs_n
        design = torch.where(t.blocked, t.h, t.design)
        # 하부 차체 고정 좌표 격자 (원본 해상도) → world 로 옮겨 표본 → 평균 풀링. 차체가 원점·yaw 0 이면 원본 격자와 같다.
        yaw = self.base_yaw()
        cy, sy = torch.cos(yaw)[:, None, None], torch.sin(yaw)[:, None, None]
        o = self.machine.base_p[:, :2]
        Xw = o[:, 0, None, None] + t.X[None] * cy - t.Y[None] * sy
        Yw = o[:, 1, None, None] + t.X[None] * sy + t.Y[None] * cy
        pts = torch.stack([Xw, Yw], -1).view(self.N, -1, 2)
        zb = self.machine.base_p[:, 2, None, None]
        hb = t.sample(t.h, pts).view(self.N, t.n, t.n) - zb
        db = t.sample(design, pts).view(self.N, t.n, t.n) - zb
        img = F.avg_pool2d(torch.stack([hb, db], 1), f) / self.cfg.high_net.map_scale_m
        _, az_box = self.box_in_base()
        vec = torch.stack([wrap(self.machine.q[:, CAB]) / math.pi, az_box / math.pi], -1)
        # 상위 Critic 정답 = 토양 물성 5 개만 (사용자 12-10). 반력·적재량·밀림 속도는 스쿱 중에만 뜻이 있고, 상위가 결정하는
        # 순간(배토 뒤 버킷이 공중·빈 채·차체 정지)엔 늘 ≈ 0 이라 정보가 없다 — 하위 Critic 에만 넣는다.
        priv = self.terrain.soil.privileged()
        return {"map": torch.nan_to_num(img), "vec": torch.nan_to_num(vec), "priv": torch.nan_to_num(priv)}

    def obs_dims(self) -> dict:
        lo, hi = self.low_obs(), self.high_obs()
        return {"low": {k: tuple(v.shape[1:]) for k, v in lo.items()},
                "high": {k: tuple(v.shape[1:]) for k, v in hi.items()}}

    # ─────────────────────────── 규칙/IK 배토 ───────────────────────────
    def _dump_pose(self, ids, pb=None, Rb=None):
        """덤프트럭 중앙에 쏟는 자세 (IK, 선회 제외) [m,3] 와 그때 버킷 절대 피치 (실을 때·쏟을 때).
        pb·Rb = 차체 자세 (없으면 지금 실측 — 리셋 자세처럼 아직 놓지 않은 차체로도 푼다).

        쏟을 때(open_pitch) 입술 가운데가 상자 중심(반경 R_dump) 위에 오게 피벗 반경을 정하고, 피벗 높이는 실을 때 → 쏟을 때
        피치를 훑는 동안 버킷 최저점이 상자 벽 위끝(앞 벽 + front_extra_h) + clearance_m 위가 되게 정한다."""
        d, t, arm = self.cfg.dump, self.terrain, self.arm

        m_ = self.machine
        Rb = m_.base_R[ids] if Rb is None else Rb
        pb = m_.base_p[ids] if pb is None else pb
        # 트럭 중심(벽 위끝 높이)을 하부 차체 좌표로 → 팔 방위 az·수평 거리 r_c·높이 z_w (하부 좌표의 '위' 기준)
        c3 = torch.cat([t.box_c[ids], torch.full((len(ids), 1), float(t.box_wall_top), device=self.device)], -1)
        cb = (Rb.transpose(1, 2) @ (c3 - pb).unsqueeze(-1)).squeeze(-1) - self.arm.p_cab
        az_box = torch.atan2(cb[:, 1], cb[:, 0])
        r_c = cb[:, :2].norm(dim=-1)
        # 이 방위의 팔이 world 에서 위로 기운 각 α: world 피치 φ_w = 하부 좌표 피치 φ_b − α → φ_b = φ_w + α
        dirw = (Rb @ torch.stack([torch.cos(az_box), torch.sin(az_box), torch.zeros_like(az_box)], -1).unsqueeze(-1))
        alpha = torch.asin(dirw[:, 2, 0].clamp(-1, 1))
        lip = arm.lip.mean(0)
        po = d.open_pitch_rad + alpha                                  # [m]
        dr_lip = lip[0] * torch.cos(po) + lip[1] * torch.sin(po)
        sweep = torch.linspace(0.0, 1.0, 24, device=self.device)
        ps = (d.open_pitch_rad + (d.carry_pitch_rad - d.open_pitch_rad) * sweep)[None] + alpha[:, None]   # [m,24] 펴는 도중
        dz = (-arm.poly[None, None, :, 0] * torch.sin(ps)[..., None] + arm.poly[None, None, :, 1] * torch.cos(ps)[..., None])
        low = dz.flatten(1).min(1).values                              # 펴는 동안 버킷 최저점 (피벗 기준)
        r = r_c - dr_lip
        z = cb[:, 2] + d.clearance_m - low
        # 하부 좌표 팔 평면 근사 → world FK 로 고쳐 간다 (차체 기울기에서 입술 중심·최저점 높이를 world 로 맞춘다)
        piv = torch.stack([r * torch.cos(az_box), r * torch.sin(az_box), z], -1)       # 버킷 핀 (선회축 기준 하부 좌표)
        fs = torch.linspace(0.0, 1.0, 9, device=self.device)
        wall = float(t.box_wall_top) + d.clearance_m
        for _ in range(3):
            az_box = torch.atan2(piv[:, 1], piv[:, 0])
            q3 = self.arm.ik_pivot(piv[:, :2].norm(dim=-1), piv[:, 2], d.carry_pitch_rad + alpha)
            q = torch.cat([q3, az_box[:, None]], -1)
            lows, lip_w = [], None
            for f in fs:                                   # 실을 때 → 쏟을 때 (펴는 도중)
                qq = q.clone()
                qq[:, BUCKET] = d.carry_pitch_rad + (d.open_pitch_rad - d.carry_pitch_rad) * f + alpha - q[:, BOOM] - q[:, STICK]
                fr = self.arm.fk(qq, pb, Rb)
                P = self.arm.bucket_to_world(fr, arm.poly)
                side = fr["R_bucket"][:, None, :, 1] * (arm.width / 2)             # 양 옆판 (가드가 재는 것과 같게)
                lows.append(torch.cat([P + side, P - side], 1)[..., 2].min(1).values)
            lip_w = self.arm.bucket_to_world(fr, lip[None])[:, 0]
            dw = torch.stack([t.box_c[ids, 0] - lip_w[:, 0], t.box_c[ids, 1] - lip_w[:, 1],
                              wall - torch.stack(lows).min(0).values], -1)
            piv = piv + (Rb.transpose(1, 2) @ dw.unsqueeze(-1)).squeeze(-1)
        az_box = torch.atan2(piv[:, 1], piv[:, 0])
        q3 = self.arm.ik_pivot(piv[:, :2].norm(dim=-1), piv[:, 2], d.carry_pitch_rad + alpha)
        return q3, az_box, alpha

    def _arm_alpha(self, ids, cab: torch.Tensor) -> torch.Tensor:
        """하부 좌표 선회각 cab 방향의 팔이 world 에서 위로 기운 각 [m] (world 피치 = 하부 좌표 피치 − α)."""
        Rb = self.machine.base_R[ids]
        d = Rb @ torch.stack([torch.cos(cab), torch.sin(cab), torch.zeros_like(cab)], -1).unsqueeze(-1)
        return torch.asin(d[:, 2, 0].clamp(-1, 1))

    def _dump_pose_cached(self, ids):
        """제어 step 마다 한 번 계산한 배토 자세 (물리 step 마다 FK 반복을 하지 않게)."""
        if self._dpose_step != self._n_ctrl:
            self._dpose_ok[:] = False
            self._dpose_step = self._n_ctrl
        need = ids[~self._dpose_ok[ids]]
        if len(need):
            q3, az, al = self._dump_pose(need)
            self._dpose[need] = torch.cat([q3, az[:, None], al[:, None]], -1)
            self._dpose_ok[need] = True
        v = self._dpose[ids]
        return v[:, :3], v[:, 3], v[:, 4]

    def _dump_targets(self, ids):
        """배토 단계별 관절 목표 [m,4] (boom, stick, bucket, cab). 버킷 바닥과 땅 사이 10 cm 는 _dump_action 이 지킨다."""
        d, m, t = self.cfg.dump, self.machine, self.terrain
        q = m.q[ids]
        ph = self.dphase[ids]
        q3, az_box, alpha = self._dump_pose_cached(ids)
        cab_t = q[:, CAB] + wrap(az_box - q[:, CAB])
        reach = torch.cat([q3, cab_t[:, None]], -1)
        # D_LIFT: 버킷을 말아 쥐고(실을 때 피치) 붐을 올린다 (붐은 간격 가드가 정한다)
        lift = q.clone()
        alpha_now = self._arm_alpha(ids, q[:, CAB])                     # 들기·선회 중엔 지금 팔 방향의 기울기
        lift[:, BUCKET] = d.carry_pitch_rad + alpha_now - q[:, BOOM] - q[:, STICK]
        lift[:, BOOM] = torch.minimum(q[:, BOOM], reach[:, BOOM])
        sw = lift.clone()
        sw[:, CAB] = cab_t
        op = reach.clone()
        op[:, BUCKET] = d.open_pitch_rad + alpha - reach[:, BOOM] - reach[:, STICK]
        goal = torch.where((ph == D_LIFT)[:, None], lift, q)
        goal = torch.where((ph == D_SWING)[:, None], sw, goal)
        goal = torch.where((ph == D_REACH)[:, None], reach, goal)
        goal = torch.where((ph == D_OPEN)[:, None], op, goal)
        goal = torch.where((ph >= D_CLOSE)[:, None], reach, goal)
        lo, hi = self.valves.lo, self.valves.hi
        return torch.maximum(torch.minimum(goal, hi), lo)

    def _dump_action(self, ids) -> torch.Tensor:
        """규칙 제어: 관절 P 제어 → 밸브 비율 (명세서 행동 순서 [swing, boom, arm, bucket]).
        [사용자 12-09] 버킷과 그 밑 땅(상자 위면 상자 벽 위끝)의 거리가 clearance_m 보다 작으면 선회·암·버킷은 멈추고
        붐만 올린다 → 땅·상자와 부딪히지 않는다."""
        d = self.cfg.dump
        goal = self._dump_targets(ids)
        self.dump_goal[ids] = goal
        err = goal - self.machine.q[ids]
        if d.swing_lead > 0:                                                # 선회: 멈출 때까지 더 갈 각을 미리 뺀다 (지나침 → 되돌림 왕복 막기)
            err[:, CAB] = err[:, CAB] - d.swing_lead * self.valves.slew_stop_s * self.omega[ids, CAB]
        mag = torch.clamp(d.kp * err.abs() + d.min_cmd, max=1.0)       # P + 최소 명령 (밸브 데드존 넘기)
        a = torch.where(err.abs() > 0.5 * d.tol_rad, torch.sign(err) * mag, torch.zeros_like(err))
        low_clear = torch.minimum(self.clearance[ids], self.clearance_ahead[ids]) < d.clearance_m + d.guard_margin_m
        guard = torch.zeros_like(a)
        guard[:, BOOM] = -1.0                                               # 붐 − = 올림
        lifting = self.dphase[ids] == D_LIFT                                # 들 때는 버킷을 함께 말아 흙을 쥔다
        guard[:, BUCKET] = torch.where(lifting, a[:, BUCKET], guard[:, BUCKET])
        a = torch.where(low_clear[:, None], guard, a)                        # 펴는 중에도 (입술이 내려간다)
        return a[:, [CAB, BOOM, STICK, BUCKET]]

    def _lock_transport_load(self, fr):
        """트럭 위의 실제 IK 배토 자세까지 적재량을 고정한다. D_OPEN 시작 시점에는 아직 버킷이 접혀 있다."""
        t = self.terrain
        lip = self.arm.bucket_to_world(fr, self.arm.lip)
        side = fr["R_bucket"][:, None, :, 1] * (self.arm.width / 2)
        corners = torch.cat([lip + side, lip - side], dim=1)
        u, v = t.box_frame(corners[..., :2])
        over_bed = ((u.abs() <= t.box_half_in[0] - 0.03) & (v.abs() <= t.box_half_in[1])
                    & (corners[..., 2] >= t.box_wall_top)).all(1)
        opened = (self.dump_goal[:, BUCKET] - self.machine.q[:, BUCKET]).abs() < self.cfg.dump.tol_rad
        carrying = (self.dphase < D_OPEN) | ((self.dphase == D_OPEN) & ~(over_bed & opened))
        t.load_locked.copy_((self.phase == DUMP) & carrying)

    def _dump_advance(self):
        """배토 단계 넘기기 (목표 도달 또는 단계 제한 시간). 끝나면 덤프트럭 흙을 리셋 (실어 보냄)."""
        ids = torch.nonzero((self.phase == DUMP) & ~self._dump_new).flatten()      # 이번 step 에 들어온 env 는 다음부터
        if len(ids) == 0:
            z = torch.zeros(self.N, dtype=torch.bool, device=self.device)
            return z, z.clone()
        d = self.cfg.dump
        self.dtimer[ids] += self.ctrl_dt
        err = (self.dump_goal[ids] - self.machine.q[ids]).abs()
        ph = self.dphase[ids]
        t = self.terrain
        clear_ok = torch.minimum(self.clearance[ids], self.clearance_ahead[ids]) >= d.clearance_m
        joints_ok = (err.max(1).values < d.tol_rad) & clear_ok
        lift_ok = (ph == D_LIFT) & clear_ok & (err[:, BUCKET] < d.tol_rad)
        # 펴기 전 확인: 지금 붐·암·선회로 버킷을 펴면 입술 가운데가 트럭 안쪽(가장자리 3 cm 여유) world 위치에 오나
        q_open = self.machine.q[ids].clone()
        _, _, alpha = self._dump_pose_cached(ids)
        q_open[:, BUCKET] = d.open_pitch_rad + alpha - q_open[:, BOOM] - q_open[:, STICK]
        m_ = self.machine
        fr_o = self.arm.fk(q_open, m_.base_p[ids], m_.base_R[ids])
        lip = self.arm.bucket_to_world(fr_o, self.arm.lip.mean(0)[None])[:, 0]
        az, c = t.box_az[ids], t.box_c[ids]
        du, dv = lip[:, 0] - c[:, 0], lip[:, 1] - c[:, 1]
        u = du * torch.cos(az) + dv * torch.sin(az)
        v = -du * torch.sin(az) + dv * torch.cos(az)
        over_center = (u.abs() <= t.box_half_in[0] - 0.03) & (v.abs() <= t.box_half_in[1] - 0.03)
        reach_ok = (ph == D_REACH) & joints_ok & over_center
        emptied = t.load[ids] < t.empty_m3
        hold = (ph == D_OPEN) & (self.dtimer[ids] >= d.open_hold_s) & emptied
        close_ok = (ph == D_CLOSE) & joints_ok
        timed = self.dtimer[ids] >= d.phase_timeout_s
        other = (ph == D_SWING) & joints_ok
        nxt = lift_ok | other | reach_ok | hold | close_ok
        # 제한 시간 안에 도착·간격 확보·다 쏟기·되접기를 못 하면 배토 실패 (사이클 실패 — 정상 출하로 세지 않는다). 도달이 먼저.
        failed = timed & ~nxt
        self.dphase[ids] = torch.where(nxt, ph + 1, ph)
        self.dtimer[ids] = torch.where(nxt, torch.zeros_like(self.dtimer[ids]), self.dtimer[ids])
        done = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        done[ids] = self.dphase[ids] >= D_DONE
        dfail = torch.zeros_like(done)
        dfail[ids] = failed
        if bool(done.any()):
            t.reset_truck(done)                                             # [사용자 12-09] 덤프 끝 → 트럭 흙 리셋
        return done, dfail

    # ─────────────────────────── step ───────────────────────────
    def step(self, low_action: torch.Tensor) -> StepOut:
        cfg, t, mch, N, dev = self.cfg, self.terrain, self.machine, self.N, self.device
        a = torch.clamp(torch.nan_to_num(low_action), -1.0, 1.0)
        low_active = self.phase == LOW
        # 제자리 재시작·지형 전이·상위의 새 지시 모두 스쿱 첫 제어 주기부터 다시 센다.
        self._graded_m3.masked_fill_(self.scoop_steps == 0, 0.0)
        # 첫 밀기 직전의 지형 오차를 고정해 놓는다.
        self._pre_grade_E.copy_(torch.where(self._graded_m3 == 0, self.E, self._pre_grade_E))
        if self._grading is not None:
            self._grading.begin(self, low_active)
        dump_ids = torch.nonzero(~low_active).flatten()
        self.omega = (self.machine.q - self.q_prev) / self.ctrl_dt
        self.q_prev = self.machine.q.clone()
        act = a.clone()
        soil_on = torch.ones(N, dtype=torch.bool, device=dev)
        for k in range(self.dec):
            fr = self.frames()
            if len(dump_ids):
                self.clearance = self.terrain.bucket_clearance(fr)
                # 미리 보기: 지금 관절 속도(밸브 목표 속도)로 lookahead 뒤 자세의 간격 — 선회 관성·밸브 지연을 넘어 미리 멈춘다
                q_ahead = mch.q + self.valves.v_cmd * cfg.dump.lookahead_s
                self.clearance_ahead = self.terrain.bucket_clearance(self.arm.fk(q_ahead, mch.base_p, mch.base_R))
                act[dump_ids] = self._dump_action(dump_ids)
                self._lock_transport_load(fr)
            if self.grid:
                self._grid_physics_step(fr, act)
                self._graded_m3.addcmul_(self._spread, self._spread_fraction, value=t.area)
                self._tick += 1
                continue
            se = max(1, cfg.sim.soil_every)
            if self._tick % se == 0:                                        # 실제 경과 = se × physics_dt
                # 레버가 여는 날끝 속도 (흙 반력으로 줄이기 전 밸브 의도 유량)
                tip1 = self.arm.tip(mch.q + self.valves.intent * self.dt, mch.base_p, mch.base_R)
                v_cmd = (tip1 - fr["tip"]) / self.dt
                pushed = t.pushed_m3.clone()
                info = t.bucket_step(fr, v_cmd, self.dt * max(1, cfg.sim.soil_every), soil_on)
                # 예전 높이맵은 평탄화 전용 장부가 없어, 접촉 중 수직보다 수평 이동이 큰 밀기만 센다.
                flat = (info["contact"] > 0) & (v_cmd[:, :2].square().sum(1) > v_cmd[:, 2].square())
                self._graded_m3.add_((t.pushed_m3 - pushed) * flat)
                F_c, P_c = info["force"], info["point"]
                if mch.rigid_floor_in_task:
                    F_c = F_c + self._floor_force(fr, P_c)
                pin = fr["bucket_pin"]
                F_tot = F_c.clone()
                T_tot = torch.cross(P_c - pin, F_c, dim=-1)
                if not mch.load_in_com:
                    F_tot = F_tot + info["load_force"]
                    T_tot = T_tot + torch.cross(info["load_point"] - pin, info["load_force"], dim=-1)
                tau = self.arm.joint_torques(fr, P_c, F_c) + self.arm.joint_torques(fr, info["load_point"], info["load_force"])
                self._last_wrench = (F_tot, T_tot, pin)
                self._tau = tau
                mch.set_load_mass(t.load * t.soil.v["density"] / t.soil.v["swell"])
                if cfg.sim.soil_relax_iters > 0:                            # core·텔레옵처럼 흙 step 마다 완화
                    t.relax_local(fr["bucket_pin"][:, :2], cfg.sim.soil_relax_window, cfg.sim.soil_relax_iters)
            q_t, qd_t = self.valves.step(act, mch.q, self._tau)
            mch.step(q_t, qd_t, self._last_wrench)
            self._tick += 1
        if self.grid:
            t.sync()                                                         # 분석 격자 h ← soil 표면
        elif cfg.sim.relax_iters > 0:
            t.relax_local(self.frames()["bucket_pin"][:, :2], cfg.sim.relax_window, cfg.sim.relax_iters)
        self._n_ctrl += 1
        if not self.grid and cfg.sim.full_relax_every > 0 and self._n_ctrl % cfg.sim.full_relax_every == 0:
            t.relax(1)
        return self._post_step(a, low_active, act)

    def _grid_physics_step(self, fr, act):
        """soil_grid 물리 1 step (teleop_real --site 와 같은 순서): 밸브(직전 흙 토크) → 레버가 여는 날끝 속도 → 흙·궤도·상부
        접촉 → 다섯 링크 렌치 → 몸체. 밸브 흙 토크 = 버킷 렌치의 관절 성분 + 상부–흙 토크의 선회 축 성분 (teleop 과 같다)."""
        t, mch = self.terrain, self.machine
        q_t, qd_t = self.valves.step(act, mch.q, self._tau)
        tip1 = self.arm.tip(mch.q + self.valves.intent * self.dt, mch.base_p, mch.base_R)
        v_cmd = (tip1 - fr["tip"]) / self.dt
        info = t.bucket_step(fr, v_cmd, self.dt)
        Fl, Tl, Pl = info["forces"].clone(), info["torques"].clone(), info["points"].clone()
        if mch.rigid_floor_in_task:                                          # 콜라이더 없는 몸체: 단단한 바닥 반력을 버킷에
            Ff = self._floor_force(fr, info["point"])
            Fl[:, 4] = Fl[:, 4] + Ff
            Tl[:, 4] = Tl[:, 4] + torch.cross(info["point"] - fr["bucket_pin"], Ff, dim=-1)
        P4 = Pl[:, 4] - mch.origins
        tau = self.arm.wrench_torques(fr, P4, Fl[:, 4], Tl[:, 4])
        tau[:, CAB] = tau[:, CAB] + (fr["base_R"][:, :, 2] * Tl[:, 1]).sum(-1)
        self._tau = tau
        self._last_wrench = (Fl, Tl, Pl)
        mch.set_load_mass(torch.zeros_like(t.load))                         # 담긴 흙 무게는 버킷 힘에 이미 들었다
        mch.step(q_t, qd_t, self._last_wrench)

    def _floor_force(self, fr, p_low, k: float = 2.0e4) -> torch.Tensor:
        """충돌체가 없는 백엔드용 단단한 바닥 반력 (버킷 최저점이 파낼 수 없는 층 아래면 위로 k × 관통)."""
        fl = self.terrain.sample(self.terrain.floor, p_low[:, None, :2])[:, 0]
        pen = torch.relu(fl - p_low[:, 2])
        f = torch.zeros_like(p_low)
        f[:, 2] = k * pen
        return f

    def _grade_ok(self, progress):
        """평탄화 성공: 이번 스쿱에 평탄화로 흙을 옮겼고(≥ 5 mL) 순개선이 있다(≥ 5 mL × 1 cm — 첫 밀기 직전 오차 대비도).
        접촉 전 자연 침하나 구역 밖으로 밀어낸 흙은 개선으로 인정하지 않는다 (progress = 평탄화 점수의 순개선)."""
        return ((self._graded_m3 >= GRADE_MIN_M3) & (progress >= GRADE_MIN_GAIN)
                & (self._pre_grade_E - self.E >= GRADE_MIN_GAIN))

    def _grade_exit(self, fr, eligible, progress):
        """날끝이 5 mm 들어가지 않은 평탄화도 실제로 흙을 펴고 버킷을 들면 정상 이탈이다."""
        ready = eligible & self._grade_ok(progress)
        if bool(ready.any()):
            # 바닥으로 미는 동안 날끝만 이미 들려 있을 수 있다. 옆판과 뒤꿈치까지 확인한다.
            ready &= self.terrain.bucket_clearance(fr) >= self.cfg.low_task.clear_height_m
        return ready

    def _post_step(self, a, low_active, act_exec) -> StepOut:
        cfg, t, mch, N, dev = self.cfg, self.terrain, self.machine, self.N, self.device
        lt, rw = cfg.low_task, cfg.reward_low
        fr = self.frames()
        tip, h_tip, _ = self._tip_heights(fr)
        E = t.error()
        dE = self.E_prev - E
        self.E_prev = E
        self.E = E
        self.ep_time += self.ctrl_dt
        self.cycle_t += self.ctrl_dt
        # 하위 종료
        self.scoop_steps += low_active.long()
        entered_before = self.entered.clone()
        self.entered |= low_active & (tip[:, 2] < h_tip - lt.enter_depth_m)
        entry_now = self.entered & ~entered_before                   # 이 step 에 흙에 처음 들어갔다
        roll, pitch = roll_pitch(mch.base_R)
        tl = math.radians(lt.tilt_limit_deg)
        slide = (mch.base_p[:, :2] - self.base_p0[:, :2]).norm(dim=-1)
        lift = mch.base_p[:, 2] - self.base_p0[:, 2]
        finite = (torch.isfinite(mch.q).all(1) & torch.isfinite(mch.qd).all(1) & torch.isfinite(mch.base_p).all(1)
                  & torch.isfinite(mch.base_v).all(1) & torch.isfinite(mch.base_R.flatten(1)).all(1)
                  & torch.isfinite(t.h.flatten(1)).all(1) & torch.isfinite(E) & torch.isfinite(t.load))
        roll, pitch = torch.nan_to_num(roll, nan=10.0), torch.nan_to_num(pitch, nan=10.0)
        fail = (pitch.abs() > tl) | (roll.abs() > tl) | (slide > lt.slide_limit_m) | (lift > lt.lift_limit_m) | \
               (torch.nan_to_num(mch.base_v, nan=1e3).norm(dim=-1) > lt.speed_limit_m_s) | ~finite
        self.fail_reason.copy_(torch.where(fail, torch.where(~finite, 3, torch.where(slide > lt.slide_limit_m, 2, 1)),
                                           torch.zeros_like(self.fail_reason)))     # 제자리 (entry_gerr 와 같은 이유)
        # 하위 보상 (명세서 4.2)
        fill = t.load / t.cap_struck
        dgoal = wrap(self.goal - mch.q[:, CAB])
        da = (a - self.prev_action).pow(2).sum(-1)
        vb = mch.base_v.pow(2).sum(-1)
        r_stab = -rw.w_p * (pitch ** 2 + roll ** 2 + vb)
        if rw.w_pitch_over > 0 and self.pitch_over_weight > 0:      # 2° 넘는 피치만 세게 (12-13 사용자, 12-14 커리큘럼)
            r_stab = r_stab - rw.w_pitch_over * self.pitch_over_weight * torch.relu(pitch.abs() - math.radians(rw.pitch_soft_deg)) ** 2
        # 진입 방위 벌점 (12-10 사용자): 흙에 처음 들어가는 순간 한 번, 허용 각 밖만
        entry_err = dgoal.abs()
        over = torch.relu(entry_err - math.radians(rw.entry_tol_deg)) / math.radians(rw.entry_scale_deg)
        r_entry = -rw.w_entry * self.entry_weight * torch.clamp(over ** 2, max=rw.entry_cap) * entry_now.float()
        # 지시 묶음 (12-11): 파는 보상 × gate. 진입 뒤엔 진입 순간 각, 진입 전엔 지금 각. 커리큘럼 배율 entry_weight 만큼만 건다
        # 제자리 복사: 새 텐서로 바꿔 끼우면 inference_mode 안(view_phase1)에서 만든 텐서가 되어, 밖의 set_goal·리셋이
        # 제자리로 고칠 때 RuntimeError (12-11 — 보기 창이 첫 사이클 뒤 닫혔다)
        self.entry_gerr.copy_(torch.where(entry_now, entry_err, self.entry_gerr))
        gate = torch.ones(N, device=dev)
        if rw.goal_gate:
            ge = torch.where(torch.isnan(self.entry_gerr), entry_err, self.entry_gerr)
            g0, g1 = math.radians(rw.entry_tol_deg), math.radians(max(rw.goal_gate_zero_deg, rw.entry_tol_deg + 1e-3))
            g = torch.clamp((g1 - ge) / (g1 - g0), 0.0, 1.0)
            gate = 1.0 - self.entry_weight * (1.0 - g)
        outside = t.outside_m3()
        dE0, paid_fill = dE, fill
        progress = self.cycle_E0 - E
        if self._grading is not None:
            adjustment, paid_fill, progress = self._grading.score(t, progress, outside)
            dE0 = dE + (adjustment - self._grading.adjustment)
            self._grading.adjustment.copy_(adjustment)
        # 굴착 이탈은 기존 날끝 기준 그대로. 실패가 두 이탈보다, 이탈이 시간 초과보다 우선한다.
        clear = low_active & (tip[:, 2] >= h_tip + lt.clear_height_m) & ~fail
        grade_exit = self._grade_exit(fr, clear & ~self.entered, progress)
        exit_ = (clear & self.entered) | grade_exit
        timeout = low_active & (self.scoop_steps.float() * self.ctrl_dt >= lt.scoop_timeout_s) & ~exit_ & ~fail
        # 평탄화 성공으로 끝난 스쿱 (흙 진입 여부 무관) — 연속 무진전에서 진전으로 센다 (12-15 검토: 평탄화 한 번의 개선은
        # stall_eps 0.5 보다 100 배 작아 마무리 평탄화가 세 번 만에 강제 종료됐다). 스쿱이 끝날 때마다 다시 정한다
        ended = low_active & (exit_ | timeout | fail)
        self._graded_exit.copy_(torch.where(ended, exit_ & self._grade_ok(progress), self._graded_exit))
        dE0 = torch.nan_to_num(dE0)
        r_dig = rw.w_g * (gate * torch.relu(dE0) - torch.relu(-dE0)) + exit_.float() * rw.w_f * paid_fill * gate
        if rw.mode == "fill_time":                     # 비교용: 작업별 보상 (충전량 · 사이클 시간)
            r = exit_.float() * rw.w_f * fill - rw.w_t * self.ctrl_dt
        else:
            r = (r_dig - rw.w_d * dgoal ** 2 + r_entry + r_stab
                 - rw.w_t * self.ctrl_dt - rw.w_s * da)
        r = r - rw.r_timeout * timeout.float()            # 시간 초과 벌점 (12-10 — 공중에서 버티기 함정 막기)
        r = torch.where(fail, torch.full_like(r, -rw.r_fail), r)
        r = torch.clamp(torch.nan_to_num(r), -rw.reward_clip, rw.reward_clip) * low_active.float()
        # a_{t−1} = 이 제어 주기에 실제로 낸 4 축 명령 (배토 중이면 규칙 명령) — 다음 스쿱 첫 관측·부드러움 기준이 실제 움직임과 맞게
        self.prev_action = act_exec.clone()
        h = lt.action_history
        self.hist = torch.cat([act_exec, self.hist[:, :-4]], -1) if h > 1 else act_exec.clone()
        low_end = exit_ | timeout | (fail & low_active)
        zeros = torch.zeros(N, device=dev)
        fz = torch.zeros(N, dtype=torch.bool, device=dev)
        # low_timeout = bootstrap 할 시간 초과. 시간 초과 벌점이 있으면 시간 초과 = 과제 실패라 종료로 둔다 (bootstrap 안 함)
        out = dict(low_reward=r, low_done=low_end | (fail & ~low_active), low_timeout=timeout & ~fail & (rw.r_timeout <= 0),
                   low_exit=exit_, low_active=low_active, cycle_done=fz.clone(), high_reward=zeros.clone(), high_done=fz.clone(),
                   high_timeout=fz.clone(), delta_E=zeros.clone())
        info = dict(fill=fill.clone(), exit=exit_.clone(), fail=fail.clone(), timeout=timeout.clone(),
                    E=E.clone(), rmse=t.rmse(), pitch=pitch, roll=roll, slide=slide, nonfinite=(~finite).clone(),
                    outside_m3=outside,
                    scoop_time=self.scoop_steps.float() * self.ctrl_dt,
                    entry_now=entry_now.clone(), entry_err=entry_err.clone(), entry_dgoal=dgoal.clone(), gate=gate.clone())   # 진입 순간 |Δθ_goal| (entry_now 인 env 만 의미)
        final_low = final_high = None
        if self.mode == "low":
            done = out["low_done"]
            if bool(done.any()):
                final_low = self.low_obs()
                keep, cont = self._continue_masks(done, out, info, fail)
                self.next_scoop_in_place(torch.nonzero(keep).flatten())
                self.continue_terrain(torch.nonzero(cont).flatten())
                self.reset_envs(torch.nonzero(done & ~keep & ~cont).flatten())
        else:
            final_low, final_high = self._hrl_transitions(out, info, low_end, fail)
        return StepOut(final_low_obs=final_low, final_high_obs=final_high, info=info, **out)

    def _hrl_transitions(self, out, info, low_end, fail):
        cfg, t, N, dev = self.cfg, self.terrain, self.N, self.device
        ht, rh = cfg.high_task, cfg.reward_high
        # 하위 끝 (정상 이탈·타임아웃) → 배토로. 버킷이 거의 비었으면 배토 없이 그 자리에서 사이클 끝 → 상위가 바로 다음 지시 (12-11)
        ended = low_end & ~fail & (self.phase == LOW)
        empty = ended & (info["fill"] < cfg.dump.min_fill)
        to_dump = ended & ~empty
        self._dump_new = to_dump
        info["dump_skipped"] = empty.clone()
        if bool(to_dump.any()):
            ids = torch.nonzero(to_dump).flatten()
            self.phase[ids] = DUMP
            self.dphase[ids] = D_LIFT
            self.dtimer[ids] = 0.0
            self.clearance[ids] = self.terrain.bucket_clearance(self.frames())[ids]
            self.clearance_ahead[ids] = self.clearance[ids]
            self.dump_goal[ids] = self._dump_targets(ids)          # 단계 판정은 새 목표로 (이전 사이클 값 X)
        dump_done, dump_fail = self._dump_advance()
        cycle = dump_done | dump_fail | (fail & ~self.need_high) | empty
        final_low = None
        if bool(out["low_done"].any()):
            final_low = self.low_obs()
        if not bool(cycle.any()):
            return final_low, None
        ids = torch.nonzero(cycle).flatten()
        E_b, E_a = self.cycle_E0[ids], self.E[ids]
        dEk = E_b - E_a
        rmse = t.rmse()[ids]
        # [SPEC 4.1] 완수: 작업 구역 RMSE ≤ ε 그리고 구역 밖으로 옮긴·흘린 흙 ≤ 허용 (흙을 밖으로 밀어 놓고 끝내지 못하게)
        done_ok = (rmse <= ht.done_rmse_m) & (t.outside_m3()[ids] <= ht.done_outside_m3)
        self.scoop_idx[ids] += 1
        failed = fail[ids] | dump_fail[ids]
        # 진전 = ΔE_k > stall_eps, 또는 평탄화 성공으로 이탈했고 배토를 거친 뒤에도 순개선이 남았다 (12-15)
        graded = self._graded_exit[ids] & (dEk >= GRADE_MIN_GAIN) & ~failed
        self.stall[ids] = torch.where((dEk > ht.stall_eps) | graded, torch.zeros_like(self.stall[ids]), self.stall[ids] + 1)
        done_ok = done_ok & ~failed                                   # 실패가 완수보다 우선
        shipped = t.shipped_m3[ids] - self.cycle_ship0[ids]
        info["over_m3"] = t.over_m3()
        info["remaining_m3"] = t.remaining_m3()
        if rh.mode == "fill_time":                                    # 비교용 작업별 보상: 실어 보낸 흙(평적 용량 단위) · 사이클 시간
            r = rh.w_fill * (shipped / t.cap_struck) - rh.w_c * self.cycle_t[ids]
        else:
            g = self._grading
            gain = dEk if g is None else dEk + g.high_adjustment[ids]
            bulk = torch.zeros_like(gain)
            if g is not None:
                bulk = g.useful_fill(t, ids, shipped, info["remaining_m3"], info["over_m3"])
                g.stroke.record(ids, self.goal[ids], self.stall[ids] > 0)
                info["stroke_m3"] = g.selected.clone()
                info["best_stroke_m3"] = g.available.clone()
                info["bulk_bonus"] = torch.zeros_like(self.E)
                info["bulk_bonus"][ids] = torch.where(failed, 0.0, rh.w_bulk * bulk)
            r = rh.w_e * gain + rh.w_bulk * bulk - rh.w_c * self.cycle_t[ids] + rh.r_done * done_ok.float()
        r = torch.where(failed, torch.full_like(r, -rh.r_fail), r)
        terminal = done_ok | failed | (self.stall[ids] >= ht.stall_scoops)
        tout = ~terminal & (self.scoop_idx[ids] >= ht.max_scoops)
        out["cycle_done"][ids] = True
        out["high_reward"][ids] = torch.nan_to_num(r)
        out["delta_E"][ids] = dEk
        out["high_done"][ids] = terminal | tout
        out["high_timeout"][ids] = tout
        info["done_ok"] = torch.zeros(N, dtype=torch.bool, device=dev)
        info["done_ok"][ids] = done_ok
        info["cycle_fail"] = torch.zeros(N, dtype=torch.bool, device=dev)
        info["cycle_fail"][ids] = failed
        info["dump_fail"] = dump_fail.clone()
        info["cycle_time"] = torch.zeros(N, device=dev)
        info["cycle_time"][ids] = self.cycle_t[ids]
        self.removed_ep[ids] += dEk
        final_high = self.high_obs()
        end = torch.nonzero(out["high_done"]).flatten()
        cont = ids[~(terminal | tout)]
        info["episode_time"] = self.ep_time.clone()
        info["episode_E0"] = t.E0.clone()
        info["box_m3"] = t.box_m3 + t.shipped_m3
        info["over_max"] = t.over_max()
        info["scoops"] = self.scoop_idx.float().clone()
        if len(cont):
            self.phase[cont] = LOW
            self.need_high[cont] = True
            self.cycle_E0[cont] = self.E[cont]
            self.cycle_t[cont] = 0.0
            self.cycle_ship0[cont] = t.shipped_m3[cont]
        if len(end):
            self.reset_envs(end)
        return final_low, final_high

    # ─────────────────────────── 기타 ───────────────────────────
    def close(self):
        self.machine.close()
