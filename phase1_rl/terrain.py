"""
terrain.py — 절토(학습)·터파기(테스트) 높이맵 흙을 env 여러 개에 한 번에 (torch, GPU).

물리 기준은 core `excavator_core.soil_height`(1 env, numpy — teleop_real 의 흙)이고, 그 경험식을 배치로 옮겼다:
  깎기    버킷 옆모습(core bucket_polygon)이 지나간 자리를 버킷 아랫면까지 걷어 낸다. 버킷에는 산적 용량까지 담는다.
          버킷 = 입만 열린 고체 — 입을 지나 들어온 몫(입 선 5 점마다 잠김 × 날끝 앞섬 × 입 법선 방향 실측 속도, 핀이 아래로 가는 몫 뺌)만
          담고, 몸체가 지나간 흙은 버킷 둘레 고리로 밀린다 (사용자 12-10). 원지반은 토량환산계수 L 배로 부푼다.
  저항    McKyes 2 차원 쐐기식(FEE) — 접선 P·sin(ρ+δ) 를 움직임 반대로 + 법선 ψ·F_t 를 흙 밖으로, 접촉 무게·저역통과·
          소산 조건(흙은 버킷을 밀어내지 않는다)·옆판(선회) 저항.
  안식각  열 침식식 완화(넘친 경사의 절반), 원지반은 자립고 Hc = 4c/γ·tan(45°+φ/2) 까지 선다.
  쏟기    입 각도로 붙들 수 있는 양(평적 50~140° 규칙 + 고봉 1 − sin²θ/sin²φ)을 넘으면 낮은 입 가장자리로.
          덤프 상자 안쪽 위에서 쏟으면 상자(트럭)로 간다.
core 와 다른 점(배치·속도용 단순화, docs/phase1_rl.md): 레버 중립에서 내려앉는 버킷 받침 없음, 고봉 흘림에 흙 가속도
(겉보기 중력) 안 씀, 상자 안 흙은 부피만 센다(상자 높이맵 없음), 덤프 상자는 콜라이더 없이 칸만 막는다.

좌표: env 원점 = 선회축이 지면과 만나는 점 (core 와 같다). 격자 [i, j] = (x_i, y_j) 칸 중심.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from excavator_core import interface as I
from .config import E_UNIT, ErrorCfg, TerrainCfg
from .geometry import RealArm, wrap

G = 9.81
_NB = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def fee_force(depth, width, rho, gamma, cohesion, phi, delta, n_beta: int = 45):
    """McKyes 쐐기식 P (N) — core soil_height.fee_blade_force 의 배치판 (모든 인자 [N] 또는 스칼라)."""
    d = torch.clamp(depth, min=0.0)
    beta = torch.deg2rad(torch.linspace(1.0, 89.0, n_beta, device=d.device))[None, :]
    rho, gamma, cohesion = rho[:, None], gamma[:, None], cohesion[:, None]
    phi, delta = phi[:, None], delta[:, None]
    w = width[:, None] if torch.is_tensor(width) else width
    dd = d[:, None]
    span = 1.0 / torch.tan(rho) + 1.0 / torch.tan(beta)
    W = 0.5 * gamma * w * dd * dd * span
    C = cohesion * w * dd / torch.sin(beta)
    kx, kz = C * torch.cos(beta), C * torch.sin(beta) + W
    det = torch.sin(rho + delta + beta + phi)
    safe = torch.where(det.abs() > 1e-6, det, torch.ones_like(det))
    P = (kx * torch.cos(beta + phi) + kz * torch.sin(beta + phi)) / safe
    Rr = (torch.sin(rho + delta) * kz - torch.cos(rho + delta) * kx) / safe
    ok = (span > 0) & (det > 1e-6) & (Rr >= 0) & (P >= 0)
    Pm = torch.where(ok, P, torch.full_like(P, float("inf"))).min(-1).values
    return torch.where(torch.isfinite(Pm) & (d > 0), Pm, torch.zeros_like(Pm))


_BITS = 2 ** torch.arange(8, dtype=torch.uint8)


def pack_mask(m: torch.Tensor) -> torch.Tensor:
    """bool [k,a,b] → uint8 [k, ceil(a·b/8)] (스냅샷에 작업 구역을 싸게 — 192² 칸이 4.6 kB)."""
    f = m.reshape(m.shape[0], -1).cpu()
    pad = (-f.shape[1]) % 8
    if pad:
        f = F.pad(f, (0, pad))
    return (f.reshape(f.shape[0], -1, 8).to(torch.uint8) * _BITS).sum(-1, dtype=torch.uint8)


def unpack_mask(p: torch.Tensor, shape) -> torch.Tensor:
    """pack_mask 의 역: uint8 [k, nb] → bool [k, a, b]."""
    a, b = shape
    bits = (p.to(torch.uint8).unsqueeze(-1) & _BITS.to(p.device)) > 0
    return bits.reshape(p.shape[0], -1)[:, :a * b].reshape(p.shape[0], a, b)


def snap_work(snap: dict, shape, device) -> tuple[torch.Tensor, torch.Tensor] | None:
    """스냅샷에 저장된 처음 작업 구역 (bool [k,a,b], 행마다 유효 [k]) — 없거나 격자가 다르면 None (그땐 지금 흙으로 다시 계산)."""
    w = snap.get("work")
    if w is None or tuple(snap["h"].shape[-2:]) != tuple(shape):
        return None
    valid = snap.get("work_valid")
    valid = torch.ones(w.shape[0], dtype=torch.bool) if valid is None else valid.bool()
    return unpack_mask(w, shape).to(device), valid.to(device)


def _shift(t: torch.Tensor, di: int, dj: int, fill: float = 0.0) -> torch.Tensor:
    """out[i, j] = t[i − di, j − dj] (밖은 fill). t [N,a,b]."""
    p = F.pad(t, (1, 1, 1, 1), value=fill)
    a, b = t.shape[-2:]
    return p[:, 1 - di:1 - di + a, 1 - dj:1 - dj + b]


class SoilBatch:
    """env 별 흙 물성 (torch [N]). 프리셋 I.REAL_SOIL_MATERIALS 사이를 보간 + 지터."""

    KEYS = ("density", "cohesion_pa", "friction_deg", "repose_deg", "swell")

    def __init__(self, n, device):
        self.n, self.device = n, device
        d = I.REAL_SOIL_MATERIALS["default"]
        self.v = {k: torch.full((n,), float(d[k]), device=device) for k in self.KEYS}
        self.delta = math.radians(I.REAL_SOIL_WALL_FRICTION_DEG)

    def set(self, ids, vals: dict):
        for k in self.KEYS:
            self.v[k][ids] = vals[k]

    def sample(self, ids, gen, names, jitter):
        m = len(ids)
        if m == 0:
            return
        P = {k: torch.tensor([float(I.REAL_SOIL_MATERIALS[nm][k]) for nm in names]) for k in self.KEYS}
        t = torch.rand(m, generator=gen) * (len(names) - 1)
        k0 = torch.clamp(t.floor().long(), 0, len(names) - 2) if len(names) > 1 else torch.zeros(m, dtype=torch.long)
        f = t - k0 if len(names) > 1 else torch.zeros(m)
        for k in self.KEYS:
            base = P[k][k0] + f * (P[k][torch.clamp(k0 + 1, max=len(names) - 1)] - P[k][k0])
            if k != "swell":
                base = base * (1 + jitter * (2 * torch.rand(m, generator=gen) - 1))
            self.v[k][ids] = base.to(self.device)
        self.v["cohesion_pa"].clamp_(min=0.0)
        self.v["repose_deg"].clamp_(28.0, 50.0)
        self.v["friction_deg"].clamp_(20.0, 45.0)

    @property
    def gamma(self):
        return self.v["density"] * G

    @property
    def phi(self):
        return torch.deg2rad(self.v["friction_deg"])

    @property
    def tan_repose(self):
        return torch.tan(torch.deg2rad(self.v["repose_deg"]))

    @property
    def stand_height(self):
        return 4 * self.v["cohesion_pa"] / self.gamma * torch.tan(math.pi / 4 + self.phi / 2)

    def privileged(self) -> torch.Tensor:
        """Critic 용 [N,5] (대략 0~2 로 정규화)."""
        v = self.v
        return torch.stack([v["density"] / 1800.0, v["cohesion_pa"] / 3000.0, v["friction_deg"] / 35.0,
                            v["repose_deg"] / 40.0, (v["swell"] - 1.0) / 0.2], -1)


class Terrain:
    def __init__(self, n_envs: int, cfg: TerrainCfg, err: ErrorCfg, arm: RealArm, device, seed: int = 0):
        self.N, self.cfg, self.err, self.arm = n_envs, cfg, err, arm
        self.device = torch.device(device)
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        n = self.n = int(cfg.grid_n)
        self.res = cfg.extent_m / n
        self.x0 = self.y0 = -cfg.extent_m / 2
        self.area = self.res ** 2
        c = self.x0 + (torch.arange(n, device=self.device, dtype=torch.float32) + 0.5) * self.res
        self.xs = c
        self.X, self.Y = torch.meshgrid(c, c, indexing="ij")
        z = lambda: torch.zeros(n_envs, n, n, device=self.device)  # noqa: E731
        self.h, self.floor, self.loose, self.design, self.h0 = z(), z(), z(), z(), z()
        self.blocked = torch.zeros(n_envs, n, n, dtype=torch.bool, device=self.device)
        self.work = torch.zeros_like(self.blocked)
        self.cap0 = torch.full_like(self.h, float("inf"))
        self.cap = self.cap0.clone()
        self.soil = SoilBatch(n_envs, self.device)
        # 덤프 상자 (I.REAL_DUMP_BOX, 긴 변 = 반경 방향)
        b = I.REAL_DUMP_BOX
        self.box_half_in = (b["inner_len"] / 2, b["inner_w"] / 2)
        self.box_half_out = (b["inner_len"] / 2 + b["wall"], b["inner_w"] / 2 + b["wall"])
        self.box_rim = b["floor_t"] + b["inner_h"]
        self.box_floor = b["floor_t"]
        self.box_wall_top = self.box_rim + b.get("front_extra_h", 0.0)       # 가장 높은 벽 (앞 벽)          # 상자 안쪽 바닥 — 입 가장자리가 상자 발자국 안·바닥 위면 상자로 (콜라이더 없는 백엔드)
        self.box_az = torch.zeros(n_envs, device=self.device)
        self.box_c = torch.zeros(n_envs, 2, device=self.device)
        self.box_m3 = torch.zeros(n_envs, device=self.device)
        self.box_cap_m3 = b["inner_len"] * b["inner_w"] * b["inner_h"]
        self.trucks = torch.zeros(n_envs, dtype=torch.long, device=self.device)
        self.shipped_m3 = torch.zeros(n_envs, device=self.device)   # 교대해 보낸 트럭의 흙
        self.kind = ["cut"] * n_envs
        # 버킷 상태
        self.load = torch.zeros(n_envs, device=self.device)          # 담긴 흙 (흐트러진 부피 m³)
        self.load_locked = torch.zeros(n_envs, dtype=torch.bool, device=self.device)
        self.force = torch.zeros(n_envs, 3, device=self.device)      # 저역통과한 절삭 저항
        self.prev_poly = None
        self.prev_mouth = None
        self.has_prev = torch.zeros(n_envs, dtype=torch.bool, device=self.device)
        self.swell_m3 = torch.zeros(n_envs, device=self.device)      # 장부: Σ (L − 1) × 깎은 원지반
        self.spilled_m3 = torch.zeros(n_envs, device=self.device)
        self.pushed_m3 = torch.zeros(n_envs, device=self.device)
        self.last = {}
        bg = arm.bucket
        self.cap_struck = float(bg.capacity)
        self._nb_dist = torch.tensor([self.res * math.hypot(di, dj) for di, dj in _NB],
                                     device=self.device)[:, None, None, None]
        self.mouth_len, self.inner_w = float(bg.mouth_len), float(bg.inner_width)
        ts = torch.linspace(0.0, 1.0, 5, device=self.device)[:, None]
        self._lip_pts = (1 - ts) * arm.lip[0] + ts * arm.lip[1]          # 입 선 위 5 점 (버킷 링크 x, z)
        self.s_span = float(bg.poly[:, 0].max() - bg.poly[:, 0].min())
        self.E0 = torch.zeros(n_envs, device=self.device)
        self.V0 = torch.zeros(n_envs, device=self.device)            # 처음 남은 흙 (원지반 m³)
        self.yaw0 = torch.zeros(n_envs, device=self.device)          # 차체 시작 yaw (이 흙은 늘 0 — grid_soil 은 트럭 방위로)
        self.empty_m3 = 1e-6                                         # 배토 '다 쏟음' 판정 (버킷 흙 < 이 값)

    # ─────────────────────────── 기본 질의 ───────────────────────────
    @property
    def heap_capacity(self) -> torch.Tensor:
        a, w = max(self.mouth_len, self.inner_w), min(self.mouth_len, self.inner_w)
        return self.soil.tan_repose * (w * w * (3 * a - w) / 12)

    @property
    def heaped_capacity(self) -> torch.Tensor:
        return self.cap_struck + self.heap_capacity

    def sample(self, field: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """field [N,n,n] 를 world 점 xy [N,M,2] 에서 쌍선형 보간 → [N,M] (밖은 가장자리 값)."""
        L = self.cfg.extent_m
        g = torch.stack([(xy[..., 1] - self.y0) / L * 2 - 1, (xy[..., 0] - self.x0) / L * 2 - 1], -1)
        out = F.grid_sample(field.unsqueeze(1), g.unsqueeze(1), mode="bilinear", padding_mode="border",
                            align_corners=False)
        return out[:, 0, 0]

    def error(self, h: torch.Tensor | None = None) -> torch.Tensor:
        """[SPEC] 비대칭 지형 오차 E [N] (E_UNIT 단위). 막힌 칸(덤프 상자 자리) 빼고 격자 전체."""
        h = self.h if h is None else h
        dH = (h - self.design).masked_fill(self.blocked, 0.0)
        e = self.err
        if e.norm == "abs":
            v = e.w_under * torch.relu(dH) + e.w_over * torch.relu(-dH)
            return v.sum((1, 2)) * self.area / 1e-3                 # 리터
        v = e.w_under * torch.relu(dH) ** 2 + e.w_over * torch.relu(-dH) ** 2
        return v.sum((1, 2)) * self.area / E_UNIT

    def rmse(self) -> torch.Tensor:
        """[SPEC 4.1 완료] 작업 구역 RMSE — 구역 = 에피소드 시작 때 작업 구역(고정), 분자·분모 모두 그 구역.
        구역 밖으로 옮긴·쌓은 흙은 outside_m3() 로 따로 잰다 (완수 = 둘 다)."""
        dH = self.h - self.design
        m = self.work.float()
        return torch.sqrt((dH ** 2 * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1.0))

    def outside_m3(self) -> torch.Tensor:
        """작업 구역 밖(덤프 상자 자리 제외)에서 목표면을 벗어난 흙 부피 Σ|H − H_BIM|·A [N] (m³)."""
        out = (~self.work) & (~self.blocked)
        return ((self.h - self.design).abs() * out).sum((1, 2)) * self.area

    def remaining_m3(self) -> torch.Tensor:
        return (torch.relu(self.h - self.design) * ~self.blocked).sum((1, 2)) * self.area

    def over_m3(self) -> torch.Tensor:
        return (torch.relu(self.design - self.h) * ~self.blocked).sum((1, 2)) * self.area

    def over_max(self) -> torch.Tensor:
        """가장 깊은 과굴착 (m) [N]."""
        return torch.relu(self.design - self.h).masked_fill(self.blocked, 0.0).amax((1, 2))

    def ledger(self) -> torch.Tensor:
        """부피 장부 [N]: 높이맵 + 버킷 + 상자 − 부푼 양 (= 처음 높이맵, 부동소수 오차만큼)."""
        return self.h.sum((1, 2)) * self.area + self.load + self.box_m3 + self.shipped_m3 - self.swell_m3

    # ─────────────────────────── 생성 ───────────────────────────
    def _rand(self, *shape, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(*shape, generator=self.gen)

    def _ground(self, ids):
        """작업장 공통 땅(I.REAL_SITE_GROUND): z 0, depth 까지 흙, 굴착기 밑 pad·덤프 상자 밑 단단."""
        g = I.REAL_SITE_GROUND
        m = len(ids)
        h = torch.zeros(m, self.n, self.n, device=self.device)
        floor = torch.full_like(h, -float(g["depth"]))
        pad = ((self.X >= g["pad_x"][0]) & (self.X < g["pad_x"][1]) & (self.Y.abs() < g["pad_half_width"]))
        floor[:, pad] = 0.0
        return h, floor, pad

    def box_frame(self, xy: torch.Tensor, ids=None):
        """world xy [..,2] → 상자 좌표 (u 반경 방향, v 옆) — ids 의 상자. xy [m,M,2] 또는 [m,a,b,2]."""
        az = self.box_az if ids is None else self.box_az[ids]
        c = self.box_c if ids is None else self.box_c[ids]
        shp = (-1,) + (1,) * (xy.dim() - 2)
        ca, sa = torch.cos(az).view(shp), torch.sin(az).view(shp)
        dx = xy[..., 0] - c[:, 0].view(shp)
        dy = xy[..., 1] - c[:, 1].view(shp)
        return dx * ca + dy * sa, -dx * sa + dy * ca

    def _box_outer_dist(self, ids):
        u, v = self.box_frame(torch.stack([self.X, self.Y], -1).expand(len(ids), -1, -1, -1), ids)
        du = torch.relu(u.abs() - self.box_half_out[0])
        dv = torch.relu(v.abs() - self.box_half_out[1])
        inside = (u.abs() <= self.box_half_out[0]) & (v.abs() <= self.box_half_out[1])
        return torch.hypot(du, dv), inside

    def _finish(self, ids, h, floor, pad, design, kind):
        dist_box, in_box = self._box_outer_dist(ids)
        floor = torch.where(in_box, torch.zeros_like(floor), floor)
        h = torch.where(in_box, torch.zeros_like(h), h)
        self.h[ids], self.floor[ids], self.loose[ids] = h, floor, 0.0
        self.design[ids] = torch.where(in_box, h, design)
        self.blocked[ids] = in_box
        self.cap0[ids] = torch.where(in_box, h, torch.full_like(h, float("inf")))
        self.cap[ids] = self.cap0[ids]
        self.h0[ids] = h
        tol = self.err.work_tol_m
        need = ((h - self.design[ids]).abs() > tol).float().unsqueeze(1)
        k = 2 * int(round(self.err.work_margin_m / self.res)) + 1
        self.work[ids] = (F.max_pool2d(need, k, 1, k // 2)[:, 0] > 0) & ~in_box
        for i in ids.tolist():
            self.kind[i] = kind
        self.reset_bucket(ids)
        self.box_m3[ids] = 0.0
        self.shipped_m3[ids] = 0.0
        self.trucks[ids] = 0
        self.swell_m3[ids] = 0.0
        self.spilled_m3[ids] = 0.0
        self.pushed_m3[ids] = 0.0
        self.E0[ids] = self.error()[ids]
        self.V0[ids] = self.remaining_m3()[ids]

    def ship_bucket(self, ids):
        """버킷 흙을 실어 보낸 것으로 센다 (배토 동작 없이 — low_task.continue_terrain)."""
        self.shipped_m3[ids] = self.shipped_m3[ids] + self.load[ids]
        self.reset_bucket(ids)

    def reset_bucket(self, ids):
        self.load[ids] = 0.0
        self.load_locked[ids] = False
        self.force[ids] = 0.0
        if self.last is not None:                       # critic 이 읽는 마지막 흙 반력도 (이전 에피소드 값이 남지 않게)
            for k in ("force", "load_force"):
                if k in self.last:
                    self.last[k][ids] = 0.0
        self.has_prev[ids] = False

    def place_box(self, ids, az: torch.Tensor):
        self.box_az[ids] = az.to(self.device)
        r = self.cfg.dump_radius_m
        self.box_c[ids] = torch.stack([r * torch.cos(self.box_az[ids]), r * torch.sin(self.box_az[ids])], -1)

    def sample_dump_az(self, m: int) -> torch.Tensor:
        lo, hi = (math.radians(a) for a in self.cfg.dump_az_abs_deg)
        a = self._rand(m, lo=lo, hi=hi)
        sign = torch.where(torch.rand(m, generator=self.gen) < 0.5, -1.0, 1.0)
        return wrap(a * sign)

    def smooth_design(self, m: int) -> torch.Tensor:
        """매끄러운 무작위 목표면 [m, n, n] (terrain.design_noise_m 범위): design_smooth_m 간격 굵은 격자의 U(0, 1) 을 bicubic 으로
        보간해 [0, 1] 로 맞추고, 지형마다 진폭 a ~ U(0, 폭)·기준 b ~ U(lo, hi − a) 로 b + a·면."""
        c = self.cfg
        lo, hi = (float(v) for v in c.design_noise_m)
        if hi <= lo:
            return torch.full((m, self.n, self.n), lo, device=self.device)
        nc = max(2, int(math.ceil(c.extent_m / max(c.design_smooth_m, 1e-3))) + 1)
        coarse = torch.rand(m, 1, nc, nc, generator=self.gen).to(self.device)
        f = F.interpolate(coarse, size=(self.n, self.n), mode="bicubic", align_corners=True)[:, 0]
        mn, mx = f.amin((1, 2), keepdim=True), f.amax((1, 2), keepdim=True)
        f = (f - mn) / (mx - mn).clamp(min=1e-9)
        a = self._rand(m, lo=0.0, hi=hi - lo).to(self.device)[:, None, None]
        b = lo + self._rand(m).to(self.device)[:, None, None] * (hi - lo - a)
        return b + a * f

    def generate_cut(self, ids: torch.Tensor, dump_az: torch.Tensor | None = None):
        """절토(학습) 지형: 원지반 z 0 위 랜덤 더미 (모양·높이·위치·흙 재질 랜덤, 굴착 가능 범위 안).
        목표면 = 매끄러운 무작위 면 smooth_design (흙 표면 위로는 안 둠 — 12-11), design_noise_m (0, 0) 이면 z 0."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        m = len(ids)
        if m == 0:
            return
        c = self.cfg
        self.place_box(ids, self.sample_dump_az(m) if dump_az is None else dump_az)
        self.soil.sample(ids, self.gen, c.soil_materials, c.soil_jitter)
        h, floor, pad = self._ground(ids)
        X, Y = self.X[None], self.Y[None]
        M = int(c.n_mounds[1])
        nm = torch.randint(int(c.n_mounds[0]), M + 1, (m,), generator=self.gen)
        r = self._rand(m, M, lo=c.mound_r_m[0], hi=c.mound_r_m[1])
        az = self._rand(m, M, lo=-math.radians(c.mound_az_deg), hi=math.radians(c.mound_az_deg))
        H = self._rand(m, M, lo=c.mound_height_m[0], hi=c.mound_height_m[1])
        slope = torch.tan(torch.deg2rad(self._rand(m, M, lo=c.mound_slope_deg[0], hi=c.mound_slope_deg[1])))
        aspect = self._rand(m, M, lo=c.mound_aspect[0], hi=c.mound_aspect[1])
        skew = self._rand(m, M, lo=c.mound_skew[0], hi=c.mound_skew[1])
        top = self._rand(m, M, lo=c.mound_top_m[0], hi=c.mound_top_m[1])
        tanr = self.soil.tan_repose[ids].cpu()[:, None] * 0.97        # 흙 안식각보다 완만하게 → 처음부터 선다
        slope = torch.minimum(slope, tanr / torch.maximum(skew, 1 / skew) / torch.maximum(aspect, 1 / aspect).sqrt())
        psi = self._rand(m, M, lo=-math.pi, hi=math.pi)
        hm = torch.zeros(m, self.n, self.n, device=self.device)
        for k in range(M):
            on = (k < nm).to(self.device).float()[:, None, None]
            cx = (r[:, k] * torch.cos(az[:, k])).to(self.device)[:, None, None]
            cy = (r[:, k] * torch.sin(az[:, k])).to(self.device)[:, None, None]
            cp, sp = torch.cos(psi[:, k]).to(self.device)[:, None, None], torch.sin(psi[:, k]).to(self.device)[:, None, None]
            u = (X - cx) * cp + (Y - cy) * sp
            v = -(X - cx) * sp + (Y - cy) * cp
            a = aspect[:, k].to(self.device)[:, None, None]
            d = torch.relu(torch.sqrt((u / a.sqrt()) ** 2 + (v * a.sqrt()) ** 2) - top[:, k].to(self.device)[:, None, None])
            s = slope[:, k].to(self.device)[:, None, None] * torch.where(u > 0, skew[:, k].to(self.device)[:, None, None],
                                                                        1.0 / skew[:, k].to(self.device)[:, None, None])
            hk = torch.clamp(H[:, k].to(self.device)[:, None, None] - s * d, min=0.0)
            hm = torch.maximum(hm, hk * on)
        # [SPEC] 1~2 cm 마무리 박층: 작업 구역 부채꼴에 얇은 층 (더미는 그대로 위에)
        thin = (torch.rand(m, generator=self.gen) < c.thin_layer_prob).to(self.device)
        t_th = self._rand(m, lo=c.thin_layer_m[0], hi=c.thin_layer_m[1]).to(self.device)
        r0 = self._rand(m, lo=max(0.25, c.soil_clear_r_m), hi=max(0.45, c.soil_clear_r_m + 0.15)).to(self.device)
        r1 = r0 + self._rand(m, lo=0.2, hi=0.4).to(self.device)
        aw = torch.deg2rad(self._rand(m, lo=15.0, hi=c.mound_az_deg)).to(self.device)
        a0 = torch.deg2rad(self._rand(m, lo=-15.0, hi=15.0)).to(self.device)
        R_ = torch.hypot(X, Y)
        A_ = torch.atan2(Y, X)
        sector = ((R_ >= r0[:, None, None]) & (R_ <= r1[:, None, None])
                  & (wrap(A_ - a0[:, None, None]).abs() <= aw[:, None, None]))
        hm = torch.where(thin[:, None, None] & sector, torch.maximum(hm, t_th[:, None, None].expand_as(hm)), hm)
        # 고정 평가 cut_nominal 과 같은 더미 형상
        nom = (torch.rand(m, generator=self.gen) < c.nominal_prob).to(self.device)
        hm = torch.where(nom[:, None, None], self._nominal_mound(), hm)
        hm = self._trim_cut(ids, hm, R_, tanr[:, 0])
        design = torch.minimum(self.smooth_design(m), h + hm)   # 매끄러운 무작위 목표면, 흙 표면 위로는 안 둔다 (12-11 사용자)
        self._finish(ids, h + hm, floor, pad, design, "cut")

    def _nominal_mound(self):
        """학습과 고정 평가의 공통 원뿔. 가까운 흙을 걷어내도 꼭대기가 남도록 흙 띠 중앙에 놓는다."""
        c = self.cfg
        cc = I.REAL_CUT_SITE
        tn = math.tan(math.radians(cc["slope_deg"]))
        apex = max(cc["toe_x"] + cc["height"] / tn, 0.5 * (c.soil_clear_r_m + c.reach_r_m))
        return torch.clamp(cc["height"] - tn * torch.hypot(self.X - apex, self.Y), min=0.0)

    def _trim_cut(self, ids, hm, radius, tanr):
        """굴착 가능 범위·pad·상자 둘레에서 안식각과 30° 중 더 완만한 경사로 걷어낸다."""
        c, X, Y = self.cfg, self.X, self.Y
        trim = tanr.clamp_max(math.tan(math.radians(30.0))).to(self.device)[:, None, None]
        hm = torch.minimum(hm, torch.relu(trim * (c.reach_r_m - radius)))
        hm = torch.minimum(hm, torch.relu(trim * (radius - c.soil_clear_r_m)))
        g = I.REAL_SITE_GROUND
        dpx = torch.relu(torch.maximum(g["pad_x"][0] - X, X - g["pad_x"][1]))
        dpy = torch.relu(Y.abs() - g["pad_half_width"])
        hm = torch.minimum(hm, trim * torch.hypot(dpx, dpy))
        dist_box, _ = self._box_outer_dist(ids)
        return torch.minimum(hm, trim * dist_box)

    def make_trench(self, ids: torch.Tensor, dump_az: float | None = None, material: str = "default"):
        """터파기(테스트 전용): 평지 + 목표 범위(I.REAL_TRENCH_SITE)를 target_depth 까지. 목표면만 바꿔 제로샷 시험."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        m = len(ids)
        if m == 0:
            return
        az = math.radians(I.REAL_DUMP_BOX["azimuth_deg"] if dump_az is None else dump_az)
        self.place_box(ids, torch.full((m,), az))
        self.soil.set(ids, {k: float(I.REAL_SOIL_MATERIALS[material][k]) for k in SoilBatch.KEYS})
        h, floor, pad = self._ground(ids)
        t = I.REAL_TRENCH_SITE
        tgt = ((self.X >= t["target_x"][0]) & (self.X < t["target_x"][1]) & (self.Y.abs() < t["target_half_width"]))
        design = torch.where(tgt, torch.full_like(h, -float(t["target_depth"])), torch.zeros_like(h))
        self._finish(ids, h, floor, pad, design, "trench")

    def make_nominal_cut(self, ids, dump_az: float | None = None, material: str = "default"):
        """학습의 nominal 더미를 고정 목표면 z=0, 지정 흙 재질·트럭 방위(기본 왼쪽 45°)로 평가한다."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        m = len(ids)
        az = math.radians(I.REAL_DUMP_BOX["azimuth_deg"] if dump_az is None else dump_az)
        self.place_box(ids, torch.full((m,), az))
        self.soil.set(ids, {k: float(I.REAL_SOIL_MATERIALS[material][k]) for k in SoilBatch.KEYS})
        h, floor, pad = self._ground(ids)
        cone = self._trim_cut(ids, self._nominal_mound(), torch.hypot(self.X, self.Y), self.soil.tan_repose[ids] * 0.97)
        self._finish(ids, h + cone, floor, pad, torch.zeros_like(h), "cut")

    # ── 중간 지형 스냅샷 (Terrain Replay Buffer) ──
    def hold_state(self) -> dict:
        """모든 env 의 지형 상태를 그대로 CPU 로 (검증이 학습 env 를 빌려 쓰는 동안 — Phase1Env.hold_low_state).
        snapshot 과 달리 작업 구역·E0·장부·트럭까지 전부: 앞 차원이 env 수인 텐서 속성 전부 + 흙 물성 + 지형 종류."""
        st = {k: v.detach().to("cpu", copy=True) for k, v in vars(self).items()
              if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == self.N
              and (self.N == 1 or v.stride(0) != 0)}         # env 가 공유하는 상수(expand — grid 의 blocked·floor·box_c)는 빼고
        st["_soil"] = {k: v.detach().to("cpu", copy=True) for k, v in self.soil.v.items()}
        st["_kind"] = list(self.kind)
        return st

    def resume_state(self, st: dict):
        """hold_state 되살리기 (제자리 복사 — 다른 객체가 들고 있는 뷰도 그대로 유효)."""
        for k, v in st["_soil"].items():
            self.soil.v[k].copy_(v.to(self.device))
        for k, v in st.items():
            if k in ("_soil", "_kind") or k not in vars(self):
                continue
            getattr(self, k).copy_(v.to(self.device))
        self.kind[:] = st["_kind"]

    def snapshot(self, ids) -> dict:
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        return dict(h=self.h[ids].half().cpu(), loose=self.loose[ids].half().cpu(), az=self.box_az[ids].cpu(),
                    design=self.design[ids].half().cpu(), soil={k: v[ids].cpu() for k, v in self.soil.v.items()},
                    work=pack_mask(self.work[ids]))   # 처음 작업 구역 (12-15 검토: 되살릴 때 남은 흙으로 다시 정하면 정답이 바뀐다)

    def restore(self, ids, snap: dict):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        self.place_box(ids, snap["az"])
        self.soil.set(ids, {k: v.to(self.device) for k, v in snap["soil"].items()})
        h, floor, pad = self._ground(ids)
        hs = snap["h"].float().to(self.device)
        # 목표면도 되살린다 (12-13 — 예전엔 0 으로 놓아 Step 3 재생·검증 지형이 학습의 무작위 목표면과 달랐다). 없는 스냅샷은 0
        d = snap.get("design")
        design = torch.zeros_like(h) if d is None else d.float().to(self.device)
        self._finish(ids, torch.maximum(hs, floor), floor, pad, design, "cut")
        self.loose[ids] = snap["loose"].float().to(self.device).clamp(min=0.0)
        sw = snap_work(snap, self.h.shape[-2:], self.device)
        if sw is not None:                                 # 저장한 처음 작업 구역 (없는 예전 스냅샷 행은 _finish 가 다시 정한 것)
            w, ok = sw
            self.work[ids] = torch.where(ok[:, None, None], w & ~self.blocked[ids], self.work[ids])

    # ─────────────────────────── 안식각 완화 ───────────────────────────
    def _relax_fields(self, h, lo, fl, cap, iters: int):
        """열 침식식 완화 한 덩어리 (core soil_height.relax 의 배치판). 경계 밖으로는 안 흐른다 (부피 보존).
        h, lo, fl, cap [N,a,b] → (h, lo, 옮긴 부피 [N]).
        이웃 8 방향은 한 번 덧댄 배열의 조각(view)으로 꺼낸다 — 방향마다 덧대면 env 1 개(보기·cpu)에서 작은 연산 수가
        시간을 먹었다 (12-10: relax 25 ms / 제어 step). 결과는 예전과 같다 (test_relax_fields_fast_matches_reference)."""
        tanr = self.soil.tan_repose[:, None, None]
        stand = self.soil.stand_height[:, None, None]
        moved = torch.zeros(h.shape[0], device=self.device)
        a, b = h.shape[-2:]
        dist = self._nb_dist
        for _ in range(iters):
            P = F.pad(h, (1, 1, 1, 1), value=float("inf"))
            hn = torch.stack([P[:, 1 + di:1 + di + a, 1 + dj:1 + dj + b] for di, dj in _NB])   # hn[k][i,j] = h[i+di, j+dj]
            e = h - hn - tanr * dist
            ex = torch.relu(e)
            collapse = ((e - lo) > stand).any(0)
            tot = ex.sum(0)
            movable = torch.where(collapse, h - fl, torch.minimum(lo, h - fl))
            out = torch.minimum(0.5 * ex.amax(0), torch.relu(movable))
            share = torch.where(tot > 0, ex / torch.where(tot > 0, tot, torch.ones_like(tot)), torch.zeros_like(ex))
            flux = share * out
            inflow = self._gather_in(flux, a, b)
            room = torch.relu(cap - h)
            scale = torch.where(inflow > room, room / torch.where(inflow > 0, inflow, torch.ones_like(inflow)),
                                torch.ones_like(inflow))
            Ps = F.pad(scale, (1, 1, 1, 1), value=1.0)
            flux = flux * torch.stack([Ps[:, 1 + di:1 + di + a, 1 + dj:1 + dj + b] for di, dj in _NB])
            sent = flux.sum(0)
            inflow = self._gather_in(flux, a, b)
            lo = lo - torch.minimum(sent, lo) + inflow
            h = h + inflow - sent
            moved = moved + sent.sum((1, 2)) * self.area
        return h, lo, moved

    @staticmethod
    def _gather_in(flux, a, b):
        """inflow[i,j] = Σ_k flux[k][i − di, j − dj] (밖은 0). flux [8,N,a,b]."""
        Pf = F.pad(flux, (1, 1, 1, 1))
        out = Pf[0, :, 1 - _NB[0][0]:1 - _NB[0][0] + a, 1 - _NB[0][1]:1 - _NB[0][1] + b].clone()
        for k in range(1, len(_NB)):
            di, dj = _NB[k]
            out += Pf[k, :, 1 - di:1 - di + a, 1 - dj:1 - dj + b]
        return out

    def _relax_fields_reference(self, h, lo, fl, cap, iters: int):
        """예전 구현 (테스트 기준)."""
        tanr = self.soil.tan_repose[:, None, None]
        stand = self.soil.stand_height[:, None, None]
        moved = torch.zeros(h.shape[0], device=self.device)
        for _ in range(iters):
            ex, collapse = [], torch.zeros_like(h, dtype=torch.bool)
            for di, dj in _NB:
                dist = self.res * math.hypot(di, dj)
                hn = _shift(h, -di, -dj, float("inf"))
                e = h - hn - tanr * dist
                ex.append(torch.relu(e))
                collapse |= (e - lo) > stand
            ex = torch.stack(ex)
            tot = ex.sum(0)
            movable = torch.where(collapse, h - fl, torch.minimum(lo, h - fl))
            out = torch.minimum(0.5 * ex.max(0).values, torch.relu(movable))
            share = torch.where(tot > 0, ex / torch.where(tot > 0, tot, torch.ones_like(tot)), torch.zeros_like(ex))
            flux = share * out
            inflow = sum(_shift(flux[k], di, dj) for k, (di, dj) in enumerate(_NB))
            room = torch.relu(cap - h)
            scale = torch.where(inflow > room, room / torch.where(inflow > 0, inflow, torch.ones_like(inflow)),
                                torch.ones_like(inflow))
            flux = torch.stack([flux[k] * _shift(scale, -di, -dj, 1.0) for k, (di, dj) in enumerate(_NB)])
            sent = flux.sum(0)
            inflow = sum(_shift(flux[k], di, dj) for k, (di, dj) in enumerate(_NB))
            lo = lo - torch.minimum(sent, lo) + inflow
            h = h + inflow - sent
            moved = moved + sent.sum((1, 2)) * self.area
        return h, lo, moved

    def relax(self, iters: int = 1):
        """격자 전체 완화. 반환: 옮긴 부피 [N] m³."""
        self.h, self.loose, moved = self._relax_fields(self.h, self.loose, self.floor, self.cap, iters)
        return moved

    def relax_local(self, center_xy: torch.Tensor, W: int, iters: int = 1):
        """버킷 둘레 W × W 칸 창만 완화 (흙이 움직이는 곳). 창 밖으로는 안 흐른다 — 가끔 relax() 로 전체를 맞춘다."""
        env, ii, jj = self._window(center_xy, W)
        h, lo, moved = self._relax_fields(self.h[env, ii, jj], self.loose[env, ii, jj], self.floor[env, ii, jj],
                                          self.cap[env, ii, jj], iters)
        self.h[env, ii, jj] = h
        self.loose[env, ii, jj] = lo
        return moved

    # ─────────────────────────── 버킷–흙 ───────────────────────────
    def _window(self, cxy: torch.Tensor, W: int):
        i0 = torch.clamp(torch.round((cxy - self.x0) / self.res).long() - W // 2, 0, self.n - W)
        ar = torch.arange(W, device=self.device)
        ii, jj = i0[:, 0:1] + ar, i0[:, 1:2] + ar
        env = torch.arange(self.N, device=self.device)[:, None, None]
        return env, ii[:, :, None], jj[:, None, :]

    def bucket_step(self, fr: dict, v_cmd: torch.Tensor, dt: float, active: torch.Tensor | None = None) -> dict:
        """버킷 한 물리 step: 깎기·담기·밀기·저항·쏟기. fr = RealArm.fk(실측 관절, 실측 차체), v_cmd [N,3] = 레버가
        여는 날끝 속도 world. active [N] bool (False 면 그 env 는 흙과 주고받지 않는다).
        반환 dict: force [N,3], point [N,3] (절삭 저항), load_force [N,3], load_point [N,3], depth, taken, spilled …"""
        arm, cfg = self.arm, self.cfg
        N, dev = self.N, self.device
        act = torch.ones(N, dtype=torch.bool, device=dev) if active is None else active
        R, pb = fr["R_bucket"], fr["bucket_pin"]
        P = arm.bucket_to_world(fr, arm.poly)                       # [N,K,3]
        ay = R[:, :, 1]
        ez = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(N, 3)
        ah = torch.cross(ay, ez, dim=-1)
        ah = ah / ah.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        rel = P - pb[:, None]
        s_poly = (rel * ah[:, None]).sum(-1)
        z_poly = P[..., 2]
        k_low = z_poly.argmin(1)
        z_edge = z_poly.gather(1, k_low[:, None])[:, 0]
        p_low = P[torch.arange(N, device=dev), k_low]
        # 실측 작용점 속도 (최저 꼭짓점, 지난 자세의 같은 점)
        if self.prev_poly is None:
            self.prev_poly = P.detach().clone()
        v_pt = (p_low - self.prev_poly[torch.arange(N, device=dev), k_low]) / dt
        v_pt = torch.where(self.has_prev[:, None], v_pt, torch.zeros_like(v_pt))
        self.prev_poly = P.detach().clone()
        # 입 선 5 점 실측 속도 (입으로 드는 양 — 아래 intake). 핀이 아래로 가는 몫은 뺀다 (core _mouth_intake 와 같다)
        Lw = arm.bucket_to_world(fr, self._lip_pts)                 # [N,5,3]
        if self.prev_mouth is None:
            self.prev_mouth = (Lw.detach().clone(), pb.detach().clone())
        Lp, pp = self.prev_mouth
        v_pin = (pb - pp) / dt
        v_pin_up = torch.cat([v_pin[:, :2], torch.relu(v_pin[:, 2:3])], -1)
        v_m = (Lw - Lp) / dt - (v_pin - v_pin_up)[:, None, :]            # [N,5,3]
        v_m = torch.where(self.has_prev[:, None, None], v_m, torch.zeros_like(v_m))
        self.prev_mouth = (Lw.detach().clone(), pb.detach().clone())
        mn0 = arm.mouth_normal
        n_m = mn0[0] * R[:, :, 0] + mn0[1] * R[:, :, 2]
        self.has_prev = self.has_prev | act
        # 창
        W = int(cfg.bucket_window)
        env, ii, jj = self._window(P[..., :2].mean(1), W)
        hw, fw, lw = self.h[env, ii, jj], self.floor[env, ii, jj], self.loose[env, ii, jj]
        bw = self.blocked[env, ii, jj]
        Xw = self.x0 + (ii.float() + 0.5) * self.res
        Yw = self.y0 + (jj.float() + 0.5) * self.res
        rx, ry = Xw - pb[:, 0, None, None], Yw - pb[:, 1, None, None]
        s_c = rx * ah[:, 0, None, None] + ry * ah[:, 1, None, None]
        y_c = rx * ay[:, 0, None, None] + ry * ay[:, 1, None, None]
        half_w = arm.width / 2
        strip = y_c.abs() <= half_w
        # 다각형 세로 교선
        s1, z1 = s_poly[:, None, None, :], z_poly[:, None, None, :]
        s2, z2 = torch.roll(s_poly, -1, 1)[:, None, None, :], torch.roll(z_poly, -1, 1)[:, None, None, :]
        sc = s_c[..., None]
        lo_s, hi_s = torch.minimum(s1, s2), torch.maximum(s1, s2)
        hit = (sc >= lo_s) & (sc < hi_s) & ((hi_s - lo_s) > 1e-9)
        tt = (sc - s1) / torch.where((s2 - s1).abs() > 1e-9, s2 - s1, torch.ones_like(s2))
        zz = z1 + tt * (z2 - z1)
        inf = torch.tensor(float("inf"), device=dev)
        zlo = torch.where(hit, zz, inf).min(-1).values
        inside = strip & torch.isfinite(zlo) & act[:, None, None]
        zlo = torch.where(inside, zlo, inf)
        # 절삭 깊이 기준면: 앞·뒤 ring 안 흙 높이 (움직이는 쪽에 무게) + 묻힌 칸 최고
        speed = v_cmd.norm(dim=-1)
        u = v_cmd / speed[:, None].clamp(min=1e-9)
        u = torch.where(speed[:, None] > 1e-9, u, torch.zeros_like(u))
        fs = (u * ah).sum(-1)
        smin, smax = s_poly.min(1).values[:, None, None], s_poly.max(1).values[:, None, None]
        ring = float(I.REAL_SOIL_RING_M)
        front = strip & (s_c > smax) & (s_c <= smax + ring)
        back = strip & (s_c < smin) & (s_c >= smin - ring)
        under = inside & (hw > zlo)
        aw = float(I.REAL_SOIL_AHEAD_WEIGHT)
        def mean_of(mask):
            cnt = mask.sum((1, 2)).float()
            return (hw * mask).sum((1, 2)) / cnt.clamp(min=1), cnt > 0
        mf, vf = mean_of(front)
        mb, vb = mean_of(back)
        wf, wb = (1 + aw * torch.relu(fs)) * vf, (1 + aw * torch.relu(-fs)) * vb
        hu = torch.where(under, hw, torch.full_like(hw, -float("inf"))).amax((1, 2))
        vu = under.any(2).any(1)
        wu = vu.float()
        num = wf * mf + wb * mb + wu * torch.where(vu, hu, torch.zeros_like(hu))
        den = wf + wb + wu
        h_ref = num / den.clamp(min=1e-9)
        depth = torch.where(den > 0, torch.clamp(h_ref - z_edge, 0.0, float(I.REAL_SOIL_MAX_DEPTH_M)),
                            torch.zeros_like(h_ref))
        # 입으로 들 수 있는 부피 (버킷 = 입만 열린 고체, 사용자 12-10 — core _mouth_intake 와 같다): 입 선 5 점마다
        # [둘레 흙 높이 h_ref 아래 × 날끝 앞섬 비율 × 입 법선 방향 속도⁺] × 조각 넓이 × dt
        imm = ((Lw[..., 2] < h_ref[:, None]) & (den > 0)[:, None]).float()        # [N,5] 점마다 잠김
        edge = -(arm.blade_dir[0] * R[:, :, 0] + arm.blade_dir[1] * R[:, :, 2])
        lead = torch.relu((v_m * edge[:, None, :]).sum(-1)) / v_m.norm(dim=-1).clamp(min=1e-9)
        flux = torch.relu((v_m * n_m[:, None, :]).sum(-1)) * lead * imm
        intake = self.mouth_len / Lw.shape[1] * self.inner_w * flux.sum(1) * dt
        # 접촉
        clear = torch.where(inside, zlo - hw, inf).amin((1, 2))
        tol, band = float(I.REAL_SOIL_CONTACT_TOL_M), float(I.REAL_SOIL_CONTACT_BAND_M)
        cw = torch.where(torch.isfinite(clear), torch.clamp(1.0 - (clear - tol) / band, 0.0, 1.0),
                         torch.zeros_like(clear))
        contact = cw > 0
        # 저항 (McKyes 쐐기식, 팔 평면)
        u_pl = u - (u * ay).sum(-1, keepdim=True) * ay
        sp = u_pl.norm(dim=-1)
        up = u_pl / sp[:, None].clamp(min=1e-9)
        bd = arm.blade_dir
        t_pl = bd[0] * R[:, :, 0] + bd[1] * R[:, :, 2]
        nrm = torch.cross(ay, up, dim=-1)
        flip = (nrm[:, 2] < -1e-6) | ((nrm[:, 2].abs() <= 1e-6) & ((nrm * t_pl).sum(-1) < 0))
        nrm = torch.where(flip[:, None], -nrm, nrm)
        rho = torch.atan2((nrm * t_pl).sum(-1), -(up * t_pl).sum(-1))
        lo_r, hi_r = (math.radians(a) for a in I.REAL_SOIL_RAKE_CLIP_DEG)
        rho = torch.clamp(rho, lo_r, hi_r)
        sb = self.soil
        delta = torch.full_like(rho, sb.delta)
        P_fee = fee_force(depth, arm.width, rho, sb.gamma, sb.v["cohesion_pa"], sb.phi, delta)
        eps = float(I.REAL_SOIL_SPEED_EPS_M_S)
        lift = torch.relu(up[:, 2])
        scale = speed / (speed + eps) * (1 - lift) * sp
        F_t = P_fee * torch.sin(rho + delta) * scale
        on = contact & (depth > 0) & (sp > 1e-6)
        F_new = torch.where(on[:, None], -F_t[:, None] * up + float(I.REAL_SOIL_NORMAL_RATIO) * F_t[:, None] * nrm,
                            torch.zeros_like(up))
        lat = (u * ay).sum(-1)
        on_lat = contact & (depth > 0) & (lat.abs() > float(I.REAL_SOIL_LATERAL_MIN))
        # 옆판 폭 = 지금 버킷 옆모습의 수평 길이 (core 와 같다 — 버킷 링크 x 길이 고정값 0.182 m 를 쓰면 기울어진 버킷에서 27 % 컸다, 12-10)
        s_len = (s_poly.max(1).values - s_poly.min(1).values)
        P_lat = fee_force(depth, s_len, torch.full_like(rho, math.pi / 2), sb.gamma,
                          sb.v["cohesion_pa"], sb.phi, delta)
        F_new = F_new + torch.where(on_lat[:, None], (-torch.sign(lat) * P_lat * lat.abs() * speed / (speed + eps))[:, None]
                                    * ay, torch.zeros_like(ay))
        alpha = float(I.REAL_SOIL_FORCE_ALPHA)
        self.force = torch.where(contact[:, None], self.force + alpha * (cw[:, None] * F_new - self.force),
                                 torch.zeros_like(self.force))
        # 소산 조건 (흙은 버킷을 밀어내지 않는다)
        F_app = self.force.clone()
        v_pl = v_pt - (v_pt * ay).sum(-1, keepdim=True) * ay
        vn = v_pl.norm(dim=-1)
        vh = v_pl / vn[:, None].clamp(min=1e-9)
        pw = (F_app * vh).sum(-1)
        vref = float(I.REAL_SOIL_SEPARATE_V_M_S)
        cut = (vn > 1e-9) & (pw > 0)
        F_app = F_app - torch.where(cut, torch.clamp(vn / vref, max=1.0) * pw, torch.zeros_like(pw))[:, None] * vh
        F_lat, v_lat = (F_app * ay).sum(-1), (v_pt * ay).sum(-1)
        cl = F_lat * v_lat > 0
        F_app = F_app - torch.where(cl, torch.clamp(v_lat.abs() / vref, max=1.0) * F_lat, torch.zeros_like(F_lat))[:, None] * ay
        F_app = torch.where(act[:, None], F_app, torch.zeros_like(F_app))
        # ── 깎기 ──
        new_h = torch.maximum(torch.where(under, zlo, hw), fw)
        dh = torch.where(under, torch.relu(hw - new_h), torch.zeros_like(hw))
        from_loose = torch.minimum(dh, lw)
        bank = dh - from_loose
        A = self.area
        swell = sb.v["swell"]
        v_bank = bank.sum((1, 2)) * A
        vol = from_loose.sum((1, 2)) * A + v_bank * swell
        mn = arm.mouth_normal
        mouth_n = mn[0] * R[:, :, 0] + mn[1] * R[:, :, 2]
        # 입을 지나 들어온 몫만 담고 몸체가 지나간 흙은 밀린다 (사용자 12-10, core 와 같다)
        take = torch.minimum(torch.minimum(vol, intake), torch.relu(self.heaped_capacity - self.load))
        take = take.masked_fill(self.load_locked, 0.0)
        push = vol - take
        carved = dh.sum((1, 2)) > 0
        # 밀린 흙: 버킷 둘레 고리 (앞쪽 가중)
        Rp = float(I.REAL_SOIL_PUSH_R_M)
        ds = torch.relu(torch.maximum(smin - s_c, s_c - smax))
        dy = torch.relu(y_c.abs() - half_w)
        dist = torch.hypot(ds, dy)
        ringm = (dist > 0) & (dist <= Rp) & ~inside & ~bw
        dir_s = torch.sign(s_c - torch.clamp(s_c, smin, smax))
        dir_y = torch.sign(y_c) * (dy > 0)
        nn_ = torch.hypot(dir_s * ds, dir_y * dy)
        us, uy = fs[:, None, None], lat[:, None, None]
        uh = torch.hypot(us, uy)
        ahead = torch.where((nn_ > 0) & (uh > 1e-6), (dir_s * ds * us + dir_y * dy * uy) / (nn_ * uh).clamp(min=1e-12),
                            torch.zeros_like(nn_))
        wgt = torch.where(ringm, (1 - dist / Rp) * (1 + aw * torch.relu(ahead)), torch.zeros_like(dist))
        wsum = wgt.sum((1, 2))
        push_ok = wsum > 0
        add = torch.where(push_ok[:, None, None], (push / A)[:, None, None] * wgt / wsum.clamp(min=1e-12)[:, None, None],
                          torch.zeros_like(wgt))
        # 받을 칸이 없으면 못 민 만큼 깎은 칸에 흐트러진 흙으로 되돌린다 (장부 보존)
        back_dh = torch.where((~push_ok & (push > 0))[:, None, None],
                              (push / A)[:, None, None] * dh / dh.sum((1, 2)).clamp(min=1e-12)[:, None, None],
                              torch.zeros_like(dh))
        h_new = new_h + add + back_dh
        l_new = lw - from_loose + add + back_dh
        self.h[env, ii, jj] = torch.where(inside | ringm | (back_dh > 0), h_new, hw)
        self.loose[env, ii, jj] = torch.where(inside | ringm | (back_dh > 0), l_new, lw)
        self.load = self.load + take
        self.swell_m3 = self.swell_m3 + v_bank * (swell - 1)
        self.pushed_m3 = self.pushed_m3 + torch.where(push_ok, push, torch.zeros_like(push))
        # 버킷이 차지한 칸: 안식각 완화가 아랫면 위로 못 흘러든다
        self.cap = self.cap0.clone()
        self.cap[env, ii, jj] = torch.minimum(self.cap0[env, ii, jj], zlo)
        # ── 쏟기 ──
        spilled, boxed = self._spill(fr, R, mouth_n, dt, act & ~carved & ~self.load_locked)
        load_c = arm.bucket_to_world(fr, arm.load_center[None])[:, 0]
        load_f = torch.zeros_like(load_c)
        load_f[:, 2] = -self.load * (sb.v["density"] / swell) * G
        self.last = dict(force=F_app, point=p_low, load_force=load_f, load_point=load_c, depth=depth, rho=rho,
                         fee=P_fee, taken=take, pushed=push, spilled=spilled, boxed=boxed, contact=cw,
                         clearance=clear)
        return self.last

    def _spill(self, fr, R, mouth_n, dt, can):
        """붙들 수 있는 양을 넘친 흙을 낮은 입 가장자리로 (상자 위면 상자로). 반환: (쏟은 m³ [N], 상자로 간 m³ [N])."""
        arm, dev = self.arm, self.device
        N = self.N
        up = torch.tensor([0.0, 0.0, 1.0], device=dev)
        cos_t = torch.clamp((mouth_n * up).sum(-1), -1.0, 1.0)
        theta = torch.rad2deg(torch.acos(cos_t))
        full, empty = I.REAL_SOIL_HOLD_DEG
        struck = self.cap_struck * torch.clamp((empty - theta) / (empty - full), 0.0, 1.0)
        phi = torch.deg2rad(self.soil.v["repose_deg"])
        th = torch.deg2rad(theta)
        heap = self.heap_capacity * torch.clamp(1 - torch.sin(torch.minimum(th, phi)) ** 2 / torch.sin(phi) ** 2, 0.0, 1.0)
        excess = self.load - (struck + heap)
        want = torch.where(can & (self.load > 0) & (excess > 0),
                           torch.minimum(excess, torch.full_like(excess, self.cap_struck * I.REAL_SOIL_SPILL_RATE * dt)),
                           torch.zeros_like(excess))
        zero = torch.zeros(N, device=dev)
        if not bool((want > 0).any()):
            return zero, zero
        lip = arm.bucket_to_world(fr, arm.lip)                      # [N,2,3]
        mid = lip.mean(1)
        e1 = (lip[:, 1] - lip[:, 0]) / max(self.mouth_len, 1e-9)
        e2 = R[:, :, 1]
        d = -up - (-up * mouth_n).sum(-1, keepdim=True) * mouth_n
        dn = d.norm(dim=-1, keepdim=True)
        d = d / dn.clamp(min=1e-9)
        drop = mid + (self.mouth_len / 2) * (d * e1).sum(-1, keepdim=True) * e1 + (self.inner_w / 2) * (d * e2).sum(-1, keepdim=True) * e2
        drop = torch.where(dn > 1e-6, drop, mid)
        u, v = self.box_frame(drop[:, None, :2])
        in_box = (u[:, 0].abs() <= self.box_half_in[0]) & (v[:, 0].abs() <= self.box_half_in[1]) & (drop[:, 2] > self.box_floor)
        boxed = torch.where(in_box, want, zero)
        self.box_m3 = self.box_m3 + boxed
        self.load = self.load - boxed
        ground = ~in_box & (want > 0)
        put = self._deposit(drop, torch.where(ground, want, zero))
        self.load = self.load - put
        self.spilled_m3 = self.spilled_m3 + put
        return put + boxed, boxed

    def _deposit(self, p: torch.Tensor, vol: torch.Tensor) -> torch.Tensor:
        """p [N,3] 둘레 원(I.REAL_SOIL_SPILL_R_M)에 흐트러진 흙을 쌓는다. 입이 흙에 묻혔으면(원 안 흙이 입보다 높으면) 안 쏟는다.
        한 칸이 한 step 에 I.REAL_SOIL_SPILL_MAX_RISE_M 넘게 솟지 않게. 반환: 쌓은 부피 [N]."""
        r = float(I.REAL_SOIL_SPILL_R_M)
        W = 2 * int(math.ceil(r / self.res)) + 2
        env, ii, jj = self._window(p[:, :2], W)
        hw = self.h[env, ii, jj]
        Xw = self.x0 + (ii.float() + 0.5) * self.res
        Yw = self.y0 + (jj.float() + 0.5) * self.res
        dist = torch.hypot(Xw - p[:, 0, None, None], Yw - p[:, 1, None, None])
        disk = dist <= r
        gmax = torch.where(disk, hw, torch.full_like(hw, -float("inf"))).amax((1, 2))
        ok = (vol > 0) & (gmax <= p[:, 2] - 0.005)
        w = torch.clamp(1 - dist / r, min=0.0)
        w = torch.where((self.cap[env, ii, jj] - hw < 0.02) | self.blocked[env, ii, jj], torch.zeros_like(w), w)
        ws = w.sum((1, 2))
        ok = ok & (ws > 0)
        wmax = w.amax((1, 2)).clamp(min=1e-12)
        vmax = float(I.REAL_SOIL_SPILL_MAX_RISE_M) * self.area * ws / wmax
        v = torch.where(ok, torch.minimum(vol, vmax), torch.zeros_like(vol))
        dh = (v / self.area)[:, None, None] * w / ws.clamp(min=1e-12)[:, None, None]
        self.h[env, ii, jj] = hw + dh
        self.loose[env, ii, jj] = self.loose[env, ii, jj] + dh
        return v

    def reset_truck(self, ids_mask: torch.Tensor):
        """[사용자 12-09] 덤프가 끝나면 덤프트럭 안 흙을 리셋한다 (실어 보낸 것으로 세어 장부는 그대로)."""
        self.shipped_m3 = self.shipped_m3 + torch.where(ids_mask, self.box_m3, torch.zeros_like(self.box_m3))
        self.box_m3 = torch.where(ids_mask, torch.zeros_like(self.box_m3), self.box_m3)
        self.trucks = self.trucks + ids_mask.long()

    def bucket_clearance(self, fr: dict, ids=None) -> torch.Tensor:
        """버킷과 그 밑 땅 사이 최소 거리 (m). ids를 주면 fr과 같은 순서로 그 환경만 검사한다.
        버킷 옆모습을 양 옆판(± 폭/2)과 그 사이에서 재고, 밑 땅 = 흙 높이,
        덤프 상자 바깥 발자국 안이면 상자 벽 위끝(box_wall_top)."""
        arm = self.arm
        if getattr(self, "_clr_pts", None) is None:                        # 옆모습 둘레를 ≤ 2 cm 로 나눈 점 (버킷 링크 x, z)
            poly, pts_ = arm.poly, []
            for i in range(len(poly)):
                a_, b_ = poly[i], poly[(i + 1) % len(poly)]
                k = max(1, int(math.ceil(float((b_ - a_).norm()) / 0.02)))
                for j in range(k):
                    pts_.append(a_ + (b_ - a_) * (j / k))
            self._clr_pts = torch.stack(pts_)
        P = arm.bucket_to_world(fr, self._clr_pts)                         # [N,K,3]
        ys = torch.linspace(-arm.width / 2, arm.width / 2, 7, device=self.device)
        pts = (P[:, None] + ys[None, :, None, None] * fr["R_bucket"][:, None, None, :, 1]).flatten(1, 2)
        h = self.h if ids is None else self.h[ids]
        hmax = F.max_pool2d(h.unsqueeze(1), 3, 1, 1)[:, 0]               # 표본 사이 봉우리를 놓치지 않게 (± 한 칸)
        g = self.sample(hmax, pts[..., :2])
        u, v = self.box_frame(pts[..., :2], ids)
        over_box = (u.abs() <= self.box_half_out[0]) & (v.abs() <= self.box_half_out[1])
        g = torch.where(over_box, torch.maximum(g, torch.full_like(g, self.box_wall_top)), g)
        return (pts[..., 2] - g).amin(1)

    # ─────────────────────────── 관측용 ───────────────────────────
    def box_mask(self, xy: torch.Tensor) -> torch.Tensor:
        u, v = self.box_frame(xy)
        return (u.abs() <= self.box_half_out[0]) & (v.abs() <= self.box_half_out[1])
