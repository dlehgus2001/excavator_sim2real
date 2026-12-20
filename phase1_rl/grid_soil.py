"""
grid_soil.py — 1차 연구 RL 의 흙을 main-2 `soil_grid`(Warp GPU 1 cm 격자, teleop_real --site cut|trench 와 같은 흙)로 (12-13 사용자).

`GridTerrain` 은 task·trainer·평가·보기가 쓰는 `terrain.Terrain` 의 인터페이스를 그대로 낸다:
  - 흙 상태(표면·풀린 흙·궤도 자국·트럭 적재함·버킷 적재·날아가는 흙)는 soil_grid.SoilBatch 가 GPU 에 그대로 들고, torch 는
    `wp.to_torch` 로 같은 메모리를 본다(복사 없음).
  - 버킷·궤도·차체–흙 힘은 soil_grid.coupling.WorksiteContact 가 PhysX 링크 자세 [N,5,7] 에서 구한다 (5 링크 = base_link·cab·
    boom·stick·bucket, 월드 축). 백엔드가 그 힘을 링크에 건다.
  - 분석 격자(보상 E·RMSE·관측·목표면) = soil 격자에서 잘라 낸 정사각형 (기본 192 × 192 칸 = ±0.96 m, 1 cm). 복사본 `h` 는
    `sync()` 때 갱신한다 (제어 step 마다 한 번).
  - 지형 랜덤화: 예전 생성기(`Terrain.generate_cut` — 더미 모양·높이·위치·재질·매끄러운 목표면)를 **굴착기 좌표**에서 돌리고,
    soil_grid 의 덤프 트럭이 한 곳(왼쪽 45°)에 고정이라 트럭 방위 무작위는 **굴착기 시작 yaw** 로 낸다: ψ = 트럭 방위 − β
    (β = 굴착기 좌표의 트럭 방위). 정책은 굴착기 좌표만 보므로 트럭 방위를 바꾼 것과 같다. 생성한 장을 ψ 만큼 돌려 월드에 쓴다.
  - 안식각 완화·흘림·비행·트럭 넘침은 soil_grid 커널이 한다 (relax 는 아무것도 안 한다).

좌표: env 원점 = 처음 선회축이 지면과 만나는 점 = soil 격자 원점 (soil_grid make_site 와 같다).
"""
from __future__ import annotations

import contextlib
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from excavator_core import interface as I
from .config import ErrorCfg, TerrainCfg
from .geometry import RealArm, wrap
from .terrain import SoilBatch as ParamBatch
from .terrain import Terrain, pack_mask, snap_work

_GEN_CHUNK = 128            # 생성기(예전 Terrain) 한 번에 만드는 지형 수 — 메모리 (192² × 필드 여러 장)


def _wp():
    import warp as wp
    return wp


def _stream(device: torch.device):
    """warp 커널을 torch 의 현재 CUDA 스트림에 — torch 연산과 순서가 섞이지 않게."""
    if device.type != "cuda":
        return contextlib.nullcontext()
    wp = _wp()
    return wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device)))


def grid_cfg(cfg: TerrainCfg) -> TerrainCfg:
    """soil_grid 분석 격자에 맞춘 지형 설정 사본 (1 cm 칸, high_obs_n 배수)."""
    c = copy.deepcopy(cfg)
    res = float(I.REAL_SOIL_RES_M)
    n = int(cfg.grid_n_soil)
    c.grid_n = n
    c.extent_m = n * res
    return c


class GridTerrain(Terrain):
    """soil_grid 흙 + 예전 Terrain 질의(E·RMSE·표본·간격)."""

    def __init__(self, n_envs: int, cfg: TerrainCfg, err: ErrorCfg, arm: RealArm, device, seed: int = 0):
        wp = _wp()
        from soil_grid import kernels as K
        from soil_grid.solver import SoilBatch, configure_warp, make_site
        configure_warp()
        cfg = grid_cfg(cfg)
        self.N, self.cfg, self.err, self.arm = n_envs, cfg, err, arm
        self.device = torch.device(device)
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.K = K
        self.site = make_site("cut")
        f = self.site.field
        self.res = float(f.res)
        n = self.n = int(cfg.grid_n)
        if abs(cfg.extent_m / n - self.res) > 1e-9:
            raise ValueError("분석 격자 칸은 soil 격자 칸과 같아야 한다")
        self.x0 = self.y0 = -cfg.extent_m / 2
        self.i0 = int(round((self.x0 - f.x0) / self.res))
        self.j0 = int(round((self.y0 - f.y0) / self.res))
        if self.i0 < 0 or self.j0 < 0 or self.i0 + n > f.shape[0] or self.j0 + n > f.shape[1]:
            raise ValueError(f"분석 격자 ±{cfg.extent_m / 2:.2f} m 가 soil 격자 밖")
        self.area = self.res ** 2
        c = self.x0 + (torch.arange(n, device=self.device, dtype=torch.float32) + 0.5) * self.res
        self.xs = c
        self.X, self.Y = torch.meshgrid(c, c, indexing="ij")
        # soil_grid (env 마다 독립, 같은 작업장 배치)
        self.wp_device = "cuda:" + str(self.device.index or 0) if self.device.type == "cuda" else "cpu"
        with _stream(self.device):
            self.batch = SoilBatch(n_envs, site=self.site, material="default", device=self.wp_device,
                                   dt=1.0 / I.PHYSICS_HZ)
        s = self.batch.s
        self.cells = wp.to_torch(s.ground.cells)                       # [N, nx, ny, 4] 표면·풀린 흙·자국·버킷 아래 여유
        self.bed = wp.to_torch(s.truck.bed.cells)                      # [N, bx, by, 4] 적재함 흙
        self.ground_dep = wp.to_torch(s.ground.deposit)
        self.bed_dep = wp.to_torch(s.truck.bed.deposit)
        self._load = wp.to_torch(s.load)
        self.load_locked = wp.to_torch(s.load_locked)
        self._valid = wp.to_torch(s.valid)                             # 버킷 속도 기록 (순간 이동 뒤 다시 쌓게)
        self._intent = wp.to_torch(self.batch.intent)
        self.box_floor_z = float(self.site.box.floor_z)
        self.bed_area = float(s.truck.bed.dx) ** 2
        h0 = torch.as_tensor(np.asarray(self.site.h0), dtype=torch.float32, device=self.device)
        blk = torch.as_tensor(np.asarray(self.site.blocked), dtype=torch.bool, device=self.device)
        self.h0_full, self.blocked_full = h0, blk
        crop = (slice(self.i0, self.i0 + n), slice(self.j0, self.j0 + n))
        self.crop = crop
        self.blocked = blk[crop].expand(n_envs, n, n)
        self.h = torch.zeros(n_envs, n, n, device=self.device)
        self.design = torch.zeros_like(self.h)
        self.work = torch.zeros(n_envs, n, n, dtype=torch.bool, device=self.device)
        self.floor = torch.full((1, n, n), float(self.site.rigid_floor_z), device=self.device).expand(n_envs, n, n)
        self.soil = ParamBatch(n_envs, self.device)
        # 덤프 상자 = soil_grid 트럭 (월드 고정)
        b = I.REAL_DUMP_BOX
        bx = self.site.box
        self.box_half_in = (b["inner_len"] / 2, b["inner_w"] / 2)
        self.box_half_out = (b["inner_len"] / 2 + b["wall"], b["inner_w"] / 2 + b["wall"])
        self.box_rim = b["floor_t"] + b["inner_h"]
        self.box_floor = b["floor_t"]
        self.box_wall_top = self.box_rim + b.get("front_extra_h", 0.0)
        self.box_az = torch.full((n_envs,), float(bx.yaw), device=self.device)
        self.box_c = torch.tensor([float(bx.origin[0]), float(bx.origin[1])], device=self.device).expand(n_envs, 2)
        self.box_cap_m3 = b["inner_len"] * b["inner_w"] * b["inner_h"]
        self.yaw0 = torch.zeros(n_envs, device=self.device)            # 굴착기 시작 yaw (트럭 방위 무작위)
        self.trucks = torch.zeros(n_envs, dtype=torch.long, device=self.device)
        self.shipped_m3 = torch.zeros(n_envs, device=self.device)
        self.kind = ["cut"] * n_envs
        bg = arm.bucket
        self.cap_struck = float(bg.capacity)
        self.mouth_len, self.inner_w = float(bg.mouth_len), float(bg.inner_width)
        self.E0 = torch.zeros(n_envs, device=self.device)
        self.V0 = torch.zeros(n_envs, device=self.device)
        self.empty_m3 = 2e-5                                           # 배토 '다 쏟음': 버킷 흙 < 20 mL (평적 1.47 L 의 1.4 %)
        self.swell_m3 = self.spilled_m3 = self.pushed_m3 = torch.zeros(n_envs, device=self.device)  # (예전 장부 이름 — 안 쓴다)
        self.last = {}
        self.contact = None
        self.link_source = None                                        # () → [N,5,7] 월드 링크 자세 (xyz, xyzw)
        self.origins = torch.zeros(n_envs, 3, device=self.device)
        self._gen_t = None
        self._clr_pts = None

    # ─────────────────────────── 연결 ───────────────────────────
    def attach(self, link_source, origins: torch.Tensor | None = None):
        """몸체 연결: link_source() → [N,5,7] (I.real_shape.LINKS 순서, 월드 xyz + 쿼터니언 xyzw), origins [N,3] env 원점."""
        wp = _wp()
        from soil_grid.coupling import WorksiteContact
        self.link_source = link_source
        if origins is not None:
            self.origins = origins.to(self.device, torch.float32).contiguous().clone()
        with _stream(self.device):
            self.contact = WorksiteContact(self.batch, wp.from_torch(self.origins, dtype=wp.vec3))
        self._forces = wp.to_torch(self.contact.forces)
        self._torques = wp.to_torch(self.contact.torques)
        self._points = wp.to_torch(self.contact.points)

    # ─────────────────────────── 상태 ───────────────────────────
    @property
    def load(self) -> torch.Tensor:
        """버킷에 담긴 흙 (흐트러진 부피 m³) [N] — soil_grid 상태 (읽기 전용으로 쓴다)."""
        return self._load

    @property
    def box_m3(self) -> torch.Tensor:
        """적재함 안 흙 (흐트러진 부피 m³) [N] = 쌓인 높이 + 착지 대기."""
        h = torch.relu(self.bed[..., 0] - self.box_floor_z).sum((1, 2))
        return (h + self.bed_dep.sum((1, 2))) * self.bed_area

    @property
    def loose(self) -> torch.Tensor:
        return self.cells[:, self.crop[0], self.crop[1], 1]

    def sync(self):
        """분석 격자 높이 h ← soil 표면 (제어 step 끝·리셋 뒤)."""
        self.h.copy_(self.cells[:, self.crop[0], self.crop[1], 0])

    def ledger(self) -> torch.Tensor:
        """부피 장부 [N] (soil_grid invariant 와 같은 항): 지면 + 버킷 + 비행 + 착지 대기 + 적재함 + 반출 + 밖 − 부푼 양."""
        wp = _wp()
        s = self.batch.s
        led = wp.to_torch(s.ledger)
        pk = wp.to_torch(s.packet)[..., 3].sum(1)
        ground = self.cells[..., 0].double().sum((1, 2)) * self.area + self.ground_dep.double().sum((1, 2)) * self.area
        bed = (self.bed[..., 0].double() - self.box_floor_z).clamp(min=0).sum((1, 2)) * self.bed_area
        return (ground + self._load.double() + pk.double() + bed + self.bed_dep.double().sum((1, 2)) * self.bed_area
                + self.shipped_m3.double() + led[:, self.K.LOST] - led[:, self.K.SWELL])

    # ─────────────────────────── 생성 (예전 생성기 → 회전 → soil) ───────────────────────────
    def _helper(self, m: int) -> Terrain:
        if self._gen_t is None or self._gen_t.N < m:
            self._gen_t = Terrain(max(m, min(self.N, _GEN_CHUNK)), self.cfg, self.err, self.arm, self.device)
        self._gen_t.gen = self.gen
        return self._gen_t

    def _material_rows(self, ids) -> torch.Tensor:
        """soil_grid 재질 행 [m,7] = 밀도·점착력·Kp·tan 안식각·부피팽창·자립고·고봉 부피 (solver.material_row 와 같다)."""
        v = self.soil.v
        phi = torch.deg2rad(v["friction_deg"][ids])
        tanr = torch.tan(torch.deg2rad(v["repose_deg"][ids]))
        dens, coh = v["density"][ids], v["cohesion_pa"][ids]
        kp = torch.tan(math.pi / 4 + phi / 2) ** 2
        stand = 4 * coh / (dens * 9.81) * torch.tan(math.pi / 4 + phi / 2)
        heap = tanr * float(self.K.B.heap_volume(1.0))                  # soil_grid 버킷 고봉 (tan 에 비례)
        return torch.stack([dens, coh, kp, tanr, v["swell"][ids], stand, heap], -1).float().contiguous()

    def _rotate_to_world(self, fields, psi: torch.Tensor, ext: float):
        """굴착기 좌표 장 [m,a,a] (한 변 ext, 원점 가운데) → 월드 분석 격자 [m,n,n] (yaw ψ 만큼 돌림, 밖은 0)."""
        c, s = torch.cos(psi)[:, None, None], torch.sin(psi)[:, None, None]
        X, Y = self.X[None], self.Y[None]
        xm = c * X + s * Y                                              # 월드 → 굴착기 좌표 (R(−ψ))
        ym = -s * X + c * Y
        g = torch.stack([ym / (ext / 2), xm / (ext / 2)], -1)            # grid_sample: (열 = y, 행 = x), [−1, 1]
        out = []
        for fld in fields:
            out.append(F.grid_sample(fld.unsqueeze(1).float(), g, mode="bilinear", padding_mode="zeros",
                                     align_corners=False)[:, 0])
        return out

    def _write(self, ids, h, loose, design, kind, yaw, rows, work=None):
        """분석 격자 h·loose·design [m,n,n] (월드) 를 soil 에 쓴다 + 장부·작업 구역.
        work = (bool [m,n,n], 행마다 유효 [m]) 이면 유효한 행은 그 구역 (스냅샷 되살리기), 아니면 흙–목표면 차로 정한다."""
        wp = _wp()
        m = len(ids)
        nx, ny = self.cells.shape[1:3]
        full = self.h0_full.expand(m, nx, ny).clone()
        lo_full = torch.zeros_like(full)
        inner = torch.zeros(nx, ny, dtype=torch.bool, device=self.device)
        inner[self.crop] = True
        full[:, self.crop[0], self.crop[1]] = h
        lo_full[:, self.crop[0], self.crop[1]] = loose
        keep = self.blocked_full | ~inner
        full = torch.where(keep[None], self.h0_full[None], full)
        lo_full = torch.where(keep[None], torch.zeros_like(lo_full), lo_full)
        ids_i = ids.to(torch.int32).contiguous()
        with _stream(self.device):
            self.batch.reset_device(wp.from_torch(ids_i if self.device.type == "cuda" else ids_i.cpu()),
                                    wp.from_torch(rows))
        new = torch.stack([full, lo_full, torch.zeros_like(full), torch.full_like(full, self.K.FREE)], -1)
        self.cells[ids] = new
        self.yaw0[ids] = yaw
        blk = self.blocked[ids]
        self.design[ids] = torch.where(blk, h, design)               # 트럭 자리 = 흙 높이 (오차 0)
        tol = self.err.work_tol_m
        need = ((h - self.design[ids]).abs() > tol).float().unsqueeze(1)
        k = 2 * int(round(self.err.work_margin_m / self.res)) + 1
        new_work = (F.max_pool2d(need, k, 1, k // 2)[:, 0] > 0) & ~blk
        if work is not None:
            w, ok = work
            new_work = torch.where(ok[:, None, None], w & ~blk, new_work)
        self.work[ids] = new_work
        for i in ids.tolist():
            self.kind[i] = kind
        self.shipped_m3[ids] = 0.0
        self.trucks[ids] = 0
        self.sync()
        self.E0[ids] = self.error()[ids]
        self.V0[ids] = self.remaining_m3()[ids]

    def _from_helper(self, ids, make, kind: str):
        """예전 생성기 make(helper, arange(m), 이 덩어리의 ids 행 slice) 로 굴착기 좌표 지형 → 트럭 방위로 yaw ψ → 월드에 쓴다."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        for k0 in range(0, len(ids), _GEN_CHUNK):
            sub = ids[k0:k0 + _GEN_CHUNK]
            m = len(sub)
            ht = self._helper(m)
            loc = torch.arange(m, device=self.device)
            make(ht, loc, slice(k0, k0 + m))                               # 이 덩어리의 행 (지정한 덤프 방위 등)
            beta = ht.box_az[loc]
            psi = wrap(self.box_az[sub] - beta)
            h, design = self._rotate_to_world([ht.h[loc], ht.design[loc]], psi, ht.cfg.extent_m)
            for key in ParamBatch.KEYS:
                self.soil.v[key][sub] = ht.soil.v[key][loc]
            self._write(sub, h, torch.zeros_like(h), design, kind, psi, self._material_rows(sub))

    def generate_cut(self, ids: torch.Tensor, dump_az: torch.Tensor | None = None):
        """절토(학습): 예전 생성기와 같은 분포 (더미·재질·매끄러운 목표면), dump_az = 굴착기 좌표의 트럭 방위."""
        n_ids = len(torch.as_tensor(ids))
        if dump_az is not None:
            dump_az = torch.as_tensor(dump_az, dtype=torch.float32).reshape(-1)
            if len(dump_az) != n_ids:
                dump_az = dump_az.expand(n_ids)

        def make(ht, loc, rows):
            ht.generate_cut(loc, None if dump_az is None else dump_az[rows])      # 덩어리마다 제 행 (12-13 검토: 예전엔 늘 앞 행)
        self._from_helper(ids, make, "cut")

    def make_trench(self, ids: torch.Tensor, dump_az: float | None = None, material: str = "default"):
        self._from_helper(ids, lambda ht, loc, rows: ht.make_trench(loc, dump_az, material), "trench")

    def make_nominal_cut(self, ids, dump_az: float | None = None, material: str = "default"):
        self._from_helper(ids, lambda ht, loc, rows: ht.make_nominal_cut(loc, dump_az, material), "cut")

    # ── 중간 지형 스냅샷 (Terrain Replay Buffer) ──
    def snapshot(self, ids) -> dict:
        """월드 분석 격자 그대로 (frame 'world') + 굴착기 좌표 트럭 방위 az(= β) + 목표면."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        return dict(frame="world", h=self.h[ids].half().cpu(), loose=self.loose[ids].half().cpu(),
                    design=self.design[ids].half().cpu(), az=wrap(self.box_az[ids] - self.yaw0[ids]).cpu(),
                    soil={k: v[ids].cpu() for k, v in self.soil.v.items()},
                    work=pack_mask(self.work[ids]))   # 처음 작업 구역 (12-15 검토: 되살릴 때 남은 흙으로 다시 정하면 정답이 바뀐다)

    def restore(self, ids, snap: dict):
        """snapshot 되살리기. 예전 Terrain 스냅샷(굴착기 좌표, 다른 격자)도 받는다 — 트럭 방위 β 로 yaw 를 정해 돌려 쓴다."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        az = torch.as_tensor(snap["az"], dtype=torch.float32).to(self.device)
        psi = wrap(self.box_az[ids] - az)
        for k, v in snap["soil"].items():
            self.soil.v[k][ids] = v.to(self.device, torch.float32)
        h = snap["h"].float().to(self.device)
        lo = snap["loose"].float().to(self.device)
        d = snap["design"].float().to(self.device) if snap.get("design") is not None else torch.zeros_like(h)
        if snap.get("frame") != "world":                              # 예전 Terrain: 굴착기 좌표, 한 변 2.0 m
            ext = float(self._legacy_extent(h.shape[-1]))
            h, lo, d = self._rotate_to_world([h, lo, d], psi, ext)
        lo = torch.minimum(lo.clamp(min=0.0), torch.relu(h - float(self.site.rigid_floor_z)))
        # 처음 작업 구역: 같은 월드 격자 스냅샷이면 저장한 것 (예전 좌표계 스냅샷·없는 행은 지금 흙으로 다시 정한다)
        sw = snap_work(snap, h.shape[-2:], self.device) if snap.get("frame") == "world" else None
        self._write(ids, h, lo, d, "cut", psi, self._material_rows(ids), work=sw)   # 과굴착 칸은 목표면이 흙 위 — 자르지 않는다

    @staticmethod
    def _legacy_extent(n: int) -> float:
        return 2.0 if n == 128 else n * float(I.REAL_SOIL_RES_M)

    # ─────────────────────────── 버킷·트럭 ───────────────────────────
    def reset_bucket(self, ids):
        """지형을 새로 쓸 때 soil_grid 가 버킷 상태까지 비운다 (_write). 운반 고정과 critic 이 읽는 힘도 지운다."""
        self.load_locked[ids] = False
        for k in ("force", "load_force"):
            if k in self.last:
                self.last[k][ids] = 0.0

    def _wp_state(self) -> dict:
        """hold_state 가 속성으로 못 보는 soil_grid 배열 (비행 중 흙·장부) — torch 뷰."""
        wp = _wp()
        s = self.batch.s
        return {"_wp_packet": wp.to_torch(s.packet), "_wp_velocity": wp.to_torch(s.velocity),
                "_wp_ledger": wp.to_torch(s.ledger)}

    def hold_state(self) -> dict:
        st = super().hold_state()                                    # cells·deposit·적재함·적재량 등 warp 뷰도 앞 차원이 env 수
        st.update({k: v.detach().to("cpu", copy=True) for k, v in self._wp_state().items()})
        return st

    def resume_state(self, st: dict):
        """soil_grid 의 env 별 내부 상태(궤도·버킷 속도 기록·변경 표시 등)를 reset_device 로 비운 뒤 저장한 흙·장부를 덮어쓴다."""
        wp = _wp()
        for k, v in st["_soil"].items():
            self.soil.v[k].copy_(v.to(self.device))
        ids = torch.arange(self.N, device=self.device)
        ids_i = ids.to(torch.int32).contiguous()
        with _stream(self.device):
            self.batch.reset_device(wp.from_torch(ids_i if self.device.type == "cuda" else ids_i.cpu()),
                                    wp.from_torch(self._material_rows(ids)))
        super().resume_state({k: v for k, v in st.items() if not k.startswith("_wp_")})
        for k, view in self._wp_state().items():
            view.copy_(st[k].to(view.device))
        self.sync()

    def ship_bucket(self, ids):
        """버킷 흙을 실어 보낸 것으로 센다 (배토 동작 없이 — low_task.continue_terrain). soil_grid 의 버킷 적재량만 비우고
        (reset_device 가 버킷에 하는 것과 같은 값) 속도 기록을 지워 준비 자세로 옮긴 버킷이 순간 속도를 갖지 않게 한다."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        if len(ids) == 0:
            return
        self.shipped_m3[ids] = self.shipped_m3[ids] + self._load[ids].to(self.shipped_m3.dtype)
        self._load[ids] = 0.0
        self._valid[ids] = 0
        self.reset_bucket(ids)

    def reset_truck(self, ids_mask: torch.Tensor):
        """덤프가 끝나면 적재함 흙을 반출로 센다 (soil_grid 적재함 격자를 바닥으로)."""
        if not bool(ids_mask.any()):
            return
        self.shipped_m3 += torch.where(ids_mask, self.box_m3, torch.zeros_like(self.shipped_m3))
        sel = ids_mask[:, None, None]
        bed = self.bed
        fresh = torch.zeros_like(bed)
        fresh[..., 0] = self.box_floor_z
        fresh[..., 3] = self.K.FREE
        bed.copy_(torch.where(sel[..., None], fresh, bed))
        self.bed_dep.copy_(torch.where(sel, torch.zeros_like(self.bed_dep), self.bed_dep))
        self.trucks += ids_mask.long()

    def bucket_step(self, fr: dict, v_cmd: torch.Tensor, dt: float, active=None) -> dict:
        """흙·궤도·차체 한 물리 step (soil_grid). v_cmd [N,3] = 레버가 여는 날끝 속도 (월드 축).
        반환: forces·torques·points [N,5,3] (월드, points 는 env 원점 포함 — 백엔드에 그대로), force/point = 절삭 저항,
        load_force/load_point = 담긴 흙 무게."""
        wp = _wp()
        if self.contact is None:
            raise RuntimeError("GridTerrain.attach(link_source, origins) 를 먼저")
        if abs(dt - self.batch.dt) > 1e-8:
            raise ValueError(f"흙 step {dt} 은 물리 주기 {self.batch.dt} 와 같아야 한다 (sim.physics_dt = 1/60)")
        tf = self.link_source().to(self.device, torch.float32).contiguous()
        self._intent.copy_(v_cmd)
        with _stream(self.device):
            self.contact.step(wp.from_torch(tf))
        s = self.batch.s
        self.last = dict(forces=self._forces, torques=self._torques, points=self._points,
                         force=wp.to_torch(s.force), point=wp.to_torch(s.point),
                         load_force=wp.to_torch(s.weight), load_point=wp.to_torch(s.center))
        return self.last

    # ─────────────────────────── 완화 (soil_grid 가 한다) ───────────────────────────
    def relax(self, iters: int = 1):
        return None

    def relax_local(self, center_xy, W: int, iters: int = 1):
        return None
