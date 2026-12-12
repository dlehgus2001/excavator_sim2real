"""
guidance_bridge.py — 1차 연구 RL 지형(torch 높이맵, env 하나)을 core 작업 모니터(`excavator_core.guidance`, 머신 가이던스)로
잇는다. teleop_real 의 옆 창과 같은 그림(라이트바·옆모습·평면도)·글을 학습 정책 보기(learning/view_phase1.py)에서 쓴다
(12-11 사용자). Isaac 없이 돈다 — numpy 만.

  - 흙 높이·바닥 = 학습 지형 그대로 (같은 격자: 선회축 중심 extent_m 정사각형).
  - 목표면 = 학습 지형의 목표면 (절토 = 매끄러운 무작위 면 등) — core design_surface(절토 z 0) 대신.
  - 덤프 상자 = 학습 지형의 상자 방위·반경에 core DumpBox. 학습 흙은 상자 안 흙을 부피로만 세서(box_m3) 바닥에 고르게 편다.
  - 자세 = 하부 차체 기준이 아닌 env 좌표 (Isaac world − env origin) — 학습 지형 좌표와 같다.
"""
from __future__ import annotations

import math

import numpy as np

from excavator_core import interface as I
from excavator_core.guidance import GuidanceMonitor
from excavator_core.soil_height import DumpBox, HeightField, Site


def _np(x) -> np.ndarray:
    return x.detach().to("cpu", dtype=x.dtype).double().numpy()


class Phase1Guidance:
    """Phase1Env 의 env i 지형 → core GuidanceMonitor. sync() 로 흙·상자를 다시 읽고 read() 로 날끝 가이던스."""

    def __init__(self, env, i: int = 0, target=None):
        t = env.terrain
        self.env, self.i = env, int(i)
        n = t.n
        self.field = HeightField(float(t.x0), float(t.y0), float(t.res), np.zeros((n, n)), np.zeros((n, n)))
        self.site = Site("cut", self.field, rigid_floor_z=float(-t.cfg.extent_m), target=target)
        self.guide = GuidanceMonitor(self.site)
        self._box_key = None
        self.sync()

    def _box(self):
        t, i = self.env.terrain, self.i
        az = float(t.box_az[i])
        c = _np(t.box_c[i])
        key = (round(az, 6), round(float(c[0]), 6), round(float(c[1]), 6))
        if key != self._box_key:                       # 지형이 바뀌어 상자가 옮겨졌을 때만 새로
            self._box_key = key
            cfg = dict(I.REAL_DUMP_BOX, azimuth_deg=math.degrees(math.atan2(c[1], c[0])),
                       radius=float(np.hypot(c[0], c[1])),
                       yaw_offset_deg=math.degrees(az - math.atan2(c[1], c[0])))
            self.site.box = DumpBox.real(cfg)
        return self.site.box

    def sync(self):
        """흙 높이·바닥·목표면·상자 안 흙을 학습 지형에서 다시 읽는다 (그림 주기마다)."""
        t, i = self.env.terrain, self.i
        self.field.h[:] = _np(t.h[i])
        self.field.floor[:] = _np(t.floor[i])
        self.guide.design = _np(t.design[i])
        box = self._box()
        inner = (box.x[1] - box.x[0]) * (box.y[1] - box.y[0])
        box.field.h[:] = box.floor_z + float(t.box_m3[i]) / max(inner, 1e-9)
        box.trucks = int(t.trucks[i])
        box.shipped_m3 = float(t.shipped_m3[i])

    def env_links(self) -> dict:
        """학습 env 의 FK(측정 관절각·차체 자세)로 링크 자세 — Isaac 없이 (torch 백엔드·PNG 저장)."""
        fr = self.env.frames()
        i = self.i
        return {k: (_np(fr[R][i]), _np(fr[p][i])) for k, R, p in (("cab", "R_cab", "cab"), ("boom", "R_boom", "boom_pin"),
                                                                    ("stick", "R_stick", "stick_pin"),
                                                                    ("bucket", "R_bucket", "bucket_pin"))}

    def read(self, links: dict | None = None, origin=None):
        """links = {'cab'|'boom'|'stick'|'bucket': (R, p)} — world (origin 을 주면 env 좌표로 옮긴다). None = env FK."""
        if links is None:
            links = self.env_links()
        o = np.zeros(3) if origin is None else np.asarray(origin, float)
        L = {k: (np.asarray(R, float), np.asarray(p, float) - o) for k, (R, p) in links.items()}
        m = self.env.machine
        return self.guide.read(_np(m.base_p[self.i]), _np(m.base_R[self.i]), L)
