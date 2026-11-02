"""MPM 굴착 궤적 → geoelements/gns (Kumar lab Graph Network Simulator) 학습 데이터 형식.

GNS 는 MPM 롤아웃을 학습해 입상체 흐름을 빠르게 흉내 내는 대리모델이다. 이 모듈은 우리 MPM
(버킷이 움직이는 경계)의 결과를 GNS 가 그대로 읽는 형식으로 저장한다 — numpy 만 쓴다.

형식 (gns/data_loader.py, gns/train.py 기준):
  {split}.npz : 키마다 하나의 궤적 = (positions [T, N, 3] float32, particle_type [N] int64)
  metadata.json : bounds, sequence_length, default_connectivity_radius, dim, dt,
                  vel_mean/std, acc_mean/std (스텝 차분 통계)
입자 종류: 흙 = 6 (DeepMind/GNS 데이터의 Sand), 버킷 패널 표면 = 3 (KINEMATIC_PARTICLE_ID —
GNS 가 위치를 예측하지 않고 매 스텝 주어진 값으로 덮어쓴다). 지면은 bounds 의 z 하한이 맡는다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from excavator_core import interface as I
from excavator_core import soil_mpm as S

SAND_ID = 6
KINEMATIC_ID = 3


class GNSRecorder:
    """한 궤적을 모은다: add(흙 위치 [N,3], 버킷 pivot, R) 를 일정 간격(dt)으로 부른다."""

    def __init__(self, dt: float, bucket_spacing: float = .10):
        self.dt = float(dt)
        self.bucket_local = S.bucket_surface_points(bucket_spacing)
        self.frames: list[np.ndarray] = []
        self.trajectories: list[tuple[np.ndarray, np.ndarray]] = []

    def add(self, soil_xyz, pivot, R):
        bucket = self.bucket_local @ np.asarray(R).T + np.asarray(pivot)
        self.frames.append(np.vstack([np.asarray(soil_xyz, np.float32), bucket.astype(np.float32)]))
        self._n_soil = len(soil_xyz)

    def end_trajectory(self):
        if len(self.frames) < 7:          # GNS 입력 6 프레임 + 목표 1
            raise ValueError('a GNS trajectory needs at least 7 frames')
        pos = np.stack(self.frames).astype(np.float32)
        ptype = np.r_[np.full(self._n_soil, SAND_ID), np.full(len(self.bucket_local), KINEMATIC_ID)].astype(np.int64)
        self.trajectories.append((pos, ptype))
        self.frames = []

    def metadata(self, connectivity_radius: float = 3 * S.particle_spacing()):
        vel, acc = [], []
        for pos, ptype in self.trajectories:
            soil = pos[:, ptype != KINEMATIC_ID]
            v = np.diff(soil, axis=0)
            vel.append(v.reshape(-1, 3))
            acc.append(np.diff(v, axis=0).reshape(-1, 3))
        vel, acc = np.vstack(vel), np.vstack(acc)
        return dict(bounds=[[float(I.MPM_DOMAIN_LO[a]), float(I.MPM_DOMAIN_HI[a])] for a in range(3)],
                    sequence_length=int(min(p.shape[0] for p, _ in self.trajectories)),
                    default_connectivity_radius=float(connectivity_radius), dim=3, dt=self.dt,
                    vel_mean=vel.mean(0).tolist(), vel_std=vel.std(0).tolist(),
                    acc_mean=acc.mean(0).tolist(), acc_std=acc.std(0).tolist(),
                    source='excavator_sim2real MPM (CB-Geo Mohr-Coulomb port), bucket = kinematic id 3')

    def save(self, out_dir: Path, split: str = 'train'):
        if self.frames:
            self.end_trajectory()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        data = np.empty(len(self.trajectories), dtype=object)
        for i, t in enumerate(self.trajectories):
            data[i] = t
        np.savez_compressed(out_dir / f'{split}.npz', gns_data=data)
        (out_dir / 'metadata.json').write_text(json.dumps(self.metadata(), indent=2), encoding='utf-8')
        return out_dir
