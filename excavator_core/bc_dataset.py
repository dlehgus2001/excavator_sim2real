"""
bc_dataset.py — Behavioral-Cloning 데이터셋 규약 + IO (순수 파이썬 + numpy)

계획 4항목("Scripted 굴착 수백 개 → BC baseline + 데이터 파이프라인")의 코어 절반.
scripted 정책(agent)이 만든 (관측, 행동) 쌍을 **실센서 1:1 대응 형식**으로 담는다.
isaacsim 을 import 하지 않는다(골든 룰) — sim 도 실기도 이 하나에 채워 넣는다.

관측/행동 공간 = 실물 센서/액추에이터와 1:1 (계획 3항목):

  obs                                                     실물 출처
  ─────────────────────────────────────────────────────────────────
  heightmap (H,W) float32, ground 대비 m, 기체중심 world정렬  D435if depth → gridmap
  q         (4,) rad  [boom,stick,bucket,cab]              AS5048A 14bit ×4 (SPI)
  qd        (4,) rad/s                                     q 미분
  tilt_deg  ()  deg                                        ICM-42688-P IMU
  cab       q[3] 안에 포함(방위는 proprio, 지형은 world정렬)

  action                                                  실물 출처
  ─────────────────────────────────────────────────────────────────
  q_cmd     (4,) rad 관절 목표 → 밸브 명령                  비례밸브 ×4

정직한 한계: soil surrogate(계획 2항목)가 없어 **지형은 사이클 내내 정적**이다 —
파도 재료가 안 줄어드니 heightmap 은 에피소드당 1장이면 된다(그래서 파일이 가볍다).
이건 *kinematic* scripted 정책의 BC baseline 용으로 정당하다. 재료 상호작용을 학습
하려면 track 2(저항 surrogate)가 heightmap 을 스텝별로 갱신해야 한다.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

# 국면 정수 코드 (npz 저장용). planner.Phase.value 와 순서 일치.
PHASES = ["approach", "scoop", "swing", "dump", "done"]
PHASE_CODE = {name: i for i, name in enumerate(PHASES)}

OBS_SPEC = {
    "heightmap": "(H,W) float32, ground 대비 m — D435if→gridmap",
    "q":         "(4,) rad [boom,stick,bucket,cab] — AS5048A ×4",
    "qd":        "(4,) rad/s — q 미분",
    "tilt_deg":  "() deg — ICM-42688-P IMU",
}
ACTION_SPEC = {
    "q_cmd": "(4,) rad 관절 목표 → 비례밸브 ×4",
}


def phase_codes(names) -> np.ndarray:
    """국면 이름 리스트 → 정수 코드 배열."""
    return np.array([PHASE_CODE[str(n)] for n in names], dtype=np.int8)


@dataclass
class Episode:
    """한 굴착 사이클의 (관측, 행동) 시퀀스. heightmap 은 정적이라 1장."""
    heightmap: np.ndarray          # (H,W) float32, ground 대비 m
    q: np.ndarray                  # (T,4) 관측 관절각
    qd: np.ndarray                 # (T,4) 관측 관절속도
    tilt_deg: np.ndarray           # (T,) 기울기
    action: np.ndarray             # (T,4) 관절 명령(정답 행동)
    phase: np.ndarray              # (T,) int8 국면 코드
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.heightmap = np.asarray(self.heightmap, dtype=np.float32)
        self.q = np.asarray(self.q, dtype=np.float32).reshape(-1, 4)
        self.qd = np.asarray(self.qd, dtype=np.float32).reshape(-1, 4)
        self.tilt_deg = np.asarray(self.tilt_deg, dtype=np.float32).ravel()
        self.action = np.asarray(self.action, dtype=np.float32).reshape(-1, 4)
        self.phase = np.asarray(self.phase, dtype=np.int8).ravel()
        T = len(self.q)
        if not (len(self.qd) == len(self.action) == len(self.tilt_deg)
                == len(self.phase) == T):
            raise ValueError("에피소드 길이 불일치")

    def __len__(self):
        return len(self.q)


def save_episode(path, ep: Episode) -> None:
    """에피소드를 압축 npz 로 저장. meta 는 json 문자열로."""
    np.savez_compressed(
        path, heightmap=ep.heightmap, q=ep.q, qd=ep.qd,
        tilt_deg=ep.tilt_deg, action=ep.action, phase=ep.phase,
        meta=np.array(json.dumps(ep.meta, ensure_ascii=False)))


def load_episode(path) -> Episode:
    """npz → Episode."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return Episode(heightmap=z["heightmap"], q=z["q"], qd=z["qd"],
                   tilt_deg=z["tilt_deg"], action=z["action"],
                   phase=z["phase"], meta=meta)


def write_manifest(path, entries) -> None:
    """에피소드 메타를 jsonl 매니페스트로. 실물 데이터도 같은 매니페스트를 쓴다."""
    with open(path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def read_manifest(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dataset_stats(episodes) -> dict:
    """(obs,action) 쌍 수·국면 분포·행동 크기 등 파이프라인 검증용 통계."""
    n_pairs = sum(len(ep) for ep in episodes)
    ph_count = {name: 0 for name in PHASES}
    dq = []
    for ep in episodes:
        for c in ep.phase:
            ph_count[PHASES[int(c)]] += 1
        dq.append(np.abs(np.diff(ep.q, axis=0)))
    dq = np.vstack(dq) if dq else np.zeros((1, 4))
    return {
        "episodes": len(episodes),
        "obs_action_pairs": int(n_pairs),
        "heightmap_shape": None if not episodes else list(episodes[0].heightmap.shape),
        "phase_pairs": ph_count,
        "step_dq_mean_rad": [float(x) for x in dq.mean(0)],
        "step_dq_max_rad": [float(x) for x in dq.max(0)],
    }
