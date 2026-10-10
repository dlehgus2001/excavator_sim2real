"""
planner.py — ep_0044 에서 유도한 굴착 사이클을 임의 파일/하역지로 재타겟팅
             (순수 파이썬 + numpy)

노선: 굴착 동작의 shape 를 **우리 데모에서 직접 가져온다.** 남의 수식을 안 쓴다.
관측: ep_0044 를 원통좌표로 보면 굴착기는 **cab 이 방위를, 팔이 (반경·높이)를**
담당한다. 그래서 재타겟팅이 깨끗하다 —

  팔 채널(boom/stick/bucket) = 데모 그대로.  (스쿱의 학습된 shape, 손대지 않는다)
  cab 채널                    = 목표로 교체.    (접근·굴착은 파일 방위, 하역은 하역지 방위)

이렇게 하면 데모의 굴착 모양·버킷 말기 프로파일·선회 속도곡선을 보존한 채,
파일과 하역지의 **방위만** 임의로 바꿀 수 있다.

한계(정직히): 이번 버전은 **방위(azimuth)만** 재타겟팅한다. 파일의 반경(거리)이
데모와 다르면 팔 채널을 IK 로 옮겨야 한다 — [TODO] gridmap(CP5)이 서서 파일의
실제 (r,z)를 주면 붙인다. 지금 파일 반경은 데모 값(관입 r≈2.76 m)으로 고정.

국면 경계는 ep_0044 를 원통좌표로 실측해 잡았다(tools/analyze_demo.py 재현):
  0~15 접근+관입 · 15~27 스쿱(적재) · 27~46 선회 · 46~56 하역.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .kinematics import (GEOM_V1, ArmGeometry, bucket_pitch, cyl_to_world,
                         inverse, tip_cylindrical)
from .trajectory import load_reference


class Phase(str, Enum):
    APPROACH = "approach"   # 파일 위로 뻗어 내림, 버킷 열림
    SCOOP = "scoop"         # 끌며 버킷 말기 (적재) — 데모 유도 핵심
    SWING = "swing"         # 적재물 이송, 팔 고정
    DUMP = "dump"           # 버킷 열어 배출
    DONE = "done"


# [FIT] ep_0044 원통좌표 실측 국면 경계 (step, 10Hz). explore 로 재현.
SEG = {
    Phase.APPROACH: (0, 15),
    Phase.SCOOP:    (15, 27),
    Phase.SWING:    (27, 46),
    Phase.DUMP:     (46, 56),
}

# 데모의 파일/하역 방위(기본 재타겟 = 원본 재현용). cab 채널 실측값.
DEMO_PILE_AZ = -0.810     # 스쿱 중 cab (-46.4°)
DEMO_DROP_AZ = +0.838     # 하역 중 cab (+48.0°)


def phase_of_step() -> list[Phase]:
    """각 스텝의 국면 라벨 (길이 T)."""
    q = load_reference()
    labels = [Phase.DUMP] * len(q)
    for ph, (a, b) in SEG.items():
        for i in range(a, min(b, len(q))):
            labels[i] = ph
    return labels


@dataclass
class CycleReference:
    """재타겟된 한 사이클의 관절 목표 궤적 + 국면 라벨."""
    q_ref: np.ndarray          # (T,4) 관절 목표
    phases: list               # 길이 T, Phase
    pile_az: float
    drop_az: float
    pile_r: float = None       # 반경 재타겟 시 목표 반경(m). None=방위만.
    ik_residual: float = 0.0   # 반경 재타겟 IK 최대 잔차(m). 크면 도달 불가.

    def __len__(self):
        return len(self.q_ref)


def build_reference(pile_az: float = DEMO_PILE_AZ,
                    drop_az: float = DEMO_DROP_AZ,
                    pile_r: float = None,
                    geom: ArmGeometry = GEOM_V1) -> CycleReference:
    """ep_0044 를 파일/하역 방위(rad) + 선택적 파일 반경(m)으로 재타겟한 관절 목표 궤적.

    방위: 접근·스쿱 cab=pile_az, 선회 pile_az→drop_az(데모 프로파일), 하역 drop_az.
    반경(pile_r 주면): 접근·스쿱의 **tip 반경을 리매핑** — 데모 관입반경 r_ref→pile_r,
      스쿱끝(carry)반경은 고정(적재물은 늘 몸쪽으로 당겨 이송). 데모의 z·버킷피치 프로파일은
      보존하고 그 tip 경로를 IK 로 되풀어 관절을 얻는다(shape 유지, 노선). 선회·하역은 데모 팔.
    pile_r=None 이면 방위만(팔=데모 그대로). 데모 방위+None 이면 정확히 데모.
    """
    q = load_reference().copy()          # (T,4) [boom,stick,bucket,cab]
    T = len(q)
    labels = phase_of_step()
    cab_demo = q[:, 3]

    sa, sb = SEG[Phase.SWING]
    c0, c1 = cab_demo[sa], cab_demo[min(sb, T) - 1]
    denom = (c1 - c0) if abs(c1 - c0) > 1e-6 else 1.0

    cab_ref = np.empty(T)
    for i in range(T):
        ph = labels[i]
        if ph in (Phase.APPROACH, Phase.SCOOP):
            cab_ref[i] = pile_az
        elif ph == Phase.SWING:
            s = (cab_demo[i] - c0) / denom        # 데모 선회 진행도 0~1
            cab_ref[i] = pile_az + s * (drop_az - pile_az)
        else:                                     # DUMP
            cab_ref[i] = drop_az

    if pile_r is None:
        q[:, 3] = cab_ref                         # 방위만 — 팔은 데모 그대로
        return CycleReference(q_ref=q, phases=labels, pile_az=pile_az, drop_az=drop_az)

    # 반경 재타겟: 접근+스쿱의 tip 반경을 리매핑 후 IK. z 는 데모 보존.
    #   버킷 피치는 **말리는(양수) 곳에서만** 강제한다 — 채우기 곡선의 본질. 여는(음수)
    #   접근·관입은 당겨진 반경에서 그 피치가 실현 불가라 위치 우선으로 푼다(RESEARCH_LOG [32]).
    tc = tip_cylindrical(q, geom)                 # (T,3) 데모 r,θ,z
    pitch = bucket_pitch(q)
    pene = SEG[Phase.SCOOP][0]                     # 관입(스쿱 시작)
    scoop_end = SEG[Phase.SCOOP][1] - 1           # carry(스쿱 끝)
    r_ref, r_carry = tc[pene, 0], tc[scoop_end, 0]
    scale = ((pile_r - r_carry) / (r_ref - r_carry)) if abs(r_ref - r_carry) > 1e-6 else 1.0

    max_res = 0.0
    for i in range(T):
        if labels[i] in (Phase.APPROACH, Phase.SCOOP):
            r_new = r_carry + (tc[i, 0] - r_carry) * scale     # carry 고정, 관입→pile_r
            target = cyl_to_world(r_new, pile_az, tc[i, 2], geom)
            q0 = np.array([q[i, 0], q[i, 1], q[i, 2], pile_az])   # 데모 팔 + 목표 방위 초기값
            tp = float(pitch[i]) if pitch[i] > 0.0 else None      # 말릴 때만 피치 강제
            qi, res = inverse(target, q0=q0, target_pitch=tp, geom=geom)
            if res > 0.1 and tp is not None:                      # 피치가 안 되면 위치 우선
                qi, res = inverse(target, q0=q0, target_pitch=None, geom=geom)
            q[i] = qi; max_res = max(max_res, res)
        else:                                     # 선회·하역: 데모 팔 + cab 재타겟
            q[i, 3] = cab_ref[i]

    return CycleReference(q_ref=q, phases=labels, pile_az=pile_az, drop_az=drop_az,
                          pile_r=float(pile_r), ik_residual=float(max_res))
