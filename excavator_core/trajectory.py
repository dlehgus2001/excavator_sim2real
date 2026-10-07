"""
trajectory.py — 굴착 동작의 파라미터화 (순수 파이썬 + numpy)

CP2 의 핵심 질문: **ep_0044 굴착 동작을 몇 개의 파라미터로 재생성할 수 있는가.**
남의 수식(논문 부록 A 등)을 뼈대로 삼지 않는다 — 데모에서 직접 유도하고,
필요한 파라미터 수도 데이터가 답하게 한다.

방법: 관절 궤적 q(t) (T,4) 를 k 개 파라미터로 재구성한 뒤 FK 로 tip 을 계산해
      원본 tip 과의 RMS(m) 를 잰다. k 를 키우며 이 곡선의 **무릎**을 찾는다.

세 가지 독립적인 파라미터화 계열을 나란히 둔다. 하나의 표현에 기대지 않기 위해서다.
  1) keyframes  — 균등 간격 k 웨이포인트 + 선형보간.  "몇 개의 웨이포인트인가"(시간축).
  2) dct        — 저주파 DCT 계수 k 개/관절.            "얼마나 매끄러운가"(주파수).
  3) pca_joint  — 관절공간 주성분 k 개.                 "몇 개의 협응 자유도인가"(공간).

기준 동작은 obs 의 joint_pos(달성 관절각)다. FK(joint_pos) 가 기록 tip 과 잔차
2.7e-6 m 로 일치하므로(analyze_demo 로 재현), 이 궤적의 tip 이 곧 참값이다.
명령(acts)과 달성(joint_pos)은 최대 0.015 rad 차라 사실상 같다.

이 파일은 isaacsim 계열을 import 하지 않는다 (골든 룰). 실기에서도 그대로 돈다.
"""

from __future__ import annotations

import os

import numpy as np

from .interface import DEMO_OBS_LAYOUT, REFERENCE_DEMO
from .kinematics import GEOM_V1, ArmGeometry, forward

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
_DEMO_NPZ = os.path.join(os.path.dirname(_CORE_DIR), "demos", f"{REFERENCE_DEMO}.npz")


# ─────────────────────────────────────────────────────────────────────
#  참조 궤적
# ─────────────────────────────────────────────────────────────────────
def load_reference() -> np.ndarray:
    """검증된 인간 궤적 ep_0044 의 관절각 (T,4)=[boom,stick,bucket,cab].

    obs 의 joint_pos(달성값)를 쓴다 — FK 가 기록 tip 과 정확히 일치하는 신호다.
    """
    if not os.path.exists(_DEMO_NPZ):
        raise FileNotFoundError(f"참조 데모 없음: {_DEMO_NPZ}")
    obs = np.load(_DEMO_NPZ)["obs"].astype(np.float64)
    return obs[:, DEMO_OBS_LAYOUT["joint_pos"]].copy()


# ─────────────────────────────────────────────────────────────────────
#  공통 유틸
# ─────────────────────────────────────────────────────────────────────
def _resample_lerp(w: np.ndarray, m: int) -> np.ndarray:
    """(n,d) 시퀀스를 시간축으로 m 점 선형 재샘플."""
    w = np.asarray(w, dtype=np.float64)
    if len(w) == m:
        return w.copy()
    old = np.linspace(0.0, 1.0, len(w))
    new = np.linspace(0.0, 1.0, m)
    return np.stack([np.interp(new, old, w[:, j]) for j in range(w.shape[1])], axis=1)


def _dct_basis(n: int) -> np.ndarray:
    """정규직교 DCT-II 기저 행렬 (n,n). scipy 없이 numpy 만으로.

    행 f = 주파수, 열 t = 시간. B @ x = 계수, B.T @ coef = 복원.
    """
    t = np.arange(n)
    f = np.arange(n)
    B = np.cos(np.pi * (t[None, :] + 0.5) * f[:, None] / n)
    B *= np.sqrt(2.0 / n)
    B[0] *= 1.0 / np.sqrt(2.0)      # DC 정규화 -> 직교정규
    return B


# ─────────────────────────────────────────────────────────────────────
#  파라미터화 계열 — 각각 q (T,4) 를 k 파라미터로 재구성해 (T,4) 로 돌려준다
# ─────────────────────────────────────────────────────────────────────
def reconstruct_keyframes(q: np.ndarray, k: int) -> np.ndarray:
    """균등 간격 k 웨이포인트 + 선형보간. k>=2, 양 끝점 포함.

    파라미터 수 = k 웨이포인트 x 4 관절 = 4k (시각은 균등이라 무료).
    주의: 서로 다른 k 의 웨이포인트 집합은 nested 가 아니라 오차가 완전 단조는 아니다.
    """
    q = np.asarray(q, dtype=np.float64)
    T = len(q)
    k = int(np.clip(k, 2, T))
    idx = np.unique(np.round(np.linspace(0, T - 1, k)).astype(int))
    key_t = idx / (T - 1)
    all_t = np.linspace(0.0, 1.0, T)
    return np.stack([np.interp(all_t, key_t, q[idx, j])
                     for j in range(q.shape[1])], axis=1)


def reconstruct_dct(q: np.ndarray, k: int) -> np.ndarray:
    """관절별 저주파 DCT 계수 k 개만 남기고 복원. k 개/관절, 총 4k 파라미터."""
    q = np.asarray(q, dtype=np.float64)
    T = len(q)
    k = int(np.clip(k, 1, T))
    B = _dct_basis(T)
    coef = B @ q                      # (T,4) 주파수 계수
    coef[k:] = 0.0
    return B.T @ coef


def reconstruct_pca_joint(q: np.ndarray, k: int) -> np.ndarray:
    """관절공간 주성분 k 개로 복원. 시간 해상도는 그대로, 협응 방향만 k 개로 제한.

    k 는 1..4. 파라미터 수 = k 스코어 시계열(T) + k 로딩(4) + 평균(4).
    analyze_demo 의 'PC 2개 = 98.5%' 를 분산% 가 아니라 tip 오차(m)로 다시 본다.
    """
    q = np.asarray(q, dtype=np.float64)
    k = int(np.clip(k, 1, q.shape[1]))
    mu = q.mean(0)
    xc = q - mu
    U, S, Vt = np.linalg.svd(xc, full_matrices=False)
    scores = U[:, :k] * S[:k]
    return mu + scores @ Vt[:k]


RECONSTRUCTORS = {
    "keyframes": reconstruct_keyframes,
    "dct": reconstruct_dct,
    "pca_joint": reconstruct_pca_joint,
}

# 계열별 k -> 실제 스칼라 파라미터 수 (표에 병기해 공정 비교)
def param_count(family: str, k: int, T: int) -> int:
    if family == "keyframes":
        kk = len(np.unique(np.round(np.linspace(0, T - 1, int(np.clip(k, 2, T)))).astype(int)))
        return 4 * kk
    if family == "dct":
        return 4 * int(np.clip(k, 1, T))
    if family == "pca_joint":
        kk = int(np.clip(k, 1, 4))
        return kk * T + kk * 4 + 4
    raise KeyError(family)


# ─────────────────────────────────────────────────────────────────────
#  판정 지표 — tip RMS (m)
# ─────────────────────────────────────────────────────────────────────
def tip_rms(q_a: np.ndarray, q_b: np.ndarray, geom: ArmGeometry = GEOM_V1) -> float:
    """두 관절 궤적의 버킷 tip RMS 거리(m). 길이 다르면 짧은 쪽으로 재샘플."""
    a = np.asarray(q_a, dtype=np.float64)
    b = np.asarray(q_b, dtype=np.float64)
    if len(a) != len(b):
        n = min(len(a), len(b))
        a, b = _resample_lerp(a, n), _resample_lerp(b, n)
    ta, tb = forward(a, geom), forward(b, geom)
    return float(np.sqrt(((ta - tb) ** 2).sum(-1).mean()))


def sweep(q: np.ndarray, family: str, ks, geom: ArmGeometry = GEOM_V1):
    """k 목록에 대해 (k, 파라미터수, tip_rms) 를 계산. CP2 곡선의 원자료."""
    recon = RECONSTRUCTORS[family]
    T = len(q)
    out = []
    for k in ks:
        rms = tip_rms(recon(q, k), q, geom)
        out.append((int(k), param_count(family, k, T), rms))
    return out


def knee_kneedle(ks, errs) -> int:
    """정규화 곡선에서 대각선(첫점-끝점)으로부터 가장 먼 점 = 무릎. k 반환.

    오차가 여러 자릿수를 오가므로 log 로 정규화한다. 단순·결정론적 elbow 검출.
    """
    ks = np.asarray(ks, dtype=np.float64)
    e = np.log10(np.asarray(errs, dtype=np.float64) + 1e-12)
    xn = (ks - ks.min()) / (ks.ptp() + 1e-12)
    yn = (e - e.min()) / (e.ptp() + 1e-12)
    # 첫점(0,1)->끝점(1,0) 대각선 아래로의 수직거리
    dist = xn + yn - (xn * 0 + 1.0)      # = xn+yn-1, 아래로 볼록할수록 음수 큼
    return int(ks[int(np.argmin(dist))])
