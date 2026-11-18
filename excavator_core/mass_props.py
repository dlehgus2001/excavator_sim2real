"""
mass_props.py — 강체 질량 성질 계산 (순수 파이썬 + numpy).

sim 은 USD 에서 메시·질량을 읽어 넘기고, 계산(껍질 질량중심·관성, 질량 합치기·빼기, 주축)은 여기서 한다.
관성은 전부 **질량중심 기준 3×3 텐서**(링크 좌표)다.
"""

from __future__ import annotations

import numpy as np


def shell_mass_properties(verts, tris):
    """균일 얇은 껍질(삼각형 메시 표면) → (면적, 질량중심 [3], 단위 질량당 관성 [3,3] (질량중심 기준)).

    붐·스틱·버킷은 강판 용접 구조라 질량이 표면에 몰려 있다 → 표면 껍질이 속이 찬 물체보다 실물에 가깝다.
    메시가 닫혀 있지 않아도 된다(부피를 쓰지 않는다). 삼각형 하나의 2차 모멘트:
    ∫ x xᵀ dA = A/12 (Σ vᵢvᵢᵀ + (Σ vᵢ)(Σ vᵢ)ᵀ).
    """
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    T = v[t]                                                     # [N,3(꼭짓점),3]
    a = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    area = float(a.sum())
    if area <= 0.0:
        raise ValueError("면적 0 인 메시")
    com = (a[:, None] * T.mean(axis=1)).sum(0) / area
    Tc = T - com
    s = Tc.sum(axis=1)
    S = (a[:, None, None] / 12.0 * (np.einsum("nij,nik->njk", Tc, Tc) + np.einsum("ni,nj->nij", s, s))).sum(0)
    S /= area                                                    # 단위 질량당 2차 모멘트
    return area, com, np.trace(S) * np.eye(3) - S


def box_inertia(mass, size):
    """균일 직육면체(size = x, y, z 길이)의 질량중심 기준 관성 [3,3]."""
    x, y, z = (float(c) for c in size)
    m = float(mass)
    return np.diag([m * (y * y + z * z), m * (x * x + z * z), m * (x * x + y * y)]) / 12.0


def _shift(mass, d):
    d = np.asarray(d, dtype=np.float64)
    return float(mass) * (float(d @ d) * np.eye(3) - np.outer(d, d))


def combine(parts):
    """[(질량, 질량중심 [3], 관성 [3,3] (자기 질량중심 기준)), ...] → 합친 (질량, 질량중심, 관성). 평행축 정리.
    질량이 음수인 부분은 빼기(덜어낸 질량)다 — 결과 질량은 양수여야 한다."""
    m = sum(float(p[0]) for p in parts)
    if m <= 0.0:
        raise ValueError(f"합친 질량이 양수가 아니다: {m}")
    c = sum(float(p[0]) * np.asarray(p[1], np.float64) for p in parts) / m
    I = sum(np.asarray(p[2], np.float64) + _shift(p[0], np.asarray(p[1], np.float64) - c) for p in parts)
    return m, c, I


def principal(I):
    """관성 텐서 → (주관성 [3], 주축 회전 쿼터니언 (w, x, y, z)). 열 = 주축, 오른손 좌표계로 맞춘다.
    USD MassAPI 의 diagonalInertia · principalAxes 에 그대로 쓴다."""
    I = 0.5 * (np.asarray(I, np.float64) + np.asarray(I, np.float64).T)
    w, V = np.linalg.eigh(I)
    if np.linalg.det(V) < 0:
        V[:, 2] = -V[:, 2]
    return w, _quat_from_matrix(V)


def _quat_from_matrix(R):
    R = np.asarray(R, np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q)
    return q / np.linalg.norm(q) * (1.0 if q[0] >= 0 else -1.0)


def quat_to_matrix(q):
    """(w, x, y, z) → 회전 행렬."""
    w, x, y, z = (float(c) for c in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
