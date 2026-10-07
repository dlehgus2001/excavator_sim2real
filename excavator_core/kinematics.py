"""
kinematics.py — 굴착기 팔 FK / IK  (순수 파이썬 + numpy)

체인은 URDF 그대로다. cab 만 z축, boom/stick/bucket 은 전부 y축 회전이라
팔은 cab 이 정한 수직 평면 안의 평면 3-링크가 된다.

**검증됨**: 이 FK 로 계산한 tip 이 v1 데모 ep_0044 에 기록된 버킷 좌표와
잔차 평균 2e-6 m 로 일치한다. 추정 모델이 아니라 정확한 재현이다.
회귀 테스트: tests/test_core.py::test_fk_matches_recorded_demo

좌표계
------
  world : z 위. base_link 원점은 (0, 0, base_z).
  cab θ : 팔이 놓인 수직 평면의 방위. world +x 에서 반시계.
  관절 부호는 URDF 와 동일 (+1). zero offset 없음.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .interface import (
    JLIM_HI,
    JLIM_LO,
    P_BOOM,
    P_BUCKET,
    P_CAB,
    P_STICK,
    P_TIP_IN_BUCKET,
    BASE_Z_V1,
    SCALE_V1,
)


# ─────────────────────────────────────────────────────────────────────
#  기하 (스케일 적용본)
# ─────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class ArmGeometry:
    """관절 오프셋 벡터 묶음 + base_link 의 월드 위치.

    base_xyz 는 **씬 배치값**이다. 로봇 속성이 아니므로 sim 스크립트가
    실제 프림 자세를 읽어 넣어야 한다 (`geom_from_scene`).
    """

    p_cab: np.ndarray = None
    p_boom: np.ndarray = None
    p_stick: np.ndarray = None
    p_bucket: np.ndarray = None
    p_tip: np.ndarray = None
    base_xyz: np.ndarray = None
    scale: float = SCALE_V1

    @staticmethod
    def build(scale: float = SCALE_V1, base_xyz=None) -> "ArmGeometry":
        s = float(scale)
        if base_xyz is None:
            base_xyz = np.array([0.0, 0.0, BASE_Z_V1])
        return ArmGeometry(
            p_cab=P_CAB * s,
            p_boom=P_BOOM * s,
            p_stick=P_STICK * s,
            p_bucket=P_BUCKET * s,
            p_tip=P_TIP_IN_BUCKET * s,
            base_xyz=np.asarray(base_xyz, dtype=np.float64).reshape(3),
            scale=s,
        )

    @property
    def base_z(self) -> float:
        return float(self.base_xyz[2])


def geom_from_scene(base_xyz, scale: float = SCALE_V1) -> ArmGeometry:
    """시뮬/실기에서 읽은 base_link 월드 위치로 기하를 만든다."""
    return ArmGeometry.build(scale, base_xyz)


# v1 데모(ep_0044) 재현 전용. 이 base 높이에서만 FK 가 기록과 일치한다.
GEOM_V1 = ArmGeometry.build(SCALE_V1, [0.0, 0.0, BASE_Z_V1])


# ─────────────────────────────────────────────────────────────────────
#  회전 행렬
# ─────────────────────────────────────────────────────────────────────
def _ry(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rz(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ─────────────────────────────────────────────────────────────────────
#  정기구학
# ─────────────────────────────────────────────────────────────────────
def forward(q: np.ndarray, geom: ArmGeometry = GEOM_V1) -> np.ndarray:
    """관절각 -> 버킷 tip 월드 좌표.

    q    : (..., 4) [boom, stick, bucket, cab] (rad)
    반환 : (..., 3) tip world xyz (m)
    """
    q = np.atleast_2d(np.asarray(q, dtype=np.float64))
    base = geom.base_xyz
    out = np.empty((len(q), 3))
    for i, (b, s_, k, c) in enumerate(q):
        rot = _rz(c)
        p = base + geom.p_cab
        p = p + rot @ geom.p_boom
        rot = rot @ _ry(b)
        p = p + rot @ geom.p_stick
        rot = rot @ _ry(s_)
        p = p + rot @ geom.p_bucket
        rot = rot @ _ry(k)
        out[i] = p + rot @ geom.p_tip
    return out


def arm_joint_positions(q: np.ndarray, geom: ArmGeometry = GEOM_V1) -> np.ndarray:
    """관절각 → 팔 체인 관절 원점들의 world 좌표 (5,3).

    [J0 cab/붐기부, J1 붐피벗, J2 스틱피벗, J3 버킷피벗, J4 tip].
    self-filtering(점군에서 로봇 자기 몸 제거)에 쓴다 — 이 점들을 잇는 선분 근처가 팔이다.
    """
    q = np.asarray(q, dtype=np.float64).ravel()
    b, s_, k, c = q
    base = geom.base_xyz
    rot = _rz(c)
    j0 = base + geom.p_cab
    j1 = j0 + rot @ geom.p_boom
    rot = rot @ _ry(b)
    j2 = j1 + rot @ geom.p_stick
    rot = rot @ _ry(s_)
    j3 = j2 + rot @ geom.p_bucket
    rot = rot @ _ry(k)
    j4 = j3 + rot @ geom.p_tip
    return np.array([j0, j1, j2, j3, j4])


def bucket_pitch(q: np.ndarray) -> np.ndarray:
    """버킷의 절대 피치각 (rad). y축 회전이 셋 다 같은 축이라 단순 합.

    수평 기준 부호는 URDF 와 동일. 굴착 자세 판정에 쓴다.
    """
    q = np.atleast_2d(np.asarray(q, dtype=np.float64))
    return q[:, 0] + q[:, 1] + q[:, 2]


def cyl_to_world(r: float, theta: float, z: float,
                 geom: ArmGeometry = GEOM_V1) -> np.ndarray:
    """원통좌표 (r, θ, z) → world xyz. tip_cylindrical 의 역. 반경 재타겟에 쓴다."""
    axis = geom.base_xyz[:2] + geom.p_cab[:2]
    return np.array([axis[0] + r * np.cos(theta), axis[1] + r * np.sin(theta), float(z)])


def tip_cylindrical(q: np.ndarray, geom: ArmGeometry = GEOM_V1) -> np.ndarray:
    """tip 을 cab 회전축 기준 원통좌표 (r, theta, z) 로.

    굴착기는 cab 이 방위를, 팔이 (반경, 높이)를 담당하므로
    직교좌표보다 이 표현이 동작을 훨씬 잘 드러낸다.
    """
    p = forward(q, geom)
    axis_xy = geom.base_xyz[:2] + geom.p_cab[:2]
    dx, dy = p[:, 0] - axis_xy[0], p[:, 1] - axis_xy[1]
    return np.stack([np.hypot(dx, dy), np.arctan2(dy, dx), p[:, 2]], axis=1)


# ─────────────────────────────────────────────────────────────────────
#  역기구학 — 감쇠 최소자승 (numpy 만 사용, scipy 불필요)
# ─────────────────────────────────────────────────────────────────────
def inverse(
    target_xyz: np.ndarray,
    q0: np.ndarray | None = None,
    target_pitch: float | None = None,
    geom: ArmGeometry = GEOM_V1,
    iters: int = 200,
    damping: float = 1e-3,
    tol: float = 1e-5,
) -> tuple[np.ndarray, float]:
    """tip 월드 좌표(+선택적 버킷 피치) -> 관절각.

    cab 은 방위에서 해석적으로 정하고, 나머지 3관절을 수치로 푼다.
    반환: (q(4,), 잔차 norm)

    target_pitch 를 주면 4번째 오차항으로 함께 최소화한다(가중 0.3 rad^-1).
    해가 없으면 도달 가능한 최근접점으로 수렴한다 — 잔차를 보고 판단할 것.
    """
    target_xyz = np.asarray(target_xyz, dtype=np.float64).reshape(3)

    # cab 초기값: tip 방위. 팔에 측방 오프셋(p_boom.y = -0.138 m)이 있어
    # 이 값은 정확한 해가 아니다 — 아래 반복에서 cab 도 함께 푼다.
    axis = geom.base_xyz + geom.p_cab
    cab0 = float(np.arctan2(target_xyz[1] - axis[1], target_xyz[0] - axis[0]))

    q = np.array([0.0, 0.0, 0.5, cab0]) if q0 is None else np.asarray(q0, float).copy()
    if q0 is None:
        q[3] = cab0

    def residual(qq: np.ndarray) -> np.ndarray:
        e = forward(qq, geom)[0] - target_xyz
        if target_pitch is None:
            return e
        return np.append(e, 0.3 * (bucket_pitch(qq)[0] - target_pitch))

    m = 3 if target_pitch is None else 4
    for _ in range(iters):
        r = residual(q)
        if np.linalg.norm(r) < tol:
            break
        # 수치 야코비안 — 4관절 전부 (cab 포함해야 측방 오프셋을 잡는다)
        jac = np.zeros((m, 4))
        for j in range(4):
            dq = np.zeros(4)
            dq[j] = 1e-6
            jac[:, j] = (residual(q + dq) - r) / 1e-6
        # (J^T J + λI) Δ = -J^T r   (미결정계여도 감쇠가 최소노름 해를 준다)
        jtj = jac.T @ jac + damping * np.eye(4)
        step = np.clip(np.linalg.solve(jtj, -jac.T @ r), -0.2, 0.2)
        q = np.clip(q + step, JLIM_LO, JLIM_HI)

    return q, float(np.linalg.norm(residual(q)))


def inverse_path(
    path_xyz: np.ndarray,
    pitches: np.ndarray | None = None,
    geom: ArmGeometry = GEOM_V1,
) -> tuple[np.ndarray, np.ndarray]:
    """궤적 전체를 IK. 직전 해를 초기값으로 이어받아 연속성을 유지한다.

    반환: (q (T,4), 잔차 (T,))
    """
    path_xyz = np.asarray(path_xyz, dtype=np.float64).reshape(-1, 3)
    qs = np.empty((len(path_xyz), 4))
    res = np.empty(len(path_xyz))
    q_prev = None
    for i, p in enumerate(path_xyz):
        pitch = None if pitches is None else float(pitches[i])
        qs[i], res[i] = inverse(p, q0=q_prev, target_pitch=pitch, geom=geom)
        q_prev = qs[i]
    return qs, res
