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
  base  : 고정(pin) 씬은 수평·정면(base_rot = I). free base(바퀴로 선 차체)는 sim 이 매 step
          읽은 base_link 자세를 `with_base_pose` 로 넣는다 — 들리거나 기울면 체인 전체가 같이 돈다.
  cab θ : 팔이 놓인 수직 평면의 방위. world +x 에서 반시계.
  관절 부호는 URDF 와 동일 (+1). zero offset 없음.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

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
    base_rot 은 base_link → world 회전 (3,3). 고정 씬은 단위행렬, free base 는 실측 자세.
    """

    p_cab: np.ndarray = None
    p_boom: np.ndarray = None
    p_stick: np.ndarray = None
    p_bucket: np.ndarray = None
    p_tip: np.ndarray = None
    base_xyz: np.ndarray = None
    scale: float = SCALE_V1
    base_rot: np.ndarray = None

    @staticmethod
    def build(scale: float = SCALE_V1, base_xyz=None, base_rot=None) -> "ArmGeometry":
        s = float(scale)
        if base_xyz is None:
            base_xyz = np.array([0.0, 0.0, BASE_Z_V1])
        rot = np.eye(3) if base_rot is None else np.asarray(base_rot, dtype=np.float64).reshape(3, 3)
        return ArmGeometry(
            p_cab=P_CAB * s,
            p_boom=P_BOOM * s,
            p_stick=P_STICK * s,
            p_bucket=P_BUCKET * s,
            p_tip=P_TIP_IN_BUCKET * s,
            base_xyz=np.asarray(base_xyz, dtype=np.float64).reshape(3),
            scale=s,
            base_rot=rot,
        )

    @property
    def base_z(self) -> float:
        return float(self.base_xyz[2])

    @property
    def cab_origin(self) -> np.ndarray:
        """cab 회전축 원점 world (3,) = base + R_base · p_cab."""
        return self.base_xyz + self.base_rot @ self.p_cab

    def with_base_pose(self, base_xyz, base_rot=None) -> "ArmGeometry":
        """같은 팔, 다른 base 자세 (free base 의 매 step 실측). base_rot 없으면 수평."""
        rot = np.eye(3) if base_rot is None else np.asarray(base_rot, dtype=np.float64).reshape(3, 3)
        return replace(self, base_xyz=np.asarray(base_xyz, dtype=np.float64).reshape(3), base_rot=rot)


def geom_from_scene(base_xyz, scale: float = SCALE_V1, base_rot=None) -> ArmGeometry:
    """시뮬/실기에서 읽은 base_link 월드 위치(·회전)로 기하를 만든다."""
    return ArmGeometry.build(scale, base_xyz, base_rot)


def geom_real(base_xyz=(0.0, 0.0, 0.0), base_rot=None) -> ArmGeometry:
    """실기(Fumotec PC-490 1:14.5) 링크 실측 기하 — interface.REAL_P_*. base_link = 선회축이 지면과 만나는 점.
    관절각 0 = 링크가 일직선·붐 수평 (실기 엔코더 0 과의 offset 은 보정 대상)."""
    from . import interface as _I
    rot = np.eye(3) if base_rot is None else np.asarray(base_rot, dtype=np.float64).reshape(3, 3)
    return ArmGeometry(p_cab=_I.REAL_P_CAB.copy(), p_boom=_I.REAL_P_BOOM.copy(), p_stick=_I.REAL_P_STICK.copy(),
                       p_bucket=_I.REAL_P_BUCKET.copy(), p_tip=_I.REAL_P_TIP.copy(),
                       base_xyz=np.asarray(base_xyz, dtype=np.float64).reshape(3), scale=_I.SCALE_FUMOTEC, base_rot=rot)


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
    base, rb = geom.base_xyz, geom.base_rot
    out = np.empty((len(q), 3))
    for i, (b, s_, k, c) in enumerate(q):
        rot = rb @ _rz(c)
        p = base + rb @ geom.p_cab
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
    rot = geom.base_rot @ _rz(c)
    j0 = geom.cab_origin
    j1 = j0 + rot @ geom.p_boom
    rot = rot @ _ry(b)
    j2 = j1 + rot @ geom.p_stick
    rot = rot @ _ry(s_)
    j3 = j2 + rot @ geom.p_bucket
    rot = rot @ _ry(k)
    j4 = j3 + rot @ geom.p_tip
    return np.array([j0, j1, j2, j3, j4])


def arm_plane_tilt(cab: float, geom: ArmGeometry = GEOM_V1) -> float:
    """팔 평면(cab 이 정한 수직면)이 base 와 함께 앞으로 숙은 각 (rad, + = 앞이 내려감 = 관절 피치와 같은 부호).

    수평 base 면 0. base 가 기울면 cab 전방축 x_c = R_base·Rz(cab)·x̂ 의 수평 아래 각이다. base 의 옆 기울기
    (팔 평면 축 둘레 roll)는 피치를 바꾸지 않으므로 무시한다.
    """
    xc = geom.base_rot @ _rz(float(cab))[:, 0]
    return float(np.arctan2(-xc[2], np.hypot(xc[0], xc[1])))


def bucket_pitch(q: np.ndarray, geom: ArmGeometry | None = None) -> np.ndarray:
    """버킷의 절대 피치각 (rad). y축 회전이 셋 다 같은 축이라 단순 합.

    수평 기준 부호는 URDF 와 동일. 굴착 자세 판정에 쓴다.
    geom 을 주면 기운 base 의 팔 평면 숙임(arm_plane_tilt)을 더해 **수평 기준**으로 낸다. 안 주면 base 기준.
    """
    q = np.atleast_2d(np.asarray(q, dtype=np.float64))
    rel = q[:, 0] + q[:, 1] + q[:, 2]
    if geom is None:
        return rel
    return rel + np.array([arm_plane_tilt(c, geom) for c in q[:, 3]])


def cyl_to_world(r: float, theta: float, z: float,
                 geom: ArmGeometry = GEOM_V1) -> np.ndarray:
    """원통좌표 (r, θ, z) → world xyz. tip_cylindrical 의 역. 반경 재타겟에 쓴다."""
    axis = geom.cab_origin[:2]
    return np.array([axis[0] + r * np.cos(theta), axis[1] + r * np.sin(theta), float(z)])


def tip_cylindrical(q: np.ndarray, geom: ArmGeometry = GEOM_V1) -> np.ndarray:
    """tip 을 cab 회전축 기준 원통좌표 (r, theta, z) 로.

    굴착기는 cab 이 방위를, 팔이 (반경, 높이)를 담당하므로
    직교좌표보다 이 표현이 동작을 훨씬 잘 드러낸다.
    """
    p = forward(q, geom)
    axis_xy = geom.cab_origin[:2]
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

    target_pitch 를 주면 4번째 오차항으로 함께 최소화한다(가중 0.3 rad^-1). 피치는 **수평 기준**
    (bucket_pitch(q, geom)) — 기운 base 에서도 버킷의 월드 자세를 맞춘다. 수평 base 면 관절 합과 같다.
    해가 없으면 도달 가능한 최근접점으로 수렴한다 — 잔차를 보고 판단할 것.
    """
    target_xyz = np.asarray(target_xyz, dtype=np.float64).reshape(3)

    # cab 초기값: tip 방위(base 프레임 — cab 관절각은 base 기준이다). 팔에 측방 오프셋(p_boom.y = -0.138 m)이 있어
    # 이 값은 정확한 해가 아니다 — 아래 반복에서 cab 도 함께 푼다.
    d = geom.base_rot.T @ (target_xyz - geom.cab_origin)
    cab0 = float(np.arctan2(d[1], d[0]))

    q = np.array([0.0, 0.0, 0.5, cab0]) if q0 is None else np.asarray(q0, float).copy()
    if q0 is None:
        q[3] = cab0

    def residual(qq: np.ndarray) -> np.ndarray:
        e = forward(qq, geom)[0] - target_xyz
        if target_pitch is None:
            return e
        return np.append(e, 0.3 * (bucket_pitch(qq, geom)[0] - target_pitch))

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
