"""
estimator.py — 센서 계약 → 로봇 상태 추정 (순수 파이썬 + numpy)

Sim2Real 파이프라인의 **인식(perception) 층**이다. 센서 계약(SensorFrame)만 받아
정책이 판단에 쓰는 상태(tip 위치·버킷 자세·기체 기울기)를 만든다. isaacsim 을
import 하지 않는다 — sim 이든 Jetson 이든 **똑같은 이 함수**가 상태를 뽑는다.

지금 단계에서 상태의 원천:
  - 관절(AS5048A / Articulation) → FK → tip world·원통좌표·버킷 피치.  **정확**(잔차 2e-6).
  - IMU(ICM-42688-P / Isaac IMU) → 기체 기울기(정지 근사).  안전·자세 감시용.
  - 카메라(D435if)는 아직 여기 안 들어온다(CP3/CP5). 격자지도가 서면 pile_xyz 를
    여기서 추정하게 확장한다 — 지금은 pile/drop 을 밖에서 준다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import kinematics as K
from .sensors import ImuReading, JointState, SensorFrame, imu_tilt_deg


@dataclass
class RobotState:
    """한 시점의 추정 상태. 정책(agent)이 받는 단위."""
    q: np.ndarray            # (4,) 관절각 rad [boom,stick,bucket,cab]
    qd: np.ndarray           # (4,) 관절속도 rad/s
    tip_xyz: np.ndarray      # (3,) 버킷 tip world (m)
    tip_cyl: np.ndarray      # (3,) tip 원통좌표 (r, theta, z) — cab 축 기준
    bucket_pitch: float      # 버킷 절대 피치 rad
    base_tilt_deg: float     # 기체 기울기(deg). IMU 없으면 nan.
    t: float = 0.0

    @property
    def r(self) -> float:
        return float(self.tip_cyl[0])

    @property
    def theta(self) -> float:
        return float(self.tip_cyl[1])

    @property
    def z(self) -> float:
        return float(self.tip_cyl[2])


def estimate(frame: SensorFrame, geom: K.ArmGeometry = K.GEOM_V1) -> RobotState:
    """센서 계약 한 프레임 → RobotState. 카메라는 아직 안 씀(관절+IMU)."""
    js: JointState = frame.joints
    q = np.asarray(js.q, dtype=np.float64)
    tip = K.forward(q, geom)[0]
    cyl = K.tip_cylindrical(q, geom)[0]
    pitch = float(K.bucket_pitch(q)[0])
    tilt = float("nan")
    imu: ImuReading | None = frame.imu
    if imu is not None:
        tilt = imu_tilt_deg(imu)
    return RobotState(
        q=q, qd=np.asarray(js.qd, dtype=np.float64),
        tip_xyz=tip, tip_cyl=cyl, bucket_pitch=pitch,
        base_tilt_deg=tilt, t=float(frame.t or js.t))


def azimuth_of(target_xyz, geom: K.ArmGeometry = K.GEOM_V1) -> float:
    """world 점의 cab 방위각(rad). 파일/하역지를 cab 각으로 바꾼다."""
    p = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    axis = geom.base_xyz[:2] + geom.p_cab[:2]
    return float(np.arctan2(p[1] - axis[1], p[0] - axis[0]))


def radius_of(target_xyz, geom: K.ArmGeometry = K.GEOM_V1) -> float:
    """world 점의 cab 축 기준 수평 반경(m). 파일 거리를 반경 재타겟에 넘긴다."""
    p = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    axis = geom.base_xyz[:2] + geom.p_cab[:2]
    return float(np.hypot(p[0] - axis[0], p[1] - axis[1]))
