"""
sensors.py — sim2real 센서 데이터 계약 (순수 파이썬 + numpy)

이 파일이 센서의 **단일 인터페이스**다. sim(Isaac)과 실물(Jetson)이 **이 똑같은 형식**을
채우고, 그 아래의 모든 처리(자세추정·격자지도·데이터 로깅·정책)는 센서가 아니라 이
계약을 읽는다. 그래서 파이프라인을 sim 에서 개발·검증하고, 실물에선 센서 읽는 층
(hw_jetson)만 갈아끼우면 나머지가 그대로 돈다.

규칙: isaacsim / omni 를 import 하지 않는다 (골든 룰). Jetson 에서도 그대로 돈다.

프레임·단위 규약 (sim 과 실물이 반드시 맞춰야 하는 것)
  - 각도 rad, 각속도 rad/s, 가속도 m/s^2, 시간 s.
  - 관절 순서는 interface.JOINT_NAMES = [boom, stick, bucket, cab] 로 **고정**.
  - IMU 는 **센서 로컬 프레임** 기준. 월드 자세 quat 은 (w,x,y,z).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .interface import JOINT_NAMES, N_JOINTS


def _vec(x, n: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).ravel()
    if a.size != n:
        raise ValueError(f"길이 {n} 필요, 받은 것 {a.size}")
    return a


@dataclass
class JointState:
    """관절 엔코더 한 프레임.

    실물: AS5048A 14bit 자기 엔코더 ×4 (SPI 절대각).
    sim : Articulation.get_joint_positions()/get_joint_velocities() 를 arm 순서로 정렬.
    """
    q: np.ndarray            # (4,) 관절각 rad,  순서 [boom, stick, bucket, cab]
    qd: np.ndarray           # (4,) 관절속도 rad/s
    t: float = 0.0           # 타임스탬프 s

    def __post_init__(self):
        self.q = _vec(self.q, N_JOINTS)
        self.qd = _vec(self.qd, N_JOINTS)
        self.t = float(self.t)

    def as_dict(self) -> dict:
        return {n: float(v) for n, v in zip(JOINT_NAMES, self.q)}


@dataclass
class ImuReading:
    """IMU 한 프레임. **센서 로컬 프레임** 기준.

    실물: ICM-42688-P (6축 accel+gyro; 자세 quat 은 융합 추정).
    sim : Isaac IMU 센서 프레임 (accel 은 중력 포함, quat 은 월드 자세 실측).
    """
    lin_accel: np.ndarray    # (3,) m/s^2, 중력 포함
    ang_vel: np.ndarray      # (3,) rad/s
    quat: np.ndarray         # (4,) 월드 자세 (w,x,y,z)
    t: float = 0.0

    def __post_init__(self):
        self.lin_accel = _vec(self.lin_accel, 3)
        self.ang_vel = _vec(self.ang_vel, 3)
        self.quat = _vec(self.quat, 4)
        self.t = float(self.t)


@dataclass
class RgbdFrame:
    """RGB-D 카메라 한 프레임. 실물 RealSense D435if / sim Isaac Camera.

    rgb   : (H,W,3) uint8
    depth : (H,W) float32, 미터. 유효거리(interface.CAM_RANGE) 밖은 nan 로 마스킹.
    fov   : (수평, 수직) 도. hfov 는 depth 이미저 기준.
    """
    rgb: np.ndarray
    depth: np.ndarray
    hfov_deg: float
    vfov_deg: float
    t: float = 0.0

    def __post_init__(self):
        self.rgb = np.asarray(self.rgb)
        self.depth = np.asarray(self.depth, dtype=np.float32)
        self.hfov_deg = float(self.hfov_deg)
        self.vfov_deg = float(self.vfov_deg)
        self.t = float(self.t)

    def valid_mask(self) -> np.ndarray:
        """유효 depth 픽셀(유한값) 마스크."""
        return np.isfinite(self.depth)

    def coverage(self) -> float:
        """유효 depth 비율 0~1. 가시율의 1차 지표(무엇이라도 보이는가)."""
        return float(np.isfinite(self.depth).mean())


@dataclass
class LidarScan:
    """3D LiDAR 한 회전(scan). 실물 Ouster OS1 / sim Isaac RTX LiDAR.

    points     : (N,3) float64, **world 프레임** 미터. 반사 없는 빔은 넣지 않는다.
    sensor_pos : (3,) 스캔 시점 센서 원점 world 좌표 (거리 클리핑 기준).
    intensity  : (N,) 선택. 없으면 빈 배열.
    """
    points: np.ndarray
    sensor_pos: np.ndarray
    t: float = 0.0
    intensity: np.ndarray | None = None

    def __post_init__(self):
        self.points = np.asarray(self.points, dtype=np.float64).reshape(-1, 3)
        self.sensor_pos = np.asarray(self.sensor_pos, dtype=np.float64).reshape(3)
        self.t = float(self.t)
        self.intensity = (np.zeros(0) if self.intensity is None
                          else np.asarray(self.intensity, dtype=np.float64).ravel())

    def __len__(self) -> int:
        return len(self.points)


@dataclass
class SensorFrame:
    """한 시점의 센서 묶음. 로깅·정책이 받는 단위."""
    joints: JointState
    imu: ImuReading | None = None
    rgbd: RgbdFrame | None = None
    lidar: LidarScan | None = None
    t: float = 0.0


# ─────────────────────────────────────────────────────────────────────
#  해석·검증 헬퍼 — 센서 데이터가 "물리적으로 말이 되는지" 판정
# ─────────────────────────────────────────────────────────────────────
GRAVITY = 9.81


def imu_gravity_ok(imu: ImuReading, tol: float = 1.5) -> bool:
    """정지 시 가속도 크기가 ~중력(9.81)인가. 데이터 수집 정상 판정의 1차 관문."""
    return abs(float(np.linalg.norm(imu.lin_accel)) - GRAVITY) < tol


def imu_tilt_deg(imu: ImuReading, up_axis: int = 2) -> float:
    """가속도(정지 가정)로부터 기체 기울기 추정 — 중력벡터가 up 축에서 벗어난 각.

    정지 상태에서만 유효(운동 가속도가 섞이면 오차). IMU 검증·자세추정의 최소 기능.
    """
    a = imu.lin_accel
    n = float(np.linalg.norm(a))
    if n < 1e-6:
        return 0.0
    cos = abs(a[up_axis]) / n
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
