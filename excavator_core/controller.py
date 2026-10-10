"""
controller.py — 관절 명령 생성 (순수 파이썬 + numpy)

정책이 내놓은 관절 목표를 **실제 밸브가 낼 수 있는 명령**으로 바꾸는 층이다.
sim 에선 이 명령을 그대로 apply_action 위치 타깃으로 쓰고, 실기에선 같은 명령을
비례밸브 듀티로 매핑한다(hw_jetson). 여기서 CP4(밸브 데드밴드·지연·PID)가 산다.

지금 모델(1차 근사, 실측 전):
  - **속도 제한**: 관절당 최대 각속도(rad/s). 밸브 최대 유량의 대역. 급격한 목표를
    슬루 제한해 실제 유압 동작에 가깝게 만든다.
  - **데드밴드**: 오차가 작으면 움직이지 않는다. 실 비례밸브의 데드밴드 대역.
  - 관절 한계로 clamp.

⚠️ 값(max_rate·deadband)은 [TODO] 실기 밸브 계단응답으로 교정한다. 지금은
   ep_0044 최대 관절속도(~1.35 rad/s)를 참고한 보수적 기본값이다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .interface import JLIM_HI, JLIM_LO, N_JOINTS


def _as4(x, default: float) -> np.ndarray:
    if np.isscalar(x):
        return np.full(N_JOINTS, float(x))
    a = np.asarray(x, dtype=np.float64).ravel()
    if a.size != N_JOINTS:
        raise ValueError(f"길이 {N_JOINTS} 필요, 받은 것 {a.size}")
    return a


@dataclass
class ValveModel:
    """비례밸브 1차 모델. 관절별(4,) 또는 스칼라.

    max_rate  : 최대 각속도 rad/s  (밸브 최대 유량 대역).  [TODO] 실측
    deadband  : 이 이하 오차는 무시 rad (밸브 데드존).       [TODO] 실측
    """
    max_rate: np.ndarray = field(default_factory=lambda: np.array([1.5, 1.5, 1.5, 1.5]))
    deadband: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 0.0]))

    def __post_init__(self):
        self.max_rate = _as4(self.max_rate, 1.5)
        self.deadband = _as4(self.deadband, 0.0)


class JointController:
    """관절 목표 → 속도제한·데드밴드 위치명령. 상태 없음(현재 q 를 인자로 받음)."""

    def __init__(self, valve: ValveModel | None = None):
        self.valve = valve or ValveModel()

    def command(self, q_now: np.ndarray, q_target: np.ndarray, dt: float) -> np.ndarray:
        """현재 관절각·목표각 → 이번 스텝 위치 명령(4,). 관절 한계 안으로 clamp."""
        q_now = np.asarray(q_now, dtype=np.float64).ravel()
        q_target = np.clip(np.asarray(q_target, dtype=np.float64).ravel(), JLIM_LO, JLIM_HI)
        err = q_target - q_now
        # 데드밴드: 작은 오차는 정지
        moving = np.abs(err) > self.valve.deadband
        step = np.clip(err, -self.valve.max_rate * dt, self.valve.max_rate * dt)
        q_cmd = np.where(moving, q_now + step, q_now)
        return np.clip(q_cmd, JLIM_LO, JLIM_HI)

    def at_target(self, q_now, q_target, tol: float = 0.02) -> bool:
        """목표 도달 판정(관절 최대오차 < tol rad)."""
        return bool(np.max(np.abs(np.asarray(q_target).ravel()
                                  - np.asarray(q_now).ravel())) < tol)
