"""
base_state.py — free base 차체 상태: 기울기 · 들림 · 바퀴 접지 (순수 파이썬 + numpy).

sim 은 base_link 자세와 바퀴 중심을 읽어 넘기고, 판단(어느 바퀴가 떴나, 어느 쪽이 들렸나)은 여기서 한다.
실기에서도 같은 함수를 쓴다(IMU 자세 + 바퀴 하중/거리 센서로 채우면 된다).

좌표: world z 위. R = base_link → world 회전, 열 = base 의 x(전방)/y(좌)/z(위) 축.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .interface import (BASE_TILT_WARN_DEG, WHEEL_LIFT_EPS_M, WHEEL_LINKS, WHEEL_PATCH_SIZE_M,
                        WHEEL_RADIUS_M, WHEEL_WIDTH_M)


def roll_pitch_deg(R) -> tuple[float, float, float]:
    """(roll, pitch, tilt) 도. roll = x축 회전(+ = 왼쪽이 올라감), pitch = y축 회전(+ = 앞이 내려감),
    tilt = base z축과 world 수직 사이 각 (방향 무관 크기)."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    pitch = np.degrees(np.arcsin(-np.clip(R[2, 0], -1.0, 1.0)))
    tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
    return float(roll), float(pitch), float(tilt)


def wheel_clearance(wheel_centers, R, support_z: float, radius: float = WHEEL_RADIUS_M,
                    width: float = WHEEL_WIDTH_M, shape: str = "patch", patch=WHEEL_PATCH_SIZE_M) -> np.ndarray:
    """바퀴마다 지지면에 닿는 형상의 가장 낮은 점과 지지면(높이 support_z) 사이 간격 (m) [N]. 음수 = 파고듦.

    R: 바퀴 링크 → world 회전. (3,3) 하나면 네 바퀴 공통(= base 자세, 바퀴 회전 무시), [N,3,3] 이면 바퀴별 실측.
    shape="patch" (sim 기본): 지지면과 닿는 건 바퀴 링크에 붙은 접지면 상자(patch = x 길이, y 폭, z 두께, 바닥이
      바퀴 최저점 반경 아래)다 → 상자 8 꼭짓점 중 최저. 원기둥으로 재면 차체가 18° 숙었을 때 닿아 있는 바퀴를
      2.3 cm 떠 있다고 판정했다(리뷰 11-02).
    shape="cylinder" (실물 타이어): 축 = R 의 y축. 테두리 원의 최저점(반경 × √(1 − a_z²)) + 폭 절반 × |a_z|.
    """
    c = np.asarray(wheel_centers, dtype=np.float64).reshape(-1, 3)
    Rs = np.asarray(R, dtype=np.float64)
    Rs = np.broadcast_to(Rs.reshape(3, 3), (len(c), 3, 3)) if Rs.size == 9 else Rs.reshape(len(c), 3, 3)
    if shape == "cylinder":
        az = Rs[:, 2, 1]
        low = c[:, 2] - radius * np.sqrt(np.maximum(0.0, 1.0 - az * az)) - 0.5 * width * np.abs(az)
    elif shape == "patch":
        half = 0.5 * np.asarray(patch, dtype=np.float64)
        center_local = np.array([0.0, 0.0, -(radius - half[2])])
        zc = c[:, 2] + Rs[:, 2, :] @ center_local
        low = zc - np.abs(Rs[:, 2, :]) @ half          # 회전 상자의 최저 꼭짓점 높이
    else:
        raise ValueError(f"shape 는 patch | cylinder: {shape}")
    return low - float(support_z)


_SIDES = (("앞", (0, 1)), ("뒤", (2, 3)), ("왼쪽", (0, 2)), ("오른쪽", (1, 3)))


@dataclass(frozen=True)
class BaseState:
    """한 순간의 차체 상태. `lifted` = 들린 바퀴 이름, `side` = 들린 쪽 ('앞'·'뒤'·'왼쪽'·'오른쪽'·'')."""
    roll_deg: float
    pitch_deg: float
    tilt_deg: float
    rise_m: float                      # base 원점 z − 기준 z (+ = 위로)
    clearance_m: np.ndarray            # 바퀴별 간격 [4] (WHEEL_LINKS 순)
    lifted: tuple[str, ...]
    side: str
    unit: str = "바퀴"                  # 접지 단위 이름 (바퀴 · 궤도 모서리)

    @property
    def any_lifted(self) -> bool:
        return bool(self.lifted)

    @property
    def tilt_warn(self) -> bool:
        return self.tilt_deg >= BASE_TILT_WARN_DEG

    def summary(self) -> str:
        fmt = ".3f" if self.unit != "바퀴" else ".2f"
        head = (f"차체 들림: {self.side or '+'.join(self.lifted)} "
                f"(최대 {float(np.max(self.clearance_m)):{fmt}} m)" if self.lifted else f"차체: 네 {self.unit} 접지")
        return (f"{head} · 기울기 {self.tilt_deg:.1f}° (roll {self.roll_deg:+.1f}° "
                f"pitch {self.pitch_deg:+.1f}°)" + (" (!)" if self.tilt_warn else ""))


class LiftTracker:
    """들림 '사건' 기록 — 콘솔·패널 보고용. 매 갱신마다 BaseState 를 넣는다.

    들림이 시작될 때 한 번, 네 바퀴가 `settle_s` 동안 계속 접지한 뒤 한 번 메시지를 돌려준다(끝 메시지에 그 사건의
    최대 들림·기울기). 시작 순간만 찍으면 붐을 계속 내려 1.2 m·28° 까지 들린 것도 0.04 m 로 보였다(GUI 11-03),
    접지 판정만 쓰면 굴착 중 2 cm 문턱 근처 떨림마다 메시지가 쏟아졌다.
    """

    def __init__(self, settle_s: float = 0.5):
        self.settle_s = float(settle_s)
        self.lifted = False
        self.events = 0
        self.max_lift_m = 0.0
        self.max_tilt_deg = 0.0
        self._ev_lift = self._ev_tilt = 0.0
        self._ground_since = None

    def update(self, st: BaseState, t: float) -> str | None:
        self._unit = st.unit
        lift = max(0.0, float(np.max(st.clearance_m)))
        self.max_lift_m = max(self.max_lift_m, lift)
        self.max_tilt_deg = max(self.max_tilt_deg, st.tilt_deg)
        if st.any_lifted:
            self._ground_since = None
            if not self.lifted:
                self.lifted, self.events = True, self.events + 1
                self._ev_lift, self._ev_tilt = lift, st.tilt_deg
                return st.summary()
            self._ev_lift = max(self._ev_lift, lift)
            self._ev_tilt = max(self._ev_tilt, st.tilt_deg)
            return None
        if not self.lifted:
            return None
        if self._ground_since is None:
            self._ground_since = float(t)
        if float(t) - self._ground_since < self.settle_s:
            return None
        self.lifted, self._ground_since = False, None
        return (f"차체 복귀: 네 {getattr(self, '_unit', '바퀴')} 접지 (이번 들림 최대 {self._ev_lift:.3f} m · "
                f"기울기 {self._ev_tilt:.1f}°)")

    def panel_line(self) -> str:
        return f"최대 들림 {self.max_lift_m:.2f} m · 최대 기울기 {self.max_tilt_deg:.1f}° ({self.events} 회)"


def base_state(base_xyz, R, wheel_centers, support_z: float, ref_z: float | None = None,
               names=WHEEL_LINKS, eps: float = WHEEL_LIFT_EPS_M, radius: float = WHEEL_RADIUS_M,
               width: float = WHEEL_WIDTH_M, wheel_rots=None, shape: str = "patch") -> BaseState:
    """base 자세 + 바퀴 중심(world, names 순) → BaseState. ref_z 는 들리기 전 base 높이(없으면 rise 0).
    wheel_rots [N,3,3]: 바퀴 링크 실측 회전(없으면 base R). shape 는 wheel_clearance 참고."""
    roll, pitch, tilt = roll_pitch_deg(R)
    clr = wheel_clearance(wheel_centers, R if wheel_rots is None else wheel_rots, support_z, radius, width, shape)
    up = clr > eps
    lifted = tuple(n for n, u in zip(names, up) if u)
    side = ""
    if len(names) == 4 and 0 < up.sum() < 4:
        for label, idx in _SIDES:              # 정확히 그 쪽 두 바퀴만 떴을 때 이름을 붙인다
            if up[list(idx)].all() and up.sum() == 2:
                side = label
                break
    rise = 0.0 if ref_z is None else float(np.asarray(base_xyz, float).reshape(3)[2] - ref_z)
    return BaseState(roll, pitch, tilt, rise, clr, lifted, side)


TRACK_CORNERS = ("앞왼", "앞오", "뒤왼", "뒤오")


def track_state(base_xyz, R, corners_local, support_z: float | np.ndarray = 0.0, ref_z: float | None = None,
                eps: float = 0.003, shoe_width: float = 0.0) -> BaseState:
    """궤도로 선 차체(실기 모형): 궤도 바닥 네 모서리(base 좌표 [4,3], 앞왼·앞오·뒤왼·뒤오) → BaseState.
    간격 = 모서리의 world 높이 − 지지면 (슈 폭만큼 옆으로 기울면 낮은 쪽 가장자리)."""
    p = np.asarray(base_xyz, float).reshape(3)
    R = np.asarray(R, float).reshape(3, 3)
    c = np.asarray(corners_local, float).reshape(4, 3)
    z = p[2] + c @ R[2, :] - 0.5 * shoe_width * abs(R[2, 1])
    clr = z - np.broadcast_to(np.asarray(support_z, float), (4,))  # 평지 또는 모서리마다 다른 지형 높이
    roll, pitch, tilt = roll_pitch_deg(R)
    up = clr > eps
    lifted = tuple(n for n, u in zip(TRACK_CORNERS, up) if u)
    side = ""
    if 0 < up.sum() < 4:
        for label, idx in _SIDES:
            if up[list(idx)].all() and up.sum() == 2:
                side = label
                break
    rise = 0.0 if ref_z is None else float(p[2] - ref_z)
    return BaseState(roll, pitch, tilt, rise, clr, lifted, side, unit="궤도 모서리")
