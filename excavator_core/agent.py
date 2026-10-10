"""
agent.py — 자율 scoop→dump 사이클 정책 (순수 파이썬 + numpy)

**이것이 Sim2Real + 자동화의 척추다.** 센서 계약(SensorFrame)을 받아 관절 명령(4,)을
내놓는다. isaacsim 을 import 하지 않는다 — **똑같은 이 객체가 sim 과 Jetson 에서 돈다.**
sim 하네스(sim_isaac/auto_dig.py)와 실기 러너(hw_jetson)는 센서를 계약으로 채워
넣고 명령을 액추에이터로 내보내는 껍데기일 뿐, 판단은 전부 여기 있다.

닫힌 루프인 이유(맹목적 재생이 아니다):
  - planner 가 준 재타겟 궤적을 국면별로 따라가되, **국면 전이를 추정 상태로 게이팅**한다.
    · 스쿱→선회: 버킷이 실제로 말리고 tip 이 올라왔을 때만. 아니면 스쿱을 더 끈다.
    · 선회→하역: cab 이 하역 방위에 실제로 도달했을 때만.
    · 하역→종료: 버킷이 실제로 열렸을 때만.
  - 매 스텝 controller(밸브 모델)가 목표를 슬루 제한 → 실제 유압 동작 대역.
  - 안전: 기체 기울기가 한계를 넘으면 abort 플래그(반력에 기체가 들리는 상황 감시).

없는 것(정직히): 적재 여부 센서(유압압력)가 없다. 실기도 없다. 그래서 "적재"는
버킷 말림 각으로 추정한다 — sim/실기 동일 근사. is_loaded 라벨에 기대지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import kinematics as K
from .controller import JointController
from .estimator import RobotState, azimuth_of, estimate, radius_of
from .planner import CycleReference, Phase, build_reference
from .sensors import SensorFrame


@dataclass
class DigThresholds:
    """국면 전이·안전 판정 문턱. [FIT] ep_0044 실측에서 잡음."""
    curl_done_rad: float = 0.6      # 스쿱 완료: 버킷 피치가 이 이상 말림(데모 +57°=1.0)
    lift_done_m: float = 1.0        # 스쿱 완료: tip z 가 이 이상(데모 리프트 1.35)
    swing_tol_rad: float = 0.05     # 선회 완료: |cab-drop_az|
    open_done_rad: float = 0.1      # 하역 완료: 버킷 피치가 이 이하로 열림
    tilt_abort_deg: float = 8.0     # 안전: 기체 기울기 한계
    reach_tol_rad: float = 0.05     # 접근 완료: 관절 목표 도달


@dataclass
class StepInfo:
    phase: Phase
    idx: int
    done: bool
    aborted: bool
    tilt_deg: float
    note: str = ""


@dataclass
class DigCycleAgent:
    """파일에서 퍼서 하역지에 붓는 한 사이클. reset 후 매 스텝 step() 호출.

    pile_xyz / drop_xyz: world 목표점(카메라/gridmap 이 서기 전엔 밖에서 준다).
    방위만 재타겟(현재 버전) — 파일 반경은 데모 값. [TODO] CP5 후 (r,z)도 재타겟.
    """
    pile_xyz: np.ndarray
    drop_xyz: np.ndarray
    geom: K.ArmGeometry = K.GEOM_V1
    controller: JointController = field(default_factory=JointController)
    thr: DigThresholds = field(default_factory=DigThresholds)
    retarget_radius: bool = True     # 검출 파일 반경까지 재타겟. False=방위만(데모 팔)

    ref: CycleReference = field(init=False, default=None)
    idx: int = field(init=False, default=0)
    _done: bool = field(init=False, default=False)
    _aborted: bool = field(init=False, default=False)

    def __post_init__(self):
        pile_az = azimuth_of(self.pile_xyz, self.geom)
        drop_az = azimuth_of(self.drop_xyz, self.geom)
        pile_r = radius_of(self.pile_xyz, self.geom) if self.retarget_radius else None
        self.ref = build_reference(pile_az, drop_az, pile_r=pile_r, geom=self.geom)
        self.reset()

    def reset(self):
        self.idx = 0
        self._done = False
        self._aborted = False

    @property
    def done(self) -> bool:
        return self._done

    @property
    def aborted(self) -> bool:
        return self._aborted

    def _phase(self) -> Phase:
        if self._done:
            return Phase.DONE
        return self.ref.phases[min(self.idx, len(self.ref) - 1)]

    def _can_advance(self, st: RobotState, phase: Phase, at_last_of_phase: bool) -> bool:
        """국면 마지막 스텝에서 다음 국면으로 넘어갈지 — 추정 상태로 게이팅."""
        if not at_last_of_phase:
            return True                    # 국면 내부는 데모 타이밍대로 진행
        if phase == Phase.APPROACH:
            return True                    # 접근은 타이밍대로(도달은 스쿱에서 이어짐)
        if phase == Phase.SCOOP:
            return (st.bucket_pitch > self.thr.curl_done_rad
                    and st.z > self.thr.lift_done_m)     # 실제로 말리고 들렸나
        if phase == Phase.SWING:
            drop_az = self.ref.drop_az
            return abs(st.q[3] - drop_az) < self.thr.swing_tol_rad
        if phase == Phase.DUMP:
            return st.bucket_pitch < self.thr.open_done_rad
        return True

    def step(self, frame: SensorFrame, dt: float) -> tuple[np.ndarray, StepInfo]:
        """센서 계약 한 프레임 → 관절 명령(4,) + 상태. 사이클의 한 제어 스텝."""
        st = estimate(frame, self.geom)

        # 안전: 기체가 과도하게 기울면 즉시 정지(현재 자세 유지)
        if np.isfinite(st.base_tilt_deg) and st.base_tilt_deg > self.thr.tilt_abort_deg:
            self._aborted = True
            return st.q.copy(), StepInfo(self._phase(), self.idx, self._done, True,
                                         st.base_tilt_deg, "tilt abort")

        if self._done:
            q_hold = self.ref.q_ref[-1]
            return q_hold.copy(), StepInfo(Phase.DONE, self.idx, True, False,
                                           st.base_tilt_deg, "hold")

        phase = self._phase()
        target = self.ref.q_ref[self.idx]
        q_cmd = self.controller.command(st.q, target, dt)

        # 국면 마지막 스텝인가?
        seg_end = None
        for i in range(self.idx + 1, len(self.ref)):
            if self.ref.phases[i] != phase:
                seg_end = i - 1
                break
        if seg_end is None:
            seg_end = len(self.ref) - 1
        at_last = (self.idx >= seg_end)

        note = ""
        if self._can_advance(st, phase, at_last):
            if self.idx >= len(self.ref) - 1:
                # 마지막 국면(하역) 완료 조건까지 만족하면 종료
                if phase == Phase.DUMP and st.bucket_pitch < self.thr.open_done_rad:
                    self._done = True
                    note = "cycle done"
                else:
                    note = "await dump-open"    # 열릴 때까지 마지막 목표 유지
            else:
                self.idx += 1
        else:
            note = f"hold@{phase.value}"        # 전이 조건 대기(스쿱 더 끌기 등)

        return q_cmd, StepInfo(phase, self.idx, self._done, False,
                               st.base_tilt_deg, note)
